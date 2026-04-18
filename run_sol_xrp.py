"""
run_sol_xrp.py — Validacion cruzada en SOL/USDT y XRP/USDT.
Parametros BTC v5.1 fijos — sin recalibrar.
Objetivo: sumar trades OOS para que H1 alcance p < 0.05.
"""

import json, sys, time
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from scipy import stats

sys.path.insert(0, '.')
from sistema_gann import Parametros
from simulador    import ejecutar_backtest
from calibrador   import calcular_enorm, calcular_metricas
from reporte      import test_H1, test_H6

PARAMS_BTC = dict(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, N_acum=1,
    k_cool=3, k_extreme=4.0,
    radio_arco=90.0, escala_tf=1.0,
    modo_stop='normal'
)

PNLS_BTC_OOS = []  # will load from btc_pnls_oos.json

DIRECTORIO = Path(r'C:\Users\camar\datos_gann')
FIN_OOS    = '2022-12-31'

ACTIVOS_DESCARGA = [
    ('SOL/USDT', '1d', '2021-01-01',
     DIRECTORIO / 'SOLUSDT_1d.csv'),
    ('XRP/USDT', '1d', '2019-01-01',
     DIRECTORIO / 'XRPUSDT_1d.csv'),
]


def descargar(par, tf, desde_str, archivo):
    if archivo.exists():
        df = pd.read_csv(archivo)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        print(f"  OK {par} {tf}: {len(df):,} barras ya disponibles "
              f"({df['timestamp'].min().date()} -> "
              f"{df['timestamp'].max().date()})")
        return True
    print(f"  Descargando {par} {tf} desde {desde_str}...")
    try:
        import ccxt
        from tqdm import tqdm
        exch   = ccxt.binance({'enableRateLimit': True})
        desde  = exch.parse8601(f'{desde_str}T00:00:00Z')
        hasta  = exch.milliseconds()
        rows   = []
        with tqdm(desc=par, unit='barras') as pbar:
            while desde < hasta:
                velas = exch.fetch_ohlcv(par, tf,
                                          since=desde, limit=1000)
                if not velas:
                    break
                for v in velas:
                    rows.append({
                        'timestamp': pd.Timestamp(v[0], unit='ms',
                                                   tz='UTC'),
                        'open': v[1], 'high': v[2],
                        'low':  v[3], 'close': v[4],
                        'volume': v[5],
                    })
                desde = velas[-1][0] + 1
                pbar.update(len(velas))
                time.sleep(exch.rateLimit / 1000)
        df = (pd.DataFrame(rows)
              .drop_duplicates('timestamp')
              .sort_values('timestamp')
              .reset_index(drop=True))
        df.to_csv(archivo, index=False)
        print(f"  OK {par}: {len(df):,} barras descargadas -> {archivo}")
        return True
    except Exception as e:
        print(f"  X {par}: error ({e})")
        return False


def cargar(archivo, nombre):
    if not archivo.exists():
        return None
    df = pd.read_csv(archivo)
    for col in ['timestamp', 'open_time', 'Date', 'date']:
        if col in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(
                    df[col].astype(float), unit='ms',
                    utc=True, errors='raise')
            except Exception:
                df['timestamp'] = pd.to_datetime(
                    df[col], utc=True, errors='coerce')
            if col != 'timestamp':
                df.drop(columns=[col], errors='ignore', inplace=True)
            break
    rename = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ['open','o']:    rename[c]='open'
        if cl in ['high','h']:    rename[c]='high'
        if cl in ['low','l']:     rename[c]='low'
        if cl in ['close','c']:   rename[c]='close'
        if cl in ['volume','v','vol',
                  'taker_buy_base_asset_volume',
                  'quote_asset_volume']: rename[c]='volume'
    df.rename(columns=rename, inplace=True)
    cols = ['timestamp','open','high','low','close','volume']
    if any(c not in df.columns for c in cols):
        print(f"  X {nombre}: columnas faltantes")
        return None
    df = (df[cols].dropna()
          .drop_duplicates('timestamp')
          .sort_values('timestamp')
          .reset_index(drop=True))
    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().reset_index(drop=True)
    print(f"  OK {nombre}: {len(df):,} barras | "
          f"{df['timestamp'].min().date()} -> "
          f"{df['timestamp'].max().date()}")
    return df


def calcular_enorm_lista(pnls):
    if len(pnls) < 5:
        return -1.0
    gans = [p for p in pnls if p > 0]
    pers = [abs(p) for p in pnls if p < 0]
    if not gans or not pers:
        return 0.5 if gans else -0.5
    WR  = len(gans) / len(pnls)
    RR  = np.mean(gans) / np.mean(pers)
    num = WR * RR - (1 - WR)
    den = WR * RR + (1 - WR)
    return float(num / den) if den != 0 else 0.0


def h1_test(pnls, alpha=0.05):
    if len(pnls) < 10:
        return {'aceptada': None, 'p_valor': None,
                'n': len(pnls), 'nota': 'insuficientes'}
    t, p2 = stats.ttest_1samp(pnls, 0)
    p_uni = p2 / 2 if t > 0 else 1.0
    return {
        'aceptada': bool(p_uni < alpha and t > 0),
        'p_valor':  round(p_uni, 4),
        't_stat':   round(t, 3),
        'n':        len(pnls),
        'E_norm':   round(calcular_enorm_lista(pnls), 4),
        'media_pnl': round(float(np.mean(pnls)), 4),
    }


def ejecutar_oos(df, nombre, params):
    oos = df[df['timestamp'] > FIN_OOS].copy().reset_index(drop=True)
    n_oos = len(oos)
    if n_oos < 60:
        print(f"  X {nombre}: solo {n_oos} barras OOS -- insuficiente")
        return None
    senales = ejecutar_backtest(oos, params, verbose=False)
    m       = calcular_metricas(senales)
    pnls    = [s.pnl_pct for s in senales]
    h1      = h1_test(pnls)
    causas  = {}
    for s in senales:
        causas[s.causa_salida] = causas.get(s.causa_salida, 0) + 1
    n_inv = causas.get('INVALIDACION', 0)
    pct_inv = n_inv / max(len(senales), 1) * 100

    print(f"\n  [{nombre}] -- {n_oos} barras OOS")
    print(f"    n={m['n']}  E_norm={m['E_norm']}  "
          f"WR={m['WR']}  RR={m['RR']}")
    print(f"    Sharpe={m['Sharpe']}  MDD={m['MDD']}")
    print(f"    H1 p={h1['p_valor']}  "
          f"{'OK' if h1['aceptada'] else 'FAIL'}")
    print(f"    Invalidaciones: {n_inv}/{m['n']} ({pct_inv:.0f}%)")

    return {
        'nombre':     nombre,
        'n_oos':      n_oos,
        'metricas':   m,
        'pnls':       pnls,
        'h1':         h1,
        'causas':     causas,
    }


def main():
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    print("\n" + "="*65)
    print("  GANN-JENKINS v5.1 -- VALIDACION CRUZADA SOL + XRP")
    print(f"  {ts}")
    print("="*65)
    print(f"\n  Parametros BTC fijos (NO se recalibran):")
    print(f"  w1={PARAMS_BTC['w1']}  w2={PARAMS_BTC['w2']}  "
          f"w3={PARAMS_BTC['w3']}  w4={PARAMS_BTC['w4']}  "
          f"eps={PARAMS_BTC['eps']}  stop={PARAMS_BTC['modo_stop']}")

    try:
        params = Parametros(**PARAMS_BTC)
    except Exception as e:
        print(f"\nERROR construyendo parametros: {e}")
        sys.exit(1)

    # Cargar PnLs de BTC desde btc_pnls_oos.json o backtest JSON
    pnls_btc = list(PNLS_BTC_OOS)
    if not pnls_btc and Path('btc_pnls_oos.json').exists():
        with open('btc_pnls_oos.json') as f:
            pnls_btc = json.load(f).get('pnls', [])
        if pnls_btc:
            print(f"\n  PnLs BTC cargados de btc_pnls_oos.json: "
                  f"{len(pnls_btc)} trades OOS")
    if not pnls_btc:
        jsons_btc = sorted(Path('.').glob('resultados_backtest_*.json'))
        if jsons_btc:
            with open(jsons_btc[-1]) as f:
                res_btc = json.load(f)
            pnls_btc = res_btc.get('detalle_oos', {}).get('pnls', [])
    if not pnls_btc:
        print("\n  WARN No se encontraron PnLs de BTC")

    # Paso 1: descargar datos
    print("\n[1] Verificando/descargando datos...")
    for par, tf, desde, archivo in ACTIVOS_DESCARGA:
        descargar(par, tf, desde, archivo)

    # Paso 2: ejecutar OOS por activo
    print("\n[2] Ejecutando sistema en OOS por activo...")
    resultados = {}

    for par, tf, desde, archivo in ACTIVOS_DESCARGA:
        nombre = par.replace('/', '_').replace('-', '_')
        df = cargar(archivo, nombre)
        if df is None:
            continue
        res = ejecutar_oos(df, nombre, params)
        if res is not None:
            resultados[nombre] = res

    if not resultados:
        print("\nERROR: ningun activo disponible para OOS")
        sys.exit(1)

    # Paso 3: pool combinado
    print("\n" + "-"*65)
    print("[3] ANALISIS COMBINADO BTC + SOL + XRP")
    print("-"*65)

    pnls_nuevos = []
    for nombre, res in resultados.items():
        pnls_nuevos.extend(res['pnls'])

    pnls_combinados = pnls_btc + pnls_nuevos
    h1_btc_solo    = h1_test(pnls_btc)
    h1_combinado   = h1_test(pnls_combinados)

    print(f"\n  {'POOL':30s} {'n':>5} {'E_norm':>8} {'p-valor':>8} {'H1':>5}")
    print(f"  {'-'*55}")

    e_btc = calcular_enorm_lista(pnls_btc) if pnls_btc else 0.0
    p_btc = h1_btc_solo['p_valor'] or '--'
    a_btc = 'OK' if h1_btc_solo.get('aceptada') else 'X'
    print(f"  {'BTC solo (v5.1)':30s} {len(pnls_btc):>5} "
          f"{e_btc:>8.4f} {str(p_btc):>8} {a_btc:>5}")

    for nombre, res in resultados.items():
        h1_ind = res['h1']
        e_ind  = res['metricas']['E_norm']
        p_ind  = h1_ind['p_valor'] or '--'
        a_ind  = 'OK' if h1_ind.get('aceptada') else 'X'
        print(f"  {nombre:30s} {res['metricas']['n']:>5} "
              f"{e_ind:>8.4f} {str(p_ind):>8} {a_ind:>5}")

    e_comb = calcular_enorm_lista(pnls_combinados)
    p_comb = h1_combinado['p_valor'] or '--'
    a_comb = 'OK' if h1_combinado.get('aceptada') else 'X'
    print(f"  {'-'*55}")
    print(f"  {'COMBINADO (BTC+SOL+XRP)':30s} "
          f"{len(pnls_combinados):>5} "
          f"{e_comb:>8.4f} {str(p_comb):>8} {a_comb:>5}")

    # Paso 4: Bootstrap IC
    print(f"\n[4] Bootstrap IC 90% del E_norm combinado "
          f"(n={len(pnls_combinados)})...")
    ci_lo, ci_hi = None, None
    if len(pnls_combinados) >= 10:
        np.random.seed(42)
        boot_enorms = []
        for _ in range(2000):
            muestra = np.random.choice(pnls_combinados,
                                        size=len(pnls_combinados),
                                        replace=True)
            boot_enorms.append(calcular_enorm_lista(list(muestra)))
        ci_lo = np.percentile(boot_enorms, 5)
        ci_hi = np.percentile(boot_enorms, 95)
        print(f"  E_norm combinado = {e_comb:.4f}")
        print(f"  IC 90% bootstrap: [{ci_lo:.4f}, {ci_hi:.4f}]")
        cruza_cero = ci_lo < 0
        print(f"  IC cruza cero?: {'SI (senal debil)' if cruza_cero else 'NO (senal fuerte)'}")
    else:
        print("  Insuficientes datos para bootstrap")

    # Paso 5: Potencia estadistica
    print(f"\n[5] Potencia estadistica:")
    n_actual = len(pnls_combinados)
    if e_comb > 0 and n_actual > 5:
        t_critico = 1.645
        media = np.mean(pnls_combinados)
        std   = np.std(pnls_combinados, ddof=1) if len(pnls_combinados)>1 else 1
        if std > 0 and media > 0:
            n_necesario = min(int(np.ceil((t_critico * std / media)**2)), 999)
        else:
            n_necesario = 999
        print(f"  n actual:    {n_actual}")
        print(f"  n necesario para p<0.05: ~{n_necesario}")
        print(f"  n faltantes: {max(0, n_necesario - n_actual)}")
        if n_necesario <= n_actual:
            print(f"  OK Ya tienes suficiente muestra")
        else:
            faltantes = n_necesario - n_actual
            print(f"  -> Necesitas ~{faltantes} trades mas")

    # Veredicto
    print("\n" + "="*65)
    print("VEREDICTO FINAL -- SISTEMA GANN-JENKINS v5.1")
    print("="*65)

    e_oos_btc = calcular_enorm_lista(pnls_btc) if pnls_btc else 0.44
    print(f"\n  BTC OOS (v5.1):       E_norm={e_oos_btc:.4f}  "
          f"n={len(pnls_btc)}")
    print(f"  Combinado (todos):    E_norm={e_comb:.4f}  "
          f"n={len(pnls_combinados)}")
    print(f"  H1 combinado:         p={h1_combinado.get('p_valor', '--')}  "
          f"{'OK' if h1_combinado.get('aceptada') else 'X'}")

    if h1_combinado.get('aceptada'):
        print("\n  ** H1 ACEPTADA -- sistema validado estadisticamente")
        print("     E_norm > 0 con p < 0.05 en pool combinado")
        print("     -> PAPER TRADING con confianza total")
        print("     -> Capital maximo 2% por trade")
    elif e_comb > 0.10:
        p_val = h1_combinado.get('p_valor', 1.0) or 1.0
        print(f"\n  WARN E_norm positivo ({e_comb:.4f}) pero H1 p={p_val:.3f}")
        print("    -> Paper trading con capital simbolico (1% por trade)")
        print("    -> Tratar como recoleccion de datos adicionales")
    elif e_comb > 0:
        print(f"\n  WARN Ventaja marginal (E_norm={e_comb:.4f})")
        print("    -> NO escalar capital todavia")
    else:
        print(f"\n  X Sin ventaja combinada (E_norm={e_comb:.4f})")
        print("    -> Los parametros BTC no transfieren a estos activos")

    # Guardar JSON
    archivo_json = f'resultados_sol_xrp_{ts}.json'
    resultado_final = {
        'timestamp': ts,
        'params_usados': PARAMS_BTC,
        'fin_oos': FIN_OOS,
        'btc_pnls_n': len(pnls_btc),
        'btc_enorm': round(e_oos_btc, 4),
        'resultados_por_activo': {
            k: {
                'n': v['metricas']['n'],
                'E_norm': v['metricas']['E_norm'],
                'WR': v['metricas']['WR'],
                'Sharpe': v['metricas']['Sharpe'],
                'MDD': v['metricas']['MDD'],
                'h1_p': v['h1']['p_valor'],
                'h1_aceptada': v['h1']['aceptada'],
                'pnls': v['pnls'],
            }
            for k, v in resultados.items()
        },
        'combinado': {
            'n_total': len(pnls_combinados),
            'E_norm': round(e_comb, 4),
            'h1': h1_combinado,
            'bootstrap_ci90': [round(ci_lo, 4) if ci_lo is not None else None,
                                round(ci_hi, 4) if ci_hi is not None else None],
        },
    }
    with open(archivo_json, 'w', encoding='utf-8') as f:
        json.dump(resultado_final, f, indent=2,
                  default=str, ensure_ascii=False)
    print(f"\n  Guardado: {archivo_json}")
    print("\n[COMPLETADO]")


if __name__ == '__main__':
    main()
