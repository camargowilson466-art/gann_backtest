"""
run_diagnostico_4h.py — Diagnostico quirurgico BTC 4H.
Prueba tres configuraciones en secuencia sin tocar OOS hasta el final.
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from itertools import product

from sistema_gann import Parametros
from simulador    import ejecutar_backtest
from calibrador   import calcular_metricas, calcular_enorm, grid_search
from reporte      import test_H1, test_H6

# ── Rutas ──────────────────────────────────────────────────────
RUTA_BTC_4H = Path(r'C:\Users\camar\datos_gann\BTCUSDT_4h_norm.csv')
RUTA_ETH_4H = Path(r'C:\Users\camar\datos_gann\ETHUSDT_4h.csv')
FIN_TRAIN   = '2021-12-31'
FIN_VAL     = '2022-12-31'

# ── Pesos base calibrados en 1D ────────────────────────────────
W1, W2, W3, W4 = 0.15, 0.20, 0.10, 0.10


def cargar(ruta, nombre):
    if not ruta.exists():
        print(f"  X {nombre}: no encontrado")
        return None
    df = pd.read_csv(ruta)
    for col in ['timestamp','open_time','date','Date']:
        if col in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(
                    df[col].astype(float), unit='ms', utc=True,
                    errors='raise')
            except:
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
    print(f"  OK {nombre}: {len(df):,} barras")
    return df


def particionar(df):
    tr = df[df['timestamp'] <= FIN_TRAIN].copy().reset_index(drop=True)
    va = df[(df['timestamp'] > FIN_TRAIN) &
            (df['timestamp'] <= FIN_VAL)].copy().reset_index(drop=True)
    te = df[df['timestamp'] > FIN_VAL].copy().reset_index(drop=True)
    return tr, va, te


def evaluar_config(nombre, params, train, val, mostrar=True):
    """Evalua una configuracion en train y val. NO toca OOS."""
    s_tr = ejecutar_backtest(train, params, verbose=False)
    s_va = ejecutar_backtest(val,   params, verbose=False)
    m_tr = calcular_metricas(s_tr)
    m_va = calcular_metricas(s_va)
    if mostrar:
        print(f"\n  [{nombre}]")
        print(f"    Train: n={m_tr['n']:3d}  E={m_tr['E_norm']:+.4f}"
              f"  WR={m_tr['WR']:.3f}")
        print(f"    Val:   n={m_va['n']:3d}  E={m_va['E_norm']:+.4f}"
              f"  WR={m_va['WR']:.3f}")
    return m_tr, m_va, s_tr, s_va


def main():
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    print("\n" + "="*65)
    print("  DIAGNOSTICO QUIRURGICO — BTC 4H")
    print(f"  {ts}")
    print("="*65)

    # ── Cargar datos ──────────────────────────────────────────
    print("\n[0] Cargando datos...")
    df_btc = cargar(RUTA_BTC_4H, 'BTC 4H')
    df_eth = cargar(RUTA_ETH_4H, 'ETH 4H')
    if df_btc is None:
        sys.exit(1)
    train, val, test = particionar(df_btc)
    print(f"  Train={len(train):,} | Val={len(val):,} | "
          f"OOS={len(test):,} barras")

    # ══════════════════════════════════════════════════════════
    # FASE 1: TEST QUIRURGICO — solo eps, todo lo demas igual
    # ══════════════════════════════════════════════════════════
    print("\n" + "-"*65)
    print("FASE 1 -- TEST DE EPS (pesos fijos, solo varia eps)")
    print("-"*65)
    print("  Referencia anterior: eps=0.025 -> 74/111 invalidaciones")

    resultados_eps = []
    for eps in [0.025, 0.03, 0.04, 0.05, 0.06, 0.08]:
        try:
            p = Parametros(w1=W1, w2=W2, w3=W3, w4=W4,
                           eps=eps, N_vref=120, N_acum=1,
                           k_cool=18, k_extreme=4.0,
                           radio_arco=360.0, escala_tf=1.0)
        except Exception as e:
            print(f"  eps={eps}: error ({e})")
            continue
        m_tr, m_va, _, _ = evaluar_config(
            f"eps={eps}", p, train, val)
        resultados_eps.append({
            'eps': eps,
            'train_n': m_tr['n'], 'train_E': m_tr['E_norm'],
            'val_n':   m_va['n'], 'val_E':   m_va['E_norm'],
        })

    print("\n  Resumen FASE 1:")
    print(f"  {'eps':>6} {'tr_n':>6} {'tr_E':>8} "
          f"{'va_n':>6} {'va_E':>8}")
    for r in resultados_eps:
        print(f"  {r['eps']:>6.3f} {r['train_n']:>6} "
              f"{r['train_E']:>8.4f} {r['val_n']:>6} "
              f"{r['val_E']:>8.4f}")

    # Mejor eps por val_E (sin tocar OOS)
    validos = [r for r in resultados_eps if r['val_n'] >= 5]
    if validos:
        mejor_eps_r = max(validos, key=lambda x: x['val_E'])
        mejor_eps = mejor_eps_r['eps']
        print(f"\n  -> Mejor eps por VAL: {mejor_eps} "
              f"(E_val={mejor_eps_r['val_E']:.4f})")
    else:
        mejor_eps = 0.04
        print(f"  -> Sin candidatos validos, usando eps=0.04")

    # ══════════════════════════════════════════════════════════
    # FASE 2: TEST SQUAREOUT ESCALADO
    # ══════════════════════════════════════════════════════════
    print("\n" + "-"*65)
    print("FASE 2 -- SQUAREOUT ESCALADO (escala_tf para 4H)")
    print("-"*65)
    print("  tau_k_4H = floor(sqrt(P0) / escala)")

    configs_escala = [
        ("escala=1 (sin cambio)", 1.0, mejor_eps),
        ("escala=6 (1D/4H)",      6.0, mejor_eps),
        ("escala=4 (intermedio)", 4.0, mejor_eps),
        ("escala=3 (suave)",      3.0, mejor_eps),
    ]

    resultados_escala = []
    for nombre, escala, eps in configs_escala:
        try:
            p = Parametros(w1=W1, w2=W2, w3=W3, w4=W4,
                           eps=eps, N_vref=120, N_acum=1,
                           k_cool=18, k_extreme=4.0,
                           radio_arco=360.0, escala_tf=escala)
        except Exception as e:
            print(f"  {nombre}: error ({e})")
            continue
        m_tr, m_va, _, _ = evaluar_config(nombre, p, train, val)
        resultados_escala.append({
            'nombre': nombre, 'escala': escala, 'eps': eps,
            'train_n': m_tr['n'], 'train_E': m_tr['E_norm'],
            'val_n':   m_va['n'], 'val_E':   m_va['E_norm'],
        })

    print("\n  Resumen FASE 2:")
    for r in resultados_escala:
        print(f"  {r['nombre']:25s} "
              f"tr_n={r['train_n']:3d} tr_E={r['train_E']:+.4f} "
              f"va_n={r['val_n']:3d} va_E={r['val_E']:+.4f}")

    # Mejor configuracion por val_E
    validos2 = [r for r in resultados_escala if r['val_n'] >= 5]
    if validos2:
        mejor = max(validos2, key=lambda x: x['val_E'])
        mejor_escala = mejor['escala']
        mejor_eps_f  = mejor['eps']
        print(f"\n  -> Mejor config: escala={mejor_escala} "
              f"eps={mejor_eps_f} (E_val={mejor['val_E']:.4f})")
    else:
        mejor_escala = 6.0
        mejor_eps_f  = mejor_eps
        print(f"  -> Sin candidatos, usando escala=6.0 eps={mejor_eps}")

    # ══════════════════════════════════════════════════════════
    # FASE 3: GRID SEARCH 4H (si las fases anteriores no resuelven)
    # ══════════════════════════════════════════════════════════
    mejor_val_E = max(
        (r['val_E'] for r in resultados_escala if r['val_n'] >= 5),
        default=-1.0
    )

    if mejor_val_E < 0.05:
        print("\n" + "-"*65)
        print("FASE 3 -- GRID SEARCH COMPLETO 4H")
        print("-"*65)
        print("  Las fases 1-2 no producen E_val > 0.05")
        print("  Recalibrando pesos especificamente para 4H...")
        print("  (puede tardar 20-40 minutos)\n")

        opciones_w   = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
        opciones_eps = [0.03, 0.04, 0.05, 0.06]

        try:
            from tqdm import tqdm
            HAS_TQDM = True
        except:
            HAS_TQDM = False

        combis = []
        for w2, w1, w3, w4 in product(opciones_w, repeat=4):
            if w2 > w1 >= w3 >= w4:
                if 0.40 <= (w1+w2+w3+w4) <= 1.0:
                    combis.append((w1, w2, w3, w4))

        print(f"  Combinaciones: {len(combis)} pesos "
              f"x {len(opciones_eps)} eps "
              f"x 2 escalas = "
              f"{len(combis)*len(opciones_eps)*2} iteraciones")

        mejor_E4h    = -2.0
        mejor_params = None
        top_results  = []

        iterador = tqdm(combis, desc='Grid 4H') if HAS_TQDM else combis

        for (w1, w2, w3, w4) in iterador:
            for eps in opciones_eps:
                for escala in [3.0, 6.0]:
                    try:
                        p = Parametros(
                            w1=w1, w2=w2, w3=w3, w4=w4,
                            eps=eps, N_vref=120, N_acum=1,
                            k_cool=18, k_extreme=4.0,
                            radio_arco=360.0, escala_tf=escala
                        )
                    except:
                        continue
                    s_tr = ejecutar_backtest(train, p, verbose=False)
                    s_va = ejecutar_backtest(val,   p, verbose=False)
                    E_va = calcular_enorm(s_va)
                    n_va = len(s_va)
                    if E_va > mejor_E4h and n_va >= 5:
                        mejor_E4h    = E_va
                        mejor_params = p
                    top_results.append({
                        'w1':w1,'w2':w2,'w3':w3,'w4':w4,
                        'eps':eps,'escala':escala,
                        'val_E':E_va,'val_n':n_va
                    })

        if mejor_params is None:
            mejor_params = Parametros(
                w1=W1, w2=W2, w3=W3, w4=W4,
                eps=0.04, N_vref=120, N_acum=1,
                k_cool=18, k_extreme=4.0,
                radio_arco=360.0, escala_tf=6.0
            )

        top5 = sorted(top_results,
                      key=lambda x: x['val_E'],
                      reverse=True)[:5]
        print(f"\n  Top 5 combinaciones 4H (por E_val):")
        print(f"  {'w1':>5}{'w2':>5}{'w3':>5}{'w4':>5}"
              f"{'eps':>6}{'esc':>5}{'E_val':>8}{'n_val':>6}")
        for r in top5:
            print(f"  {r['w1']:>5.2f}{r['w2']:>5.2f}"
                  f"{r['w3']:>5.2f}{r['w4']:>5.2f}"
                  f"{r['eps']:>6.3f}{r['escala']:>5.1f}"
                  f"{r['val_E']:>8.4f}{r['val_n']:>6}")

        params_finales = mejor_params
        print(f"\n  Parametros seleccionados para OOS:")
        print(f"  w1={params_finales.w1} w2={params_finales.w2} "
              f"w3={params_finales.w3} w4={params_finales.w4}")
        print(f"  eps={params_finales.eps} "
              f"escala_tf={params_finales.escala_tf}")

    else:
        print(f"\n  FASE 3 omitida -- FASE 1-2 produce E_val={mejor_val_E:.4f}")
        params_finales = Parametros(
            w1=W1, w2=W2, w3=W3, w4=W4,
            eps=mejor_eps_f, N_vref=120, N_acum=1,
            k_cool=18, k_extreme=4.0,
            radio_arco=360.0, escala_tf=mejor_escala
        )

    # ══════════════════════════════════════════════════════════
    # EVALUACION OOS FINAL — una sola vez con params_finales
    # ══════════════════════════════════════════════════════════
    print("\n" + "-"*65)
    print("EVALUACION OOS FINAL — una sola ejecucion")
    print("-"*65)
    print("  ADVERTENCIA: este es el test definitivo.")
    print("  Los parametros NO se modificaran despues de ver este resultado.")

    senales_oos = ejecutar_backtest(test, params_finales, verbose=False)
    m_oos = calcular_metricas(senales_oos)

    pnls   = [s.pnl_pct for s in senales_oos]
    causas = {}
    for s in senales_oos:
        causas[s.causa_salida] = causas.get(s.causa_salida, 0) + 1

    print(f"\n  OOS: n={m_oos['n']} senales")
    print(f"  E_norm = {m_oos['E_norm']}")
    print(f"  Sharpe = {m_oos['Sharpe']}")
    print(f"  MDD    = {m_oos['MDD']}")
    print(f"  WR     = {m_oos['WR']}")
    print(f"  Causas de salida: {causas}")

    # H1 sobre OOS
    h1 = test_H1(senales_oos)
    print(f"\n  H1: p={h1.get('p_valor')} "
          f"{'OK' if h1.get('aceptada') else 'FAIL'}")
    print(f"  H6: w2({params_finales.w2})>w1({params_finales.w1}) "
          f"{'OK' if params_finales.w2>params_finales.w1 else 'FAIL'}")

    # Comparacion de invalidaciones
    n_inv = causas.get('INVALIDACION', 0)
    pct_inv = n_inv / max(m_oos['n'], 1) * 100
    print(f"\n  Invalidaciones: {n_inv}/{m_oos['n']} "
          f"({pct_inv:.0f}%) -- anterior era 67%")
    if pct_inv < 50:
        print("  OK Stop mejorado -- menos expulsiones por ruido")
    else:
        print("  WARN Stop sigue siendo agresivo -- revisar eps o escala")

    # ETH 4H con params_finales
    if df_eth is not None:
        print(f"\n  Validacion cruzada ETH 4H con mismos params...")
        _, _, eth_oos = particionar(df_eth)
        if len(eth_oos) > 100:
            s_eth = ejecutar_backtest(eth_oos, params_finales,
                                      verbose=False)
            m_eth = calcular_metricas(s_eth)
            print(f"  ETH OOS: n={m_eth['n']} | "
                  f"E_norm={m_eth['E_norm']}")

    # Veredicto
    E  = m_oos.get('E_norm', -1)
    SR = m_oos.get('Sharpe', 0)
    MD = m_oos.get('MDD', -1)
    n  = m_oos.get('n', 0)

    print("\n" + "="*65)
    print("  VEREDICTO FINAL 4H")
    print("="*65)
    if E > 0.10 and SR > 0.5 and MD > -0.40:
        if h1.get('p_valor', 1) < 0.05:
            print(f"  ** SISTEMA VALIDADO CON SIGNIFICANCIA ESTADISTICA")
            print(f"     -> Paper trading con confianza")
        else:
            print(f"  * SISTEMA OPERATIVO -- ventaja positiva")
            print(f"    -> H1 no significativa (n={n} trades)")
            if n < 100:
                print("    -> Necesita mas trades para H1. "
                      "Paper trading con capital minimo.")
    elif E > 0:
        print(f"  VENTAJA MARGINAL (E={E:.4f})")
        if n < 100:
            print(f"    -> Muestra insuficiente ({n} trades)")
        else:
            print(f"    -> Debajo del umbral 0.10")
            print(f"    -> Analizar Jenkins caps 8,9,11,12")
    else:
        print(f"  SIN VENTAJA EN 4H")
        print(f"    -> El frame temporal 4H no es compatible")
        print(f"    -> Opcion: operar 1D con mas activos (SOL, XRP)")
        print(f"    -> ETH 4H sigue siendo candidato con recalibracion")

    # Guardar JSON
    archivo = f'resultados_diagnostico_4h_{ts}.json'
    with open(archivo, 'w') as f:
        json.dump({
            'timestamp': ts,
            'fase_ejecutada': '1+2' if mejor_val_E >= 0.05 else '1+2+3',
            'params_finales': {
                'w1': params_finales.w1, 'w2': params_finales.w2,
                'w3': params_finales.w3, 'w4': params_finales.w4,
                'eps': params_finales.eps,
                'escala_tf': params_finales.escala_tf,
                'N_vref': params_finales.N_vref,
            },
            'resultados_eps':    resultados_eps,
            'resultados_escala': resultados_escala,
            'oos': m_oos,
            'oos_causas': causas,
            'oos_pnls': [round(p,4) for p in pnls],
            'h1': h1,
        }, f, indent=2, default=str)
    print(f"\n  JSON: {archivo}")
    print("[DIAGNOSTICO 4H COMPLETADO]")


if __name__ == '__main__':
    main()
