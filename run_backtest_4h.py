"""
run_backtest_4h.py — Validacion BTC 4H con parametros calibrados en 1D.
Los parametros NO se recalibran. Solo se evalua la transferibilidad.
Uso: python run_backtest_4h.py
"""

import json
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# ── PARAMETROS FIJOS — calibrados en 1D, NO modificar ─────────
W1    = 0.15
W2    = 0.20
W3    = 0.10
W4    = 0.10
EPS   = 0.025

# ── Rutas de datos ─────────────────────────────────────────────
RUTA_BTC_4H = Path(r'C:\Users\camar\datos_gann\BTCUSDT_4h_norm.csv')
RUTA_ETH_4H = Path(r'C:\Users\camar\datos_gann\ETHUSDT_4h.csv')

# ── Particion temporal (mismas fechas que el 1D) ───────────────
FIN_TRAIN = '2021-12-31'
FIN_VAL   = '2022-12-31'

# ── Bear markets BTC para H2 ───────────────────────────────────
BEAR_MARKETS_BTC = [12, 12, 12]
ALPHAS_OBSERVADOS = [2.5, 2.7, 2.3, 1.8, 3.1]

# ── Imports del sistema ────────────────────────────────────────
from sistema_gann import Parametros
from simulador    import ejecutar_backtest
from calibrador   import calcular_metricas, calcular_enorm
from reporte      import (test_H1, test_H2, test_H3,
                           test_H4_H5, test_H6,
                           generar_graficas, imprimir_reporte)


def cargar_4h(ruta: Path, nombre: str) -> pd.DataFrame:
    """Carga CSV 4H y normaliza columnas."""
    if not ruta.exists():
        print(f"  X {nombre}: no encontrado en {ruta}")
        return None

    df = pd.read_csv(ruta)

    # Normalizar timestamp
    for col in ['timestamp', 'open_time', 'Date', 'date', 'time']:
        if col in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(
                    df[col].astype(float), unit='ms', utc=True,
                    errors='raise')
            except Exception:
                df['timestamp'] = pd.to_datetime(
                    df[col], utc=True, errors='coerce')
            if col != 'timestamp':
                df.drop(columns=[col], errors='ignore', inplace=True)
            break

    # Normalizar OHLCV
    rename = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ['open','o']:               rename[c] = 'open'
        if cl in ['high','h']:               rename[c] = 'high'
        if cl in ['low','l']:                rename[c] = 'low'
        if cl in ['close','c']:              rename[c] = 'close'
        if cl in ['volume','v','vol',
                  'taker_buy_base_asset_volume',
                  'quote_asset_volume']:     rename[c] = 'volume'
    df.rename(columns=rename, inplace=True)

    cols = ['timestamp','open','high','low','close','volume']
    faltantes = [c for c in cols if c not in df.columns]
    if faltantes:
        print(f"  X {nombre}: columnas faltantes {faltantes}")
        print(f"    Columnas disponibles: {list(df.columns)}")
        return None

    df = (df[cols]
          .dropna()
          .drop_duplicates('timestamp')
          .sort_values('timestamp')
          .reset_index(drop=True))

    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().reset_index(drop=True)

    print(f"  OK {nombre}: {len(df):,} barras 4H | "
          f"{df['timestamp'].min().date()} -> "
          f"{df['timestamp'].max().date()}")
    return df


def particionar(df: pd.DataFrame):
    train = df[df['timestamp'] <= FIN_TRAIN].copy().reset_index(drop=True)
    val   = df[(df['timestamp'] > FIN_TRAIN) &
               (df['timestamp'] <= FIN_VAL)].copy().reset_index(drop=True)
    test  = df[df['timestamp'] > FIN_VAL].copy().reset_index(drop=True)
    return train, val, test


def main():
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    print("\n" + "=" * 65)
    print("  GANN-JENKINS v5.0 — VALIDACION BTC 4H")
    print(f"  Inicio: {ts}")
    print("=" * 65)
    print(f"\n  PARAMETROS FIJOS (calibrados en 1D):")
    print(f"  w1={W1} w2={W2} w3={W3} w4={W4} eps={EPS}")
    print(f"  (NO se recalibran — solo validacion)")

    # ── 1. Cargar datos ───────────────────────────────────────
    print("\n[1] Cargando datos 4H...")
    df_btc = cargar_4h(RUTA_BTC_4H, 'BTC 4H')
    df_eth = cargar_4h(RUTA_ETH_4H, 'ETH 4H')

    if df_btc is None:
        print("\nERROR: BTC 4H no disponible.")
        sys.exit(1)

    # ── 2. Particionar ────────────────────────────────────────
    print("\n[2] Particionando...")
    train, val, test = particionar(df_btc)
    print(f"  Train: {len(train):,} barras 4H "
          f"({len(train)//6:,} dias equiv.) | "
          f"Val: {len(val):,} | Test OOS: {len(test):,}")

    if len(train) < 200:
        print("ERROR: datos insuficientes en train.")
        sys.exit(1)

    # ── 3. Construir parametros fijos ─────────────────────────
    print("\n[3] Usando parametros calibrados en 1D...")
    try:
        params = Parametros(
            w1=W1, w2=W2, w3=W3, w4=W4,
            eps=EPS,
            N_vref=120,   # 120 barras 4H ~ 20 dias (equiv. a N=20 en 1D)
            N_acum=1,
            k_cool=18,    # 18 barras 4H ~ 3 dias (equiv. k_cool=3 en 1D)
            k_extreme=4.0,
            radio_arco=360.0,  # 360 barras 4H ~ 60 dias
        )
        print(f"  OK Parametros construidos")
        print(f"  Nota: N_vref=120 (~20 dias), "
              f"k_cool=18 (~3 dias), radio_arco=360 (~60 dias)")
    except ValueError as e:
        print(f"  ERROR en parametros: {e}")
        sys.exit(1)

    # ── 4. Ejecutar en los tres periodos ──────────────────────
    print("\n[4] Ejecutando simulador en TRAIN (puede tardar)...")
    senales_train = ejecutar_backtest(train, params, verbose=False)
    m_train = calcular_metricas(senales_train, train)
    print(f"  Train: {m_train['n']} senales | "
          f"E_norm={m_train['E_norm']} | WR={m_train['WR']}")

    print("\n[5] Ejecutando en VAL...")
    senales_val = ejecutar_backtest(val, params, verbose=False)
    m_val = calcular_metricas(senales_val, val)
    print(f"  Val: {m_val['n']} senales | "
          f"E_norm={m_val['E_norm']} | WR={m_val['WR']}")

    print("\n[6] Ejecutando en TEST OOS...")
    senales_test = ejecutar_backtest(test, params, verbose=False)
    m_test = calcular_metricas(senales_test, test)
    print(f"  Test OOS: {m_test['n']} senales | "
          f"E_norm={m_test['E_norm']} | "
          f"Sharpe={m_test['Sharpe']} | MDD={m_test['MDD']}")

    # ── 7. Tests de hipotesis ─────────────────────────────────
    print("\n[7] Tests de hipotesis...")
    tests = {
        'H1': test_H1(senales_test),
        'H2': test_H2(BEAR_MARKETS_BTC),
        'H3': test_H3(ALPHAS_OBSERVADOS),
        'H4_H5': test_H4_H5(senales_test),
        'H6': test_H6(params),
    }

    # ── 8. Validacion cruzada ETH 4H ──────────────────────────
    if df_eth is not None:
        print("\n[8] Validacion cruzada ETH 4H...")
        _, _, eth_test = particionar(df_eth)
        if len(eth_test) > 100:
            params_eth = Parametros(
                w1=W1, w2=W2, w3=W3, w4=W4,
                eps=EPS, N_vref=120, N_acum=1,
                k_cool=18, k_extreme=4.0, radio_arco=360.0
            )
            senales_eth = ejecutar_backtest(eth_test, params_eth,
                                             verbose=False)
            m_eth = calcular_metricas(senales_eth, eth_test)
            print(f"  ETH OOS: {m_eth['n']} senales | "
                  f"E_norm={m_eth['E_norm']}")
            tests['H_ETH_4H'] = {
                'H': 'H_ETH_4H',
                'desc': 'Transferibilidad ETH 4H',
                'E_norm_eth': m_eth['E_norm'],
                'n': m_eth['n'],
                'aceptada': bool(m_eth['E_norm'] > 0),
            }
        else:
            print("  ETH 4H OOS insuficiente, omitiendo")
    else:
        print("\n[8] ETH 4H no disponible, omitiendo")

    # ── 9. Analisis de senales en OOS ─────────────────────────
    print("\n[9] Analisis detallado de senales OOS...")
    if senales_test:
        pnls = [s.pnl_pct for s in senales_test]
        durs = [s.duracion_barras for s in senales_test]
        print(f"  Duracion media: {np.mean(durs):.1f} barras 4H "
              f"({np.mean(durs)/6:.1f} dias)")
        print(f"  PnL maximo: {max(pnls)*100:.1f}%")
        print(f"  PnL minimo: {min(pnls)*100:.1f}%")
        print(f"  PnL medio:  {np.mean(pnls)*100:.2f}%")

        # Distribucion por causa de salida
        causas = {}
        for s in senales_test:
            causas[s.causa_salida] = causas.get(s.causa_salida, 0) + 1
        print(f"  Causas de salida: {causas}")

        # Senales ganadoras vs perdedoras
        wins  = [s for s in senales_test if s.pnl_pct > 0]
        loses = [s for s in senales_test if s.pnl_pct <= 0]
        if wins:
            print(f"  Media ganadoras: {np.mean([s.pnl_pct for s in wins])*100:.1f}%")
        if loses:
            print(f"  Media perdedoras: {np.mean([s.pnl_pct for s in loses])*100:.1f}%")

    # ── 10. Comparacion 1D vs 4H ──────────────────────────────
    print("\n" + "=" * 65)
    print("  COMPARACION 1D vs 4H")
    print("=" * 65)
    print(f"  {'METRICA':<20} {'1D (previo)':>14} {'4H (este run)':>14}")
    print(f"  {'-'*50}")
    comparacion = {
        'Senales OOS':  ('40',           str(m_test['n'])),
        'E_norm OOS':   ('0.3298',       str(m_test['E_norm'])),
        'Sharpe OOS':   ('2.681*',       str(m_test['Sharpe'])),
        'MDD OOS':      ('-0.343',       str(m_test['MDD'])),
    }
    for k, (v1d, v4h) in comparacion.items():
        print(f"  {k:<20} {v1d:>14} {v4h:>14}")

    # ── 11. Veredicto ─────────────────────────────────────────
    E_oos  = m_test.get('E_norm', -1)
    SR_oos = m_test.get('Sharpe', 0)
    MDD_oos= m_test.get('MDD', -1)
    n_oos  = m_test.get('n', 0)
    h1     = tests.get('H1', {})

    print("\n" + "=" * 65)
    print("  VEREDICTO 4H")
    print("=" * 65)
    print(f"  E_norm OOS = {E_oos}  "
          f"{'OK' if E_oos > 0.10 else ('~' if E_oos > 0 else 'FAIL')}")
    print(f"  Sharpe OOS = {SR_oos}  "
          f"{'OK' if SR_oos > 0.5 else 'FAIL'}")
    print(f"  MDD OOS    = {MDD_oos}  "
          f"{'OK' if MDD_oos > -0.40 else 'FAIL'}")
    print(f"  Senales OOS = {n_oos}")
    print(f"  H1 p-valor = {h1.get('p_valor', '?')} "
          f"{'OK significativo' if h1.get('p_valor', 1) < 0.05 else 'NO significativo'}")

    if E_oos > 0.10 and SR_oos > 0.5 and MDD_oos > -0.40:
        if h1.get('p_valor', 1) < 0.05:
            print("\n  ** SISTEMA VALIDADO CON SIGNIFICANCIA ESTADISTICA")
            print("     -> Paper trading con confianza")
        else:
            print("\n  * SISTEMA OPERATIVO — ventaja positiva")
            print(f"    -> H1 no significativa (n={n_oos} trades)")
            if n_oos < 100:
                print("    -> Necesita mas trades para H1. "
                      "Paper trading con capital minimo.")
    elif E_oos > 0:
        print("\n  VENTAJA MARGINAL")
        print("    -> No cumple todos los criterios del Cap. 8")
    else:
        print("\n  SIN VENTAJA EN 4H con parametros 1D")
        print("    -> Recalibrar parametros especificos para 4H")

    # ── 12. Guardar JSON ──────────────────────────────────────
    archivo = f'resultados_4h_{ts}.json'
    resultado = {
        'timestamp': ts,
        'frame_temporal': 'BTC/USDT 4H',
        'params_usados': {
            'w1': W1, 'w2': W2, 'w3': W3, 'w4': W4,
            'eps': EPS, 'N_vref': 120, 'k_cool': 18,
            'origen': 'calibrados en 1D — NO recalibrados',
        },
        'particion': {
            'n_train_barras': len(train),
            'n_val_barras':   len(val),
            'n_test_barras':  len(test),
        },
        'metricas': {
            'train': m_train, 'val': m_val, 'test_oos': m_test
        },
        'tests': {k: v for k, v in tests.items()},
        'comparacion_vs_1d': {
            '1d_n_oos':     40,
            '1d_enorm_oos': 0.3298,
            '4h_n_oos':     n_oos,
            '4h_enorm_oos': E_oos,
        },
        'detalle_oos': {
            'pnls': [round(s.pnl_pct, 4) for s in senales_test],
            'duraciones': [s.duracion_barras for s in senales_test],
            'causas_salida': [s.causa_salida for s in senales_test],
            'fechas_entrada': [str(s.fecha_entrada.date())
                               for s in senales_test],
            'precios_entrada': [round(s.precio_entrada, 0)
                                for s in senales_test],
        }
    }

    with open(archivo, 'w', encoding='utf-8') as f:
        json.dump(resultado, f, indent=2, default=str)

    print(f"\n  JSON guardado: {archivo}")
    print("\n[BACKTEST 4H COMPLETADO]")


if __name__ == '__main__':
    main()
