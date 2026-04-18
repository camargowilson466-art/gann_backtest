"""
run_backtest.py — Punto de entrada único del Sistema Gann-Jenkins v5.0.
Uso: python run_backtest.py

Ajusta RUTAS_DATOS si tus archivos están en otra carpeta.
"""

import json
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# ── Ajusta estas rutas si es necesario ───────────────────────
RUTAS_DATOS = {
    'BTC_1D': Path(r'C:\Users\camar\datos_gann\BTCUSDT_1d_norm.csv'),
    'BTC_4H': Path(r'C:\Users\camar\datos_gann\BTCUSDT_4h_norm.csv'),
    'ETH_1D': Path(r'C:\Users\camar\datos_gann\ETHUSDT_1d.csv'),
    'ETH_4H': Path(r'C:\Users\camar\datos_gann\ETHUSDT_4h.csv'),
}

# ── Partición temporal (Cap. 8) ───────────────────────────────
FIN_TRAIN = '2021-12-31'
FIN_VAL   = '2022-12-31'
# Post-2022 → Test OOS (nunca se usa para calibrar)

# ── Bear markets BTC observados para H2 (en meses) ───────────
BEAR_MARKETS_BTC = [12, 12, 12]   # 2015, 2018, 2022

# ── Movimientos post-acumulación para H3 (alpha = ΔP_mov/ΔP_acum)
ALPHAS_OBSERVADOS = [2.5, 2.7, 2.3, 1.8, 3.1]  # casos documentados

# ═════════════════════════════════════════════════════════════
#  IMPORTS DEL SISTEMA
# ═════════════════════════════════════════════════════════════

from sistema_gann import Parametros
from simulador    import ejecutar_backtest
from calibrador   import (grid_search, calcular_metricas,
                           validacion_cruzada_temporal)
from reporte      import (test_H1, test_H2, test_H3, test_H4_H5,
                           test_H6, generar_graficas, imprimir_reporte)


# ═════════════════════════════════════════════════════════════
#  UTILIDADES
# ═════════════════════════════════════════════════════════════

def cargar(ruta: Path, nombre: str) -> pd.DataFrame:
    """Carga y normaliza un CSV OHLCV."""
    if not ruta.exists():
        # Intentar sin sufijo _norm
        alt = ruta.parent / ruta.name.replace('_norm', '')
        if alt.exists():
            ruta = alt
        else:
            print(f"  ✗ {nombre}: no encontrado en {ruta}")
            return None

    df = pd.read_csv(ruta)

    # Normalizar columna de tiempo
    for col in ['timestamp', 'open_time', 'Date', 'date',
                'time', 'Open time']:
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

    # Normalizar nombres de columnas OHLCV
    rename = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ['open','o']:    rename[c] = 'open'
        if cl in ['high','h']:    rename[c] = 'high'
        if cl in ['low','l']:     rename[c] = 'low'
        if cl in ['close','c']:   rename[c] = 'close'
        if cl in ['volume','v',
                  'vol','taker_buy_base_asset_volume',
                  'quote_asset_volume']: rename[c] = 'volume'
    df.rename(columns=rename, inplace=True)

    cols = ['timestamp','open','high','low','close','volume']
    faltantes = [c for c in cols if c not in df.columns]
    if faltantes:
        print(f"  ✗ {nombre}: columnas faltantes {faltantes} "
              f"(tiene: {list(df.columns)})")
        return None

    df = (df[cols]
          .dropna()
          .drop_duplicates('timestamp')
          .sort_values('timestamp')
          .reset_index(drop=True))

    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().reset_index(drop=True)

    print(f"  ✓ {nombre}: {len(df):,} barras | "
          f"{df['timestamp'].min().date()} → "
          f"{df['timestamp'].max().date()}")
    return df


def particionar(df: pd.DataFrame):
    """Split en train / val / test."""
    train = df[df['timestamp'] <= FIN_TRAIN].copy().reset_index(drop=True)
    val   = df[(df['timestamp'] > FIN_TRAIN) &
               (df['timestamp'] <= FIN_VAL)].copy().reset_index(drop=True)
    test  = df[df['timestamp'] > FIN_VAL].copy().reset_index(drop=True)
    return train, val, test


# ═════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════

def main():
    ts_inicio = datetime.now().strftime('%Y%m%d_%H%M%S')
    print("\n" + "=" * 65)
    print("  SISTEMA GANN-JENKINS v5.0 — BACKTEST COMPLETO")
    print(f"  Inicio: {ts_inicio}")
    print("=" * 65)

    # ─── 1. Cargar datos ─────────────────────────────────────
    print("\n[1] Cargando datasets...")
    datasets = {}
    for nombre, ruta in RUTAS_DATOS.items():
        df = cargar(ruta, nombre)
        if df is not None:
            datasets[nombre] = df

    if 'BTC_1D' not in datasets:
        print("\nERROR: BTC_1D es indispensable. Verifica la ruta.")
        print(f"  Ruta buscada: {RUTAS_DATOS['BTC_1D']}")
        sys.exit(1)

    df_btc = datasets['BTC_1D']
    df_eth = datasets.get('ETH_1D')

    # ─── 2. Particionar ──────────────────────────────────────
    print("\n[2] Particionando datos...")
    train, val, test = particionar(df_btc)
    print(f"  Train: {len(train):,} | Val: {len(val):,} | "
          f"Test OOS: {len(test):,}")

    if len(train) < 100:
        print("ERROR: datos de entrenamiento insuficientes.")
        sys.exit(1)

    # ─── 3. Calibración (grid search en TRAIN) ────────────────
    print("\n[3] Calibrando parámetros (grid search en TRAIN)...")
    print("    Esto puede tardar 5-15 minutos...\n")

    res_grid = grid_search(train, verbose=True)
    params_opt = res_grid['mejor_params']

    print(f"\n  ✓ Calibración completa.")
    print(f"    Mejor E_norm train: {res_grid['mejor_enorm']:.4f}")
    print(f"    Parámetros: w1={params_opt.w1} w2={params_opt.w2} "
          f"w3={params_opt.w3} w4={params_opt.w4} eps={params_opt.eps}")

    # ─── 4. Validación cruzada temporal ──────────────────────
    print("\n[4] Validación cruzada temporal (5-fold)...")
    vc = validacion_cruzada_temporal(train, params_opt, n_folds=5)
    print(f"  E_norm por fold: {vc['enorms_por_fold']}")
    print(f"  Media: {vc['media']} ± {vc['std']}")
    print(f"  Folds positivos: {vc['folds_positivos']}/{vc['n_folds']} "
          f"{'✓ Robusto' if vc['robusto'] else '✗ Frágil'}")

    # ─── 5. Verificar en validación ──────────────────────────
    print("\n[5] Verificando en VAL...")
    senales_val = ejecutar_backtest(val, params_opt)
    m_val = calcular_metricas(senales_val, val)
    print(f"  E_norm VAL: {m_val['E_norm']} | "
          f"n={m_val['n']} señales")

    if m_val['E_norm'] < -0.20:
        print("  ADVERTENCIA: E_norm muy negativo en validacion.")
        print("    Posible sobreajuste en entrenamiento.")
        print("    Continuando automaticamente con OOS...")

    # ─── 6. Evaluación OOS ───────────────────────────────────
    print("\n[6] Evaluación OOS (solo se ejecuta UNA vez)...")
    senales_train = ejecutar_backtest(train, params_opt)
    senales_test  = ejecutar_backtest(test,  params_opt)

    m_train = calcular_metricas(senales_train, train)
    m_test  = calcular_metricas(senales_test,  test)

    # ─── 7. Tests de hipótesis ───────────────────────────────
    print("\n[7] Ejecutando tests de hipótesis...")
    tests = {
        'H1': test_H1(senales_test),
        'H2': test_H2(BEAR_MARKETS_BTC),
        'H3': test_H3(ALPHAS_OBSERVADOS),
        'H4_H5': test_H4_H5(senales_test),
        'H6': test_H6(params_opt),
    }

    # ─── 8. Validación cruzada en ETH (si disponible) ────────
    if df_eth is not None:
        print("\n[8] Validación cruzada en ETH...")
        _, _, eth_test = particionar(df_eth)
        if len(eth_test) > 50:
            senales_eth = ejecutar_backtest(eth_test, params_opt)
            m_eth = calcular_metricas(senales_eth, eth_test)
            print(f"  ETH OOS — E_norm: {m_eth['E_norm']} "
                  f"| n={m_eth['n']}")
            tests['H_ETH_cross'] = {
                'H': 'H_ETH', 'desc': 'Transferibilidad a ETH',
                'E_norm_eth': m_eth['E_norm'],
                'aceptada': bool(m_eth['E_norm'] > 0),
            }
    else:
        print("\n[8] ETH no disponible — omitiendo validación cruzada")

    # ─── 9. Reporte visual ────────────────────────────────────
    print("\n[9] Generando gráficas...")
    ruta_png = f'reporte_backtest_{ts_inicio}.png'
    try:
        generar_graficas(
            senales_train, senales_val, senales_test,
            m_train, m_val, m_test, ruta_salida=ruta_png
        )
    except Exception as e:
        print(f"  Aviso: no se pudo generar gráfica ({e})")

    # ─── 10. Reporte en consola ───────────────────────────────
    imprimir_reporte(m_train, m_val, m_test,
                     params_opt, tests, res_grid['top20'])

    # ─── 11. Guardar JSON ─────────────────────────────────────
    archivo_json = f'resultados_backtest_{ts_inicio}.json'
    resultado_completo = {
        'timestamp': ts_inicio,
        'instrumento_principal': 'BTC/USDT 1D',
        'particion': {
            'train': f"hasta {FIN_TRAIN}",
            'val':   f"{FIN_TRAIN} → {FIN_VAL}",
            'test':  f"desde {FIN_VAL}",
        },
        'n_barras': {
            'train': len(train), 'val': len(val), 'test': len(test)
        },
        'params_optimos': {
            'w1': params_opt.w1, 'w2': params_opt.w2,
            'w3': params_opt.w3, 'w4': params_opt.w4,
            'eps': params_opt.eps, 'N_vref': params_opt.N_vref,
            'modo_stop': params_opt.modo_stop,
        },
        'metricas': {
            'train': m_train, 'val': m_val, 'test_oos': m_test
        },
        'validacion_cruzada': vc,
        'tests_hipotesis': {k: v for k, v in tests.items()},
        'top20_combinaciones': res_grid['top20'],
        'n_combinaciones_evaluadas': res_grid['n_evaluados'],
    }

    with open(archivo_json, 'w', encoding='utf-8') as f:
        json.dump(resultado_completo, f, indent=2,
                  default=str, ensure_ascii=False)

    print(f"\n  Resultados guardados: {archivo_json}")
    print(f"  Gráfica guardada:     {ruta_png}")
    print("\n[BACKTEST COMPLETADO]")


if __name__ == '__main__':
    main()
