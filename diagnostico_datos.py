# diagnostico_datos.py
# Busca datos existentes en la máquina local y reporta qué falta

import os
import glob
import pandas as pd
from pathlib import Path

print("=" * 60)
print("DIAGNÓSTICO DE DATOS — SISTEMA GANN-JENKINS")
print("=" * 60)

# ── 1. Buscar archivos CSV/Excel con datos OHLCV ──────────────
extensiones = ['*.csv', '*.xlsx', '*.xls', '*.parquet', '*.json']
carpetas_busqueda = [
    Path.home() / 'Downloads',
    Path.home() / 'Documents',
    Path.home() / 'Desktop',
    Path.cwd(),
    Path.cwd().parent,
]

archivos_encontrados = []
for carpeta in carpetas_busqueda:
    if carpeta.exists():
        for ext in extensiones:
            archivos_encontrados.extend(glob.glob(str(carpeta / '**' / ext),
                                                   recursive=True))

print(f"\n[1] Archivos de datos encontrados ({len(archivos_encontrados)}):")
candidatos = []
for f in archivos_encontrados:
    nombre = os.path.basename(f).lower()
    if any(kw in nombre for kw in ['btc', 'eth', 'xrp', 'sol', 'binance',
                                    'crypto', 'ohlc', 'kline', 'candle',
                                    'bitcoin', 'ethereum']):
        print(f"  ✓ {f}")
        candidatos.append(f)

if not candidatos:
    print("  (ningún archivo de crypto encontrado)")

# ── 2. Para cada candidato, mostrar rango de fechas ───────────
print(f"\n[2] Rango de fechas en archivos candidatos:")
datos_disponibles = {}
for f in candidatos[:10]:  # máximo 10 para no saturar
    try:
        ext = os.path.splitext(f)[1].lower()
        if ext == '.csv':
            df = pd.read_csv(f, nrows=5)
            df_last = pd.read_csv(f)
        elif ext in ['.xlsx', '.xls']:
            df = pd.read_excel(f, nrows=5)
            df_last = pd.read_excel(f)
        else:
            continue

        # Buscar columna de fecha
        col_fecha = None
        for col in df.columns:
            if any(kw in col.lower() for kw in
                   ['date', 'time', 'fecha', 'timestamp', 'open_time']):
                col_fecha = col
                break

        if col_fecha:
            df_last[col_fecha] = pd.to_datetime(df_last[col_fecha],
                                                 unit='ms',
                                                 errors='coerce')
            if df_last[col_fecha].isna().all():
                df_last[col_fecha] = pd.to_datetime(df_last[col_fecha],
                                                     errors='coerce')

            fecha_min = df_last[col_fecha].min()
            fecha_max = df_last[col_fecha].max()
            n_filas = len(df_last)
            print(f"  {os.path.basename(f)}")
            print(f"    Filas: {n_filas:,} | "
                  f"Desde: {fecha_min} | Hasta: {fecha_max}")
            datos_disponibles[f] = {
                'desde': fecha_min,
                'hasta': fecha_max,
                'filas': n_filas
            }
    except Exception as e:
        print(f"  {os.path.basename(f)}: error al leer ({e})")

# ── 3. Evaluar qué falta ──────────────────────────────────────
print(f"\n[3] Lo que necesita el backtest:")
print(f"  • BTC/USDT diario: 01/01/2017 → hoy (≈ {365*8:,} barras)")
print(f"  • ETH/USDT diario: 01/01/2018 → hoy (≈ {365*7:,} barras)")
print(f"  • BTC/USDT 4h:     01/01/2019 → hoy (≈ {6*365*6:,} barras)")
print(f"  • ETH/USDT 4h:     01/01/2019 → hoy (≈ {6*365*6:,} barras)")

print(f"\n[4] Librerías disponibles:")
for lib in ['ccxt', 'yfinance', 'pandas', 'numpy', 'scipy',
            'matplotlib', 'seaborn', 'tqdm']:
    try:
        __import__(lib)
        print(f"  ✓ {lib}")
    except ImportError:
        print(f"  ✗ {lib} — NO instalado")

print("\n[FIN DIAGNÓSTICO]")
print("Comparte este output completo antes de continuar.")
