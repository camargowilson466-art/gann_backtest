# diagnostico_datos_v2.py — versión optimizada
import os, glob, sys
import pandas as pd
from pathlib import Path

print("=" * 60)
print("DIAGNOSTICO DE DATOS — SISTEMA GANN-JENKINS")
print("=" * 60)

# Solo buscar en carpetas relevantes (NO miniconda/envs)
carpetas_busqueda = [
    Path(r"C:\Users\camar\Documents\Bots"),
    Path(r"C:\Users\camar\Downloads"),
    Path(r"C:\Users\camar\Desktop"),
]

# Solo CSV y parquet (no json genéricos)
extensiones = ['*.csv', '*.parquet']

archivos_encontrados = []
for carpeta in carpetas_busqueda:
    if carpeta.exists():
        for ext in extensiones:
            archivos_encontrados.extend(
                glob.glob(str(carpeta / '**' / ext), recursive=True))

# Filtrar solo crypto OHLCV relevantes
keywords = ['btcusdt', 'ethusdt', 'xrpusdt', 'solusdt', 'btc_', 'eth_',
            'ohlc', 'kline', 'candle', '1d', '4h', '1h', '15m', '5m', '1s']

candidatos = []
for f in archivos_encontrados:
    nombre = os.path.basename(f).lower()
    if any(kw in nombre for kw in keywords):
        candidatos.append(f)

# Deduplicar
candidatos = sorted(set(candidatos))

print(f"\n[1] Archivos crypto OHLCV encontrados ({len(candidatos)}):")
for f in candidatos:
    print(f"  + {f}")

# ── 2. Para cada candidato, mostrar rango de fechas ───────────
print(f"\n[2] Rango de fechas en archivos candidatos:")
datos_disponibles = {}
for f in candidatos:
    try:
        ext = os.path.splitext(f)[1].lower()
        if ext == '.csv':
            df = pd.read_csv(f)
        elif ext == '.parquet':
            df = pd.read_parquet(f)
        else:
            continue

        # Buscar columna de fecha
        col_fecha = None
        for col in df.columns:
            cl = col.lower()
            if any(kw in cl for kw in ['date', 'time', 'fecha', 'timestamp', 'open_time']):
                col_fecha = col
                break

        if col_fecha is None and len(df.columns) > 0:
            # Intentar primera columna
            col_fecha = df.columns[0]

        if col_fecha:
            series = df[col_fecha]
            # Intentar como ms epoch
            parsed = pd.to_datetime(series, unit='ms', errors='coerce')
            if parsed.isna().sum() > len(parsed) * 0.5:
                parsed = pd.to_datetime(series, errors='coerce')

            fecha_min = parsed.min()
            fecha_max = parsed.max()
            n_filas = len(df)
            print(f"  {os.path.basename(f)}")
            print(f"    Path: {f}")
            print(f"    Cols: {list(df.columns[:8])}")
            print(f"    Filas: {n_filas:,} | Desde: {fecha_min} | Hasta: {fecha_max}")
            datos_disponibles[f] = {
                'desde': str(fecha_min), 'hasta': str(fecha_max), 'filas': n_filas
            }
    except Exception as e:
        print(f"  {os.path.basename(f)}: error ({e})")

# ── 3. Lo que necesita el backtest ────────────────────────────
print(f"\n[3] Lo que necesita el backtest:")
print(f"  - BTC/USDT diario: 01/01/2017 -> hoy (~{365*8:,} barras)")
print(f"  - ETH/USDT diario: 01/01/2018 -> hoy (~{365*7:,} barras)")
print(f"  - BTC/USDT 4h:     01/01/2019 -> hoy (~{6*365*6:,} barras)")
print(f"  - ETH/USDT 4h:     01/01/2019 -> hoy (~{6*365*6:,} barras)")

# ── 4. Librerias ──────────────────────────────────────────────
print(f"\n[4] Librerias disponibles:")
for lib in ['ccxt', 'yfinance', 'pandas', 'numpy', 'scipy',
            'matplotlib', 'seaborn', 'tqdm']:
    try:
        mod = __import__(lib)
        ver = getattr(mod, '__version__', '?')
        print(f"  OK {lib} ({ver})")
    except ImportError:
        print(f"  FALTA {lib}")

print("\n[FIN DIAGNOSTICO]")
