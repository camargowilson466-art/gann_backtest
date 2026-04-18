import pandas as pd
from pathlib import Path

ARCHIVOS = {
    'BTC_1D': Path(r'C:\Users\camar\Documents\Bots\Super grupo\Grupo 2\Bot CLAUDE\Jenkins\Bot Claude Jenkins\De chatgpt\BTCUSDT_1D.csv'),
    'BTC_4H': Path(r'C:\Users\camar\Documents\Bots\Super grupo\Grupo 2\Bot CLAUDE\Jenkins\Bot Claude Jenkins\De chatgpt\strategy_upload\BTCUSDT_4h.csv'),
}
SALIDA = Path('./datos_gann')
SALIDA.mkdir(exist_ok=True)

for nombre, ruta in ARCHIVOS.items():
    df = pd.read_csv(ruta)
    print(f"{nombre}: columnas originales = {list(df.columns)}")

    # Renombrar columna de tiempo a 'timestamp'
    for col_time in ['open_time', 'Open time', 'Date', 'date', 'time', 'timestamp']:
        if col_time in df.columns:
            df.rename(columns={col_time: 'timestamp'}, inplace=True)
            break

    # Convertir timestamp (puede ser ms o string)
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'].astype(float),
                                          unit='ms', utc=True)
    except:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True,
                                          errors='coerce')

    # Asegurar columnas OHLCV con nombres correctos
    rename_map = {}
    for col in df.columns:
        col_l = col.lower().strip()
        if col_l in ['open', 'o']:   rename_map[col] = 'open'
        if col_l in ['high', 'h']:   rename_map[col] = 'high'
        if col_l in ['low', 'l']:    rename_map[col] = 'low'
        if col_l in ['close', 'c']:  rename_map[col] = 'close'
        if col_l in ['volume', 'v', 'vol']: rename_map[col] = 'volume'
    df.rename(columns=rename_map, inplace=True)

    # Seleccionar solo columnas necesarias y eliminar duplicados
    df = df[['timestamp','open','high','low','close','volume']].copy()
    df = df.dropna().drop_duplicates('timestamp').sort_values('timestamp')
    df = df.reset_index(drop=True)

    # Guardar normalizado
    tf = '1d' if '1D' in nombre else '4h'
    salida = SALIDA / f"BTCUSDT_{tf}_norm.csv"
    df.to_csv(salida, index=False)
    print(f"  Guardado: {salida} | {len(df):,} filas | "
          f"{df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")
