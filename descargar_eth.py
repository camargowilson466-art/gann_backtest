import ccxt, pandas as pd, time
from pathlib import Path
from tqdm import tqdm

SALIDA = Path('./datos_gann')
SALIDA.mkdir(exist_ok=True)

exchange = ccxt.binance({'enableRateLimit': True})

def descargar(par, tf, desde_str, archivo_salida):
    desde = exchange.parse8601(f'{desde_str}T00:00:00Z')
    hasta = exchange.milliseconds()
    registros = []
    print(f"Descargando {par} {tf}...")
    with tqdm(unit='barras') as pbar:
        while desde < hasta:
            try:
                velas = exchange.fetch_ohlcv(par, tf, since=desde, limit=1000)
                if not velas: break
                for v in velas:
                    registros.append({
                        'timestamp': pd.Timestamp(v[0], unit='ms', tz='UTC'),
                        'open': v[1], 'high': v[2], 'low': v[3],
                        'close': v[4], 'volume': v[5]
                    })
                desde = velas[-1][0] + 1
                pbar.update(len(velas))
                time.sleep(0.3)
            except Exception as e:
                print(f"Error: {e}. Reintentando...")
                time.sleep(10)
    df = pd.DataFrame(registros).drop_duplicates('timestamp').sort_values('timestamp')
    df.to_csv(archivo_salida, index=False)
    print(f"Guardado: {archivo_salida} ({len(df):,} filas)")

descargar('ETH/USDT', '1d', '2018-01-01', SALIDA / 'ETHUSDT_1d.csv')
descargar('ETH/USDT', '4h', '2019-01-01', SALIDA / 'ETHUSDT_4h.csv')
