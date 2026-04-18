"""
run_btc_2020_2022.py — Ejecuta ejecutar_backtest() sobre BTC 1D
en tres periodos anuales separados (2020, 2021, 2022).
Sin optimizacion. Mismos parametros calibrados.
"""
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, '.')

from sistema_gann import Parametros
from simulador import ejecutar_backtest

PARAMS = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, modo_stop='normal'
)

RUTA = Path(r'C:\Users\camar\datos_gann\BTCUSDT_1d_norm.csv')

# ── Cargar y normalizar ──────────────────────────────────────
df = pd.read_csv(RUTA)
for col in ['timestamp', 'open_time', 'Date', 'date', 'time', 'Open time']:
    if col in df.columns:
        try:
            df['timestamp'] = pd.to_datetime(
                df[col].astype(float), unit='ms', utc=True
            )
        except Exception:
            df['timestamp'] = pd.to_datetime(df[col], utc=True, errors='coerce')
        if col != 'timestamp':
            df.drop(columns=[col], errors='ignore', inplace=True)
        break

rename = {}
for c in df.columns:
    cl = c.lower().strip()
    if cl in ['open', 'o']: rename[c] = 'open'
    if cl in ['high', 'h']: rename[c] = 'high'
    if cl in ['low', 'l']: rename[c] = 'low'
    if cl in ['close', 'c']: rename[c] = 'close'
    if cl in ['volume', 'v', 'vol']: rename[c] = 'volume'
df.rename(columns=rename, inplace=True)

cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
df = (df[cols].dropna()
      .drop_duplicates('timestamp')
      .sort_values('timestamp')
      .reset_index(drop=True))
for c in ['open', 'high', 'low', 'close', 'volume']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df = df.dropna().reset_index(drop=True)

print(f"BTC_1D total: {len(df)} barras | "
      f"{df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")
print(f"Parametros: w1={PARAMS.w1} w2={PARAMS.w2} w3={PARAMS.w3} "
      f"w4={PARAMS.w4} eps={PARAMS.eps} modo_stop={PARAMS.modo_stop}\n")


def correr(year):
    ini = pd.Timestamp(f'{year}-01-01', tz='UTC')
    fin = pd.Timestamp(f'{year}-12-31 23:59:59', tz='UTC')
    sub = df[(df['timestamp'] >= ini) & (df['timestamp'] <= fin)].reset_index(drop=True)

    print("=" * 78)
    print(f"BTC 1D  --  {year}-01-01 a {year}-12-31")
    print("=" * 78)
    print(f"Barras disponibles: {len(sub)} | "
          f"{sub['timestamp'].min().date()} -> {sub['timestamp'].max().date()}")

    senales = ejecutar_backtest(sub, PARAMS, verbose=False)
    n = len(senales)
    print(f"\nTotal de trades: {n}")

    if n == 0:
        print("Sin trades en el periodo.\n")
        return

    pnls = [s.pnl_pct for s in senales]
    gans = [p for p in pnls if p > 0]
    pers = [abs(p) for p in pnls if p < 0]
    WR = len(gans) / n
    if gans and pers:
        RR = (sum(gans) / len(gans)) / (sum(pers) / len(pers))
    elif gans and not pers:
        RR = float('inf')
    else:
        RR = 0.0

    if not gans:
        E_norm = -1.0
    elif not pers:
        E_norm = 1.0
    else:
        num = WR * RR - (1 - WR)
        den = WR * RR + (1 - WR)
        E_norm = num / den if den != 0 else 0.0

    print(f"WR: {WR:.2%}  ({len(gans)} ganadores / {len(pers)} perdedores)")
    print(f"RR: {RR:.4f}")
    print(f"E_norm: {E_norm:+.4f}  "
          f"[(WR*RR - (1-WR)) / (WR*RR + (1-WR))]")
    print()
    print(f"{'#':>2} {'fecha_in':>12} {'fecha_out':>12} {'P_in':>10} "
          f"{'P_out':>10} {'PnL%':>8} {'motivo_salida':>16}")
    print("-" * 78)
    for i, s in enumerate(senales, 1):
        f_in = s.fecha_entrada.date() if hasattr(s.fecha_entrada, 'date') else s.fecha_entrada
        f_out = s.fecha_salida.date() if hasattr(s.fecha_salida, 'date') else s.fecha_salida
        print(f"{i:>2d} {str(f_in):>12} {str(f_out):>12} "
              f"{s.precio_entrada:>10,.0f} {s.precio_salida:>10,.0f} "
              f"{100*s.pnl_pct:>+7.2f}% {s.causa_salida:>16}")
    print()


for year in [2020, 2021, 2022]:
    correr(year)
