"""
run_btc_2023.py — Ejecuta el bot Gann-Jenkins sobre BTC 1D 2023.
Sin optimizacion. Usa los parametros calibrados ya guardados.
"""
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, '.')

from sistema_gann import Parametros
from simulador import ejecutar_backtest

# Parametros calibrados (de resultados_backtest_20260410_080427.json)
PARAMS = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, modo_stop='normal'
)

RUTA = Path(r'C:\Users\camar\datos_gann\BTCUSDT_1d_norm.csv')

# ── Cargar y normalizar (misma logica que run_backtest.py) ───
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

# ── Filtrar 2023-01-01 a 2023-12-31 ──────────────────────────
ini = pd.Timestamp('2023-01-01', tz='UTC')
fin = pd.Timestamp('2023-12-31 23:59:59', tz='UTC')
df_2023 = df[(df['timestamp'] >= ini) & (df['timestamp'] <= fin)].reset_index(drop=True)

print(f"Periodo 2023: {len(df_2023)} barras | "
      f"{df_2023['timestamp'].min().date()} -> {df_2023['timestamp'].max().date()}")

# ── Ejecutar backtest ────────────────────────────────────────
print(f"\nParametros: w1={PARAMS.w1} w2={PARAMS.w2} w3={PARAMS.w3} "
      f"w4={PARAMS.w4} eps={PARAMS.eps} modo_stop={PARAMS.modo_stop}")

senales = ejecutar_backtest(df_2023, PARAMS, verbose=False)

# ── Reportar ─────────────────────────────────────────────────
print("\n" + "=" * 78)
print(f"BTC 1D 2023-01-01 a 2023-12-31  --  TRADES EJECUTADOS")
print("=" * 78)

n = len(senales)
print(f"\nTotal de trades: {n}")

if n == 0:
    print("Sin trades en el periodo.")
else:
    pnls = [s.pnl_pct for s in senales]
    gans = [p for p in pnls if p > 0]
    pers = [abs(p) for p in pnls if p < 0]
    WR = len(gans) / n
    RR = (sum(gans) / len(gans)) / (sum(pers) / len(pers)) if gans and pers else 0.0
    print(f"WR: {WR:.2%}  ({len(gans)} ganadores / {len(pers)} perdedores)")
    print(f"RR: {RR:.3f}  (avg_win / avg_loss)")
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
