"""
Reproduce el backtest del libro: train hasta 2021-12-31, val 2022,
test OOS desde 2022-12-31. Imprime los trades del OOS con fechas.
"""
import pandas as pd
import json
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
df = pd.read_csv(RUTA)
for col in ['timestamp', 'open_time', 'Date', 'date', 'time', 'Open time']:
    if col in df.columns:
        try:
            df['timestamp'] = pd.to_datetime(df[col].astype(float), unit='ms', utc=True)
        except Exception:
            df['timestamp'] = pd.to_datetime(df[col], utc=True, errors='coerce')
        if col != 'timestamp':
            df.drop(columns=[col], errors='ignore', inplace=True)
        break
rename = {}
for c in df.columns:
    cl = c.lower().strip()
    if cl in ['open','o']: rename[c]='open'
    if cl in ['high','h']: rename[c]='high'
    if cl in ['low','l']: rename[c]='low'
    if cl in ['close','c']: rename[c]='close'
    if cl in ['volume','v','vol']: rename[c]='volume'
df.rename(columns=rename, inplace=True)
cols = ['timestamp','open','high','low','close','volume']
df = df[cols].dropna().drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True)
for c in ['open','high','low','close','volume']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df = df.dropna().reset_index(drop=True)

# Mismas particiones que run_backtest.py
FIN_TRAIN = pd.Timestamp('2021-12-31', tz='UTC')
FIN_VAL = pd.Timestamp('2022-12-31', tz='UTC')

train = df[df['timestamp'] <= FIN_TRAIN].copy().reset_index(drop=True)
val = df[(df['timestamp'] > FIN_TRAIN) & (df['timestamp'] <= FIN_VAL)].copy().reset_index(drop=True)
test = df[df['timestamp'] > FIN_VAL].copy().reset_index(drop=True)

print(f"TRAIN: {len(train)} barras  {train['timestamp'].min().date()} -> {train['timestamp'].max().date()}")
print(f"VAL:   {len(val)} barras  {val['timestamp'].min().date()} -> {val['timestamp'].max().date()}")
print(f"TEST:  {len(test)} barras  {test['timestamp'].min().date()} -> {test['timestamp'].max().date()}")

def correr_y_listar(sub, label):
    print("\n" + "="*70)
    print(f"{label}  (params: w1=0.20 w2=0.40 w3=0.20 w4=0.10 eps=0.02 modo=normal)")
    print("="*70)
    senales = ejecutar_backtest(sub, PARAMS, verbose=False)
    n = len(senales)
    print(f"n={n}")
    if n == 0:
        return senales
    pnls = [s.pnl_pct for s in senales]
    gans = [p for p in pnls if p > 0]
    pers = [abs(p) for p in pnls if p < 0]
    WR = len(gans)/n
    RR = (sum(gans)/len(gans))/(sum(pers)/len(pers)) if gans and pers else 0
    if not gans:
        E = -1.0
    elif not pers:
        E = 1.0
    else:
        num = WR*RR - (1-WR); den = WR*RR + (1-WR)
        E = num/den
    print(f"WR={WR:.2%}  RR={RR:.4f}  E_norm={E:+.4f}")
    print(f"{'#':>3} {'fecha_in':>12} {'fecha_out':>12} {'P_in':>10} {'P_out':>10} {'PnL%':>8} {'causa':>16}")
    for i, s in enumerate(senales, 1):
        f_in = s.fecha_entrada.date() if hasattr(s.fecha_entrada,'date') else s.fecha_entrada
        f_out = s.fecha_salida.date() if hasattr(s.fecha_salida,'date') else s.fecha_salida
        print(f"{i:>3d} {str(f_in):>12} {str(f_out):>12} {s.precio_entrada:>10,.0f} {s.precio_salida:>10,.0f} {100*s.pnl_pct:>+7.2f}% {s.causa_salida:>16}")
    return senales

sen_train = correr_y_listar(train, "TRAIN 2017-2021 (libro: n=46 E_norm=+0.5565)")
sen_val   = correr_y_listar(val,   "VAL 2022 (libro: n=12 E_norm=-0.5)")
sen_test  = correr_y_listar(test,  "TEST OOS 2023-2026 (libro: n=27 E_norm=+0.4409)")

# Comparar PnLs del test contra btc_pnls_oos.json
print("\n" + "="*70)
print("COMPARACION TEST OOS vs btc_pnls_oos.json")
print("="*70)
with open('btc_pnls_oos.json') as f:
    saved = json.load(f)
saved_pnls = saved['pnls']
my_pnls = [s.pnl_pct for s in sen_test]
print(f"saved_n={len(saved_pnls)}  my_n={len(my_pnls)}")
n = max(len(saved_pnls), len(my_pnls))
print(f"{'#':>3} {'saved':>10} {'mine':>10} {'diff':>10}")
for i in range(n):
    s = saved_pnls[i] if i < len(saved_pnls) else None
    m = my_pnls[i] if i < len(my_pnls) else None
    if s is not None and m is not None:
        d = abs(s-m)
        marker = ' MATCH' if d < 1e-4 else ' DIFF'
    else:
        d = float('inf'); marker = ' MISSING'
    print(f"{i+1:>3d} {s if s is not None else 'N/A':>10}  {m if m is not None else 'N/A':>10}  {d if isinstance(d,float) and d<1e9 else 'inf':>10}  {marker}")
