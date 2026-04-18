"""
generar_sintetico.py — Genera token sintetico Gann-Jenkins.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

P0       = 10000.0
SEMILLA  = 42
N_BARRAS = 800
RUIDO    = 0.005
SALIDA   = Path('./datos_gann/SYNTH_1d.csv')

np.random.seed(SEMILLA)

raiz_P0  = np.sqrt(P0)
unidad   = int(np.floor(raiz_P0))

def nivel(k):
    return (raiz_P0 + k / 4.0) ** 2

R = {k: nivel(k) for k in range(0, 17)}

squareouts = [unidad * k for k in range(1, 9)]
ciclos = [90, 180, 270, 360, 450, 540]

print(f"P0 = {P0}")
print(f"sqrt(P0) = {raiz_P0}, unidad_squareout = {unidad}")
print(f"Niveles cardinales: R2={R[2]:.0f} R4={R[4]:.0f} "
      f"R6={R[6]:.0f} R8={R[8]:.0f}")
print(f"Squareouts: {squareouts}")
print(f"Ciclos circulo: {ciclos}")

senales_esperadas = [
    {'barra': 90,  'nivel_k': 2,  'tipo': 'cardinal+ciclo90',
     'precio': R[2],  'vol_alto': True,  'debe_ejecutar': True},
    {'barra': 180, 'nivel_k': 4,  'tipo': 'cardinal+ciclo180',
     'precio': R[4],  'vol_alto': True,  'debe_ejecutar': True},
    {'barra': 185, 'nivel_k': 4,  'tipo': 'NO-SENAL sin volumen',
     'precio': R[4],  'vol_alto': False, 'debe_ejecutar': False},
    {'barra': 270, 'nivel_k': 6,  'tipo': 'cardinal+ciclo270',
     'precio': R[6],  'vol_alto': True,  'debe_ejecutar': True},
    {'barra': 300, 'nivel_k': 6,  'tipo': 'squareout tau_3',
     'precio': R[6],  'vol_alto': True,  'debe_ejecutar': True},
    {'barra': 360, 'nivel_k': 8,  'tipo': 'cardinal+ciclo360',
     'precio': R[8],  'vol_alto': True,  'debe_ejecutar': True},
    {'barra': 365, 'nivel_k': None, 'tipo': 'NO-SENAL fuera de nivel',
     'precio': (R[8] + R[9]) / 2, 'vol_alto': True,
     'debe_ejecutar': False},
    {'barra': 400, 'nivel_k': 12, 'tipo': 'squareout tau_4',
     'precio': R[12], 'vol_alto': True,  'debe_ejecutar': True},
    {'barra': 450, 'nivel_k': 12, 'tipo': 'ciclo450',
     'precio': R[12], 'vol_alto': True,  'debe_ejecutar': True},
    {'barra': 540, 'nivel_k': 16, 'tipo': 'ciclo540',
     'precio': R[16], 'vol_alto': True,  'debe_ejecutar': True},
]

def interpolar(p_inicio, p_fin, n_barras, ruido=0.003):
    tendencia = np.linspace(0, 1, n_barras)
    precios = p_inicio + (p_fin - p_inicio) * tendencia
    ruido_arr = np.random.normal(0, ruido * p_inicio, n_barras)
    return np.maximum(precios + ruido_arr, p_inicio * 0.5)

def generar_barra(close, ruido_pct=0.005):
    variacion = close * ruido_pct
    open_  = close + np.random.uniform(-variacion, variacion)
    high   = max(open_, close) + abs(np.random.normal(0, variacion))
    low    = min(open_, close) - abs(np.random.normal(0, variacion))
    return open_, high, low, close

closes = np.zeros(N_BARRAS)
closes[0] = P0

puntos = [(0, P0)]
for s in senales_esperadas:
    puntos.append((s['barra'], s['precio']))
puntos.append((599, R[16] * 1.02))
puntos.append((799, R[16] * 1.05))

puntos.sort(key=lambda x: x[0])
for i in range(len(puntos) - 1):
    b0, p0_ = puntos[i]
    b1, p1_ = puntos[i + 1]
    n = b1 - b0
    if n <= 0:
        continue
    tramo = interpolar(p0_, p1_, n + 1, ruido=RUIDO)
    closes[b0:b1 + 1] = tramo

for s in senales_esperadas:
    b = s['barra']
    closes[b] = s['precio']

fechas = pd.date_range('2017-01-01', periods=N_BARRAS, freq='D', tz='UTC')
VREF_BASE = 1e8

rows = []
for t in range(N_BARRAS):
    c = closes[t]
    o, h, l, _ = generar_barra(c, RUIDO)
    vol_base = VREF_BASE * np.random.uniform(0.6, 1.4)

    vol_extra = False
    vol_bajo = False
    for s in senales_esperadas:
        if s['barra'] == t:
            if s['vol_alto']:
                vol_extra = True
            else:
                vol_bajo = True
            break

    if vol_extra:
        vol = VREF_BASE * np.random.uniform(2.5, 3.5)
    elif vol_bajo:
        vol = VREF_BASE * np.random.uniform(0.3, 0.5)
    else:
        vol = vol_base

    rows.append({
        'timestamp': fechas[t],
        'open':   round(float(o), 2),
        'high':   round(float(h), 2),
        'low':    round(float(l), 2),
        'close':  round(float(c), 2),
        'volume': round(float(vol), 0),
    })

df = pd.DataFrame(rows)
df.to_csv(SALIDA, index=False)

mapa = {
    'P0': P0,
    'raiz_P0': raiz_P0,
    'unidad_squareout': unidad,
    'niveles': {k: round(v, 2) for k, v in R.items()},
    'squareouts': squareouts,
    'ciclos_circulo': ciclos,
    'senales_esperadas': senales_esperadas,
    'senales_deben_ejecutar': sum(
        1 for s in senales_esperadas if s['debe_ejecutar']),
    'no_senales': sum(
        1 for s in senales_esperadas if not s['debe_ejecutar']),
}
with open('./datos_gann/SYNTH_mapa.json', 'w') as f:
    json.dump(mapa, f, indent=2, default=str)

print(f"\nGenerado: {SALIDA}")
print(f"Barras: {N_BARRAS}")
print(f"Senales plantadas que DEBEN ejecutar: "
      f"{mapa['senales_deben_ejecutar']}")
print(f"No-senales que NO deben ejecutar: {mapa['no_senales']}")
print(f"Mapa guardado: ./datos_gann/SYNTH_mapa.json")
print("\nPrimeras 5 barras:")
print(df.head())
print("\nBarras de senal:")
for s in senales_esperadas:
    b = s['barra']
    row = df.iloc[b]
    print(f"  Barra {b:3d}: close={row['close']:,.0f}  "
          f"vol={row['volume']:,.0f}  "
          f"tipo={s['tipo']}  "
          f"ejecutar={s['debe_ejecutar']}")
