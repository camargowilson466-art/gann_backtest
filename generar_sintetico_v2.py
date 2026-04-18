"""
generar_sintetico_v2.py — Token sintetico Gann-Jenkins v2.

Correcciones respecto a v1:
  FIX 1: No-senal G redefinida como precio en nivel con volumen bajo
  FIX 2: Correcciones controladas que activan stop Jenkins y liberan
         el sistema para entrar en senales posteriores.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

P0       = 10000.0
SEMILLA  = 42
N_BARRAS = 800
RUIDO    = 0.003
SALIDA   = Path('./datos_gann/SYNTH_1d_v2.csv')
np.random.seed(SEMILLA)

raiz_P0 = np.sqrt(P0)
unidad  = int(np.floor(raiz_P0))

def R(k):
    return (raiz_P0 + k / 4.0) ** 2

niveles = {k: round(R(k), 4) for k in range(0, 21)}
squareouts = [unidad * k for k in range(1, 9)]

print("="*65)
print("GENERADOR TOKEN SINTETICO v2 -- GANN-JENKINS")
print("="*65)
print(f"P0={P0}, sqrt(P0)={raiz_P0}, unidad_sq={unidad}")
print(f"Cardinales: R2={niveles[2]:.0f} R4={niveles[4]:.0f} "
      f"R6={niveles[6]:.0f} R8={niveles[8]:.0f}")
print(f"Ext: R12={niveles[12]:.0f} R16={niveles[16]:.0f}")

def stop_normal(P_entrada):
    raiz = np.sqrt(P_entrada)
    return (raiz - 1.0)**2

# Stops normales por entrada
P_entrada_A = niveles[2]
P_entrada_B = niveles[4]
P_entrada_D = niveles[6]
P_entrada_F = niveles[8]
P_entrada_H = niveles[12]
P_entrada_I = niveles[12]

STOP_A = stop_normal(P_entrada_A)
STOP_B = stop_normal(P_entrada_B)
STOP_D = stop_normal(P_entrada_D)
STOP_F = stop_normal(P_entrada_F)
STOP_H = stop_normal(P_entrada_H)
STOP_I = stop_normal(P_entrada_I)

print(f"\nStops normales por entrada:")
print(f"  Stop_A={STOP_A:.0f} (entrada R2={P_entrada_A:.0f})")
print(f"  Stop_B={STOP_B:.0f} (entrada R4={P_entrada_B:.0f})")
print(f"  Stop_D={STOP_D:.0f} (entrada R6={P_entrada_D:.0f})")
print(f"  Stop_F={STOP_F:.0f} (entrada R8={P_entrada_F:.0f})")
print(f"  Stop_H={STOP_H:.0f} (entrada R12={P_entrada_H:.0f})")

# Correcciones: 1% bajo el stop para activar invalidacion
CORR_A = STOP_A * 0.990
CORR_B = STOP_B * 0.990
CORR_D = STOP_D * 0.990
CORR_F = STOP_F * 0.990
CORR_H = STOP_H * 0.990
CORR_I = STOP_I * 0.990

VREF = 1e8

senales_esperadas = [
    {'barra': 90,  'precio': niveles[2], 'nivel_k': 2,
     'tipo': 'cardinal+ciclo90', 'vol_alto': True,
     'debe_ejecutar': True,
     'nota': 'R2 cardinal, ciclo c=90'},

    {'barra': 180, 'precio': niveles[4], 'nivel_k': 4,
     'tipo': 'cardinal+ciclo180', 'vol_alto': True,
     'debe_ejecutar': True,
     'nota': 'R4 cardinal, ciclo c=180'},

    {'barra': 185, 'precio': niveles[4], 'nivel_k': 4,
     'tipo': 'NO-SENAL sin volumen', 'vol_alto': False,
     'debe_ejecutar': False,
     'nota': 'Mismo nivel R4, volumen bajo -> C5=False'},

    {'barra': 270, 'precio': niveles[6], 'nivel_k': 6,
     'tipo': 'cardinal+ciclo270', 'vol_alto': True,
     'debe_ejecutar': True,
     'nota': 'R6 cardinal, ciclo c=270'},

    {'barra': 300, 'precio': niveles[6], 'nivel_k': 6,
     'tipo': 'squareout tau3', 'vol_alto': True,
     'debe_ejecutar': True,
     'nota': 'tau3=300, precio en R6'},

    {'barra': 360, 'precio': niveles[8], 'nivel_k': 8,
     'tipo': 'cardinal+ciclo360', 'vol_alto': True,
     'debe_ejecutar': True,
     'nota': 'R8 cardinal, ciclo c=360'},

    {'barra': 365, 'precio': niveles[8], 'nivel_k': 8,
     'tipo': 'NO-SENAL sin volumen', 'vol_alto': False,
     'debe_ejecutar': False,
     'nota': 'Mismo nivel R8, sin volumen -> C5=False'},

    {'barra': 400, 'precio': niveles[12], 'nivel_k': 12,
     'tipo': 'squareout tau4', 'vol_alto': True,
     'debe_ejecutar': True,
     'nota': 'tau4=400, precio en R12'},

    {'barra': 450, 'precio': niveles[12], 'nivel_k': 12,
     'tipo': 'ciclo450', 'vol_alto': True,
     'debe_ejecutar': True,
     'nota': 'ciclo c=450, precio en R12'},

    {'barra': 540, 'precio': niveles[16], 'nivel_k': 16,
     'tipo': 'ciclo540', 'vol_alto': True,
     'debe_ejecutar': True,
     'nota': 'ciclo c=540, precio en R16'},
]

n_debe = sum(1 for s in senales_esperadas if s['debe_ejecutar'])
n_no   = sum(1 for s in senales_esperadas if not s['debe_ejecutar'])
print(f"\nSenales que DEBEN ejecutar: {n_debe}")
print(f"No-senales que NO deben ejecutar: {n_no}")

# Puntos de control con correcciones
control = [
    (0,   P0),
    (85,  niveles[2] * 0.997),
    (90,  niveles[2]),            # SENAL A
    (95,  niveles[2] * 1.002),
    (100, niveles[2] * 0.996),
    (105, CORR_A),                # INVALIDA A
    (110, niveles[3]),
    (175, niveles[4] * 0.997),
    (180, niveles[4]),            # SENAL B
    (185, niveles[4]),            # NO-SENAL C (sin volumen)
    (195, niveles[4] * 0.998),
    (200, CORR_B),                # INVALIDA B
    (205, niveles[5]),
    (265, niveles[6] * 0.997),
    (270, niveles[6]),            # SENAL D
    (295, niveles[6] * 0.999),
    (300, niveles[6]),            # SENAL E
    (310, niveles[6] * 0.998),
    (320, CORR_D),                # INVALIDA D o E
    (325, niveles[7]),
    (355, niveles[8] * 0.997),
    (360, niveles[8]),            # SENAL F
    (365, niveles[8]),            # NO-SENAL G (sin volumen)
    (370, niveles[8] * 0.998),
    (380, CORR_F),                # INVALIDA F
    (385, niveles[9]),
    (395, niveles[12] * 0.997),
    (400, niveles[12]),           # SENAL H
    (415, niveles[12] * 0.998),
    (430, CORR_H),                # INVALIDA H
    (435, niveles[11]),
    (445, niveles[12] * 0.997),
    (450, niveles[12]),           # SENAL I
    (465, niveles[12] * 0.998),
    (480, CORR_I),                # INVALIDA I
    (485, niveles[13]),
    (535, niveles[16] * 0.997),
    (540, niveles[16]),           # SENAL J
    (700, niveles[16] * 1.03),
    (799, niveles[16] * 1.05),
]

# Interpolar entre puntos de control
closes = np.zeros(N_BARRAS)
control.sort(key=lambda x: x[0])

for i in range(len(control) - 1):
    b0, p0_ = control[i]
    b1, p1_ = control[i + 1]
    n = b1 - b0
    if n <= 0:
        continue
    t = np.linspace(0, 1, n + 1)
    tendencia = p0_ + (p1_ - p0_) * t
    ruido_arr = np.random.normal(0, RUIDO * p0_, n + 1)
    tramo = tendencia + ruido_arr
    closes[b0:b1 + 1] = tramo

# Fijar closes exactos en barras de senal
for s in senales_esperadas:
    closes[s['barra']] = s['precio']

# Fijar correcciones exactas
corr_map = {105: CORR_A, 200: CORR_B, 320: CORR_D,
            380: CORR_F, 430: CORR_H, 480: CORR_I}
for b, p in corr_map.items():
    closes[b] = p

closes = np.maximum(closes, P0 * 0.5)

# Generar OHLCV
fechas = pd.date_range('2017-01-01', periods=N_BARRAS, freq='D', tz='UTC')
rows = []

for t in range(N_BARRAS):
    c = float(closes[t])
    variacion = c * RUIDO
    o = c + np.random.uniform(-variacion, variacion)
    h = max(o, c) + abs(np.random.normal(0, variacion * 0.5))
    l = min(o, c) - abs(np.random.normal(0, variacion * 0.5))

    vol_base = VREF * np.random.uniform(0.7, 1.3)

    es_vol_alto = False
    es_vol_bajo = False
    for s in senales_esperadas:
        if s['barra'] == t:
            if s['vol_alto']:
                es_vol_alto = True
            else:
                es_vol_bajo = True
            break

    if es_vol_alto:
        vol = VREF * np.random.uniform(2.8, 3.5)
    elif es_vol_bajo:
        vol = VREF * np.random.uniform(0.25, 0.45)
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

# Guardar mapa
mapa = {
    'version': 'v2',
    'P0': P0,
    'raiz_P0': raiz_P0,
    'unidad_squareout': unidad,
    'niveles': {str(k): v for k, v in niveles.items()},
    'squareouts': squareouts,
    'ciclos_circulo': [90, 180, 270, 360, 450, 540, 630, 720],
    'stops_por_nivel': {
        'R2': round(STOP_A, 2), 'R4': round(STOP_B, 2),
        'R6': round(STOP_D, 2), 'R8': round(STOP_F, 2),
        'R12': round(STOP_H, 2)
    },
    'correcciones': {str(k): round(v, 2) for k, v in corr_map.items()},
    'senales_esperadas': senales_esperadas,
    'n_deben_ejecutar': n_debe,
    'n_no_deben': n_no,
}
with open('./datos_gann/SYNTH_mapa_v2.json', 'w') as f:
    json.dump(mapa, f, indent=2, default=str)

print(f"\n{'-'*65}")
print("VERIFICACION DE CORRECCIONES:")
for b, precio_corr in sorted(corr_map.items()):
    print(f"  Barra {b:3d}: cierre={precio_corr:.0f} "
          f"(correccion que activa stop)")

print(f"\n{'-'*65}")
print("BARRAS DE SENAL:")
for s in senales_esperadas:
    b = s['barra']
    row = df.iloc[b]
    tag = 'DEBE' if s['debe_ejecutar'] else 'NO-DEBE'
    print(f"  [{tag}] Barra {b:3d}: "
          f"close={row['close']:>8,.0f}  "
          f"vol={row['volume']:>12,.0f}  "
          f"tipo={s['tipo']}")

print(f"\n{'='*65}")
print(f"Token guardado: {SALIDA}")
print(f"Mapa guardado:  ./datos_gann/SYNTH_mapa_v2.json")
print(f"Barras: {N_BARRAS}")
print(f"Senales DEBEN ejecutar: {n_debe}")
print(f"No-senales: {n_no}")
