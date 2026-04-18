"""
validacion_aislada.py — Valida cada senal plantada en AISLAMIENTO.

Para cada una de las 8 senales plantadas en el sintetico, calcula
sigma directamente con el pivote correcto (P0=10000, T0=0) y verifica
si pasa el umbral. Esto separa "el modelo detecta la senal" de
"el bot puede llegar a la senal a traves del flujo del backtest".

Si las 8 pasan en aislamiento -> el modelo y la calibracion son
correctos; los problemas son del flujo (correcciones que disparan
EVENTO_EXTREMO, senales Fibonacci intermedias que ocupan el slot).
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, '.')

from sistema_gann import (
    Parametros, EstadoSistema, Direccion,
    calcular_sigma, sigma_umbral,
    calcular_nivel_mercado, contar_barras_acumulacion,
    calcular_vref,
)

df = pd.read_csv('./datos_gann/SYNTH_1d_v2.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
for c in ['open', 'high', 'low', 'close', 'volume']:
    df[c] = pd.to_numeric(df[c])

with open('./datos_gann/SYNTH_mapa_v2.json') as f:
    mapa = json.load(f)

PARAMS = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, N_acum=1, k_cool=3,
    k_extreme=4.0, radio_arco=90.0,
    escala_tf=1.0, modo_stop='normal'
)

print("=" * 78)
print("VALIDACION AISLADA -- cada senal con pivote (P0=10000, T0=0)")
print("=" * 78)
print(f"{'b':>3} {'tipo':<22} {'P':>10} {'sigma':>7} {'umbr':>6} "
      f"{'Vt/Vref':>8} {'dt_ac':>5} {'pasa?':>7}")
print("-" * 78)

estado = EstadoSistema(P0=10000.0, T0=0)
n_pasa = 0
n_total = 0

for s in mapa['senales_esperadas']:
    if not s['debe_ejecutar']:
        continue
    n_total += 1
    b = s['barra']
    P = float(df['close'].iloc[b])
    sigma_val, comps = calcular_sigma(df, b, estado, PARAMS, Direccion.LARGA)
    nivel = calcular_nivel_mercado(df, b)
    umbral = sigma_umbral(nivel)
    Vt = float(df['volume'].iloc[b])
    Vref = comps['Vref']
    ratio = Vt / Vref if Vref > 0 else 0
    dt_acum = contar_barras_acumulacion(df, b)

    pasa = (sigma_val >= umbral and Vt > Vref and dt_acum >= PARAMS.N_acum)
    if pasa:
        n_pasa += 1

    print(f"{b:>3d} {s['tipo']:<22} {P:>10,.1f} {sigma_val:>7.3f} "
          f"{umbral:>6.3f} {ratio:>7.2f}x {dt_acum:>5d} "
          f"{'PASA' if pasa else 'NO':>7}")

print("-" * 78)
print(f"\n  RESULTADO: {n_pasa}/{n_total} senales detectadas en aislamiento")
print(f"  tasa_aislada = {n_pasa/n_total:.0%}")

if n_pasa == n_total:
    print("\n  ** MODELO Y CALIBRACION VALIDADOS")
    print("     Las 8 senales son detectables individualmente con")
    print("     sigma > umbral. Si el backtest end-to-end no las captura")
    print("     todas, el problema es del FLUJO (cooldowns, eventos")
    print("     extremos, slots ocupados), no del modelo Gann.")
elif n_pasa >= n_total * 0.75:
    print(f"\n  * MODELO MAYORMENTE OK ({n_pasa}/{n_total})")
    print("    Algunas senales no pasan ni en aislamiento -- revisar")
elif n_pasa == 0:
    print("\n  X CALIBRACION ROTA")
    print("    Ninguna senal pasa ni en aislamiento")
