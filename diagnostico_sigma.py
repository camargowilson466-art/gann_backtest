"""
diagnostico_sigma.py — Diagnóstico componente-a-componente de sigma(t)
en las barras señal del token sintético v2.

Objetivo: identificar qué componente (c1, c2, c3, c4) colapsa en cada
una de las 8 barras inyectadas, comparando dos escenarios:

  ESCENARIO A — Pivote PLANTADO (P0=10000, T0=0)
                Lo que el sintético asume al inyectar las señales.

  ESCENARIO B — Pivote DINÁMICO (el que escoge ejecutar_backtest)
                Lo que el bot realmente usa: idxmin(close[:30]).

La diferencia entre A y B explica por qué las fórmulas son correctas
(tests 1-6 OK) pero la detección es 0/8.

Además: lista las 4 entradas espurias que ejecuta el backtest actual.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, '.')

from sistema_gann import (
    Parametros, EstadoSistema, Direccion,
    calcular_sigma, sigma_umbral, calcular_nivel_mercado,
    nivel_mas_cercano, calcular_niveles, calcular_squareouts,
    activar_w2, w1_valor, CICLOS_CIRCULO,
)
from simulador import ejecutar_backtest

RUTA_CSV  = Path('./datos_gann/SYNTH_1d_v2.csv')
RUTA_MAPA = Path('./datos_gann/SYNTH_mapa_v2.json')

df = pd.read_csv(RUTA_CSV)
df['timestamp'] = pd.to_datetime(df['timestamp'])
for c in ['open', 'high', 'low', 'close', 'volume']:
    df[c] = pd.to_numeric(df[c])

with open(RUTA_MAPA) as f:
    mapa = json.load(f)

P0_PLANTADO = mapa['P0']
T0_PLANTADO = 0
niveles_mapa = {int(k): float(v) for k, v in mapa['niveles'].items()}

# Mismos parámetros que usa validar_sintetico_v2.py (Test 7)
PARAMS = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, N_acum=1, k_cool=3,
    k_extreme=4.0, radio_arco=90.0,
    escala_tf=1.0, modo_stop='normal'
)

# Pivote dinámico exactamente como lo calcula ejecutar_backtest()
BARRA_INICIO = 30
idx0_dinamico = int(df['close'].iloc[:BARRA_INICIO].idxmin())
P0_DINAMICO  = float(df['close'].iloc[idx0_dinamico])
T0_DINAMICO  = idx0_dinamico

print("=" * 78)
print("DIAGNOSTICO SIGMA -- componente a componente")
print("=" * 78)
print(f"Plantado por el sintetico:  P0={P0_PLANTADO:>10,.2f}  T0={T0_PLANTADO}")
print(f"Pivote elegido por simulador: P0={P0_DINAMICO:>10,.2f}  T0={T0_DINAMICO}")
print(f"Diferencia P0: {abs(P0_DINAMICO - P0_PLANTADO):.2f} "
      f"({100*abs(P0_DINAMICO - P0_PLANTADO)/P0_PLANTADO:.3f}%)")
print(f"Desfase T0:    {T0_DINAMICO - T0_PLANTADO} barras")
print()
print("CICLOS_CIRCULO esperados desde T0=0:    "
      f"{[c for c in CICLOS_CIRCULO if c < 800]}")
print("CICLOS_CIRCULO desplazados desde T0={}: ".format(T0_DINAMICO),
      [c + T0_DINAMICO for c in CICLOS_CIRCULO if c + T0_DINAMICO < 800])

squareouts_plantado = calcular_squareouts(P0_PLANTADO)
squareouts_dinamico = calcular_squareouts(P0_DINAMICO)
print(f"\nSquareouts (P0 plantado):  {squareouts_plantado}")
print(f"Squareouts (P0 dinamico):  {squareouts_dinamico}")

BARRAS_SENAL = [90, 180, 270, 300, 360, 400, 450, 540]


def diagnosticar(escenario, P0, T0):
    estado = EstadoSistema(P0=P0, T0=T0)
    print("\n" + "=" * 78)
    print(f"ESCENARIO {escenario}: P0={P0:,.2f}  T0={T0}")
    print("=" * 78)
    print(f"{'barra':>5} {'P':>10} {'k*':>3} {'Rk*':>10} {'dist%':>7} "
          f"{'c1_val':>6} {'c2':>5} {'c3':>5} {'c4':>5} {'c5_v':>5} "
          f"{'sigma':>7} {'umbr':>6} {'OK':>4}")
    print("-" * 78)

    for b in BARRAS_SENAL:
        if b >= len(df):
            continue
        P = float(df['close'].iloc[b])

        # Nivel más cercano y dist relativa
        k_star, Rk_star, dist = nivel_mas_cercano(P, P0)

        # Sigma completo
        sigma_val, comps = calcular_sigma(
            df, b, estado, PARAMS, Direccion.LARGA
        )

        # Umbral usado por el simulador en esa barra
        nivel_mkt = calcular_nivel_mercado(df, b)
        umbral = sigma_umbral(nivel_mkt)

        ok = (sigma_val >= umbral and comps['c5_vol'])
        marca = "OK" if ok else "FAIL"

        print(f"{b:>5d} {P:>10,.1f} {k_star:>3d} {Rk_star:>10,.1f} "
              f"{100*dist:>6.2f}% "
              f"{comps['c1_val']:>6.2f} "
              f"{str(comps['c2']):>5} {str(comps['c3']):>5} "
              f"{str(comps['c4']):>5} {str(comps['c5_vol']):>5} "
              f"{sigma_val:>7.3f} {umbral:>6.3f} {marca:>4}")

    print()
    # Diagnóstico verbal por barra
    print("Diagnostico por barra:")
    for b in BARRAS_SENAL:
        if b >= len(df):
            continue
        sigma_val, comps = calcular_sigma(
            df, b, estado, PARAMS, Direccion.LARGA
        )
        razones = []
        if comps['c1_val'] == 0.0:
            razones.append("c1=0 (precio fuera de zona R_k)")
        elif comps['c1_val'] == 1.0:
            razones.append("c1=1.0 (k impar, no cardinal)")
        if not comps['c2']:
            dt = b - T0
            razones.append(
                f"c2=False (dt={dt}, no es ciclo/squareout/fib)"
            )
        if not comps['c3']:
            razones.append("c3=False (precio bajo angulo 1x1)")
        if not comps['c4']:
            razones.append("c4=False (precio fuera del arco)")
        if not razones:
            razones.append("todo OK")
        print(f"  barra {b:>3}: " + " | ".join(razones))


diagnosticar("A (plantado)", P0_PLANTADO, T0_PLANTADO)
diagnosticar("B (dinamico)", P0_DINAMICO, T0_DINAMICO)


# ══════════════════════════════════════════════════════════════
#  PARTE 2 — Identificar las entradas espurias del backtest
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("PARTE 2 -- ENTRADAS REALES DEL BACKTEST (las 4 espurias)")
print("=" * 78)

senales = ejecutar_backtest(df, PARAMS, verbose=False)
print(f"Total de entradas: {len(senales)}")
print()
print(f"{'#':>2} {'b_in':>5} {'b_out':>5} {'P_in':>10} {'P_out':>10} "
      f"{'sigma':>7} {'PnL%':>7} {'causa':>15}")
print("-" * 78)
for i, s in enumerate(senales, 1):
    print(f"{i:>2d} {s.barra_entrada:>5d} {s.barra_salida:>5d} "
          f"{s.precio_entrada:>10,.1f} {s.precio_salida:>10,.1f} "
          f"{s.sigma_entrada:>7.3f} {100*s.pnl_pct:>+6.2f}% "
          f"{s.causa_salida:>15}")

# Para cada entrada espuria, mostrar el desglose en el momento de la entrada
print("\nDesglose de componentes en cada entrada:")
for i, s in enumerate(senales, 1):
    b = s.barra_entrada
    print(f"\n  Entrada #{i} en barra {b} @ {s.precio_entrada:,.1f}")
    print(f"    componentes: c1_val={s.componentes.get('c1_val')}, "
          f"c2={s.componentes.get('c2')}, "
          f"c3={s.componentes.get('c3')}, "
          f"c4={s.componentes.get('c4')}, "
          f"c5_vol={s.componentes.get('c5_vol')}")
    print(f"    sigma={s.sigma_entrada:.3f}  nivel_mkt={s.nivel_mercado}  "
          f"umbral={sigma_umbral(s.nivel_mercado):.2f}")
    es_planta = b in BARRAS_SENAL or any(
        abs(b - bs) <= 8 for bs in BARRAS_SENAL
    )
    print(f"    coincide con barra plantada (+-8): {es_planta}")


# ══════════════════════════════════════════════════════════════
#  PARTE 3 — Sigma a lo largo de TODAS las barras señal con
#            ambos escenarios, en formato comparativo
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("PARTE 3 -- COMPARATIVA SIGMA(plantado) vs SIGMA(dinamico)")
print("=" * 78)
estado_A = EstadoSistema(P0=P0_PLANTADO, T0=T0_PLANTADO)
estado_B = EstadoSistema(P0=P0_DINAMICO, T0=T0_DINAMICO)
print(f"{'barra':>5} {'sigma_A':>9} {'sigma_B':>9} {'umbral':>7} "
      f"{'A_pasa':>7} {'B_pasa':>7}")
print("-" * 78)
for b in BARRAS_SENAL:
    if b >= len(df):
        continue
    sA, _ = calcular_sigma(df, b, estado_A, PARAMS, Direccion.LARGA)
    sB, _ = calcular_sigma(df, b, estado_B, PARAMS, Direccion.LARGA)
    nivel_mkt = calcular_nivel_mercado(df, b)
    u = sigma_umbral(nivel_mkt)
    print(f"{b:>5d} {sA:>9.3f} {sB:>9.3f} {u:>7.3f} "
          f"{'SI' if sA >= u else 'NO':>7} "
          f"{'SI' if sB >= u else 'NO':>7}")

print("\n" + "=" * 78)
print("FIN DEL DIAGNOSTICO")
print("=" * 78)
