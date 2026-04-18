"""
experimento_fix.py — Experimento aislado que aplica el fix propuesto
y mide tasa_deteccion + E_norm SIN modificar el codigo de produccion.

Fix propuesto (2 cambios pequenos):
  FIX-1: Pasar pivote inicial explicito al backtest cuando se valida
         contra ground truth conocido. Evita el desajuste P0/T0.
  FIX-2: No reiniciar P0/T0 en INVALIDACION por stop (solo en
         EVENTO_EXTREMO o nuevo minimo estructural). Semanticamente
         correcto: un trade stopped-out no cambia el pivote mayor.

Este script copia ejecutar_backtest() y le aplica los dos fixes
localmente, sin tocar simulador.py.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import sys
sys.path.insert(0, '.')

from sistema_gann import (
    Parametros, EstadoSistema, Direccion,
    calcular_sigma, sigma_umbral,
    detectar_evento_extremo, contar_barras_acumulacion,
    calcular_nivel_mercado, nivel_inferior_a,
    calcular_stop_jenkins,
)
from simulador import Senal, ejecutar_backtest as ejecutar_backtest_original
from calibrador import calcular_metricas


def ejecutar_backtest_fixed(
    df: pd.DataFrame,
    params: Parametros,
    barra_inicio: int = 30,
    pivote_inicial: Optional[Tuple[int, float]] = None,  # FIX-1
    verbose: bool = False,
) -> List[Senal]:
    """Copia de ejecutar_backtest() con FIX-1 y FIX-2 aplicados."""
    df = df.reset_index(drop=True)
    N = len(df)

    # FIX-1: usar pivote inicial explicito si se proporciona
    if pivote_inicial is not None:
        T0_init, P0_init = pivote_inicial
        estado = EstadoSistema(P0=float(P0_init), T0=int(T0_init))
    else:
        idx0 = int(df['close'].iloc[:barra_inicio].idxmin())
        estado = EstadoSistema(
            P0=float(df['close'].iloc[idx0]),
            T0=idx0,
        )

    senales: List[Senal] = []
    senal_actual: Optional[Senal] = None
    senal_id = 0

    for t in range(barra_inicio, N):
        P = float(df['close'].iloc[t])
        fecha = df['timestamp'].iloc[t]

        if estado.cooldown > 0:
            estado.cooldown -= 1
            continue

        if detectar_evento_extremo(df, t, k=params.k_extreme):
            if senal_actual is not None:
                senal_actual.calcular_pnl(P)
                senal_actual.barra_salida = t
                senal_actual.fecha_salida = fecha
                senal_actual.causa_salida = 'EVENTO_EXTREMO'
                senales.append(senal_actual)
                senal_actual = None
            estado.P0 = P
            estado.T0 = t
            estado.senal_activa = False
            estado.cooldown = params.k_cool
            continue

        nivel = calcular_nivel_mercado(df, t)
        umbral = sigma_umbral(nivel)
        dir_cand = Direccion.LARGA if nivel >= 0 else Direccion.LARGA

        if senal_actual is not None:
            stop_jenkins = calcular_stop_jenkins(
                senal_actual.precio_entrada, modo=params.modo_stop
            )
            R_n1 = nivel_inferior_a(senal_actual.precio_entrada, estado.P0)

            invalidar_por_stop = P < stop_jenkins
            invalidar_por_nivel = (
                df['close'].iloc[t] < R_n1
                and P < R_n1 * (1 - params.eps)
            )
            invalidar = invalidar_por_stop or invalidar_por_nivel

            if invalidar:
                senal_actual.calcular_pnl(P)
                senal_actual.barra_salida = t
                senal_actual.fecha_salida = fecha
                senal_actual.causa_salida = 'INVALIDACION'
                senales.append(senal_actual)
                senal_actual = None
                # FIX-2: NO reiniciar P0/T0 en invalidacion.
                # Un stop-out de un trade individual no cambia el
                # pivote estructural mayor. Solo se actualiza por
                # EVENTO_EXTREMO o nuevo minimo (mas abajo).
                estado.senal_activa = False
                continue

        if senal_actual is None:
            sigma_val, comps = calcular_sigma(df, t, estado, params, dir_cand)
            dt_acum = contar_barras_acumulacion(df, t)
            Vt = float(df['volume'].iloc[t])
            Vref = comps['Vref']

            ok = (sigma_val >= umbral and Vt > Vref and dt_acum >= params.N_acum)
            if ok:
                senal_id += 1
                senal_actual = Senal(
                    id=senal_id,
                    barra_entrada=t,
                    fecha_entrada=fecha,
                    precio_entrada=P,
                    direccion=dir_cand,
                    nivel_mercado=nivel,
                    sigma_entrada=sigma_val,
                    stop_precio=calcular_stop_jenkins(P, modo=params.modo_stop),
                    componentes=comps,
                )
                estado.senal_activa = True
                estado.precio_entrada = P
                if verbose:
                    print(f"[{t}] SENAL @ {P:.0f} sigma={sigma_val:.2f}")

        # Actualizar pivote por nuevo minimo estructural
        if senal_actual is None:
            ventana = min(20, t)
            minimo_local = df['close'].iloc[max(0, t - ventana):t].min()
            if P < minimo_local and P < estado.P0 * 0.90:
                estado.P0 = P
                estado.T0 = t

    if senal_actual is not None:
        P_fin = float(df['close'].iloc[-1])
        senal_actual.calcular_pnl(P_fin)
        senal_actual.barra_salida = N - 1
        senal_actual.fecha_salida = df['timestamp'].iloc[-1]
        senal_actual.causa_salida = 'FIN_PERIODO'
        senales.append(senal_actual)

    return senales


# ══════════════════════════════════════════════════════════════
RUTA_CSV = Path('./datos_gann/SYNTH_1d_v2.csv')
RUTA_MAPA = Path('./datos_gann/SYNTH_mapa_v2.json')

df = pd.read_csv(RUTA_CSV)
df['timestamp'] = pd.to_datetime(df['timestamp'])
for c in ['open', 'high', 'low', 'close', 'volume']:
    df[c] = pd.to_numeric(df[c])

with open(RUTA_MAPA) as f:
    mapa = json.load(f)

P0_PLANTADO = mapa['P0']
PARAMS = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, N_acum=1, k_cool=3,
    k_extreme=4.0, radio_arco=90.0,
    escala_tf=1.0, modo_stop='normal'
)

barras_deben = {s['barra'] for s in mapa['senales_esperadas']
                if s['debe_ejecutar']}
barras_no = {s['barra'] for s in mapa['senales_esperadas']
             if not s['debe_ejecutar']}


def medir(senales, etiqueta):
    detectadas = set()
    falsos_positivos = []
    for s in senales:
        b = s.barra_entrada
        for be in barras_deben:
            if abs(b - be) <= 8:
                detectadas.add(be)
        for bn in barras_no:
            if abs(b - bn) <= 3:
                falsos_positivos.append(b)
    no_detectadas = barras_deben - detectadas
    tasa = len(detectadas) / max(len(barras_deben), 1)
    m = calcular_metricas(senales)
    print(f"\n  >> {etiqueta}")
    print(f"     entradas: {len(senales)}")
    print(f"     detectadas: {len(detectadas)}/{len(barras_deben)} "
          f"({tasa:.0%})")
    print(f"     no detectadas: {sorted(no_detectadas)}")
    print(f"     falsos positivos: {falsos_positivos}")
    print(f"     E_norm: {m['E_norm']}  WR: {m['WR']}  RR: {m['RR']}  n: {m['n']}")
    print(f"     flujo cronologico:")
    for s in senales:
        print(f"       b_in={s.barra_entrada:>3} -> b_out={s.barra_salida:>3} "
              f"({s.causa_salida:>14})  P_in={s.precio_entrada:>8,.0f}  "
              f"sigma={s.sigma_entrada:.2f}  c1={s.componentes.get('c1_val')} "
              f"c2={s.componentes.get('c2')} c3={s.componentes.get('c3')} "
              f"c4={s.componentes.get('c4')}")
    return tasa, m


print("=" * 78)
print("EXPERIMENTO -- VALIDACION DEL FIX PROPUESTO")
print("=" * 78)

print("\n[1] BASELINE (codigo actual, sin fix)")
print("    pivote dinamico = idxmin(close[:30])")
sen_base = ejecutar_backtest_original(df, PARAMS, verbose=False)
medir(sen_base, "Baseline")

print("\n[2] SOLO FIX-1 (pivote inicial explicito (P0=10000, T0=0))")
print("    sin tocar el reset en INVALIDACION")
# Aplicamos solo FIX-1 monkey-patcheando: usamos la version fixed
# pero forzando que SI resetee en invalidacion para emular FIX-1 solo.
# Mas simple: copiamos la version original y le pasamos el pivote.
def ejecutar_solo_fix1(df, params):
    df = df.reset_index(drop=True)
    N = len(df)
    estado = EstadoSistema(P0=10000.0, T0=0)
    senales = []
    senal_actual = None
    senal_id = 0
    for t in range(30, N):
        P = float(df['close'].iloc[t])
        fecha = df['timestamp'].iloc[t]
        if estado.cooldown > 0:
            estado.cooldown -= 1
            continue
        if detectar_evento_extremo(df, t, k=params.k_extreme):
            if senal_actual is not None:
                senal_actual.calcular_pnl(P)
                senal_actual.barra_salida = t
                senal_actual.fecha_salida = fecha
                senal_actual.causa_salida = 'EVENTO_EXTREMO'
                senales.append(senal_actual)
                senal_actual = None
            estado.P0 = P
            estado.T0 = t
            estado.senal_activa = False
            estado.cooldown = params.k_cool
            continue
        nivel = calcular_nivel_mercado(df, t)
        umbral = sigma_umbral(nivel)
        dir_cand = Direccion.LARGA
        if senal_actual is not None:
            stop_jenkins = calcular_stop_jenkins(
                senal_actual.precio_entrada, modo=params.modo_stop)
            R_n1 = nivel_inferior_a(senal_actual.precio_entrada, estado.P0)
            invalidar_por_stop = P < stop_jenkins
            invalidar_por_nivel = (df['close'].iloc[t] < R_n1
                                   and P < R_n1 * (1 - params.eps))
            invalidar = invalidar_por_stop or invalidar_por_nivel
            if invalidar:
                senal_actual.calcular_pnl(P)
                senal_actual.barra_salida = t
                senal_actual.fecha_salida = fecha
                senal_actual.causa_salida = 'INVALIDACION'
                senales.append(senal_actual)
                senal_actual = None
                # COMPORTAMIENTO ORIGINAL: resetear pivote
                estado.P0 = R_n1
                estado.T0 = t
                estado.senal_activa = False
                continue
        if senal_actual is None:
            sigma_val, comps = calcular_sigma(df, t, estado, params, dir_cand)
            dt_acum = contar_barras_acumulacion(df, t)
            Vt = float(df['volume'].iloc[t])
            Vref = comps['Vref']
            ok = (sigma_val >= umbral and Vt > Vref and dt_acum >= params.N_acum)
            if ok:
                senal_id += 1
                senal_actual = Senal(
                    id=senal_id, barra_entrada=t, fecha_entrada=fecha,
                    precio_entrada=P, direccion=dir_cand, nivel_mercado=nivel,
                    sigma_entrada=sigma_val,
                    stop_precio=calcular_stop_jenkins(P, modo=params.modo_stop),
                    componentes=comps,
                )
                estado.senal_activa = True
                estado.precio_entrada = P
        if senal_actual is None:
            ventana = min(20, t)
            minimo_local = df['close'].iloc[max(0, t - ventana):t].min()
            if P < minimo_local and P < estado.P0 * 0.90:
                estado.P0 = P
                estado.T0 = t
    if senal_actual is not None:
        P_fin = float(df['close'].iloc[-1])
        senal_actual.calcular_pnl(P_fin)
        senal_actual.barra_salida = N - 1
        senal_actual.fecha_salida = df['timestamp'].iloc[-1]
        senal_actual.causa_salida = 'FIN_PERIODO'
        senales.append(senal_actual)
    return senales

sen_f1 = ejecutar_solo_fix1(df, PARAMS)
medir(sen_f1, "Solo FIX-1")

print("\n[3] FIX-1 + FIX-2 (pivote explicito + no reset en invalidacion)")
sen_full = ejecutar_backtest_fixed(
    df, PARAMS, pivote_inicial=(0, 10000.0), verbose=False
)
medir(sen_full, "FIX-1 + FIX-2")

print("\n" + "=" * 78)
print("RESUMEN")
print("=" * 78)
