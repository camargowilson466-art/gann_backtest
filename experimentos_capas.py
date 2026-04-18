"""
experimentos_capas.py — 4 experimentos para medir el aporte de cada
capa del sistema Gann-Jenkins sobre BTC 1D (dataset completo).

Exp 1: Baseline (sistema completo)
Exp 2: w1=0 (sin niveles R_k)
Exp 3: w2 solo ciclos 90d (sin squareouts ni Fibonacci)
Exp 4: Baseline + filtro MA200 (no LONG si P < MA200)
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import List, Optional
import sys
sys.path.insert(0, '.')

import sistema_gann
from sistema_gann import (
    Parametros, EstadoSistema, Direccion,
    calcular_sigma, sigma_umbral,
    detectar_evento_extremo, contar_barras_acumulacion,
    calcular_nivel_mercado, nivel_inferior_a, calcular_stop_jenkins,
    CICLOS_CIRCULO,
)
from simulador import Senal, ejecutar_backtest

# Guardar originales
activar_w2_original = sistema_gann.activar_w2


def calcular_E(senales):
    n = len(senales)
    if n == 0:
        return {'n': 0, 'WR': 0.0, 'RR': 0.0, 'E_norm': -1.0,
                'n_win': 0, 'n_loss': 0}
    pnls = [s.pnl_pct for s in senales]
    gans = [p for p in pnls if p > 0]
    pers = [abs(p) for p in pnls if p < 0]
    WR = len(gans) / n
    if not gans:
        E = -1.0
        RR = 0.0
    elif not pers:
        E = 1.0
        RR = float('inf')
    else:
        RR = (sum(gans) / len(gans)) / (sum(pers) / len(pers))
        num = WR * RR - (1 - WR)
        den = WR * RR + (1 - WR)
        E = num / den
    return {'n': n, 'WR': WR, 'RR': RR, 'E_norm': E,
            'n_win': len(gans), 'n_loss': len(pers)}


def E_por_año(senales):
    por_año = {}
    for s in senales:
        año = s.fecha_entrada.year if hasattr(s.fecha_entrada, 'year') else 0
        por_año.setdefault(año, []).append(s)
    result = {}
    for año in sorted(por_año.keys()):
        m = calcular_E(por_año[año])
        result[año] = m
    return result


def imprimir_trades(senales, label, max_lines=100):
    print(f"\n  {label} -- lista de trades (n={len(senales)}):")
    print(f"  {'#':>3} {'fecha_in':>12} {'fecha_out':>12} "
          f"{'P_in':>10} {'P_out':>10} {'PnL%':>8} {'causa':>16}")
    print("  " + "-" * 74)
    for i, s in enumerate(senales[:max_lines], 1):
        f_in = s.fecha_entrada.date() if hasattr(s.fecha_entrada, 'date') else s.fecha_entrada
        f_out = s.fecha_salida.date() if hasattr(s.fecha_salida, 'date') else s.fecha_salida
        print(f"  {i:>3d} {str(f_in):>12} {str(f_out):>12} "
              f"{s.precio_entrada:>10,.0f} {s.precio_salida:>10,.0f} "
              f"{100*s.pnl_pct:>+7.2f}% {s.causa_salida:>16}")
    if len(senales) > max_lines:
        print(f"  ... ({len(senales)-max_lines} trades mas omitidos)")


def cargar_btc():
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
        if cl in ['open', 'o']: rename[c] = 'open'
        if cl in ['high', 'h']: rename[c] = 'high'
        if cl in ['low', 'l']: rename[c] = 'low'
        if cl in ['close', 'c']: rename[c] = 'close'
        if cl in ['volume', 'v', 'vol']: rename[c] = 'volume'
    df.rename(columns=rename, inplace=True)
    cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    df = (df[cols].dropna()
          .drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True))
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().reset_index(drop=True)
    return df


df = cargar_btc()
print("=" * 78)
print("EXPERIMENTOS DE CAPAS -- BTC 1D dataset completo")
print("=" * 78)
print(f"Dataset: {len(df)} barras  {df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")

# Parametros base (calibrados)
def crear_params(w1=0.20, w2=0.40, w3=0.20, w4=0.10):
    """Crea Parametros bypasseando la validacion de jerarquia."""
    p = Parametros(w1=0.20, w2=0.40, w3=0.20, w4=0.10,
                   eps=0.02, N_vref=20, modo_stop='normal')
    # Mutacion directa (bypass __post_init__ ya ejecutado)
    p.w1 = w1
    p.w2 = w2
    p.w3 = w3
    p.w4 = w4
    return p


PARAMS_BASE = crear_params()
print(f"\nParametros base: w1={PARAMS_BASE.w1} w2={PARAMS_BASE.w2} "
      f"w3={PARAMS_BASE.w3} w4={PARAMS_BASE.w4} "
      f"eps={PARAMS_BASE.eps} stop={PARAMS_BASE.modo_stop}")

# Asegurar activar_w2 original
sistema_gann.activar_w2 = activar_w2_original

resultados = {}

# ══════════════════════════════════════════════════════════════
# EXP 1 — BASELINE
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("EXP 1 -- BASELINE (sistema completo)")
print("=" * 78)
sistema_gann.activar_w2 = activar_w2_original
sen1 = ejecutar_backtest(df, PARAMS_BASE, verbose=False)
m1 = calcular_E(sen1)
print(f"  n={m1['n']}  WR={m1['WR']:.2%}  RR={m1['RR']:.3f}  E_norm={m1['E_norm']:+.4f}")
print(f"  n_win={m1['n_win']}  n_loss={m1['n_loss']}")
año1 = E_por_año(sen1)
print("  E_norm por año:")
for año, m in año1.items():
    print(f"    {año}: n={m['n']:>3d}  WR={m['WR']:>6.2%}  "
          f"RR={m['RR'] if m['RR']!=float('inf') else 99.99:>7.3f}  E_norm={m['E_norm']:+.4f}")
imprimir_trades(sen1, "Exp1", max_lines=200)
resultados['exp1'] = {'metricas': m1, 'por_año': año1, 'trades_barras': [s.barra_entrada for s in sen1]}

# ══════════════════════════════════════════════════════════════
# EXP 2 — w1 = 0 (sin R_k)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("EXP 2 -- w1 = 0 (sin niveles R_k de precio)")
print("=" * 78)
PARAMS_EXP2 = crear_params(w1=0.0, w2=0.40, w3=0.20, w4=0.10)
print(f"  Params: w1={PARAMS_EXP2.w1} w2={PARAMS_EXP2.w2} "
      f"w3={PARAMS_EXP2.w3} w4={PARAMS_EXP2.w4}")
sistema_gann.activar_w2 = activar_w2_original
sen2 = ejecutar_backtest(df, PARAMS_EXP2, verbose=False)
m2 = calcular_E(sen2)
print(f"  n={m2['n']}  WR={m2['WR']:.2%}  RR={m2['RR']:.3f}  E_norm={m2['E_norm']:+.4f}")
año2 = E_por_año(sen2)
print("  E_norm por año:")
for año, m in año2.items():
    print(f"    {año}: n={m['n']:>3d}  WR={m['WR']:>6.2%}  "
          f"RR={m['RR'] if m['RR']!=float('inf') else 99.99:>7.3f}  E_norm={m['E_norm']:+.4f}")
if m2['n'] < 5:
    print(f"\n  AVISO: n={m2['n']} < 5, muestra insuficiente para conclusiones.")
imprimir_trades(sen2, "Exp2", max_lines=200)
barras2 = set(s.barra_entrada for s in sen2)
barras1 = set(s.barra_entrada for s in sen1)
diff_12 = barras1 - barras2
print(f"  Trades eliminados respecto baseline: {len(diff_12)}")
resultados['exp2'] = {'metricas': m2, 'por_año': año2, 'trades_barras': [s.barra_entrada for s in sen2]}


# ══════════════════════════════════════════════════════════════
# EXP 3 — w2 solo ciclos 90d (sin squareouts ni Fibonacci)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("EXP 3 -- w2 solo ciclos del circulo (sin squareouts ni Fibonacci)")
print("=" * 78)
def activar_w2_solo_ciclos(t, T0, P0, tolerancia=1, escala_tf=1.0):
    dt = t - T0
    if dt <= 0:
        return False
    for ciclo in CICLOS_CIRCULO:
        ciclo_escalado = max(1, int(round(ciclo / escala_tf)))
        if abs(dt - ciclo_escalado) <= tolerancia:
            return True
    return False

sistema_gann.activar_w2 = activar_w2_solo_ciclos
print(f"  Params: w1={PARAMS_BASE.w1} w2={PARAMS_BASE.w2} "
      f"w3={PARAMS_BASE.w3} w4={PARAMS_BASE.w4}  (activar_w2 = solo ciclos)")
sen3 = ejecutar_backtest(df, PARAMS_BASE, verbose=False)
m3 = calcular_E(sen3)
print(f"  n={m3['n']}  WR={m3['WR']:.2%}  RR={m3['RR']:.3f}  E_norm={m3['E_norm']:+.4f}")
año3 = E_por_año(sen3)
print("  E_norm por año:")
for año, m in año3.items():
    print(f"    {año}: n={m['n']:>3d}  WR={m['WR']:>6.2%}  "
          f"RR={m['RR'] if m['RR']!=float('inf') else 99.99:>7.3f}  E_norm={m['E_norm']:+.4f}")
if m3['n'] < 5:
    print(f"\n  AVISO: n={m3['n']} < 5, muestra insuficiente para conclusiones.")
imprimir_trades(sen3, "Exp3", max_lines=200)
barras3 = set(s.barra_entrada for s in sen3)
diff_13 = barras1 - barras3
print(f"  Trades eliminados respecto baseline: {len(diff_13)}")
resultados['exp3'] = {'metricas': m3, 'por_año': año3, 'trades_barras': [s.barra_entrada for s in sen3]}

# Restaurar activar_w2
sistema_gann.activar_w2 = activar_w2_original


# ══════════════════════════════════════════════════════════════
# EXP 4 — Baseline + filtro MA200 (no LONG si P < MA200)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("EXP 4 -- Baseline + filtro MA200 (no LONG si P < MA200)")
print("=" * 78)

# Versión modificada de ejecutar_backtest que aplica el filtro MA200
def ejecutar_backtest_ma200(df, params, barra_inicio=30, verbose=False):
    df = df.reset_index(drop=True)
    N = len(df)
    # Pre-calcular MA200
    ma200 = df['close'].rolling(window=200, min_periods=1).mean()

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
        dir_cand = Direccion.LARGA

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

            # ── FILTRO MA200 ──
            # Solo LONG, así que rechazar si P < MA200[t]
            if ok and P < float(ma200.iloc[t]):
                ok = False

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

sistema_gann.activar_w2 = activar_w2_original
sen4 = ejecutar_backtest_ma200(df, PARAMS_BASE, verbose=False)
m4 = calcular_E(sen4)
print(f"  n={m4['n']}  WR={m4['WR']:.2%}  RR={m4['RR']:.3f}  E_norm={m4['E_norm']:+.4f}")
año4 = E_por_año(sen4)
print("  E_norm por año:")
for año, m in año4.items():
    print(f"    {año}: n={m['n']:>3d}  WR={m['WR']:>6.2%}  "
          f"RR={m['RR'] if m['RR']!=float('inf') else 99.99:>7.3f}  E_norm={m['E_norm']:+.4f}")
if m4['n'] < 5:
    print(f"\n  AVISO: n={m4['n']} < 5, muestra insuficiente para conclusiones.")
imprimir_trades(sen4, "Exp4", max_lines=200)
barras4 = set(s.barra_entrada for s in sen4)
diff_14 = barras1 - barras4
print(f"  Trades eliminados respecto baseline: {len(diff_14)}")
# Análisis de qué años se eliminaron
eliminados_por_año = {}
for s in sen1:
    if s.barra_entrada not in barras4:
        año = s.fecha_entrada.year
        eliminados_por_año[año] = eliminados_por_año.get(año, 0) + 1
print(f"  Eliminados por año: {dict(sorted(eliminados_por_año.items()))}")
resultados['exp4'] = {'metricas': m4, 'por_año': año4, 'trades_barras': [s.barra_entrada for s in sen4]}


# ══════════════════════════════════════════════════════════════
# TABLA RESUMEN
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("TABLA RESUMEN -- E_norm por experimento y año")
print("=" * 78)
años = sorted(set().union(*[set(r['por_año'].keys()) for r in resultados.values()]))
print(f"  {'exp':<20}  {'n':>4}  {'WR':>7}  {'RR':>8}  {'E_norm':>8}")
print("  " + "-" * 55)
labels = {
    'exp1': 'Baseline',
    'exp2': 'Sin w1 (R_k)',
    'exp3': 'Solo ciclos 90d',
    'exp4': 'Baseline + MA200',
}
for k in ['exp1', 'exp2', 'exp3', 'exp4']:
    m = resultados[k]['metricas']
    rr_disp = f"{m['RR']:.3f}" if m['RR']!=float('inf') else "inf"
    print(f"  {labels[k]:<20}  {m['n']:>4}  {m['WR']:>6.2%}  {rr_disp:>8}  {m['E_norm']:>+8.4f}")

print(f"\n  E_norm por año:")
header = f"  {'año':<6}" + "".join(f"  {labels[k]:>16}" for k in ['exp1','exp2','exp3','exp4'])
print(header)
print("  " + "-" * (len(header)-2))
for año in años:
    row = f"  {año:<6}"
    for k in ['exp1','exp2','exp3','exp4']:
        m = resultados[k]['por_año'].get(año)
        if m is None:
            row += f"  {'--':>16}"
        else:
            row += f"  n={m['n']:>2d} E={m['E_norm']:>+6.3f}"
    print(row)

# Guardar JSON
def limpiar(obj):
    if isinstance(obj, dict):
        return {str(k): limpiar(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [limpiar(x) for x in obj]
    if isinstance(obj, float):
        if obj == float('inf'): return 1e9
        if obj == float('-inf'): return -1e9
        if obj != obj: return None
    return obj

with open('experimentos_capas.json', 'w') as f:
    json.dump(limpiar(resultados), f, indent=2, default=str)
print("\nResultados guardados en experimentos_capas.json")
