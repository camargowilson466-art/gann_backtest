"""
exp4_multi_activo.py — Exp 4 (Baseline + MA200) sobre BTC, SOL, ETH.
Cero reoptimizacion: los mismos parametros calibrados para los tres.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import List, Optional
import sys
sys.path.insert(0, '.')

from sistema_gann import (
    Parametros, EstadoSistema, Direccion,
    calcular_sigma, sigma_umbral,
    detectar_evento_extremo, contar_barras_acumulacion,
    calcular_nivel_mercado, nivel_inferior_a, calcular_stop_jenkins,
)
from simulador import Senal, ejecutar_backtest


def crear_params():
    return Parametros(w1=0.20, w2=0.40, w3=0.20, w4=0.10,
                      eps=0.02, N_vref=20, modo_stop='normal')

PARAMS = crear_params()


def cargar(path):
    df = pd.read_csv(path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
    cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    df = (df[cols].dropna()
          .drop_duplicates('timestamp')
          .sort_values('timestamp')
          .reset_index(drop=True))
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().reset_index(drop=True)
    return df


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
        return {'n': n, 'WR': 0.0, 'RR': 0.0, 'E_norm': -1.0,
                'n_win': 0, 'n_loss': len(pers)}
    if not pers:
        return {'n': n, 'WR': 1.0, 'RR': float('inf'), 'E_norm': 1.0,
                'n_win': len(gans), 'n_loss': 0}
    RR = (sum(gans)/len(gans)) / (sum(pers)/len(pers))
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
    return {año: calcular_E(por_año[año]) for año in sorted(por_año.keys())}


def ejecutar_backtest_ma200(df, params, barra_inicio=30):
    """Copia de ejecutar_backtest con gate MA200 en la evaluacion de entrada."""
    df = df.reset_index(drop=True)
    N = len(df)
    ma200 = df['close'].rolling(window=200, min_periods=1).mean()

    idx0 = int(df['close'].iloc[:barra_inicio].idxmin())
    estado = EstadoSistema(P0=float(df['close'].iloc[idx0]), T0=idx0)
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
                senal_actual.precio_entrada, modo=params.modo_stop)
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

            # FILTRO MA200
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


def imprimir_trades(senales, label):
    print(f"\n  {label} lista de trades (n={len(senales)}):")
    print(f"  {'#':>3} {'fecha_in':>12} {'fecha_out':>12} "
          f"{'P_in':>12} {'P_out':>12} {'PnL%':>8} {'causa':>16}")
    print("  " + "-" * 78)
    for i, s in enumerate(senales, 1):
        f_in = s.fecha_entrada.date() if hasattr(s.fecha_entrada, 'date') else s.fecha_entrada
        f_out = s.fecha_salida.date() if hasattr(s.fecha_salida, 'date') else s.fecha_salida
        print(f"  {i:>3d} {str(f_in):>12} {str(f_out):>12} "
              f"{s.precio_entrada:>12,.4f} {s.precio_salida:>12,.4f} "
              f"{100*s.pnl_pct:>+7.2f}% {s.causa_salida:>16}")


ACTIVOS = [
    ('BTC', Path(r'C:\Users\camar\datos_gann\BTCUSDT_1d_norm.csv')),
    ('SOL', Path(r'C:\Users\camar\datos_gann\SOLUSDT_1d.csv')),
    ('ETH', Path(r'C:\Users\camar\datos_gann\ETHUSDT_1d.csv')),
]

resultados = {}

print("=" * 80)
print("EXP 4 (Baseline + MA200) -- BTC, SOL, ETH")
print("=" * 80)
print(f"Params: w1={PARAMS.w1} w2={PARAMS.w2} w3={PARAMS.w3} "
      f"w4={PARAMS.w4} eps={PARAMS.eps} stop={PARAMS.modo_stop}")
print("Filtro MA200: no LONG si close[t] < MA200[t]")

for nombre, ruta in ACTIVOS:
    print("\n" + "=" * 80)
    print(f"ACTIVO: {nombre}  archivo={ruta.name}")
    print("=" * 80)
    try:
        df = cargar(ruta)
    except Exception as e:
        print(f"ERROR cargando {ruta}: {e}")
        continue

    print(f"  Barras: {len(df)}")
    print(f"  Periodo: {df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")

    # Baseline SIN filtro
    sen_base = ejecutar_backtest(df, PARAMS, verbose=False)
    m_base = calcular_E(sen_base)

    # Con filtro MA200
    sen_ma = ejecutar_backtest_ma200(df, PARAMS)
    m_ma = calcular_E(sen_ma)

    # Eliminados por MA200
    barras_base = set(s.barra_entrada for s in sen_base)
    barras_ma = set(s.barra_entrada for s in sen_ma)
    eliminados = barras_base - barras_ma
    añadidos = barras_ma - barras_base

    print(f"\n  BASELINE (sin MA200):")
    print(f"    n={m_base['n']}  WR={m_base['WR']:.2%}  "
          f"RR={m_base['RR']:.3f}  E_norm={m_base['E_norm']:+.4f}")

    print(f"\n  BASELINE + MA200:")
    print(f"    n={m_ma['n']}  WR={m_ma['WR']:.2%}  "
          f"RR={m_ma['RR']:.3f}  E_norm={m_ma['E_norm']:+.4f}")
    if m_ma['n'] < 20:
        print(f"    *** AVISO: n={m_ma['n']} < 20, muestra chica.")
    print(f"    Trades eliminados por MA200 (vs baseline): {len(eliminados)}")
    print(f"    Trades nuevos introducidos por reset de pivote: {len(añadidos)}")

    # Por año
    año_ma = E_por_año(sen_ma)
    print(f"\n  E_norm por año (con MA200):")
    for año, m in año_ma.items():
        print(f"    {año}: n={m['n']:>3d}  WR={m['WR']:>6.2%}  "
              f"RR={m['RR'] if m['RR']!=float('inf') else 99.99:>7.3f}  "
              f"E_norm={m['E_norm']:+.4f}")

    # Eliminados por año
    elim_año = {}
    for s in sen_base:
        if s.barra_entrada in eliminados:
            a = s.fecha_entrada.year
            elim_año[a] = elim_año.get(a, 0) + 1
    print(f"  Eliminados por año: {dict(sorted(elim_año.items()))}")

    imprimir_trades(sen_ma, nombre)

    resultados[nombre] = {
        'barras': len(df),
        'periodo': [str(df['timestamp'].min().date()), str(df['timestamp'].max().date())],
        'baseline': {k: (float(v) if isinstance(v, (int, float)) else v)
                     for k, v in m_base.items()},
        'ma200': {k: (float(v) if isinstance(v, (int, float)) else v)
                  for k, v in m_ma.items()},
        'eliminados_total': len(eliminados),
        'añadidos_total': len(añadidos),
        'por_año': {str(a): m for a, m in año_ma.items()},
    }

# ══════════════════════════════════════════════════════════════
# COMPARACION FINAL
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("COMPARACION FINAL (Baseline + MA200)")
print("=" * 80)

header = f"  {'metrica':<25}  {'BTC':>12}  {'SOL':>12}  {'ETH':>12}"
print(header)
print("  " + "-" * (len(header) - 2))

def fmt_E(r, año):
    m = r['por_año'].get(str(año))
    if m is None:
        return f"{'--':>12}"
    return f"{m['E_norm']:+.3f} n={m['n']}"

def row(metric, values):
    print(f"  {metric:<25}  " + "  ".join(f"{v:>12}" for v in values))

row("n total",
    [resultados[k]['ma200']['n'] for k in ['BTC', 'SOL', 'ETH']])

def fmt_float(v, prec=4):
    if isinstance(v, float):
        return f"{v:+.{prec}f}" if v != 1e9 else "inf"
    return str(v)

row("E_norm total",
    [fmt_float(resultados[k]['ma200']['E_norm']) for k in ['BTC', 'SOL', 'ETH']])

row("WR total",
    [f"{resultados[k]['ma200']['WR']:.2%}" for k in ['BTC', 'SOL', 'ETH']])

row("RR total",
    [f"{resultados[k]['ma200']['RR']:.3f}" if resultados[k]['ma200']['RR'] != float('inf') else 'inf'
     for k in ['BTC', 'SOL', 'ETH']])

print()
print("  E_norm por año relevante:")
for año in [2018, 2020, 2022, 2023, 2024]:
    row(f"  {año}",
        [fmt_E(resultados[k], año) for k in ['BTC', 'SOL', 'ETH']])

print()
print("  Años bear (2018 + 2022):")
for año in [2018, 2022]:
    row(f"  {año}",
        [fmt_E(resultados[k], año) for k in ['BTC', 'SOL', 'ETH']])

print()
print("  Años bull (2020 + 2023 + 2024):")
for año in [2020, 2023, 2024]:
    row(f"  {año}",
        [fmt_E(resultados[k], año) for k in ['BTC', 'SOL', 'ETH']])

with open('exp4_multi_activo.json', 'w') as f:
    json.dump(resultados, f, indent=2, default=str)
print("\nResultados guardados en exp4_multi_activo.json")
