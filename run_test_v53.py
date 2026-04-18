"""
run_test_v53.py — Test de Cambio A (radio dinamico) y Cambio B
(N_acum=14) independiente y combinado.
Linea base: E_norm OOS BTC = 0.441 (v5.2)
"""
import json
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from scipy import stats

sys.path.insert(0, '.')
from sistema_gann import Parametros
from simulador    import ejecutar_backtest
from calibrador   import calcular_metricas, calcular_enorm
from reporte      import test_H1

RUTA_BTC = Path(r'C:\Users\camar\datos_gann\BTCUSDT_1d_norm.csv')
FIN_OOS  = '2022-12-31'
LINEA_BASE_ENORM = 0.441

PARAMS_BASE = dict(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, N_acum=1,
    k_cool=3, k_extreme=4.0,
    radio_arco=90.0,
    escala_tf=1.0, modo_stop='normal'
)


def cargar_btc():
    df = pd.read_csv(RUTA_BTC)
    for col in ['timestamp','open_time','date','Date']:
        if col in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(
                    df[col].astype(float), unit='ms',
                    utc=True, errors='raise')
            except:
                df['timestamp'] = pd.to_datetime(
                    df[col], utc=True, errors='coerce')
            if col != 'timestamp':
                df.drop(columns=[col], errors='ignore', inplace=True)
            break
    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = (df[['timestamp','open','high','low','close','volume']]
          .dropna()
          .drop_duplicates('timestamp')
          .sort_values('timestamp')
          .reset_index(drop=True))
    return df


def evaluar(nombre, params_dict, df_oos):
    try:
        p = Parametros(**params_dict)
    except Exception as e:
        return {'nombre': nombre, 'error': str(e), 'acepta_cambio': False}

    senales = ejecutar_backtest(df_oos, p, verbose=False)
    m = calcular_metricas(senales)
    pnls = [s.pnl_pct for s in senales]
    h1 = test_H1(senales)

    causas = {}
    for s in senales:
        causas[s.causa_salida] = causas.get(s.causa_salida, 0) + 1
    n_inv = causas.get('INVALIDACION', 0)

    E = m['E_norm']
    acepta = isinstance(E, (int, float)) and E >= LINEA_BASE_ENORM

    return {
        'nombre':        nombre,
        'n':             m['n'],
        'E_norm':        E,
        'WR':            m['WR'],
        'RR':            m.get('RR', None),
        'Sharpe':        m['Sharpe'],
        'MDD':           m['MDD'],
        'h1_p':          h1.get('p_valor'),
        'h1_aceptada':   h1.get('aceptada'),
        'invalidaciones': n_inv,
        'pct_inv':       round(n_inv / max(m['n'], 1) * 100, 1),
        'acepta_cambio': acepta,
        'params':        params_dict,
        'pnls':          [round(p, 4) for p in pnls],
    }


def imprimir(r):
    if 'error' in r:
        print(f"\n  [{r['nombre']}]  ERROR: {r['error']}")
        return
    acepta_str = 'ACEPTA' if r.get('acepta_cambio') else 'RECHAZA'
    print(f"\n  [{r['nombre']}]  {acepta_str}")
    print(f"    n={r['n']}  E_norm={r['E_norm']}  "
          f"WR={r['WR']}  Sharpe={r['Sharpe']}")
    print(f"    MDD={r['MDD']}  H1 p={r['h1_p']}")
    print(f"    Invalidaciones: {r['invalidaciones']}/{r['n']} "
          f"({r['pct_inv']}%)")
    if isinstance(r['E_norm'], (int, float)):
        delta = r['E_norm'] - LINEA_BASE_ENORM
        print(f"    Delta E_norm vs linea base: {delta:+.4f}")


def main():
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    print("\n" + "="*65)
    print("  TEST v5.3 CANDIDATO -- CAMBIOS A Y B")
    print(f"  {ts}")
    print("="*65)
    print(f"\n  Linea base: E_norm OOS = {LINEA_BASE_ENORM}")
    print(f"  Regla: aceptar si E_norm >= {LINEA_BASE_ENORM}\n")

    df = cargar_btc()
    df_oos = df[df['timestamp'] > FIN_OOS].copy().reset_index(drop=True)
    print(f"  BTC OOS: {len(df_oos):,} barras "
          f"({df_oos['timestamp'].min().date()} -> "
          f"{df_oos['timestamp'].max().date()})")

    resultados = []

    # CONFIG 0: Linea base v5.2
    print("\n" + "-"*65)
    print("CONFIG 0 -- Linea base v5.2 (confirmar)")
    print("-"*65)
    r0 = evaluar('Linea base v5.2', PARAMS_BASE, df_oos)
    imprimir(r0)
    resultados.append(r0)

    # CONFIG A: Radio dinamico
    print("\n" + "-"*65)
    print("CONFIG A -- Radio dinamico (Jenkins Cap.10)")
    print("-"*65)
    params_A = {**PARAMS_BASE, 'radio_arco': 0.0}
    r_A = evaluar('Cambio A: radio dinamico', params_A, df_oos)
    imprimir(r_A)
    resultados.append(r_A)

    # CONFIG A2: Radio dinamico + w4 aumentado
    print("\n" + "-"*65)
    print("CONFIG A2 -- Radio dinamico + w4=0.15")
    print("-"*65)
    params_A2 = {**PARAMS_BASE, 'radio_arco': 0.0, 'w4': 0.15}
    r_A2 = evaluar('Cambio A2: radio din + w4=0.15', params_A2, df_oos)
    imprimir(r_A2)
    resultados.append(r_A2)

    # CONFIG B: N_acum=14
    print("\n" + "-"*65)
    print("CONFIG B -- N_acum=14 (2 semanas Gann)")
    print("-"*65)
    params_B = {**PARAMS_BASE, 'N_acum': 14}
    r_B = evaluar('Cambio B: N_acum=14', params_B, df_oos)
    imprimir(r_B)
    resultados.append(r_B)

    # CONFIG B2: N_acum=7
    print("\n" + "-"*65)
    print("CONFIG B2 -- N_acum=7 (1 semana)")
    print("-"*65)
    params_B2 = {**PARAMS_BASE, 'N_acum': 7}
    r_B2 = evaluar('Cambio B2: N_acum=7', params_B2, df_oos)
    imprimir(r_B2)
    resultados.append(r_B2)

    # CONFIG AB: Combinado
    mejor_A = r_A if r_A.get('acepta_cambio') else \
              (r_A2 if r_A2.get('acepta_cambio') else None)
    mejor_B = r_B if r_B.get('acepta_cambio') else \
              (r_B2 if r_B2.get('acepta_cambio') else None)

    if mejor_A or mejor_B:
        print("\n" + "-"*65)
        print("CONFIG AB -- Combinado (mejores de A y B)")
        print("-"*65)
        params_AB = dict(PARAMS_BASE)
        if mejor_A:
            params_AB['radio_arco'] = mejor_A['params']['radio_arco']
            if 'w4' in mejor_A['params']:
                params_AB['w4'] = mejor_A['params']['w4']
        if mejor_B:
            params_AB['N_acum'] = mejor_B['params']['N_acum']
        r_AB = evaluar('Cambio AB: combinado', params_AB, df_oos)
        imprimir(r_AB)
        resultados.append(r_AB)
    else:
        print("\n  CONFIG AB omitida -- ningun cambio individual aceptado")

    # RESUMEN
    print("\n" + "="*65)
    print("RESUMEN -- DECISIONES")
    print("="*65)
    print(f"\n  {'Configuracion':35s} {'E_norm':>8} {'n':>5} "
          f"{'Decision':>10}")
    print(f"  {'-'*60}")
    for r in resultados:
        nombre = r['nombre'][:35]
        E = r.get('E_norm', '--')
        n = r.get('n', '--')
        dec = 'ACEPTA' if r.get('acepta_cambio') else 'RECHAZA'
        print(f"  {nombre:35s} {str(E):>8} {str(n):>5} {dec:>10}")

    aceptados = [r for r in resultados if r.get('acepta_cambio')]
    if aceptados:
        mejor = max(aceptados, key=lambda x: x.get('E_norm', -1))
        print(f"\n  -> MEJOR CONFIGURACION: {mejor['nombre']}")
        print(f"    E_norm={mejor['E_norm']}  n={mejor['n']}")
        print(f"    Parametros: {mejor['params']}")
    else:
        print(f"\n  -> NINGUN CAMBIO ACEPTADO")
        print(f"    Sistema permanece en v5.2 sin modificaciones")

    archivo = f'resultados_test_v53_{ts}.json'
    with open(archivo, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp':   ts,
            'linea_base':  LINEA_BASE_ENORM,
            'resultados':  resultados,
        }, f, indent=2, default=str)
    print(f"\n  JSON: {archivo}")
    print("\n[TEST v5.3 COMPLETADO]")


if __name__ == '__main__':
    main()
