# analisis_senales.py — ejecutar despues del backtest
# Muestra distribucion detallada de senales por ano y nivel

import json
import pandas as pd
import numpy as np
from pathlib import Path

# Cargar el JSON mas reciente
jsons = sorted(Path('.').glob('resultados_backtest_*.json'))
if not jsons:
    print("No se encontro JSON de resultados")
    exit()

with open(jsons[-1]) as f:
    res = json.load(f)

print("ANALISIS ADICIONAL — DISTRIBUCION DE SENALES")
print("=" * 55)

params = res['params_optimos']
print(f"\nParametros calibrados:")
for k, v in params.items():
    print(f"  {k} = {v}")

print(f"\nMetricas por periodo:")
for periodo, metricas in res['metricas'].items():
    n = metricas.get('n', 0)
    En = metricas.get('E_norm', '-')
    WR = metricas.get('WR', '-')
    print(f"  {periodo:15s}: n={n:4d}  E_norm={En}  WR={WR}")

print(f"\nValidacion cruzada temporal:")
vc = res.get('validacion_cruzada', {})
print(f"  Folds positivos: {vc.get('folds_positivos')}/{vc.get('n_folds')}")
print(f"  E_norm por fold: {vc.get('enorms_por_fold')}")
print(f"  Media +/- std: {vc.get('media')} +/- {vc.get('std')}")

print(f"\nTests de hipotesis:")
for h, resultado in res.get('tests_hipotesis', {}).items():
    if isinstance(resultado, dict):
        estado = ('OK' if resultado.get('aceptada')
                  else ('FAIL' if resultado.get('aceptada') is False
                        else '?'))
        print(f"  [{estado}] {h}: aceptada={resultado.get('aceptada')}")

print(f"\nTop 3 combinaciones de parametros:")
for r in res.get('top20_combinaciones', [])[:3]:
    print(f"  w1={r['w1']} w2={r['w2']} w3={r['w3']} w4={r['w4']} "
          f"eps={r['eps']} -> E_norm={r['E_norm']:.4f} n={r['n']}")
