# analisis_v51.py
import json
import numpy as np
from pathlib import Path
from scipy import stats

jsons = sorted(Path('.').glob('resultados_backtest_*.json'))
if not jsons:
    print("No se encontro JSON")
    exit()
with open(jsons[-1]) as f:
    res = json.load(f)

print("="*60)
print("ANALISIS v5.1 -- MEJORAS JENKINS CAPS. 8, 9, 11")
print("="*60)

# Metricas
for per, m in res.get('metricas',{}).items():
    n  = m.get('n',0)
    En = m.get('E_norm','--')
    WR = m.get('WR','--')
    SR = m.get('Sharpe','--')
    print(f"  {per:15s}: n={n:4d}  E={En}  WR={WR}  SR={SR}")

# H1 manual
m_oos = res.get('metricas',{}).get('test_oos',{})
# Try to get pnls from top20 or reconstruct
# Since we don't store pnls in the standard JSON, use metricas
n_oos = m_oos.get('n', 0)
en_oos = m_oos.get('E_norm', -1)
print(f"\n  OOS: n={n_oos} trades, E_norm={en_oos}")

# Tests de hipotesis
print(f"\nTests de hipotesis:")
for h, resultado in res.get('tests_hipotesis', {}).items():
    if isinstance(resultado, dict):
        estado = ('OK' if resultado.get('aceptada')
                  else ('FAIL' if resultado.get('aceptada') is False
                        else '?'))
        p_val = resultado.get('p_valor', '?')
        print(f"  [{estado}] {h}: aceptada={resultado.get('aceptada')} p={p_val}")

# Parametros calibrados
p = res.get('params_optimos',{})
if p:
    print(f"\nParametros calibrados v5.1:")
    for k,v in p.items():
        print(f"    {k} = {v}")

# Comparativa v5.0 vs v5.1
print(f"\nCOMPARATIVA:")
print(f"  {'Metrica':15s} {'v5.0':>12} {'v5.1':>12}")
print(f"  {'-'*42}")
prev = {'E_norm':0.3298,'n':40,'MDD':-0.343}
for k in ['E_norm','n','MDD']:
    v0 = prev.get(k,'--')
    v1 = m_oos.get(k,'--')
    print(f"  {k:15s} {str(v0):>12} {str(v1):>12}")

# Validacion cruzada
vc = res.get('validacion_cruzada', {})
if vc:
    print(f"\nValidacion cruzada temporal:")
    print(f"  Folds positivos: {vc.get('folds_positivos')}/{vc.get('n_folds')}")
    print(f"  Media +/- std: {vc.get('media')} +/- {vc.get('std')}")

# Top combinaciones
print(f"\nTop 3 combinaciones:")
for r in res.get('top20_combinaciones', [])[:3]:
    modo = r.get('modo_stop', '?')
    print(f"  w1={r['w1']} w2={r['w2']} w3={r['w3']} w4={r['w4']} "
          f"eps={r['eps']} modo={modo} -> E={r['E_norm']:.4f} n={r['n']}")
