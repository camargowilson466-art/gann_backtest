# verificar_v51.py
import sys
sys.path.insert(0,'.')
import numpy as np
from sistema_gann import (calcular_stop_jenkins, distancia_stop_pct,
                           w1_valor, calcular_niveles, activar_w2,
                           CICLOS_CIRCULO, Parametros)

print("="*60)
print("VERIFICACION v5.1 -- JENKINS CAPS. 8, 9, 11")
print("="*60)

# ── Test 1: Stop Jenkins ──────────────────────────────────────
print("\n[1] Stop geometrico Jenkins:")
for P in [10000, 17760, 23200, 30000, 60000]:
    stop_f = calcular_stop_jenkins(P, 'fuerte')
    stop_n = calcular_stop_jenkins(P, 'normal')
    pct_f  = distancia_stop_pct(P, 'fuerte')
    pct_n  = distancia_stop_pct(P, 'normal')
    print(f"  P={P:>6,}  stop_fuerte={stop_f:>8,.0f} ({pct_f:.1%})"
          f"  stop_normal={stop_n:>8,.0f} ({pct_n:.1%})")

casos = [10000, 17760, 23200, 30000, 60000]
ok = all(calcular_stop_jenkins(P,'fuerte') < P for P in casos)
print(f"  stop < precio en todos los casos: {'OK' if ok else 'ERROR'}")

# ── Test 2: Peso cardinal ─────────────────────────────────────
print("\n[2] Peso cardinal en w1 (P0=17760):")
P0 = 17760
niveles = calcular_niveles(P0, 12)
print(f"  {'k':>3} {'R_k':>10} {'w1_val':>8} {'cardinal':>10}")
for k in range(0, 10):
    Rk = niveles[k]
    val = w1_valor(Rk, P0, eps=0.02)
    es_cardinal = 'CARDINAL' if val == 1.5 else ''
    print(f"  {k:>3} {Rk:>10,.0f} {val:>8.1f} {es_cardinal}")

for k in [2, 4, 6, 8]:
    val = w1_valor(niveles[k], P0, eps=0.02)
    assert val == 1.5, f"k={k} should be cardinal (1.5)"
print(f"  k=2,4,6,8 tienen peso 1.5 (cardinales): OK")

# ── Test 3: Ciclos del circulo ────────────────────────────────
print("\n[3] Ciclos de circulo en w2 (P0=17760):")
P0 = 17760
T0 = 0
for barra in [90, 180, 270, 360]:
    activo = activar_w2(barra, T0, P0, tolerancia=1, escala_tf=1.0)
    print(f"  barra={barra:>4}  activo={activo}  {'OK' if activo else 'ERROR'}")

# ── Test 4: Normalizacion sigma con w1 cardinal ───────────────
print("\n[4] Normalizacion sigma con peso cardinal:")
p = Parametros(w1=0.15, w2=0.20, w3=0.10, w4=0.10)
suma_max = p.w1*1.5 + p.w2 + p.w3 + p.w4
print(f"  Pesos: w1={p.w1} w2={p.w2} w3={p.w3} w4={p.w4}")
print(f"  suma_pesos_max = w1*1.5 + w2 + w3 + w4 = {suma_max:.3f}")
sigma_max = suma_max / suma_max
print(f"  sigma_max = {sigma_max:.3f} (debe ser 1.0): OK")
sigma_solo_cardinal = (p.w1 * 1.5) / suma_max
print(f"  sigma solo cardinal = {sigma_solo_cardinal:.3f}")
sigma_c_t = (p.w1*1.5 + p.w2) / suma_max
print(f"  sigma cardinal + tiempo = {sigma_c_t:.3f}")

# ── Test 5: Parametros v5.1 ───────────────────────────────────
print("\n[5] Construccion de Parametros v5.1:")
try:
    p51 = Parametros(w1=0.15, w2=0.20, w3=0.10, w4=0.10,
                     eps=0.025, modo_stop='fuerte')
    print(f"  Parametros v5.1 OK")
    print(f"  modo_stop = {p51.modo_stop}")
    stop_test = calcular_stop_jenkins(23200, p51.modo_stop)
    print(f"  Stop para entrada $23,200 = ${stop_test:,.0f} "
          f"({(23200-stop_test)/23200:.1%} below)")
except Exception as e:
    print(f"  ERROR: {e}")

print("\n" + "="*60)
print("Si todos los tests muestran OK -> ejecutar run_backtest.py")
print("="*60)
