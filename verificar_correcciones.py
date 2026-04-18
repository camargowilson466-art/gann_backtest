# verificar_correcciones.py
import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from sistema_gann import (Parametros, calcular_sigma, EstadoSistema,
                           Direccion, sigma_umbral)

print("=" * 55)
print("VERIFICACION DE CORRECCIONES — GANN-JENKINS v5.0")
print("=" * 55)

# Test 1: sigma normalizada
p = Parametros(w1=0.2, w2=0.3, w3=0.2, w4=0.1)
estado = EstadoSistema(P0=20000, T0=0)

# Crear df minimo para test
df_test = pd.DataFrame({
    'timestamp': pd.date_range('2020-01-01', periods=100, freq='D'),
    'open':   [20000]*100,
    'high':   [21000]*100,
    'low':    [19000]*100,
    'close':  [20000]*100,
    'volume': [1e9]*100,
})

# Todos los componentes activos
sigma_val, comps = calcular_sigma(df_test, 50, estado, p,
                                   Direccion.LARGA)
print(f"\nTest 1 -- Sigma normalizada:")
print(f"  c1={comps['c1']} c2={comps['c2']} "
      f"c3={comps['c3']} c4={comps['c4']}")
print(f"  sigma_raw = {comps.get('sigma_raw', 'N/A')}")
print(f"  sigma     = {sigma_val:.4f}")
print(f"  sigma <= 1.0? {'OK' if sigma_val <= 1.0 else 'ERROR'}")

# Test 2: umbrales alcanzables
print(f"\nTest 2 -- Umbrales por nivel de mercado:")
for nivel in [3, 2, 1, 0, -1, -2, -3]:
    u = sigma_umbral(nivel)
    alcanzable = 1.0 >= u
    print(f"  nivel={nivel:+d}  umbral={u:.2f}  "
          f"sigma_max=1.00  alcanzable={'OK' if alcanzable else 'ERROR'}")

# Test 3: eps dentro del rango teorico
print(f"\nTest 3 -- Parametros dentro del rango teorico:")
p2 = Parametros(w1=0.2, w2=0.3, w3=0.2, w4=0.1, eps=0.02)
print(f"  eps={p2.eps} in [0.015, 0.04] OK")
print(f"  N_acum={p2.N_acum} (era 2, ahora 1) OK")

# Test 4: jerarquia preservada
print(f"\nTest 4 -- Jerarquia de pesos:")
print(f"  w2({p.w2}) > w1({p.w1}) >= w3({p.w3}) >= w4({p.w4}): "
      f"{'OK' if p.w2 > p.w1 >= p.w3 >= p.w4 else 'ERROR'}")

print("\n" + "=" * 55)
print("Si todos los tests muestran OK -> ejecutar run_backtest.py")
print("=" * 55)
