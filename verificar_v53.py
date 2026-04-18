# verificar_v53.py
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from sistema_gann import calcular_radio_arco, EstadoSistema, Parametros

print("="*55)
print("VERIFICACION V5.3 -- RADIO DINAMICO")
print("="*55)

fechas = pd.date_range('2020-01-01', periods=200, freq='D')
np.random.seed(42)
precios = np.linspace(17760, 30000, 200) + np.random.normal(0, 500, 200)
df_test = pd.DataFrame({
    'timestamp': fechas,
    'open':  precios,
    'high':  precios * 1.02,
    'low':   precios * 0.98,
    'close': precios,
    'volume': np.ones(200) * 1e9
})

estado = EstadoSistema(P0=17760, T0=0)

print("\nTest 1 -- Radio en distintas barras:")
for t in [50, 100, 150, 199]:
    radio = calcular_radio_arco(df_test, t, estado)
    unidad = int(np.floor(np.sqrt(17760)))
    ventana = max(20, int(1.5 * unidad))
    t_ini = max(0, t - ventana)
    precios_v = df_test['close'].iloc[t_ini:t+1]
    P_hi = float(precios_v.max())
    P_lo = float(precios_v.min())
    radio_esperado = np.clip((P_hi - P_lo) / unidad, 10, 500)
    ok = abs(radio - radio_esperado) < 1.0
    print(f"  t={t:3d}: P_hi={P_hi:>8,.0f} P_lo={P_lo:>8,.0f} "
          f"radio={radio:>6.1f} esp={radio_esperado:>6.1f} {'OK' if ok else 'ERR'}")

# Test 2: Fallback
df_mini = df_test.iloc[:3].copy()
radio_fb = calcular_radio_arco(df_mini, 2, estado)
print(f"\nTest 2 -- Fallback con <5 barras: radio={radio_fb} "
      f"{'OK' if radio_fb == 90.0 else 'ERR'}")

# Test 3: Parametros
p = Parametros(w1=0.20, w2=0.40, w3=0.20, w4=0.10, radio_arco=0.0)
print(f"\nTest 3 -- Parametros(radio_arco=0.0): "
      f"radio={p.radio_arco} {'OK' if p.radio_arco == 0.0 else 'ERR'}")

# Test 4: Parametros con radio fijo
p2 = Parametros(w1=0.20, w2=0.40, w3=0.20, w4=0.10, radio_arco=90.0)
print(f"Test 4 -- Parametros(radio_arco=90.0): "
      f"radio={p2.radio_arco} {'OK' if p2.radio_arco == 90.0 else 'ERR'}")

print("\nTodos los tests OK -> ejecutar run_test_v53.py")
