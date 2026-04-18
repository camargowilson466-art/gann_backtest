"""verificar_v51_codigo.py — Verifica que el codigo implementa v5.1."""
import sys
sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from sistema_gann import (
    Parametros, calcular_sigma, EstadoSistema, Direccion,
    w1_valor, calcular_stop_jenkins, activar_w2,
    CICLOS_CIRCULO, calcular_alpha
)
from calibrador import calcular_enorm

class MockSenal:
    def __init__(self, pnl): self.pnl_pct = pnl

print("=" * 55)
print("VERIFICACION CODIGO v5.1")
print("=" * 55)
errores = 0

# Test 1: sigma normalizada
p = Parametros(w1=0.20, w2=0.40, w3=0.20, w4=0.10)
estado = EstadoSistema(P0=10000, T0=0)
df_test = pd.DataFrame({
    'timestamp': pd.date_range('2020-01-01', periods=50, freq='D'),
    'open': [10000]*50, 'high': [10200]*50,
    'low': [9800]*50, 'close': [10000]*50,
    'volume': [1e9]*50,
})
sigma, comps = calcular_sigma(df_test, 49, estado, p, Direccion.LARGA)
ok = 0.0 <= sigma <= 1.0
if not ok: errores += 1
print(f"\nTest 1 -- sigma in [0,1]: sigma={sigma:.4f} {'OK' if ok else 'FAIL'}")

# Test 2: cardinales
p0 = 10000
raiz = np.sqrt(p0)
R2 = (raiz + 2/4)**2
R1 = (raiz + 1/4)**2
val_c = w1_valor(R2, p0, eps=0.02)
val_i = w1_valor(R1, p0, eps=0.02)
ok2a = abs(val_c - 1.5) < 0.01
ok2b = abs(val_i - 1.0) < 0.01
if not ok2a: errores += 1
if not ok2b: errores += 1
print(f"Test 2 -- cardinal k=2: w1_val={val_c} {'OK' if ok2a else 'FAIL'}")
print(f"Test 2 -- intermedio k=1: w1_val={val_i} {'OK' if ok2b else 'FAIL'}")

# Test 3: ciclos del circulo en w2
ok3 = True
for ciclo in [90, 180, 270, 360]:
    activo = activar_w2(ciclo, 0, p0, tolerancia=1)
    if not activo:
        ok3 = False
        errores += 1
    print(f"Test 3 -- ciclo {ciclo}d: activo={activo} {'OK' if activo else 'FAIL'}")

# Test 4: stop Jenkins
for P, modo, emin, emax in [
    (23200, 'normal', 22500, 23100),
    (23200, 'fuerte', 18000, 21000),
]:
    stop = calcular_stop_jenkins(P, modo)
    ok4 = emin <= stop <= emax
    if not ok4: errores += 1
    print(f"Test 4 -- stop {modo} P={P}: stop={stop:.0f} [{emin},{emax}] {'OK' if ok4 else 'FAIL'}")

# Test 5: alpha calibrada
alpha_btc = calcular_alpha(60000)
ok5 = abs(alpha_btc - 3.0) < 0.01
if not ok5: errores += 1
print(f"Test 5 -- alpha BTC P0=60000: {alpha_btc} {'OK' if ok5 else 'FAIL'}")

# Test 6: E_norm WR=0
en = calcular_enorm([MockSenal(-0.02), MockSenal(-0.03),
                      MockSenal(-0.01), MockSenal(-0.025),
                      MockSenal(-0.015)])
ok6a = en == -1.0
if not ok6a: errores += 1
print(f"Test 6 -- E_norm WR=0: {en} {'OK' if ok6a else 'FAIL (debe ser -1.0)'}")

# E_norm WR=1
en_win = calcular_enorm([MockSenal(0.05), MockSenal(0.03),
                          MockSenal(0.02), MockSenal(0.04),
                          MockSenal(0.01)])
ok6b = en_win == 1.0
if not ok6b: errores += 1
print(f"Test 6 -- E_norm WR=1: {en_win} {'OK' if ok6b else 'FAIL (debe ser 1.0)'}")

# E_norm dominio
import random
random.seed(42)
senales_mixtas = [MockSenal(random.uniform(-0.05, 0.15)) for _ in range(30)]
en2 = calcular_enorm(senales_mixtas)
ok6c = -1.0 <= en2 <= 1.0
if not ok6c: errores += 1
print(f"Test 6 -- E_norm dominio: {en2:.4f} {'OK' if ok6c else 'FAIL'}")

# Test 7: Parametros v5.1 completos
p51 = Parametros(w1=0.20, w2=0.40, w3=0.20, w4=0.10)
checks = [
    ('modo_stop', p51.modo_stop, 'fuerte'),
    ('escala_tf', p51.escala_tf, 1.0),
    ('N_acum', p51.N_acum, 1),
    ('N_vref', p51.N_vref, 25),
    ('eps', p51.eps, 0.02),
]
for name, val, expected in checks:
    ok7 = val == expected
    if not ok7: errores += 1
    print(f"Test 7 -- {name}: {val} {'OK' if ok7 else f'FAIL (esp {expected})'}")

print("\n" + "=" * 55)
if errores == 0:
    print("TODOS LOS TESTS PASAN -- codigo correcto v5.1")
else:
    print(f"{errores} TESTS FALLARON")
