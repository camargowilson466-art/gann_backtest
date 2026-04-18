"""
validar_sintetico.py — Valida el sistema contra el token sintetico.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from sistema_gann import (
    Parametros, calcular_niveles, nivel_mas_cercano,
    calcular_squareouts, activar_w2, w1_valor,
    calcular_sigma, EstadoSistema, Direccion,
    calcular_stop_jenkins, CICLOS_CIRCULO
)
from simulador import ejecutar_backtest
from calibrador import calcular_enorm, calcular_metricas

RUTA_CSV  = Path('./datos_gann/SYNTH_1d_v2.csv')
RUTA_MAPA = Path('./datos_gann/SYNTH_mapa_v2.json')

if not RUTA_CSV.exists():
    print("ERROR: Ejecuta primero generar_sintetico.py")
    exit(1)

df = pd.read_csv(RUTA_CSV)
df['timestamp'] = pd.to_datetime(df['timestamp'])
for c in ['open','high','low','close','volume']:
    df[c] = pd.to_numeric(df[c])

with open(RUTA_MAPA) as f:
    mapa = json.load(f)

P0    = mapa['P0']
R     = {int(k): v for k, v in mapa['niveles'].items()}
unidad = mapa['unidad_squareout']

print("=" * 65)
print("VALIDACION -- TOKEN SINTETICO GANN-JENKINS v5.1")
print("=" * 65)
print(f"P0={P0}, sqrt(P0)={np.sqrt(P0):.1f}, "
      f"unidad_squareout={unidad}")

# ══ TEST 1: Niveles R_k ══════════════════════════════════════
print("\n" + "-"*65)
print("TEST 1 -- Niveles R_k del Square of Nine")
print("-"*65)

niveles_sistema = calcular_niveles(P0, 20)
errores_nivel = 0
for k in [2, 4, 6, 8, 12, 16]:
    R_esperado = R[k]
    R_sistema  = niveles_sistema[k]
    diff_pct   = abs(R_sistema - R_esperado) / R_esperado * 100
    ok = diff_pct < 0.01
    estado = 'OK' if ok else 'ERROR'
    if not ok:
        errores_nivel += 1
    print(f"  k={k:2d}  esperado={R_esperado:>10,.2f}  "
          f"sistema={R_sistema:>10,.2f}  "
          f"diff={diff_pct:.4f}%  {estado}")
print(f"  Resultado: {errores_nivel} errores de nivel")

# ══ TEST 2: Squareouts ═══════════════════════════════════════
print("\n" + "-"*65)
print("TEST 2 -- Squareouts tau_k")
print("-"*65)

sq_sistema   = calcular_squareouts(P0, escala_tf=1.0)
sq_esperados = mapa['squareouts']
errores_sq = 0
for i, (sq_e, sq_s) in enumerate(zip(sq_esperados[:6],
                                       sq_sistema[:6])):
    ok = sq_s == sq_e
    estado = 'OK' if ok else 'ERROR'
    if not ok:
        errores_sq += 1
    print(f"  tau_{i+1}: esperado={sq_e}  sistema={sq_s}  {estado}")
print(f"  Resultado: {errores_sq} errores de squareout")

# ══ TEST 3: Ciclos del circulo ═══════════════════════════════
print("\n" + "-"*65)
print("TEST 3 -- Ciclos del circulo (90, 180, 270, 360 dias)")
print("-"*65)

T0 = 0
errores_ciclo = 0
for ciclo in [90, 180, 270, 360, 450, 540]:
    activo = activar_w2(ciclo, T0, P0, tolerancia=1, escala_tf=1.0)
    ok = activo
    estado = 'OK' if ok else 'ERROR'
    if not ok:
        errores_ciclo += 1
    print(f"  barra={ciclo:3d}: w2_activo={activo}  {estado}")

for barra_neutral in [50, 150, 250, 320]:
    activo = activar_w2(barra_neutral, T0, P0, tolerancia=1,
                         escala_tf=1.0)
    print(f"  barra={barra_neutral:3d}: w2_activo={activo}  "
          f"(referencia, puede ser Fibonacci)")
print(f"  Resultado: {errores_ciclo} errores de ciclo")

# ══ TEST 4: Peso cardinal w1 ════════════════════════════════
print("\n" + "-"*65)
print("TEST 4 -- Peso cardinal en w1")
print("-"*65)

eps_test = 0.02
errores_cardinal = 0
for k in range(0, 10):
    precio_en_nivel = R[k] if k in R else niveles_sistema[k]
    val = w1_valor(precio_en_nivel, P0, eps=eps_test)
    es_cardinal_esperado = k in {2, 4, 6, 8} and k > 0
    # k=0 is P0 itself, w1_valor returns 1.0 for k=0 (not cardinal, not 0)
    if k == 0:
        val_esperado = 1.0  # k=0 is at P0, dist=0, k=0 so not cardinal
    elif es_cardinal_esperado:
        val_esperado = 1.5
    else:
        val_esperado = 1.0
    ok = abs(val - val_esperado) < 0.01
    estado = 'OK' if ok else 'ERROR'
    if not ok:
        errores_cardinal += 1
    tipo = 'CARDINAL' if es_cardinal_esperado else 'intermedio'
    print(f"  k={k:2d} ({tipo:10s}): "
          f"esperado={val_esperado:.1f}  "
          f"sistema={val:.1f}  {estado}")
print(f"  Resultado: {errores_cardinal} errores de cardinal")

# ══ TEST 5: Stop Jenkins ════════════════════════════════════
print("\n" + "-"*65)
print("TEST 5 -- Stop geometrico Jenkins")
print("-"*65)

errores_stop = 0
for P_entrada in [P0, R[4], R[8], R[12]]:
    raiz   = np.sqrt(P_entrada)
    raiz4  = P_entrada ** 0.25
    stop_esperado_fuerte = (raiz - raiz4) ** 2
    stop_esperado_normal = (raiz - 1.0)  ** 2

    stop_f = calcular_stop_jenkins(P_entrada, 'fuerte')
    stop_n = calcular_stop_jenkins(P_entrada, 'normal')

    ok_f = abs(stop_f - stop_esperado_fuerte) < 1.0
    ok_n = abs(stop_n - stop_esperado_normal) < 1.0

    if not ok_f or not ok_n:
        errores_stop += 1

    print(f"  P={P_entrada:>8,.0f}  "
          f"stop_fuerte={stop_f:>8,.0f} "
          f"({'OK' if ok_f else 'ERR'})  "
          f"stop_normal={stop_n:>8,.0f} "
          f"({'OK' if ok_n else 'ERR'})")

    assert stop_f < P_entrada, f"stop_fuerte >= precio en {P_entrada}"
    assert stop_n < P_entrada, f"stop_normal >= precio en {P_entrada}"
print(f"  Resultado: {errores_stop} errores de stop")

# ══ TEST 6: Sigma en senales plantadas ══════════════════════
print("\n" + "-"*65)
print("TEST 6 -- Calculo de sigma en barras de senal")
print("-"*65)

p_test = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.005, N_vref=20, N_acum=1, k_cool=3,
    k_extreme=4.0, radio_arco=90.0,
    escala_tf=1.0, modo_stop='fuerte'
)

estado_test = EstadoSistema(P0=P0, T0=0)
umbral_min = 0.50

errores_sigma = 0
for s in mapa['senales_esperadas']:
    b     = s['barra']
    debe  = s['debe_ejecutar']
    tipo  = s['tipo']

    if b >= len(df):
        continue

    sigma_val, comps = calcular_sigma(
        df, b, estado_test, p_test, Direccion.LARGA
    )

    if 'sin volumen' in tipo:
        vol_activo = comps['c5_vol']
        ok = not vol_activo
        estado_str = 'OK VOL OFF' if ok else 'ERROR VOL ON'
    elif 'fuera de nivel' in tipo:
        c1 = comps['c1']
        ok = not c1
        estado_str = 'OK C1 OFF' if ok else 'ERROR C1 ON'
    else:
        ok = sigma_val >= umbral_min
        estado_str = f'OK s={sigma_val:.3f}' if ok \
                     else f'FAIL s={sigma_val:.3f} < {umbral_min}'

    if not ok:
        errores_sigma += 1

    print(f"  Barra {b:3d} [{tipo[:25]:25s}]: {estado_str}")
print(f"  Resultado: {errores_sigma} errores de sigma")

# ══ TEST 7: Backtest completo ═══════════════════════════════
print("\n" + "-"*65)
print("TEST 7 -- Backtest completo sobre token sintetico")
print("-"*65)

p_btc = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, N_acum=1, k_cool=3,
    k_extreme=4.0, radio_arco=90.0,
    escala_tf=1.0, modo_stop='normal'
)

senales = ejecutar_backtest(df, p_btc, verbose=False)
m = calcular_metricas(senales)

print(f"  Senales detectadas: {len(senales)}")
print(f"  Senales plantadas que DEBEN ejecutar: "
      f"{mapa.get('n_deben_ejecutar', mapa.get('senales_deben_ejecutar', '?'))}")
print(f"  No-senales que NO deben ejecutar: {mapa.get('n_no_deben', mapa.get('no_senales', '?'))}")
print(f"  E_norm: {m['E_norm']}")
print(f"  WR: {m['WR']}")

barras_senales_esperadas = {
    s['barra'] for s in mapa['senales_esperadas']
    if s['debe_ejecutar']
}
barras_no_senales = {
    s['barra'] for s in mapa['senales_esperadas']
    if not s['debe_ejecutar']
}

detectadas = set()
falsos_positivos = []
for s in senales:
    barra = s.barra_entrada
    for b_esperada in barras_senales_esperadas:
        if abs(barra - b_esperada) <= 5:
            detectadas.add(b_esperada)
    for b_no in barras_no_senales:
        if abs(barra - b_no) <= 2:
            falsos_positivos.append(barra)

no_detectadas = barras_senales_esperadas - detectadas
tasa_deteccion = len(detectadas) / max(len(barras_senales_esperadas), 1)

print(f"\n  DETECCION:")
print(f"  Senales detectadas: {len(detectadas)}/{len(barras_senales_esperadas)} "
      f"({tasa_deteccion:.0%})")
print(f"  No detectadas: {sorted(no_detectadas)}")
print(f"  Falsos positivos en no-senales: {falsos_positivos}")

print(f"\n  TODAS LAS SENALES DETECTADAS:")
for s in senales:
    pnl_pct = s.pnl_pct * 100
    print(f"    Barra {s.barra_entrada:3d} -> {s.barra_salida:3d} "
          f"| entrada={s.precio_entrada:>8,.0f} "
          f"| salida={s.precio_salida:>8,.0f} "
          f"| PnL={pnl_pct:+.1f}% "
          f"| {s.causa_salida}")

# ══ VEREDICTO FINAL ═════════════════════════════════════════
print("\n" + "=" * 65)
print("VEREDICTO FINAL")
print("=" * 65)

errores_total = (errores_nivel + errores_sq + errores_ciclo +
                 errores_cardinal + errores_stop + errores_sigma)

print(f"  Errores en tests unitarios: {errores_total}")
print(f"    Test 1 (niveles):      {errores_nivel}")
print(f"    Test 2 (squareouts):   {errores_sq}")
print(f"    Test 3 (ciclos):       {errores_ciclo}")
print(f"    Test 4 (cardinals):    {errores_cardinal}")
print(f"    Test 5 (stop):         {errores_stop}")
print(f"    Test 6 (sigma):        {errores_sigma}")
print(f"  Tasa de deteccion backtest: {tasa_deteccion:.0%}")
print(f"  Falsos positivos: {len(falsos_positivos)}")

if errores_total == 0 and tasa_deteccion >= 0.80 and not falsos_positivos:
    print("\n  ** SISTEMA VALIDADO -- codigo correcto")
    print("     -> Reejecutar backtest en BTC con confianza total")
elif errores_total == 0 and tasa_deteccion >= 0.60:
    print("\n  * SISTEMA MAYORMENTE CORRECTO")
    print(f"     -> {len(no_detectadas)} senales no detectadas")
    print("     -> Revisar parametros eps o umbral_sigma")
elif errores_total > 0:
    print("\n  X ERRORES EN TESTS UNITARIOS -- hay bugs en el codigo")
    print("     -> Corregir antes de cualquier backtest real")
else:
    print("\n  X TASA DE DETECCION BAJA -- revisar parametros")

resultado = {
    'errores_unitarios': errores_total,
    'detalle_errores': {
        'niveles': errores_nivel, 'squareouts': errores_sq,
        'ciclos': errores_ciclo, 'cardinals': errores_cardinal,
        'stop': errores_stop, 'sigma': errores_sigma,
    },
    'tasa_deteccion': round(tasa_deteccion, 3),
    'n_detectadas': len(detectadas),
    'n_esperadas': len(barras_senales_esperadas),
    'no_detectadas': sorted(no_detectadas),
    'falsos_positivos': falsos_positivos,
    'metricas_backtest': m,
}
with open('./datos_gann/SYNTH_resultado.json', 'w') as f:
    json.dump(resultado, f, indent=2, default=str)
print(f"\n  Resultado guardado: SYNTH_resultado.json")
