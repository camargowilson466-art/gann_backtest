# analisis_4h.py — ejecutar despues de run_backtest_4h.py

import json
import numpy as np
from pathlib import Path
from scipy import stats

# Cargar el JSON del 4H
jsons = sorted(Path('.').glob('resultados_4h_*.json'))
if not jsons:
    print("No se encontro JSON del run 4H")
    exit()

with open(jsons[-1]) as f:
    res = json.load(f)

print("=" * 60)
print("ANALISIS ESTADISTICO — BTC 4H")
print("=" * 60)

pnls = res['detalle_oos']['pnls']
n    = len(pnls)

print(f"\nSenales OOS: {n}")

if n >= 10:
    # Test H1 manual (para verificar)
    t_stat, p_2tail = stats.ttest_1samp(pnls, 0)
    p_uni = p_2tail / 2 if t_stat > 0 else 1.0
    print(f"H1 -- t={t_stat:.3f}, p_unilateral={p_uni:.4f}")
    print(f"     Significativo al 5%: {'SI' if p_uni < 0.05 else 'NO'}")
    print(f"     Significativo al 10%: {'SI' if p_uni < 0.10 else 'NO'}")

    # Intervalo de confianza de E_norm
    from calibrador import calcular_enorm
    class S:
        def __init__(self, p): self.pnl_pct = p
    senales_fake = [S(p) for p in pnls]
    En_base = calcular_enorm(senales_fake)

    # Bootstrap IC para E_norm
    np.random.seed(42)
    En_boot = []
    for _ in range(1000):
        muestra = np.random.choice(pnls, size=n, replace=True)
        sl = [S(p) for p in muestra]
        En_boot.append(calcular_enorm(sl))
    ci_lo = np.percentile(En_boot, 5)
    ci_hi = np.percentile(En_boot, 95)
    print(f"\nE_norm = {En_base:.4f}")
    print(f"IC 90% bootstrap: [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"IC cruza cero?: {'SI <- senal debil' if ci_lo < 0 else 'NO <- senal fuerte'}")

    # Potencia estadistica
    if n < 100:
        n_necesario = int(np.ceil(
            (stats.norm.ppf(0.95) / (En_base + 1e-9)) ** 2
        )) if En_base > 0 else 999
        print(f"\nPara H1 con p<0.05 con este E_norm se necesitan"
              f" ~{min(n_necesario, 999)} trades OOS")
        print(f"Trades actuales: {n}")
        print(f"Trades faltantes: {max(0, min(n_necesario, 999) - n)}")

print(f"\nComparacion 1D vs 4H:")
comp = res.get('comparacion_vs_1d', {})
print(f"  1D: n={comp.get('1d_n_oos')} | "
      f"E_norm={comp.get('1d_enorm_oos')}")
print(f"  4H: n={comp.get('4h_n_oos')} | "
      f"E_norm={comp.get('4h_enorm_oos')}")

# Distribucion de duraciones
durs = res['detalle_oos']['duraciones']
if durs:
    print(f"\nDuracion de senales OOS:")
    print(f"  Media:   {np.mean(durs):.1f} barras 4H "
          f"= {np.mean(durs)/6:.1f} dias")
    print(f"  Mediana: {np.median(durs):.1f} barras 4H "
          f"= {np.median(durs)/6:.1f} dias")
    print(f"  Min/Max: {min(durs)}/{max(durs)} barras 4H")

# Causas de salida
causas = res['detalle_oos'].get('causas_salida', [])
if causas:
    conteo = {}
    for c in causas: conteo[c] = conteo.get(c, 0) + 1
    print(f"\nCausas de salida OOS: {conteo}")

print("\n" + "=" * 60)
