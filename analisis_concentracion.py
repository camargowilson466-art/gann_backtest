"""
analisis_concentracion.py — Analiza si el edge del Exp 4 es distribuido
o depende de pocos trades excepcionales.

NO corre backtests. Usa los PnLs ya registrados en exp4_multi_activo.py.
Los trades estan hardcoded tal como aparecen en la salida de ese script.
"""

# ── PnLs del Exp 4 (Baseline + MA200) por activo ──────────────
# Extraidos directamente de la salida de exp4_multi_activo.py

BTC = [
    ('2017-10-17', 142.18), ('2017-12-13',  -3.37), ('2017-12-26',  -1.46),
    ('2018-01-02',  -1.87), ('2018-01-19',  -6.23), ('2018-02-12',  -4.08),
    ('2018-02-15',  -3.06), ('2019-04-10',  -5.48), ('2019-04-23',  -4.98),
    ('2019-05-03',  22.58), ('2019-05-19',  -2.58), ('2019-08-16',  -2.24),
    ('2019-08-26',  -6.28), ('2019-09-02',  -2.34), ('2019-09-12',  -2.18),
    ('2019-09-19',  -0.74), ('2019-10-30',  -4.16), ('2020-02-10',  -2.62),
    ('2020-02-24',  -3.52), ('2020-03-02',  -9.89), ('2020-05-03',  -3.74),
    ('2020-06-01',  -6.69), ('2020-07-02',  21.39), ('2020-08-05',  -3.00),
    ('2020-08-17',  -2.74), ('2020-09-16',  -4.90), ('2020-09-24',  -0.46),
    ('2020-10-08',  16.98), ('2020-11-02',  15.06), ('2020-11-11', 132.37),
    ('2023-01-20',  -3.84), ('2023-02-14',   9.57), ('2023-05-01',  -1.42),
    ('2023-05-10',  -2.28), ('2023-06-20',  -5.95), ('2023-08-29',  -1.50),
    ('2023-11-01',  -1.35), ('2023-11-09',  -3.13), ('2023-11-24',  -1.25),
    ('2023-12-01',  61.40), ('2024-03-04',  -6.63), ('2024-03-08',  -4.14),
    ('2024-04-19',  -1.10), ('2024-05-03',  -0.91), ('2024-05-13',  -2.16),
    ('2024-05-20',  -1.82), ('2024-07-25',  -1.78), ('2024-09-26',  -2.83),
    ('2024-10-14',  14.36), ('2024-11-10',  17.29), ('2025-06-05',  11.10),
    ('2025-10-14',  -2.00),
]

SOL = [
    ('2021-03-22',  -4.33), ('2021-03-26', 118.98), ('2021-04-28',  -5.24),
    ('2021-05-25',  -3.28), ('2021-06-08', -12.34), ('2021-06-25', -14.43),
    ('2021-07-26',  89.93), ('2021-08-24', -11.86), ('2023-04-11',  -3.39),
    ('2023-05-10',  -3.54), ('2023-05-30',  -5.88), ('2023-07-12',  18.55),
    ('2023-08-29',  -9.41), ('2023-09-30',  11.70), ('2023-10-16', 136.62),
    ('2024-02-01', 167.84), ('2025-07-20',  -5.08), ('2025-08-08',  -6.06),
]

ETH = [
    ('2018-05-03',  -3.40), ('2019-04-10',  -7.37), ('2019-05-03',  -2.59),
    ('2019-05-06',  -4.16), ('2020-02-05',  -4.50), ('2020-04-16', 467.81),
    ('2021-02-02',  -4.45), ('2021-03-31',  -5.76), ('2021-06-28',  -6.92),
    ('2021-07-23',  20.90), ('2023-01-27',  -3.27), ('2023-02-21',  -3.13),
    ('2023-03-17',  -3.16), ('2023-06-20',  -6.17), ('2023-11-07',  12.52),
    ('2023-12-01',  75.44), ('2024-05-28',  -4.33), ('2024-11-18',  -3.13),
    ('2024-11-21',  -2.20), ('2025-07-02',  29.39),
]


def calc_metricas(pnls_pct):
    """pnls en % (ej. -3.37 no -0.0337)."""
    n = len(pnls_pct)
    if n == 0:
        return {'n': 0, 'WR': 0.0, 'RR': 0.0, 'E_norm': -1.0}
    gans = [p for p in pnls_pct if p > 0]
    pers = [abs(p) for p in pnls_pct if p < 0]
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


def analizar(nombre, trades):
    print("=" * 78)
    print(f"ACTIVO: {nombre}")
    print("=" * 78)
    pnls = [t[1] for t in trades]

    # Original
    m_orig = calc_metricas(pnls)
    print(f"\nORIGINAL (todos los trades):")
    print(f"  n={m_orig['n']}  WR={m_orig['WR']:.2%}  "
          f"RR={m_orig['RR']:.3f}  E_norm={m_orig['E_norm']:+.4f}")

    # Ordenar por PnL descendente
    sorted_trades = sorted(trades, key=lambda t: t[1], reverse=True)

    # Top 3 mas grandes
    top3 = sorted_trades[:3]
    print(f"\nTOP 3 trades mas grandes (por PnL%):")
    for i, (f, p) in enumerate(top3, 1):
        print(f"  #{i}: {f}  {p:+.2f}%")

    # Sin el mas grande (top 1)
    pnls_sin_1 = [p for (f, p) in trades if (f, p) != top3[0]]
    m_sin_1 = calc_metricas(pnls_sin_1)
    print(f"\nSIN el trade mas grande (n={m_sin_1['n']}):")
    print(f"  WR={m_sin_1['WR']:.2%}  "
          f"RR={m_sin_1['RR']:.3f}  E_norm={m_sin_1['E_norm']:+.4f}")
    print(f"  cambio E_norm: {m_sin_1['E_norm']-m_orig['E_norm']:+.4f}")

    # Sin top 3
    top3_set = set(top3)
    pnls_sin_3 = [p for (f, p) in trades if (f, p) not in top3_set]
    m_sin_3 = calc_metricas(pnls_sin_3)
    print(f"\nSIN los 3 trades mas grandes (n={m_sin_3['n']}):")
    print(f"  WR={m_sin_3['WR']:.2%}  "
          f"RR={m_sin_3['RR']:.3f}  E_norm={m_sin_3['E_norm']:+.4f}")
    print(f"  cambio E_norm: {m_sin_3['E_norm']-m_orig['E_norm']:+.4f}")

    # Aplicar criterio literal
    E_sin_3 = m_sin_3['E_norm']
    if E_sin_3 > 0.10:
        criterio = "edge DISTRIBUIDO (E_sin_3 > 0.10)"
    elif E_sin_3 > 0.0:
        criterio = "edge MARGINAL (0 < E_sin_3 <= 0.10)"
    else:
        criterio = "edge CONCENTRADO (E_sin_3 <= 0)"
    print(f"\n  CRITERIO: {criterio}")

    return {
        'nombre': nombre,
        'original': m_orig,
        'top3': top3,
        'sin_1': m_sin_1,
        'sin_3': m_sin_3,
        'criterio': criterio,
    }


resultados = {}
for nombre, trades in [('BTC', BTC), ('ETH', ETH), ('SOL', SOL)]:
    resultados[nombre] = analizar(nombre, trades)
    print()


# Tabla final
print("=" * 78)
print("TABLA FINAL -- Concentracion del edge (Exp 4 Baseline + MA200)")
print("=" * 78)
print(f"  {'activo':<8}  {'n':>4}  "
      f"{'E_orig':>10}  {'E_sin_1':>10}  {'E_sin_3':>10}  "
      f"{'n_sin_3':>8}  {'criterio':<28}")
print("  " + "-" * 86)
for k in ['BTC', 'ETH', 'SOL']:
    r = resultados[k]
    print(f"  {k:<8}  {r['original']['n']:>4}  "
          f"{r['original']['E_norm']:>+10.4f}  "
          f"{r['sin_1']['E_norm']:>+10.4f}  "
          f"{r['sin_3']['E_norm']:>+10.4f}  "
          f"{r['sin_3']['n']:>8}  "
          f"{r['criterio']:<28}")

# Top 3 de cada activo en detalle
print()
print("  Top 3 trades por activo (fecha, PnL%):")
for k in ['BTC', 'ETH', 'SOL']:
    r = resultados[k]
    top = r['top3']
    print(f"  {k}: " + "  |  ".join(f"{f} {p:+.2f}%" for f, p in top))

import json
out = {k: {
    'original': {kk: (float(vv) if isinstance(vv,(int,float)) else vv)
                 for kk, vv in r['original'].items()},
    'sin_1': {kk: (float(vv) if isinstance(vv,(int,float)) else vv)
              for kk, vv in r['sin_1'].items()},
    'sin_3': {kk: (float(vv) if isinstance(vv,(int,float)) else vv)
              for kk, vv in r['sin_3'].items()},
    'top3': [list(t) for t in r['top3']],
    'criterio': r['criterio'],
} for k, r in resultados.items()}
with open('analisis_concentracion.json', 'w') as f:
    json.dump(out, f, indent=2, default=str)
print("\nGuardado en analisis_concentracion.json")
