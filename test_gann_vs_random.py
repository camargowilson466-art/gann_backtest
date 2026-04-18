"""
test_gann_vs_random.py — Test estadistico:
ELos niveles R_k de Gann tienen mas poder predictivo que niveles aleatorios?

Metodologia:
  1. E_gann = backtest real con R_k = (sqrt(P0)+k/4)^2
  2. 1000 backtests con niveles aleatorios uniformes en el mismo rango
  3. p-valor = fraccion de aleatorios >= E_gann

Solo se aleatoriza calcular_niveles(). Squareouts (w2), angulo (w3),
arco (w4), volumen, stops Jenkins, niveles cardinales (proporcion 50%
en los primeros 8 k), todo lo demas se mantiene identico.
"""
import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
import sys
sys.path.insert(0, '.')

import sistema_gann
from sistema_gann import Parametros
from simulador import ejecutar_backtest

# Guardar funcion original
calcular_niveles_original = sistema_gann.calcular_niveles


class RandomLevelGenerator:
    """
    Reemplaza calcular_niveles(P0, n).
    Devuelve n+1 niveles aleatorios uniformes en [P0, R_max] donde
    R_max = (sqrt(P0) + n/4)^2 (mismo rango que R_k original).
    Cache por (P0, n) -> mismo P0 devuelve siempre el mismo set
    (consistencia durante el backtest).
    """
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def __call__(self, P0, n=250):
        key = (round(float(P0), 4), int(n))
        if key not in self.cache:
            P0_safe = max(float(P0), 1e-10)
            raiz = np.sqrt(P0_safe)
            R_max = (raiz + n / 4.0) ** 2
            niveles = np.sort(self.rng.uniform(P0_safe, R_max, n + 1))
            niveles[0] = P0_safe
            self.cache[key] = niveles
        return self.cache[key]


def calcular_E_norm(senales):
    n = len(senales)
    if n == 0:
        return n, -1.0
    pnls = [s.pnl_pct for s in senales]
    gans = [p for p in pnls if p > 0]
    pers = [abs(p) for p in pnls if p < 0]
    WR = len(gans) / n
    if not gans:
        return n, -1.0
    if not pers:
        return n, 1.0
    RR = (sum(gans) / len(gans)) / (sum(pers) / len(pers))
    num = WR * RR - (1 - WR)
    den = WR * RR + (1 - WR)
    return n, num / den


def cargar_btc():
    RUTA = Path(r'C:\Users\camar\datos_gann\BTCUSDT_1d_norm.csv')
    df = pd.read_csv(RUTA)
    for col in ['timestamp', 'open_time', 'Date', 'date', 'time', 'Open time']:
        if col in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(
                    df[col].astype(float), unit='ms', utc=True
                )
            except Exception:
                df['timestamp'] = pd.to_datetime(df[col], utc=True, errors='coerce')
            if col != 'timestamp':
                df.drop(columns=[col], errors='ignore', inplace=True)
            break
    rename = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ['open', 'o']: rename[c] = 'open'
        if cl in ['high', 'h']: rename[c] = 'high'
        if cl in ['low', 'l']: rename[c] = 'low'
        if cl in ['close', 'c']: rename[c] = 'close'
        if cl in ['volume', 'v', 'vol']: rename[c] = 'volume'
    df.rename(columns=rename, inplace=True)
    cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    df = (df[cols].dropna()
          .drop_duplicates('timestamp')
          .sort_values('timestamp')
          .reset_index(drop=True))
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna().reset_index(drop=True)
    return df


PARAMS = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=20, modo_stop='normal'
)

print("=" * 70)
print("TEST ESTADISTICO -- Gann vs Niveles Aleatorios")
print("=" * 70)
df = cargar_btc()
print(f"Dataset: {len(df)} barras  "
      f"{df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")
print(f"Params: w1={PARAMS.w1} w2={PARAMS.w2} w3={PARAMS.w3} "
      f"w4={PARAMS.w4} eps={PARAMS.eps} stop={PARAMS.modo_stop}")

# ── 1) E_gann ──────────────────────────────────────
print("\n[1] Backtest Gann real (R_k geometricos)...")
sistema_gann.calcular_niveles = calcular_niveles_original
t0 = time.time()
sen_gann = ejecutar_backtest(df, PARAMS, verbose=False)
n_gann, E_gann = calcular_E_norm(sen_gann)
t_gann = time.time() - t0
print(f"  n_trades = {n_gann}")
print(f"  E_norm   = {E_gann:+.6f}")
print(f"  tiempo   = {t_gann:.2f}s")

# ── 2) Calibracion de tiempo con 5 iteraciones ─────
print("\n[2] Test de velocidad (5 iteraciones aleatorias)...")
N_PILOT = 5
t0 = time.time()
for i in range(N_PILOT):
    rlg = RandomLevelGenerator(seed=10000 + i)
    sistema_gann.calcular_niveles = rlg
    senales = ejecutar_backtest(df, PARAMS, verbose=False)
    _ = calcular_E_norm(senales)
t_pilot = time.time() - t0
t_per_iter = t_pilot / N_PILOT
print(f"  {N_PILOT} iteraciones en {t_pilot:.2f}s -> {t_per_iter:.2f}s/iter")

# Decidir N_ITER
if t_per_iter * 1000 <= 1800:  # 30 min
    N_ITER = 1000
    print(f"  -> 1000 iteraciones (~{t_per_iter*1000/60:.1f} min)")
else:
    N_ITER = 500
    print(f"  -> 500 iteraciones (~{t_per_iter*500/60:.1f} min) "
          f"[1000 excederia 30 min]")

# ── 3) Distribucion aleatoria ──────────────────────
print(f"\n[3] Generando {N_ITER} backtests con niveles aleatorios...")
results = []
t0 = time.time()
for i in range(N_ITER):
    rlg = RandomLevelGenerator(seed=42 + i)
    sistema_gann.calcular_niveles = rlg
    senales = ejecutar_backtest(df, PARAMS, verbose=False)
    n_i, E_i = calcular_E_norm(senales)
    results.append({'iter': i, 'seed': 42 + i, 'n': n_i, 'E_norm': E_i})
    if (i + 1) % 50 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (N_ITER - i - 1)
        print(f"  {i+1:>4}/{N_ITER}  elapsed={elapsed:>5.0f}s  eta={eta:>5.0f}s")

# Restaurar original
sistema_gann.calcular_niveles = calcular_niveles_original

# ── 4) Analisis estadistico ────────────────────────
E_random = np.array([r['E_norm'] for r in results])
n_random_trades = np.array([r['n'] for r in results])

mean_R = float(E_random.mean())
std_R = float(E_random.std())
median_R = float(np.median(E_random))
percentil = float((E_random < E_gann).sum() / len(E_random) * 100)
p_value = float((E_random >= E_gann).sum() / len(E_random))
n_better = int((E_random >= E_gann).sum())

print("\n" + "=" * 70)
print("RESULTADOS")
print("=" * 70)
print(f"  E_gann                   = {E_gann:+.4f}")
print(f"  E_aleatorio (media)      = {mean_R:+.4f}")
print(f"  E_aleatorio (std)        = {std_R:.4f}")
print(f"  E_aleatorio (mediana)    = {median_R:+.4f}")
print(f"  E_aleatorio (min, max)   = ({E_random.min():+.4f}, {E_random.max():+.4f})")
print(f"  n_trades_gann            = {n_gann}")
print(f"  n_trades_aleatorio (med) = {int(np.median(n_random_trades))}")
print()
print(f"  E_gann en percentil      = {percentil:.1f}")
print(f"  Aleatorios >= E_gann     = {n_better}/{N_ITER}")
print(f"  p-valor                  = {p_value:.4f}")
print()
if p_value < 0.05:
    print(f"  CONCLUSION: Gann SUPERA aleatorio (p={p_value:.4f} < 0.05)")
else:
    print(f"  CONCLUSION: Gann NO supera aleatorio significativamente "
          f"(p={p_value:.4f} >= 0.05)")

# Guardar JSON
out = {
    'test': 'Gann vs niveles aleatorios',
    'dataset': str(Path(r'C:\Users\camar\datos_gann\BTCUSDT_1d_norm.csv')),
    'n_barras': int(len(df)),
    'fecha_ini': str(df['timestamp'].min().date()),
    'fecha_fin': str(df['timestamp'].max().date()),
    'params': {
        'w1': PARAMS.w1, 'w2': PARAMS.w2, 'w3': PARAMS.w3, 'w4': PARAMS.w4,
        'eps': PARAMS.eps, 'modo_stop': PARAMS.modo_stop,
    },
    'n_iter': N_ITER,
    'E_gann': float(E_gann),
    'n_trades_gann': int(n_gann),
    'E_random_mean': mean_R,
    'E_random_std': std_R,
    'E_random_median': median_R,
    'E_random_min': float(E_random.min()),
    'E_random_max': float(E_random.max()),
    'percentile_gann': percentil,
    'p_value': p_value,
    'n_random_better': n_better,
    'random_E_norms': E_random.tolist(),
    'random_n_trades': n_random_trades.tolist(),
}
with open('test_gann_vs_random.json', 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nResultados guardados en test_gann_vs_random.json")

# ── 5) Grafico de distribucion ─────────────────────
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(E_random, bins=40, color='steelblue', alpha=0.7,
            edgecolor='white', label=f'Aleatorios (n={N_ITER})')
    ax.axvline(E_gann, color='red', linewidth=2.5,
               label=f'E_gann = {E_gann:+.4f}')
    ax.axvline(mean_R, color='black', linestyle='--', linewidth=1.5,
               label=f'Media aleatorio = {mean_R:+.4f}')
    ax.set_xlabel('E_norm', fontsize=12)
    ax.set_ylabel('Frecuencia', fontsize=12)
    ax.set_title(f'Distribucion de E_norm: Gann vs {N_ITER} backtests aleatorios\n'
                 f'p-valor = {p_value:.4f}  (percentil de Gann: {percentil:.1f})',
                 fontsize=12)
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('test_gann_vs_random.png', dpi=120)
    print("Grafico guardado en test_gann_vs_random.png")
except Exception as e:
    print(f"No se pudo generar grafico: {e}")
