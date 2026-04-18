"""
calibrador.py — Grid search y métricas del Sistema Gann-Jenkins v5.0.
Calibra los pesos w1..w4 y eps maximizando E_norm en entrenamiento.
"""

import numpy as np
import pandas as pd
from itertools import product
from typing import List, Dict, Tuple
from dataclasses import asdict

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from sistema_gann import Parametros
from simulador import ejecutar_backtest, Senal


# ══════════════════════════════════════════════════════════════
#  MÉTRICAS
# ══════════════════════════════════════════════════════════════

def calcular_enorm(senales) -> float:
    """
    E_norm = (WR*RR - (1-WR)) / (WR*RR + (1-WR))
    Dominio: E_norm in [-1.0, 1.0]
    WR=0 (todos pierden): -1.0
    WR=1 (todos ganan): +1.0
    n<5: retorna -1.0 (insuficiente)
    """
    if len(senales) < 5:
        return -1.0
    pnls = [s.pnl_pct for s in senales]
    gans = [p for p in pnls if p > 0]
    pers = [abs(p) for p in pnls if p < 0]
    if not gans:
        return -1.0   # WR=0 -> E_norm = -1.0 exacto
    if not pers:
        return 1.0    # WR=1 -> E_norm = +1.0 exacto
    WR  = len(gans) / len(pnls)
    RR  = float(np.mean(gans)) / float(np.mean(pers))
    num = WR * RR - (1 - WR)
    den = WR * RR + (1 - WR)
    if den == 0:
        return 0.0
    return float(np.clip(num / den, -1.0, 1.0))


def calcular_metricas(senales: List[Senal],
                       df: pd.DataFrame = None) -> Dict:
    """Calcula todas las métricas del Cap. 8."""
    if not senales:
        return {k: 0 for k in ['E_norm','WR','RR','Sharpe',
                                'MDD','n','n_win','n_loss',
                                'pnl_medio','duracion_media']}
    pnls = [s.pnl_pct for s in senales]
    gans = [p for p in pnls if p > 0]
    pers = [abs(p) for p in pnls if p < 0]

    WR  = len(gans) / len(pnls)
    RR  = np.mean(gans) / np.mean(pers) if gans and pers else 0.0
    En  = calcular_enorm(senales)

    # Sharpe anualizado (aproximación por señal)
    SR = (np.mean(pnls) / (np.std(pnls) + 1e-9)) * np.sqrt(252) \
         if len(pnls) > 2 else 0.0

    # Drawdown máximo sobre curva de equity
    curva = np.cumprod([1 + p for p in pnls])
    pico  = np.maximum.accumulate(curva)
    dd    = (curva - pico) / (pico + 1e-10)
    MDD   = float(dd.min())

    durs  = [s.duracion_barras for s in senales]

    return {
        'E_norm':        round(En, 4),
        'WR':            round(WR, 3),
        'RR':            round(RR, 3),
        'Sharpe':        round(SR, 3),
        'MDD':           round(MDD, 3),
        'n':             len(senales),
        'n_win':         len(gans),
        'n_loss':        len(pers),
        'pnl_medio':     round(float(np.mean(pnls)), 4),
        'pnl_mediana':   round(float(np.median(pnls)), 4),
        'duracion_media':round(float(np.mean(durs)), 1),
    }


# ══════════════════════════════════════════════════════════════
#  GRID SEARCH
# ══════════════════════════════════════════════════════════════

def grid_search(df_train: pd.DataFrame,
                opciones_w:   List[float] = None,
                opciones_eps: List[float] = None,
                verbose: bool = True) -> Dict:
    """
    Búsqueda en malla sobre (w1,w2,w3,w4,eps).
    Restricción dura: w2 > w1 >= w3 >= w4.
    Devuelve dict con mejor_params, mejor_enorm y top20.
    """
    if opciones_w is None:
        opciones_w = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    if opciones_eps is None:
        opciones_eps = [0.015, 0.02, 0.025, 0.03, 0.04]

    # Generar combinaciones válidas
    combis = []
    for w2, w1, w3, w4 in product(opciones_w, repeat=4):
        if w2 > w1 >= w3 >= w4:
            if 0.50 <= (w1 + w2 + w3 + w4) <= 1.0:
                combis.append((w1, w2, w3, w4))

    total = len(combis) * len(opciones_eps) * 2  # x2 for modo_stop
    if verbose:
        print(f"  Combinaciones validas: {len(combis)} pesos "
              f"x {len(opciones_eps)} eps x 2 modos = {total} iteraciones")

    mejor_En     = -2.0
    mejor_params = None
    resultados   = []

    iterador = combis
    if HAS_TQDM:
        iterador = tqdm(combis, desc='Grid Search', unit='combi')

    for (w1, w2, w3, w4) in iterador:
        for eps in opciones_eps:
            for modo in ['fuerte', 'normal']:
                try:
                    p = Parametros(w1=w1, w2=w2, w3=w3, w4=w4,
                                   eps=eps, modo_stop=modo)
                except ValueError:
                    continue

                try:
                    senales = ejecutar_backtest(df_train, p)
                except Exception:
                    continue

                En = calcular_enorm(senales)
                n  = len(senales)

                resultados.append({
                    'w1': w1, 'w2': w2, 'w3': w3, 'w4': w4,
                    'eps': eps, 'modo_stop': modo,
                    'E_norm': En, 'n': n,
                })

                if En > mejor_En and n >= 5:
                    mejor_En     = En
                    mejor_params = p
                    if verbose and HAS_TQDM:
                        iterador.set_postfix(
                            mejor=f"{mejor_En:.4f}",
                            w=f"({w1},{w2},{w3},{w4})",
                            eps=eps, modo=modo, n=n
                        )
                    elif verbose:
                        print(f"  * E={En:.4f} w=({w1},{w2},{w3},{w4}) "
                              f"eps={eps} modo={modo} n={n}")

    if mejor_params is None:
        # Fallback: parámetros por defecto del libro
        mejor_params = Parametros()
        mejor_En     = calcular_enorm(
            ejecutar_backtest(df_train, mejor_params))

    top20 = sorted(resultados, key=lambda x: x['E_norm'],
                   reverse=True)[:20]

    return {
        'mejor_params': mejor_params,
        'mejor_enorm':  mejor_En,
        'top20':        top20,
        'n_evaluados':  len(resultados),
    }


# ══════════════════════════════════════════════════════════════
#  VALIDACIÓN CRUZADA TEMPORAL (5-fold)
# ══════════════════════════════════════════════════════════════

def validacion_cruzada_temporal(df: pd.DataFrame,
                                  params: Parametros,
                                  n_folds: int = 5) -> Dict:
    """
    Divide df en n_folds ventanas temporales y evalúa en cada una.
    Test de robustez del Cap. 8.
    """
    N      = len(df)
    tam    = N // n_folds
    enorms = []

    for i in range(n_folds):
        inicio = i * tam
        fin    = inicio + tam
        df_fold = df.iloc[inicio:fin].copy().reset_index(drop=True)
        if len(df_fold) < 60:
            continue
        try:
            senales = ejecutar_backtest(df_fold, params)
            En      = calcular_enorm(senales)
            enorms.append(En)
        except Exception:
            enorms.append(-1.0)

    positivos = sum(1 for e in enorms if e > 0)
    return {
        'enorms_por_fold': enorms,
        'media':           round(float(np.mean(enorms)), 4) if enorms else -1,
        'std':             round(float(np.std(enorms)), 4)  if enorms else -1,
        'folds_positivos': positivos,
        'n_folds':         len(enorms),
        'robusto':         positivos >= int(np.ceil(len(enorms) * 0.6)),
    }
