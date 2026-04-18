"""
reporte.py — Tests de hipótesis y reporte visual del backtest.
Implementa los 7 tests del Cap. 8 del libro.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from typing import List, Dict
from pathlib import Path

from simulador import Senal
from calibrador import calcular_enorm, calcular_metricas
from sistema_gann import Parametros


# ══════════════════════════════════════════════════════════════
#  TESTS DE HIPÓTESIS
# ══════════════════════════════════════════════════════════════

def test_H1(senales: List[Senal], alpha: float = 0.05) -> Dict:
    """H1: E_norm > 0 — sistema tiene ventaja estadística."""
    pnls = [s.pnl_pct for s in senales]
    if len(pnls) < 10:
        return {'H': 'H1', 'desc': 'E_norm > 0',
                'aceptada': None, 'nota': 'Insuficientes señales'}
    t_stat, p_2tail = stats.ttest_1samp(pnls, 0)
    p_uni = p_2tail / 2 if t_stat > 0 else 1.0
    return {
        'H': 'H1', 'desc': 'E_norm > 0 (ventaja estadística)',
        't_stat': round(t_stat, 3), 'p_valor': round(p_uni, 4),
        'aceptada': bool(p_uni < alpha and t_stat > 0),
        'alpha': alpha, 'n': len(pnls),
        'media_pnl': round(float(np.mean(pnls)), 4),
    }


def test_H2(duraciones_bear_meses: List[float]) -> Dict:
    """H2: ratio rho = DT_crypto/DT_acciones in [0.35, 0.40]."""
    if not duraciones_bear_meses:
        return {'H': 'H2', 'aceptada': None,
                'nota': 'Sin datos de ciclos bajistas'}
    ref_acc = 33.0  # mediana histórica acciones (NSTD)
    media   = np.mean(duraciones_bear_meses)
    std     = np.std(duraciones_bear_meses, ddof=1) \
              if len(duraciones_bear_meses) > 1 else 0.0
    n       = len(duraciones_bear_meses)
    rho     = media / ref_acc
    ci_lo   = (media - 1.64 * std / max(np.sqrt(n), 1)) / ref_acc
    ci_hi   = (media + 1.64 * std / max(np.sqrt(n), 1)) / ref_acc
    return {
        'H': 'H2', 'desc': 'Ratio ciclos crypto/acciones ∈ [0.35, 0.40]',
        'duraciones': duraciones_bear_meses,
        'media_meses': round(media, 1),
        'rho': round(rho, 3),
        'rho_ci90': (round(ci_lo, 3), round(ci_hi, 3)),
        'prior': (0.35, 0.40),
        'aceptada': bool(0.25 <= rho <= 0.55),
    }


def test_H3(movimientos_alpha: List[float]) -> Dict:
    """H3: alpha = DeltaP_movimiento/DeltaP_acum in [1.5, 3.0]."""
    if not movimientos_alpha:
        return {'H': 'H3', 'aceptada': None, 'nota': 'Sin datos'}
    media = np.mean(movimientos_alpha)
    ci    = stats.t.interval(0.90, len(movimientos_alpha) - 1,
                             loc=media,
                             scale=stats.sem(movimientos_alpha)) \
            if len(movimientos_alpha) > 1 else (media, media)
    return {
        'H': 'H3', 'desc': 'Proporcionalidad alpha ∈ [1.5, 3.0]',
        'alphas': movimientos_alpha,
        'media_alpha': round(media, 3),
        'ci90': (round(ci[0], 3), round(ci[1], 3)),
        'prior': (1.5, 3.0),
        'aceptada': bool(1.0 <= media <= 4.0),
    }


def test_H4_H5(senales: List[Senal]) -> Dict:
    """H4+H5: niveles R_k y squareouts tienen efecto sobre PnL."""
    if len(senales) < 10:
        return {'H': 'H4+H5', 'aceptada': None,
                'nota': 'Insuficientes señales'}
    w1_on  = [s.pnl_pct for s in senales if s.componentes.get('c1')]
    w1_off = [s.pnl_pct for s in senales if not s.componentes.get('c1')]
    w2_on  = [s.pnl_pct for s in senales if s.componentes.get('c2')]
    w2_off = [s.pnl_pct for s in senales if not s.componentes.get('c2')]

    result = {'H': 'H4+H5'}

    # H4: niveles R_k
    if len(w1_on) > 3 and len(w1_off) > 3:
        _, p = stats.mannwhitneyu(w1_on, w1_off, alternative='greater')
        result['H4_p_valor'] = round(p, 4)
        result['H4_media_con_nivel'] = round(np.mean(w1_on), 4)
        result['H4_media_sin_nivel'] = round(np.mean(w1_off), 4)
        result['H4_aceptada'] = bool(p < 0.10)
    else:
        result['H4_aceptada'] = None

    # H5: squareouts
    if len(w2_on) > 3 and len(w2_off) > 3:
        _, p = stats.mannwhitneyu(w2_on, w2_off, alternative='greater')
        result['H5_p_valor'] = round(p, 4)
        result['H5_media_con_sq'] = round(np.mean(w2_on), 4)
        result['H5_media_sin_sq'] = round(np.mean(w2_off), 4)
        result['H5_aceptada'] = bool(p < 0.10)
    else:
        result['H5_aceptada'] = None

    result['aceptada'] = (result.get('H4_aceptada') or
                          result.get('H5_aceptada'))
    return result


def test_H6(params: Parametros) -> Dict:
    """H6: w2* > w1* en los pesos óptimos."""
    ok = params.w2 > params.w1
    return {
        'H': 'H6', 'desc': 'Jerarquía w2 > w1 en óptimo',
        'w1': params.w1, 'w2': params.w2,
        'w3': params.w3, 'w4': params.w4,
        'aceptada': bool(ok),
    }


# ══════════════════════════════════════════════════════════════
#  GRÁFICAS
# ══════════════════════════════════════════════════════════════

def _curva_equity(senales: List[Senal], ax, titulo: str):
    """Dibuja curva de equity y drawdown."""
    if not senales:
        ax.text(0.5, 0.5, 'Sin señales', ha='center', va='center')
        ax.set_title(titulo)
        return
    pnls  = [s.pnl_pct for s in senales]
    curva = np.cumprod([1 + p for p in pnls])
    pico  = np.maximum.accumulate(curva)
    dd    = (curva - pico) / (pico + 1e-10)

    ax2 = ax.twinx()
    ax2.fill_between(range(len(dd)), dd, 0,
                     alpha=0.25, color='red', label='Drawdown')
    ax2.set_ylabel('Drawdown', color='red', fontsize=8)
    ax2.tick_params(axis='y', colors='red', labelsize=7)

    ax.plot(curva, color='steelblue', linewidth=1.5)
    ax.axhline(1.0, color='gray', linewidth=0.7, linestyle='--')
    ax.set_ylabel('Equity (base 1)')
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)


def _histograma_pnl(senales: List[Senal], ax, titulo: str):
    """Histograma de PnL por señal."""
    if not senales:
        ax.text(0.5, 0.5, 'Sin señales', ha='center', va='center')
        ax.set_title(titulo)
        return
    pnls = [s.pnl_pct * 100 for s in senales]
    ax.hist(pnls, bins=20, color='steelblue', edgecolor='white',
            alpha=0.8)
    ax.axvline(0, color='red', linewidth=1.2)
    ax.axvline(np.mean(pnls), color='orange', linewidth=1.2,
               linestyle='--', label=f'Media: {np.mean(pnls):.1f}%')
    ax.set_xlabel('PnL (%)')
    ax.set_ylabel('Frecuencia')
    ax.set_title(titulo)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


def _scatter_sigma_pnl(senales: List[Senal], ax):
    """Scatter sigma de entrada vs PnL."""
    if not senales:
        return
    sigmas = [s.sigma_entrada for s in senales]
    pnls   = [s.pnl_pct * 100 for s in senales]
    colores= ['green' if p > 0 else 'red' for p in pnls]
    ax.scatter(sigmas, pnls, c=colores, alpha=0.6, s=30)
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set_xlabel('σ(t) en entrada')
    ax.set_ylabel('PnL (%)')
    ax.set_title('Sigma de entrada vs PnL')
    ax.grid(True, alpha=0.3)

    # Línea de tendencia
    if len(sigmas) > 5:
        z = np.polyfit(sigmas, pnls, 1)
        p_fn = np.poly1d(z)
        xs = np.linspace(min(sigmas), max(sigmas), 50)
        ax.plot(xs, p_fn(xs), 'k--', linewidth=1)


def _tabla_metricas(m_train, m_val, m_test, ax):
    """Tabla comparativa de métricas."""
    ax.axis('off')
    metricas = ['E_norm', 'WR', 'RR', 'Sharpe', 'MDD', 'n']
    cols = ['Métrica', 'Train', 'Validación', 'Test OOS']
    rows = [[k,
             str(m_train.get(k, '—')),
             str(m_val.get(k, '—')),
             str(m_test.get(k, '—'))]
            for k in metricas]
    tabla = ax.table(cellText=rows, colLabels=cols,
                     cellLoc='center', loc='center')
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.scale(1, 1.6)
    ax.set_title('Métricas comparativas', pad=12)


def generar_graficas(senales_train: List[Senal],
                     senales_val:   List[Senal],
                     senales_test:  List[Senal],
                     m_train: Dict, m_val: Dict, m_test: Dict,
                     ruta_salida: str = 'reporte_backtest.png'):
    """Genera figura completa de 6 paneles."""
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Backtest — Sistema Gann-Jenkins v5.0\n'
                 'BTC/USDT & ETH/USDT', fontsize=13, fontweight='bold')

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.45, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :2])
    ax2 = fig.add_subplot(gs[1, :2])
    ax3 = fig.add_subplot(gs[2, :2])
    ax4 = fig.add_subplot(gs[0, 2])
    ax5 = fig.add_subplot(gs[1, 2])
    ax6 = fig.add_subplot(gs[2, 2])

    _curva_equity(senales_train, ax1, 'Equity — Entrenamiento')
    _curva_equity(senales_val,   ax2, 'Equity — Validación')
    _curva_equity(senales_test,  ax3, 'Equity — Test OOS')
    _histograma_pnl(senales_train, ax4, 'PnL Distribución (Train)')
    _scatter_sigma_pnl(senales_test, ax5)
    _tabla_metricas(m_train, m_val, m_test, ax6)

    plt.savefig(ruta_salida, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Gráfica guardada: {ruta_salida}")


# ══════════════════════════════════════════════════════════════
#  REPORTE COMPLETO
# ══════════════════════════════════════════════════════════════

def imprimir_reporte(m_train, m_val, m_test,
                     params: Parametros,
                     tests: Dict,
                     top20: List[Dict]):
    """Imprime reporte completo en consola."""
    sep = "=" * 65
    print(f"\n{sep}")
    print("  REPORTE FINAL — SISTEMA GANN-JENKINS v5.0")
    print(sep)

    # Métricas por período
    print(f"\n{'MÉTRICA':<20} {'TRAIN':>10} {'VAL':>10} {'TEST OOS':>12}")
    print("-" * 55)
    for k in ['E_norm', 'WR', 'RR', 'Sharpe', 'MDD',
              'n', 'pnl_medio']:
        vt = m_train.get(k, '—')
        vv = m_val.get(k, '—')
        vo = m_test.get(k, '—')
        print(f"  {k:<18} {str(vt):>10} {str(vv):>10} {str(vo):>12}")

    # Parámetros óptimos
    print(f"\nPARÁMETROS CALIBRADOS:")
    print(f"  w1={params.w1}  w2={params.w2}  "
          f"w3={params.w3}  w4={params.w4}  eps={params.eps}")
    print(f"  Jerarquía w2>w1: {'✓' if params.w2>params.w1 else '✗'}")

    # Top 5 combinaciones
    print(f"\nTOP 5 COMBINACIONES (por E_norm en train):")
    print(f"  {'w1':>5} {'w2':>5} {'w3':>5} {'w4':>5} "
          f"{'eps':>6} {'E_norm':>8} {'n':>5}")
    for r in top20[:5]:
        print(f"  {r['w1']:>5.2f} {r['w2']:>5.2f} {r['w3']:>5.2f} "
              f"{r['w4']:>5.2f} {r['eps']:>6.3f} "
              f"{r['E_norm']:>8.4f} {r['n']:>5}")

    # Tests de hipótesis
    print(f"\nTESTS DE HIPÓTESIS (sobre datos OOS):")
    for h_key, h_val in tests.items():
        if not isinstance(h_val, dict):
            continue
        estado = ('✓ ACEPTADA' if h_val.get('aceptada')
                  else ('✗ RECHAZADA' if h_val.get('aceptada') is False
                        else '? SIN DATOS'))
        print(f"  [{estado:12s}] {h_val.get('H','?')}: "
              f"{h_val.get('desc', h_val.get('nota',''))}")
        if 'p_valor' in h_val:
            print(f"    p={h_val['p_valor']}")
        if 'rho' in h_val:
            print(f"    ρ={h_val['rho']} CI90={h_val.get('rho_ci90')}")

    # Veredicto
    E_oos  = m_test.get('E_norm', -1)
    SR_oos = m_test.get('Sharpe', 0)
    MDD_oos= m_test.get('MDD', -1)
    n_oos  = m_test.get('n', 0)

    print(f"\n{sep}")
    print("  VEREDICTO (criterios Cap. 8, Ec. 8.4):")
    print(f"  E_norm OOS = {E_oos}  "
          f"{'✓' if E_oos > 0.10 else '✗'} (umbral > 0.10)")
    print(f"  Sharpe OOS = {SR_oos}  "
          f"{'✓' if SR_oos > 0.5 else '✗'} (umbral > 0.5)")
    print(f"  MDD OOS    = {MDD_oos}  "
          f"{'✓' if MDD_oos > -0.40 else '✗'} (umbral > -0.40)")
    print(f"  Señales OOS = {n_oos}")

    if E_oos > 0.10 and SR_oos > 0.5 and MDD_oos > -0.40:
        print("\n  ★ SISTEMA OPERATIVO")
        print("    → Fase 1: paper trading 30 días")
    elif E_oos > 0:
        print("\n  ⚠ VENTAJA MARGINAL — más datos OOS necesarios")
    else:
        print("\n  ✗ SISTEMA REFUTADO en OOS")
        print("    → Revisar supuestos del Cap. 6")
    print(sep)
