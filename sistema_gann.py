"""
sistema_gann.py — Nucleo del Sistema Gann-Jenkins v5.1
Mejoras Jenkins Caps. 8 (stop geometrico), 9 (peso cardinal), 11 (ciclo 90d).

Formulas del libro:
  R_k = (sqrt(P0) + k/4)^2
  tau_k = k * floor(sqrt(P0))
  sigma(t) = w1*w1_val(P) + w2*1[t∈S∪F∪C] + w3*1[angulo] + w4*1[arco] + w5*1[V>Vref]
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from enum import Enum

# ── Constantes ────────────────────────────────────────────────
FIBONACCI = [3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]

SIGMA_UMBRAL_MAP = {
    3: 0.75, 2: 0.65, 1: 0.55, 0: 0.50,
   -1: 0.55,-2: 0.65,-3: 0.60
}

# Ciclos universales del circulo (Jenkins Cap. 11, pag. 194-196)
CICLOS_CIRCULO = [90, 180, 270, 360, 450, 540, 630, 720]

# Niveles cardinales del Square of Nine (Jenkins Cap. 9, pag. 127)
NIVELES_CARDINALES = {2, 4, 6, 8}


# ── Stop geometrico Jenkins Cap. 8, pag. 111-113 ─────────────

def calcular_stop_jenkins(precio_entrada: float,
                           modo: str = 'fuerte') -> float:
    """
    Stop de seguimiento segun Jenkins Cap. 8, pag. 111-113.

    Modos:
      'fuerte'  -> (sqrt(P) - sqrt(sqrt(P)))^2
                  Distancia ~8-15% del precio. Aguanta correcciones normales.
      'normal'  -> (sqrt(P) - 1)^2
                  Distancia ~1-2% del precio. Equivalente a eps=0.01-0.02.
      'adaptivo' -> usa 'fuerte' por defecto.
    """
    raiz = np.sqrt(max(precio_entrada, 1.0))
    raiz_raiz = np.sqrt(raiz)

    if modo == 'fuerte':
        return (raiz - raiz_raiz) ** 2
    elif modo == 'normal':
        return (raiz - 1.0) ** 2
    else:
        return (raiz - raiz_raiz) ** 2


def distancia_stop_pct(precio_entrada: float,
                        modo: str = 'fuerte') -> float:
    """Devuelve la distancia del stop como % del precio de entrada."""
    stop = calcular_stop_jenkins(precio_entrada, modo)
    return (precio_entrada - stop) / precio_entrada


class Direccion(Enum):
    LARGA   = 'LARGA'
    CORTA   = 'CORTA'
    NINGUNA = 'NINGUNA'


@dataclass
class Parametros:
    """Todos los parámetros calibrables del sistema."""
    w1:       float = 0.20   # peso componente precio
    w2:       float = 0.30   # peso componente tiempo
    w3:       float = 0.15   # peso componente ángulo
    w4:       float = 0.10   # peso componente arco
    eps:      float = 0.02   # tolerancia zona de nivel Rn (para w1)
    modo_stop: str  = 'fuerte'  # 'fuerte', 'normal', 'adaptivo'
    N_vref:   int   = 25     # M5=5 semanas = 25 barras 1D (Cap. 5)
    N_acum:   int   = 1      # barras mínimas de acumulación
    k_cool:   int   = 3      # barras cooldown tras evento extremo
    k_extreme:float = 4.0    # k-sigmas para detectar evento extremo
    radio_arco:float= 90.0   # fijo validado; dinamico testado y rechazado
    escala_tf: float = 1.0   # 1.0=1D, 6.0=4H, 24.0=1H

    def __post_init__(self):
        if not (self.w2 > self.w1 >= self.w3 >= self.w4):
            raise ValueError(
                f"Jerarquía violada: necesita w2({self.w2}) > "
                f"w1({self.w1}) >= w3({self.w3}) >= w4({self.w4})"
            )


@dataclass
class EstadoSistema:
    """Estado interno del sistema en cada barra."""
    P0:            float     = 0.0
    T0:            int       = 0
    senal_activa:  bool      = False
    precio_entrada:float     = 0.0
    direccion:     Direccion = Direccion.NINGUNA
    cooldown:      int       = 0


# ══════════════════════════════════════════════════════════════
#  MÓDULO 1 — Square of Nine
# ══════════════════════════════════════════════════════════════

def calcular_niveles(P0: float, n: int = 250) -> np.ndarray:
    """R_k = (sqrt(P0) + k/4)^2  para k = 0..n"""
    raiz = np.sqrt(max(P0, 1e-10))
    k = np.arange(0, n + 1)
    return (raiz + k / 4.0) ** 2


def nivel_mas_cercano(P: float, P0: float,
                      n: int = 250) -> Tuple[int, float, float]:
    """
    Devuelve (k, R_k, distancia_relativa) del nivel más próximo a P.
    """
    niveles = calcular_niveles(P0, n)
    idx = int(np.argmin(np.abs(niveles - P)))
    Rk = niveles[idx]
    dist_rel = abs(P - Rk) / max(Rk, 1e-10)
    return idx, Rk, dist_rel


def w1_valor(P: float, P0: float, eps: float) -> float:
    """
    Componente w1 como valor continuo en [0, 1.5].
    0.0 -> precio fuera de cualquier zona de nivel
    1.0 -> precio en zona de nivel intermedio (k impar)
    1.5 -> precio en zona de nivel cardinal (k par: 2,4,6,8...)
    Jenkins Cap. 9, pag. 127: puntos cardinales tienen mayor peso.
    """
    k, Rk, dist = nivel_mas_cercano(P, P0)
    if dist > eps:
        return 0.0
    if k > 0 and k % 2 == 0:
        return 1.5   # cardinal
    return 1.0       # intermedio


def nivel_inferior_a(P: float, P0: float, n: int = 250) -> float:
    """Devuelve el nivel R_k más alto que está por debajo de P."""
    niveles = calcular_niveles(P0, n)
    bajos = niveles[niveles < P]
    return float(bajos[-1]) if len(bajos) > 0 else P0


# ══════════════════════════════════════════════════════════════
#  MÓDULO 2 — Ciclos temporales
# ══════════════════════════════════════════════════════════════

def calcular_squareouts(P0: float, max_k: int = 15,
                         escala_tf: float = 1.0) -> List[int]:
    """
    tau_k = k * floor(sqrt(P0) / escala_tf)
    escala_tf = 1.0 para 1D (default)
    escala_tf = 6.0 para 4H (1D tiene 6 barras de 4H)
    escala_tf = 24.0 para 1H
    """
    unidad_base = max(1, int(np.floor(np.sqrt(max(P0, 1e-10)))))
    unidad = max(1, int(round(unidad_base / escala_tf)))
    return [unidad * k for k in range(1, max_k + 1)]


def activar_w2(t: int, T0: int, P0: float,
               tolerancia: int = 1,
               escala_tf: float = 1.0) -> bool:
    """
    w2 activo si (t-T0) coincide con:
      1. Squareout de precio: k * floor(sqrt(P0) / escala_tf)
      2. Numero de Fibonacci
      3. Ciclo del circulo: multiplo de 90 barras (escalado por tf)
    Jenkins Cap. 11, pag. 194-196.
    """
    dt = t - T0
    if dt <= 0:
        return False

    # 1. Squareouts de precio
    for sq in calcular_squareouts(P0, escala_tf=escala_tf):
        if abs(dt - sq) <= tolerancia:
            return True

    # 2. Fibonacci
    for fib in FIBONACCI:
        if abs(dt - fib) <= tolerancia:
            return True

    # 3. Ciclos del circulo (Jenkins Cap. 11)
    for ciclo in CICLOS_CIRCULO:
        ciclo_escalado = max(1, int(round(ciclo / escala_tf)))
        if abs(dt - ciclo_escalado) <= tolerancia:
            return True

    return False


# ══════════════════════════════════════════════════════════════
#  MÓDULO 3 — Ángulo de Gann
# ══════════════════════════════════════════════════════════════

def calcular_alpha(P0: float) -> float:
    """
    Alpha calibrada segun rango del precio del pivote.
    Cap. 2 NSTD: pendiente del angulo 1x1 proporcional al precio.
    BTC P0=$60K -> alpha=3.0, SOL P0=$20 -> alpha=0.02
    """
    if P0 >= 10_000:
        return P0 * 0.00005
    elif P0 >= 1_000:
        return P0 * 0.0001
    elif P0 >= 100:
        return P0 * 0.0005
    else:
        return max(P0 * 0.001, 0.0001)


def precio_angulo(T0: int, P0: float, t: int,
                  razon: float = 0.0) -> float:
    """A_r(t) = P0 + alpha*(t-T0). Si razon=0, usa alpha calibrada."""
    if razon <= 0:
        razon = calcular_alpha(P0)
    return P0 + razon * (t - T0)


def activar_w3(P: float, T0: int, P0: float,
               t: int, dir: Direccion) -> bool:
    """
    w3 activo si precio esta en posicion favorable respecto al angulo 1x1.
    Usa alpha calibrada por precio del pivote.
    Larga: P > angulo. Corta: P < angulo.
    """
    ang = precio_angulo(T0, P0, t)
    if dir == Direccion.LARGA:
        return P > ang
    elif dir == Direccion.CORTA:
        return P < ang
    return False


# ══════════════════════════════════════════════════════════════
#  MÓDULO 4 — Arco de Jenkins
# ══════════════════════════════════════════════════════════════

def precio_arco(T0: int, P0: float, t: int,
                radio: float) -> Optional[float]:
    """
    P_arco(t) = P0 + sqrt(r^2 - (t-T0)^2)
    Devuelve None si fuera del arco.
    """
    dt = t - T0
    if abs(dt) > radio:
        return None
    return P0 + np.sqrt(max(radio ** 2 - dt ** 2, 0))


def activar_w4(P: float, T0: int, P0: float,
               t: int, radio: float = 90.0) -> bool:
    """w4 activo si precio toca o cruza el arco (señal de agotamiento)."""
    P_arc = precio_arco(T0, P0, t, radio)
    return (P_arc is not None) and (P <= P_arc)


# ══════════════════════════════════════════════════════════════
#  MÓDULO 5 — Volumen y nivel de mercado
# ══════════════════════════════════════════════════════════════

def calcular_vref(df: pd.DataFrame, t: int, N: int = 20) -> float:
    """Media de volumen en las N barras anteriores a t."""
    inicio = max(0, t - N)
    return float(df['volume'].iloc[inicio:t].mean())


def calcular_nivel_mercado(df: pd.DataFrame, t: int,
                            ventana: int = 200) -> int:
    """
    Nivel de actividad en {-3,-2,-1,0,+1,+2,+3}.
    Basado en posición del precio respecto a mu±sigma de largo plazo.
    """
    inicio = max(0, t - ventana)
    serie = df['close'].iloc[inicio:t]
    if len(serie) < 10:
        return 0
    mu    = serie.mean()
    sigma = serie.std()
    if sigma == 0:
        return 0
    P   = df['close'].iloc[t]
    Vt  = df['volume'].iloc[t]
    Vref= calcular_vref(df, t, 20)

    # Extremos con volumen anormal
    if t > 0:
        hist_max = df['close'].iloc[:t].max()
        hist_min = df['close'].iloc[:t].min()
        if P > hist_max * 0.95 and Vt > 2 * Vref:
            return +3
        if P < hist_min * 1.05 and Vt > 2 * Vref:
            return -3

    if   P > mu + 2 * sigma: return +2
    elif P > mu +     sigma: return +1
    elif P < mu - 2 * sigma: return -2
    elif P < mu -     sigma: return -1
    else:                    return  0


def sigma_umbral(nivel: int) -> float:
    return SIGMA_UMBRAL_MAP.get(nivel, 0.65)


def detectar_evento_extremo(df: pd.DataFrame, t: int,
                              N: int = 20, k: float = 4.0) -> bool:
    """True si |retorno_t| > k * sigma de los N retornos previos."""
    if t < N + 1:
        return False
    rets = df['close'].pct_change().iloc[t - N:t]
    sig  = rets.std()
    ret_t = abs(df['close'].pct_change().iloc[t])
    return bool(ret_t > k * sig) if sig > 0 else False


def contar_barras_acumulacion(df: pd.DataFrame, t: int) -> int:
    """
    Cuenta barras consecutivas con rango < ATR medio previo.
    Proxy de período de acumulación.
    """
    if t < 5:
        return 0
    atr_med = (df['high'] - df['low']).iloc[max(0, t - 20):t].mean()
    if atr_med == 0:
        return 0
    count = 0
    for i in range(t - 1, max(t - 30, 0), -1):
        rango = df['high'].iloc[i] - df['low'].iloc[i]
        if rango < atr_med:
            count += 1
        else:
            break
    return count


# ══════════════════════════════════════════════════════════════
#  MÓDULO 6 — Radio dinámico del arco (Jenkins Cap.10, pág.87)
# ══════════════════════════════════════════════════════════════

def calcular_radio_arco(df: pd.DataFrame, t: int,
                         estado: 'EstadoSistema',
                         ventana_mult: float = 1.5) -> float:
    """
    Radio del arco segun Jenkins Cap.10, pag.87.
    radio = (P_high - P_low) / unidad_squareout
    """
    P0 = estado.P0
    unidad = max(1, int(np.floor(np.sqrt(max(P0, 1e-10)))))

    ventana = max(20, int(ventana_mult * unidad))
    t_ini   = max(0, t - ventana)

    if t_ini >= t:
        return 90.0

    precios = df['close'].iloc[t_ini:t + 1]
    if len(precios) < 5:
        return 90.0

    P_high = float(precios.max())
    P_low  = float(precios.min())

    swing_range = P_high - P_low
    if swing_range <= 0 or unidad <= 0:
        return 90.0

    radio = swing_range / unidad
    return float(np.clip(radio, 10.0, 500.0))


# ══════════════════════════════════════════════════════════════
#  FUNCIÓN PRINCIPAL: sigma(t)
# ══════════════════════════════════════════════════════════════

def calcular_sigma(df: pd.DataFrame, t: int,
                   estado: EstadoSistema,
                   params: Parametros,
                   dir_cand: Direccion) -> Tuple[float, dict]:
    """
    Calcula sigma(t) y devuelve (valor, desglose_por_componente).
    """
    P    = df['close'].iloc[t]
    P0   = estado.P0
    T0   = estado.T0
    Vt   = df['volume'].iloc[t]
    Vref = calcular_vref(df, t, params.N_vref)

    c1_val = w1_valor(P, P0, params.eps)
    c1 = c1_val > 0
    c2 = activar_w2(t, T0, P0, escala_tf=params.escala_tf)
    c3 = activar_w3(P, T0, P0, t, dir_cand)
    # Componente w4: arco con radio dinamico (Jenkins Cap.10)
    if params.radio_arco > 0:
        radio_efectivo = params.radio_arco
    else:
        radio_efectivo = calcular_radio_arco(df, t, estado)
    c4 = activar_w4(P, T0, P0, t, radio_efectivo)
    c5 = bool(Vt > Vref)

    sigma_raw = (params.w1 * c1_val +
                 params.w2 * c2 +
                 params.w3 * c3 +
                 params.w4 * c4)

    # Normalizar: suma_pesos_max = w1*1.5 + w2 + w3 + w4
    suma_pesos_max = params.w1 * 1.5 + params.w2 + params.w3 + params.w4
    sigma = sigma_raw / suma_pesos_max if suma_pesos_max > 0 else 0.0

    return sigma, {
        'c1': c1, 'c1_val': c1_val,
        'c1_cardinal': c1_val == 1.5,
        'c2': c2, 'c3': c3, 'c4': c4, 'c5_vol': c5,
        'sigma': sigma, 'sigma_raw': sigma_raw,
        'Vref': Vref, 'P': P, 'P0': P0
    }
