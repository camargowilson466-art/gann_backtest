"""
simulador.py — Simulador de señales del Sistema Gann-Jenkins v5.0.
Procesa barras en orden cronológico estricto, sin look-ahead bias.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from sistema_gann import (
    Parametros, EstadoSistema, Direccion,
    calcular_sigma, sigma_umbral,
    detectar_evento_extremo, contar_barras_acumulacion,
    calcular_nivel_mercado, calcular_niveles,
    nivel_inferior_a, calcular_vref,
    calcular_stop_jenkins
)


@dataclass
class Senal:
    """Registro completo de una señal ejecutada."""
    id:              int
    barra_entrada:   int
    fecha_entrada:   pd.Timestamp
    precio_entrada:  float
    direccion:       Direccion
    nivel_mercado:   int     = 0
    sigma_entrada:   float   = 0.0
    barra_salida:    int     = 0
    fecha_salida:    Optional[pd.Timestamp] = None
    precio_salida:   float   = 0.0
    causa_salida:    str     = ''
    pnl_pct:         float   = 0.0
    stop_precio:     float   = 0.0
    componentes:     Dict    = field(default_factory=dict)

    @property
    def ganadora(self) -> bool:
        return self.pnl_pct > 0

    @property
    def duracion_barras(self) -> int:
        return max(0, self.barra_salida - self.barra_entrada)

    def calcular_pnl(self, precio_salida: float):
        if self.direccion == Direccion.LARGA:
            self.pnl_pct = (precio_salida / self.precio_entrada) - 1
        elif self.direccion == Direccion.CORTA:
            self.pnl_pct = (self.precio_entrada / precio_salida) - 1
        else:
            self.pnl_pct = 0.0
        self.precio_salida = precio_salida


def _direccion_por_nivel(nivel: int) -> Direccion:
    """Dirección permitida según nivel de mercado."""
    if nivel == 3:
        return Direccion.CORTA
    elif nivel == -3:
        return Direccion.LARGA
    elif nivel >= 0:
        return Direccion.LARGA
    else:
        return Direccion.LARGA


def ejecutar_backtest(df: pd.DataFrame,
                      params: Parametros,
                      barra_inicio: int = 30,
                      verbose: bool = False) -> List[Senal]:
    """
    Backtest principal. Devuelve lista de señales ejecutadas.

    Reglas:
    - Pivote inicial = mínimo de las primeras 30 barras
    - Sin look-ahead bias en generación de señales
    - Invalidación activa reinicio automático de pivote
    - Eventos extremos activan cooldown
    """
    df = df.reset_index(drop=True)
    N  = len(df)

    # Pivote inicial
    idx0 = int(df['close'].iloc[:barra_inicio].idxmin())
    estado = EstadoSistema(
        P0=float(df['close'].iloc[idx0]),
        T0=idx0,
    )

    senales: List[Senal] = []
    senal_actual: Optional[Senal] = None
    senal_id = 0

    for t in range(barra_inicio, N):
        P     = float(df['close'].iloc[t])
        fecha = df['timestamp'].iloc[t]

        # ── Cooldown ──────────────────────────────────────────
        if estado.cooldown > 0:
            estado.cooldown -= 1
            continue

        # ── Evento extremo ────────────────────────────────────
        if detectar_evento_extremo(df, t, k=params.k_extreme):
            if senal_actual is not None:
                senal_actual.calcular_pnl(P)
                senal_actual.barra_salida  = t
                senal_actual.fecha_salida  = fecha
                senal_actual.causa_salida  = 'EVENTO_EXTREMO'
                senales.append(senal_actual)
                senal_actual = None

            estado.P0       = P
            estado.T0       = t
            estado.senal_activa = False
            estado.cooldown = params.k_cool
            if verbose:
                print(f"[{t}] {fecha.date()} EVENTO EXTREMO → pivote {P:.0f}")
            continue

        # ── Calcular contexto ─────────────────────────────────
        nivel     = calcular_nivel_mercado(df, t)
        umbral    = sigma_umbral(nivel)
        dir_cand  = _direccion_por_nivel(nivel)

        # ── Verificar invalidacion si hay senal activa ─────────
        if senal_actual is not None:
            # Stop geometrico Jenkins Cap. 8
            stop_jenkins = calcular_stop_jenkins(
                senal_actual.precio_entrada,
                modo=params.modo_stop
            )
            # Nivel R_{n-1} como referencia estructural
            R_n1 = nivel_inferior_a(senal_actual.precio_entrada,
                                     estado.P0)

            invalidar_por_stop  = P < stop_jenkins
            invalidar_por_nivel = (df['close'].iloc[t] < R_n1 and
                                   P < R_n1 * (1 - params.eps))
            invalidar = invalidar_por_stop or invalidar_por_nivel

            if invalidar:
                senal_actual.calcular_pnl(P)
                senal_actual.barra_salida = t
                senal_actual.fecha_salida = fecha
                senal_actual.causa_salida = 'INVALIDACION'
                senales.append(senal_actual)
                senal_actual = None

                # Reiniciar pivote
                estado.P0          = R_n1
                estado.T0          = t
                estado.senal_activa = False
                if verbose:
                    print(f"[{t}] {fecha.date()} INVALIDACIÓN "
                          f"→ nuevo pivote {R_n1:.0f}")
                continue

        # ── Evaluar nueva señal ───────────────────────────────
        if senal_actual is None:
            sigma_val, comps = calcular_sigma(df, t, estado, params, dir_cand)
            dt_acum = contar_barras_acumulacion(df, t)
            Vt      = float(df['volume'].iloc[t])
            Vref    = comps['Vref']

            ok = (sigma_val >= umbral and
                  Vt > Vref and
                  dt_acum >= params.N_acum)

            if ok:
                senal_id += 1
                R_n1_stop = nivel_inferior_a(P, estado.P0)
                senal_actual = Senal(
                    id            = senal_id,
                    barra_entrada = t,
                    fecha_entrada = fecha,
                    precio_entrada= P,
                    direccion     = dir_cand,
                    nivel_mercado = nivel,
                    sigma_entrada = sigma_val,
                    stop_precio   = calcular_stop_jenkins(
                        P, modo=params.modo_stop),
                    componentes   = comps,
                )
                estado.senal_activa  = True
                estado.precio_entrada = P
                if verbose:
                    print(f"[{t}] {fecha.date()} "
                          f"SEÑAL {dir_cand.value} @ {P:.0f} "
                          f"σ={sigma_val:.2f} ≥ {umbral:.2f} "
                          f"nivel={nivel}")

        # ── Actualizar pivote si el precio hace nuevo mínimo estructural ───
        # Solo si no hay señal activa y el precio es significativamente menor
        if senal_actual is None:
            ventana = min(20, t)
            minimo_local = df['close'].iloc[max(0, t-ventana):t].min()
            if P < minimo_local and P < estado.P0 * 0.90:
                estado.P0 = P
                estado.T0 = t

    # ── Cerrar señal abierta al fin del período ───────────────
    if senal_actual is not None:
        P_fin = float(df['close'].iloc[-1])
        senal_actual.calcular_pnl(P_fin)
        senal_actual.barra_salida = N - 1
        senal_actual.fecha_salida = df['timestamp'].iloc[-1]
        senal_actual.causa_salida = 'FIN_PERIODO'
        senales.append(senal_actual)

    return senales
