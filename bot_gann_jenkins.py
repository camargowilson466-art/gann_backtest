"""
bot_gann_jenkins.py — Orquestador principal del bot.
Ciclo: escanear universo -> evaluar sigma -> paper trade -> actualizar precios.
"""

import sys
import time
import json
import logging
import threading
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

sys.path.insert(0, r'C:\Users\camar\gann_backtest')

from sistema_gann import (
    Parametros, calcular_sigma, EstadoSistema,
    Direccion, calcular_stop_jenkins, sigma_umbral,
    calcular_nivel_mercado
)
from gann_scanner  import escanear_universo, guardar_universo
from paper_trader  import PaperTrader
import dashboard.server as dash_srv

logger = logging.getLogger('bot_gann_jenkins')

PARAMS = Parametros(
    w1=0.20, w2=0.40, w3=0.20, w4=0.10,
    eps=0.02, N_vref=25, N_acum=1,
    k_cool=3, k_extreme=4.0,
    radio_arco=90.0, escala_tf=1.0,
    modo_stop='normal'
)

ESTADO_GLOBAL = {
    'estado':            'INICIANDO',
    'ultimo_escaneo':    None,
    'n_simbolos':        0,
    'simbolos_analizados': 0,
    'senales_hoy':       [],
    'log':               [],
    'paper':             {},
    'sigma_por_simbolo': {},
    'timestamp':         None,
}
_lock = threading.Lock()


def log_msg(mensaje: str, nivel: str = 'INFO'):
    ts = datetime.now(timezone.utc).strftime('%H:%M:%S')
    entrada = {'ts': ts, 'nivel': nivel, 'msg': mensaje}
    with _lock:
        ESTADO_GLOBAL['log'].insert(0, entrada)
        ESTADO_GLOBAL['log'] = ESTADO_GLOBAL['log'][:100]
    logger.info(mensaje)


def evaluar_simbolo(simbolo: str, datos: dict,
                     trader: PaperTrader) -> Optional[dict]:
    df  = datos['df']
    P0  = datos['P0']
    T0  = datos['T0']
    t   = len(df) - 1

    if t < 50:
        return None

    # GUARDIA: P0 invalido
    if P0 is None or P0 <= 0:
        return None

    precio_actual = float(df['close'].iloc[-1])

    # GUARDIA: P0 mayor que precio actual (pivote no tiene sentido)
    if P0 >= precio_actual:
        return None

    estado = EstadoSistema(P0=P0, T0=T0)

    try:
        sigma, comps = calcular_sigma(df, t, estado, PARAMS, Direccion.LARGA)
    except Exception:
        return None

    try:
        nivel = calcular_nivel_mercado(df, t)
    except Exception:
        nivel = 0

    umbral = sigma_umbral(nivel)

    with _lock:
        ESTADO_GLOBAL['sigma_por_simbolo'][simbolo] = {
            'sigma': round(float(sigma), 4),
            'umbral': round(float(umbral), 3),
            'nivel': int(nivel),
            'c1': bool(comps.get('c1', False)),
            'c1_cardinal': bool(comps.get('c1_cardinal', False)),
            'c2': bool(comps.get('c2', False)),
            'c3': bool(comps.get('c3', False)),
            'c4': bool(comps.get('c4', False)),
            'c5_vol': bool(comps.get('c5_vol', False)),
            'P0': round(float(P0), 2),
            'T0': int(T0),
            'dt': t - T0,
        }

    # c1 OBLIGATORIO: precio debe estar en nivel R_k
    if not comps.get('c1', False):
        if sigma >= umbral and comps.get('c5_vol', False):
            log_msg(f"CANDIDATO_SIN_NIVEL: {simbolo} s={sigma:.4f} "
                    f"(c1=False, esperando precio en R_k)")
        return None

    if sigma < umbral:
        return None
    if not comps.get('c5_vol', False):
        return None

    stop = calcular_stop_jenkins(precio_actual, PARAMS.modo_stop)

    # GUARDIA: stop invalido
    if stop <= 0 or stop >= precio_actual:
        log_msg(f"RECHAZO: {simbolo} -- stop invalido ({stop:.4f})", 'WARN')
        return None

    dist_stop = (precio_actual - stop) / precio_actual
    if dist_stop < 0.005:
        log_msg(f"RECHAZO: {simbolo} -- stop muy cerca ({dist_stop*100:.2f}%)", 'WARN')
        return None

    # Log detallado de senal (estilo libro)
    from sistema_gann import nivel_mas_cercano, calcular_squareouts
    k_nivel, Rk, dist_rel = nivel_mas_cercano(precio_actual, P0)
    log_msg(f"SENAL: {simbolo} s={sigma:.3f} | P0=${P0:,.0f} "
            f"R{k_nivel}=${Rk:,.0f} dist={dist_rel*100:.1f}% | "
            f"dt={t-T0} | c1={'C' if comps.get('c1_cardinal') else 'T' if comps.get('c1') else 'F'} "
            f"c2={'T' if comps.get('c2') else 'F'} c3={'T' if comps.get('c3') else 'F'} "
            f"c5={'T' if comps.get('c5_vol') else 'F'} | "
            f"stop=${stop:,.0f} ({PARAMS.modo_stop}) | umbral={umbral:.2f} (l={nivel})")

    return {
        'simbolo': simbolo, 'precio': precio_actual, 'stop': stop,
        'sigma': round(sigma, 4), 'umbral': round(umbral, 3),
        'nivel': nivel,
        'componentes': {k: bool(comps.get(k, False)) for k in
                        ['c1','c1_cardinal','c2','c3','c4','c5_vol']},
        'P0': round(P0, 2), 'T0': T0,
        'k_nivel': int(k_nivel), 'Rk': round(float(Rk), 2),
        'dist_nivel_pct': round(float(dist_rel * 100), 2),
        'dt': t - T0,
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }


def ciclo_escaneo(trader: PaperTrader):
    log_msg("Iniciando escaneo del universo Binance...")
    with _lock:
        ESTADO_GLOBAL['estado'] = 'ESCANEANDO'

    def progreso(actual, total, aceptados):
        with _lock:
            ESTADO_GLOBAL['simbolos_analizados'] = actual
            ESTADO_GLOBAL['n_simbolos'] = total

    universo = escanear_universo(progreso_callback=progreso)
    guardar_universo(universo)

    log_msg(f"Universo: {len(universo)} simbolos aceptados")
    with _lock:
        ESTADO_GLOBAL['n_simbolos'] = len(universo)
        ESTADO_GLOBAL['estado'] = 'EVALUANDO'

    senales = []
    n_cerca_umbral = 0
    n_sin_volumen = 0
    for simbolo, datos in universo.items():
        senal = evaluar_simbolo(simbolo, datos, trader)
        # Contar casi-senales para el log informativo
        sigma_info = ESTADO_GLOBAL.get('sigma_por_simbolo', {}).get(simbolo, {})
        s = sigma_info.get('sigma', 0)
        u = sigma_info.get('umbral', 1)
        if s >= u and not sigma_info.get('c5_vol', False):
            n_sin_volumen += 1
        elif s >= u * 0.8:
            n_cerca_umbral += 1
        if senal:
            pos_id = trader.abrir_posicion(
                simbolo=senal['simbolo'], precio=senal['precio'],
                stop=senal['stop'], sigma=senal['sigma'],
                componentes=senal['componentes'],
                nivel_mercado=senal['nivel'],
            )
            senal['pos_id'] = pos_id
            senal['abierta'] = pos_id is not None
            senales.append(senal)
            log_msg(f"SENAL: {simbolo} s={senal['sigma']} "
                    f"{'-> POSICION ABIERTA' if pos_id else '(sin capital)'}")

    with _lock:
        ESTADO_GLOBAL['senales_hoy'] = senales
        ESTADO_GLOBAL['ultimo_escaneo'] = datetime.now(timezone.utc).isoformat()
        ESTADO_GLOBAL['estado'] = 'ACTIVO'
        ESTADO_GLOBAL['paper'] = trader.to_dict()
        ESTADO_GLOBAL['timestamp'] = datetime.now(timezone.utc).isoformat()

    # Inyectar universo al dashboard para correlaciones
    dash_srv._universo = universo
    dash_srv.actualizar_equity()
    dash_srv.METRICAS_SESION['n_reescaneos'] += 1
    dash_srv.METRICAS_SESION['total_evaluados'] += len(universo)

    log_msg(f"Escaneo completado: {len(senales)} senales | "
            f"{n_sin_volumen} bloqueadas por volumen | "
            f"{n_cerca_umbral} cerca del umbral")

    # Alertas de proximos eventos temporales
    import math
    sigma_data = ESTADO_GLOBAL.get('sigma_por_simbolo', {})
    for sym, datos in sorted(sigma_data.items(),
                              key=lambda x: x[1].get('sigma', 0),
                              reverse=True)[:5]:
        P0s = datos.get('P0', 0)
        dt_s = datos.get('dt', 0)
        if P0s <= 0 or dt_s <= 0:
            continue
        # Proximo ciclo 90d o fibonacci
        for label, target in [('C90', 90), ('C180', 180), ('F89', 89), ('F144', 144)]:
            faltan = target - dt_s
            if 0 < faltan <= 7:
                w1e = 0.30 if datos.get('c1_cardinal') else (0.20 if datos.get('c1') else 0)
                sigma_proj = (w1e + 0.40 + 0.20 * float(datos.get('c3', False)) +
                              0.10 * float(datos.get('c4', False)))
                umbral = datos.get('umbral', 0.65)
                if sigma_proj >= umbral:
                    log_msg(f"ALERTA {faltan}D: {sym} -- {label} en {faltan} dias | "
                            f"sigma_proj={sigma_proj:.3f} >= umbral={umbral:.2f}", 'WARN')

    if len(senales) == 0:
        ahora = datetime.now(timezone.utc)
        if ahora.hour != 0:
            log_msg("NOTA: Vela diaria parcial. Volumen puede bloquear senales. "
                    "Proximo escaneo post-cierre UTC evaluara velas completas.", 'INFO')
    return universo


def ciclo_actualizacion(universo: dict, trader: PaperTrader):
    import ccxt
    exch = ccxt.binance({'enableRateLimit': True})
    while True:
        time.sleep(300)
        for pos in trader.posiciones_abiertas:
            sym = pos.simbolo
            sym_ccxt = sym if '/' in sym else sym.replace('USDT', '/USDT')
            try:
                ticker = exch.fetch_ticker(sym_ccxt)
                precio = float(ticker['last'])
                trader.actualizar_precio(sym, precio)
            except Exception:
                pass
        with _lock:
            ESTADO_GLOBAL['paper'] = trader.to_dict()
            ESTADO_GLOBAL['timestamp'] = datetime.now(timezone.utc).isoformat()
        dash_srv.actualizar_equity()


def validar_posiciones_existentes(trader: PaperTrader):
    """Cierra posiciones invalidas al arrancar."""
    a_cerrar = []
    for pos in trader.posiciones_abiertas:
        precio = pos.precio_entrada
        stop = pos.stop_precio
        razones = []
        if stop is None or stop <= 0:
            razones.append('stop_cero')
        elif stop >= precio:
            razones.append('stop_mayor_precio')
        if precio < 0.10:
            razones.append('precio_bajo_minimo')
        if 0.95 <= precio <= 1.05:
            razones.append('stablecoin')
        if razones:
            a_cerrar.append((pos.id, precio, '+'.join(razones)))
    for pos_id, precio, causa in a_cerrar:
        trader.cerrar_posicion(pos_id, precio, causa)
        log_msg(f"POSICION CERRADA AL INICIO ({causa}): {pos_id}", 'WARN')


def iniciar():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(name)s %(levelname)s %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('./data/bot.log'),
        ]
    )
    Path('./data').mkdir(exist_ok=True)
    trader = PaperTrader()

    log_msg("Bot Gann-Jenkins v5.1 iniciado")
    log_msg(f"Capital paper: ${trader.capital_actual:,.2f} USD")

    # FIX 4: Cerrar posiciones invalidas heredadas
    validar_posiciones_existentes(trader)

    universo = ciclo_escaneo(trader)

    t_update = threading.Thread(
        target=ciclo_actualizacion,
        args=(universo, trader), daemon=True)
    t_update.start()

    def reescaneo_diario():
        while True:
            ahora = datetime.now(timezone.utc)
            segundos = (
                (24 - ahora.hour - 1) * 3600
                + (60 - ahora.minute - 1) * 60
                + (60 - ahora.second) + 15 * 60
            )
            log_msg(f"Proximo re-escaneo en {segundos//3600}h "
                    f"{(segundos%3600)//60}m")
            time.sleep(segundos)
            universo_nuevo = ciclo_escaneo(trader)
            universo.update(universo_nuevo)

    t_rescan = threading.Thread(target=reescaneo_diario, daemon=True)
    t_rescan.start()

    return trader, universo
