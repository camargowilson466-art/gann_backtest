"""
gann_scanner.py — Escaner de universo Binance para Gann-Jenkins.
Descarga 400 barras diarias (1D) por simbolo, filtra volumen,
detecta pivote P0.
"""

import sys
import time
import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import ccxt

logger = logging.getLogger('gann_scanner')

VOLUMEN_MIN_USD    = 2_000_000
BARRAS_HISTORICO   = 400
BARRAS_MIN_SISTEMA = 100
PRECIO_MIN         = 0.10
MAX_WORKERS        = 8
STABLECOINS = {'USDC','BUSD','DAI','TUSD','USDP','FDUSD',
               'USDD','SUSD','GUSD','FRAX','MIM','LUSD'}
LEVERAGED_SUFIJOS  = ['UP','DOWN','BULL','BEAR','3L','3S']

exchange = ccxt.binance({
    'enableRateLimit': True,
    'options': {'defaultType': 'spot'},
})


def obtener_universo() -> List[str]:
    logger.info("Obteniendo universo de Binance spot...")
    try:
        markets = exchange.load_markets()
        simbolos = []
        for sym, info in markets.items():
            if (info.get('quote') == 'USDT'
                    and info.get('spot', False)
                    and info.get('active', False)):
                base = info.get('base', '')
                if base in STABLECOINS:
                    continue
                if any(base.endswith(suf) for suf in LEVERAGED_SUFIJOS):
                    continue
                simbolos.append(sym)
        logger.info(f"Universo Binance spot: {len(simbolos)} simbolos")
        return simbolos
    except Exception as e:
        logger.error(f"Error obteniendo universo: {e}")
        return []


def descargar_ohlcv(simbolo: str,
                    n_barras: int = BARRAS_HISTORICO
                    ) -> Optional[pd.DataFrame]:
    try:
        ohlcv = exchange.fetch_ohlcv(simbolo, '1d', limit=n_barras)
        if not ohlcv or len(ohlcv) < 50:
            return None
        df = pd.DataFrame(ohlcv,
                           columns=['timestamp','open','high',
                                    'low','close','volume'])
        df['timestamp'] = pd.to_datetime(
            df['timestamp'], unit='ms', utc=True)
        for c in ['open','high','low','close','volume']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df = (df.dropna()
               .drop_duplicates('timestamp')
               .sort_values('timestamp')
               .reset_index(drop=True))
        return df if len(df) >= 50 else None
    except Exception:
        return None


def es_stablecoin_por_precio(df: pd.DataFrame) -> bool:
    """Excluye tokens cuyo precio medio ~$1 con baja volatilidad."""
    if len(df) < 20:
        return False
    ultimos = df['close'].tail(20)
    media = float(ultimos.mean())
    std_pct = float(ultimos.std() / media) if media > 0 else 0
    return 0.95 <= media <= 1.05 and std_pct < 0.01


def filtrar_por_volumen(df: pd.DataFrame,
                         volumen_min: float = VOLUMEN_MIN_USD
                         ) -> bool:
    if len(df) < 20:
        return False
    vol_usd = (df['close'].tail(20) * df['volume'].tail(20)).mean()
    return float(vol_usd) >= volumen_min


def detectar_pivote_p0(df: pd.DataFrame,
                        ventana_min: int = 90,
                        ventana_max: int = 365
                        ) -> Tuple[float, int]:
    n = len(df)
    if n < ventana_min:
        idx_min = int(df['low'].idxmin())
        return float(df['low'].iloc[idx_min]), idx_min

    inicio = max(0, n - ventana_max)
    fin    = max(0, n - 5)

    df_ventana = df.iloc[inicio:fin]
    if len(df_ventana) < 10:
        idx_min = int(df['low'].idxmin())
        return float(df['low'].iloc[idx_min]), idx_min

    idx_min_rel = int(df_ventana['low'].idxmin())
    P0          = float(df['low'].iloc[idx_min_rel])
    T0          = idx_min_rel

    t_verificar = min(T0 + 30, n - 1)
    if t_verificar > T0:
        min_posterior = float(df['low'].iloc[T0:t_verificar].min())
        if min_posterior < P0 * 0.98:
            idx_nuevo = int(df['low'].iloc[T0:t_verificar].idxmin())
            P0 = float(df['low'].iloc[idx_nuevo])
            T0 = idx_nuevo

    return P0, T0


def escanear_universo(progreso_callback=None) -> Dict:
    logger.info("Iniciando escaneo del universo Binance...")
    inicio = time.time()

    simbolos = obtener_universo()
    if not simbolos:
        logger.error("No se obtuvieron simbolos")
        return {}

    logger.info(f"Universo: {len(simbolos)} simbolos")
    resultados = {}
    procesados = 0
    aceptados  = 0

    def procesar(simbolo):
        df = descargar_ohlcv(simbolo)
        if df is None:
            return simbolo, None
        # Precio minimo para estabilidad geometrica
        if float(df['close'].iloc[-1]) < PRECIO_MIN:
            return simbolo, None
        if es_stablecoin_por_precio(df):
            return simbolo, None
        if not filtrar_por_volumen(df):
            return simbolo, None
        if len(df) < BARRAS_MIN_SISTEMA:
            return simbolo, None
        P0, T0 = detectar_pivote_p0(df)
        # Rechazar si pivote invalido o demasiado bajo
        if P0 is None or P0 < PRECIO_MIN:
            return simbolo, None
        # Rechazar si P0 >= precio actual
        if P0 >= float(df['close'].iloc[-1]):
            return simbolo, None
        # Rechazar pivote demasiado reciente (< 20 barras)
        if (len(df) - 1 - T0) < 20:
            return simbolo, None
        vol_usd = float(
            (df['close'].tail(20) * df['volume'].tail(20)).mean()
        )
        return simbolo, {
            'df': df,
            'P0': P0,
            'T0': T0,
            'volumen_usd': round(vol_usd, 0),
            'ultimo_precio': float(df['close'].iloc[-1]),
            'timestamp_scan': datetime.now(timezone.utc).isoformat(),
        }

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futuros = {
            executor.submit(procesar, s): s for s in simbolos
        }
        for futuro in as_completed(futuros):
            simbolo, datos = futuro.result()
            procesados += 1
            if datos is not None:
                sym_clean = simbolo.replace('/', '')
                resultados[sym_clean] = datos
                aceptados += 1
            if progreso_callback:
                progreso_callback(procesados, len(simbolos), aceptados)

    duracion = time.time() - inicio
    logger.info(f"Escaneo completo: {aceptados}/{procesados} "
                f"simbolos aceptados en {duracion:.1f}s")
    return resultados


def guardar_universo(resultados: Dict,
                      archivo: Path = Path('./data/universo.json')):
    archivo.parent.mkdir(exist_ok=True)
    meta = {}
    for sym, datos in resultados.items():
        meta[sym] = {
            'P0':            datos['P0'],
            'T0':            datos['T0'],
            'volumen_usd':   datos['volumen_usd'],
            'ultimo_precio': datos['ultimo_precio'],
            'n_barras':      len(datos['df']),
            'timestamp_scan': datos['timestamp_scan'],
        }
    with open(archivo, 'w') as f:
        json.dump(meta, f, indent=2, default=str)
    logger.info(f"Universo guardado: {archivo} ({len(meta)} simbolos)")


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s'
    )
    def progreso(actual, total, aceptados):
        pct = actual / total * 100
        print(f"\r  [{actual:3d}/{total}] {pct:.0f}% -- "
              f"aceptados: {aceptados}", end='', flush=True)

    resultado = escanear_universo(progreso_callback=progreso)
    print()
    guardar_universo(resultado)
    print(f"\nTotal: {len(resultado)} simbolos listos para Gann-Jenkins")
