"""
paper_trader.py — Motor de paper trading para Gann-Jenkins.
Gestiona posiciones virtuales con capital ficticio.
"""

import json
import uuid
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import numpy as np

CAPITAL_INICIAL    = 10_000.0
PCT_POR_OPERACION  = 0.01
MAX_POSICIONES     = 5
ARCHIVO_ESTADO     = Path('./data/paper_state.json')


@dataclass
class Posicion:
    id:              str
    simbolo:         str
    precio_entrada:  float
    stop_precio:     float
    capital_asignado: float
    fecha_entrada:   str
    sigma_entrada:   float
    componentes:     dict
    nivel_mercado:   int
    precio_actual:   float = 0.0
    pnl_pct:         float = 0.0
    pnl_usd:         float = 0.0
    estado:          str   = 'ABIERTA'
    causa_cierre:    str   = ''
    fecha_cierre:    str   = ''
    precio_cierre:   float = 0.0


class PaperTrader:
    def __init__(self):
        self.capital_actual  = CAPITAL_INICIAL
        self.capital_inicial = CAPITAL_INICIAL
        self.posiciones:  Dict[str, Posicion] = {}
        self.historial:   List[Posicion]      = []
        self._cargar_estado()

    @property
    def posiciones_abiertas(self) -> List[Posicion]:
        return [p for p in self.posiciones.values()
                if p.estado == 'ABIERTA']

    @property
    def n_abiertas(self) -> int:
        return len(self.posiciones_abiertas)

    @property
    def puede_entrar(self) -> bool:
        return (self.n_abiertas < MAX_POSICIONES
                and self.capital_actual > 0)

    @property
    def pnl_total_pct(self) -> float:
        return (self.capital_actual - self.capital_inicial) \
               / self.capital_inicial * 100

    @property
    def pnl_abierto_usd(self) -> float:
        return sum(p.pnl_usd for p in self.posiciones_abiertas)

    @property
    def e_norm(self) -> float:
        pnls = [p.pnl_pct for p in self.historial]
        if len(pnls) < 3:
            return 0.0
        gans = [p for p in pnls if p > 0]
        pers = [abs(p) for p in pnls if p < 0]
        if not gans or not pers:
            return 0.5 if gans else -0.5
        WR  = len(gans) / len(pnls)
        RR  = float(np.mean(gans)) / float(np.mean(pers))
        num = WR * RR - (1 - WR)
        den = WR * RR + (1 - WR)
        return float(num / den) if den > 0 else 0.0

    @property
    def max_drawdown(self) -> float:
        if not self.historial:
            return 0.0
        capital = self.capital_inicial
        pico    = capital
        mdd     = 0.0
        for p in self.historial:
            capital += p.pnl_usd
            pico     = max(pico, capital)
            dd       = (pico - capital) / pico if pico > 0 else 0
            mdd      = max(mdd, dd)
        return -mdd

    def abrir_posicion(self, simbolo, precio, stop, sigma,
                        componentes, nivel_mercado) -> Optional[str]:
        if not self.puede_entrar:
            return None
        if any(p.simbolo == simbolo
               for p in self.posiciones_abiertas):
            return None
        # Validaciones de seguridad
        if stop is None or stop <= 0 or stop >= precio:
            return None
        if (precio - stop) / precio < 0.005:
            return None

        capital_op = self.capital_actual * PCT_POR_OPERACION
        pos_id = str(uuid.uuid4())[:8].upper()

        pos = Posicion(
            id=pos_id, simbolo=simbolo,
            precio_entrada=precio, stop_precio=stop,
            capital_asignado=capital_op,
            fecha_entrada=datetime.now(timezone.utc).isoformat(),
            sigma_entrada=sigma, componentes=componentes,
            nivel_mercado=nivel_mercado, precio_actual=precio,
        )
        self.posiciones[pos_id] = pos
        self.capital_actual -= capital_op
        self._guardar_estado()
        return pos_id

    def actualizar_precio(self, simbolo, precio_actual):
        for pos in self.posiciones_abiertas:
            if pos.simbolo != simbolo:
                continue
            pos.precio_actual = precio_actual
            pos.pnl_pct = (precio_actual - pos.precio_entrada) \
                          / pos.precio_entrada
            pos.pnl_usd = pos.capital_asignado * pos.pnl_pct
            if precio_actual <= pos.stop_precio:
                self.cerrar_posicion(pos.id, precio_actual, 'STOP_JENKINS')

    def cerrar_posicion(self, pos_id, precio_cierre, causa='MANUAL'):
        pos = self.posiciones.get(pos_id)
        if pos is None or pos.estado != 'ABIERTA':
            return
        pos.estado = 'CERRADA'
        pos.causa_cierre = causa
        pos.fecha_cierre = datetime.now(timezone.utc).isoformat()
        pos.precio_cierre = precio_cierre
        pos.pnl_pct = (precio_cierre - pos.precio_entrada) \
                      / pos.precio_entrada
        pos.pnl_usd = pos.capital_asignado * pos.pnl_pct
        self.capital_actual += pos.capital_asignado + pos.pnl_usd
        self.historial.append(pos)
        del self.posiciones[pos_id]
        self._guardar_estado()

    def to_dict(self) -> dict:
        return {
            'capital_inicial':  self.capital_inicial,
            'capital_actual':   round(self.capital_actual, 2),
            'pnl_total_pct':    round(self.pnl_total_pct, 2),
            'pnl_abierto_usd':  round(self.pnl_abierto_usd, 2),
            'n_abiertas':       self.n_abiertas,
            'max_posiciones':   MAX_POSICIONES,
            'e_norm':           round(self.e_norm, 4),
            'max_drawdown':     round(self.max_drawdown, 4),
            'n_cerradas':       len(self.historial),
            'posiciones': [
                {
                    'id': p.id, 'simbolo': p.simbolo,
                    'entrada': round(p.precio_entrada, 4),
                    'stop': round(p.stop_precio, 4),
                    'actual': round(p.precio_actual, 4),
                    'pnl_pct': round(p.pnl_pct * 100, 2),
                    'pnl_usd': round(p.pnl_usd, 2),
                    'sigma': round(p.sigma_entrada, 3),
                    'nivel': p.nivel_mercado,
                    'fecha': p.fecha_entrada[:10],
                }
                for p in self.posiciones_abiertas
            ],
            'historial_reciente': [
                {
                    'id': p.id, 'simbolo': p.simbolo,
                    'pnl_pct': round(p.pnl_pct * 100, 2),
                    'pnl_usd': round(p.pnl_usd, 2),
                    'causa': p.causa_cierre,
                    'fecha': p.fecha_cierre[:10] if p.fecha_cierre else '',
                }
                for p in reversed(self.historial[-20:])
            ],
        }

    def _guardar_estado(self):
        ARCHIVO_ESTADO.parent.mkdir(exist_ok=True)
        estado = {
            'capital_actual': self.capital_actual,
            'posiciones': {k: asdict(v) for k, v in self.posiciones.items()},
            'historial': [asdict(p) for p in self.historial],
        }
        with open(ARCHIVO_ESTADO, 'w') as f:
            json.dump(estado, f, indent=2, default=str)

    def _cargar_estado(self):
        if not ARCHIVO_ESTADO.exists():
            return
        try:
            with open(ARCHIVO_ESTADO) as f:
                estado = json.load(f)
            self.capital_actual = estado.get('capital_actual', CAPITAL_INICIAL)
            for k, v in estado.get('posiciones', {}).items():
                self.posiciones[k] = Posicion(**v)
            self.historial = [Posicion(**p) for p in estado.get('historial', [])]
        except Exception as e:
            print(f"WARN Error cargando estado: {e}")
