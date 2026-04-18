"""
dashboard/server.py — Servidor Flask con API para el dashboard.
Incluye: equity history, proximos eventos, correlaciones, metricas sesion.
"""

import sys
import threading
import json
from datetime import datetime, timezone
sys.path.insert(0, '..')

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

HISTORIAL_CAPITAL = [{
    'timestamp': datetime.now(timezone.utc).strftime('%H:%M'),
    'capital': 10000.0,
    'pl_pct': 0.0,
}]
METRICAS_SESION = {
    'hora_inicio': datetime.now(timezone.utc).isoformat(),
    'n_reescaneos': 0,
    'rechazos': {
        'stablecoin': 0, 'bajo_umbral': 0,
        'sin_capital': 0, 'ya_en_posicion': 0,
    },
    'total_evaluados': 0,
}


def _limpiar(obj):
    """Convierte tipos numpy a Python nativo recursivamente."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _limpiar(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_limpiar(i) for i in obj]
    return obj


app = Flask(__name__,
            static_folder='static',
            template_folder='templates')
CORS(app)

_estado_global = None
_trader = None
_universo = None


def iniciar_dashboard(estado_global, trader,
                       host='0.0.0.0', port=5050):
    global _estado_global, _trader
    _estado_global = estado_global
    _trader = trader

    def run():
        app.run(host=host, port=port, debug=False, use_reloader=False)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    print(f"\n  Dashboard: http://localhost:{port}\n")


def actualizar_equity():
    """Llamar cada vez que se actualiza el estado del bot."""
    if _estado_global is None:
        return
    paper = _estado_global.get('paper', {})
    capital_libre = paper.get('capital_actual', 10000)
    pnl_abierto = paper.get('pnl_abierto_usd', 0)
    # Capital total = libre + asignado a posiciones + P&L no realizado
    n_abiertas = paper.get('n_abiertas', 0)
    capital_asignado = n_abiertas * (10000 * 0.01)  # 1% por posicion
    capital_total = capital_libre + capital_asignado + pnl_abierto
    HISTORIAL_CAPITAL.append({
        'timestamp': datetime.now(timezone.utc).strftime('%H:%M'),
        'capital': round(capital_total, 2),
        'capital_libre': round(capital_libre, 2),
        'pl_pct': round((capital_total / 10000 - 1) * 100, 2),
    })
    if len(HISTORIAL_CAPITAL) > 200:
        HISTORIAL_CAPITAL.pop(0)


@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')


@app.route('/api/estado')
def api_estado():
    if _estado_global is None:
        return jsonify({'error': 'Bot no iniciado'}), 503
    try:
        estado = dict(_estado_global)
        estado['metricas_sesion'] = METRICAS_SESION
        return jsonify(_limpiar(estado))
    except Exception as e:
        return jsonify({'error': str(e), 'estado': 'ERROR'}), 500


@app.route('/api/sigma')
def api_sigma():
    if _estado_global is None:
        return jsonify({}), 503
    try:
        sigma_data = _estado_global.get('sigma_por_simbolo', {})
        # Ordenar por sigma absoluta desc, tiebreaker por n_componentes
        def sort_key(item):
            d = item[1]
            n_comp = sum(1 for k in ['c1','c2','c3','c4','c5_vol'] if d.get(k))
            return (d.get('sigma', 0), n_comp)
        top = sorted(sigma_data.items(), key=sort_key, reverse=True)[:20]
        return jsonify(_limpiar(dict(top)))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/equity')
def api_equity():
    return jsonify({'historial': HISTORIAL_CAPITAL})


@app.route('/api/distribucion_sigma')
def api_distribucion_sigma():
    """Histograma de sigma del universo usando umbral real por simbolo."""
    if _estado_global is None:
        return jsonify({}), 503
    sigma_data = _estado_global.get('sigma_por_simbolo', {})
    buckets = {'inactivos': 0, 'observando': 0,
               'candidatos': 0, 'senal': 0}
    for sym, datos in sigma_data.items():
        s = datos.get('sigma', 0)
        u = datos.get('umbral', 0.5)
        # Clasificar por proximidad al umbral REAL del simbolo
        if s >= u and datos.get('c5_vol', False):
            buckets['senal'] += 1
        elif s >= u - 0.10:
            buckets['candidatos'] += 1
        elif s >= u - 0.20:
            buckets['observando'] += 1
        else:
            buckets['inactivos'] += 1
    return jsonify(buckets)


@app.route('/api/correlaciones')
def api_correlaciones():
    """Correlacion entre posiciones abiertas."""
    if _trader is None or _universo is None:
        return jsonify({'alertas': []})
    abiertas = _trader.posiciones_abiertas
    if len(abiertas) < 2:
        return jsonify({'alertas': []})

    alertas = []
    for i in range(len(abiertas)):
        for j in range(i + 1, len(abiertas)):
            s1 = abiertas[i].simbolo
            s2 = abiertas[j].simbolo
            d1 = _universo.get(s1, {}).get('df')
            d2 = _universo.get(s2, {}).get('df')
            if d1 is None or d2 is None:
                continue
            n = min(30, len(d1), len(d2))
            if n < 10:
                continue
            c1 = d1['close'].tail(n).values
            c2 = d2['close'].tail(n).values
            corr = float(np.corrcoef(c1, c2)[0, 1])
            if corr > 0.85:
                alertas.append({
                    'par': f"{s1} / {s2}",
                    'correlacion': round(corr, 3),
                })
    return jsonify({'alertas': alertas})


@app.route('/api/proximos_eventos')
def api_proximos_eventos():
    """Proximos eventos temporales para top simbolos."""
    if _estado_global is None:
        return jsonify([])
    try:
        import math
        from datetime import timedelta
        sigma_data = _estado_global.get('sigma_por_simbolo', {})
        FIBONACCI = [3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]

        # Top 10 por sigma
        top = sorted(sigma_data.items(),
                      key=lambda x: x[1].get('sigma', 0),
                      reverse=True)[:10]

        eventos = []
        for sym, datos in top:
            P0 = datos.get('P0', 0)
            T0 = datos.get('T0', 0)
            dt = datos.get('dt', 0)
            if P0 < 0.10 or dt < 20:
                continue

            base_sq = int(math.sqrt(P0))

            # Proximo squareout
            prox_sq = None
            for n in range(1, 20):
                tau = n * base_sq
                if tau > dt + 1:
                    prox_sq = {'nombre': f'tau{n}', 'barra': tau,
                               'faltan': tau - dt}
                    break

            # Proximo ciclo
            prox_ciclo = None
            for c in [90, 180, 270, 360, 450, 540, 630, 720]:
                if c > dt + 1:
                    prox_ciclo = {'nombre': f'C{c}', 'barra': c,
                                  'faltan': c - dt}
                    break

            # Proximo fibonacci
            prox_fib = None
            for f in FIBONACCI:
                if f > dt + 1:
                    prox_fib = {'nombre': f'F{f}', 'barra': f,
                                'faltan': f - dt}
                    break

            # Mas cercano
            candidatos = [e for e in [prox_sq, prox_ciclo, prox_fib] if e]
            if not candidatos:
                continue
            proximo = min(candidatos, key=lambda e: e['faltan'])
            fecha_est = (datetime.now(timezone.utc) +
                         timedelta(days=proximo['faltan'])).strftime('%Y-%m-%d')
            proximo['fecha_est'] = fecha_est

            # Sigma proyectada con c2
            w1e = 0.30 if datos.get('c1_cardinal') else (0.20 if datos.get('c1') else 0)
            sigma_c2 = (w1e + 0.40 +
                        0.20 * float(datos.get('c3', False)) +
                        0.10 * float(datos.get('c4', False))) / 1.0
            umbral = datos.get('umbral', 0.65)

            eventos.append({
                'simbolo': sym,
                'sigma_actual': datos.get('sigma', 0),
                'umbral': umbral,
                'proximo_evento': proximo,
                'sigma_con_c2': round(sigma_c2, 4),
                'sera_senal': sigma_c2 >= umbral,
            })

        eventos.sort(key=lambda x: x['proximo_evento']['faltan'])
        return jsonify(_limpiar(eventos))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/cerrar', methods=['POST'])
def api_cerrar():
    if _trader is None:
        return jsonify({'error': 'Trader no disponible'}), 503
    data = request.get_json()
    pos_id = data.get('pos_id')
    precio = data.get('precio', 0)
    if not pos_id:
        return jsonify({'error': 'pos_id requerido'}), 400
    _trader.cerrar_posicion(pos_id, precio, 'MANUAL_DASHBOARD')
    return jsonify({'ok': True})
