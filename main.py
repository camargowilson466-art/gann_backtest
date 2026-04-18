"""
main.py — Inicia el bot Gann-Jenkins completo.

Uso:
  cd C:\\Users\\camar\\gann_backtest
  python main.py

Dashboard: http://localhost:5050
"""

import sys
sys.path.insert(0, '.')

from bot_gann_jenkins import iniciar, ESTADO_GLOBAL
from dashboard.server import iniciar_dashboard

if __name__ == '__main__':
    print("=" * 55)
    print("  BOT GANN-JENKINS v5.1 -- PAPER TRADING")
    print("=" * 55)

    # Iniciar dashboard ANTES del bot (para ver el arranque)
    iniciar_dashboard(ESTADO_GLOBAL, trader=None)

    # Iniciar bot
    trader, universo = iniciar()

    # Inyectar trader al dashboard
    import dashboard.server as srv
    srv._trader = trader

    print("\nBot activo. Dashboard: http://localhost:5050")
    print("Presiona Ctrl+C para detener.\n")

    try:
        import time
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\nBot detenido.")
