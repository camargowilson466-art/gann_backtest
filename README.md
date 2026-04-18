# Gann Backtest — Bot Gann-Jenkins v5.1

Bot de trading de criptomonedas basado en los **principios geometricos de W.D. Gann** implementados segun el libro "Master Trader" de Constance M. Brown (capitulos Jenkins 2, 8, 9, 11). Opera en **paper trading** sobre **Binance Spot** con un dashboard web en tiempo real.

Genera senales **long-only** cuando el precio se alinea con niveles del Square of Nine y ciclos temporales de Gann.

---

## Estrategia

### Score sigma (5 componentes ponderados)

| Componente | Que mide | Peso |
|------------|----------|------|
| c1 (w1) | Precio en nivel Square of Nine | 0.20 |
| c2 (w2) | Alineacion de ciclo temporal (Squareout, Fibonacci, Circle) | **0.40** |
| c3 (w3) | Angulo Gann 1x1 | 0.20 |
| c4 (w4) | Agotamiento de arco | 0.10 |
| c5 | Confirmacion de volumen | Requisito obligatorio |

**Formula:**
```
sigma(t) = (w1*c1 + w2*c2 + w3*c3 + w4*c4) / (w1*1.5 + w2 + w3 + w4)
```

La senal se activa cuando `sigma(t) >= threshold` AND c1=True AND c5=True. El threshold se adapta al nivel de mercado (-3 a +3), rango 0.50-0.75.

### Nivel de mercado

Clasificacion de -3 a +3 basada en la posicion del precio respecto a mu +/- sigma de 200 barras:

- **+3**: Record alto + 2x volumen (extremo alcista)
- **-3**: Record bajo + 2x volumen (extremo bajista)
- Cada nivel ajusta el threshold de activacion de senales

---

## Arquitectura

```
main.py                  Punto de entrada: arranca bot + dashboard
bot_gann_jenkins.py      Orquestador: escaneo, evaluacion, paper trading
sistema_gann.py          Motor matematico: Square of Nine, ciclos, angulos, arcos
paper_trader.py          Gestion de posiciones virtuales, capital, PnL
gann_scanner.py          Descarga universo Binance (~1,500 pares filtrados)
simulador.py             Motor de backtest sin look-ahead bias
calibrador.py            Optimizador grid search para pesos w1-w4
reporte.py               Tests de hipotesis (H1-H6), curvas de equity
run_backtest.py          Lanzador de backtest BTC 1D
run_backtest_4h.py       Variante backtest en 4H
dashboard/
  server.py              Flask API (8 endpoints)
  templates/index.html   UI con Chart.js v4.4.0
data/
  paper_state.json       Estado de posiciones
  universo.json          Metadata de simbolos escaneados
  bot.log                Logs diarios
```

### Endpoints del dashboard

| Ruta | Metodo | Descripcion |
|------|--------|-------------|
| `/` | GET | Pagina principal |
| `/api/estado` | GET | Estado del bot + metricas |
| `/api/sigma` | GET | Top 20 simbolos por sigma |
| `/api/equity` | GET | Historial de capital |
| `/api/distribucion_sigma` | GET | Histograma de estados |
| `/api/correlaciones` | GET | Alertas de correlacion entre posiciones |
| `/api/proximos_eventos` | GET | Eventos temporales (squareout, ciclos, Fibonacci) |
| `/api/cerrar` | POST | Cerrar posicion manualmente |

---

## Requisitos

- Python 3.7+
- Conexion a internet (datos de Binance)

### Dependencias

No existe `requirements.txt`. Instalar manualmente:

```bash
pip install pandas numpy flask flask-cors ccxt scipy matplotlib tqdm
```

Opcional (usado en scripts de analisis):
```bash
pip install pdfplumber
```

---

## Instalacion y uso

### Paper trading en vivo

```bash
cd C:\Users\camar\gann_backtest

# 1. Instalar dependencias
pip install pandas numpy flask flask-cors ccxt scipy matplotlib tqdm

# 2. Crear directorio de datos
mkdir -p data

# 3. Ejecutar
python main.py
```

El bot:
- Abre el dashboard en `http://localhost:5050`
- Escanea el universo de Binance Spot (pares USDT con volumen > $2M)
- Ejecuta paper trading con $10,000 virtuales
- Ciclo de escaneo: cada 24h (UTC midnight + 15min)
- Actualizacion de precios: cada 5 minutos
- Salir con Ctrl+C

### Backtest

```bash
python run_backtest.py
```

Requiere datos historicos en `C:\Users\camar\datos_gann\`:
- `BTCUSDT_1d_norm.csv` (obligatorio)
- `BTCUSDT_4h_norm.csv` (opcional)
- `ETHUSDT_1d.csv` (opcional, para validacion cruzada)

**Particion de datos:**
- Train: hasta 2021-12-31
- Validacion: 2022
- Test OOS: 2023+

**Flujo del backtest:**
1. Carga datos CSV normalizados
2. Calibra pesos via grid search en datos de train
3. Validacion cruzada temporal (5 folds)
4. Verificacion en periodo de validacion
5. Evaluacion out-of-sample
6. Tests de hipotesis H1-H6 (del libro Jenkins)
7. Validacion cruzada ETH (si disponible)
8. Genera reporte PNG + JSON

**Salida:**
```
resultados_backtest_YYYYMMDD_HHMMSS.json
reporte_backtest_YYYYMMDD_HHMMSS.png
```

---

## Configuracion

### Parametros del sistema Gann

| Parametro | Valor | Descripcion |
|-----------|-------|-------------|
| w1 | 0.20 | Peso componente precio (Square of Nine) |
| w2 | 0.40 | Peso componente tiempo (ciclos) |
| w3 | 0.20 | Peso componente angulo (Gann 1x1) |
| w4 | 0.10 | Peso componente arco |
| eps | 0.02 | Tolerancia zona de nivel Rn |
| N_vref | 25 | Ventana referencia volumen (25 barras = 5 semanas en 1D) |
| N_acum | 1 | Barras minimas de acumulacion |
| k_cool | 3 | Barras de cooldown tras evento extremo |
| k_extreme | 4.0 | Sigmas para detectar evento extremo |
| radio_arco | 90.0 | Radio de arco en barras |
| modo_stop | normal | Modo de stop loss geometrico |

### Paper trading

| Parametro | Valor |
|-----------|-------|
| Capital inicial | $10,000 |
| Tamano por operacion | 1% ($100) |
| Max posiciones simultaneas | 5 |
| Apalancamiento | Ninguno (spot) |

### Filtros del escaner

| Filtro | Valor |
|--------|-------|
| Volumen minimo diario | $2,000,000 USD |
| Precio minimo | $0.10 |
| Workers paralelos | 8 |
| Excluye | Stablecoins, tokens apalancados (3L/3S/BULL/BEAR) |

---

## Gestion de riesgo

### Stop loss geometrico (Jenkins Cap. 8)

| Modo | Formula | Distancia tipica |
|------|---------|-----------------|
| Normal | `(sqrt(P) - 1)^2` | 1-2% |
| Fuerte | `(sqrt(P) - sqrt(sqrt(P)))^2` | 8-15% |

### Controles adicionales

- **Pivote dinamico**: resetea soporte tras movimiento extremo (4 sigma)
- **Cooldown**: 3 barras de pausa post-evento extremo
- **Position sizing**: 1% fijo previene perdidas catastroficas
- **Max 5 posiciones**: limita exposicion total

---

## Performance (backtest OOS 2022+)

| Metrica | Valor |
|---------|-------|
| Win Rate | 22.2% (6/27) |
| Risk/Reward | 9.02x |
| Sharpe | 3.61 |
| E_norm | 0.44 |
| Max Drawdown | -20.6% |

Win rate bajo compensado por un ratio riesgo/recompensa muy alto: pocas operaciones ganadoras pero de gran magnitud.

### Tests de hipotesis (del libro)

| Test | Hipotesis |
|------|-----------|
| H1 | E_norm > 0 (edge estadistico) |
| H2 | Ratio duracion bear market crypto/equities ~ 0.36 |
| H3 | Alpha post-acumulacion proporcional (1.5-3.0x) |
| H4/H5 | Efectividad R_k y squareout |
| H6 | Jerarquia w2 > w1 en parametros optimos |

---

## Componentes del Square of Nine

### Niveles de precio (c1)

```
R_k = (sqrt(P0) + k/4)^2
```

Niveles cardinales (k par) reciben peso 1.5, diagonales peso 1.0.

### Ciclos temporales (c2)

- **Squareout**: `k * sqrt(P0)` barras desde pivote
- **Fibonacci**: 89, 144, 233, 377 barras
- **Circle**: 90, 180, 270, 360 grados (barras)

### Angulo Gann (c3)

```
Precio > P0 + alpha * (t - T0)    # para long
```

Alpha calibrado segun rango de precio del activo.

### Arco (c4)

```
P <= P0 + sqrt(r^2 - (t - T0)^2)
```

Radio fijo de 90 barras (validado; dinamico fue testado y rechazado).

---

## Scripts adicionales

| Script | Proposito |
|--------|-----------|
| `run_backtest_4h.py` | Backtest en timeframe 4H |
| `run_btc_2020_2022.py` | Backtest BTC periodo 2020-2022 |
| `run_btc_2023.py` | Backtest BTC 2023 |
| `run_btc_full_oos.py` | Backtest BTC full out-of-sample |
| `run_sol_xrp.py` | Backtest SOL y XRP |
| `test_gann_vs_random.py` | Comparacion Gann vs senales aleatorias |
| `calibrador.py` | Grid search exhaustivo de parametros |
| `analisis_concentracion.py` | Analisis de concentracion de senales |
| `generar_sintetico.py` | Generador de datos sinteticos para testing |
