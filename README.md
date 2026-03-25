# StockSense — ML Stock Predictor

A full-stack stock analysis app with real market data and ML price forecasting.
Built with Flask + Chart.js. No paid APIs required — all data is free from Yahoo Finance (~15-min delayed).

---

## Features

- **Company search** — search by name or ticker with autocomplete
- **Live price cards** — auto-refresh every 60 seconds during market hours
- **Intraday chart** — 5-minute bars for today's trading session
- **Technical indicators** — SMA, RSI, MACD, Bollinger Bands
- **ML forecasting** — 14-day price predictions with confidence intervals
- **Three models** — LSTM, XGBoost, Linear Regression

---

## Project Structure

```
stockml/
├── app.py                  # Flask entry point, serves frontend
├── requirements.txt        # Python dependencies
├── frontend/
│   └── index.html          # Single-file frontend (Chart.js)
├── routes/
│   ├── stock.py            # /api/stock/* endpoints
│   └── predict.py          # /api/predict/* endpoints
└── services/
    ├── data_service.py     # yfinance fetching + pandas-ta indicators
    └── model_service.py    # LSTM / XGBoost / Linear Regression
```

---

## Setup

### 1. Create a virtual environment
```bash
cd stockml
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> **Apple Silicon (M1/M2/M3):** Replace `tensorflow` with `tensorflow-macos` in requirements.txt before installing.
> TensorFlow can take a few minutes to install.

### 3. Run
```bash
python app.py
```

Open **http://localhost:5001** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| GET | `/api/stock/<ticker>?period=90` | Daily OHLCV + technical indicators |
| GET | `/api/stock/<ticker>/live` | Current price, day high/low (fast, no history) |
| GET | `/api/stock/<ticker>/intraday` | 5-minute bars for last 2 trading days |
| GET | `/api/stock/company-search?q=...` | Search companies/ETFs/crypto by name |
| GET | `/api/predict/<ticker>?model=lstm&days=14` | ML price forecast |

### Predict parameters
| Param | Default | Options | Description |
|-------|---------|---------|-------------|
| model | lstm | `lstm`, `xgboost`, `linear` | ML model to use |
| days | 14 | 7–30 | How many days to forecast |

---

## Models

### LSTM (Long Short-Term Memory)
- Recurrent neural network with memory cells that learn which past patterns to keep
- Uses a 30-day sliding window as input
- **Slowest (~30–60s first run)**

### XGBoost (Gradient Boosted Trees)
- Sequential decision trees, each correcting the previous one's errors
- Uses lag features (price 1–20 days ago) + rolling stats for temporal context
- **Fast (~2–5s)**

### Linear Regression (Baseline)
- Weighted sum of features + lag prices
- Fast and interpretable — if LSTM can't beat this, it's not learning
- **Fastest (<1s)**

---

## Supported Tickers

Any valid Yahoo Finance symbol:
- US stocks: `AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`, `TSLA`
- Canadian stocks: `SHOP.TO`, `RY.TO`, `TD.TO`
- Crypto: `BTC-USD`, `ETH-USD`, `SOL-USD`
- ETFs: `SPY`, `QQQ`, `VTI`
- Indices: `^GSPC` (S&P 500), `^IXIC` (NASDAQ)

---

## Notes

- **Not financial advice.** This is for educational/learning purposes only.
- Prediction accuracy degrades beyond 5–7 days — treat longer forecasts as directional only.
- LSTM trains fresh on each request. For faster repeat predictions, add model caching (pickle/Redis).
- All market data is from Yahoo Finance with ~15-minute delay during market hours.
