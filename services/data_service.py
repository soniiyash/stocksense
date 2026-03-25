"""
data_service.py
Fetches stock data from Yahoo Finance (free, ~15-min delayed during market hours)
and computes technical indicators using pandas-ta.
"""

import yfinance as yf
import pandas as pd
import pandas_ta as ta
from datetime import datetime, timedelta


# ── VALIDATION ────────────────────────────────────────────────────

def validate_ticker(ticker: str) -> tuple[bool, str | None]:
    """
    Quick check — does this ticker exist on Yahoo Finance?
    Uses fast_info (no full history download) to keep it snappy.
    Returns (True, None) if valid, (False, error_message) if not.
    """
    try:
        info = yf.Ticker(ticker).fast_info
        if info.last_price is None:
            return False, f"Ticker '{ticker}' not found or has no price data"
        return True, None
    except Exception as e:
        return False, str(e)


# ── DAILY HISTORY ─────────────────────────────────────────────────

def get_stock_data(ticker: str, period: int = 90) -> tuple[list | None, dict | None]:
    """
    Fetch daily OHLCV data and compute technical indicators for the given ticker.

    Args:
        ticker: stock symbol, e.g. "AAPL"
        period: number of calendar days of history to return (60–365)

    Returns:
        records — list of dicts, one per trading day, for the JSON response
        meta    — dict of current price metadata (live price, day high/low, etc.)
    """
    try:
        end = datetime.today()
        # Fetch extra history so indicators have enough warmup data
        # (SMA50 needs 50 days before the requested period starts)
        start = end - timedelta(days=period + 100)

        t = yf.Ticker(ticker)
        df = t.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))

        if df.empty:
            return None, None

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index)
        df.index = df.index.tz_localize(None)  # strip timezone for clean JSON dates

        # ── TECHNICAL INDICATORS ──────────────────────────────────────────────
        # These are the indicators actually displayed in the frontend charts.

        # Trend — shown on Price chart as dashed reference lines
        df["sma20"] = ta.sma(df["Close"], length=20)
        df["sma50"] = ta.sma(df["Close"], length=50)

        # Momentum — shown on the RSI chart (Market Signals tab)
        df["rsi"] = ta.rsi(df["Close"], length=14)

        # Trend strength — shown on the MACD chart (Market Signals tab)
        macd_df = ta.macd(df["Close"], fast=12, slow=26, signal=9)
        if macd_df is not None:
            df["macd"]        = macd_df.iloc[:, 0]  # MACD line
            df["macd_signal"] = macd_df.iloc[:, 2]  # Signal line
            df["macd_hist"]   = macd_df.iloc[:, 1]  # Histogram bars

        # Volatility — shown on the Bollinger Bands chart (Trading Activity tab)
        bb = ta.bbands(df["Close"], length=20)
        if bb is not None:
            df["bb_upper"] = bb.iloc[:, 0]
            df["bb_lower"] = bb.iloc[:, 2]
            # bb_mid is the same as sma20, so we skip it

        # ── TRIM TO REQUESTED PERIOD ──────────────────────────────────────────
        cutoff = end - timedelta(days=period)
        df = df[df.index >= cutoff]

        # Round floats, replace NaN with None (JSON-safe)
        df = df.round(4)
        df = df.where(pd.notnull(df), None)

        # ── BUILD RESPONSE ────────────────────────────────────────────────────
        records = []
        for date, row in df.iterrows():
            records.append({
                "date":        date.strftime("%Y-%m-%d"),
                "open":        row["Open"],
                "high":        row["High"],
                "low":         row["Low"],
                "close":       row["Close"],
                "volume":      int(row["Volume"]) if row["Volume"] else 0,
                "sma20":       row.get("sma20"),
                "sma50":       row.get("sma50"),
                "rsi":         row.get("rsi"),
                "macd":        row.get("macd"),
                "macd_signal": row.get("macd_signal"),
                "macd_hist":   row.get("macd_hist"),
                "bb_upper":    row.get("bb_upper"),
                "bb_lower":    row.get("bb_lower"),
            })

        # ── METADATA (live price fields from fast_info) ───────────────────────
        # fast_info gives the current/delayed price without a full history call.
        info = t.fast_info
        def _f(val): return round(float(val), 2) if val else None

        meta = {
            "ticker":         ticker,
            "last_price":     _f(info.last_price),                                           # ~15-min delayed price
            "previous_close": _f(info.previous_close) if hasattr(info, "previous_close") else None,
            "day_high":       _f(info.day_high)        if hasattr(info, "day_high")        else None,
            "day_low":        _f(info.day_low)         if hasattr(info, "day_low")         else None,
            "market_cap":     info.market_cap          if hasattr(info, "market_cap")       else None,
            "currency":       info.currency            if hasattr(info, "currency")         else "USD",
            "exchange":       info.exchange            if hasattr(info, "exchange")         else None,
            "52w_high":       _f(info.year_high)       if hasattr(info, "year_high")        else None,
            "52w_low":        _f(info.year_low)        if hasattr(info, "year_low")         else None,
        }

        return records, meta

    except Exception as e:
        print(f"[data_service] Error fetching {ticker}: {e}")
        return None, None


# ── INTRADAY (5-MIN BARS) ─────────────────────────────────────────

def get_intraday_data(ticker: str) -> list | None:
    """
    Fetch 5-minute OHLCV bars for the last 2 trading days.
    Used to render the "Today" intraday chart on the frontend.
    ~15-min delayed during market hours. Free from Yahoo Finance.
    """
    try:
        t = yf.Ticker(ticker)
        df = t.history(period="2d", interval="5m")
        if df.empty:
            return None

        # Convert to Eastern Time so timestamps match US market hours
        df.index = df.index.tz_convert("America/New_York")

        records = []
        for dt, row in df.iterrows():
            records.append({
                "datetime": dt.strftime("%m-%d %H:%M"),
                "open":     round(float(row["Open"]),  2),
                "high":     round(float(row["High"]),  2),
                "low":      round(float(row["Low"]),   2),
                "close":    round(float(row["Close"]), 2),
                "volume":   int(row["Volume"]) if row["Volume"] else 0,
            })
        return records
    except Exception as e:
        print(f"[data_service] Error fetching intraday {ticker}: {e}")
        return None


# ── LIVE PRICE (FAST POLL) ────────────────────────────────────────

def get_live_price(ticker: str) -> dict | None:
    """
    Lightweight fetch — only fast_info, no history download.
    Called every 60 seconds by the frontend to keep price cards fresh.
    Returns current price, previous close, and today's high/low.
    """
    try:
        info = yf.Ticker(ticker).fast_info
        def _f(v): return round(float(v), 2) if v else None
        return {
            "price":          _f(info.last_price),
            "previous_close": _f(info.previous_close) if hasattr(info, "previous_close") else None,
            "day_high":       _f(info.day_high)        if hasattr(info, "day_high")        else None,
            "day_low":        _f(info.day_low)         if hasattr(info, "day_low")         else None,
        }
    except Exception as e:
        print(f"[data_service] Error fetching live price {ticker}: {e}")
        return None
