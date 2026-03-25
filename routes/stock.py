"""
Stock data routes — /api/stock/*

Endpoints:
  GET /api/stock/<ticker>?period=90     — full OHLCV history + indicators
  GET /api/stock/<ticker>/live          — current price, day high/low (fast)
  GET /api/stock/<ticker>/intraday      — 5-min bars for last 2 trading days
  GET /api/stock/company-search?q=...   — search companies by name or ticker
"""

from flask import Blueprint, jsonify, request
from services.data_service import get_stock_data, validate_ticker, get_intraday_data, get_live_price

stock_bp = Blueprint("stock", __name__)


@stock_bp.route("/<ticker>")
def get_stock(ticker):
    """Full daily history + all technical indicators for the given ticker."""
    ticker = ticker.upper().strip()
    period = request.args.get("period", 90, type=int)
    period = max(60, min(period, 365))  # clamp to 60–365 days

    valid, error = validate_ticker(ticker)
    if not valid:
        return jsonify({"error": error}), 404

    data, meta = get_stock_data(ticker, period)
    if data is None:
        return jsonify({"error": f"Could not fetch data for {ticker}"}), 500

    return jsonify({"ticker": ticker, "meta": meta, "history": data})


@stock_bp.route("/<ticker>/live")
def live_price(ticker):
    """
    Lightweight endpoint — just fast_info fields (no history).
    Polled every 60 seconds by the frontend to keep price cards fresh.
    Returns ~15-min delayed price during market hours.
    """
    ticker = ticker.upper().strip()
    data = get_live_price(ticker)
    if data is None:
        return jsonify({"error": f"Could not fetch live price for {ticker}"}), 500
    return jsonify({"ticker": ticker, **data})


@stock_bp.route("/<ticker>/intraday")
def intraday(ticker):
    """
    5-minute OHLCV bars for the last 2 trading days.
    Used to render today's intraday price chart on the frontend.
    ~15-min delayed during market hours. Free from Yahoo Finance.
    """
    ticker = ticker.upper().strip()
    data = get_intraday_data(ticker)
    if data is None:
        return jsonify({"error": f"Could not fetch intraday data for {ticker}"}), 500
    return jsonify({"ticker": ticker, "data": data})


@stock_bp.route("/company-search")
def company_search():
    """
    Search for companies/ETFs/crypto by name or partial ticker.
    Hits Yahoo Finance's search API and returns up to 7 matches.
    Used to power the autocomplete dropdown in the frontend.
    """
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"results": []})

    try:
        import requests as req
        url = "https://query1.finance.yahoo.com/v1/finance/search"
        params = {"q": q, "quotesCount": 7, "newsCount": 0, "enableFuzzyQuery": False}
        headers = {"User-Agent": "Mozilla/5.0"}
        r = req.get(url, params=params, headers=headers, timeout=5)
        data = r.json()

        results = []
        for item in data.get("quotes", []):
            if item.get("quoteType") in ("EQUITY", "ETF", "CRYPTOCURRENCY", "FUTURE"):
                results.append({
                    "ticker":   item.get("symbol", ""),
                    "name":     item.get("shortname") or item.get("longname", ""),
                    "exchange": item.get("exchDisp", ""),
                    "type":     item.get("quoteType", ""),
                })
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"results": [], "error": str(e)}), 500
