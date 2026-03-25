"""
/api/predict routes
Runs the selected ML model on fetched stock data
and returns a 14-day price forecast.
"""

from flask import Blueprint, jsonify, request
from services.data_service import get_stock_data, validate_ticker
from services.model_service import ModelService

predict_bp = Blueprint("predict", __name__)
model_service = ModelService()


@predict_bp.route("/<ticker>")
def predict(ticker):
    """
    GET /api/predict/<ticker>?model=lstm&days=14
    Runs the chosen ML model and returns predictions + confidence intervals.

    Models: lstm | xgboost | linear
    Days:   7–30 (default 14)
    """
    ticker = ticker.upper().strip()
    model_type = request.args.get("model", "lstm").lower()
    days = request.args.get("days", 14, type=int)
    days = max(7, min(days, 30))

    if model_type not in ("lstm", "xgboost", "linear"):
        return jsonify({"error": "model must be one of: lstm, xgboost, linear"}), 400

    # Validate ticker
    valid, error = validate_ticker(ticker)
    if not valid:
        return jsonify({"error": error}), 404

    # Fetch data (need enough history to train — 1 year)
    data, meta = get_stock_data(ticker, period=365)
    if data is None:
        return jsonify({"error": f"Could not fetch data for {ticker}"}), 500

    # Run model
    predictions, model_meta = model_service.predict(
        ticker=ticker,
        history=data,
        model_type=model_type,
        forecast_days=days
    )

    if predictions is None:
        return jsonify({"error": "Model failed to generate predictions"}), 500

    return jsonify({
        "ticker": ticker,
        "model": model_type,
        "forecast_days": days,
        "model_meta": model_meta,
        "predictions": predictions,
    })
