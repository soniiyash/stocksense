"""
StockSense — ML Stock Predictor Backend
Run: python app.py
"""

import os
from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from routes.stock import stock_bp
from routes.predict import predict_bp

app = Flask(__name__)

# Allow cross-origin requests from the frontend
CORS(app)

# ── BLUEPRINTS ────────────────────────────────────────────────────
# stock_bp  → /api/stock/*   (price history, intraday, live price, search)
# predict_bp → /api/predict/* (ML forecast)
app.register_blueprint(stock_bp, url_prefix="/api/stock")
app.register_blueprint(predict_bp, url_prefix="/api/predict")


# ── STATIC FRONTEND ───────────────────────────────────────────────
# Serves frontend/index.html at http://localhost:5001/
# This avoids CORS issues that happen when opening index.html directly as a file.
@app.route("/")
def index():
    return send_from_directory(os.path.join(os.path.dirname(__file__), "frontend"), "index.html")


# ── HEALTH CHECK ─────────────────────────────────────────────────
@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "message": "StockSense API running"})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
