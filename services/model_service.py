"""
model_service.py
Contains all three ML models:
  - LSTM  (deep learning, sequential memory, best for time series)
  - XGBoost (gradient boosted trees, best for feature-rich data)
  - Linear Regression (baseline, interpretable)

Each model:
  1. Builds features from the historical data
  2. Trains on the full available history
  3. Predicts the next N closing prices
  4. Returns predictions with confidence intervals
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")


class ModelService:

    def predict(self, ticker: str, history: list, model_type: str, forecast_days: int = 14):
        """
        Main entry point. Dispatch to the right model.
        Returns: (predictions_list, model_meta_dict)
        """
        df = pd.DataFrame(history)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()

        if len(df) < 60:
            return None, {"error": "Not enough data (need at least 60 trading days)"}

        if model_type == "lstm":
            return self._lstm(df, forecast_days)
        elif model_type == "xgboost":
            return self._xgboost(df, forecast_days)
        else:
            return self._linear(df, forecast_days)

    # ─────────────────────────────────────────────────────────────────────────
    # SHARED UTILITIES
    # ─────────────────────────────────────────────────────────────────────────

    def _build_feature_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build a feature matrix from raw OHLCV + indicator columns.
        Fills NaN with forward-fill then backward-fill.
        """
        # These are the columns computed by data_service.get_stock_data()
        feature_cols = [
            "close", "volume",
            "sma20", "sma50",
            "rsi", "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_lower",
        ]
        # Only keep cols that actually exist and have data
        available = [c for c in feature_cols if c in df.columns and df[c].notna().sum() > 10]
        feat = df[available].copy()
        feat = feat.ffill().bfill()
        feat = feat.dropna()
        return feat

    def _future_dates(self, last_date: pd.Timestamp, n: int) -> list:
        """Generate n business day dates after last_date."""
        dates = []
        current = last_date
        while len(dates) < n:
            current += timedelta(days=1)
            if current.weekday() < 5:  # Mon–Fri only
                dates.append(current.strftime("%Y-%m-%d"))
        return dates

    def _confidence_intervals(self, predictions: np.ndarray, rmse: float) -> tuple:
        """
        Build upper/lower confidence intervals.
        Uncertainty grows with forecast horizon.
        """
        upper, lower, confidences = [], [], []
        for i, p in enumerate(predictions):
            # Uncertainty widens over time
            spread = rmse * (1 + i * 0.15)
            upper.append(round(float(p + spread), 2))
            lower.append(round(float(p - spread), 2))
            conf = max(40.0, 92.0 - i * 3.5)
            confidences.append(round(conf, 1))
        return upper, lower, confidences

    def _format_predictions(self, ticker, dates, prices, upper, lower, confidences):
        return [
            {
                "date":       dates[i],
                "predicted":  round(float(prices[i]), 2),
                "upper":      upper[i],
                "lower":      lower[i],
                "confidence": confidences[i],
            }
            for i in range(len(dates))
        ]

    # ─────────────────────────────────────────────────────────────────────────
    # MODEL 1: LSTM (Long Short-Term Memory Neural Network)
    # ─────────────────────────────────────────────────────────────────────────
    # Why LSTM?
    #   - Standard neural networks treat each input independently.
    #   - LSTM has "memory cells" that learn which past information to
    #     keep and which to forget — critical for time series where
    #     yesterday's price matters for today's prediction.
    #   - Uses a sliding window: given the last LOOKBACK days of features,
    #     predict tomorrow's close price.
    # ─────────────────────────────────────────────────────────────────────────

    def _lstm(self, df: pd.DataFrame, forecast_days: int):
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.callbacks import EarlyStopping

            LOOKBACK = 30   # Use last 30 days to predict next day
            EPOCHS   = 50
            BATCH    = 16

            feat = self._build_feature_df(df)
            close_idx = list(feat.columns).index("close")

            # Scale all features to [0, 1]
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(feat.values)

            # Build sliding window sequences
            # X shape: (samples, LOOKBACK, n_features)
            # y shape: (samples,)  — next day close (scaled)
            X, y = [], []
            for i in range(LOOKBACK, len(scaled)):
                X.append(scaled[i - LOOKBACK:i])
                y.append(scaled[i, close_idx])
            X, y = np.array(X), np.array(y)

            # Train/val split (80/20 — time-ordered, no shuffle)
            split = int(len(X) * 0.8)
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]

            # ── BUILD MODEL ──────────────────────────────────────────────────
            model = Sequential([
                LSTM(64, return_sequences=True, input_shape=(LOOKBACK, X.shape[2])),
                Dropout(0.2),
                LSTM(32, return_sequences=False),
                Dropout(0.2),
                Dense(16, activation="relu"),
                Dense(1)
            ])
            model.compile(optimizer="adam", loss="mse")

            es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=EPOCHS,
                batch_size=BATCH,
                callbacks=[es],
                verbose=0
            )

            # ── COMPUTE RMSE ON VALIDATION SET ───────────────────────────────
            val_preds_scaled = model.predict(X_val, verbose=0).flatten()
            # Inverse-transform: create dummy array, replace close col, invert
            dummy = np.zeros((len(val_preds_scaled), feat.shape[1]))
            dummy[:, close_idx] = val_preds_scaled
            val_preds = scaler.inverse_transform(dummy)[:, close_idx]

            dummy_true = np.zeros((len(y_val), feat.shape[1]))
            dummy_true[:, close_idx] = y_val
            y_val_actual = scaler.inverse_transform(dummy_true)[:, close_idx]

            rmse = float(np.sqrt(mean_squared_error(y_val_actual, val_preds)))

            # ── MULTI-STEP FORECAST ───────────────────────────────────────────
            # Walk forward: use last LOOKBACK days, predict next, append, repeat
            window = scaled[-LOOKBACK:].copy()   # shape: (LOOKBACK, n_features)
            future_prices = []

            for _ in range(forecast_days):
                inp = window.reshape(1, LOOKBACK, -1)
                pred_scaled = model.predict(inp, verbose=0)[0, 0]
                future_prices.append(pred_scaled)

                # Build next row: copy last row, update close
                next_row = window[-1].copy()
                next_row[close_idx] = pred_scaled
                window = np.vstack([window[1:], next_row])

            # Inverse transform predictions
            dummy_fut = np.zeros((forecast_days, feat.shape[1]))
            dummy_fut[:, close_idx] = future_prices
            future_prices_actual = scaler.inverse_transform(dummy_fut)[:, close_idx]

            dates = self._future_dates(df.index[-1], forecast_days)
            upper, lower, conf = self._confidence_intervals(future_prices_actual, rmse)
            preds = self._format_predictions(None, dates, future_prices_actual, upper, lower, conf)

            meta = {
                "model":       "LSTM",
                "lookback":    LOOKBACK,
                "epochs_run":  len(history.history["loss"]),
                "val_rmse":    round(rmse, 4),
                "features":    list(feat.columns),
                "train_size":  split,
                "val_size":    len(X_val),
            }
            return preds, meta

        except Exception as e:
            print(f"[LSTM] Error: {e}")
            return None, {"error": str(e)}

    # ─────────────────────────────────────────────────────────────────────────
    # MODEL 2: XGBOOST (Gradient Boosted Decision Trees)
    # ─────────────────────────────────────────────────────────────────────────
    # Why XGBoost?
    #   - Builds many shallow decision trees sequentially, each one
    #     correcting the errors of the previous (gradient boosting).
    #   - Handles non-linear relationships very well.
    #   - Does not natively understand sequence order — so we engineer
    #     lag features (price 1 day ago, 2 days ago, etc.) to give it
    #     temporal context.
    # ─────────────────────────────────────────────────────────────────────────

    def _xgboost(self, df: pd.DataFrame, forecast_days: int):
        try:
            from xgboost import XGBRegressor

            feat = self._build_feature_df(df)

            # Add lag features so XGBoost gets temporal context
            lags = [1, 2, 3, 5, 10, 20]
            for lag in lags:
                feat[f"close_lag{lag}"] = feat["close"].shift(lag)

            # Rolling stats as features
            feat["rolling_mean_5"]  = feat["close"].rolling(5).mean()
            feat["rolling_std_5"]   = feat["close"].rolling(5).std()
            feat["rolling_mean_10"] = feat["close"].rolling(10).mean()

            feat = feat.dropna()

            X = feat.drop(columns=["close"]).values
            y = feat["close"].values

            # Time-ordered split (80/20, no shuffle)
            split = int(len(X) * 0.8)
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]

            # Scale X
            scaler = MinMaxScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_val_s   = scaler.transform(X_val)

            model = XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                early_stopping_rounds=20,
                eval_metric="rmse",
                verbosity=0
            )
            model.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=False)

            val_preds = model.predict(X_val_s)
            rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))

            # Walk-forward forecast
            # We maintain a rolling buffer of all features, predicting one day at a time
            feature_cols = list(feat.drop(columns=["close"]).columns)
            last_row     = feat.iloc[-1].copy()
            future_prices = []
            price_history = list(feat["close"].values)

            for _ in range(forecast_days):
                # Build next feature row
                row = {}

                # Carry forward indicators (simplified: use last known values)
                for col in feature_cols:
                    row[col] = last_row[col] if col in last_row else 0

                # Update lag features using our predicted prices
                for lag in lags:
                    if len(price_history) >= lag:
                        row[f"close_lag{lag}"] = price_history[-lag]

                # Update rolling stats
                recent = price_history[-10:] if len(price_history) >= 10 else price_history
                row["rolling_mean_5"]  = np.mean(price_history[-5:]) if len(price_history) >= 5 else price_history[-1]
                row["rolling_std_5"]   = np.std(price_history[-5:]) if len(price_history) >= 5 else 0
                row["rolling_mean_10"] = np.mean(recent)

                # Predict
                x_inp = np.array([[row[c] for c in feature_cols]])
                x_inp_s = scaler.transform(x_inp)
                pred = float(model.predict(x_inp_s)[0])
                future_prices.append(pred)
                price_history.append(pred)
                last_row = pd.Series(row)

            dates = self._future_dates(df.index[-1], forecast_days)
            upper, lower, conf = self._confidence_intervals(np.array(future_prices), rmse)
            preds = self._format_predictions(None, dates, future_prices, upper, lower, conf)

            meta = {
                "model":          "XGBoost",
                "n_estimators":   model.best_iteration if hasattr(model, "best_iteration") else 300,
                "val_rmse":       round(rmse, 4),
                "features_used":  len(feature_cols),
                "train_size":     split,
                "val_size":       len(X_val),
            }
            return preds, meta

        except ImportError:
            return self._linear(df, forecast_days)
        except Exception as e:
            print(f"[XGBoost] Error: {e}")
            return None, {"error": str(e)}

    # ─────────────────────────────────────────────────────────────────────────
    # MODEL 3: LINEAR REGRESSION (Baseline)
    # ─────────────────────────────────────────────────────────────────────────
    # Why Linear Regression?
    #   - Assumes the target (close price) is a linear combination of features.
    #   - Fast, interpretable, and a useful baseline.
    #   - We use lag features + indicators as inputs.
    #   - If your LSTM/XGBoost can't beat this, they're not learning anything.
    # ─────────────────────────────────────────────────────────────────────────

    def _linear(self, df: pd.DataFrame, forecast_days: int):
        try:
            feat = self._build_feature_df(df)

            # Lag features
            for lag in [1, 2, 3, 5, 10]:
                feat[f"close_lag{lag}"] = feat["close"].shift(lag)

            feat = feat.dropna()
            X = feat.drop(columns=["close"]).values
            y = feat["close"].values

            split = int(len(X) * 0.8)
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]

            scaler = MinMaxScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_val_s   = scaler.transform(X_val)

            model = LinearRegression()
            model.fit(X_train_s, y_train)

            val_preds = model.predict(X_val_s)
            rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))

            # Walk-forward forecast
            feature_cols  = list(feat.drop(columns=["close"]).columns)
            last_row      = feat.iloc[-1].copy()
            price_history = list(feat["close"].values)
            future_prices = []

            for _ in range(forecast_days):
                row = {col: last_row[col] if col in last_row else 0 for col in feature_cols}
                for lag in [1, 2, 3, 5, 10]:
                    if len(price_history) >= lag:
                        row[f"close_lag{lag}"] = price_history[-lag]

                x_inp   = np.array([[row[c] for c in feature_cols]])
                x_inp_s = scaler.transform(x_inp)
                pred    = float(model.predict(x_inp_s)[0])
                future_prices.append(pred)
                price_history.append(pred)
                last_row = pd.Series(row)

            dates = self._future_dates(df.index[-1], forecast_days)
            upper, lower, conf = self._confidence_intervals(np.array(future_prices), rmse)
            preds = self._format_predictions(None, dates, future_prices, upper, lower, conf)

            meta = {
                "model":     "Linear Regression",
                "val_rmse":  round(rmse, 4),
                "features":  len(feature_cols),
                "train_size": split,
                "val_size":   len(X_val),
            }
            return preds, meta

        except Exception as e:
            print(f"[Linear] Error: {e}")
            return None, {"error": str(e)}
