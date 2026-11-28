"""
Single source of truth for "load the trained model + your data/*.csv
files, produce a prediction." Used by:
  - demo_predict.py (prints it to the terminal)
  - api/app.py's /predict/latest endpoint (returns it as JSON, powers
    the frontend's button)

Keeping this in one place means the terminal script, the API, and the
frontend can never quietly disagree with each other -- they all call
the exact same function.
"""

import pandas as pd
import torch
import numpy as np

import config
from persistence import load_artifacts
from feature_engineering import build_features
from residual_xgboost import build_correction_features, hybrid_predict


def predict_from_data_dir():
    """
    Loads the trained model and your data/btc.csv, data/eth.csv,
    data/btt.csv, and returns a plain dict with the prediction.
    Raises FileNotFoundError if no trained model exists yet
    (run train_and_save.py first).
    """
    artifacts = load_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    kept_cols = artifacts["kept_cols"]
    use_correction = artifacts["meta"]["use_correction"]

    btc = pd.read_csv(config.BTC_CSV)
    eth = pd.read_csv(config.ETH_CSV)
    btt = pd.read_csv(config.BTT_CSV)

    btc["date"] = pd.to_datetime(btc["date"])
    eth["date"] = pd.to_datetime(eth["date"])
    btt["date"] = pd.to_datetime(btt["date"])

    btc = btc.rename(columns={c: f"btc_{c}" for c in btc.columns if c != "date"})
    eth = eth.rename(columns={c: f"eth_{c}" for c in eth.columns if c != "date"})
    btt = btt.rename(columns={c: f"btt_{c}" for c in btt.columns if c != "date"})

    merged = (
        btc.merge(eth, on="date", how="inner")
        .merge(btt, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )

    feats = build_features(merged)

    window = feats[kept_cols].values[-config.SEQUENCE_LENGTH:]
    window_scaled = scaler.transform(window)

    model.eval()
    with torch.no_grad():
        x = torch.tensor(window_scaled.reshape(1, config.SEQUENCE_LENGTH, -1), dtype=torch.float32)
        predicted_return = model(x).item()

    last_close = float(feats["btc_close"].values[-1])
    last_date = str(pd.Timestamp(feats["date"].values[-1]).date())
    lstm_price_pred = last_close * (1.0 + predicted_return)

    final_pred = lstm_price_pred
    model_used = "Stage 1 only (BiLSTM)"

    if use_correction:
        seq_idx = np.array([len(feats) - 1])
        Z = build_correction_features(feats, np.array([lstm_price_pred]), seq_idx)
        final_pred = float(hybrid_predict(np.array([lstm_price_pred]), Z, artifacts["xgb_model"])[0])
        model_used = "Stage 1 + Stage 2 (BiLSTM + XGBoost)"

    return {
        "last_known_date": last_date,
        "last_known_price": round(last_close, 2),
        "predicted_price": round(final_pred, 2),
        "predicted_return_pct": round(predicted_return * 100, 4),
        "model_used": model_used,
    }
