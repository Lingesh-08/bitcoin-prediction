"""
FastAPI service that serves next-day Bitcoin price predictions from the
model trained by train_and_save.py.

Run it:
    uvicorn api.app:app --reload --port 8000

Then open http://localhost:8000/docs in a browser for interactive,
auto-generated API documentation (FastAPI builds this for free from
the schemas in api/schemas.py -- try it out from there directly,
no curl needed).

Or from the command line:
    curl http://localhost:8000/health
    curl http://localhost:8000/model/info
    curl -X POST http://localhost:8000/predict/next-day \
         -H "Content-Type: application/json" \
         -d @sample_request.json
"""

import os
import sys
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

import config
from persistence import load_artifacts
from predictor import predict_from_data_dir
from feature_engineering import build_features
from residual_xgboost import build_correction_features, hybrid_predict
from api.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    ModelInfoResponse,
)

_FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

_artifacts = None  # populated on startup if a trained model exists


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _artifacts
    try:
        _artifacts = load_artifacts()
        print(f"Loaded trained model artifacts from {config.MODEL_DIR}")
    except FileNotFoundError as e:
        _artifacts = None
        print(f"WARNING: {e}")
    yield


app = FastAPI(
    title="Bitcoin Price Prediction API",
    description="Serves next-day BTC price predictions from a BiLSTM "
                 "(Stage 1), optionally corrected by an XGBoost residual "
                 "model (Stage 2) if that stage won on validation.",
    version="1.0.0",
    lifespan=_lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    """Serves the actual product page -- a simple webpage with a button,
    for someone who has never touched an API. Developer-facing API docs
    are still available separately at /docs."""
    index_path = os.path.join(_FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return RedirectResponse(url="/ui/index.html")
    return RedirectResponse(url="/docs")


if os.path.isdir(_FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=_FRONTEND_DIR, html=True), name="ui")


def _require_model():
    if _artifacts is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model loaded. Run `python train_and_save.py` "
                   "first, then restart the API.",
        )


def _bars_to_df(bars, prefix: str) -> pd.DataFrame:
    df = pd.DataFrame([b.model_dump() for b in bars])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    rename_map = {c: f"{prefix}_{c}" for c in df.columns if c != "date"}
    return df.rename(columns=rename_map)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=_artifacts is not None)


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    _require_model()
    meta = _artifacts["meta"]
    return ModelInfoResponse(
        n_features=meta["n_features"],
        sequence_length=meta["sequence_length"],
        uses_xgboost_correction=meta["use_correction"],
        trainable_parameters=_artifacts["model"].count_parameters(),
        trained_at=meta["trained_at"],
    )


@app.get("/predict/latest", response_model=PredictionResponse)
def predict_latest():
    """
    Powers the frontend's "Get Prediction" button. No request body --
    reads data/btc.csv, data/eth.csv, data/btt.csv directly on the
    server (via predictor.py, the same function demo_predict.py uses)
    and returns a prediction. This is what makes a simple, no-typing
    frontend button possible: /predict/next-day below needs the caller
    to supply 80+ days of price history by hand, which is fine for a
    program calling this API but unreasonable to ask a person to paste
    into a webpage.
    """
    _require_model()
    try:
        result = predict_from_data_dir()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return PredictionResponse(**result)


@app.post("/predict/next-day", response_model=PredictionResponse)
def predict_next_day(req: PredictionRequest):
    _require_model()

    btc = _bars_to_df(req.btc, "btc")
    eth = _bars_to_df(req.eth, "eth")
    btt = _bars_to_df(req.btt, "btt")

    merged = (
        btc.merge(eth, on="date", how="inner")
        .merge(btt, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )

    min_needed = config.SEQUENCE_LENGTH + 35  # + warm-up for 30-day rolling features
    if len(merged) < min_needed:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {min_needed} aligned daily rows across "
                   f"btc/eth/btt, got {len(merged)}.",
        )

    feats = build_features(merged)
    kept_cols = _artifacts["kept_cols"]
    missing = [c for c in kept_cols if c not in feats.columns]
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Feature mismatch with the trained model. Missing: {missing[:5]}"
                   f"{'...' if len(missing) > 5 else ''}",
        )
    if len(feats) < config.SEQUENCE_LENGTH:
        raise HTTPException(
            status_code=400,
            detail="Not enough rows survive feature warm-up for a full "
                   f"{config.SEQUENCE_LENGTH}-day input sequence. Send more history.",
        )

    window = feats[kept_cols].values[-config.SEQUENCE_LENGTH:]
    scaler = _artifacts["scaler"]
    window_scaled = scaler.transform(window)

    model = _artifacts["model"]
    model.eval()
    with torch.no_grad():
        x = torch.tensor(
            window_scaled.reshape(1, config.SEQUENCE_LENGTH, -1), dtype=torch.float32
        )
        predicted_return = model(x).item()

    last_close = float(feats["btc_close"].values[-1])
    last_date = str(pd.Timestamp(feats["date"].values[-1]).date())
    lstm_price_pred = last_close * (1.0 + predicted_return)

    final_pred = lstm_price_pred
    model_used = "Stage 1 only (BiLSTM)"

    if _artifacts["meta"]["use_correction"]:
        seq_idx = np.array([len(feats) - 1])
        Z = build_correction_features(feats, np.array([lstm_price_pred]), seq_idx)
        final_pred = float(
            hybrid_predict(np.array([lstm_price_pred]), Z, _artifacts["xgb_model"])[0]
        )
        model_used = "Stage 1 + Stage 2 (BiLSTM + XGBoost)"

    return PredictionResponse(
        predicted_price=round(final_pred, 2),
        predicted_return_pct=round(predicted_return * 100, 4),
        last_known_price=round(last_close, 2),
        last_known_date=last_date,
        model_used=model_used,
    )
