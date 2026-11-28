"""
Tests for the FastAPI service in api/app.py.

These require a trained model to already exist at config.MODEL_DIR
(run `python train_and_save.py` first) -- they're skipped automatically
if no model is found, so a fresh checkout's test suite doesn't fail
before you've trained anything.

Run: pytest tests/test_api.py -v
"""

import os
import sys
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config

MODEL_TRAINED = os.path.exists(os.path.join(config.MODEL_DIR, "meta.json"))


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from api.app import app
    with TestClient(app) as c:
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.skipif(not MODEL_TRAINED, reason="no trained model at config.MODEL_DIR yet")
def test_health_reports_model_loaded(client):
    r = client.get("/health")
    assert r.json()["model_loaded"] is True


@pytest.mark.skipif(not MODEL_TRAINED, reason="no trained model at config.MODEL_DIR yet")
def test_model_info(client):
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["n_features"] > 0
    assert body["sequence_length"] == config.SEQUENCE_LENGTH


def test_predict_without_model_returns_503_if_untrained(client):
    if MODEL_TRAINED:
        pytest.skip("model is trained, this path isn't reachable")
    r = client.post("/predict/next-day", json={"btc": [], "eth": [], "btt": []})
    assert r.status_code == 503


@pytest.mark.skipif(not MODEL_TRAINED, reason="no trained model at config.MODEL_DIR yet")
def test_predict_next_day_with_real_looking_data(client):
    def bars_from_csv(path):
        df = pd.read_csv(path).tail(100)
        return [
            {
                "date": str(row["date"])[:10],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume", 0)),
            }
            for _, row in df.iterrows()
        ]

    btc_path = os.path.join(config.DATA_DIR, "btc.csv")
    eth_path = os.path.join(config.DATA_DIR, "eth.csv")
    btt_path = os.path.join(config.DATA_DIR, "btt.csv")
    if not (os.path.exists(btc_path) and os.path.exists(eth_path) and os.path.exists(btt_path)):
        pytest.skip("no data/*.csv present to build a request from")

    payload = {
        "btc": bars_from_csv(btc_path),
        "eth": bars_from_csv(eth_path),
        "btt": bars_from_csv(btt_path),
    }
    r = client.post("/predict/next-day", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_price"] > 0
    assert body["model_used"] in ("Stage 1 only (BiLSTM)", "Stage 1 + Stage 2 (BiLSTM + XGBoost)")


def test_predict_rejects_too_little_history(client):
    if not MODEL_TRAINED:
        pytest.skip("no trained model at config.MODEL_DIR yet")
    tiny_bar = {"date": "2024-01-01", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}
    payload = {"btc": [tiny_bar], "eth": [tiny_bar], "btt": [tiny_bar]}
    r = client.post("/predict/next-day", json=payload)
    assert r.status_code == 400
