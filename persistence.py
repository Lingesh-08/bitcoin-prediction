"""
Save/load the trained pipeline's artifacts so a separate process (like
the API in api/app.py) can serve predictions without retraining from
scratch every time it starts.

Saved to config.MODEL_DIR:
    bilstm.pt            - trained BiLSTM weights
    xgb_correction.json  - trained XGBoost residual-correction model
    scaler.joblib         - fitted StandardScaler for the 89 features
    kept_cols.json        - exact ordered feature-name list used at train time
    meta.json             - n_features, sequence_length, whether the
                             XGBoost correction was chosen (see main.py's
                             validation guard), trained-at timestamp
"""

import os
import json
import datetime
import joblib
import torch
from xgboost import XGBRegressor

import config
from models.bilstm import BiLSTMAttentionForecaster


def save_artifacts(model, scaler, kept_cols, xgb_model, use_correction, out_dir=None):
    out_dir = out_dir or config.MODEL_DIR
    os.makedirs(out_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(out_dir, "bilstm.pt"))
    joblib.dump(scaler, os.path.join(out_dir, "scaler.joblib"))

    with open(os.path.join(out_dir, "kept_cols.json"), "w") as f:
        json.dump(list(kept_cols), f)

    xgb_model.save_model(os.path.join(out_dir, "xgb_correction.json"))

    meta = {
        "n_features": len(kept_cols),
        "sequence_length": config.SEQUENCE_LENGTH,
        "use_correction": bool(use_correction),
        "trained_at": datetime.datetime.utcnow().isoformat() + "Z",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return out_dir


def load_artifacts(out_dir=None):
    out_dir = out_dir or config.MODEL_DIR

    meta_path = os.path.join(out_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"No trained model found at {out_dir}. Run `python train_and_save.py` first."
        )

    with open(meta_path) as f:
        meta = json.load(f)
    with open(os.path.join(out_dir, "kept_cols.json")) as f:
        kept_cols = json.load(f)

    scaler = joblib.load(os.path.join(out_dir, "scaler.joblib"))

    model = BiLSTMAttentionForecaster(n_features=meta["n_features"])
    model.load_state_dict(torch.load(os.path.join(out_dir, "bilstm.pt"), map_location="cpu"))
    model.eval()

    xgb_model = XGBRegressor()
    xgb_model.load_model(os.path.join(out_dir, "xgb_correction.json"))

    return {
        "model": model,
        "scaler": scaler,
        "kept_cols": kept_cols,
        "xgb_model": xgb_model,
        "meta": meta,
    }
