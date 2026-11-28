"""
Stage 2 of the hybrid framework (Algorithm 1, Steps 3-4):

  r_t = y_t - yhat_t^LSTM                     (residual)
  Z_t = [yhat_t^LSTM, last_close, MA5, vol10, day_index]
  XGBoost trained on {Z_t, r_t}
  final: yhat_t = yhat_t^LSTM + XGBoost(Z_t)

Matches paper hyperparameters: 100 estimators, max_depth=4, lr=0.1.
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
import config


def build_correction_features(df: pd.DataFrame, lstm_preds: np.ndarray, seq_indices: np.ndarray) -> pd.DataFrame:
    """
    Constructs the 5 correction features (Z_t) for every index where an
    LSTM prediction exists, in the exact order used by the paper's
    XGBoost correction model (see config.XGB_CORRECTION_FEATURES).
    """
    sub = df.iloc[seq_indices].reset_index(drop=True).copy()

    z = pd.DataFrame()
    z["lstm_prediction"] = lstm_preds
    z["last_close_price"] = sub["btc_close"].values
    z["volatility_10d"] = sub["btc_volatility_10d"].values if "btc_volatility_10d" in sub.columns \
        else sub["btc_close"].pct_change().rolling(10).std().fillna(0).values
    z["moving_avg_5d"] = sub["btc_sma_5"].values if "btc_sma_5" in sub.columns \
        else sub["btc_close"].rolling(5).mean().bfill().values
    # NOTE: this was previously np.arange(len(sub)), i.e. a LOCAL position
    # index that resets to 0 every time this function is called (once for
    # train_df, once for test_df). That means "day_index=5" referred to a
    # completely different calendar date in train vs. test -- XGBoost
    # still happily split on it (it showed up with high importance), but
    # the "pattern" it learned was a train-set-only artifact that doesn't
    # carry over to test, actively hurting generalization. Day-of-week is
    # well-defined and consistent across any split, with no train/test
    # range mismatch to extrapolate across.
    z["day_index"] = pd.to_datetime(sub["date"]).dt.dayofweek.values

    z = z[config.XGB_CORRECTION_FEATURES]
    return z.fillna(0.0)


def train_residual_model(Z_train: pd.DataFrame, residuals_train: np.ndarray) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=config.XGB_N_ESTIMATORS,
        max_depth=config.XGB_MAX_DEPTH,
        learning_rate=config.XGB_LEARNING_RATE,
        objective="reg:squarederror",
        random_state=config.RANDOM_SEED,
    )
    model.fit(Z_train, residuals_train)
    return model


def hybrid_predict(lstm_preds: np.ndarray, Z: pd.DataFrame, xgb_model: XGBRegressor) -> np.ndarray:
    """yhat_t = yhat_t^LSTM + XGBoost(Z_t)  (Algorithm 1, Step 4.2)"""
    residual_correction = xgb_model.predict(Z)
    return lstm_preds + residual_correction


def feature_importance_table(xgb_model: XGBRegressor) -> pd.DataFrame:
    """Reproduces the structure of Table 5 (importance / gain / cover)."""
    booster = xgb_model.get_booster()
    weight = booster.get_score(importance_type="weight")
    gain = booster.get_score(importance_type="gain")
    cover = booster.get_score(importance_type="cover")

    rows = []
    total_gain = sum(gain.values()) or 1.0
    for feat in config.XGB_CORRECTION_FEATURES:
        # XGBRegressor trained on a pandas DataFrame stores real column
        # names on the booster (not "f0","f1",...), so look up by name
        # directly. A feature the trees never split on legitimately
        # won't appear in these dicts -> defaults to 0, which is correct.
        rows.append({
            "feature": feat,
            "importance_score": gain.get(feat, 0.0) / total_gain,
            "gain": gain.get(feat, 0.0),
            "cover": cover.get(feat, 0.0),
        })
    return pd.DataFrame(rows).sort_values("importance_score", ascending=False).reset_index(drop=True)
