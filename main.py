"""
End-to-end pipeline: ONE consolidated forecasting method, not several
parallel ones.

The method: a BiLSTM predicts next-day BTC return (Stage 1), and an
XGBoost model trained on the BiLSTM's residual errors (Stage 2) is
*optionally* applied on top -- kept only if it actually improves
validation performance, otherwise skipped. This project used to also
include a separate "Rolling Daily" adaptive baseline (a from-scratch
per-day retrained model), inspired by the same idea in the reference
paper. It's been dropped from the primary pipeline: it added real
complexity (a whole separate online-learning loop, its own
normalization scheme, its own failure modes) without beating a
properly-tuned version of the main model on validation, and a resume
project is stronger with one method you can fully explain than three
you can only partially explain. If you want to see it, it's still in
rolling_daily.py -- just not part of this pipeline.

The paper this project started from is a REFERENCE for the general
approach (BiLSTM + residual correction, feature categories, evaluation
style) -- not a spec to match line-for-line. Hyperparameters below were
tuned with hyperparameter_search.py against this project's own data,
not copied from the paper.

Usage:
    1. Place BTC/ETH/BTT daily OHLC CSVs at data/btc.csv, data/eth.csv,
       data/btt.csv
    2. python main.py
"""

import os
import numpy as np
import pandas as pd

import config
from data_loader import load_and_synchronize, train_val_test_split
from feature_engineering import build_features, correlation_filter
from sklearn.preprocessing import StandardScaler

from train_lstm import train_bilstm, predict as lstm_predict
from residual_xgboost import build_correction_features, train_residual_model, hybrid_predict, feature_importance_table
from evaluate import compute_metrics, compare_models, significance_test
from visualize import prediction_report


def run(save_artifacts=False):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # ---------------- 1. Load + synchronize data ----------------
    print("Loading and synchronizing BTC/ETH/BTT data...")
    raw = load_and_synchronize()
    print(f"Synchronized rows: {len(raw)}")

    # ---------------- 2. Feature engineering ----------------
    print("Building features...")
    feats = build_features(raw)
    filtered, kept_cols = correlation_filter(feats)
    print(f"Final feature count after correlation filter: {len(kept_cols)}")

    # ---------------- 3. Train/val/test split ----------------
    train_df, val_df, test_df = train_val_test_split(filtered)
    print(f"Train/Val/Test sizes: {len(train_df)}/{len(val_df)}/{len(test_df)}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[kept_cols].values)
    X_val = scaler.transform(val_df[kept_cols].values)
    X_test = scaler.transform(test_df[kept_cols].values)

    # Price-scale targets (used for reconstruction, residuals, and metrics)
    y_train_price = train_df["target_close"].values
    y_val_price = val_df["target_close"].values
    y_test_price = test_df["target_close"].values

    # Return-scale targets (what the BiLSTM actually trains on -- see the
    # non-stationarity note in feature_engineering.py). Predicting a
    # bounded, roughly-stationary daily return generalizes far better
    # across price regimes than predicting an absolute dollar level.
    y_train = train_df["target_return"].values
    y_val = val_df["target_return"].values
    y_test = test_df["target_return"].values

    # ---------------- 4. Stage 1: train the BiLSTM ----------------
    print("\nTraining BiLSTM (Stage 1)...")
    model, history, best_val_loss = train_bilstm(X_train, y_train, X_val, y_val, n_features=len(kept_cols))
    print(f"Trainable parameters: {model.count_parameters():,}")

    test_idx, lstm_test_ret = lstm_predict(model, X_test)
    # Reconstruct price-scale predictions: price = last_known_close * (1 + predicted_return)
    last_close_test = test_df["btc_close"].values[test_idx]
    lstm_test_preds = last_close_test * (1.0 + lstm_test_ret)
    actual_test = y_test_price[test_idx]

    # ---------------- 5. Stage 2: XGBoost residual correction ----------------
    print("\nTraining XGBoost residual-correction model (Stage 2)...")
    train_idx, lstm_train_ret = lstm_predict(model, X_train)
    last_close_train = train_df["btc_close"].values[train_idx]
    lstm_train_preds = last_close_train * (1.0 + lstm_train_ret)
    residuals_train = y_train_price[train_idx] - lstm_train_preds

    Z_train = build_correction_features(train_df, lstm_train_preds, train_idx)
    Z_test = build_correction_features(test_df, lstm_test_preds, test_idx)

    xgb_model = train_residual_model(Z_train, residuals_train)
    hybrid_preds_test = hybrid_predict(lstm_test_preds, Z_test, xgb_model)

    print("\nXGBoost correction feature importance:")
    print(feature_importance_table(xgb_model))

    # Guard: the residual-correction stage only helps when the base LSTM
    # still has exploitable systematic bias left in its errors. With a
    # well-calibrated (return-based) base model, XGBoost can end up fitting
    # noise in the training residuals rather than real signal, especially
    # with a few hundred/thousand rows -- and quietly make things worse.
    # Decide whether to apply the correction using the VALIDATION set
    # (never the test set, to avoid tuning on it), matching standard
    # model-selection practice rather than assuming the hybrid always wins.
    val_idx, lstm_val_ret = lstm_predict(model, X_val)
    last_close_val = val_df["btc_close"].values[val_idx]
    lstm_val_preds = last_close_val * (1.0 + lstm_val_ret)
    actual_val = y_val_price[val_idx]
    Z_val = build_correction_features(val_df, lstm_val_preds, val_idx)
    hybrid_val_preds = hybrid_predict(lstm_val_preds, Z_val, xgb_model)

    lstm_val_mae = np.abs(actual_val - lstm_val_preds).mean()
    hybrid_val_mae = np.abs(actual_val - hybrid_val_preds).mean()
    use_correction = hybrid_val_mae < lstm_val_mae
    print(f"\nValidation MAE -- Stage 1 (LSTM) alone: {lstm_val_mae:.2f} | "
          f"Stage 1+2 (LSTM+XGBoost): {hybrid_val_mae:.2f}")
    print(f"-> {'Using' if use_correction else 'Skipping'} the Stage 2 correction "
          f"on the test set (decided by validation performance, never test).")

    final_preds = hybrid_preds_test if use_correction else lstm_test_preds

    # A naive "tomorrow's price = today's price" baseline. This is a
    # surprisingly strong baseline for daily financial data (prices don't
    # usually move much day to day), and it's the first thing a
    # finance-minded reviewer will ask about: "does your model actually
    # beat just guessing no change?" Reporting it directly, rather than
    # leaving it as an assumed-but-unchecked claim, is the honest way to
    # answer that before being asked.
    naive_preds = test_df["btc_close"].values[test_idx]

    # ---------------- 6. Metrics ----------------
    # "Stage 1 only" is reported alongside "Final Model" as an ABLATION --
    # i.e. to show whether Stage 2 actually earned its place, not because
    # this project runs two competing tracks. There is one method; this is
    # its internal accounting. The naive baseline is reported alongside
    # both so it's obvious at a glance whether the model earns its keep.
    print("\n=== Performance ===")
    results = {
        "Naive baseline (tomorrow = today)": (actual_test, naive_preds),
        "Stage 1 only (BiLSTM)": (actual_test, lstm_test_preds),
        "Final Model (Stage 1 + Stage 2 if it helped)": (actual_test, final_preds),
    }
    metrics_table = compare_models(results)
    print(metrics_table)
    metrics_table.to_csv(os.path.join(config.OUTPUT_DIR, "performance_table.csv"))

    # ---------------- 7. Statistical significance ----------------
    if use_correction:
        err_lstm = np.abs(actual_test - lstm_test_preds)
        err_final = np.abs(actual_test - final_preds)
        sig = significance_test(err_lstm, err_final)
        print(f"\nStage 1 vs Final Model significance: {sig}")
    else:
        print("\n(Skipping significance test -- Stage 2 was not applied, so "
              "Stage 1 and the Final Model are identical on this test set.)")

    # ---------------- 8. Visualization ----------------
    n = min(7, len(actual_test))
    save_path = prediction_report(
        dates=[d.strftime("%m-%d") for d in test_df["date"].iloc[:n]],
        actual=actual_test[:n],
        base_pred=lstm_test_preds[:n],
        final_pred=final_preds[:n],
        used_correction=use_correction,
    )
    print(f"\nSaved report to {save_path}")

    # ---------------- 9. Persist trained artifacts (optional) ----------------
    if save_artifacts:
        from persistence import save_artifacts as _save_artifacts
        out_dir = _save_artifacts(model, scaler, kept_cols, xgb_model, use_correction)
        print(f"\nSaved trained model artifacts to {out_dir} (for use by the API / train_and_save.py)")

    return metrics_table


if __name__ == "__main__":
    import sys
    run(save_artifacts="--save" in sys.argv)
