"""
Random search over the LSTM/XGBoost hyperparameters, selecting purely
by VALIDATION performance (never test -- see the "no test-set peeking"
note below).

This addresses one of the concrete "how to improve on the paper's
numbers" ideas from the project write-up: everything so far uses one
fixed set of settings taken from the paper's stated values. This script
tries several combinations and reports which one actually performs
best on your data.

Usage:
    python hyperparameter_search.py --trials 15

Each trial trains a full BiLSTM from scratch with a randomly sampled
config, evaluates it on the validation split, and keeps the best.
Note this can take a while (trials x full training runs) -- start with
a small --trials count and a reduced config.MAX_EPOCHS to sanity check
before committing to a long search.
"""

import argparse
import itertools
import json
import random

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config
from data_loader import load_and_synchronize, train_val_test_split
from feature_engineering import build_features, correlation_filter
from train_lstm import train_bilstm, predict as lstm_predict

# Search space. Keep this modest -- it's easy to make this list huge and
# turn a 10-minute search into an overnight one.
SEARCH_SPACE = {
    "LSTM_HIDDEN_SIZE": [32, 64, 96],
    "LSTM_DROPOUT": [0.1, 0.2, 0.3],
    "SEQUENCE_LENGTH": [20, 30, 45],
    "LR_MAX": [5e-4, 1e-3, 2e-3],
}


def _sample_config(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in SEARCH_SPACE.items()}


def _apply_config(sampled: dict):
    for key, value in sampled.items():
        setattr(config, key, value)
    # keep LR_MIN below LR_MAX as the differential-LR design intends
    config.LR_MIN = min(config.LR_MIN, sampled["LR_MAX"] / 2)


def run_search(n_trials: int, seed: int = 0):
    rng = random.Random(seed)

    print("Loading and preparing data (shared across all trials)...")
    raw = load_and_synchronize()
    feats = build_features(raw)
    filtered, kept_cols = correlation_filter(feats)
    train_df, val_df, test_df = train_val_test_split(filtered)

    # Naive baseline ("tomorrow's price = today's price"), computed once
    # since it doesn't depend on any hyperparameter. This matters: minimizing
    # raw validation MAE does NOT guarantee a config beats this baseline --
    # a model can have low absolute error and still not add real value over
    # just assuming no change, especially on daily financial data where the
    # naive baseline is already strong. Selecting purely by raw MAE, without
    # checking this, is exactly how you end up with a "well-tuned" model
    # that's quietly no better than doing nothing.
    naive_val_preds = val_df["btc_close"].values
    naive_val_actual = val_df["target_close"].values
    naive_val_mae_pct = float(
        (np.abs(naive_val_actual - naive_val_preds) / naive_val_actual).mean() * 100
    )
    print(f"Naive baseline validation MAE%: {naive_val_mae_pct:.4f} "
          f"(every trial below is compared against this, not just against each other)\n")

    results = []
    best = None

    for trial in range(1, n_trials + 1):
        sampled = _sample_config(rng)
        _apply_config(sampled)
        print(f"\n=== Trial {trial}/{n_trials}: {sampled} ===")

        # Sequence length affects windowing but not the raw feature/scaler
        # prep, so it's safe to rebuild the scaler+arrays fresh each trial
        # (cheap relative to training) to keep this self-contained.
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[kept_cols].values)
        X_val = scaler.transform(val_df[kept_cols].values)

        y_train = train_df["target_return"].values
        y_val = val_df["target_return"].values

        model, history, best_val_loss = train_bilstm(
            X_train, y_train, X_val, y_val, n_features=len(kept_cols), verbose=False
        )

        val_idx, val_ret_preds = lstm_predict(model, X_val)
        last_close_val = val_df["btc_close"].values[val_idx]
        val_price_preds = last_close_val * (1.0 + val_ret_preds)
        actual_val_price = val_df["target_close"].values[val_idx]

        val_mae_pct = float(
            (np.abs(actual_val_price - val_price_preds) / actual_val_price).mean() * 100
        )
        beats_naive = val_mae_pct < naive_val_mae_pct

        print(f"Trial {trial} validation MAE%: {val_mae_pct:.4f} "
              f"({'beats' if beats_naive else 'does NOT beat'} naive baseline)")
        results.append({
            **sampled,
            "val_mae_pct": val_mae_pct,
            "beats_naive": beats_naive,
        })

        # Prefer configs that beat naive; among those, lowest MAE wins.
        # A config that doesn't beat naive is only picked as "best" if
        # NOTHING in the search beat naive -- see the warning below.
        if best is None:
            best = {**sampled, "val_mae_pct": val_mae_pct, "beats_naive": beats_naive}
        elif beats_naive and not best["beats_naive"]:
            best = {**sampled, "val_mae_pct": val_mae_pct, "beats_naive": beats_naive}
        elif beats_naive == best["beats_naive"] and val_mae_pct < best["val_mae_pct"]:
            best = {**sampled, "val_mae_pct": val_mae_pct, "beats_naive": beats_naive}

    results_df = pd.DataFrame(results).sort_values(
        ["beats_naive", "val_mae_pct"], ascending=[False, True]
    ).reset_index(drop=True)
    print("\n=== All trials, best first (beats-naive configs ranked above the rest) ===")
    print(results_df)

    print(f"\nNaive baseline validation MAE%: {naive_val_mae_pct:.4f}")
    print(f"Best config found: {best}")
    if not best["beats_naive"]:
        print(
            "\nWARNING: none of these trials beat the naive 'tomorrow = today' "
            "baseline on validation. The 'best' config above is only the least-bad "
            "one, not a genuinely useful model -- don't treat this as a working "
            "result. Consider: more trials, a wider search space, or accepting "
            "that this feature set/architecture may not have enough signal to "
            "beat naive on this data (a real, valid finding, not a failure to "
            "hide)."
        )
    with open("best_hyperparameters.json", "w") as f:
        json.dump(best, f, indent=2)
    print("\nSaved to best_hyperparameters.json -- copy these values into config.py "
          "(or load them at the top of main.py) to use them for a real training run.")

    return best, results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_search(args.trials, args.seed)
