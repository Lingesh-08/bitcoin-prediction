"""
Regression test locking in the day_index fix (see README changelog #4):
day_index must be day-of-week (0-6), NOT a position counter that resets
across different calls/splits.

Run: pytest tests/test_residual_xgboost.py -v
"""

import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from residual_xgboost import build_correction_features


def test_day_index_is_day_of_week_not_position_counter():
    dates = pd.date_range("2024-01-01", periods=20, freq="D")  # 2024-01-01 is a Monday
    df = pd.DataFrame({
        "date": dates,
        "btc_close": np.linspace(30000, 31000, 20),
        "btc_volatility_10d": np.full(20, 0.02),
        "btc_sma_5": np.linspace(29900, 30900, 20),
    })
    lstm_preds = df["btc_close"].values
    seq_indices = np.arange(20)

    z = build_correction_features(df, lstm_preds, seq_indices)

    assert z["day_index"].max() <= 6
    assert z["day_index"].min() >= 0
    # 2024-01-01 is a Monday -> pandas dayofweek == 0
    assert z["day_index"].iloc[0] == 0


def test_day_index_consistent_across_two_separate_calls():
    """The original bug: calling this twice (once for 'train', once for
    'test') reset the index to 0 each time, so the same day_index value
    meant a different real date depending on which call it came from.
    Day-of-week must mean the same thing regardless of which subset of
    rows is passed in."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "btc_close": np.linspace(30000, 30500, 10),
        "btc_volatility_10d": np.full(10, 0.02),
        "btc_sma_5": np.linspace(29900, 30400, 10),
    })
    lstm_preds = df["btc_close"].values

    # "train" call: first 5 rows
    z_a = build_correction_features(df.iloc[:5].reset_index(drop=True), lstm_preds[:5], np.arange(5))
    # "test" call: last 5 rows, called completely separately
    z_b = build_correction_features(df.iloc[5:].reset_index(drop=True), lstm_preds[5:], np.arange(5))

    # Same calendar date (2024-01-06, index 0 of the second call) must give
    # the same day_index as it would if looked up directly by date.
    expected_dow = pd.Timestamp("2024-01-06").dayofweek
    assert z_b["day_index"].iloc[0] == expected_dow
