"""
Unit tests for feature_engineering.py.

Run: pytest tests/test_feature_engineering.py -v
"""

import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feature_engineering import build_features, correlation_filter


def _make_synced_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")

    def series(start, vol):
        steps = rng.normal(0.0003, vol, n)
        return start * np.exp(np.cumsum(steps))

    return pd.DataFrame({
        "date": dates,
        "btc_close": series(30000, 0.02),
        "eth_close": series(2000, 0.025),
        "btt_close": series(0.000004, 0.03),
    })


def test_build_features_no_nans_and_has_targets():
    df = _make_synced_df()
    feats = build_features(df)

    assert "target_close" in feats.columns
    assert "target_return" in feats.columns
    assert not feats.isna().any().any(), "build_features should drop all NaN rows"
    assert len(feats) > 0


def test_target_return_matches_target_close():
    """target_return must be exactly the % change implied by target_close,
    since main.py reconstructs price predictions from returns using this
    relationship -- if this drifts out of sync, price reconstruction breaks."""
    df = _make_synced_df()
    feats = build_features(df)

    implied_close = feats["btc_close"] * (1 + feats["target_return"])
    np.testing.assert_allclose(implied_close.values, feats["target_close"].values, rtol=1e-6)


def test_correlation_filter_excludes_targets_and_date():
    df = _make_synced_df()
    feats = build_features(df)
    filtered, kept_cols = correlation_filter(feats)

    assert "target_close" not in kept_cols
    assert "target_return" not in kept_cols
    assert "date" not in kept_cols
    assert len(kept_cols) > 0
    assert len(kept_cols) <= feats.shape[1] - 3  # minus date, target_close, target_return


def test_correlation_filter_reduces_or_maintains_feature_count():
    df = _make_synced_df()
    feats = build_features(df)
    raw_feature_count = feats.shape[1] - 3  # exclude date + 2 targets
    _, kept_cols = correlation_filter(feats)

    assert len(kept_cols) <= raw_feature_count
