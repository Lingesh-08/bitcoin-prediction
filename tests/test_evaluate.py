"""
Unit tests for evaluate.py.

Run: pytest tests/test_evaluate.py -v
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate import compute_metrics


def test_perfect_prediction_gives_zero_error_and_r2_one():
    actual = np.array([100.0, 200.0, 300.0, 400.0])
    predicted = actual.copy()

    m = compute_metrics(actual, predicted)

    assert m["MAE ($)"] == 0.0
    assert m["RMSE ($)"] == 0.0
    assert m["MAPE (%)"] == 0.0
    assert np.isclose(m["R2"], 1.0)


def test_known_mae_and_mape():
    actual = np.array([100.0, 200.0])
    predicted = np.array([110.0, 180.0])  # errors: +10, -20

    m = compute_metrics(actual, predicted)

    assert np.isclose(m["MAE ($)"], 15.0)  # mean(|10|, |20|)
    # pct errors: 10/100=10%, 20/200=10% -> MAPE = 10%
    assert np.isclose(m["MAPE (%)"], 10.0)
    assert np.isclose(m["MAE (%)"], m["MAPE (%)"])  # same formula, by design


def test_mae_pct_equals_mape_always():
    """MAE (%) and MAPE (%) are documented to be the same formula reported
    under two names (matching the paper's table layout) -- this should
    always hold, not just by coincidence on one example."""
    rng = np.random.default_rng(1)
    actual = rng.uniform(1000, 50000, size=50)
    predicted = actual + rng.normal(0, 500, size=50)

    m = compute_metrics(actual, predicted)
    assert np.isclose(m["MAE (%)"], m["MAPE (%)"])


def test_worse_than_mean_prediction_gives_negative_r2():
    actual = np.array([100.0, 100.0, 100.0, 500.0])  # one big outlier
    predicted = np.array([100.0, 100.0, 100.0, 100.0])  # completely misses it

    m = compute_metrics(actual, predicted)
    assert m["R2"] < 0
