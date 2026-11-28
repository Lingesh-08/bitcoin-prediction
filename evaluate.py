"""
Evaluation metrics reproducing paper Table 3:
    MAE ($), MAE (%), RMSE ($), RMSE (%), MAPE (%), R^2
"""

import numpy as np
import pandas as pd
from scipy import stats


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted
    abs_errors = np.abs(errors)

    mae = abs_errors.mean()
    mae_pct = (abs_errors / actual).mean() * 100

    rmse = np.sqrt((errors ** 2).mean())
    rmse_pct = (rmse / actual.mean()) * 100

    mape = (abs_errors / actual).mean() * 100

    ss_res = (errors ** 2).sum()
    ss_tot = ((actual - actual.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {
        "MAE ($)": mae,
        "MAE (%)": mae_pct,
        "RMSE ($)": rmse,
        "RMSE (%)": rmse_pct,
        "MAPE (%)": mape,
        "R2": r2,
    }


def compare_models(results: dict) -> pd.DataFrame:
    """results: {model_name: (actual, predicted)} -> Table-3-style DataFrame"""
    rows = []
    for name, (actual, predicted) in results.items():
        m = compute_metrics(actual, predicted)
        m["Model"] = name
        rows.append(m)
    df = pd.DataFrame(rows).set_index("Model")
    cols = ["MAE ($)", "MAE (%)", "RMSE ($)", "RMSE (%)", "MAPE (%)", "R2"]
    return df[cols]


def significance_test(errors_a: np.ndarray, errors_b: np.ndarray) -> dict:
    """Paired t-test + Cohen's d between two models' absolute errors
    (paper Section 5.4: p < 0.005, Cohen's d > 1.8)."""
    t_stat, p_value = stats.ttest_rel(errors_a, errors_b)
    diff = errors_a - errors_b
    cohens_d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else float("nan")
    return {"t_stat": t_stat, "p_value": p_value, "cohens_d": cohens_d}
