"""
Visualization for the ONE consolidated method: base BiLSTM (Stage 1)
vs. the Final Model (Stage 1, optionally corrected by Stage 2 XGBoost).

Two panels, not four -- this used to compare three parallel tracks
(Enhanced Weekly LSTM, LSTM+XGBoost, Rolling Daily). Now that the
pipeline is a single method with an internal ablation (does Stage 2
help or not?), the chart matches that story instead of implying there
are separate competing systems.
"""

import matplotlib.pyplot as plt
import numpy as np
import config
import os


def prediction_report(dates, actual, base_pred, final_pred, used_correction, save_path=None):
    dates = list(dates)
    x = np.arange(len(dates))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: actual vs predicted line comparison
    ax = axes[0]
    ax.plot(x, actual, "o-", color="tab:blue", label="Actual")
    ax.plot(x, base_pred, "s--", color="tab:red", label="Stage 1 (BiLSTM)")
    if used_correction:
        ax.plot(x, final_pred, "^--", color="tab:green", label="Final Model (Stage 1 + Stage 2)")
    ax.set_title("BTC Price Predictions -- Test Week")
    ax.set_xticks(x); ax.set_xticklabels(dates, rotation=45, ha="right")
    ax.set_ylabel("Price ($)"); ax.legend(); ax.grid(alpha=0.3)

    # Panel 2: absolute error per day
    ax = axes[1]
    base_err = np.abs(np.array(actual) - np.array(base_pred))
    width = 0.35 if used_correction else 0.6
    if used_correction:
        final_err = np.abs(np.array(actual) - np.array(final_pred))
        ax.bar(x - width / 2, base_err, width, label="Stage 1 error", color="tab:red")
        ax.bar(x + width / 2, final_err, width, label="Final Model error", color="tab:green")
    else:
        ax.bar(x, base_err, width, label="Stage 1 error (= Final Model, Stage 2 skipped)", color="tab:red")
    ax.set_title("Absolute Prediction Error by Day")
    ax.set_xticks(x); ax.set_xticklabels(dates, rotation=45, ha="right")
    ax.set_ylabel("Absolute Error ($)"); ax.legend(); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(config.OUTPUT_DIR, "prediction_report.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
