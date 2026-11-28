"""
Rolling Daily adaptive prediction track (paper's best performer, 1.48% MAE).

Lightweight design: uses only recent daily Bitcoin closing price data
(no cross-asset features). Each day:
  1. Take the trailing `ROLLING_LOOKBACK` days of known prices.
  2. Z-score normalize that window (crypto prices span orders of
     magnitude over years, so the network must see a stable input
     scale, not raw dollar values).
  3. Build many overlapping `ROLLING_SEQ_LEN`-day training sub-sequences
     out of that window (next-step-ahead targets) -- NOT a single sample.
  4. Fine-tune a persistent, warm-started model on those sequences for
     a few epochs (the model is never reinitialized from scratch after
     day 1, so it keeps improving instead of relearning from noise
     every day).
  5. Predict the next day from the most recent sub-sequence, un-normalize,
     and record it.
  6. Fold the *actual* realized price for that day back into history
     before moving to the next day -- this is the "rolling"/adaptive step
     described in Section 5.3 (recent market actions inform the next
     forecast, like a trader updating on the latest print).
"""

import numpy as np
import pandas as pd
import torch
import config
from models.bilstm import BiLSTMAttentionForecaster, build_optimizer


def _build_subsequences(values: np.ndarray, seq_len: int):
    """All overlapping (seq_len -> next value) pairs inside `values`."""
    X, y = [], []
    for t in range(seq_len, len(values)):
        X.append(values[t - seq_len:t])
        y.append(values[t])
    if not X:
        return None, None
    X = np.array(X, dtype=np.float32).reshape(-1, seq_len, 1)
    y = np.array(y, dtype=np.float32)
    return X, y


def _fit_epochs(model, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int = 16):
    """Fine-tune `model` directly on pre-built (X, y) tensors."""
    optimizer = build_optimizer(model)
    criterion = torch.nn.SmoothL1Loss()
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    n = len(X_t)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            pred = model(X_t[idx])
            loss = criterion(pred, y_t[idx])
            loss.backward()
            optimizer.step()
    return model


def _make_model():
    return BiLSTMAttentionForecaster(
        n_features=1, hidden_size=16, num_layers=1,
        dropout=0.1, use_attention=False, use_batchnorm=False,
    )


def _run_loop(history: pd.Series, step_source, lookback, seq_len, epochs_per_day, warm_start):
    """
    Shared core loop. `step_source` is an iterable of (date, realized_value)
    pairs; `realized_value` is folded into history after each prediction.
    """
    history = history.copy().reset_index(drop=True)
    predictions = []
    model = _make_model()

    for date, realized in step_source:
        window = history.values[-lookback:].astype(np.float32)

        if len(window) <= seq_len:
            # Not enough history yet for a real sequence -- fall back to
            # naive persistence rather than feeding the network garbage.
            pred = float(window[-1]) if len(window) else float(realized)
            predictions.append({"date": date, "prediction": pred, "actual": realized})
            history = pd.concat([history, pd.Series([realized])], ignore_index=True)
            continue

        mu, sigma = window.mean(), window.std()
        sigma = sigma if sigma > 1e-8 else 1.0
        norm_window = (window - mu) / sigma

        X, y = _build_subsequences(norm_window, seq_len)

        if not warm_start:
            model = _make_model()
        model = _fit_epochs(model, X, y, epochs=epochs_per_day)

        model.eval()
        with torch.no_grad():
            last_seq = torch.tensor(
                norm_window[-seq_len:].reshape(1, seq_len, 1), dtype=torch.float32
            )
            pred_norm = model(last_seq).item()
        pred = pred_norm * sigma + mu

        predictions.append({"date": date, "prediction": pred, "actual": realized})
        history = pd.concat([history, pd.Series([realized])], ignore_index=True)

    return pd.DataFrame(predictions)


def rolling_daily_forecast(close_series: pd.Series, forecast_dates,
                            lookback=config.ROLLING_LOOKBACK,
                            seq_len=config.ROLLING_SEQ_LEN,
                            epochs_per_day=config.ROLLING_EPOCHS_PER_DAY,
                            warm_start=config.ROLLING_WARM_START):
    """
    True forward deployment: future actuals are NOT known, so each day's
    own prediction is folded back into history for the next step.
    Returns columns: date, prediction.
    """
    history = close_series.copy().reset_index(drop=True)
    predictions = []
    model = _make_model()

    for date in forecast_dates:
        window = history.values[-lookback:].astype(np.float32)
        if len(window) <= seq_len:
            pred = float(window[-1]) if len(window) else 0.0
        else:
            mu, sigma = window.mean(), window.std()
            sigma = sigma if sigma > 1e-8 else 1.0
            norm_window = (window - mu) / sigma
            X, y = _build_subsequences(norm_window, seq_len)
            if not warm_start:
                model = _make_model()
            model = _fit_epochs(model, X, y, epochs=epochs_per_day)
            model.eval()
            with torch.no_grad():
                last_seq = torch.tensor(norm_window[-seq_len:].reshape(1, seq_len, 1), dtype=torch.float32)
                pred = model(last_seq).item() * sigma + mu

        predictions.append({"date": date, "prediction": pred})
        history = pd.concat([history, pd.Series([pred])], ignore_index=True)

    return pd.DataFrame(predictions)


def rolling_daily_forecast_with_actuals(close_series: pd.Series, actual_future: pd.Series,
                                         lookback=config.ROLLING_LOOKBACK,
                                         seq_len=config.ROLLING_SEQ_LEN,
                                         epochs_per_day=config.ROLLING_EPOCHS_PER_DAY,
                                         warm_start=config.ROLLING_WARM_START):
    """
    Backtesting variant (paper's first-week-of-May-2025 evaluation): true
    future values ARE known, so the actual realized price is folded into
    history after each day, matching a realistic day-ahead deployment
    loop where yesterday's true close is available before forecasting today.
    """
    step_source = list(actual_future.items())
    return _run_loop(close_series, step_source, lookback, seq_len, epochs_per_day, warm_start)
