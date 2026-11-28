"""
Feature engineering pipeline reproducing the five feature categories
described in Section 4.1 of the paper:

    price-based indicators   (~28 features)
    volatility features       (~16 features)
    technical indicators      (~20 features)
    momentum features         (~14 features)
    cross-asset features      (~12 features)
    -----------------------------------------
    total raw                 ~90 features

A correlation filter (threshold 0.95) is then applied, dropping the
most-correlated member of each highly-correlated pair, to arrive at
the paper's final 72-feature set.
"""

import numpy as np
import pandas as pd
import config


# ------------------------------------------------------------------ #
# Per-asset technical indicator block (applied to btc/eth/btt)
# Produces ~24 "final" features per asset as in Table 1's per-coin
# "Final Features" column; the extra 6 come from cross-asset ratios.
# ------------------------------------------------------------------ #
def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def _macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def _bollinger(series: pd.Series, window: int = 20, n_std: int = 2):
    mid = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    width = (upper - lower) / mid.replace(0, np.nan)
    pct_b = (series - lower) / (upper - lower).replace(0, np.nan)
    return upper, lower, width, pct_b


def _asset_block(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Build price / volatility / technical / momentum features for one asset."""
    out = pd.DataFrame(index=df.index)
    close = df[f"{prefix}_close"]

    # --- Price-based indicators ---
    out[f"{prefix}_close"] = close
    out[f"{prefix}_ret_1d"] = close.pct_change(1)
    out[f"{prefix}_ret_3d"] = close.pct_change(3)
    out[f"{prefix}_ret_7d"] = close.pct_change(7)
    out[f"{prefix}_log_ret_1d"] = np.log(close / close.shift(1))
    for w in (5, 10, 20, 30):
        out[f"{prefix}_sma_{w}"] = close.rolling(w).mean()
        out[f"{prefix}_ema_{w}"] = close.ewm(span=w, adjust=False).mean()
        out[f"{prefix}_price_to_sma_{w}"] = close / out[f"{prefix}_sma_{w}"].replace(0, np.nan)

    # --- Volatility features ---
    for w in (5, 10, 20, 30):
        out[f"{prefix}_volatility_{w}d"] = close.pct_change().rolling(w).std()
        out[f"{prefix}_range_{w}d"] = close.rolling(w).max() - close.rolling(w).min()
    out[f"{prefix}_atr_14"] = close.diff().abs().rolling(14).mean()
    upper, lower, bb_width, pct_b = _bollinger(close)
    out[f"{prefix}_bb_width"] = bb_width
    out[f"{prefix}_bb_pctb"] = pct_b

    # --- Technical indicators ---
    out[f"{prefix}_rsi_14"] = _rsi(close, 14)
    macd_line, signal_line, hist = _macd(close)
    out[f"{prefix}_macd"] = macd_line
    out[f"{prefix}_macd_signal"] = signal_line
    out[f"{prefix}_macd_hist"] = hist
    out[f"{prefix}_bb_upper"] = upper
    out[f"{prefix}_bb_lower"] = lower

    # --- Momentum features ---
    for w in (3, 7, 14, 21):
        out[f"{prefix}_momentum_{w}d"] = close - close.shift(w)
    out[f"{prefix}_roc_10"] = close.pct_change(10) * 100

    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assemble the full raw feature matrix (~90 columns) from the
    synchronized btc/eth/btt price frame, then apply correlation
    filtering to reach the paper's 72-feature final set.
    """
    df = df.copy()

    btc_feats = _asset_block(df, "btc")
    eth_feats = _asset_block(df, "eth")
    btt_feats = _asset_block(df, "btt")

    # --- Cross-asset features (~12) ---
    cross = pd.DataFrame(index=df.index)
    cross["btc_eth_ratio"] = df["btc_close"] / df["eth_close"].replace(0, np.nan)
    cross["btc_btt_ratio"] = df["btc_close"] / df["btt_close"].replace(0, np.nan)
    cross["eth_btt_ratio"] = df["eth_close"] / df["btt_close"].replace(0, np.nan)
    cross["btc_eth_corr_20d"] = df["btc_close"].pct_change().rolling(20).corr(
        df["eth_close"].pct_change()
    )
    cross["btc_btt_corr_20d"] = df["btc_close"].pct_change().rolling(20).corr(
        df["btt_close"].pct_change()
    )
    cross["btc_eth_spread"] = df["btc_close"].pct_change() - df["eth_close"].pct_change()
    cross["btc_btt_spread"] = df["btc_close"].pct_change() - df["btt_close"].pct_change()
    cross["market_avg_ret"] = pd.concat(
        [df["btc_close"].pct_change(), df["eth_close"].pct_change(), df["btt_close"].pct_change()],
        axis=1,
    ).mean(axis=1)
    cross["btc_dominance_proxy"] = df["btc_close"] / (
        df["btc_close"] + df["eth_close"] + df["btt_close"]
    )
    cross["eth_dominance_proxy"] = df["eth_close"] / (
        df["btc_close"] + df["eth_close"] + df["btt_close"]
    )
    cross["btt_dominance_proxy"] = df["btt_close"] / (
        df["btc_close"] + df["eth_close"] + df["btt_close"]
    )
    cross["cross_asset_vol_avg"] = pd.concat(
        [
            df["btc_close"].pct_change().rolling(10).std(),
            df["eth_close"].pct_change().rolling(10).std(),
            df["btt_close"].pct_change().rolling(10).std(),
        ],
        axis=1,
    ).mean(axis=1)

    target_close = df["btc_close"].shift(-1)
    target_return = (target_close - df["btc_close"]) / df["btc_close"]
    targets = pd.DataFrame({"target_close": target_close, "target_return": target_return})

    features = pd.concat([df[["date"]], btc_feats, eth_feats, btt_feats, cross, targets], axis=1)

    features = features.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return features


def correlation_filter(features: pd.DataFrame, exclude=("date", "target_close", "target_return")) -> pd.DataFrame:
    """
    Drop one feature from every pair with |corr| > CORRELATION_THRESHOLD,
    reproducing the paper's 90 -> 72 feature reduction step.
    """
    cols = [c for c in features.columns if c not in exclude]
    corr = features[cols].corr().abs()

    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [
        col for col in upper.columns
        if any(upper[col] > config.CORRELATION_THRESHOLD)
    ]

    kept = [c for c in cols if c not in to_drop]
    result_cols = list(exclude) + kept
    return features[result_cols], kept


if __name__ == "__main__":
    from data_loader import load_and_synchronize

    df = load_and_synchronize()
    raw = build_features(df)
    print(f"Raw feature count (excl. date/target): {raw.shape[1] - 2}")

    filtered, kept_cols = correlation_filter(raw)
    print(f"Filtered feature count: {len(kept_cols)}")
