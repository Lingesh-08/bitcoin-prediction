"""
Loads and time-synchronizes the three cryptocurrency datasets
(Bitcoin, Ethereum, BitTorrent) used in the paper.

Expected CSV schema for each file (typical of the Kaggle
"crypto-currencies-daily-prices" dataset):
    date, open, high, low, close, volume, market_cap

Only `date` and `close` (plus `volume` if present) are required by
this pipeline; extra columns are ignored safely.
"""

import pandas as pd
import numpy as np
import config


def _load_single(path: str, prefix: str) -> pd.DataFrame:
    """Load one crypto CSV, standardize columns, prefix them."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "date" not in df.columns:
        raise ValueError(f"{path} must contain a 'date' column")
    if "close" not in df.columns:
        raise ValueError(f"{path} must contain a 'close' column")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    keep = ["date", "close"]
    for optional in ("open", "high", "low", "volume"):
        if optional in df.columns:
            keep.append(optional)
    df = df[keep]

    rename_map = {c: f"{prefix}_{c}" for c in df.columns if c != "date"}
    df = df.rename(columns=rename_map)
    return df


def load_and_synchronize() -> pd.DataFrame:
    """
    Load BTC, ETH, BTT CSVs and inner-join them on date to produce the
    cross-asset synchronized dataset described in Table 1 of the paper
    (1,151 synced rows over Jan 2020 - Apr 2025 when using the same
    source data).
    """
    btc = _load_single(config.BTC_CSV, "btc")
    eth = _load_single(config.ETH_CSV, "eth")
    btt = _load_single(config.BTT_CSV, "btt")

    merged = btc.merge(eth, on="date", how="inner").merge(btt, on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)

    merged = merged[
        (merged["date"] >= pd.Timestamp(config.TRAIN_START))
    ].reset_index(drop=True)

    return merged


def train_val_test_split(df: pd.DataFrame, val_frac=0.15, test_frac=0.10):
    """
    Chronological (non-shuffled) split, required for time series.
    """
    n = len(df)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test

    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train:n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val:].reset_index(drop=True)
    return train_df, val_df, test_df


if __name__ == "__main__":
    data = load_and_synchronize()
    print(f"Synchronized dataset shape: {data.shape}")
    print(data.head())
