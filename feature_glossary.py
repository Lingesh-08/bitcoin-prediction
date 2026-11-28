"""
Prints a full glossary of every feature the model actually uses:
category, name, a plain-language description of what it measures, and
a real sample value from YOUR data (not a made-up example) -- so you
can open your own CSV / the printed table side by side and see exactly
what each of the ~85-90 columns means.

Usage:
    python feature_glossary.py
"""

import os
import pandas as pd
import config
from data_loader import load_and_synchronize
from feature_engineering import build_features, correlation_filter

DESCRIPTIONS = {
    # --- price-based ---
    "close": "The asset's closing price that day.",
    "ret_1d": "1-day return: % price change vs. yesterday.",
    "ret_3d": "3-day return: % price change vs. 3 days ago.",
    "ret_7d": "7-day return: % price change vs. 7 days ago.",
    "log_ret_1d": "1-day log return -- like ret_1d but log-scaled, a common choice in finance because it makes gains/losses more symmetric.",
    "sma_{w}": "Simple moving average over the last {w} days -- the plain average price.",
    "ema_{w}": "Exponential moving average over ~{w} days -- like sma but weights recent days more heavily.",
    "price_to_sma_{w}": "Current price divided by its {w}-day moving average -- >1 means price is above its recent trend, <1 means below.",
    # --- volatility ---
    "volatility_{w}d": "Standard deviation of daily returns over the last {w} days -- how choppy/calm the market has been.",
    "range_{w}d": "Highest minus lowest price over the last {w} days -- total price range traveled.",
    "atr_14": "Average True Range (14-day) -- average size of daily price swings, a standard volatility measure.",
    "bb_width": "Bollinger Band width -- how wide the volatility band around price currently is.",
    "bb_pctb": "Where price currently sits within its Bollinger Band, from 0 (band bottom) to 1 (band top).",
    "bb_upper": "Upper Bollinger Band line (moving average + 2 std devs).",
    "bb_lower": "Lower Bollinger Band line (moving average - 2 std devs).",
    # --- technical indicators ---
    "rsi_14": "Relative Strength Index (14-day) -- 0-100 scale; traditionally >70 = 'overbought', <30 = 'oversold'.",
    "macd": "MACD line -- difference between fast (12-day) and slow (26-day) exponential averages; tracks momentum shifts.",
    "macd_signal": "9-day exponential average of the MACD line itself -- used to spot MACD crossovers.",
    "macd_hist": "MACD line minus its signal line -- the 'histogram', shows momentum accelerating or fading.",
    # --- momentum ---
    "momentum_{w}d": "Simple price change over the last {w} days (in price units, not %).",
    "roc_10": "Rate of Change over 10 days, as a percentage.",
}

CROSS_ASSET_DESCRIPTIONS = {
    "btc_eth_ratio": "BTC price / ETH price -- relative valuation between the two.",
    "btc_btt_ratio": "BTC price / BTT price -- relative valuation between the two.",
    "eth_btt_ratio": "ETH price / BTT price -- relative valuation between the two.",
    "btc_eth_corr_20d": "20-day rolling correlation between BTC's and ETH's daily returns -- are they currently moving together or diverging?",
    "btc_btt_corr_20d": "20-day rolling correlation between BTC's and BTT's daily returns.",
    "btc_eth_spread": "BTC's daily return minus ETH's daily return -- which one is currently outperforming.",
    "btc_btt_spread": "BTC's daily return minus BTT's daily return.",
    "market_avg_ret": "Average daily return across all three assets -- a rough 'market mood' signal.",
    "btc_dominance_proxy": "BTC's price as a share of (BTC+ETH+BTT) combined -- a simple dominance proxy (not the real market-cap dominance metric, since we only have 3 assets here).",
    "eth_dominance_proxy": "ETH's equivalent share.",
    "btt_dominance_proxy": "BTT's equivalent share.",
    "cross_asset_vol_avg": "Average of all three assets' 10-day volatility -- overall market choppiness.",
}


def _describe(colname: str) -> str:
    if colname in CROSS_ASSET_DESCRIPTIONS:
        return CROSS_ASSET_DESCRIPTIONS[colname]

    parts = colname.split("_", 1)
    if len(parts) != 2:
        return "(no description available)"
    asset, rest = parts
    if asset not in ("btc", "eth", "btt"):
        return "(no description available)"

    for pattern, desc in DESCRIPTIONS.items():
        if "{w}" in pattern:
            prefix, suffix = pattern.split("{w}")
            if rest.startswith(prefix) and rest.endswith(suffix) and rest != pattern:
                window = rest[len(prefix):len(rest) - len(suffix)] if suffix else rest[len(prefix):]
                if window.isdigit():
                    return desc.format(w=window)
        elif rest == pattern:
            return desc
    return "(no description available)"


def _category(colname: str) -> str:
    if colname in CROSS_ASSET_DESCRIPTIONS:
        return "cross-asset"
    for key in ("volatility", "range", "atr", "bb_"):
        if key in colname:
            return "volatility"
    for key in ("rsi", "macd"):
        if key in colname:
            return "technical"
    for key in ("momentum", "roc"):
        if key in colname:
            return "momentum"
    return "price-based"


def print_glossary():
    print("Loading your data and building the real feature set...\n")
    raw = load_and_synchronize()
    feats = build_features(raw)
    filtered, kept_cols = correlation_filter(feats)

    sample_row = filtered.iloc[-1]  # most recent row, real values from YOUR data

    rows = []
    for col in kept_cols:
        rows.append({
            "feature": col,
            "category": _category(col),
            "description": _describe(col),
            "sample_value (most recent row)": round(float(sample_row[col]), 6),
        })

    df = pd.DataFrame(rows).sort_values(["category", "feature"]).reset_index(drop=True)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_colwidth", 80)
    pd.set_option("display.width", 160)

    print(f"Final feature count: {len(kept_cols)}\n")
    for cat in ["price-based", "volatility", "technical", "momentum", "cross-asset"]:
        sub = df[df["category"] == cat]
        if len(sub) == 0:
            continue
        print(f"\n=== {cat.upper()} ({len(sub)} features) ===")
        print(sub[["feature", "description", "sample_value (most recent row)"]].to_string(index=False))

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    xlsx_path = os.path.join(config.OUTPUT_DIR, "feature_glossary.xlsx")

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        # "All features" sheet first, then one sheet per category -- lets
        # you either scan everything at once or focus on one category tab.
        df.to_excel(writer, sheet_name="All Features", index=False)
        for cat in ["price-based", "volatility", "technical", "momentum", "cross-asset"]:
            sub = df[df["category"] == cat]
            if len(sub) == 0:
                continue
            sheet_name = cat.replace("-", " ").title()[:31]  # Excel sheet names cap at 31 chars
            sub.drop(columns=["category"]).to_excel(writer, sheet_name=sheet_name, index=False)

        # Auto-fit column widths on every sheet -- default Excel column
        # widths truncate the longer description text otherwise.
        for sheet in writer.sheets.values():
            for col_cells in sheet.columns:
                max_len = max((len(str(c.value)) for c in col_cells if c.value is not None), default=10)
                col_letter = col_cells[0].column_letter
                sheet.column_dimensions[col_letter].width = min(max_len + 2, 90)

    print(f"\n\nSaved to {xlsx_path} -- open directly in Excel. It has one "
          f"sheet with everything plus a separate tab per category. Also "
          f"saved a plain CSV version to {os.path.join(config.OUTPUT_DIR, 'feature_glossary.csv')} "
          f"if you'd rather load it into pandas/another tool.")
    df.to_csv(os.path.join(config.OUTPUT_DIR, "feature_glossary.csv"), index=False)


if __name__ == "__main__":
    print_glossary()
