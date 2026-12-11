"""Build and inspect the annualized HAR-RV + option-chain IV feature dataset."""

from pathlib import Path

import pandas as pd

from optionlab.volatility.features import (
    ALL_FEATURE_COLUMNS,
    build_enriched_volatility_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    ROOT
    / "data/processed/historical_options/"
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)
OUTPUT_PATH = ROOT / "data/processed/volatility/enriched_volatility_features.csv"


def main() -> None:
    print("Loading historical option-chain data...")
    columns = [
        "trade_date", "underlying", "expiry_date", "actual_expiry_date",
        "strike", "option_type", "contract_symbol", "close", "volume",
        "lot_size", "underlying_price", "is_traded", "has_valid_ohlc",
    ]
    market_data = pd.read_csv(DATA_PATH, usecols=columns)

    frames = []
    for symbol in ("NIFTY", "BANKNIFTY"):
        print(f"\nExtracting HAR-RV + IV features for {symbol}...")
        df = build_enriched_volatility_dataset(market_data, underlying=symbol)
        frames.append(df)

        valid_model_rows = df.dropna(subset=ALL_FEATURE_COLUMNS + ["target_rv_5d"])
        print(f"  Total days: {len(df)} | Complete feature+target rows: {len(valid_model_rows)}")
        print(f"  Date range: {df['trade_date'].min().date()} to {df['trade_date'].max().date()}")

        corr = (
            valid_model_rows[ALL_FEATURE_COLUMNS + ["target_rv_5d"]]
            .corr()["target_rv_5d"]
            .drop("target_rv_5d")
            .sort_values(ascending=False)
        )
        print("  Top correlations with target_rv_5d:")
        for feat, val in corr.head(6).items():
            print(f"    {feat:18s}: {val:+.3f}")

    combined = pd.concat(frames, ignore_index=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved enriched dataset ({len(combined)} rows) to:\n{OUTPUT_PATH}")


if __name__ == "__main__":
    main()