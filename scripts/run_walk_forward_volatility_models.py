"""Run purged expanding-window walk-forward volatility benchmark for NIFTY & BANKNIFTY."""

from pathlib import Path

import pandas as pd

from optionlab.volatility.models import run_walk_forward_volatility_suite


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data/processed/volatility/enriched_volatility_features.csv"
OUTPUT_DIR = ROOT / "data/processed/volatility_forecasts"

HORIZON_DAYS = 5
MIN_TRAIN_ROWS = 120
STEP_SIZE = 5


def main() -> None:
    dataset = pd.read_csv(INPUT_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    for symbol in ("NIFTY", "BANKNIFTY"):
        oos, summary = run_walk_forward_volatility_suite(
            dataset=dataset,
            underlying=symbol,
            horizon_days=HORIZON_DAYS,
            min_train_rows=MIN_TRAIN_ROWS,
            step_size=STEP_SIZE,
        )
        all_summaries.append(summary)

        oos_path = OUTPUT_DIR / f"{symbol.lower()}_walk_forward_{HORIZON_DAYS}d_forecasts.csv"
        oos.to_csv(oos_path, index=False)

        print(f"\n{'=' * 88}")
        print(
            f"{symbol} | Purged Walk-Forward ({HORIZON_DAYS}d RV) | "
            f"OOS days: {len(oos)} ({oos['trade_date'].min().date()} to {oos['trade_date'].max().date()})"
        )
        print(f"{'=' * 88}")
        print(
            summary[
                ["model", "mae", "rmse", "qlike", "r2", "mean_bias", "vrp_hit_rate"]
            ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
        )

    summary_path = OUTPUT_DIR / f"walk_forward_{HORIZON_DAYS}d_summary.csv"
    pd.concat(all_summaries, ignore_index=True).to_csv(summary_path, index=False)
    print(f"\nSaved summary to:\n{summary_path}")


if __name__ == "__main__":
    main()