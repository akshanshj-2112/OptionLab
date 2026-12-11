
from pathlib import Path

import pandas as pd

from optionlab.volatility.forecasting import (
    evaluate_random_forest_forecast,
)


DATA_PATH = Path(
    "data/processed/historical_options/"
    "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

OUTPUT_DIR = Path(
    "data/processed/volatility_forecasts"
)

REQUIRED_COLUMNS = [
    "trade_date",
    "underlying",
    "underlying_price",
]


def main() -> None:
    print("Loading daily underlying-price data...")

    data = pd.read_csv(
        DATA_PATH,
        usecols=REQUIRED_COLUMNS,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for underlying in ("NIFTY", "BANKNIFTY"):
        print(f"\n--- {underlying} ---")

        result = evaluate_random_forest_forecast(
            data=data,
            underlying=underlying,
            forecast_horizon=5,
            test_fraction=0.20,
        )

        print(f"Training observations: {result.train_rows}")
        print(f"Test observations:     {result.test_rows}")
        print(f"Train ends:            {result.train_end_date.date()}")
        print(f"Test begins:           {result.test_start_date.date()}")

        print(
            "Random Forest MAE:    "
            f"{result.random_forest_mae:.6f}"
        )
        print(
            "Historical 20d MAE:   "
            f"{result.historical_baseline_mae:.6f}"
        )
        print(
            "Baseline MAE reduction: "
            f"{result.baseline_mae_reduction_pct:.2f}%"
        )

        output_path = OUTPUT_DIR / (
            f"{underlying.lower()}_rf_5day_forecasts.csv"
        )

        result.forecasts.to_csv(
            output_path,
            index=False,
        )

        print(f"Saved forecasts to: {output_path}")


if __name__ == "__main__":
    main()
