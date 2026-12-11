
from pathlib import Path

import pandas as pd

from optionlab.volatility.forecasting import (
    evaluate_random_forest_forecast,
)


DATA_PATH = Path(
    "data/processed/historical_options/"
    "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

OUTPUT_PATH = Path(
    "data/processed/volatility_forecasts/"
    "one_session_volatility_evaluation.csv"
)

UNDERLYINGS = ["NIFTY", "BANKNIFTY"]
FORECAST_HORIZON = 1


def load_data() -> pd.DataFrame:
    """Load the market data required for volatility forecasting."""
    columns = [
        "trade_date",
        "underlying",
        "underlying_price",
    ]

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(
        DATA_PATH,
        usecols=columns,
        parse_dates=["trade_date"],
    )

    return data


def main() -> None:
    print("Loading historical market data...")
    data = load_data()

    all_forecasts = []

    for underlying in UNDERLYINGS:
        print(f"\nEvaluating {underlying}...")
        result = evaluate_random_forest_forecast(
            data=data,
            underlying=underlying,
            forecast_horizon=FORECAST_HORIZON,
            test_fraction=0.20,
        )

        print(f"Training observations: {result.train_rows}")
        print(f"Test observations:     {result.test_rows}")
        print(f"Training end date:     {result.train_end_date.date()}")
        print(f"Test start date:       {result.test_start_date.date()}")

        print(
            f"Random Forest MAE:     "
            f"{result.random_forest_mae:.6f}"
        )
        print(
            f"Historical baseline:   "
            f"{result.historical_baseline_mae:.6f}"
        )
        print(
            f"Baseline MAE reduction:"
            f" {result.baseline_mae_reduction_pct:.2f}%"
        )

        forecasts = result.forecasts.copy()
        forecasts.insert(0, "underlying", underlying)
        all_forecasts.append(forecasts)

    combined = pd.concat(
        all_forecasts,
        ignore_index=True,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(f"\nSaved forecast evaluation to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
