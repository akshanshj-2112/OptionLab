
from pathlib import Path

import pandas as pd

from optionlab.volatility.entry_forecast import (
    forecast_volatility_at_date,
)


DATA_PATH = Path(
    "data/processed/historical_options/"
    "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

ENTRY_DATE = "2026-11-20"

REQUIRED_COLUMNS = [
    "trade_date",
    "underlying",
    "underlying_price",
]


def main() -> None:
    print(f"Forecasting volatility as of {ENTRY_DATE}...")

    data = pd.read_csv(
        DATA_PATH,
        usecols=REQUIRED_COLUMNS,
    )

    for underlying in ("NIFTY", "BANKNIFTY"):
        result = forecast_volatility_at_date(
            data=data,
            underlying=underlying,
            forecast_date=ENTRY_DATE,
            forecast_horizon=5,
        )

        print(f"\n--- {result.underlying} ---")
        print(f"Forecast date:                {result.forecast_date.date()}")
        print(f"Training observations:        {result.training_observations}")
        print(
            "Last training feature date:  "
            f"{result.training_last_feature_date.date()}"
        )
        print(
            "Training target end date:    "
            f"{result.training_target_end_date.date()}"
        )
        print(
            "Forecast next 5-day vol:     "
            f"{result.forecast:.6f}"
        )


if __name__ == "__main__":
    main()
