
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from optionlab.volatility.forecasting import (
    BASELINE_COLUMN,
    FEATURE_COLUMNS,
    build_volatility_dataset,
)


DATA_PATH = Path(
    "data/processed/historical_options/"
    "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

OUTPUT_PATH = Path(
    "data/processed/volatility_forecasts/"
    "walk_forward_one_session_forecasts.csv"
)

UNDERLYINGS = ["NIFTY", "BANKNIFTY"]

FORECAST_HORIZON = 1
INITIAL_TRAIN_SIZE = 200
RETRAIN_EVERY = 20


FORECAST_COLUMNS = {
    "Random Forest": "random_forest_forecast",
    "HV5": "historical_volatility_5d",
    "HV10": "historical_volatility_10d",
    "HV20": "historical_volatility_20d",
}


def load_data() -> pd.DataFrame:
    """Load market data required by the volatility feature builder."""
    columns = [
        "trade_date",
        "underlying",
        "underlying_price",
    ]

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(
        DATA_PATH,
        usecols=columns,
        parse_dates=["trade_date"],
    )


def create_model() -> RandomForestRegressor:
    """Create a reproducible Random Forest model."""
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )


def evaluate_underlying(
    data: pd.DataFrame,
    underlying: str,
) -> pd.DataFrame:
    """Run expanding-window walk-forward evaluation."""
    dataset = build_volatility_dataset(
        data=data,
        underlying=underlying,
        forecast_horizon=FORECAST_HORIZON,
    ).reset_index(drop=True)

    if len(dataset) <= INITIAL_TRAIN_SIZE:
        raise ValueError(
            f"Not enough observations for {underlying}: "
            f"{len(dataset)}"
        )

    forecasts = []
    block_number = 0

    for block_start in range(
        INITIAL_TRAIN_SIZE,
        len(dataset),
        RETRAIN_EVERY,
    ):
        block_end = min(
            block_start + RETRAIN_EVERY,
            len(dataset),
        )

        # Purge training rows whose future target window
        # could overlap the forecast block.
        train_end_index = (
            block_start - FORECAST_HORIZON
        )

        if train_end_index < 50:
            continue

        train = dataset.iloc[:train_end_index]
        test = dataset.iloc[block_start:block_end]

        model = create_model()

        model.fit(
            train[FEATURE_COLUMNS],
            train["target_future_volatility"],
        )

        predictions = model.predict(
            test[FEATURE_COLUMNS]
        )

        block_number += 1

        for row_index, prediction in zip(
            test.index,
            predictions,
        ):
            row = dataset.iloc[row_index]

            actual = float(
                row["target_future_volatility"]
            )

            rf_prediction = float(prediction)

            hv5 = float(
                row["historical_volatility_5d"]
            )

            hv10 = float(
                row["historical_volatility_10d"]
            )

            hv20 = float(
                row["historical_volatility_20d"]
            )

            # Preserve the original baseline columns
            # for compatibility with earlier analysis scripts.
            baseline = float(
                row[BASELINE_COLUMN]
            )

            forecasts.append(
                {
                    "underlying": underlying,
                    "block": block_number,
                    "trade_date": row["trade_date"],
                    "actual_future_volatility": actual,

                    "random_forest_forecast": rf_prediction,

                    "historical_volatility_5d": hv5,
                    "historical_volatility_10d": hv10,
                    "historical_volatility_20d": hv20,

                    # Existing baseline fields.
                    "historical_volatility_baseline": baseline,

                    "rf_absolute_error": abs(
                        actual - rf_prediction
                    ),

                    "baseline_absolute_error": abs(
                        actual - baseline
                    ),

                    "training_rows": len(train),

                    "training_end_date": train[
                        "trade_date"
                    ].iloc[-1],
                }
            )

    return pd.DataFrame(forecasts)


def print_summary(
    forecasts: pd.DataFrame,
    underlying: str,
) -> None:
    """Compare RF and historical volatility forecasts."""
    actual = forecasts[
        "actual_future_volatility"
    ]

    results = []

    for name, column in FORECAST_COLUMNS.items():
        mae = mean_absolute_error(
            actual,
            forecasts[column],
        )

        results.append(
            {
                "forecast": name,
                "mae": mae,
            }
        )

    summary = pd.DataFrame(results)

    hv20_mae = summary.loc[
        summary["forecast"] == "HV20",
        "mae",
    ].iloc[0]

    summary["improvement_vs_HV20_pct"] = (
        (hv20_mae - summary["mae"])
        / hv20_mae
        * 100.0
        if hv20_mae > 0
        else 0.0
    )

    summary = summary.sort_values(
        "mae"
    ).reset_index(drop=True)

    print(
        f"\n=== {underlying} walk-forward results ==="
    )

    print(
        f"Forecast observations: {len(forecasts)}"
    )

    print(
        f"Forecast blocks: "
        f"{forecasts['block'].nunique()}"
    )

    print("\nOverall forecast comparison:")

    print(
        summary.to_string(
            index=False,
            formatters={
                "mae": "{:.6f}".format,
                "improvement_vs_HV20_pct": "{:+.2f}%".format,
            },
        )
    )

    print("\nPer-block comparison:")

    block_rows = []

    for block, group in forecasts.groupby("block"):
        actual_block = group[
            "actual_future_volatility"
        ]

        row = {
            "block": block,
            "start_date": group[
                "trade_date"
            ].min().date(),
            "end_date": group[
                "trade_date"
            ].max().date(),
        }

        for name, column in FORECAST_COLUMNS.items():
            row[f"{name}_MAE"] = mean_absolute_error(
                actual_block,
                group[column],
            )

        block_rows.append(row)

    block_summary = pd.DataFrame(block_rows)

    print(
        block_summary.to_string(
            index=False,
            formatters={
                column: "{:.5f}".format
                for column in block_summary.columns
                if column.endswith("_MAE")
            },
        )
    )


def main() -> None:
    print("Loading historical market data...")
    data = load_data()

    all_forecasts = []

    for underlying in UNDERLYINGS:
        print(
            f"\nRunning walk-forward evaluation "
            f"for {underlying}..."
        )

        forecasts = evaluate_underlying(
            data=data,
            underlying=underlying,
        )

        if forecasts.empty:
            raise ValueError(
                f"No forecasts generated for {underlying}"
            )

        print_summary(
            forecasts=forecasts,
            underlying=underlying,
        )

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

    print(
        f"\nSaved forecasts to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
