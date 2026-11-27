"""
OptionLab — Baseline Volatility Forecast Evaluation

Evaluates the historical-volatility baseline:
    baseline_forecast_H = rolling_vol_20d * sqrt(H)

Evaluation:
- Validation set
- Test set
- NIFTY and BANKNIFTY separately
- 5-day, 10-day and 20-day horizons

Metrics:
- MAE
- RMSE

The test set is used for evaluation only and must not be used for tuning.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "ml_dataset"

FULL_DATASET_PATH = DATA_DIR / "ml_dataset_full.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEST_PATH = DATA_DIR / "test.csv"

OUTPUT_DIR = DATA_DIR / "baseline_evaluation"

HORIZONS = [5, 10, 20]

SYMBOLS = ["NIFTY", "BANKNIFTY"]

KEY_COLUMNS = ["trade_date", "symbol"]


# ============================================================
# UTILITIES
# ============================================================

def calculate_metrics(
    actual: pd.Series,
    forecast: pd.Series,
) -> dict:

    errors = forecast - actual

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return {
        "observations": len(actual),
        "MAE": mae,
        "RMSE": rmse,
    }


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    print("=" * 80)
    print("LOADING DATA")
    print("=" * 80)

    full_data = pd.read_csv(FULL_DATASET_PATH)
    validation = pd.read_csv(VALIDATION_PATH)
    test = pd.read_csv(TEST_PATH)

    for dataset in [full_data, validation, test]:
        dataset["trade_date"] = pd.to_datetime(dataset["trade_date"])

    print(f"Full dataset: {len(full_data):,} rows")
    print(f"Validation:   {len(validation):,} rows")
    print(f"Test:        {len(test):,} rows")

    return full_data, validation, test


# ============================================================
# EVALUATION
# ============================================================

def evaluate_split(
    full_data: pd.DataFrame,
    split_data: pd.DataFrame,
    split_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    print("\n" + "=" * 80)
    print(f"EVALUATING {split_name.upper()} SET")
    print("=" * 80)

    # Use dates and symbols from the appropriate split.
    # This ensures we evaluate only observations belonging
    # to that chronological split.
    evaluation_data = split_data[KEY_COLUMNS].merge(
        full_data,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )

    detailed_results = []
    metric_results = []

    for symbol in SYMBOLS:

        symbol_data = evaluation_data[
            evaluation_data["symbol"] == symbol
        ].copy()

        for horizon in HORIZONS:

            target_column = f"future_realized_vol_{horizon}d"
            forecast_column = f"baseline_forecast_{horizon}d"

            required_columns = [
                target_column,
                forecast_column,
            ]

            valid_data = symbol_data.dropna(
                subset=required_columns
            ).copy()

            actual = valid_data[target_column]
            forecast = valid_data[forecast_column]

            metrics = calculate_metrics(actual, forecast)

            metric_row = {
                "split": split_name,
                "symbol": symbol,
                "horizon_days": horizon,
                **metrics,
            }

            metric_results.append(metric_row)

            detailed = valid_data[
                KEY_COLUMNS
            ].copy()

            detailed["split"] = split_name
            detailed["symbol"] = symbol
            detailed["horizon_days"] = horizon
            detailed["actual_realized_volatility"] = actual.values
            detailed["baseline_forecast"] = forecast.values
            detailed["forecast_error"] = (
                forecast.values - actual.values
            )
            detailed["absolute_error"] = np.abs(
                forecast.values - actual.values
            )
            detailed["squared_error"] = (
                forecast.values - actual.values
            ) ** 2

            detailed_results.append(detailed)

            print(
                f"{symbol:10s} | "
                f"{horizon:2d}-day | "
                f"N={metrics['observations']:3d} | "
                f"MAE={metrics['MAE']:.6f} | "
                f"RMSE={metrics['RMSE']:.6f}"
            )

    metrics_df = pd.DataFrame(metric_results)

    detailed_df = pd.concat(
        detailed_results,
        ignore_index=True,
    )

    return metrics_df, detailed_df


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    full_data, validation, test = load_data()

    validation_metrics, validation_details = evaluate_split(
        full_data,
        validation,
        "validation",
    )

    test_metrics, test_details = evaluate_split(
        full_data,
        test,
        "test",
    )

    all_metrics = pd.concat(
        [
            validation_metrics,
            test_metrics,
        ],
        ignore_index=True,
    )

    all_details = pd.concat(
        [
            validation_details,
            test_details,
        ],
        ignore_index=True,
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    metrics_path = OUTPUT_DIR / "baseline_metrics.csv"
    details_path = OUTPUT_DIR / "baseline_forecasts.csv"

    all_metrics.to_csv(
        metrics_path,
        index=False,
    )

    all_details.to_csv(
        details_path,
        index=False,
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("BASELINE EVALUATION SUMMARY")
    print("=" * 80)

    print(
        all_metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 80)
    print("SAVED OUTPUTS")
    print("=" * 80)

    print(f"Metrics:   {metrics_path}")
    print(f"Forecasts: {details_path}")

    print("\nBASELINE EVALUATION COMPLETE")


if __name__ == "__main__":
    main()