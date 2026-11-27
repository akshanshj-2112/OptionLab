"""
Calculate future realized volatility targets from daily log returns.

Targets:
- Future 5-trading-day realized volatility
- Future 10-trading-day realized volatility
- Future 20-trading-day realized volatility

Definition:
Future realized volatility = sqrt(sum of future squared log returns)

These are cumulative horizon volatility targets.
They are not annualized.

Future returns are used ONLY to construct the targets.
They must not be used as model features.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "returns"
    / "daily_returns.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "volatility"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "future_realized_volatility.csv"
)


# ---------------------------------------------------------
# 2. Configuration
# ---------------------------------------------------------

FORECAST_HORIZONS = [5, 10, 20]

REQUIRED_COLUMNS = [
    "trade_date",
    "symbol",
    "log_return",
]


# ---------------------------------------------------------
# 3. Load and validate input data
# ---------------------------------------------------------

def load_data() -> pd.DataFrame:

    print("Loading daily returns dataset...")

    df = pd.read_csv(INPUT_FILE)

    # Check required columns.
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert dates.
    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="coerce",
    )

    if df["trade_date"].isna().any():
        raise ValueError(
            "Invalid or missing trade dates found."
        )

    # Check duplicate symbol-date observations.
    duplicate_count = df.duplicated(
        subset=["symbol", "trade_date"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate "
            "symbol-date observations."
        )

    # Check infinite log returns.
    infinite_returns = np.isinf(
        df["log_return"]
    ).sum()

    if infinite_returns > 0:
        raise ValueError(
            f"Found {infinite_returns} infinite log returns."
        )

    # Missing returns are expected for the first
    # observation of each symbol.
    missing_returns = (
        df["log_return"].isna().sum()
    )

    print(f"Loaded {len(df)} observations.")

    print(
        f"Missing log returns: {missing_returns}"
    )

    return df


# ---------------------------------------------------------
# 4. Calculate future realized volatility targets
# ---------------------------------------------------------

def calculate_future_realized_volatility(
    df: pd.DataFrame,
) -> pd.DataFrame:

    print(
        "\nCalculating future realized "
        "volatility targets..."
    )

    # Ensure chronological ordering.
    df = df.sort_values(
        ["symbol", "trade_date"]
    ).copy()

    # Initialize target columns.
    for horizon in FORECAST_HORIZONS:

        target_column = (
            f"future_realized_vol_{horizon}d"
        )

        df[target_column] = np.nan

    # Process each symbol independently.
    for symbol in df["symbol"].unique():

        symbol_mask = (
            df["symbol"] == symbol
        )

        symbol_data = df.loc[
            symbol_mask
        ].copy()

        log_returns = (
            symbol_data["log_return"]
        )

        # We calculate each future horizon separately.
        for horizon in FORECAST_HORIZONS:

            target_column = (
                f"future_realized_vol_{horizon}d"
            )

            # At date t:
            #
            # shift(-1) = return at t+1
            # shift(-2) = return at t+2
            # ...
            # shift(-horizon) = return at t+horizon
            #
            # We square each future return,
            # sum them, and take the square root.

            future_squared_returns = []

            for step in range(
                1,
                horizon + 1,
            ):

                future_return = (
                    log_returns.shift(-step)
                )

                future_squared_return = (
                    future_return ** 2
                )

                future_squared_returns.append(
                    future_squared_return
                )

            future_realized_variance = (
                sum(future_squared_returns)
            )

            future_realized_volatility = (
                np.sqrt(
                    future_realized_variance
                )
            )

            # Assign calculated targets back
            # to the original dataframe.
            df.loc[
                symbol_mask,
                target_column,
            ] = (
                future_realized_volatility.values
            )

    return df


# ---------------------------------------------------------
# 5. Validate targets
# ---------------------------------------------------------

def validate_results(
    df: pd.DataFrame,
) -> None:

    print(
        "\nValidating future realized "
        "volatility targets..."
    )

    for horizon in FORECAST_HORIZONS:

        target_column = (
            f"future_realized_vol_{horizon}d"
        )

        valid_count = (
            df[target_column]
            .notna()
            .sum()
        )

        missing_count = (
            df[target_column]
            .isna()
            .sum()
        )

        negative_count = (
            df[target_column] < 0
        ).sum()

        infinite_count = (
            np.isinf(
                df[target_column]
            ).sum()
        )

        if negative_count > 0:
            raise ValueError(
                f"Negative values found in "
                f"{target_column}."
            )

        if infinite_count > 0:
            raise ValueError(
                f"Infinite values found in "
                f"{target_column}."
            )

        print(
            f"\n{target_column}"
        )

        print(
            f"Valid observations: "
            f"{valid_count}"
        )

        print(
            f"Missing observations: "
            f"{missing_count}"
        )

    print(
        "\nValidation completed."
    )


# ---------------------------------------------------------
# 6. Save output dataset
# ---------------------------------------------------------

def save_data(
    df: pd.DataFrame,
) -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"\nDataset saved to:\n{OUTPUT_FILE}"
    )


# ---------------------------------------------------------
# 7. Display summary
# ---------------------------------------------------------

def display_summary(
    df: pd.DataFrame,
) -> None:

    print(
        "\n"
        + "=" * 65
    )

    print(
        "FUTURE REALIZED VOLATILITY SUMMARY"
    )

    print(
        "=" * 65
    )

    for symbol in df["symbol"].unique():

        symbol_data = df[
            df["symbol"] == symbol
        ]

        print(
            f"\n{symbol}"
        )

        print(
            "-" * 50
        )

        for horizon in FORECAST_HORIZONS:

            target_column = (
                f"future_realized_vol_{horizon}d"
            )

            valid_values = (
                symbol_data[target_column]
                .dropna()
            )

            if len(valid_values) == 0:
                continue

            print(
                f"\nFuture {horizon}-day "
                f"realized volatility:"
            )

            print(
                f"Mean:   "
                f"{valid_values.mean():.6f}"
            )

            print(
                f"Median: "
                f"{valid_values.median():.6f}"
            )

            print(
                f"Minimum: "
                f"{valid_values.min():.6f}"
            )

            print(
                f"Maximum: "
                f"{valid_values.max():.6f}"
            )

    print(
        "\n"
        + "=" * 65
    )


# ---------------------------------------------------------
# 8. Main execution
# ---------------------------------------------------------

def main():

    df = load_data()

    df = calculate_future_realized_volatility(
        df
    )

    validate_results(
        df
    )

    save_data(
        df
    )

    display_summary(
        df
    )


if __name__ == "__main__":
    main()