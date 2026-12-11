"""
Calculate rolling historical volatility from daily log returns.

Windows:
- 5 trading days
- 10 trading days
- 20 trading days

Volatility is measured using the standard deviation of log returns.
Results are daily-scale volatility, not annualized volatility.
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

OUTPUT_FILE = OUTPUT_DIR / "rolling_volatility.csv"


# ---------------------------------------------------------
# 2. Configuration
# ---------------------------------------------------------

ROLLING_WINDOWS = [5, 10, 20]

REQUIRED_COLUMNS = [
    "trade_date",
    "symbol",
    "log_return",
]


# ---------------------------------------------------------
# 3. Load and validate data
# ---------------------------------------------------------

def load_data() -> pd.DataFrame:

    print("Loading daily returns dataset...")

    df = pd.read_csv(INPUT_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="coerce",
    )

    if df["trade_date"].isna().any():
        raise ValueError(
            "Invalid or missing trade dates found."
        )

    duplicate_count = df.duplicated(
        subset=["symbol", "trade_date"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate "
            "symbol-date observations."
        )

    infinite_returns = np.isinf(
        df["log_return"]
    ).sum()

    if infinite_returns > 0:
        raise ValueError(
            f"Found {infinite_returns} infinite log returns."
        )

    print(f"Loaded {len(df)} observations.")

    print(
        f"Missing log returns: "
        f"{df['log_return'].isna().sum()}"
    )

    return df


# ---------------------------------------------------------
# 4. Calculate rolling volatility
# ---------------------------------------------------------

def calculate_rolling_volatility(
    df: pd.DataFrame,
) -> pd.DataFrame:

    print("\nCalculating rolling volatility...")

    df = df.sort_values(
        ["symbol", "trade_date"]
    ).copy()

    for window in ROLLING_WINDOWS:

        column_name = (
            f"rolling_vol_{window}d"
        )

        df[column_name] = np.nan

    for symbol in df["symbol"].unique():

        symbol_mask = (
            df["symbol"] == symbol
        )

        symbol_data = df.loc[
            symbol_mask
        ].copy()

        for window in ROLLING_WINDOWS:

            column_name = (
                f"rolling_vol_{window}d"
            )

            rolling_volatility = (
                symbol_data["log_return"]
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .std()
            )

            df.loc[
                symbol_mask,
                column_name,
            ] = rolling_volatility.values

    return df


# ---------------------------------------------------------
# 5. Validate calculated results
# ---------------------------------------------------------

def validate_results(
    df: pd.DataFrame,
) -> None:

    print("\nValidating rolling volatility...")

    for window in ROLLING_WINDOWS:

        column_name = (
            f"rolling_vol_{window}d"
        )

        negative_values = (
            df[column_name] < 0
        ).sum()

        if negative_values > 0:
            raise ValueError(
                f"Negative values found in "
                f"{column_name}."
            )

        infinite_values = np.isinf(
            df[column_name]
        ).sum()

        if infinite_values > 0:
            raise ValueError(
                f"Infinite values found in "
                f"{column_name}."
            )

        print(
            f"{column_name}: "
            f"{df[column_name].notna().sum()} "
            f"valid observations"
        )

    print("Validation completed.")


# ---------------------------------------------------------
# 6. Save dataset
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

    print("\n" + "=" * 60)
    print("ROLLING VOLATILITY SUMMARY")
    print("=" * 60)

    for symbol in df["symbol"].unique():

        symbol_data = df[
            df["symbol"] == symbol
        ]

        print(f"\n{symbol}")
        print("-" * 40)

        for window in ROLLING_WINDOWS:

            column_name = (
                f"rolling_vol_{window}d"
            )

            valid_values = (
                symbol_data[column_name]
                .dropna()
            )

            if len(valid_values) == 0:
                continue

            print(
                f"\n{window}-day rolling volatility:"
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

    print("\n" + "=" * 60)


# ---------------------------------------------------------
# 8. Main execution
# ---------------------------------------------------------

def main():

    df = load_data()

    df = calculate_rolling_volatility(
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