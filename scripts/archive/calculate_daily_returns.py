
"""
Calculate daily simple and log returns from the underlying-price dataset.

Input:
    data/processed/underlying_prices/daily_underlying_prices.csv

Output:
    data/processed/returns/daily_returns.csv

Returns are calculated separately for each underlying symbol.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "underlying_prices"
    / "daily_underlying_prices.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "returns"
)

OUTPUT_FILE = OUTPUT_DIR / "daily_returns.csv"


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def load_underlying_prices() -> pd.DataFrame:
    """Load and validate the basic structure of the underlying-price data."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "trade_date",
        "symbol",
        "underlying_price",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="raise",
    )

    df["underlying_price"] = pd.to_numeric(
        df["underlying_price"],
        errors="raise",
    )

    # Each index must have one observation per date.
    duplicate_keys = df.duplicated(
        subset=["trade_date", "symbol"]
    )

    if duplicate_keys.any():
        raise ValueError(
            "Duplicate trade_date + symbol combinations found."
        )

    # Prices must be positive for return calculations.
    if (df["underlying_price"] <= 0).any():
        raise ValueError(
            "Non-positive underlying prices found."
        )

    if df["underlying_price"].isna().any():
        raise ValueError(
            "Missing underlying prices found."
        )

    # Sort chronologically within each underlying.
    df = df.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------
# Return calculations
# ---------------------------------------------------------------------

def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple and logarithmic returns."""

    # Previous observation's price for the same index.
    df["previous_price"] = (
        df.groupby("symbol")["underlying_price"]
        .shift(1)
    )

    # Simple return:
    # (P_t - P_(t-1)) / P_(t-1)
    df["simple_return"] = (
        df["underlying_price"] / df["previous_price"]
    ) - 1

    # Log return:
    # ln(P_t / P_(t-1))
    df["log_return"] = np.log(
        df["underlying_price"] / df["previous_price"]
    )

    return df


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_returns(df: pd.DataFrame) -> None:
    """Perform basic validation on calculated returns."""

    print("\n" + "=" * 70)
    print("RETURN DATA VALIDATION")
    print("=" * 70)

    print(f"Total rows: {len(df)}")

    print("\nRows by symbol:")
    print(df.groupby("symbol").size())

    print("\nDate range:")
    print(
        df["trade_date"].min().date(),
        "to",
        df["trade_date"].max().date(),
    )

    print("\nDuplicate date-symbol keys:")
    print(
        df.duplicated(
            subset=["trade_date", "symbol"]
        ).sum()
    )

    print("\nMissing simple returns:")
    print(df["simple_return"].isna().sum())

    print("\nMissing log returns:")
    print(df["log_return"].isna().sum())

    print("\nExpected missing returns:")
    print(
        "One initial observation per symbol "
        "because no previous price exists."
    )

    print("\nReturn calculation checks:")

    valid_returns = df.dropna(
        subset=["simple_return", "log_return"]
    )

    # Simple and log returns should be related by:
    # log_return = ln(1 + simple_return)
    expected_log_returns = np.log1p(
        valid_returns["simple_return"]
    )

    differences = (
        valid_returns["log_return"]
        - expected_log_returns
    ).abs()

    print(
        "Maximum difference between calculated log returns "
        "and ln(1 + simple returns):",
        differences.max(),
    )

    if not np.allclose(
        valid_returns["log_return"],
        expected_log_returns,
        atol=1e-12,
    ):
        raise ValueError(
            "Return consistency check failed."
        )

    print("\nValidation completed successfully.")


# ---------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 70)
    print("OPTIONLAB — DAILY RETURN CALCULATION")
    print("=" * 70)

    print("\nLoading underlying-price dataset...")

    df = load_underlying_prices()

    print(f"Loaded {len(df)} observations.")

    print("\nCalculating returns...")

    df = calculate_returns(df)

    # Arrange columns in a clear order.
    output_columns = [
        "trade_date",
        "symbol",
        "underlying_price",
        "previous_price",
        "simple_return",
        "log_return",
    ]

    # Preserve any additional source columns after our main columns.
    additional_columns = [
        column
        for column in df.columns
        if column not in output_columns
    ]

    df = df[
        output_columns + additional_columns
    ]

    validate_returns(df)

    # Create output directory if necessary.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save dataset.
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        float_format="%.10f",
    )

    print("\n" + "=" * 70)
    print("OUTPUT")
    print("=" * 70)

    print(f"Saved to: {OUTPUT_FILE}")

    print("\nFirst 10 observations:")
    print(
        df.head(10).to_string(index=False)
    )

    print("\nLast 10 observations:")
    print(
        df.tail(10).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("RETURN CALCULATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
