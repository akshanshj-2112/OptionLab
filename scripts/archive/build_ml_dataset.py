
"""
Build the ML dataset for OptionLab.

Features:
    Information available on or before trade_date.

Targets:
    Future realized volatility over 5, 10 and 20 observations.

Important:
    Future realized volatility columns are labels only.
    They must never be included in the model feature matrix.
"""

from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RETURNS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "returns"
    / "daily_returns.csv"
)

ROLLING_VOL_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "volatility"
    / "rolling_volatility.csv"
)

FUTURE_RV_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "volatility"
    / "future_realized_volatility.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ml"
OUTPUT_FILE = OUTPUT_DIR / "ml_dataset.csv"


# ---------------------------------------------------------------------------
# Feature and target definitions
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    "log_return",
    "simple_return",
    "rolling_vol_5d",
    "rolling_vol_10d",
    "rolling_vol_20d",
    "rolling_mean_return_5d",
    "rolling_mean_return_10d",
    "rolling_mean_return_20d",
    "rolling_abs_return_5d",
    "rolling_abs_return_10d",
]

TARGET_COLUMNS = [
    "future_realized_vol_5d",
    "future_realized_vol_10d",
    "future_realized_vol_20d",
]

KEY_COLUMNS = ["trade_date", "symbol"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three existing datasets."""

    print("Loading source datasets...")

    returns = pd.read_csv(RETURNS_FILE)
    rolling_vol = pd.read_csv(ROLLING_VOL_FILE)
    future_rv = pd.read_csv(FUTURE_RV_FILE)

    for df in (returns, rolling_vol, future_rv):
        df["trade_date"] = pd.to_datetime(df["trade_date"])

    print(f"Returns dataset: {returns.shape}")
    print(f"Rolling volatility dataset: {rolling_vol.shape}")
    print(f"Future RV dataset: {future_rv.shape}")

    return returns, rolling_vol, future_rv


# ---------------------------------------------------------------------------
# Integrity checks
# ---------------------------------------------------------------------------

def validate_keys(
    returns: pd.DataFrame,
    rolling_vol: pd.DataFrame,
    future_rv: pd.DataFrame,
) -> None:
    """Validate merge keys and dataset consistency."""

    print("\nValidating source datasets...")

    datasets = {
        "Returns": returns,
        "Rolling Volatility": rolling_vol,
        "Future RV Targets": future_rv,
    }

    key_sets = {}

    for name, df in datasets.items():

        missing_keys = df[KEY_COLUMNS].isna().any(axis=1).sum()

        duplicate_keys = df.duplicated(KEY_COLUMNS).sum()

        if missing_keys > 0:
            raise ValueError(
                f"{name} contains {missing_keys} rows with missing keys."
            )

        if duplicate_keys > 0:
            raise ValueError(
                f"{name} contains {duplicate_keys} duplicate date-symbol keys."
            )

        key_sets[name] = set(
            zip(df["trade_date"], df["symbol"])
        )

        print(f"{name}:")
        print(f"  Rows: {len(df)}")
        print(f"  Duplicate keys: {duplicate_keys}")
        print(f"  Missing keys: {missing_keys}")

    reference_keys = key_sets["Returns"]

    for name, keys in key_sets.items():

        if keys != reference_keys:
            missing_from_dataset = reference_keys - keys
            extra_in_dataset = keys - reference_keys

            raise ValueError(
                f"Key mismatch in {name} dataset.\n"
                f"Missing keys: {len(missing_from_dataset)}\n"
                f"Extra keys: {len(extra_in_dataset)}"
            )

    print("All three datasets have identical date-symbol keys.")


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features using historical/current returns only.

    Rolling calculations include the current observation t.
    This is appropriate for an EOD forecast made after the close
    of trading date t.
    """

    print("\nCreating ML features...")

    df = df.sort_values(
        ["symbol", "trade_date"]
    ).copy()

    grouped_returns = df.groupby(
        "symbol",
        sort=False,
    )["log_return"]

    # Rolling average log returns
    for window in [5, 10, 20]:

        feature_name = f"rolling_mean_return_{window}d"

        df[feature_name] = grouped_returns.transform(
            lambda series: series.rolling(
                window=window,
                min_periods=window,
            ).mean()
        )

    # Rolling average absolute returns
    for window in [5, 10]:

        feature_name = f"rolling_abs_return_{window}d"

        df[feature_name] = grouped_returns.transform(
            lambda series: series.abs().rolling(
                window=window,
                min_periods=window,
            ).mean()
        )

    print("Feature creation completed.")

    return df


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

def build_dataset(
    returns: pd.DataFrame,
    rolling_vol: pd.DataFrame,
    future_rv: pd.DataFrame,
) -> pd.DataFrame:
    """Merge sources and construct the final ML dataset."""

    print("\nBuilding ML dataset...")

    # Keep only required columns from each source.
    returns_columns = KEY_COLUMNS + [
        "underlying_price",
        "simple_return",
        "log_return",
    ]

    rolling_columns = KEY_COLUMNS + [
        "rolling_vol_5d",
        "rolling_vol_10d",
        "rolling_vol_20d",
    ]

    target_columns = KEY_COLUMNS + TARGET_COLUMNS

    returns_clean = returns[returns_columns].copy()

    rolling_clean = rolling_vol[rolling_columns].copy()

    future_rv_clean = future_rv[target_columns].copy()

    # Merge using date and symbol.
    dataset = returns_clean.merge(
        rolling_clean,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    dataset = dataset.merge(
        future_rv_clean,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    # Create additional historical features.
    dataset = create_features(dataset)

    # Sort chronologically within each symbol.
    dataset = dataset.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    return dataset


# ---------------------------------------------------------------------------
# Leakage-oriented checks
# ---------------------------------------------------------------------------

def validate_feature_target_separation(
    dataset: pd.DataFrame,
) -> None:
    """Check that features and targets are clearly separated."""

    print("\nChecking feature-target separation...")

    missing_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in dataset.columns
    ]

    missing_targets = [
        column
        for column in TARGET_COLUMNS
        if column not in dataset.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing feature columns: {missing_features}"
        )

    if missing_targets:
        raise ValueError(
            f"Missing target columns: {missing_targets}"
        )

    overlap = set(FEATURE_COLUMNS) & set(TARGET_COLUMNS)

    if overlap:
        raise ValueError(
            f"Feature-target overlap detected: {overlap}"
        )

    print(f"Number of features: {len(FEATURE_COLUMNS)}")
    print(f"Number of targets: {len(TARGET_COLUMNS)}")
    print("Feature-target separation passed.")


def report_missing_values(
    dataset: pd.DataFrame,
) -> None:
    """Report missing values in features and targets."""

    print("\nMissing-value report:")

    print("\nFeatures:")
    print(
        dataset[FEATURE_COLUMNS]
        .isna()
        .sum()
        .to_string()
    )

    print("\nTargets:")
    print(
        dataset[TARGET_COLUMNS]
        .isna()
        .sum()
        .to_string()
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:

    print("=" * 70)
    print("OPTIONLAB ML DATASET BUILDER")
    print("=" * 70)

    # Load data
    returns, rolling_vol, future_rv = load_data()

    # Validate source integrity
    validate_keys(
        returns,
        rolling_vol,
        future_rv,
    )

    # Build dataset
    dataset = build_dataset(
        returns,
        rolling_vol,
        future_rv,
    )

    # Validate features and targets
    validate_feature_target_separation(dataset)

    # Report missing values
    report_missing_values(dataset)

    # Save dataset
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # Summary
    print("\n" + "=" * 70)
    print("ML DATASET SUMMARY")
    print("=" * 70)

    print(f"Output file: {OUTPUT_FILE}")
    print(f"Dataset shape: {dataset.shape}")

    print("\nRows per symbol:")
    print(
        dataset["symbol"]
        .value_counts()
        .to_string()
    )

    print("\nDate range:")
    print(
        dataset.groupby("symbol")["trade_date"]
        .agg(["min", "max"])
        .to_string()
    )

    print("\nFeature columns:")
    for column in FEATURE_COLUMNS:
        print(f"  - {column}")

    print("\nTarget columns:")
    for column in TARGET_COLUMNS:
        print(f"  - {column}")

    print("\nFirst 5 rows:")
    print(
        dataset.head(5)
        .to_string(index=False)
    )

    print("\nML dataset build completed successfully.")


if __name__ == "__main__":
    main()
