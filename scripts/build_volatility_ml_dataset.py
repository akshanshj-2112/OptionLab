"""Build OptionLab's full-history volatility forecasting dataset.

Pipeline:
1. Daily simple and log returns
2. Historical volatility features
3. Rolling return features
4. Forward realized-volatility targets
5. Combined ML dataset
6. Model-ready dataset
7. Chronological train/validation/test splits with purging

Targets:
FutureRV_H(t) = sqrt(sum(r[t+1]² ... r[t+H]²))

The target is cumulative forward realized volatility, not annualized.
All predictive features use information available on or before date t.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "underlying_prices"
    / "daily_underlying_prices.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

RETURNS_DIR = OUTPUT_ROOT / "returns"
VOLATILITY_DIR = OUTPUT_ROOT / "volatility"
TARGETS_DIR = OUTPUT_ROOT / "realized_volatility_targets"
ML_DIR = OUTPUT_ROOT / "ml_dataset"

RETURNS_FILE = RETURNS_DIR / "daily_returns.csv"
VOLATILITY_FILE = VOLATILITY_DIR / "rolling_volatility.csv"
TARGETS_FILE = TARGETS_DIR / "future_realized_volatility.csv"
RAW_ML_FILE = ML_DIR / "ml_dataset_full.csv"
MODEL_READY_FILE = ML_DIR / "ml_dataset_model_ready.csv"

TRAIN_FILE = ML_DIR / "train.csv"
VALIDATION_FILE = ML_DIR / "validation.csv"
TEST_FILE = ML_DIR / "test.csv"

ROLLING_WINDOWS = [5, 10, 20]
TARGET_HORIZONS = [5, 10, 20]

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# Purge this many observations before each split boundary.
# This prevents forward targets from crossing into the next partition.
PURGE_DAYS = max(TARGET_HORIZONS)

SYMBOLS = ["NIFTY", "BANKNIFTY"]


# =============================================================================
# UTILITIES
# =============================================================================

def print_section(title: str) -> None:
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def save_dataframe(
    dataframe: pd.DataFrame,
    output_file: Path,
) -> None:

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        output_file,
        index=False,
        date_format="%Y-%m-%d",
    )

    print(f"Saved: {output_file}")


# =============================================================================
# STEP 1 — LOAD UNDERLYING PRICES
# =============================================================================

def load_underlying_prices() -> pd.DataFrame:

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Underlying price dataset not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "trade_date",
        "symbol",
        "underlying_price",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="coerce",
    )

    df["underlying_price"] = pd.to_numeric(
        df["underlying_price"],
        errors="coerce",
    )

    df = df[
        df["symbol"].isin(SYMBOLS)
    ].copy()

    df = df.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    # Basic validation.
    if df["trade_date"].isna().any():
        raise ValueError("Missing or invalid dates detected.")

    if df["underlying_price"].isna().any():
        raise ValueError("Missing underlying prices detected.")

    if (df["underlying_price"] <= 0).any():
        raise ValueError("Non-positive prices detected.")

    duplicates = df.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():
        raise ValueError(
            f"Duplicate symbol/date records: {duplicates.sum()}"
        )

    print_section("UNDERLYING PRICE DATA")

    print(f"Rows: {len(df):,}")
    print(f"Symbols: {df['symbol'].nunique()}")
    print(f"Dates: {df['trade_date'].nunique():,}")
    print(
        f"Date range: "
        f"{df['trade_date'].min().date()} "
        f"to {df['trade_date'].max().date()}"
    )

    print("\nRows per symbol:")
    print(df.groupby("symbol").size())

    return df


# =============================================================================
# STEP 2 — CALCULATE DAILY RETURNS
# =============================================================================

def calculate_returns(
    prices: pd.DataFrame,
) -> pd.DataFrame:

    df = prices.copy()

    df["previous_price"] = (
        df.groupby("symbol")["underlying_price"]
        .shift(1)
    )

    df["simple_return"] = (
        df["underlying_price"]
        / df["previous_price"]
        - 1
    )

    df["log_return"] = np.log(
        df["underlying_price"]
        / df["previous_price"]
    )

    df["price_change"] = (
        df["underlying_price"]
        - df["previous_price"]
    )

    df = df[
        [
            "trade_date",
            "symbol",
            "underlying_price",
            "previous_price",
            "price_change",
            "simple_return",
            "log_return",
        ]
    ]

    print_section("DAILY RETURNS")

    print(f"Rows: {len(df):,}")

    print(
        f"Valid simple returns: "
        f"{df['simple_return'].notna().sum():,}"
    )

    print(
        f"Valid log returns: "
        f"{df['log_return'].notna().sum():,}"
    )

    print(
        f"Maximum simple/log return difference: "
        f"{(
            df['simple_return']
            - df['log_return']
        ).abs().max():.8f}"
    )

    return df


# =============================================================================
# STEP 3 — HISTORICAL VOLATILITY FEATURES
# =============================================================================

def calculate_historical_features(
    returns: pd.DataFrame,
) -> pd.DataFrame:

    df = returns.copy()

    for window in ROLLING_WINDOWS:

        # Historical standard deviation of log returns.
        df[f"rolling_vol_{window}d"] = (
            df.groupby("symbol")["log_return"]
            .transform(
                lambda series: series.rolling(
                    window=window,
                    min_periods=window,
                ).std()
            )
        )

        # Rolling mean of log returns.
        df[f"rolling_mean_return_{window}d"] = (
            df.groupby("symbol")["log_return"]
            .transform(
                lambda series: series.rolling(
                    window=window,
                    min_periods=window,
                ).mean()
            )
        )

        # Rolling average absolute log return.
        df[f"rolling_mean_abs_return_{window}d"] = (
            df.groupby("symbol")["log_return"]
            .transform(
                lambda series: series.abs().rolling(
                    window=window,
                    min_periods=window,
                ).mean()
            )
        )

    # -------------------------------------------------------------------------
    # Baseline forecast features
    # -------------------------------------------------------------------------
    #
    # Simple historical-volatility baseline:
    #
    # Forecast future H-day volatility ≈ daily rolling volatility × sqrt(H)
    #
    # This is only a baseline. We will compare it empirically against GARCH
    # and ML models rather than assume it is superior.

    for horizon in TARGET_HORIZONS:

        df[f"baseline_forecast_{horizon}d"] = (
            df["rolling_vol_20d"]
            * np.sqrt(horizon)
        )

    print_section("HISTORICAL FEATURES")

    feature_columns = [
        column
        for column in df.columns
        if column.startswith("rolling_")
        or column.startswith("baseline_forecast_")
    ]

    print(f"Feature columns created: {len(feature_columns)}")

    for column in feature_columns:
        print(f"  {column}")

    return df


# =============================================================================
# STEP 4 — FUTURE REALIZED VOLATILITY TARGETS
# =============================================================================

def calculate_future_targets(
    returns: pd.DataFrame,
) -> pd.DataFrame:

    df = returns[
        [
            "trade_date",
            "symbol",
            "log_return",
        ]
    ].copy()

    df = df.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    for horizon in TARGET_HORIZONS:

        future_squared_returns = []

        for forward_day in range(1, horizon + 1):

            shifted_squared_return = (
                df.groupby("symbol")["log_return"]
                .shift(-forward_day)
                ** 2
            )

            future_squared_returns.append(
                shifted_squared_return
            )

        future_sum = sum(
            future_squared_returns
        )

        df[f"future_realized_vol_{horizon}d"] = np.sqrt(
            future_sum
        )

    target_columns = [
        "trade_date",
        "symbol",
        *[
            f"future_realized_vol_{horizon}d"
            for horizon in TARGET_HORIZONS
        ],
    ]

    df = df[target_columns]

    print_section("FUTURE REALIZED VOLATILITY TARGETS")

    for horizon in TARGET_HORIZONS:

        column = f"future_realized_vol_{horizon}d"

        print(f"\n{horizon}-day target:")

        print(
            df.groupby("symbol")[column]
            .agg(
                [
                    "count",
                    "mean",
                    "std",
                    "min",
                    "median",
                    "max",
                ]
            )
        )

    return df


# =============================================================================
# STEP 5 — BUILD FULL ML DATASET
# =============================================================================

def build_ml_dataset(
    feature_data: pd.DataFrame,
    targets: pd.DataFrame,
) -> pd.DataFrame:

    df = feature_data.merge(
        targets,
        on=["trade_date", "symbol"],
        how="left",
        validate="one_to_one",
    )

    df = df.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    print_section("FULL ML DATASET")

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\nMissing values:")

    missing = (
        df.isna()
        .sum()
        .sort_values(ascending=False)
    )

    print(
        missing[missing > 0].to_string()
        if (missing > 0).any()
        else "No missing values."
    )

    return df


# =============================================================================
# STEP 6 — MODEL-READY DATASET
# =============================================================================

def create_model_ready_dataset(
    full_dataset: pd.DataFrame,
) -> pd.DataFrame:

    df = full_dataset.copy()

    feature_columns = [
        "log_return",
        "simple_return",
        "rolling_vol_5d",
        "rolling_vol_10d",
        "rolling_vol_20d",
        "rolling_mean_return_5d",
        "rolling_mean_return_10d",
        "rolling_mean_return_20d",
        "rolling_mean_abs_return_5d",
        "rolling_mean_abs_return_10d",
        "rolling_mean_abs_return_20d",
    ]

    target_columns = [
        f"future_realized_vol_{horizon}d"
        for horizon in TARGET_HORIZONS
    ]

    required_columns = [
        "trade_date",
        "symbol",
        "underlying_price",
        *feature_columns,
        *target_columns,
    ]

    missing_columns = (
        set(required_columns)
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Required model columns missing: "
            f"{sorted(missing_columns)}"
        )

    model_ready = df[
        required_columns
    ].dropna().copy()

    model_ready = model_ready.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    print_section("MODEL-READY DATASET")

    print(f"Rows: {len(model_ready):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Targets: {len(target_columns)}")

    print("\nUsable observations by symbol:")
    print(
        model_ready.groupby("symbol").size()
    )

    return model_ready


# =============================================================================
# STEP 7 — CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# =============================================================================

def create_chronological_splits(
    model_ready: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    train_parts = []
    validation_parts = []
    test_parts = []

    print_section("CHRONOLOGICAL SPLITS")

    for symbol, group in model_ready.groupby(
        "symbol",
        sort=True,
    ):

        group = group.sort_values(
            "trade_date"
        ).reset_index(drop=True)

        n = len(group)

        train_boundary = int(
            n * TRAIN_RATIO
        )

        validation_boundary = int(
            n
            * (
                TRAIN_RATIO
                + VALIDATION_RATIO
            )
        )

        # Purge the final 20 observations before each boundary.
        # Their forward labels may otherwise extend into the next partition.

        train_end = max(
            0,
            train_boundary - PURGE_DAYS,
        )

        validation_end = max(
            train_boundary,
            validation_boundary - PURGE_DAYS,
        )

        train = group.iloc[
            :train_end
        ].copy()

        validation = group.iloc[
            train_boundary:validation_end
        ].copy()

        test = group.iloc[
            validation_boundary:
        ].copy()

        train_parts.append(train)
        validation_parts.append(validation)
        test_parts.append(test)

        print(f"\n{symbol}")
        print(f"Total usable observations: {n}")

        print(
            f"Train:      {len(train):>4} "
            f"| {train['trade_date'].min().date()} "
            f"to {train['trade_date'].max().date()}"
        )

        print(
            f"Validation: {len(validation):>4} "
            f"| {validation['trade_date'].min().date()} "
            f"to {validation['trade_date'].max().date()}"
        )

        print(
            f"Test:       {len(test):>4} "
            f"| {test['trade_date'].min().date()} "
            f"to {test['trade_date'].max().date()}"
        )

        print(
            f"Purged observations before validation: "
            f"{PURGE_DAYS}"
        )

        print(
            f"Purged observations before test: "
            f"{PURGE_DAYS}"
        )

    train_df = pd.concat(
        train_parts,
        ignore_index=True,
    )

    validation_df = pd.concat(
        validation_parts,
        ignore_index=True,
    )

    test_df = pd.concat(
        test_parts,
        ignore_index=True,
    )

    # Final split validation.
    if not (
        train_df["trade_date"].max()
        < validation_df["trade_date"].min()
    ):
        raise ValueError(
            "Train and validation periods overlap."
        )

    if not (
        validation_df["trade_date"].max()
        < test_df["trade_date"].min()
    ):
        raise ValueError(
            "Validation and test periods overlap."
        )

    print_section("SPLIT SUMMARY")

    print(f"Train rows:      {len(train_df):,}")
    print(f"Validation rows:  {len(validation_df):,}")
    print(f"Test rows:       {len(test_df):,}")

    return (
        train_df,
        validation_df,
        test_df,
    )


# =============================================================================
# STEP 8 — MAIN PIPELINE
# =============================================================================

def main() -> None:

    print_section(
        "OPTIONLAB — FULL VOLATILITY ML DATA PIPELINE"
    )

    print("Starting end-to-end dataset construction...")

    # 1. Load prices.
    prices = load_underlying_prices()

    # 2. Returns.
    returns = calculate_returns(
        prices
    )

    # 3. Historical features.
    feature_data = calculate_historical_features(
        returns
    )

    # 4. Future targets.
    targets = calculate_future_targets(
        returns
    )

    # 5. Full dataset.
    full_dataset = build_ml_dataset(
        feature_data,
        targets,
    )

    # 6. Model-ready dataset.
    model_ready = create_model_ready_dataset(
        full_dataset
    )

    # 7. Chronological splits.
    (
        train_df,
        validation_df,
        test_df,
    ) = create_chronological_splits(
        model_ready
    )

    # -------------------------------------------------------------------------
    # SAVE ALL OUTPUTS
    # -------------------------------------------------------------------------

    print_section("SAVING DATASETS")

    save_dataframe(
        returns,
        RETURNS_FILE,
    )

    save_dataframe(
        feature_data,
        VOLATILITY_FILE,
    )

    save_dataframe(
        targets,
        TARGETS_FILE,
    )

    save_dataframe(
        full_dataset,
        RAW_ML_FILE,
    )

    save_dataframe(
        model_ready,
        MODEL_READY_FILE,
    )

    save_dataframe(
        train_df,
        TRAIN_FILE,
    )

    save_dataframe(
        validation_df,
        VALIDATION_FILE,
    )

    save_dataframe(
        test_df,
        TEST_FILE,
    )

    # -------------------------------------------------------------------------
    # FINAL SUMMARY
    # -------------------------------------------------------------------------

    print_section("PIPELINE COMPLETE")

    print("All datasets successfully generated.")

    print("\nOutputs:")

    print(f"Returns:       {RETURNS_FILE}")
    print(f"Features:      {VOLATILITY_FILE}")
    print(f"Targets:       {TARGETS_FILE}")
    print(f"Full ML data:  {RAW_ML_FILE}")
    print(f"Model-ready:   {MODEL_READY_FILE}")
    print(f"Train:         {TRAIN_FILE}")
    print(f"Validation:    {VALIDATION_FILE}")
    print(f"Test:          {TEST_FILE}")

    print()
    print("Next milestone: Baseline volatility forecasting models.")


if __name__ == "__main__":
    main()