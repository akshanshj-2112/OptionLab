from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/historical_options/"
    "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

EXPECTED_COLUMNS = [
    "trade_date",
    "business_date",
    "underlying",
    "expiry_date",
    "actual_expiry_date",
    "strike",
    "option_type",
    "instrument_id",
    "contract_symbol",
    "open",
    "high",
    "low",
    "close",
    "last_price",
    "previous_close",
    "underlying_price",
    "settlement_price",
    "open_interest",
    "change_in_oi",
    "volume",
    "traded_value",
    "number_of_trades",
    "lot_size",
    "is_zero_volume",
    "is_zero_oi",
    "has_zero_ohlc",
    "has_valid_ohlc",
    "is_traded",
    "source_file",
]

NUMERIC_COLUMNS = [
    "strike",
    "open",
    "high",
    "low",
    "close",
    "last_price",
    "previous_close",
    "underlying_price",
    "settlement_price",
    "open_interest",
    "change_in_oi",
    "volume",
    "traded_value",
    "number_of_trades",
    "lot_size",
]

PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "last_price",
    "previous_close",
    "underlying_price",
    "settlement_price",
]

# A contract's identity for a given trading session.
# Instrument ID is included, but we'll also check contract-symbol uniqueness.
DUPLICATE_KEY = [
    "trade_date",
    "underlying",
    "expiry_date",
    "strike",
    "option_type",
    "instrument_id",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def report_count(name: str, count: int) -> None:
    print(f"{name:<55} {count:>12,}")


# ============================================================
# LOAD DATA
# ============================================================

def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Loading consolidated historical options dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Loaded rows: {len(df):,}")
    print(f"Loaded columns: {len(df.columns)}")


    # ========================================================
    # 1. SCHEMA AUDIT
    # ========================================================

    print_section("1. SCHEMA AUDIT")

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    unexpected_columns = [
        column
        for column in df.columns
        if column not in EXPECTED_COLUMNS
    ]

    print(f"Expected columns: {len(EXPECTED_COLUMNS)}")
    print(f"Actual columns:   {len(df.columns)}")
    print(f"Missing columns:  {missing_columns}")
    print(f"Unexpected columns: {unexpected_columns}")

    if missing_columns:
        print("SCHEMA STATUS: FAIL")
    else:
        print("SCHEMA STATUS: PASS")


    # ========================================================
    # 2. DATE COVERAGE
    # ========================================================

    print_section("2. DATE COVERAGE")

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="coerce",
    )

    df["business_date"] = pd.to_datetime(
        df["business_date"],
        errors="coerce",
    )

    df["expiry_date"] = pd.to_datetime(
        df["expiry_date"],
        errors="coerce",
    )

    df["actual_expiry_date"] = pd.to_datetime(
        df["actual_expiry_date"],
        errors="coerce",
    )

    invalid_trade_dates = df["trade_date"].isna().sum()

    valid_dates = df["trade_date"].dropna()

    if not valid_dates.empty:
        print(f"First trade date: {valid_dates.min().date()}")
        print(f"Last trade date:  {valid_dates.max().date()}")
        print(f"Unique trading dates: {valid_dates.nunique():,}")
        print(f"Invalid trade dates: {invalid_trade_dates:,}")

        print("\nRecords per trading date:")
        records_per_date = df.groupby("trade_date").size()

        print(records_per_date.describe())

        print("\nTrading dates with the fewest records:")
        print(records_per_date.nsmallest(10))

        print("\nTrading dates with the most records:")
        print(records_per_date.nlargest(10))


    # ========================================================
    # 3. UNDERLYING DISTRIBUTION
    # ========================================================

    print_section("3. UNDERLYING DISTRIBUTION")

    print(df["underlying"].value_counts(dropna=False))

    print("\nUnderlying x option type:")
    print(
        pd.crosstab(
            df["underlying"],
            df["option_type"],
            margins=True,
        )
    )


    # ========================================================
    # 4. DUPLICATE AUDIT
    # ========================================================

    print_section("4. DUPLICATE AUDIT")

    duplicate_key_count = df.duplicated(
        subset=DUPLICATE_KEY,
        keep=False,
    ).sum()

    duplicate_symbol_count = df.duplicated(
        subset=[
            "trade_date",
            "contract_symbol",
        ],
        keep=False,
    ).sum()

    duplicate_instrument_count = df.duplicated(
        subset=[
            "trade_date",
            "instrument_id",
        ],
        keep=False,
    ).sum()

    report_count(
        "Rows involved in duplicate contract keys:",
        duplicate_key_count,
    )

    report_count(
        "Rows involved in duplicate contract symbols:",
        duplicate_symbol_count,
    )

    report_count(
        "Rows involved in duplicate instrument IDs:",
        duplicate_instrument_count,
    )


    # ========================================================
    # 5. MISSING VALUES
    # ========================================================

    print_section("5. MISSING VALUES")

    missing_values = df.isna().sum()

    missing_values = missing_values[
        missing_values > 0
    ].sort_values(ascending=False)

    if missing_values.empty:
        print("No missing values detected.")
    else:
        print(missing_values)


    # ========================================================
    # 6. NUMERIC VALIDATION
    # ========================================================

    print_section("6. NUMERIC VALIDATION")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    print("\nNumeric column summary:")
    print(df[NUMERIC_COLUMNS].describe().T)

    print("\nNegative values:")
    for column in NUMERIC_COLUMNS:
        negative_count = (df[column] < 0).sum()

        if negative_count > 0:
            report_count(
                f"Negative {column} values:",
                negative_count,
            )


    # ========================================================
    # 7. PRICE VALIDATION
    # ========================================================

    print_section("7. PRICE VALIDATION")

    for column in PRICE_COLUMNS:
        negative_count = (df[column] < 0).sum()

        report_count(
            f"Negative {column}:",
            negative_count,
        )

    # OHLC relationship checks
    invalid_high = (
        df["high"]
        < df[["open", "low", "close"]].max(axis=1)
    )

    invalid_low = (
        df["low"]
        > df[["open", "high", "close"]].min(axis=1)
    )

    high_below_low = df["high"] < df["low"]

    report_count(
        "High below one of Open/Low/Close:",
        invalid_high.sum(),
    )

    report_count(
        "Low above one of Open/High/Close:",
        invalid_low.sum(),
    )

    report_count(
        "High below Low:",
        high_below_low.sum(),
    )


    # ========================================================
    # 8. STRIKE / EXPIRY VALIDATION
    # ========================================================

    print_section("8. STRIKE / EXPIRY VALIDATION")

    report_count(
        "Zero or negative strike:",
        (df["strike"] <= 0).sum(),
    )

    report_count(
        "Missing expiry date:",
        df["expiry_date"].isna().sum(),
    )

    report_count(
        "Expiry before trade date:",
        (df["expiry_date"] < df["trade_date"]).sum(),
    )

    report_count(
        "Missing actual expiry date:",
        df["actual_expiry_date"].isna().sum(),
    )

    print("\nUnique expiry dates:")
    print(df["expiry_date"].nunique())


    # ========================================================
    # 9. CONTRACT IDENTIFIER VALIDATION
    # ========================================================

    print_section("9. CONTRACT IDENTIFIER VALIDATION")

    report_count(
        "Missing contract symbols:",
        df["contract_symbol"].isna().sum(),
    )

    report_count(
        "Missing instrument IDs:",
        df["instrument_id"].isna().sum(),
    )

    report_count(
        "Missing source files:",
        df["source_file"].isna().sum(),
    )

    print("\nUnique contract symbols:")
    print(df["contract_symbol"].nunique())

    print("\nUnique instrument IDs:")
    print(df["instrument_id"].nunique())


    # ========================================================
    # 10. LOT SIZE AUDIT
    # ========================================================

    print_section("10. LOT SIZE AUDIT")

    print("\nLot sizes by underlying:")
    print(
        df.groupby("underlying")["lot_size"]
        .agg(["count", "nunique", "min", "max"])
    )

    print("\nLot sizes observed by underlying and date:")
    lot_size_changes = (
        df.groupby(
            ["underlying", "trade_date"]
        )["lot_size"]
        .nunique()
    )

    inconsistent_lot_dates = lot_size_changes[
        lot_size_changes > 1
    ]

    print(
        "Underlying/date combinations with multiple lot sizes:",
        len(inconsistent_lot_dates),
    )

    print(inconsistent_lot_dates.head(20))


    # ========================================================
    # 11. UNDERLYING PRICE CONSISTENCY
    # ========================================================

    print_section("11. UNDERLYING PRICE CONSISTENCY")

    underlying_price_summary = (
        df.groupby(
            ["trade_date", "underlying"]
        )["underlying_price"]
        .agg(
            count="count",
            unique_prices="nunique",
            minimum="min",
            maximum="max",
        )
    )

    inconsistent_underlying_prices = (
        underlying_price_summary[
            underlying_price_summary["unique_prices"] > 1
        ]
    )

    print(
        "Date/underlying groups with inconsistent underlying prices:",
        len(inconsistent_underlying_prices),
    )

    if not inconsistent_underlying_prices.empty:
        print(
            inconsistent_underlying_prices.head(20)
        )


    # ========================================================
    # 12. ACTIVITY FLAGS
    # ========================================================

    print_section("12. ACTIVITY FLAG VALIDATION")

    zero_volume_actual = df["volume"] == 0
    zero_oi_actual = df["open_interest"] == 0

    flag_mismatch_zero_volume = (
        df["is_zero_volume"] != zero_volume_actual
    )

    flag_mismatch_zero_oi = (
        df["is_zero_oi"] != zero_oi_actual
    )

    flag_mismatch_traded = (
        df["is_traded"] != (df["volume"] > 0)
    )

    report_count(
        "is_zero_volume mismatches:",
        flag_mismatch_zero_volume.sum(),
    )

    report_count(
        "is_zero_oi mismatches:",
        flag_mismatch_zero_oi.sum(),
    )

    report_count(
        "is_traded mismatches:",
        flag_mismatch_traded.sum(),
    )

    report_count(
        "Actual zero-volume rows:",
        zero_volume_actual.sum(),
    )

    report_count(
        "Actual zero-OI rows:",
        zero_oi_actual.sum(),
    )

    report_count(
        "Actual traded rows:",
        (df["volume"] > 0).sum(),
    )

    report_count(
        "Rows with zero volume but positive OI:",
        (
            (df["volume"] == 0)
            & (df["open_interest"] > 0)
        ).sum(),
    )

    report_count(
        "Rows with positive volume but zero OI:",
        (
            (df["volume"] > 0)
            & (df["open_interest"] == 0)
        ).sum(),
    )


    # ========================================================
    # 13. ZERO OHLC FLAGS
    # ========================================================

    print_section("13. OHLC FLAG VALIDATION")

    actual_zero_ohlc = (
        (df["open"] == 0)
        | (df["high"] == 0)
        | (df["low"] == 0)
        | (df["close"] == 0)
    )

    actual_valid_ohlc = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
    )

    report_count(
        "has_zero_ohlc mismatches:",
        (
            df["has_zero_ohlc"]
            != actual_zero_ohlc
        ).sum(),
    )

    report_count(
        "has_valid_ohlc mismatches:",
        (
            df["has_valid_ohlc"]
            != actual_valid_ohlc
        ).sum(),
    )


    # ========================================================
    # 14. SOURCE FILE AUDIT
    # ========================================================

    print_section("14. SOURCE FILE AUDIT")

    print(
        "Unique source files represented:",
        df["source_file"].nunique(),
    )

    print("\nRecords per source file:")
    source_counts = df["source_file"].value_counts()

    print(source_counts.describe())

    print("\nSource files with the fewest records:")
    print(source_counts.nsmallest(10))


    # ========================================================
    # 15. FINAL SUMMARY
    # ========================================================

    print_section("15. FINAL SUMMARY")

    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Trading dates: {df['trade_date'].nunique():,}")

    print(
        f"Date range: "
        f"{df['trade_date'].min().date()} "
        f"to "
        f"{df['trade_date'].max().date()}"
    )

    print(
        f"Unique contracts: "
        f"{df['contract_symbol'].nunique():,}"
    )

    print(
        f"Unique instrument IDs: "
        f"{df['instrument_id'].nunique():,}"
    )

    print(
        f"Duplicate contract-key rows: "
        f"{duplicate_key_count:,}"
    )

    print(
        f"Missing values total: "
        f"{df.isna().sum().sum():,}"
    )

    print("\nAUDIT COMPLETE")


if __name__ == "__main__":
    main()