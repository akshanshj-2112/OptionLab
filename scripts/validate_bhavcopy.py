from pathlib import Path

import pandas as pd


# ==================================================
# 1. Paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical_options"
    / "nifty_banknifty_2026-11-20.csv"
)


# ==================================================
# 2. Load processed data
# ==================================================

df = pd.read_csv(DATA_FILE)


# ==================================================
# 3. Basic information
# ==================================================

print("=" * 70)
print("OPTIONLAB - HISTORICAL BHAVCOPY VALIDATION")
print("=" * 70)

print(f"\nDataset shape: {df.shape}")


# ==================================================
# 4. Expected columns
# ==================================================

expected_columns = [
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
]

print("\nCOLUMN VALIDATION")

print(f"Expected columns: {len(expected_columns)}")
print(f"Actual columns:   {len(df.columns)}")
print(f"Columns match:    {list(df.columns) == expected_columns}")


# ==================================================
# 5. Underlying validation
# ==================================================

print("\nUNDERLYING VALIDATION")

print(df["underlying"].value_counts())

expected_underlyings = {"NIFTY", "BANKNIFTY"}

unexpected_underlyings = (
    set(df["underlying"].unique())
    - expected_underlyings
)

print("Unexpected underlyings:", unexpected_underlyings)


# ==================================================
# 6. Option type validation
# ==================================================

print("\nOPTION TYPE VALIDATION")

print(df["option_type"].value_counts())

valid_option_types = {"CE", "PE"}

invalid_option_types = (
    set(df["option_type"].unique())
    - valid_option_types
)

print("Invalid option types:", invalid_option_types)


# ==================================================
# 7. Duplicate contract check
# ==================================================

print("\nDUPLICATE CONTRACT CHECK")

duplicate_mask = df.duplicated(
    subset=[
        "trade_date",
        "underlying",
        "expiry_date",
        "strike",
        "option_type",
    ],
    keep=False,
)

print("Duplicate contract rows:", duplicate_mask.sum())

if duplicate_mask.any():
    print("\nDuplicate examples:")
    print(
        df.loc[duplicate_mask]
        .sort_values(
            [
                "underlying",
                "expiry_date",
                "strike",
                "option_type",
            ]
        )
        .head(10)
        .to_string(index=False)
    )


# ==================================================
# 8. Strike validation
# ==================================================

print("\nSTRIKE VALIDATION")

print("Missing strikes:", df["strike"].isna().sum())
print("Minimum strike:", df["strike"].min())
print("Maximum strike:", df["strike"].max())


# ==================================================
# 9. Date validation
# ==================================================

print("\nDATE VALIDATION")

date_columns = [
    "trade_date",
    "business_date",
    "expiry_date",
    "actual_expiry_date",
]

for column in date_columns:
    converted = pd.to_datetime(df[column], errors="coerce")

    print(
        f"{column}: "
        f"missing/invalid = {converted.isna().sum()}"
    )


# ==================================================
# 10. Numeric validation
# ==================================================

print("\nNUMERIC VALIDATION")

numeric_columns = [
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

for column in numeric_columns:
    print(
        f"{column}: "
        f"dtype={df[column].dtype}, "
        f"missing={df[column].isna().sum()}"
    )


# ==================================================
# 11. Negative value checks
# ==================================================

print("\nNEGATIVE VALUE CHECKS")

non_negative_columns = [
    "open",
    "high",
    "low",
    "close",
    "last_price",
    "previous_close",
    "underlying_price",
    "settlement_price",
    "open_interest",
    "volume",
    "traded_value",
    "number_of_trades",
    "lot_size",
]

negative_values = {}

for column in non_negative_columns:
    negative_values[column] = (df[column] < 0).sum()

print(negative_values)

# Change in OI is allowed to be negative.
print(
    "Negative change in OI:",
    (df["change_in_oi"] < 0).sum(),
)


# ==================================================
# 12. Quality flag consistency
# ==================================================

print("\nQUALITY FLAG VALIDATION")

expected_zero_volume = df["volume"] == 0
expected_zero_oi = df["open_interest"] == 0

expected_zero_ohlc = (
    (df["open"] == 0)
    & (df["high"] == 0)
    & (df["low"] == 0)
)

expected_valid_ohlc = (
    (df["open"] > 0)
    & (df["high"] > 0)
    & (df["low"] > 0)
    & (df["close"] > 0)
)

expected_is_traded = df["volume"] > 0

print(
    "is_zero_volume matches:",
    (df["is_zero_volume"] == expected_zero_volume).all(),
)

print(
    "is_zero_oi matches:",
    (df["is_zero_oi"] == expected_zero_oi).all(),
)

print(
    "has_zero_ohlc matches:",
    (df["has_zero_ohlc"] == expected_zero_ohlc).all(),
)

print(
    "has_valid_ohlc matches:",
    (df["has_valid_ohlc"] == expected_valid_ohlc).all(),
)

print(
    "is_traded matches:",
    (df["is_traded"] == expected_is_traded).all(),
)


# ==================================================
# 13. Market activity summary
# ==================================================

print("\nMARKET ACTIVITY SUMMARY")

print(f"Total contracts: {len(df):,}")

print(
    "Zero-volume contracts:",
    df["is_zero_volume"].sum(),
)

print(
    "Zero-volume percentage:",
    round(df["is_zero_volume"].mean() * 100, 2),
    "%",
)

print(
    "Zero-OI contracts:",
    df["is_zero_oi"].sum(),
)

print(
    "Zero-OHLC contracts:",
    df["has_zero_ohlc"].sum(),
)

print(
    "Valid-OHLC contracts:",
    df["has_valid_ohlc"].sum(),
)

print(
    "Traded contracts:",
    df["is_traded"].sum(),
)


# ==================================================
# 14. Lot-size validation
# ==================================================

print("\nLOT SIZE VALIDATION")

print("Unique lot sizes:")
print(df["lot_size"].value_counts())


# ==================================================
# 15. Expiry range
# ==================================================

print("\nEXPIRY RANGE")

print("Earliest expiry:", df["expiry_date"].min())
print("Latest expiry:", df["expiry_date"].max())


# ==================================================
# 16. Final summary
# ==================================================

print("\n" + "=" * 70)
print("VALIDATION SUMMARY")
print("=" * 70)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

print(
    f"NIFTY contracts: "
    f"{(df['underlying'] == 'NIFTY').sum():,}"
)

print(
    f"BANKNIFTY contracts: "
    f"{(df['underlying'] == 'BANKNIFTY').sum():,}"
)

print(
    f"CE contracts: "
    f"{(df['option_type'] == 'CE').sum():,}"
)

print(
    f"PE contracts: "
    f"{(df['option_type'] == 'PE').sum():,}"
)

print(f"Duplicate rows: {duplicate_mask.sum()}")
print(f"Missing strikes: {df['strike'].isna().sum()}")

print("\nValidation script completed.")
print("=" * 70)