from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "options_chain"
    / "nifty_2026-12-01_option_chain.csv"
)


# --------------------------------------------------
# 2. Load processed data
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)


# --------------------------------------------------
# 3. Basic dataset checks
# --------------------------------------------------

print("=" * 60)
print("OPTIONLAB - PROCESSED DATA VALIDATION")
print("=" * 60)

print(f"\nDataset shape: {df.shape}")

print("\nOption type counts:")
print(df["option_type"].value_counts())


# --------------------------------------------------
# 4. Check expected structure
# --------------------------------------------------

expected_columns = [
    "snapshot_date",
    "underlying",
    "expiry_date",
    "strike",
    "option_type",
    "open_interest",
    "change_in_oi",
    "volume",
    "implied_volatility",
    "last_traded_price",
    "price_change",
    "bid_quantity",
    "bid_price",
    "ask_price",
    "ask_quantity",
]

print("\nColumn validation:")
print(f"Expected columns: {len(expected_columns)}")
print(f"Actual columns:   {len(df.columns)}")
print(f"Columns match:    {list(df.columns) == expected_columns}")


# --------------------------------------------------
# 5. Check option types
# --------------------------------------------------

print("\nOption type validation:")

valid_option_types = {"CE", "PE"}

invalid_option_types = (
    set(df["option_type"].unique()) - valid_option_types
)

print(f"Valid option types: {valid_option_types}")
print(f"Invalid option types found: {invalid_option_types}")


# --------------------------------------------------
# 6. Check duplicate contracts
# --------------------------------------------------

duplicate_contracts = df.duplicated(
    subset=[
        "snapshot_date",
        "underlying",
        "expiry_date",
        "strike",
        "option_type",
    ]
)

print("\nDuplicate contract check:")
print(f"Duplicate rows: {duplicate_contracts.sum()}")


# --------------------------------------------------
# 7. Check strikes
# --------------------------------------------------

print("\nStrike validation:")

print(f"Unique strikes: {df['strike'].nunique()}")
print(f"Minimum strike: {df['strike'].min()}")
print(f"Maximum strike: {df['strike'].max()}")

print(f"Missing strikes: {df['strike'].isna().sum()}")


# --------------------------------------------------
# 8. Check missing values
# --------------------------------------------------

print("\nMissing values per column:")
print(df.isna().sum())


# --------------------------------------------------
# 9. Check basic market-data anomalies
# --------------------------------------------------

print("\nBasic market-data anomaly checks:")

negative_values = {}

numeric_columns = [
    "open_interest",
    "volume",
    "bid_quantity",
    "ask_quantity",
]

for column in numeric_columns:
    negative_values[column] = (df[column] < 0).sum()

print("\nNegative values:")
print(negative_values)


# Bid greater than Ask is usually a suspicious quote.
crossed_quotes = (
    df["bid_price"].notna()
    & df["ask_price"].notna()
    & (df["bid_price"] > df["ask_price"])
)

print(f"\nCrossed bid-ask quotes: {crossed_quotes.sum()}")


# --------------------------------------------------
# 10. Final summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("VALIDATION SUMMARY")
print("=" * 60)

print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(f"CE contracts: {(df['option_type'] == 'CE').sum()}")
print(f"PE contracts: {(df['option_type'] == 'PE').sum()}")
print(f"Duplicate contracts: {duplicate_contracts.sum()}")
print(f"Missing strikes: {df['strike'].isna().sum()}")
print(f"Crossed quotes: {crossed_quotes.sum()}")

print("\nValidation script finished.")