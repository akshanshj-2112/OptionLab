from pathlib import Path

import pandas as pd


# ==================================================
# 1. Paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "options_chain"
    / "historical"
    / "BhavCopy_NSE_FO_0_0_0_20261120_F_0000.csv.zip"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical_options"
)

OUTPUT_FILE = OUTPUT_DIR / "nifty_banknifty_2026-11-20.csv"


# ==================================================
# 2. Load raw Bhavcopy
# ==================================================

df = pd.read_csv(RAW_FILE)


# ==================================================
# 3. Filter option contracts
# ==================================================

# Keep only records identified as Call or Put options.
df = df[df["OptnTp"].isin(["CE", "PE"])].copy()

# Initial research universe.
df = df[df["TckrSymb"].isin(["NIFTY", "BANKNIFTY"])].copy()


# ==================================================
# 4. Convert dates
# ==================================================

df["TradDt"] = pd.to_datetime(df["TradDt"])
df["BizDt"] = pd.to_datetime(df["BizDt"])
df["XpryDt"] = pd.to_datetime(df["XpryDt"])
df["FininstrmActlXpryDt"] = pd.to_datetime(
    df["FininstrmActlXpryDt"]
)


# ==================================================
# 5. Rename columns
# ==================================================

column_mapping = {
    "TradDt": "trade_date",
    "BizDt": "business_date",
    "TckrSymb": "underlying",
    "XpryDt": "expiry_date",
    "FininstrmActlXpryDt": "actual_expiry_date",
    "StrkPric": "strike",
    "OptnTp": "option_type",
    "FinInstrmId": "instrument_id",
    "FinInstrmNm": "contract_symbol",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "LastPric": "last_price",
    "PrvsClsgPric": "previous_close",
    "UndrlygPric": "underlying_price",
    "SttlmPric": "settlement_price",
    "OpnIntrst": "open_interest",
    "ChngInOpnIntrst": "change_in_oi",
    "TtlTradgVol": "volume",
    "TtlTrfVal": "traded_value",
    "TtlNbOfTxsExctd": "number_of_trades",
    "NewBrdLotQty": "lot_size",
}

df = df.rename(columns=column_mapping)


# ==================================================
# 6. Create data-quality flags
# ==================================================

df["is_zero_volume"] = df["volume"] == 0

df["is_zero_oi"] = df["open_interest"] == 0

df["has_zero_ohlc"] = (
    (df["open"] == 0)
    & (df["high"] == 0)
    & (df["low"] == 0)
)

df["has_valid_ohlc"] = (
    (df["open"] > 0)
    & (df["high"] > 0)
    & (df["low"] > 0)
    & (df["close"] > 0)
)

df["is_traded"] = df["volume"] > 0


# ==================================================
# 7. Select final columns
# ==================================================

final_columns = [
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

df = df[final_columns]


# ==================================================
# 8. Sort dataset
# ==================================================

df = df.sort_values(
    by=[
        "underlying",
        "expiry_date",
        "strike",
        "option_type",
    ]
).reset_index(drop=True)


# ==================================================
# 9. Save processed dataset
# ==================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)


# ==================================================
# 10. Summary
# ==================================================

print("=" * 60)
print("OPTIONLAB - HISTORICAL BHAVCOPY TRANSFORMATION")
print("=" * 60)

print(f"\nOutput file: {OUTPUT_FILE}")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

print("\nUnderlying breakdown:")
print(df["underlying"].value_counts())

print("\nOption type breakdown:")
print(df["option_type"].value_counts())

print("\nExpiry range:")
print(f"Minimum: {df['expiry_date'].min()}")
print(f"Maximum: {df['expiry_date'].max()}")

print("\nData-quality summary:")
print(f"Zero-volume contracts: {df['is_zero_volume'].sum():,}")
print(f"Zero-OI contracts: {df['is_zero_oi'].sum():,}")
print(f"Zero-OHLC contracts: {df['has_zero_ohlc'].sum():,}")
print(f"Traded contracts: {df['is_traded'].sum():,}")

print("\nSample:")
print(df.head(10).to_string(index=False))

print("\n" + "=" * 60)
print("TRANSFORMATION COMPLETED")
print("=" * 60)