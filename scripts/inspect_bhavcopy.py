from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Locate the project and Bhavcopy ZIP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "options_chain"
    / "historical"
    / "BhavCopy_NSE_FO_0_0_0_20261120_F_0000.csv.zip"
)


# --------------------------------------------------
# 2. Read CSV directly from ZIP
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)


# --------------------------------------------------
# 3. Basic information
# --------------------------------------------------

print("=" * 70)
print("OPTIONLAB - HISTORICAL BHAVCOPY INSPECTION")
print("=" * 70)

print("\nDATASET SHAPE")
print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")


# --------------------------------------------------
# 4. Column names
# --------------------------------------------------

print("\nCOLUMNS")

for column in df.columns:
    print(column)


# --------------------------------------------------
# 5. Instrument types
# --------------------------------------------------

print("\nFINANCIAL INSTRUMENT TYPES")

print(
    df["FinInstrmTp"]
    .value_counts(dropna=False)
)


# --------------------------------------------------
# 6. Underlying symbols
# --------------------------------------------------

print("\nNUMBER OF UNIQUE SYMBOLS")

print(df["TckrSymb"].nunique())


print("\nFIRST 30 SYMBOLS")

print(
    sorted(df["TckrSymb"].dropna().unique())[:30]
)


# --------------------------------------------------
# 7. Option types
# --------------------------------------------------

print("\nOPTION TYPES")

print(
    df["OptnTp"]
    .value_counts(dropna=False)
)


# --------------------------------------------------
# 8. Contract expiry dates
# --------------------------------------------------

print("\nEXPIRY DATE RANGE")

print(f"Minimum expiry: {df['XpryDt'].min()}")
print(f"Maximum expiry: {df['XpryDt'].max()}")


# --------------------------------------------------
# 9. NIFTY-related records
# --------------------------------------------------

print("\nNIFTY RECORDS")

nifty = df[
    df["TckrSymb"].isin(["NIFTY", "BANKNIFTY"])
]

print(f"NIFTY + BANKNIFTY rows: {len(nifty):,}")

print("\nBreakdown by symbol:")

print(
    nifty["TckrSymb"]
    .value_counts()
)


print("\nBreakdown by option type:")

print(
    nifty.groupby(
        ["TckrSymb", "OptnTp"],
        dropna=False,
    ).size()
)


# --------------------------------------------------
# 10. Trading activity
# --------------------------------------------------

print("\nTRADING ACTIVITY")

print(
    "Zero volume records:",
    (df["TtlTradgVol"] == 0).sum(),
)

print(
    "Zero open interest records:",
    (df["OpnIntrst"] == 0).sum(),
)


# --------------------------------------------------
# 11. Sample NIFTY records
# --------------------------------------------------

print("\nSAMPLE NIFTY RECORDS")

print(
    nifty.head(10).to_string(index=False)
)


print("\n" + "=" * 70)