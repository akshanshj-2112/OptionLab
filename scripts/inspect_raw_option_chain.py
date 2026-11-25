from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Locate the project and the raw CSV file
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "options_chain"
    / "option-chain-ED-NIFTY-01-Dec-2026.csv"
)


# --------------------------------------------------
# 2. Read the CSV
# --------------------------------------------------

# NSE's file contains an extra decorative line at the top.
# skiprows=1 skips that line so Pandas uses the actual
# column-header row.

df = pd.read_csv(DATA_FILE, skiprows=1)


# --------------------------------------------------
# 3. Basic inspection
# --------------------------------------------------

print("\n" + "=" * 60)
print("OPTIONLAB - RAW OPTION CHAIN INSPECTION")
print("=" * 60)

print("\nDATASET SHAPE")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")


print("\nCOLUMN NAMES")
for column in df.columns:
    print(column)


print("\nFIRST 5 ROWS")
print(df.head())


print("\nDATA TYPES AND NON-MISSING VALUES")
df.info()


print("\nMISSING VALUES PER COLUMN")
print(df.isna().sum())

print("\nDASH VALUES PER COLUMN")
print((df == "-").sum())


print("\nVALUES CONTAINING COMMAS PER COLUMN")
print(
    df.astype(str)
    .apply(lambda column: column.str.contains(",", regex=False))
    .sum()
)

print("\n" + "=" * 60)