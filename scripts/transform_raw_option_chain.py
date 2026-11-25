from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "options_chain"
    / "option-chain-ED-NIFTY-01-Dec-2026.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "options_chain"

OUTPUT_FILE = OUTPUT_DIR / "nifty_2026-12-01_option_chain.csv"


# --------------------------------------------------
# 2. Dataset metadata
# --------------------------------------------------

UNDERLYING = "NIFTY"
EXPIRY_DATE = "2026-12-01"

# We must verify the actual snapshot date from when we
# downloaded the file. Do not confuse snapshot date
# with the option expiry date.
SNAPSHOT_DATE = "2026-11-25"


# --------------------------------------------------
# 3. Helper function for numeric conversion
# --------------------------------------------------

def clean_numeric_column(series: pd.Series) -> pd.Series:
    """
    Convert NSE-formatted numeric values into numbers.

    Examples:
        '1,06,015' -> 106015
        '4,105.75' -> 4105.75
        '-'         -> NaN

    Missing values remain missing; they are NOT converted
    into zero.
    """

    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .replace("-", pd.NA)
    )

    return pd.to_numeric(cleaned, errors="coerce")


# --------------------------------------------------
# 4. Transform Calls
# --------------------------------------------------

def transform_calls(raw: pd.DataFrame) -> pd.DataFrame:

    calls = pd.DataFrame(
        {
            "strike": raw["STRIKE"],
            "option_type": "CE",
            "open_interest": raw["OI"],
            "change_in_oi": raw["CHNG IN OI"],
            "volume": raw["VOLUME"],
            "implied_volatility": raw["IV"],
            "last_traded_price": raw["LTP"],
            "price_change": raw["CHNG"],
            "bid_quantity": raw["BID QTY"],
            "bid_price": raw["BID"],
            "ask_price": raw["ASK"],
            "ask_quantity": raw["ASK QTY"],
        }
    )

    return calls


# --------------------------------------------------
# 5. Transform Puts
# --------------------------------------------------

def transform_puts(raw: pd.DataFrame) -> pd.DataFrame:

    puts = pd.DataFrame(
        {
            "strike": raw["STRIKE"],
            "option_type": "PE",
            "open_interest": raw["OI.1"],
            "change_in_oi": raw["CHNG IN OI.1"],
            "volume": raw["VOLUME.1"],
            "implied_volatility": raw["IV.1"],
            "last_traded_price": raw["LTP.1"],
            "price_change": raw["CHNG.1"],
            "bid_quantity": raw["BID QTY.1"],
            "bid_price": raw["BID.1"],
            "ask_price": raw["ASK.1"],
            "ask_quantity": raw["ASK QTY.1"],
        }
    )

    return puts


# --------------------------------------------------
# 6. Main transformation
# --------------------------------------------------

def main():

    print("Reading raw NSE option-chain data...")

    raw = pd.read_csv(RAW_FILE, skiprows=1)

    print(f"Raw dataset shape: {raw.shape}")

    # Transform Calls and Puts separately
    calls = transform_calls(raw)
    puts = transform_puts(raw)

    # Combine both into one dataset
    options = pd.concat(
        [calls, puts],
        ignore_index=True,
    )

    # Add metadata
    options.insert(0, "snapshot_date", SNAPSHOT_DATE)
    options.insert(1, "underlying", UNDERLYING)
    options.insert(2, "expiry_date", EXPIRY_DATE)

    # Convert numerical columns
    numeric_columns = [
        "strike",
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

    for column in numeric_columns:
        options[column] = clean_numeric_column(options[column])

    # Sort into a logical order
    options = options.sort_values(
        by=["strike", "option_type"]
    ).reset_index(drop=True)

    # Create output directory if it doesn't exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save processed data
    options.to_csv(OUTPUT_FILE, index=False)

    print("\nTransformation complete!")

    print(f"Processed dataset shape: {options.shape}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nFirst 10 rows:")
    print(options.head(10))

    print("\nData types:")
    print(options.dtypes)

    print("\nMissing values:")
    print(options.isna().sum())


if __name__ == "__main__":
    main()