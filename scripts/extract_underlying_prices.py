
"""Extract daily NIFTY and BANKNIFTY underlying prices from NSE F&O bhavcopies.

The underlying price is sourced from the UndrlygPric field of option records.
One observation is produced per symbol and trading date.

This is an initial research dataset. The extracted prices should later be
cross-validated against an independent spot-index data source.
"""

from __future__ import annotations

import re
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "options_chain" / "historical"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "underlying_prices"

OUTPUT_FILE = OUTPUT_DIR / "daily_underlying_prices.csv"

TARGET_SYMBOLS = {"NIFTY", "BANKNIFTY"}

REQUIRED_COLUMNS = {
    "TradDt",
    "TckrSymb",
    "FinInstrmTp",
    "OptnTp",
    "UndrlygPric",
}

ARCHIVE_DATE_PATTERN = re.compile(r"_(\d{8})_F_0000\.csv\.zip$")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_archive_date(archive_path: Path) -> pd.Timestamp:
    """Extract the trading date encoded in the archive filename."""

    match = ARCHIVE_DATE_PATTERN.search(archive_path.name)

    if not match:
        raise ValueError(
            f"Could not extract date from archive filename: "
            f"{archive_path.name}"
        )

    return pd.to_datetime(match.group(1), format="%Y%m%d")


def read_bhavcopy_archive(archive_path: Path) -> pd.DataFrame:
    """Read the CSV contained inside a bhavcopy ZIP archive."""

    with ZipFile(archive_path) as archive:
        csv_members = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_members) != 1:
            raise ValueError(
                f"Expected exactly one CSV in {archive_path.name}, "
                f"found {len(csv_members)}"
            )

        with archive.open(csv_members[0]) as file:
            return pd.read_csv(file)


def extract_daily_prices_from_archive(
    archive_path: Path,
) -> list[dict]:
    """Extract one daily underlying-price observation per target symbol."""

    archive_date = get_archive_date(archive_path)

    df = read_bhavcopy_archive(archive_path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{archive_path.name} is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # Keep only the two indices we currently research.
    df = df[df["TckrSymb"].isin(TARGET_SYMBOLS)].copy()

    # Keep option records only.
    df = df[df["OptnTp"].isin(["CE", "PE"])].copy()

    # Convert underlying prices to numeric.
    df["UndrlygPric"] = pd.to_numeric(
        df["UndrlygPric"],
        errors="coerce",
    )

    # Use only positive underlying prices.
    valid_price_rows = df[df["UndrlygPric"] > 0].copy()

    results = []

    for symbol in sorted(TARGET_SYMBOLS):

        symbol_rows = df[df["TckrSymb"] == symbol]

        valid_rows = valid_price_rows[
            valid_price_rows["TckrSymb"] == symbol
        ]

        unique_prices = sorted(
            valid_rows["UndrlygPric"].dropna().unique().tolist()
        )

        source_row_count = len(symbol_rows)
        valid_price_row_count = len(valid_rows)
        unique_price_count = len(unique_prices)

        # We expect one consistent underlying price per symbol per date.
        price_consistent = unique_price_count == 1

        if price_consistent:
            underlying_price = unique_prices[0]
        else:
            underlying_price = float("nan")

        results.append(
            {
                "trade_date": archive_date.date(),
                "symbol": symbol,
                "underlying_price": underlying_price,
                "source_row_count": source_row_count,
                "valid_price_row_count": valid_price_row_count,
                "unique_price_count": unique_price_count,
                "price_consistent": price_consistent,
                "source_archive": archive_path.name,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Main extraction process
# ---------------------------------------------------------------------------

def main() -> None:

    archives = sorted(RAW_DATA_DIR.glob("*.zip"))

    if not archives:
        raise FileNotFoundError(
            f"No ZIP archives found in {RAW_DATA_DIR}"
        )

    print("=" * 70)
    print("OPTIONLAB — DAILY UNDERLYING PRICE EXTRACTION")
    print("=" * 70)

    print(f"Raw archive directory: {RAW_DATA_DIR}")
    print(f"Archives found:       {len(archives)}")
    print()

    all_results = []

    failed_archives = []

    for i, archive_path in enumerate(archives, start=1):

        try:
            results = extract_daily_prices_from_archive(archive_path)

            all_results.extend(results)

            print(
                f"[{i:>3}/{len(archives)}] "
                f"Processed: {archive_path.name}"
            )

        except Exception as error:

            failed_archives.append(
                {
                    "archive": archive_path.name,
                    "error": str(error),
                }
            )

            print(
                f"[{i:>3}/{len(archives)}] "
                f"ERROR: {archive_path.name}"
            )

            print(f"      {error}")

    if not all_results:
        raise RuntimeError(
            "Extraction produced no underlying-price observations."
        )

    output_df = pd.DataFrame(all_results)

    output_df["trade_date"] = pd.to_datetime(
        output_df["trade_date"]
    )

    output_df = output_df.sort_values(
        ["trade_date", "symbol"]
    ).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Validation
    # -----------------------------------------------------------------------

    duplicate_keys = output_df.duplicated(
        subset=["trade_date", "symbol"]
    )

    missing_prices = output_df["underlying_price"].isna()

    inconsistent_prices = ~output_df["price_consistent"]

    non_positive_prices = (
        output_df["underlying_price"] <= 0
    )

    print()
    print("=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    print(f"Output rows:               {len(output_df):,}")
    print(f"Expected symbols:           {len(TARGET_SYMBOLS)}")
    print(
        f"Unique trading dates:       "
        f"{output_df['trade_date'].nunique():,}"
    )
    print(
        f"Duplicate date/symbol keys: "
        f"{duplicate_keys.sum():,}"
    )
    print(f"Missing prices:             {missing_prices.sum():,}")
    print(
        f"Inconsistent price groups:  "
        f"{inconsistent_prices.sum():,}"
    )
    print(
        f"Non-positive prices:        "
        f"{non_positive_prices.sum():,}"
    )
    print(f"Failed archives:            {len(failed_archives):,}")

    print()
    print("Rows by symbol:")

    print(
        output_df.groupby("symbol").size().to_string()
    )

    print()
    print("Date range:")

    print(
        f"{output_df['trade_date'].min().date()} "
        f"to "
        f"{output_df['trade_date'].max().date()}"
    )

    # -----------------------------------------------------------------------
    # Save output
    # -----------------------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_df.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d",
    )

    print()
    print("=" * 70)
    print("OUTPUT")
    print("=" * 70)

    print(f"Saved to: {OUTPUT_FILE}")

    # -----------------------------------------------------------------------
    # Display sample data
    # -----------------------------------------------------------------------

    print()
    print("First 10 observations:")

    print(
        output_df.head(10).to_string(index=False)
    )

    print()
    print("Last 10 observations:")

    print(
        output_df.tail(10).to_string(index=False)
    )

    # -----------------------------------------------------------------------
    # Failed archive report
    # -----------------------------------------------------------------------

    if failed_archives:

        print()
        print("=" * 70)
        print("FAILED ARCHIVES")
        print("=" * 70)

        for item in failed_archives:
            print(item["archive"])
            print(f"  Error: {item['error']}")

    print()
    print("=" * 70)
    print("EXTRACTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
