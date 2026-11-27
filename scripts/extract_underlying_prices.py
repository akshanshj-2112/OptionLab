"""Extract daily NIFTY and BANKNIFTY underlying prices from consolidated
historical NSE F&O data.

The underlying price is sourced from the `underlying_price` field of option
records. One observation is produced per symbol and trading date.

This is an initial research dataset. Extracted prices should later be
cross-validated against an independent spot-index data source.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical_options"
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "underlying_prices"
)

OUTPUT_FILE = OUTPUT_DIR / "daily_underlying_prices.csv"

TARGET_SYMBOLS = {"NIFTY", "BANKNIFTY"}

CHUNK_SIZE = 250_000

REQUIRED_COLUMNS = {
    "trade_date",
    "underlying",
    "underlying_price",
    "option_type",
    "source_file",
}


# ---------------------------------------------------------------------------
# Main extraction process
# ---------------------------------------------------------------------------

def main() -> None:

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Consolidated dataset not found:\n{INPUT_FILE}"
        )

    print("=" * 80)
    print("OPTIONLAB — DAILY UNDERLYING PRICE EXTRACTION")
    print("=" * 80)

    print(f"Input file:  {INPUT_FILE}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Chunk size:  {CHUNK_SIZE:,}")
    print()

    # Each key represents one underlying/date combination.
    #
    # We accumulate:
    # - total source rows
    # - valid-price rows
    # - unique underlying prices
    # - source files
    #
    # This lets us process the large dataset in chunks without loading
    # the entire 304 MB CSV into memory at once.

    aggregates: dict[tuple[pd.Timestamp, str], dict] = {}

    total_rows_processed = 0
    failed_chunks = 0

    reader = pd.read_csv(
        INPUT_FILE,
        usecols=list(REQUIRED_COLUMNS),
        chunksize=CHUNK_SIZE,
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        total_rows_processed += len(chunk)

        print(
            f"Processing chunk {chunk_number:,} "
            f"({len(chunk):,} rows)..."
        )

        # ---------------------------------------------------------------
        # Validate required columns
        # ---------------------------------------------------------------

        missing_columns = REQUIRED_COLUMNS - set(chunk.columns)

        if missing_columns:
            raise ValueError(
                f"Input is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        # ---------------------------------------------------------------
        # Filter target underlyings and option records
        # ---------------------------------------------------------------

        chunk = chunk[
            chunk["underlying"].isin(TARGET_SYMBOLS)
        ].copy()

        chunk = chunk[
            chunk["option_type"].isin(["CE", "PE"])
        ].copy()

        if chunk.empty:
            continue

        # ---------------------------------------------------------------
        # Convert fields
        # ---------------------------------------------------------------

        chunk["trade_date"] = pd.to_datetime(
            chunk["trade_date"],
            errors="coerce",
        )

        chunk["underlying_price"] = pd.to_numeric(
            chunk["underlying_price"],
            errors="coerce",
        )

        # ---------------------------------------------------------------
        # Aggregate within the current chunk
        # ---------------------------------------------------------------

        for (trade_date, symbol), group in chunk.groupby(
            ["trade_date", "underlying"],
            sort=False,
        ):

            if pd.isna(trade_date):
                failed_chunks += 1
                continue

            key = (trade_date, symbol)

            if key not in aggregates:

                aggregates[key] = {
                    "source_row_count": 0,
                    "valid_price_row_count": 0,
                    "prices": set(),
                    "source_files": set(),
                }

            aggregate = aggregates[key]

            aggregate["source_row_count"] += len(group)

            valid_prices = group.loc[
                group["underlying_price"] > 0,
                "underlying_price",
            ]

            aggregate["valid_price_row_count"] += len(
                valid_prices
            )

            aggregate["prices"].update(
                valid_prices.unique().tolist()
            )

            aggregate["source_files"].update(
                group["source_file"].dropna().unique().tolist()
            )

    # -------------------------------------------------------------------
    # Build final output
    # -------------------------------------------------------------------

    results = []

    for (trade_date, symbol), aggregate in aggregates.items():

        unique_prices = sorted(aggregate["prices"])

        unique_price_count = len(unique_prices)

        price_consistent = unique_price_count == 1

        if price_consistent:
            underlying_price = unique_prices[0]
        else:
            underlying_price = float("nan")

        source_files = sorted(aggregate["source_files"])

        results.append(
            {
                "trade_date": trade_date,
                "symbol": symbol,
                "underlying_price": underlying_price,
                "source_row_count": aggregate["source_row_count"],
                "valid_price_row_count": (
                    aggregate["valid_price_row_count"]
                ),
                "unique_price_count": unique_price_count,
                "price_consistent": price_consistent,
                "source_file_count": len(source_files),
                "source_files": ";".join(source_files),
            }
        )

    if not results:
        raise RuntimeError(
            "Extraction produced no underlying-price observations."
        )

    output_df = pd.DataFrame(results)

    output_df = output_df.sort_values(
        ["trade_date", "symbol"]
    ).reset_index(drop=True)

    # -------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------

    duplicate_keys = output_df.duplicated(
        subset=["trade_date", "symbol"]
    )

    missing_prices = output_df["underlying_price"].isna()

    inconsistent_prices = ~output_df["price_consistent"]

    non_positive_prices = (
        output_df["underlying_price"] <= 0
    )

    missing_dates = output_df["trade_date"].isna()

    # Expected: two observations for each trading date,
    # one for NIFTY and one for BANKNIFTY.
    date_symbol_counts = (
        output_df.groupby("trade_date")["symbol"].nunique()
    )

    incomplete_dates = date_symbol_counts[
        date_symbol_counts != len(TARGET_SYMBOLS)
    ]

    # -------------------------------------------------------------------
    # Display validation summary
    # -------------------------------------------------------------------

    print()
    print("=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    print(f"Input rows processed:          {total_rows_processed:,}")
    print(f"Output rows:                  {len(output_df):,}")
    print(f"Expected symbols:              {len(TARGET_SYMBOLS)}")
    print(
        f"Unique trading dates:          "
        f"{output_df['trade_date'].nunique():,}"
    )

    print(
        f"Duplicate date/symbol keys:    "
        f"{duplicate_keys.sum():,}"
    )

    print(f"Missing dates:                 {missing_dates.sum():,}")

    print(
        f"Missing prices:                "
        f"{missing_prices.sum():,}"
    )

    print(
        f"Inconsistent price groups:     "
        f"{inconsistent_prices.sum():,}"
    )

    print(
        f"Non-positive prices:           "
        f"{non_positive_prices.sum():,}"
    )

    print(
        f"Dates missing one symbol:      "
        f"{len(incomplete_dates):,}"
    )

    print(
        f"Aggregation errors:            "
        f"{failed_chunks:,}"
    )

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

    # -------------------------------------------------------------------
    # Save output
    # -------------------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_df.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d",
    )

    print()
    print("=" * 80)
    print("OUTPUT")
    print("=" * 80)

    print(f"Saved to: {OUTPUT_FILE}")

    # -------------------------------------------------------------------
    # Display sample data
    # -------------------------------------------------------------------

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

    print()
    print("=" * 80)
    print("EXTRACTION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()