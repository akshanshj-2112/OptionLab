from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd


# ==================================================
# 1. Paths and configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "options_chain"
    / "historical"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical_options"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

EXPECTED_RAW_COLUMNS = [
    "TradDt",
    "BizDt",
    "TckrSymb",
    "XpryDt",
    "FininstrmActlXpryDt",
    "StrkPric",
    "OptnTp",
    "FinInstrmId",
    "FinInstrmNm",
    "OpnPric",
    "HghPric",
    "LwPric",
    "ClsPric",
    "LastPric",
    "PrvsClsgPric",
    "UndrlygPric",
    "SttlmPric",
    "OpnIntrst",
    "ChngInOpnIntrst",
    "TtlTradgVol",
    "TtlTrfVal",
    "TtlNbOfTxsExctd",
    "NewBrdLotQty",
]

COLUMN_MAPPING = {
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


FINAL_COLUMNS = [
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


# ==================================================
# 2. Read one Bhavcopy archive
# ==================================================

def read_bhavcopy_archive(file_path: Path) -> pd.DataFrame:

    with zipfile.ZipFile(file_path, "r") as archive:

        csv_members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_members:
            raise ValueError("No CSV file found inside archive.")

        # NSE Bhavcopy ZIPs should contain one CSV.
        csv_member = csv_members[0]

        with archive.open(csv_member) as file:
            df = pd.read_csv(file)

    return df


# ==================================================
# 3. Transform one day's Bhavcopy
# ==================================================

def transform_bhavcopy(
    raw_df: pd.DataFrame,
    source_filename: str,
) -> pd.DataFrame:

    missing_columns = (
        set(EXPECTED_RAW_COLUMNS)
        - set(raw_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = raw_df.copy()

    # Options only
    df = df[df["OptnTp"].isin(["CE", "PE"])].copy()

    # Initial research universe
    df = df[
        df["TckrSymb"].isin(["NIFTY", "BANKNIFTY"])
    ].copy()

    if df.empty:
        return pd.DataFrame(columns=FINAL_COLUMNS)

    # Date conversion
    date_columns = [
        "TradDt",
        "BizDt",
        "XpryDt",
        "FininstrmActlXpryDt",
    ]

    for column in date_columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce",
        )

    # Rename
    df = df.rename(columns=COLUMN_MAPPING)

    # Data-quality flags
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

    # Preserve source archive for traceability
    df["source_file"] = source_filename

    # Final schema
    df = df[FINAL_COLUMNS]

    return df


# ==================================================
# 4. Process all archives
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    archive_files = sorted(
        RAW_DIR.glob(
            "BhavCopy_NSE_FO_0_0_0_*_F_0000.csv.zip"
        )
    )

    print("=" * 70)
    print("OPTIONLAB — BULK HISTORICAL BHAVCOPY TRANSFORMATION")
    print("=" * 70)

    print(f"Raw directory: {RAW_DIR}")
    print(f"Archives found: {len(archive_files)}")

    transformed_frames = []

    successful_archives = 0
    failed_archives = []

    for index, archive_path in enumerate(
        archive_files,
        start=1,
    ):

        print(
            f"\n[{index}/{len(archive_files)}] "
            f"{archive_path.name}"
        )

        try:

            raw_df = read_bhavcopy_archive(
                archive_path
            )

            transformed_df = transform_bhavcopy(
                raw_df,
                archive_path.name,
            )

            transformed_frames.append(
                transformed_df
            )

            successful_archives += 1

            print(
                f"  Raw rows: {len(raw_df):,} | "
                f"Option rows retained: "
                f"{len(transformed_df):,}"
            )

        except Exception as error:

            failed_archives.append(
                {
                    "filename": archive_path.name,
                    "error": str(error),
                }
            )

            print(f"  ERROR: {error}")

    # ==================================================
    # 5. Combine results
    # ==================================================

    if not transformed_frames:

        raise RuntimeError(
            "No archives were successfully transformed."
        )

    combined_df = pd.concat(
        transformed_frames,
        ignore_index=True,
    )

    # Sort
    combined_df = combined_df.sort_values(
        by=[
            "trade_date",
            "underlying",
            "expiry_date",
            "strike",
            "option_type",
        ]
    ).reset_index(drop=True)

    # ==================================================
    # 6. Save consolidated dataset
    # ==================================================

    combined_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ==================================================
    # 7. Summary
    # ==================================================

    print("\n" + "=" * 70)
    print("TRANSFORMATION SUMMARY")
    print("=" * 70)

    print(f"Archives found:       {len(archive_files):,}")
    print(f"Successfully read:    {successful_archives:,}")
    print(f"Failed archives:      {len(failed_archives):,}")
    print(f"Total output rows:    {len(combined_df):,}")
    print(f"Output columns:       {len(combined_df.columns)}")

    print("\nUnderlying breakdown:")
    print(
        combined_df["underlying"]
        .value_counts()
        .to_string()
    )

    print("\nOption type breakdown:")
    print(
        combined_df["option_type"]
        .value_counts()
        .to_string()
    )

    print("\nTrade-date coverage:")
    print(
        f"First: {combined_df['trade_date'].min()}"
    )
    print(
        f"Last:  {combined_df['trade_date'].max()}"
    )

    print("\nActivity summary:")
    print(
        f"Zero-volume contracts: "
        f"{combined_df['is_zero_volume'].sum():,}"
    )
    print(
        f"Zero-OI contracts: "
        f"{combined_df['is_zero_oi'].sum():,}"
    )
    print(
        f"Traded contracts: "
        f"{combined_df['is_traded'].sum():,}"
    )

    print("\nOutput file:")
    print(OUTPUT_FILE)

    if failed_archives:

        print("\nFAILED ARCHIVES")

        for item in failed_archives:
            print(
                f"{item['filename']}: "
                f"{item['error']}"
            )

        # Save a separate error report
        error_file = (
            OUTPUT_DIR
            / "bulk_transformation_errors.csv"
        )

        pd.DataFrame(
            failed_archives
        ).to_csv(
            error_file,
            index=False,
        )

        print(
            f"\nError report saved to: {error_file}"
        )

    print("\n" + "=" * 70)
    print("BULK TRANSFORMATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()