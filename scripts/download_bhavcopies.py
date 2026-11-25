
"""Download NSE UDiFF F&O Bhavcopy archives for a date range.

Raw ZIP files are preserved unchanged. A download is accepted only after
its ZIP integrity has been checked successfully.
"""

from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "options_chain"
    / "historical"
)

BASE_URL = "https://nsearchives.nseindia.com/content/fo"

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_SECONDS = 30
RETRY_DELAY_SECONDS = 2


def generate_candidate_dates(
    start_date: date,
    end_date: date,
) -> list[date]:
    """Generate weekdays between start_date and end_date, inclusive."""

    dates: list[date] = []
    current_date = start_date

    while current_date <= end_date:
        # Monday = 0 ... Sunday = 6
        if current_date.weekday() < 5:
            dates.append(current_date)

        current_date += timedelta(days=1)

    return dates


def build_filename(trading_date: date) -> str:
    """Build the expected NSE Bhavcopy filename for a date."""

    date_string = trading_date.strftime("%Y%m%d")

    return (
        f"BhavCopy_NSE_FO_0_0_0_"
        f"{date_string}_F_0000.csv.zip"
    )


def build_url(filename: str) -> str:
    """Build the archive URL."""

    return f"{BASE_URL}/{filename}"


def is_valid_zip(file_path: Path) -> bool:
    """Return True if the file is a valid ZIP with no corrupt members."""

    if not file_path.exists():
        return False

    try:
        with zipfile.ZipFile(file_path, "r") as archive:
            bad_member = archive.testzip()

            return bad_member is None

    except (zipfile.BadZipFile, OSError):
        return False


def download_file(url: str, destination: Path) -> bool:
    """Download a file to a temporary path and validate it before accepting."""

    temporary_path = destination.with_suffix(
        destination.suffix + ".part"
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
        },
    )

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            print(
                f"  Attempt {attempt}/{MAX_ATTEMPTS}",
                end=" ... ",
                flush=True,
            )

            with urllib.request.urlopen(
                request,
                timeout=REQUEST_TIMEOUT_SECONDS,
            ) as response:

                with temporary_path.open("wb") as file:
                    while True:
                        chunk = response.read(1024 * 1024)

                        if not chunk:
                            break

                        file.write(chunk)

            if not is_valid_zip(temporary_path):
                print("Downloaded file failed ZIP validation.")

                temporary_path.unlink(missing_ok=True)

                if attempt < MAX_ATTEMPTS:
                    time.sleep(RETRY_DELAY_SECONDS)
                    continue

                return False

            # Only move the file into its final location after validation.
            temporary_path.replace(destination)

            print("Success")

            return True

        except urllib.error.HTTPError as error:
            print(f"HTTP {error.code}")

            temporary_path.unlink(missing_ok=True)

            # A 404 is not a temporary failure.
            if error.code == 404:
                return False

            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_DELAY_SECONDS)

        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as error:

            print(f"Network error: {error}")

            temporary_path.unlink(missing_ok=True)

            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_DELAY_SECONDS)

    return False


def process_date(trading_date: date) -> str:
    """Process one candidate date."""

    filename = build_filename(trading_date)
    destination = RAW_DATA_DIR / filename
    url = build_url(filename)

    print(f"\n{trading_date}:")

    # Existing file: validate it before deciding to skip.
    if destination.exists():

        if is_valid_zip(destination):
            print("  Already exists and ZIP is valid — skipped.")
            return "skipped"

        print("  Existing file is invalid — attempting replacement.")

        destination.unlink()

    success = download_file(url, destination)

    if success:
        return "downloaded"

    return "failed_or_unavailable"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download NSE historical F&O Bhavcopy ZIP files."
    )

    parser.add_argument(
        "--start",
        required=True,
        help="Start date in YYYY-MM-DD format.",
    )

    parser.add_argument(
        "--end",
        required=True,
        help="End date in YYYY-MM-DD format.",
    )

    args = parser.parse_args()

    start_date = date.fromisoformat(args.start)
    end_date = date.fromisoformat(args.end)

    if end_date < start_date:
        raise ValueError("End date cannot be earlier than start date.")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    candidate_dates = generate_candidate_dates(
        start_date,
        end_date,
    )

    print("=" * 60)
    print("OPTIONLAB — NSE BHAVCOPY DOWNLOADER")
    print("=" * 60)

    print(f"Start date:       {start_date}")
    print(f"End date:         {end_date}")
    print(f"Candidate dates:  {len(candidate_dates)}")
    print(f"Output directory: {RAW_DATA_DIR}")

    results = {
        "downloaded": 0,
        "skipped": 0,
        "failed_or_unavailable": 0,
    }

    for trading_date in candidate_dates:
        result = process_date(trading_date)
        results[result] += 1

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)

    print(f"Candidate dates:           {len(candidate_dates)}")
    print(f"Successfully downloaded:   {results['downloaded']}")
    print(f"Already valid / skipped:  {results['skipped']}")
    print(f"Failed / unavailable:     {results['failed_or_unavailable']}")


if __name__ == "__main__":
    main()
