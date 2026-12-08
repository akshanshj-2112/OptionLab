
"""Historical expiry evaluation using expiry-day underlying price proxies.

The underlying_price field is treated as an expiry-day market-price proxy.
It is not assumed to be the official exchange settlement price.

This module evaluates terminal P/L only. It does not model execution costs,
slippage, or whether entry premiums were executable.
"""

from dataclasses import dataclass
from datetime import date
from numbers import Real
import math

import pandas as pd

from optionlab.strategies.candidate_generator import SpreadCandidate
from optionlab.strategies.evaluation import ExpiryEvaluation, evaluate_expiry


_REQUIRED_COLUMNS = {
    "trade_date",
    "underlying",
    "actual_expiry_date",
    "underlying_price",
}


def _date_key(value: object) -> str:
    """Convert a date-like value to a normalized YYYY-MM-DD key."""
    parsed = pd.to_datetime(value, errors="raise")
    return parsed.strftime("%Y-%m-%d")


def build_expiry_price_lookup(
    data: pd.DataFrame,
) -> dict[tuple[str, str], float]:
    """Build (underlying, actual_expiry_date) -> expiry-day price lookup.

    Rows are included only when the option-chain trade date equals the
    contract's actual expiry date.

    Multiple option rows may contain the same underlying price. Identical
    prices are deduplicated. Conflicting prices for the same underlying
    and expiry are rejected.
    """
    missing = _REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if data.empty:
        return {}

    frame = data[list(_REQUIRED_COLUMNS)].copy()

    frame["trade_date"] = pd.to_datetime(
        frame["trade_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    frame["actual_expiry_date"] = pd.to_datetime(
        frame["actual_expiry_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    frame["underlying"] = frame["underlying"].astype(str).str.strip()

    frame["underlying_price"] = pd.to_numeric(
        frame["underlying_price"], errors="coerce"
    )

    expiry_rows = frame[
        frame["trade_date"].eq(frame["actual_expiry_date"])
        & frame["underlying"].ne("")
        & frame["underlying_price"].gt(0)
        & frame["underlying_price"].notna()
    ].copy()

    if expiry_rows.empty:
        return {}

    lookup: dict[tuple[str, str], float] = {}

    grouped = expiry_rows.groupby(
        ["underlying", "actual_expiry_date"],
        sort=True,
    )["underlying_price"]

    for (underlying, expiry_date), prices in grouped:
        unique_prices = prices.unique()

        if len(unique_prices) != 1:
            raise ValueError(
                "Conflicting expiry-day underlying prices for "
                f"{underlying} on {expiry_date}: "
                f"{sorted(float(price) for price in unique_prices)}"
            )

        price = float(unique_prices[0])

        if not math.isfinite(price):
            raise ValueError(
                f"Non-finite expiry price for {underlying} on {expiry_date}."
            )

        lookup[(str(underlying), str(expiry_date))] = price

    return lookup


@dataclass(frozen=True)
class HistoricalExpiryEvaluation:
    """Candidate evaluation using a historical expiry-day price proxy."""

    evaluation: ExpiryEvaluation
    price_basis: str = "expiry_day_underlying_price_proxy"


def evaluate_candidate_on_historical_expiry(
    candidate: SpreadCandidate,
    expiry_price_lookup: dict[tuple[str, str], float],
) -> HistoricalExpiryEvaluation:
    """Evaluate a candidate using its underlying and expiry-date lookup."""
    key = (
        candidate.underlying,
        _date_key(candidate.expiry_date),
    )

    if key not in expiry_price_lookup:
        raise KeyError(
            "No expiry-day underlying price found for "
            f"{candidate.underlying} on {key[1]}."
        )

    expiry_price = expiry_price_lookup[key]

    if isinstance(expiry_price, bool) or not isinstance(expiry_price, Real):
        raise TypeError("Expiry lookup price must be a real number.")

    if not math.isfinite(expiry_price) or expiry_price <= 0:
        raise ValueError("Expiry lookup price must be finite and positive.")

    result = evaluate_expiry(
        candidate,
        underlying_expiry_price=float(expiry_price),
    )

    return HistoricalExpiryEvaluation(evaluation=result)
