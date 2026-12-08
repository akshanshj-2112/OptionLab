
"""Generate defined-risk vertical spread candidates from an EOD option chain."""

from dataclasses import dataclass
from numbers import Integral

import pandas as pd

from optionlab.strategies.vertical_spreads import SpreadType, VerticalSpread


_REQUIRED_COLUMNS = {
    "trade_date",
    "underlying",
    "expiry_date",
    "strike",
    "option_type",
    "contract_symbol",
    "close",
    "volume",
    "lot_size",
    "is_traded",
    "has_valid_ohlc",
}


@dataclass(frozen=True)
class SpreadCandidate:
    """A vertical spread with the market-data context required for research."""

    underlying: str
    trade_date: str
    expiry_date: str
    option_type: str
    lot_size: int
    long_contract_symbol: str
    short_contract_symbol: str
    spread: VerticalSpread


def generate_vertical_spreads(
    chain: pd.DataFrame,
    max_width: float | None = None,
) -> list[SpreadCandidate]:
    """Generate valid vertical spreads from one or more EOD chain rows.

    Premiums use the daily close. These are research marking prices, not
    guaranteed executable bid/ask prices.

    Only traded contracts with valid OHLC, positive volume, positive close,
    and valid lot size are considered. Both legs must share trade date,
    underlying, expiry, option type, and lot size.
    """
    missing = _REQUIRED_COLUMNS - set(chain.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if max_width is not None:
        if max_width <= 0:
            raise ValueError("max_width must be positive.")

    if chain.empty:
        return []

    data = chain.copy()

    # Only contracts with usable observed trading activity.
    data = data[
        data["is_traded"].eq(True)
        & data["has_valid_ohlc"].eq(True)
        & data["volume"].gt(0)
        & data["close"].gt(0)
        & data["strike"].gt(0)
        & data["lot_size"].gt(0)
        & data["option_type"].isin(["CE", "PE"])
    ].copy()

    if data.empty:
        return []

    grouping = [
        "trade_date",
        "underlying",
        "expiry_date",
        "option_type",
    ]

    duplicate_keys = grouping + ["strike"]
    if data.duplicated(duplicate_keys).any():
        raise ValueError(
            "Duplicate traded contracts found for the same date, "
            "underlying, expiry, option type, and strike."
        )

    candidates: list[SpreadCandidate] = []

    for keys, group in data.groupby(grouping, sort=False):
        trade_date, underlying, expiry_date, option_type = keys

        group = group.sort_values("strike")

        # Convert the relevant columns to tuples once. Avoid pandas
        # row access inside the O(n^2) strike-pair loop.
        records = list(
            group[
                [
                    "strike",
                    "close",
                    "lot_size",
                    "contract_symbol",
                ]
            ].itertuples(index=False, name=None)
        )

        for i in range(len(records) - 1):
            lower_strike, lower_premium, lower_lot, lower_symbol = records[i]

            for j in range(i + 1, len(records)):
                higher_strike, higher_premium, higher_lot, higher_symbol = (
                    records[j]
                )

                width = float(higher_strike - lower_strike)

                if max_width is not None and width > max_width:
                    # Strikes are sorted, so all later widths are larger.
                    break

                if int(lower_lot) != int(higher_lot):
                    continue

                if option_type == "CE":
                    definitions = (
                        (
                            SpreadType.BULL_CALL,
                            lower_strike,
                            higher_strike,
                            lower_premium,
                            higher_premium,
                            lower_symbol,
                            higher_symbol,
                        ),
                        (
                            SpreadType.BEAR_CALL,
                            higher_strike,
                            lower_strike,
                            higher_premium,
                            lower_premium,
                            higher_symbol,
                            lower_symbol,
                        ),
                    )
                else:
                    definitions = (
                        (
                            SpreadType.BEAR_PUT,
                            higher_strike,
                            lower_strike,
                            higher_premium,
                            lower_premium,
                            higher_symbol,
                            lower_symbol,
                        ),
                        (
                            SpreadType.BULL_PUT,
                            lower_strike,
                            higher_strike,
                            lower_premium,
                            higher_premium,
                            lower_symbol,
                            higher_symbol,
                        ),
                    )

                for (
                    spread_type,
                    long_strike,
                    short_strike,
                    long_premium,
                    short_premium,
                    long_symbol,
                    short_symbol,
                ) in definitions:
                    try:
                        spread = VerticalSpread(
                            spread_type=spread_type,
                            long_strike=float(long_strike),
                            short_strike=float(short_strike),
                            long_premium=float(long_premium),
                            short_premium=float(short_premium),
                        )
                    except ValueError:
                        continue

                    candidates.append(
                        SpreadCandidate(
                            underlying=str(underlying),
                            trade_date=str(trade_date),
                            expiry_date=str(expiry_date),
                            option_type=option_type,
                            lot_size=int(lower_lot),
                            long_contract_symbol=str(long_symbol),
                            short_contract_symbol=str(short_symbol),
                            spread=spread,
                        )
                    )

    return candidates
