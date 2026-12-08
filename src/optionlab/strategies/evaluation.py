
"""Expiry evaluation for generated vertical spread candidates.

This module evaluates terminal profit/loss using the spread's entry premiums
and the underlying price at expiry.

Transaction costs, slippage, and bid-ask execution are not included.
"""

from dataclasses import dataclass
from numbers import Integral, Real
import math

from optionlab.strategies.candidate_generator import SpreadCandidate
from optionlab.strategies.vertical_spreads import SpreadType


@dataclass(frozen=True)
class ExpiryEvaluation:
    """Expiry results for one vertical spread candidate.

    P/L and risk values are expressed in the account currency, typically INR.

    return_on_max_loss is a ratio:
        1.0 means a profit equal to maximum possible loss;
        -1.0 means the maximum possible loss was incurred.
    """

    underlying: str
    trade_date: str
    expiry_date: str
    option_type: str
    spread_type: SpreadType
    expiry_underlying_price: float

    pnl_per_unit: float
    pnl_per_lot: float

    max_profit_per_unit: float
    max_loss_per_unit: float
    max_profit_per_lot: float
    max_loss_per_lot: float

    breakeven: float
    return_on_max_loss: float


def evaluate_expiry(
    candidate: SpreadCandidate,
    underlying_expiry_price: float,
) -> ExpiryEvaluation:
    """Evaluate a candidate's P/L at expiry, before transaction costs."""

    if isinstance(underlying_expiry_price, bool) or not isinstance(
        underlying_expiry_price, Real
    ):
        raise TypeError("underlying_expiry_price must be a real number.")

    if not math.isfinite(underlying_expiry_price):
        raise ValueError("underlying_expiry_price must be finite.")

    if underlying_expiry_price < 0:
        raise ValueError("underlying_expiry_price cannot be negative.")

    lot_size = candidate.lot_size

    if isinstance(lot_size, bool) or not isinstance(lot_size, Integral):
        raise TypeError("candidate lot_size must be an integer.")

    if lot_size <= 0:
        raise ValueError("candidate lot_size must be positive.")

    spread = candidate.spread

    pnl_per_unit = spread.expiry_payoff(float(underlying_expiry_price))
    pnl_per_lot = pnl_per_unit * lot_size

    max_profit_per_unit = spread.max_profit
    max_loss_per_unit = spread.max_loss

    max_profit_per_lot = max_profit_per_unit * lot_size
    max_loss_per_lot = max_loss_per_unit * lot_size

    return ExpiryEvaluation(
        underlying=candidate.underlying,
        trade_date=candidate.trade_date,
        expiry_date=candidate.expiry_date,
        option_type=candidate.option_type,
        spread_type=spread.spread_type,
        expiry_underlying_price=float(underlying_expiry_price),
        pnl_per_unit=pnl_per_unit,
        pnl_per_lot=pnl_per_lot,
        max_profit_per_unit=max_profit_per_unit,
        max_loss_per_unit=max_loss_per_unit,
        max_profit_per_lot=max_profit_per_lot,
        max_loss_per_lot=max_loss_per_lot,
        breakeven=spread.breakeven,
        return_on_max_loss=pnl_per_unit / max_loss_per_unit,
    )
