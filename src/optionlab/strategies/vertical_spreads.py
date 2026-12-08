
"""Defined-risk vertical option spreads.

Conventions:
- long_strike / long_premium: the option bought.
- short_strike / short_premium: the option sold.
- net_debit > 0 means a debit paid.
- net_debit < 0 means a credit received.
- Expiry payoff is net profit/loss per underlying unit, excluding costs.
"""

from dataclasses import dataclass
from enum import Enum
import math
from numbers import Integral, Real


class SpreadType(str, Enum):
    BULL_CALL = "bull_call"
    BEAR_PUT = "bear_put"
    BEAR_CALL = "bear_call"
    BULL_PUT = "bull_put"


@dataclass(frozen=True)
class VerticalSpread:
    """A standard vertical spread with two option legs."""

    spread_type: SpreadType
    long_strike: float
    short_strike: float
    long_premium: float
    short_premium: float

    def __post_init__(self) -> None:
        if not isinstance(self.spread_type, SpreadType):
            raise TypeError("spread_type must be a SpreadType enum value.")

        values = {
            "long_strike": self.long_strike,
            "short_strike": self.short_strike,
            "long_premium": self.long_premium,
            "short_premium": self.short_premium,
        }

        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number.")

            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.long_strike <= 0 or self.short_strike <= 0:
            raise ValueError("Strike prices must be positive.")

        if self.long_premium < 0 or self.short_premium < 0:
            raise ValueError("Option premiums cannot be negative.")

        if self.long_strike == self.short_strike:
            raise ValueError("The two strikes must be different.")

        # Standard vertical spread strike ordering.
        if self.spread_type in (
            SpreadType.BULL_CALL,
            SpreadType.BULL_PUT,
        ):
            if self.long_strike >= self.short_strike:
                raise ValueError(
                    f"{self.spread_type.value} requires "
                    "long_strike < short_strike."
                )

        elif self.spread_type in (
            SpreadType.BEAR_PUT,
            SpreadType.BEAR_CALL,
        ):
            if self.long_strike <= self.short_strike:
                raise ValueError(
                    f"{self.spread_type.value} requires "
                    "long_strike > short_strike."
                )

        # Debit spreads must have a positive net debit.
        if self.spread_type in (
            SpreadType.BULL_CALL,
            SpreadType.BEAR_PUT,
        ):
            if self.net_debit <= 0:
                raise ValueError(
                    f"{self.spread_type.value} must be entered "
                    "for a net debit."
                )

            if self.net_debit >= self.width:
                raise ValueError(
                    "Net debit must be less than the spread width."
                )

        # Credit spreads must have a negative net debit.
        elif self.spread_type in (
            SpreadType.BEAR_CALL,
            SpreadType.BULL_PUT,
        ):
            if self.net_debit >= 0:
                raise ValueError(
                    f"{self.spread_type.value} must be entered "
                    "for a net credit."
                )

            if abs(self.net_debit) >= self.width:
                raise ValueError(
                    "Net credit must be less than the spread width."
                )

    @property
    def width(self) -> float:
        """Absolute distance between the two strikes."""
        return abs(self.long_strike - self.short_strike)

    @property
    def net_debit(self) -> float:
        """Premium paid per unit; negative means a credit received."""
        return self.long_premium - self.short_premium

    @property
    def entry_amount(self) -> float:
        """Absolute entry premium per unit."""
        return abs(self.net_debit)

    @property
    def entry_type(self) -> str:
        """Whether the spread is entered for a debit or credit."""
        return "debit" if self.net_debit > 0 else "credit"

    @property
    def max_profit(self) -> float:
        """Maximum possible profit per underlying unit."""
        if self.spread_type in (
            SpreadType.BULL_CALL,
            SpreadType.BEAR_PUT,
        ):
            return self.width - self.net_debit

        return abs(self.net_debit)

    @property
    def max_loss(self) -> float:
        """Maximum possible loss per underlying unit."""
        if self.spread_type in (
            SpreadType.BULL_CALL,
            SpreadType.BEAR_PUT,
        ):
            return self.net_debit

        return self.width - abs(self.net_debit)

    @property
    def breakeven(self) -> float:
        """Expiry breakeven underlying price."""
        if self.spread_type == SpreadType.BULL_CALL:
            return self.long_strike + self.net_debit

        if self.spread_type == SpreadType.BEAR_PUT:
            return self.long_strike - self.net_debit

        if self.spread_type == SpreadType.BEAR_CALL:
            return self.short_strike + abs(self.net_debit)

        if self.spread_type == SpreadType.BULL_PUT:
            return self.short_strike - abs(self.net_debit)

        raise ValueError("Unsupported spread type.")

    def expiry_payoff(self, underlying_price: float) -> float:
        """Return expiry profit/loss per underlying unit.

        The result includes the initial net premium but excludes brokerage,
        taxes, slippage, and other transaction costs.
        """
        if isinstance(underlying_price, bool) or not isinstance(
            underlying_price, Real
        ):
            raise TypeError("underlying_price must be a real number.")

        if not math.isfinite(underlying_price):
            raise ValueError("underlying_price must be finite.")

        if underlying_price < 0:
            raise ValueError("underlying_price cannot be negative.")

        if self.spread_type in (
            SpreadType.BULL_CALL,
            SpreadType.BEAR_CALL,
        ):
            long_intrinsic = max(
                underlying_price - self.long_strike, 0.0
            )
            short_intrinsic = max(
                underlying_price - self.short_strike, 0.0
            )

        else:
            long_intrinsic = max(
                self.long_strike - underlying_price, 0.0
            )
            short_intrinsic = max(
                self.short_strike - underlying_price, 0.0
            )

        return (
            long_intrinsic
            - short_intrinsic
            - self.net_debit
        )

    def expiry_payoff_per_lot(
        self,
        underlying_price: float,
        lot_size: int,
    ) -> float:
        """Return expiry profit/loss for one contract lot."""
        if isinstance(lot_size, bool) or not isinstance(
            lot_size, Integral
        ):
            raise TypeError("lot_size must be an integer.")

        if lot_size <= 0:
            raise ValueError("lot_size must be positive.")

        return self.expiry_payoff(underlying_price) * lot_size
