"""Independent Black-Scholes pricing for European options."""

from dataclasses import dataclass
from math import erf, exp, isfinite, log, pi, sqrt


@dataclass(frozen=True)
class BlackScholesResult:
    """Option price and model inputs, expressed per underlying unit."""

    price: float
    option_type: str
    spot: float
    strike: float
    time_to_expiry: float
    volatility: float
    risk_free_rate: float
    dividend_yield: float


def _normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _validate_inputs(
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    option_type: str,
) -> str:
    values = (
        spot,
        strike,
        time_to_expiry,
        volatility,
        risk_free_rate,
        dividend_yield,
    )

    if not all(isfinite(value) for value in values):
        raise ValueError("All numeric inputs must be finite.")

    if spot <= 0:
        raise ValueError("Spot must be positive.")
    if strike <= 0:
        raise ValueError("Strike must be positive.")
    if time_to_expiry < 0:
        raise ValueError("Time to expiry cannot be negative.")
    if volatility < 0:
        raise ValueError("Volatility cannot be negative.")

    normalized_type = option_type.upper()

    if normalized_type in {"CALL", "CE"}:
        return "CALL"
    if normalized_type in {"PUT", "PE"}:
        return "PUT"

    raise ValueError("option_type must be CALL, PUT, CE, or PE.")


def black_scholes_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    option_type: str,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate a European option's Black-Scholes price.

    Rates and volatility are annual decimals.
    Time to expiry is measured in years.
    The returned price is per underlying unit.
    """
    option_type = _validate_inputs(
        spot,
        strike,
        time_to_expiry,
        volatility,
        risk_free_rate,
        dividend_yield,
        option_type,
    )

    # At expiry, the option is worth its intrinsic value.
    if time_to_expiry == 0:
        if option_type == "CALL":
            return max(spot - strike, 0.0)
        return max(strike - spot, 0.0)

    # With zero volatility, the future underlying value is deterministic.
    if volatility == 0:
        discounted_spot = spot * exp(-dividend_yield * time_to_expiry)
        discounted_strike = strike * exp(-risk_free_rate * time_to_expiry)

        if option_type == "CALL":
            return max(discounted_spot - discounted_strike, 0.0)
        return max(discounted_strike - discounted_spot, 0.0)

    sqrt_t = sqrt(time_to_expiry)

    d1 = (
        log(spot / strike)
        + (
            risk_free_rate
            - dividend_yield
            + 0.5 * volatility**2
        )
        * time_to_expiry
    ) / (volatility * sqrt_t)

    d2 = d1 - volatility * sqrt_t

    discounted_spot = spot * exp(-dividend_yield * time_to_expiry)
    discounted_strike = strike * exp(-risk_free_rate * time_to_expiry)

    if option_type == "CALL":
        return (
            discounted_spot * _normal_cdf(d1)
            - discounted_strike * _normal_cdf(d2)
        )

    return (
        discounted_strike * _normal_cdf(-d2)
        - discounted_spot * _normal_cdf(-d1)
    )