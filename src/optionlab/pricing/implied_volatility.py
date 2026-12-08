
"""Implied volatility solvers for European options."""

from math import exp, isfinite

from optionlab.pricing.black_scholes import black_scholes_price
from optionlab.pricing.greeks import black_scholes_greeks


def _validate_inputs(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    option_type: str,
    dividend_yield: float,
    tolerance: float,
    max_iterations: int,
    max_volatility: float,
) -> str:
    values = (
        market_price,
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        dividend_yield,
        tolerance,
        max_volatility,
    )

    if not all(isfinite(value) for value in values):
        raise ValueError("All numeric inputs must be finite.")

    if market_price < 0:
        raise ValueError("Market price cannot be negative.")
    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike must be positive.")
    if time_to_expiry <= 0:
        raise ValueError("Implied volatility is undefined at expiry.")
    if tolerance <= 0:
        raise ValueError("Tolerance must be positive.")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")
    if max_volatility <= 0:
        raise ValueError("max_volatility must be positive.")

    normalized_type = option_type.upper()

    if normalized_type in {"CALL", "CE"}:
        normalized_type = "CALL"
    elif normalized_type in {"PUT", "PE"}:
        normalized_type = "PUT"
    else:
        raise ValueError("option_type must be CALL, PUT, CE, or PE.")

    return normalized_type


def _validate_market_price(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    option_type: str,
    dividend_yield: float,
    tolerance: float,
) -> tuple[float, float]:
    """Validate theoretical bounds and return lower and upper bounds."""

    discounted_spot = spot * exp(-dividend_yield * time_to_expiry)
    discounted_strike = strike * exp(-risk_free_rate * time_to_expiry)

    if option_type == "CALL":
        lower_bound = max(discounted_spot - discounted_strike, 0.0)
        upper_bound = discounted_spot
    else:
        lower_bound = max(discounted_strike - discounted_spot, 0.0)
        upper_bound = discounted_strike

    if market_price < lower_bound - tolerance:
        raise ValueError("Market price is below the theoretical lower bound.")

    if market_price >= upper_bound:
        raise ValueError("Market price must be below the theoretical upper bound.")

    return lower_bound, upper_bound


def implied_volatility_bisection(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    option_type: str,
    dividend_yield: float = 0.0,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    max_volatility: float = 5.0,
) -> float:
    """
    Solve implied volatility using bisection.

    Returns annualized volatility as a decimal.
    """
    option_type = _validate_inputs(
        market_price,
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        option_type,
        dividend_yield,
        tolerance,
        max_iterations,
        max_volatility,
    )

    lower_bound, _ = _validate_market_price(
        market_price,
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        option_type,
        dividend_yield,
        tolerance,
    )

    if market_price <= lower_bound + tolerance:
        return 0.0

    low = 0.0
    high = max_volatility

    high_price = black_scholes_price(
        spot,
        strike,
        time_to_expiry,
        high,
        risk_free_rate,
        option_type,
        dividend_yield,
    )

    if high_price < market_price:
        raise ValueError(
            "Could not bracket implied volatility. "
            "Try increasing max_volatility."
        )

    for _ in range(max_iterations):
        mid = (low + high) / 2.0

        model_price = black_scholes_price(
            spot,
            strike,
            time_to_expiry,
            mid,
            risk_free_rate,
            option_type,
            dividend_yield,
        )

        if abs(model_price - market_price) <= tolerance:
            return mid

        if model_price < market_price:
            low = mid
        else:
            high = mid

        if high - low <= tolerance:
            return (low + high) / 2.0

    raise RuntimeError("Bisection did not converge within max_iterations.")


def implied_volatility_newton(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    option_type: str,
    dividend_yield: float = 0.0,
    initial_volatility: float = 0.20,
    tolerance: float = 1e-8,
    max_iterations: int = 100,
    min_vega: float = 1e-10,
    max_volatility: float = 5.0,
) -> float:
    """
    Solve implied volatility using Newton-Raphson.

    Returns annualized volatility as a decimal.
    """
    if not isfinite(initial_volatility):
        raise ValueError("Initial volatility must be finite.")

    if not isfinite(min_vega) or min_vega <= 0:
        raise ValueError("min_vega must be finite and positive.")

    option_type = _validate_inputs(
        market_price,
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        option_type,
        dividend_yield,
        tolerance,
        max_iterations,
        max_volatility,
    )

    if initial_volatility <= 0 or initial_volatility > max_volatility:
        raise ValueError("Initial volatility must be in (0, max_volatility].")

    lower_bound, _ = _validate_market_price(
        market_price,
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        option_type,
        dividend_yield,
        tolerance,
    )

    if market_price <= lower_bound + tolerance:
        return 0.0

    volatility = initial_volatility

    for _ in range(max_iterations):
        model_price = black_scholes_price(
            spot,
            strike,
            time_to_expiry,
            volatility,
            risk_free_rate,
            option_type,
            dividend_yield,
        )

        price_error = model_price - market_price

        if abs(price_error) <= tolerance:
            return volatility

        greeks = black_scholes_greeks(
            spot,
            strike,
            time_to_expiry,
            volatility,
            risk_free_rate,
            option_type,
            dividend_yield,
        )

        if greeks.vega < min_vega:
            raise RuntimeError(
                "Newton-Raphson stopped because Vega is too small."
            )

        new_volatility = volatility - price_error / greeks.vega

        if not 0 < new_volatility <= max_volatility:
            raise RuntimeError(
                "Newton-Raphson produced an invalid volatility step."
            )

        volatility = new_volatility

    raise RuntimeError(
        "Newton-Raphson did not converge within max_iterations."
    )
