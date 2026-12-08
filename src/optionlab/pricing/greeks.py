"""Analytical Greeks for European options under Black-Scholes."""

from dataclasses import dataclass
from math import erf, exp, isfinite, log, pi, sqrt


@dataclass(frozen=True)
class Greeks:
    """Black-Scholes Greeks per underlying unit."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _normal_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def black_scholes_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    option_type: str,
    dividend_yield: float = 0.0,
) -> Greeks:
    """
    Calculate analytical European option Greeks.

    Inputs:
        spot, strike: price units
        time_to_expiry: years
        volatility: annualized decimal
        risk_free_rate, dividend_yield: annual decimal rates

    Outputs:
        Vega and Rho are per 1.00 change in volatility/rate.
        Theta is per year of calendar time passing.
    """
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

    option_type = option_type.upper()
    if option_type in {"CE", "CALL"}:
        option_type = "CALL"
    elif option_type in {"PE", "PUT"}:
        option_type = "PUT"
    else:
        raise ValueError("option_type must be CALL, PUT, CE, or PE.")

    # Degenerate cases: use a stable convention.
    if time_to_expiry == 0 or volatility == 0:
        if time_to_expiry == 0:
            if option_type == "CALL":
                delta = 1.0 if spot > strike else 0.0
                if spot == strike:
                    delta = 0.5
            else:
                delta = -1.0 if spot < strike else 0.0
                if spot == strike:
                    delta = -0.5
        else:
            discounted_spot = spot * exp(-dividend_yield * time_to_expiry)
            discounted_strike = strike * exp(-risk_free_rate * time_to_expiry)

            if discounted_spot == discounted_strike:
                delta = 0.5 * exp(-dividend_yield * time_to_expiry)
                if option_type == "PUT":
                    delta = -delta
            elif option_type == "CALL":
                delta = (
                    exp(-dividend_yield * time_to_expiry)
                    if discounted_spot > discounted_strike
                    else 0.0
                )
            else:
                delta = (
                    -exp(-dividend_yield * time_to_expiry)
                    if discounted_spot < discounted_strike
                    else 0.0
                )

        return Greeks(
            delta=delta,
            gamma=0.0,
            vega=0.0,
            theta=0.0,
            rho=0.0,
        )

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

    pdf_d1 = _normal_pdf(d1)
    discount_q = exp(-dividend_yield * time_to_expiry)
    discount_r = exp(-risk_free_rate * time_to_expiry)

    gamma = discount_q * pdf_d1 / (spot * volatility * sqrt_t)
    vega = spot * discount_q * pdf_d1 * sqrt_t

    common_theta = (
        -spot * discount_q * pdf_d1 * volatility / (2.0 * sqrt_t)
    )

    if option_type == "CALL":
        delta = discount_q * _normal_cdf(d1)

        theta = (
            common_theta
            - risk_free_rate * strike * discount_r * _normal_cdf(d2)
            + dividend_yield * spot * discount_q * _normal_cdf(d1)
        )

        rho = strike * time_to_expiry * discount_r * _normal_cdf(d2)

    else:
        delta = discount_q * (_normal_cdf(d1) - 1.0)

        theta = (
            common_theta
            + risk_free_rate * strike * discount_r * _normal_cdf(-d2)
            - dividend_yield * spot * discount_q * _normal_cdf(-d1)
        )

        rho = -strike * time_to_expiry * discount_r * _normal_cdf(-d2)

    return Greeks(
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        rho=rho,
    )