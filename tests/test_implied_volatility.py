
import pytest

from optionlab.pricing.black_scholes import black_scholes_price
from optionlab.pricing.implied_volatility import (
    implied_volatility_bisection,
    implied_volatility_newton,
)


@pytest.mark.parametrize("option_type", ["CALL", "PUT"])
def test_bisection_recovers_known_volatility(option_type):
    known_volatility = 0.27

    market_price = black_scholes_price(
        spot=22500,
        strike=22600,
        time_to_expiry=0.25,
        volatility=known_volatility,
        risk_free_rate=0.06,
        option_type=option_type,
    )

    recovered = implied_volatility_bisection(
        market_price,
        22500,
        22600,
        0.25,
        0.06,
        option_type,
    )

    assert recovered == pytest.approx(known_volatility, abs=1e-7)


def test_bisection_supports_nse_option_type_codes():
    market_price = black_scholes_price(
        100, 100, 0.5, 0.30, 0.05, "CE"
    )

    recovered = implied_volatility_bisection(
        market_price, 100, 100, 0.5, 0.05, "CE"
    )

    assert recovered == pytest.approx(0.30, abs=1e-7)


def test_price_at_lower_bound_returns_zero_volatility():
    recovered = implied_volatility_bisection(
        market_price=0,
        spot=100,
        strike=100,
        time_to_expiry=1,
        risk_free_rate=0,
        option_type="CALL",
    )

    assert recovered == 0.0


def test_price_below_lower_bound_raises():
    with pytest.raises(ValueError):
        implied_volatility_bisection(
            market_price=5,
            spot=100,
            strike=110,
            time_to_expiry=1,
            risk_free_rate=0,
            option_type="PUT",
        )


def test_price_at_upper_bound_raises():
    with pytest.raises(ValueError):
        implied_volatility_bisection(
            market_price=100,
            spot=100,
            strike=100,
            time_to_expiry=1,
            risk_free_rate=0,
            option_type="CALL",
        )


def test_implied_volatility_is_undefined_at_expiry():
    with pytest.raises(ValueError):
        implied_volatility_bisection(
            market_price=10,
            spot=110,
            strike=100,
            time_to_expiry=0,
            risk_free_rate=0.05,
            option_type="CALL",
        )


@pytest.mark.parametrize("option_type", ["CALL", "PUT"])
def test_newton_recovers_known_volatility(option_type):
    known_volatility = 0.32

    market_price = black_scholes_price(
        22500, 22600, 0.25, known_volatility, 0.06, option_type
    )

    recovered = implied_volatility_newton(
        market_price,
        22500,
        22600,
        0.25,
        0.06,
        option_type,
        initial_volatility=0.20,
    )

    assert recovered == pytest.approx(known_volatility, abs=1e-7)


def test_newton_supports_nse_option_type_codes():
    market_price = black_scholes_price(
        100, 100, 0.5, 0.30, 0.05, "CE"
    )

    recovered = implied_volatility_newton(
        market_price, 100, 100, 0.5, 0.05, "CE"
    )

    assert recovered == pytest.approx(0.30, abs=1e-7)


def test_newton_rejects_invalid_initial_volatility():
    with pytest.raises(ValueError):
        implied_volatility_newton(
            10,
            100,
            100,
            1,
            0.05,
            "CALL",
            initial_volatility=0,
        )
