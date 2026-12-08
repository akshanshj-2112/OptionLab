from math import exp
import pytest

from optionlab.pricing.black_scholes import black_scholes_price


def test_at_the_money_call_benchmark():
    price = black_scholes_price(
        spot=100,
        strike=100,
        time_to_expiry=1,
        volatility=0.20,
        risk_free_rate=0.05,
        option_type="CALL",
    )

    assert price == pytest.approx(10.4506, abs=1e-4)


def test_at_the_money_put_benchmark():
    price = black_scholes_price(
        spot=100,
        strike=100,
        time_to_expiry=1,
        volatility=0.20,
        risk_free_rate=0.05,
        option_type="PUT",
    )

    assert price == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity():
    spot = 100
    strike = 105
    time_to_expiry = 0.5
    volatility = 0.25
    rate = 0.06
    dividend_yield = 0.01

    call = black_scholes_price(
        spot, strike, time_to_expiry, volatility,
        rate, "CALL", dividend_yield,
    )
    put = black_scholes_price(
        spot, strike, time_to_expiry, volatility,
        rate, "PUT", dividend_yield,
    )

    expected_difference = (
        spot * __import__("math").exp(-dividend_yield * time_to_expiry)
        - strike * __import__("math").exp(-rate * time_to_expiry)
    )

    assert call - put == pytest.approx(expected_difference)


def test_call_at_expiry_is_intrinsic_value():
    assert black_scholes_price(
        110, 100, 0, 0.20, 0.05, "CE"
    ) == pytest.approx(10)


def test_put_at_expiry_is_intrinsic_value():
    assert black_scholes_price(
        90, 100, 0, 0.20, 0.05, "PE"
    ) == pytest.approx(10)


def test_zero_volatility_call():
    # With zero volatility, price is the discounted deterministic payoff.
    assert black_scholes_price(
        100, 100, 1, 0, 0.05, "CALL"
    ) == pytest.approx(100 - 100 * __import__("math").exp(-0.05))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spot": 0},
        {"strike": 0},
        {"time_to_expiry": -1},
        {"volatility": -0.1},
        {"option_type": "INVALID"},
    ],
)
def test_invalid_inputs_raise_value_error(kwargs):
    inputs = {
        "spot": 100,
        "strike": 100,
        "time_to_expiry": 1,
        "volatility": 0.20,
        "risk_free_rate": 0.05,
        "option_type": "CALL",
    }
    inputs.update(kwargs)

    with pytest.raises(ValueError):
        black_scholes_price(**inputs)