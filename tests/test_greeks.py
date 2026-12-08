import pytest

from optionlab.pricing.black_scholes import black_scholes_price
from optionlab.pricing.greeks import black_scholes_greeks


def test_at_the_money_call_greeks():
    result = black_scholes_greeks(
        spot=100,
        strike=100,
        time_to_expiry=1,
        volatility=0.20,
        risk_free_rate=0.05,
        option_type="CALL",
    )

    assert result.delta == pytest.approx(0.6368307, abs=1e-6)
    assert result.gamma == pytest.approx(0.0187620, abs=1e-6)
    assert result.vega == pytest.approx(37.5240, abs=1e-3)
    assert result.theta == pytest.approx(-6.4140, abs=1e-3)
    assert result.rho == pytest.approx(53.2325, abs=1e-3)


def test_at_the_money_put_greeks():
    result = black_scholes_greeks(
        spot=100,
        strike=100,
        time_to_expiry=1,
        volatility=0.20,
        risk_free_rate=0.05,
        option_type="PUT",
    )

    assert result.delta == pytest.approx(-0.3631693, abs=1e-6)
    assert result.gamma == pytest.approx(0.0187620, abs=1e-6)
    assert result.vega == pytest.approx(37.5240, abs=1e-3)
    assert result.theta == pytest.approx(-1.6579, abs=1e-3)
    assert result.rho == pytest.approx(-41.8905, abs=1e-3)


@pytest.mark.parametrize("option_type", ["CALL", "PUT"])
def test_delta_matches_price_finite_difference(option_type):
    spot = 100
    bump = 0.01

    greeks = black_scholes_greeks(
        spot, 100, 0.75, 0.25, 0.05, option_type
    )

    price_up = black_scholes_price(
        spot + bump, 100, 0.75, 0.25, 0.05, option_type
    )
    price_down = black_scholes_price(
        spot - bump, 100, 0.75, 0.25, 0.05, option_type
    )

    numerical_delta = (price_up - price_down) / (2 * bump)

    assert greeks.delta == pytest.approx(numerical_delta, abs=1e-5)


@pytest.mark.parametrize("option_type", ["CALL", "PUT"])
def test_vega_matches_price_finite_difference(option_type):
    volatility = 0.25
    bump = 0.0001

    greeks = black_scholes_greeks(
        100, 100, 0.75, volatility, 0.05, option_type
    )

    price_up = black_scholes_price(
        100, 100, 0.75, volatility + bump, 0.05, option_type
    )
    price_down = black_scholes_price(
        100, 100, 0.75, volatility - bump, 0.05, option_type
    )

    numerical_vega = (price_up - price_down) / (2 * bump)

    assert greeks.vega == pytest.approx(numerical_vega, abs=1e-4)


def test_expiry_greeks_use_stable_convention():
    result = black_scholes_greeks(
        100, 100, 0, 0.20, 0.05, "CALL"
    )

    assert result.delta == pytest.approx(0.5)
    assert result.gamma == 0
    assert result.vega == 0
    assert result.theta == 0
    assert result.rho == 0


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        black_scholes_greeks(
            100, 100, 1, 0.20, 0.05, "INVALID"
        )