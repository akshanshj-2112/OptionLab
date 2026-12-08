
import pytest

from optionlab.strategies.candidate_generator import SpreadCandidate
from optionlab.strategies.evaluation import evaluate_expiry
from optionlab.strategies.vertical_spreads import SpreadType, VerticalSpread


def make_candidate(
    spread_type: SpreadType = SpreadType.BULL_CALL,
    lot_size: int = 65,
) -> SpreadCandidate:
    if spread_type == SpreadType.BULL_CALL:
        spread = VerticalSpread(spread_type, 100, 110, 7, 3)
        option_type = "CE"
    elif spread_type == SpreadType.BEAR_CALL:
        spread = VerticalSpread(spread_type, 110, 100, 2, 6)
        option_type = "CE"
    elif spread_type == SpreadType.BEAR_PUT:
        spread = VerticalSpread(spread_type, 110, 100, 7, 3)
        option_type = "PE"
    else:
        spread = VerticalSpread(spread_type, 100, 110, 2, 6)
        option_type = "PE"

    return SpreadCandidate(
        underlying="NIFTY",
        trade_date="2026-12-01",
        expiry_date="2026-12-10",
        option_type=option_type,
        lot_size=lot_size,
        long_contract_symbol="LONG_LEG",
        short_contract_symbol="SHORT_LEG",
        spread=spread,
    )


def test_evaluates_bull_call_at_maximum_profit():
    candidate = make_candidate()

    result = evaluate_expiry(candidate, underlying_expiry_price=110)

    assert result.pnl_per_unit == 6
    assert result.pnl_per_lot == 390
    assert result.max_profit_per_lot == 390
    assert result.max_loss_per_lot == 260
    assert result.breakeven == 104
    assert result.return_on_max_loss == 1.5


def test_evaluates_bull_call_at_maximum_loss():
    candidate = make_candidate()

    result = evaluate_expiry(candidate, underlying_expiry_price=90)

    assert result.pnl_per_unit == -4
    assert result.pnl_per_lot == -260
    assert result.return_on_max_loss == -1


def test_evaluates_spread_at_breakeven():
    candidate = make_candidate()

    result = evaluate_expiry(candidate, underlying_expiry_price=104)

    assert result.pnl_per_unit == 0
    assert result.pnl_per_lot == 0
    assert result.return_on_max_loss == 0


@pytest.mark.parametrize(
    "spread_type",
    [
        SpreadType.BULL_CALL,
        SpreadType.BEAR_CALL,
        SpreadType.BEAR_PUT,
        SpreadType.BULL_PUT,
    ],
)
def test_expiry_profit_never_exceeds_defined_maximums(spread_type):
    candidate = make_candidate(spread_type)

    for expiry_price in [0, 90, 100, 104, 110, 120, 150]:
        result = evaluate_expiry(candidate, expiry_price)

        assert result.pnl_per_unit <= result.max_profit_per_unit
        assert result.pnl_per_unit >= -result.max_loss_per_unit


@pytest.mark.parametrize("price", [-1, float("inf"), float("nan")])
def test_rejects_invalid_expiry_underlying_price(price):
    candidate = make_candidate()

    with pytest.raises(ValueError):
        evaluate_expiry(candidate, price)


def test_rejects_boolean_expiry_underlying_price():
    candidate = make_candidate()

    with pytest.raises(TypeError):
        evaluate_expiry(candidate, True)
