
import pytest

from optionlab.strategies.vertical_spreads import (
    SpreadType,
    VerticalSpread,
)


@pytest.mark.parametrize(
    (
        "kind",
        "long_strike",
        "short_strike",
        "long_premium",
        "short_premium",
        "breakeven",
        "max_profit",
        "max_loss",
        "test_price",
    ),
    [
        # Bull call: debit spread, long lower-strike call.
        (SpreadType.BULL_CALL, 100, 110, 7, 3, 104, 6, 4, 110),
        # Bear put: debit spread, long higher-strike put.
        (SpreadType.BEAR_PUT, 110, 100, 7, 3, 106, 6, 4, 100),
    ],
)
def test_debit_spreads_expiry_metrics(
    kind,
    long_strike,
    short_strike,
    long_premium,
    short_premium,
    breakeven,
    max_profit,
    max_loss,
    test_price,
):
    spread = VerticalSpread(
        kind,
        long_strike,
        short_strike,
        long_premium,
        short_premium,
    )

    assert spread.entry_type == "debit"
    assert spread.net_debit == 4
    assert spread.breakeven == breakeven
    assert spread.max_profit == max_profit
    assert spread.max_loss == max_loss
    assert spread.expiry_payoff(test_price) == max_profit


@pytest.mark.parametrize(
    (
        "kind",
        "long_strike",
        "short_strike",
        "long_premium",
        "short_premium",
        "breakeven",
        "test_price",
    ),
    [
        # Bear call: credit spread, long higher-strike call.
        (SpreadType.BEAR_CALL, 110, 100, 2, 6, 104, 100),
        # Bull put: credit spread, long lower-strike put.
        (SpreadType.BULL_PUT, 100, 110, 2, 6, 106, 110),
    ],
)
def test_credit_spreads_expiry_metrics(
    kind,
    long_strike,
    short_strike,
    long_premium,
    short_premium,
    breakeven,
    test_price,
):
    spread = VerticalSpread(
        kind,
        long_strike,
        short_strike,
        long_premium,
        short_premium,
    )

    assert spread.entry_type == "credit"
    assert spread.net_debit == -4
    assert spread.entry_amount == 4
    assert spread.breakeven == breakeven
    assert spread.max_profit == 4
    assert spread.max_loss == 6
    assert spread.expiry_payoff(test_price) == 4


def test_expiry_payoff_at_and_around_breakeven():
    spread = VerticalSpread(
        SpreadType.BULL_CALL,
        100,
        110,
        7,
        3,
    )

    assert spread.expiry_payoff(103) == -1
    assert spread.expiry_payoff(104) == 0
    assert spread.expiry_payoff(105) == 1


@pytest.mark.parametrize(
    "args",
    [
        # Wrong strike ordering.
        (SpreadType.BULL_CALL, 110, 100, 7, 3),
        (SpreadType.BEAR_PUT, 100, 110, 7, 3),
        (SpreadType.BEAR_CALL, 100, 110, 2, 6),
        (SpreadType.BULL_PUT, 110, 100, 2, 6),

        # Zero premium / zero debit.
        (SpreadType.BULL_CALL, 100, 110, 0, 0),

        # Debit greater than spread width.
        (SpreadType.BULL_CALL, 100, 110, 12, 1),

        # Wrong entry direction for credit spreads.
        (SpreadType.BEAR_CALL, 110, 100, 6, 2),
        (SpreadType.BULL_PUT, 100, 110, 6, 2),
    ],
)
def test_rejects_invalid_vertical_spread(args):
    with pytest.raises(ValueError):
        VerticalSpread(*args)


@pytest.mark.parametrize("lot_size", [0, -1, 1.5, True])
def test_lot_size_must_be_positive_integer(lot_size):
    spread = VerticalSpread(
        SpreadType.BULL_CALL,
        100,
        110,
        7,
        3,
    )

    with pytest.raises((ValueError, TypeError)):
        spread.expiry_payoff_per_lot(107, lot_size)


def test_expiry_payoff_per_lot():
    spread = VerticalSpread(
        SpreadType.BULL_CALL,
        100,
        110,
        7,
        3,
    )

    assert spread.expiry_payoff_per_lot(110, 25) == 150
