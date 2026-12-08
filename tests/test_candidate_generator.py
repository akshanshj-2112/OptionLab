
import pandas as pd
import pytest

from optionlab.strategies.candidate_generator import (
    generate_vertical_spreads,
)
from optionlab.strategies.vertical_spreads import SpreadType


def sample_chain() -> pd.DataFrame:
    rows = []

    # Call premiums decrease as strike rises.
    for strike, premium in [(100, 100.0), (200, 50.0)]:
        rows.append(
            {
                "trade_date": "2026-12-01",
                "underlying": "NIFTY",
                "expiry_date": "2026-12-10",
                "strike": strike,
                "option_type": "CE",
                "contract_symbol": f"NIFTY_CE_{strike}",
                "close": premium,
                "volume": 100,
                "lot_size": 65,
                "is_traded": True,
                "has_valid_ohlc": True,
            }
        )

    # Put premiums increase as strike rises.
    for strike, premium in [(100, 50.0), (200, 100.0)]:
        rows.append(
            {
                "trade_date": "2026-12-01",
                "underlying": "NIFTY",
                "expiry_date": "2026-12-10",
                "strike": strike,
                "option_type": "PE",
                "contract_symbol": f"NIFTY_PE_{strike}",
                "close": premium,
                "volume": 100,
                "lot_size": 65,
                "is_traded": True,
                "has_valid_ohlc": True,
            }
        )

    return pd.DataFrame(rows)


def test_generates_all_four_vertical_spread_types():
    candidates = generate_vertical_spreads(sample_chain())

    assert len(candidates) == 4
    assert {c.spread.spread_type for c in candidates} == {
        SpreadType.BULL_CALL,
        SpreadType.BEAR_CALL,
        SpreadType.BEAR_PUT,
        SpreadType.BULL_PUT,
    }


def test_call_and_put_strike_ordering():
    candidates = generate_vertical_spreads(sample_chain())

    for candidate in candidates:
        spread = candidate.spread

        if spread.spread_type == SpreadType.BULL_CALL:
            assert spread.long_strike < spread.short_strike
        elif spread.spread_type == SpreadType.BEAR_CALL:
            assert spread.long_strike > spread.short_strike
        elif spread.spread_type == SpreadType.BEAR_PUT:
            assert spread.long_strike > spread.short_strike
        elif spread.spread_type == SpreadType.BULL_PUT:
            assert spread.long_strike < spread.short_strike


def test_excludes_untraded_contracts():
    chain = sample_chain()
    chain.loc[0, "is_traded"] = False

    candidates = generate_vertical_spreads(chain)

    # The call pair is unavailable, but the put pair remains.
    assert len(candidates) == 2
    assert all(c.option_type == "PE" for c in candidates)


def test_excludes_mismatched_lot_sizes():
    chain = sample_chain()
    chain.loc[1, "lot_size"] = 50

    candidates = generate_vertical_spreads(chain)

    assert len(candidates) == 2
    assert all(c.option_type == "PE" for c in candidates)


def test_max_width_filter():
    candidates = generate_vertical_spreads(
        sample_chain(),
        max_width=50,
    )

    assert candidates == []


def test_empty_chain_returns_empty_list():
    assert generate_vertical_spreads(sample_chain().iloc[0:0]) == []


def test_missing_columns_raise_error():
    with pytest.raises(ValueError, match="Missing required columns"):
        generate_vertical_spreads(pd.DataFrame({"strike": [100]}))
