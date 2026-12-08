
import pandas as pd
import pytest

from optionlab.strategies.candidate_generator import SpreadCandidate
from optionlab.strategies.historical_evaluation import (
    build_expiry_price_lookup,
    evaluate_candidate_on_historical_expiry,
)
from optionlab.strategies.vertical_spreads import SpreadType, VerticalSpread


def sample_expiry_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "trade_date": "2026-12-10",
                "underlying": "NIFTY",
                "actual_expiry_date": "2026-12-10",
                "underlying_price": 26100.0,
            },
            {
                "trade_date": "2026-12-10",
                "underlying": "NIFTY",
                "actual_expiry_date": "2026-12-10",
                "underlying_price": 26100.0,
            },
            {
                "trade_date": "2026-12-09",
                "underlying": "NIFTY",
                "actual_expiry_date": "2026-12-10",
                "underlying_price": 26050.0,
            },
            {
                "trade_date": "2026-12-10",
                "underlying": "BANKNIFTY",
                "actual_expiry_date": "2026-12-10",
                "underlying_price": 59000.0,
            },
        ]
    )


def sample_candidate() -> SpreadCandidate:
    spread = VerticalSpread(
        SpreadType.BULL_CALL,
        26000,
        26100,
        60,
        20,
    )

    return SpreadCandidate(
        underlying="NIFTY",
        trade_date="2026-12-01",
        expiry_date="2026-12-10",
        option_type="CE",
        lot_size=65,
        long_contract_symbol="NIFTY_CE_26000",
        short_contract_symbol="NIFTY_CE_26100",
        spread=spread,
    )


def test_builds_expiry_price_lookup_and_deduplicates_rows():
    lookup = build_expiry_price_lookup(sample_expiry_data())

    assert lookup == {
        ("NIFTY", "2026-12-10"): 26100.0,
        ("BANKNIFTY", "2026-12-10"): 59000.0,
    }


def test_ignores_non_expiry_day_rows():
    data = sample_expiry_data()

    lookup = build_expiry_price_lookup(data)

    # The 26,050 price on 9 December is not used for the 10 December expiry.
    assert lookup[("NIFTY", "2026-12-10")] == 26100.0


def test_rejects_conflicting_prices_for_same_expiry():
    data = sample_expiry_data()

    conflicting_row = data.iloc[0].copy()
    conflicting_row["underlying_price"] = 26101.0

    data = pd.concat(
        [data, pd.DataFrame([conflicting_row])],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Conflicting expiry-day"):
        build_expiry_price_lookup(data)


def test_returns_empty_lookup_when_no_expiry_rows_exist():
    data = sample_expiry_data()
    data = data[data["trade_date"] != data["actual_expiry_date"]]

    assert build_expiry_price_lookup(data) == {}


def test_missing_required_columns_raise_error():
    with pytest.raises(ValueError, match="Missing required columns"):
        build_expiry_price_lookup(pd.DataFrame({"underlying": ["NIFTY"]}))


def test_evaluates_candidate_using_matching_expiry_price():
    lookup = build_expiry_price_lookup(sample_expiry_data())

    result = evaluate_candidate_on_historical_expiry(
        sample_candidate(),
        lookup,
    )

    assert result.price_basis == "expiry_day_underlying_price_proxy"
    assert result.evaluation.expiry_underlying_price == 26100.0
    assert result.evaluation.pnl_per_unit == 60.0
    assert result.evaluation.pnl_per_lot == 3900.0


def test_missing_candidate_expiry_price_raises_key_error():
    with pytest.raises(KeyError, match="No expiry-day underlying price"):
        evaluate_candidate_on_historical_expiry(
            sample_candidate(),
            {},
        )
