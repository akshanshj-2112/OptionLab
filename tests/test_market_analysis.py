import pandas as pd
import pytest

from optionlab.pricing.black_scholes import black_scholes_price
from optionlab.pricing.market_analysis import analyze_option_chain_slice


def make_test_chain():
    trade_date = "2025-01-01"
    expiry_date = "2025-02-01"

    time_to_expiry = (
        pd.Timestamp(expiry_date) - pd.Timestamp(trade_date)
    ).days / 365.0

    known_volatility = 0.25

    market_close = black_scholes_price(
        spot=100,
        strike=100,
        time_to_expiry=time_to_expiry,
        volatility=known_volatility,
        risk_free_rate=0.05,
        option_type="CE",
    )

    return pd.DataFrame(
        [
            {
                "trade_date": trade_date,
                "underlying": "NIFTY",
                "actual_expiry_date": expiry_date,
                "strike": 100,
                "option_type": "CE",
                "close": market_close,
                "underlying_price": 100,
                "volume": 1000,
                "lot_size": 25,
                "is_traded": True,
                "has_valid_ohlc": True,
                "contract_symbol": "NIFTY_TEST_CE",
            },
            {
                "trade_date": trade_date,
                "underlying": "NIFTY",
                "actual_expiry_date": expiry_date,
                "strike": 100,
                "option_type": "PE",
                "close": 5,
                "underlying_price": 100,
                "volume": 0,
                "lot_size": 25,
                "is_traded": False,
                "has_valid_ohlc": False,
                "contract_symbol": "NIFTY_TEST_PE",
            },
            {
                "trade_date": trade_date,
                "underlying": "BANKNIFTY",
                "actual_expiry_date": expiry_date,
                "strike": 100,
                "option_type": "CE",
                "close": 10,
                "underlying_price": 100,
                "volume": 100,
                "lot_size": 15,
                "is_traded": True,
                "has_valid_ohlc": True,
                "contract_symbol": "BANKNIFTY_TEST_CE",
            },
        ]
    )


def test_analyze_one_underlying_and_date():
    chain = make_test_chain()

    result = analyze_option_chain_slice(
        chain=chain,
        trade_date="2025-01-01",
        underlying="NIFTY",
        risk_free_rate=0.05,
    )

    # BANKNIFTY row should not be included.
    assert len(result) == 2
    assert set(result["underlying"]) == {"NIFTY"}


def test_market_analysis_recovers_implied_volatility():
    chain = make_test_chain()

    result = analyze_option_chain_slice(
        chain=chain,
        trade_date="2025-01-01",
        underlying="NIFTY",
        risk_free_rate=0.05,
    )

    valid_contract = result.loc[
        result["contract_symbol"] == "NIFTY_TEST_CE"
    ].iloc[0]

    assert valid_contract["analysis_status"] == "analyzed"
    assert valid_contract["implied_volatility"] == pytest.approx(
        0.25, abs=1e-5
    )
    assert valid_contract["bs_price"] == pytest.approx(
        valid_contract["close"], abs=1e-5
    )
    assert valid_contract["delta"] > 0
    assert valid_contract["gamma"] > 0


def test_ineligible_contract_is_preserved_with_reason():
    chain = make_test_chain()

    result = analyze_option_chain_slice(
        chain=chain,
        trade_date="2025-01-01",
        underlying="NIFTY",
        risk_free_rate=0.05,
    )

    invalid_contract = result.loc[
        result["contract_symbol"] == "NIFTY_TEST_PE"
    ].iloc[0]

    assert invalid_contract["analysis_status"] == "not_eligible"
    assert "not traded" in invalid_contract["analysis_message"].lower()
    assert pd.isna(invalid_contract["implied_volatility"])


def test_expiry_day_contract_is_not_analyzed_for_iv():
    chain = make_test_chain()
    chain.loc[0, "actual_expiry_date"] = "2025-01-01"

    result = analyze_option_chain_slice(
        chain=chain,
        trade_date="2025-01-01",
        underlying="NIFTY",
        risk_free_rate=0.05,
    )

    contract = result.loc[
        result["contract_symbol"] == "NIFTY_TEST_CE"
    ].iloc[0]

    assert contract["analysis_status"] == "not_eligible"
    assert "expires on" in contract["analysis_message"]


def test_missing_required_column_raises():
    chain = make_test_chain().drop(columns=["underlying_price"])

    with pytest.raises(ValueError):
        analyze_option_chain_slice(
            chain=chain,
            trade_date="2025-01-01",
            underlying="NIFTY",
            risk_free_rate=0.05,
        )


def test_missing_date_and_underlying_raises():
    chain = make_test_chain()

    with pytest.raises(ValueError):
        analyze_option_chain_slice(
            chain=chain,
            trade_date="2025-01-02",
            underlying="NIFTY",
            risk_free_rate=0.05,
        )