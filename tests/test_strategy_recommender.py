import pandas as pd
import pytest

from optionlab.backtesting.costs import NSEOptionCostModel
from optionlab.strategies.recommender import (
    UserRiskProfile,
    _size_position,
    recommend_strategies,
)


def _synthetic_chain() -> pd.DataFrame:
    rows = []
    spot = 24000.0
    for strike, ce_p, pe_p in [
        (23500.0, 560.0, 40.0),
        (23800.0, 310.0, 95.0),
        (24000.0, 180.0, 170.0),
        (24200.0, 90.0, 290.0),
        (24500.0, 35.0, 540.0),
    ]:
        for opt_type, price in (("CE", ce_p), ("PE", pe_p)):
            rows.append(
                {
                    "trade_date": "2026-11-02",
                    "underlying": "NIFTY",
                    "expiry_date": "2026-11-09",
                    "actual_expiry_date": "2026-11-09",
                    "contract_symbol": f"NIFTY26NOV{int(strike)}{opt_type}",
                    "option_type": opt_type,
                    "strike": strike,
                    "close": price,
                    "volume": 5000,
                    "lot_size": 75,
                    "underlying_price": spot,
                    "is_traded": True,
                    "has_valid_ohlc": True,
                }
            )
    return pd.DataFrame(rows)


def test_soft_risk_tolerance_accepts_5_5_pct_when_target_is_5_pct() -> None:
    profile = UserRiskProfile(
        investment_capital=200_000.0,
        max_risk_pct=0.05,  # Target ₹10,000
        risk_tolerance_multiplier=1.20,  # Hard cap ₹12,000 (6%)
    )
    lots_exact, status_exact = _size_position(4_500.0, profile)
    lots_soft, status_soft = _size_position(11_000.0, profile)  # 5.5% of ₹2L
    lots_reject, status_reject = _size_position(13_000.0, profile)

    assert (lots_exact, status_exact) == (2, "exact")
    assert (lots_soft, status_soft) == (1, "within_tolerance")
    assert (lots_reject, status_reject) == (0, "exceeds_limit")


def test_recommender_ranks_strategies_and_respects_view_and_risk() -> None:
    chain = _synthetic_chain()
    profile = UserRiskProfile(
        investment_capital=200_000.0,
        max_risk_pct=0.05,
        risk_tolerance_multiplier=1.20,
        market_view="bullish",
        top_n=3,
    )
    recs = recommend_strategies(
        chain,
        profile,
        underlying="NIFTY",
        forecast_vol=0.11,
        atm_iv=0.15,  # Rich IV -> favors credit spreads (bull_put)
        cost_model=NSEOptionCostModel(),
    )

    assert len(recs) >= 1
    assert all(r.direction == "bullish" for r in recs)
    assert all(r.max_loss_total <= profile.hard_max_risk_rupees * 1.02 for r in recs)
    assert recs[0].rank == 1
    assert recs[0].strategy_name == "bull_put"