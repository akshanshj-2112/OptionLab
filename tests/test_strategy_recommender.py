"""Unit tests for the quantitative options strategy recommender."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from optionlab.backtesting.costs import NSEOptionCostModel
from optionlab.strategies.recommender import (
    UserRiskProfile,
    _size_position,
    blend_horizon_volatility,
    estimate_expiry_forward_and_iv,
    evaluate_payoff_distribution,
    recommend_strategies,
)


def _bs_price(fwd: float, strike: float, t: float, r: float, sigma: float, opt_type: str) -> float:
    disc = np.exp(-r * t)
    s_sqrt_t = sigma * np.sqrt(t)
    d1 = (np.log(fwd / strike) + 0.5 * sigma * sigma * t) / s_sqrt_t
    d2 = d1 - s_sqrt_t
    if opt_type == "CE":
        return float(disc * (fwd * norm.cdf(d1) - strike * norm.cdf(d2)))
    return float(disc * (strike * norm.cdf(-d2) - fwd * norm.cdf(-d1)))


def _make_synthetic_chain(
    spot: float = 25000.0,
    fwd: float = 25040.0,
    market_iv: float = 0.18,
    dte: int = 7,
    r: float = 0.065,
    lot_size: int = 65,
) -> pd.DataFrame:
    t = dte / 365.0
    trade_date = pd.Timestamp("2026-12-01")
    expiry = trade_date + pd.Timedelta(days=dte)
    rows = []
    for strike in range(24300, 25750, 50):
        for opt_type in ("CE", "PE"):
            px = max(_bs_price(fwd, float(strike), t, r, market_iv, opt_type), 1.0)
            rows.append(
                {
                    "trade_date": trade_date,
                    "underlying": "NIFTY",
                    "expiry_date": expiry,
                    "actual_expiry_date": expiry,
                    "strike": float(strike),
                    "option_type": opt_type,
                    "contract_symbol": f"NIFTY{strike}{opt_type}",
                    "close": round(px, 2),
                    "volume": 5000,
                    "lot_size": lot_size,
                    "underlying_price": spot,
                    "is_traded": True,
                    "has_valid_ohlc": True,
                }
            )
    return pd.DataFrame(rows)


def test_soft_risk_tolerance_accepts_5_5_pct_when_target_is_5_pct() -> None:
    profile = UserRiskProfile(investment_capital=200_000.0, max_risk_pct=0.05, risk_tolerance_multiplier=1.20)
    lots, status = _size_position(11_000.0, profile)  # 5.5% of 200k
    assert lots == 1
    assert status == "within_tolerance"

    lots_rej, status_rej = _size_position(13_000.0, profile)  # 6.5% > 6.0% soft cap
    assert lots_rej == 0
    assert status_rej == "exceeds_limit"


def test_put_call_parity_forward_and_iv_recovery() -> None:
    chain = _make_synthetic_chain(spot=25000.0, fwd=25045.0, market_iv=0.18, dte=7)
    fwd, iv = estimate_expiry_forward_and_iv(chain, spot=25000.0, t_years=7 / 365.0, risk_free_rate=0.065)
    assert abs(fwd - 25045.0) < 1.0
    assert abs(iv - 0.18) < 0.002


def test_additive_variance_blending_weights_long_dte_toward_expiry_iv() -> None:
    short_eff = blend_horizon_volatility(0.10, 0.20, dte=5, forecast_horizon_days=7)
    long_eff = blend_horizon_volatility(0.10, 0.20, dte=14, forecast_horizon_days=7)
    assert np.isclose(short_eff, 0.10)
    assert np.isclose(long_eff, np.sqrt(0.5 * 0.10**2 + 0.5 * 0.20**2))


def test_exact_payoff_distribution_zero_cost_fair_call_has_zero_ev() -> None:
    fwd, k, t, sigma = 25000.0, 25000.0, 10 / 365.0, 0.16
    fair_undiscounted = _bs_price(fwd, k, t, 0.0, sigma, "CE")
    exp_pnl, std_pnl, pop, bes = evaluate_payoff_distribution(
        forward=fwd,
        t_years=t,
        sigma=sigma,
        legs=[("CE", k, +1, fair_undiscounted)],
        qty=65,
        entry_cost=0.0,
    )
    assert abs(exp_pnl) < 1e-4
    assert std_pnl > 0.0
    assert 0.30 < pop < 0.40
    assert len(bes) == 1 and abs(bes[0] - (k + fair_undiscounted)) < 0.05


def test_recommender_surfaces_positive_ev_short_vol_when_ml_vol_below_iv() -> None:
    chain = _make_synthetic_chain(spot=25000.0, fwd=25040.0, market_iv=0.20, dte=7)
    profile = UserRiskProfile(investment_capital=200_000.0, max_risk_pct=0.05, market_view="auto")
    recs = recommend_strategies(
        chain,
        profile,
        underlying="NIFTY",
        forecast_vol=0.11,
        atm_iv=0.20,
        cost_model=NSEOptionCostModel(),
    )
    assert len(recs) >= 1
    assert all(r.expected_pnl > 0.0 for r in recs)
    assert all(r.vol_bias == "short_vol" for r in recs)
    # Ranked strictly descending by Expected Sharpe
    # Ranked strictly descending by Annualized Expected Return on Risk
    rors = [r.annualized_expected_ror for r in recs]
    assert rors == sorted(rors, reverse=True)


def test_recommender_stays_in_cash_when_no_vol_edge_exists() -> None:
    chain = _make_synthetic_chain(spot=25000.0, fwd=25040.0, market_iv=0.16, dte=7)
    profile = UserRiskProfile(investment_capital=200_000.0, max_risk_pct=0.05, market_view="auto")
    recs = recommend_strategies(
        chain,
        profile,
        underlying="NIFTY",
        forecast_vol=0.16,
        atm_iv=0.16,
        cost_model=NSEOptionCostModel(),
    )
    assert recs == []