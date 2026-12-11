"""Capital- and risk-aware options strategy recommender with ML volatility gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from optionlab.backtesting.costs import (
    NSEOptionCostModel,
    calculate_option_order_cost,
    sum_costs,
)
from optionlab.backtesting.straddle_backtest import (
    StraddleBacktestConfig,
    select_atm_structure,
)
from optionlab.strategies.candidate_generator import generate_vertical_spreads
from optionlab.strategies.vertical_spreads import SpreadType


MarketView = Literal["auto", "bullish", "bearish", "neutral"]


@dataclass(frozen=True)
class UserRiskProfile:
    """Investor capital, risk appetite, and soft-tolerance parameters."""

    investment_capital: float
    max_risk_pct: float = 0.05
    risk_tolerance_multiplier: float = 1.20  # e.g., 5.0% target allows up to 6.0%
    market_view: MarketView = "auto"
    min_dte: int = 3
    max_dte: int = 21
    min_leg_volume: int = 250
    top_n: int = 5
    risk_free_rate: float = 0.065

    def __post_init__(self) -> None:
        if self.investment_capital <= 0:
            raise ValueError("investment_capital must be positive.")
        if not 0.005 <= self.max_risk_pct <= 0.50:
            raise ValueError("max_risk_pct must be between 0.5% and 50%.")
        if self.risk_tolerance_multiplier < 1.0:
            raise ValueError("risk_tolerance_multiplier must be >= 1.0.")
        if self.market_view not in ("auto", "bullish", "bearish", "neutral"):
            raise ValueError(f"Unsupported market_view: {self.market_view!r}")
        if self.min_dte < 1 or self.max_dte < self.min_dte:
            raise ValueError("Invalid DTE bounds.")
        if self.top_n < 1:
            raise ValueError("top_n must be at least 1.")

    @property
    def target_risk_rupees(self) -> float:
        return self.investment_capital * self.max_risk_pct

    @property
    def hard_max_risk_rupees(self) -> float:
        return self.target_risk_rupees * self.risk_tolerance_multiplier


@dataclass(frozen=True)
class StrategyRecommendation:
    """A concrete, position-sized, cost-adjusted strategy recommendation."""

    rank: int
    strategy_name: str
    direction: str
    vol_bias: str
    underlying: str
    trade_date: str
    expiry_date: str
    dte: int
    legs_summary: str
    lots: int
    lot_size: int
    max_loss_total: float
    max_profit_total: float | None
    risk_pct_of_capital: float
    risk_fit_status: str  # "exact" or "within_tolerance"
    estimated_entry_cost: float
    breakeven_summary: str
    prob_of_profit: float
    regime_alignment: float
    composite_score: float
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _prob_spot_above(spot: float, level: float, t_years: float, r: float, sigma: float) -> float:
    """Black-Scholes lognormal probability that S_T > level."""
    if level <= 0 or spot <= 0:
        return 0.5
    if t_years <= 0 or sigma <= 0:
        return 1.0 if spot > level else 0.0
    d2 = (np.log(spot / level) + (r - 0.5 * sigma * sigma) * t_years) / (
        sigma * np.sqrt(t_years)
    )
    return float(norm.cdf(d2))


def _size_position(
    max_loss_per_lot: float,
    profile: UserRiskProfile,
) -> tuple[int, str]:
    """Compute executable lot count with soft risk tolerance."""
    if max_loss_per_lot <= 0 or max_loss_per_lot > profile.hard_max_risk_rupees:
        return 0, "exceeds_limit"
    if max_loss_per_lot > profile.target_risk_rupees:
        return 1, "within_tolerance"
    lots = max(1, int(profile.target_risk_rupees // max_loss_per_lot))
    return lots, "exact"


def _regime_score(vol_bias: str, vol_iv_ratio: float | None) -> float:
    """Score how well a strategy's vega bias fits the ML volatility forecast vs ATM IV."""
    if vol_iv_ratio is None or not np.isfinite(vol_iv_ratio):
        return 0.50
    if vol_bias == "long_vol":
        return float(np.clip(0.50 + 2.0 * (vol_iv_ratio - 1.0), 0.10, 1.0))
    if vol_bias == "short_vol":
        return float(np.clip(0.50 + 2.0 * (1.0 - vol_iv_ratio), 0.10, 1.0))
    return 0.50


def _direction_matches(direction: str, view: MarketView) -> bool:
    if view == "auto":
        return True
    return direction == view


def _score_candidate(
    *,
    prob_of_profit: float,
    reward_to_risk: float,
    regime_alignment: float,
    risk_pct: float,
    target_risk_pct: float,
    cost_to_risk: float,
    risk_fit_status: str,
) -> float:
    """Composite ranking score balancing POP, risk-reward, ML vol regime, and costs."""
    rr_capped = min(max(reward_to_risk, 0.0), 3.0) / 3.0
    overshoot_penalty = 0.0
    if risk_fit_status == "within_tolerance" and target_risk_pct > 0:
        overshoot_penalty = 0.15 * max(0.0, (risk_pct - target_risk_pct) / target_risk_pct)
    cost_penalty = min(cost_to_risk * 1.5, 0.20)

    return float(
        0.35 * prob_of_profit
        + 0.35 * regime_alignment
        + 0.30 * rr_capped
        - overshoot_penalty
        - cost_penalty
    )


def recommend_strategies(
    entry_chain: pd.DataFrame,
    profile: UserRiskProfile,
    *,
    underlying: str = "NIFTY",
    forecast_vol: float | None = None,
    atm_iv: float | None = None,
    cost_model: NSEOptionCostModel = NSEOptionCostModel(),
) -> list[StrategyRecommendation]:
    """Generate and rank the top capital- and risk-sized strategies for one chain."""
    if entry_chain.empty:
        return []

    sym = underlying.upper()
    chain = entry_chain[
        entry_chain["underlying"].astype(str).str.upper().eq(sym)
    ].copy()
    if chain.empty:
        return []

    chain["trade_date"] = pd.to_datetime(chain["trade_date"]).dt.normalize()
    chain["expiry_date"] = pd.to_datetime(chain["expiry_date"]).dt.normalize()
    chain["actual_expiry_date"] = pd.to_datetime(chain["actual_expiry_date"]).dt.normalize()
    chain = chain[chain["expiry_date"].eq(chain["actual_expiry_date"])].copy()
    if chain.empty:
        return []

    trade_date = pd.Timestamp(chain["trade_date"].iloc[0])
    trade_day = trade_date.strftime("%Y-%m-%d")
    spot = float(pd.to_numeric(chain["underlying_price"], errors="coerce").dropna().median())
    if not np.isfinite(spot) or spot <= 0:
        return []

    vol_iv_ratio = (
        float(forecast_vol / atm_iv)
        if forecast_vol is not None and atm_iv is not None and atm_iv > 0
        else None
    )
    sigma_for_pop = (
        float(forecast_vol)
        if forecast_vol is not None and forecast_vol > 0
        else (float(atm_iv) if atm_iv is not None and atm_iv > 0 else 0.15)
    )

    raw_recs: list[dict] = []

    # 1. Vertical spreads (Bull Call, Bear Call, Bull Put, Bear Put)
    max_spread_width = 500.0 if sym == "NIFTY" else 1000.0
    spread_candidates = generate_vertical_spreads(chain, max_width=max_spread_width)
    vol_map = chain.set_index("contract_symbol")["volume"].to_dict()

    for cand in spread_candidates:
        spread = cand.spread
        expiry = pd.Timestamp(cand.expiry_date).normalize()
        dte = int((expiry - trade_date).days)
        if not (profile.min_dte <= dte <= profile.max_dte):
            continue

        # Stale-quote, moneyness & liquidity guardrails
        if spread.max_loss < 0.10 * spread.width:
            continue
        if min(float(spread.long_premium), float(spread.short_premium)) < 5.0:
            continue
        if max(abs(spread.long_strike / spot - 1.0), abs(spread.short_strike / spot - 1.0)) > 0.08:
            continue
        long_vol = int(vol_map.get(cand.long_contract_symbol, 0) or 0)
        short_vol = int(vol_map.get(cand.short_contract_symbol, 0) or 0)
        if min(long_vol, short_vol) < profile.min_leg_volume:
            continue

        stype = spread.spread_type
        if stype in (SpreadType.BULL_CALL, SpreadType.BULL_PUT):
            direction = "bullish"
        else:
            direction = "bearish"
        if not _direction_matches(direction, profile.market_view):
            continue

        vol_bias = "long_vol" if stype in (SpreadType.BULL_CALL, SpreadType.BEAR_PUT) else "short_vol"

        max_loss_lot = float(spread.max_loss * cand.lot_size)
        max_profit_lot = float(spread.max_profit * cand.lot_size)
        lots, fit_status = _size_position(max_loss_lot, profile)
        if lots == 0:
            continue

        qty = lots * int(cand.lot_size)
        entry_cost = sum_costs(
            [
                calculate_option_order_cost(float(spread.long_premium), qty, "BUY", cost_model),
                calculate_option_order_cost(float(spread.short_premium), qty, "SELL", cost_model),
            ]
        ).total_cost

        total_max_loss = max_loss_lot * lots + entry_cost
        total_max_profit = max(0.0, max_profit_lot * lots - entry_cost)
        if total_max_profit <= entry_cost or (total_max_profit / total_max_loss) < 0.15:
            continue

        risk_pct = total_max_loss / profile.investment_capital
        if total_max_loss > profile.hard_max_risk_rupees * 1.02:
            continue

        t_years = dte / 365.0
        p_above_be = _prob_spot_above(spot, float(spread.breakeven), t_years, profile.risk_free_rate, sigma_for_pop)
        pop = p_above_be if direction == "bullish" else (1.0 - p_above_be)
        reg_align = _regime_score(vol_bias, vol_iv_ratio)
        rr = total_max_profit / total_max_loss if total_max_loss > 0 else 0.0
        score = _score_candidate(
            prob_of_profit=pop,
            reward_to_risk=rr,
            regime_alignment=reg_align,
            risk_pct=risk_pct,
            target_risk_pct=profile.max_risk_pct,
            cost_to_risk=entry_cost / total_max_loss if total_max_loss > 0 else 0.0,
            risk_fit_status=fit_status,
        )

        legs_summary = (
            f"BUY {spread.long_strike:.0f} {cand.option_type} @ ₹{spread.long_premium:.1f} / "
            f"SELL {spread.short_strike:.0f} {cand.option_type} @ ₹{spread.short_premium:.1f}"
        )
        be_text = f"{'>' if direction == 'bullish' else '<'} {spread.breakeven:,.0f}"
        vol_note = (
            f"Vol/IV={vol_iv_ratio:.2f} ({'favorable' if reg_align >= 0.55 else 'neutral'} for {vol_bias.replace('_', ' ')})"
            if vol_iv_ratio is not None
            else "No ML vol signal supplied"
        )
        fit_note = (
            f"within +{int((profile.risk_tolerance_multiplier - 1) * 100)}% soft risk tolerance"
            if fit_status == "within_tolerance"
            else "within exact risk budget"
        )
        rationale = (
            f"{lots} lot(s) caps max loss at ₹{total_max_loss:,.0f} ({risk_pct:.2%} of capital, {fit_note}); "
            f"POP {pop:.0%}, net R:R {rr:.2f}x; {vol_note}."
        )

        raw_recs.append(
            {
                "strategy_name": stype.value,
                "direction": direction,
                "vol_bias": vol_bias,
                "underlying": sym,
                "trade_date": trade_day,
                "expiry_date": expiry.strftime("%Y-%m-%d"),
                "dte": dte,
                "legs_summary": legs_summary,
                "lots": lots,
                "lot_size": int(cand.lot_size),
                "max_loss_total": float(total_max_loss),
                "max_profit_total": float(total_max_profit),
                "risk_pct_of_capital": float(risk_pct),
                "risk_fit_status": fit_status,
                "estimated_entry_cost": float(entry_cost),
                "breakeven_summary": be_text,
                "prob_of_profit": float(pop),
                "regime_alignment": float(reg_align),
                "composite_score": float(score),
                "rationale": rationale,
            }
        )

    # 2. Neutral Volatility Structures (Long ATM Straddle & Short ATM Iron Butterfly)
    if _direction_matches("neutral", profile.market_view):
        wing_width = 500.0 if sym == "NIFTY" else 1000.0
        expiries = sorted(chain["actual_expiry_date"].dropna().unique())
        straddle_cfg = StraddleBacktestConfig(
            underlying=sym,
            wing_width=wing_width,
            min_leg_volume=profile.min_leg_volume,
            min_wing_volume=max(50, profile.min_leg_volume // 5),
            max_risk_per_lot=profile.hard_max_risk_rupees,
            risk_free_rate=profile.risk_free_rate,
        )

        for exp_ts in expiries:
            expiry = pd.Timestamp(exp_ts).normalize()
            dte = int((expiry - trade_date).days)
            if not (profile.min_dte <= dte <= profile.max_dte):
                continue

            exp_chain = chain[chain["actual_expiry_date"].eq(expiry)]
            struct = select_atm_structure(exp_chain, trade_date, spot, straddle_cfg)
            if struct is None:
                continue

            strike = struct["strike"]
            lot_size = struct["lot_size"]
            call_p = struct["call_premium"]
            put_p = struct["put_premium"]
            t_years = dte / 365.0

            # 2a. Long ATM Straddle
            lots, fit_status = _size_position(struct["long_max_loss_per_lot"], profile)
            if lots > 0:
                qty = lots * lot_size
                entry_cost = sum_costs(
                    [
                        calculate_option_order_cost(call_p, qty, "BUY", cost_model),
                        calculate_option_order_cost(put_p, qty, "BUY", cost_model),
                    ]
                ).total_cost
                total_loss = struct["long_max_loss_per_lot"] * lots + entry_cost
                risk_pct = total_loss / profile.investment_capital
                if total_loss <= profile.hard_max_risk_rupees * 1.02:
                    be_low = strike - (call_p + put_p)
                    be_high = strike + (call_p + put_p)
                    pop = (1.0 - _prob_spot_above(spot, be_low, t_years, profile.risk_free_rate, sigma_for_pop)) + _prob_spot_above(
                        spot, be_high, t_years, profile.risk_free_rate, sigma_for_pop
                    )
                    reg_align = _regime_score("long_vol", vol_iv_ratio)
                    score = _score_candidate(
                        prob_of_profit=pop,
                        reward_to_risk=2.0,
                        regime_alignment=reg_align,
                        risk_pct=risk_pct,
                        target_risk_pct=profile.max_risk_pct,
                        cost_to_risk=entry_cost / total_loss,
                        risk_fit_status=fit_status,
                    )
                    raw_recs.append(
                        {
                            "strategy_name": "long_straddle",
                            "direction": "neutral",
                            "vol_bias": "long_vol",
                            "underlying": sym,
                            "trade_date": trade_day,
                            "expiry_date": expiry.strftime("%Y-%m-%d"),
                            "dte": dte,
                            "legs_summary": f"BUY {strike:.0f} CE @ ₹{call_p:.1f} + BUY {strike:.0f} PE @ ₹{put_p:.1f}",
                            "lots": lots,
                            "lot_size": lot_size,
                            "max_loss_total": float(total_loss),
                            "max_profit_total": None,
                            "risk_pct_of_capital": float(risk_pct),
                            "risk_fit_status": fit_status,
                            "estimated_entry_cost": float(entry_cost),
                            "breakeven_summary": f"< {be_low:,.0f} or > {be_high:,.0f}",
                            "prob_of_profit": float(pop),
                            "regime_alignment": float(reg_align),
                            "composite_score": float(score),
                            "rationale": (
                                f"{lots} lot(s) long gamma; max loss ₹{total_loss:,.0f} ({risk_pct:.2%}, {fit_status}); "
                                f"POP {pop:.0%}, uncapped move upside."
                            ),
                        }
                    )

            # 2b. Short ATM Iron Butterfly (defined-risk short vol)
            if struct["has_wings"]:
                lots, fit_status = _size_position(struct["short_max_loss_per_lot"], profile)
                if lots > 0:
                    qty = lots * lot_size
                    wc_p = struct["wing_call_premium"]
                    wp_p = struct["wing_put_premium"]
                    entry_cost = sum_costs(
                        [
                            calculate_option_order_cost(call_p, qty, "SELL", cost_model),
                            calculate_option_order_cost(put_p, qty, "SELL", cost_model),
                            calculate_option_order_cost(wc_p, qty, "BUY", cost_model),
                            calculate_option_order_cost(wp_p, qty, "BUY", cost_model),
                        ]
                    ).total_cost
                    total_loss = struct["short_max_loss_per_lot"] * lots + entry_cost
                    total_profit = max(0.0, struct["iron_butterfly_credit"] * lot_size * lots - entry_cost)
                    if total_profit <= entry_cost or (total_profit / total_loss) < 0.15:
                        continue
                    risk_pct = total_loss / profile.investment_capital
                    if total_loss <= profile.hard_max_risk_rupees * 1.02:
                        net_cr = struct["iron_butterfly_credit"]
                        be_low = strike - net_cr
                        be_high = strike + net_cr
                        pop = _prob_spot_above(spot, be_low, t_years, profile.risk_free_rate, sigma_for_pop) - _prob_spot_above(
                            spot, be_high, t_years, profile.risk_free_rate, sigma_for_pop
                        )
                        reg_align = _regime_score("short_vol", vol_iv_ratio)
                        rr = total_profit / total_loss if total_loss > 0 else 0.0
                        score = _score_candidate(
                            prob_of_profit=pop,
                            reward_to_risk=rr,
                            regime_alignment=reg_align,
                            risk_pct=risk_pct,
                            target_risk_pct=profile.max_risk_pct,
                            cost_to_risk=entry_cost / total_loss,
                            risk_fit_status=fit_status,
                        )
                        raw_recs.append(
                            {
                                "strategy_name": "short_iron_butterfly",
                                "direction": "neutral",
                                "vol_bias": "short_vol",
                                "underlying": sym,
                                "trade_date": trade_day,
                                "expiry_date": expiry.strftime("%Y-%m-%d"),
                                "dte": dte,
                                "legs_summary": (
                                    f"SELL {strike:.0f} CE/PE + BUY {strike + wing_width:.0f} CE / "
                                    f"{strike - wing_width:.0f} PE"
                                ),
                                "lots": lots,
                                "lot_size": lot_size,
                                "max_loss_total": float(total_loss),
                                "max_profit_total": float(total_profit),
                                "risk_pct_of_capital": float(risk_pct),
                                "risk_fit_status": fit_status,
                                "estimated_entry_cost": float(entry_cost),
                                "breakeven_summary": f"{be_low:,.0f} to {be_high:,.0f}",
                                "prob_of_profit": float(pop),
                                "regime_alignment": float(reg_align),
                                "composite_score": float(score),
                                "rationale": (
                                    f"{lots} lot(s) defined-risk VRP harvest; max loss ₹{total_loss:,.0f} "
                                    f"({risk_pct:.2%}, {fit_status}); POP {pop:.0%}, net R:R {rr:.2f}x."
                                ),
                            }
                        )

    if not raw_recs:
        return []

    # Diversify: keep the best candidate per (strategy_name, expiry_date) first, then rank globally
    raw_recs.sort(key=lambda r: r["composite_score"], reverse=True)
    selected: list[dict] = []
    seen_buckets: set[tuple[str, str]] = set()
    for rec in raw_recs:
        bucket = (rec["strategy_name"], rec["expiry_date"])
        if bucket in seen_buckets:
            continue
        seen_buckets.add(bucket)
        selected.append(rec)
        if len(selected) >= profile.top_n:
            break

    return [
        StrategyRecommendation(rank=idx, **rec)
        for idx, rec in enumerate(selected, start=1)
    ]