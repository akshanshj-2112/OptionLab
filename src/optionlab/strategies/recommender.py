"""Quantitative, capital- and risk-aware options strategy recommender.

Ranks liquid, defined-risk NIFTY/BANKNIFTY structures using exact multi-leg
payoff integration under an expiry-specific put-call-parity forward and
skew-preserving, additive-variance blended volatility (ML horizon forecast +
expiry ATM IV). Enforces configurable minimum reward-to-risk, minimum POP,
and maximum lot-count guardrails while ranking by annualized expected return
on max loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq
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
OptionLeg = tuple[Literal["CE", "PE"], float, int, float]  # (type, strike, +1/-1, premium)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


@dataclass(frozen=True)
class UserRiskProfile:
    """Investor capital, risk appetite, and execution constraints."""

    investment_capital: float
    max_risk_pct: float = 0.05
    risk_tolerance_multiplier: float = 1.20  # e.g. 5.0% target -> 6.0% hard cap
    market_view: MarketView = "auto"
    min_dte: int = 3
    max_dte: int = 21
    min_leg_volume: int = 250
    top_n: int = 5
    risk_free_rate: float = 0.065
    forecast_horizon_days: int = 7  # 5 trading days ~= 7 calendar days
    min_reward_to_risk: float = 0.50  # Require Max Profit / Max Loss >= 0.50
    min_pop: float = 0.45  # Require Probability of Profit >= 45%
    max_lots: int = 10  # Cap executable lots per trade
    require_positive_ev: bool = True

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
        if self.forecast_horizon_days < 1:
            raise ValueError("forecast_horizon_days must be at least 1.")
        if self.min_reward_to_risk < 0.0:
            raise ValueError("min_reward_to_risk must be non-negative.")
        if not 0.0 <= self.min_pop <= 1.0:
            raise ValueError("min_pop must be between 0.0 and 1.0.")
        if self.max_lots < 1:
            raise ValueError("max_lots must be at least 1.")

    @property
    def target_risk_rupees(self) -> float:
        return self.investment_capital * self.max_risk_pct

    @property
    def hard_max_risk_rupees(self) -> float:
        return self.target_risk_rupees * self.risk_tolerance_multiplier


@dataclass(frozen=True)
class StrategyRecommendation:
    """A position-sized strategy evaluated by exact payoff distribution moments."""

    rank: int
    strategy_name: str
    direction: str
    vol_bias: str
    underlying: str
    trade_date: str
    expiry_date: str
    dte: int
    legs: list[OptionLeg]
    legs_summary: str
    lots: int
    lot_size: int
    implied_forward: float
    expiry_atm_iv: float
    effective_vol: float
    max_loss_total: float
    max_profit_total: float | None
    reward_to_risk: float | None
    expected_pnl: float
    pnl_std: float
    expected_return_on_risk: float
    annualized_expected_ror: float
    expected_sharpe: float
    risk_pct_of_capital: float
    risk_fit_status: str  # "exact" or "within_tolerance"
    estimated_entry_cost: float
    breakeven_summary: str
    prob_of_profit: float
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _black76_price(
    forward: float,
    strike: float,
    t_years: float,
    r: float,
    sigma: float,
    opt_type: Literal["CE", "PE"],
) -> float:
    """European Black-76 option price."""
    disc = float(np.exp(-r * t_years))
    if t_years <= 0.0 or sigma <= 0.0:
        intr = max(forward - strike, 0.0) if opt_type == "CE" else max(strike - forward, 0.0)
        return float(disc * intr)
    s_sqrt_t = sigma * np.sqrt(t_years)
    d1 = (np.log(forward / strike) + 0.5 * sigma * sigma * t_years) / s_sqrt_t
    d2 = d1 - s_sqrt_t
    if opt_type == "CE":
        return float(disc * (forward * norm.cdf(d1) - strike * norm.cdf(d2)))
    return float(disc * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1)))


def _black76_implied_vol(
    forward: float,
    strike: float,
    t_years: float,
    r: float,
    price: float,
    opt_type: Literal["CE", "PE"],
) -> float | None:
    """Invert Black-76 IV; returns None if price violates discounted intrinsic floor."""
    if forward <= 0.0 or strike <= 0.0 or t_years <= 0.0 or price <= 0.0:
        return None
    disc = float(np.exp(-r * t_years))
    intr = disc * (max(forward - strike, 0.0) if opt_type == "CE" else max(strike - forward, 0.0))
    if price <= intr + 1e-6:
        return None
    low_val = _black76_price(forward, strike, t_years, r, 0.01, opt_type) - price
    high_val = _black76_price(forward, strike, t_years, r, 3.00, opt_type) - price
    if low_val >= 0.0 or high_val <= 0.0:
        return None
    return float(
        brentq(
            lambda sig: _black76_price(forward, strike, t_years, r, sig, opt_type) - price,
            0.01,
            3.00,
            xtol=1e-5,
        )
    )


def _black76_straddle(
    forward: float,
    strike: float,
    t_years: float,
    r: float,
    sigma: float,
) -> float:
    """European Black-76 ATM straddle price."""
    return _black76_price(forward, strike, t_years, r, sigma, "CE") + _black76_price(
        forward, strike, t_years, r, sigma, "PE"
    )


def _black76_net_vega(
    forward: float,
    t_years: float,
    r: float,
    sigma: float,
    legs: list[OptionLeg],
) -> float:
    """Exact Black-76 net Vega per unit (identical for CE and PE at strike K)."""
    if forward <= 0.0 or t_years <= 0.0 or sigma <= 0.0:
        return 0.0
    disc = float(np.exp(-r * t_years))
    sqrt_t = float(np.sqrt(t_years))
    s_sqrt_t = sigma * sqrt_t
    total = 0.0
    for _, strike, side, _ in legs:
        d1 = (np.log(forward / strike) + 0.5 * sigma * sigma * t_years) / s_sqrt_t
        total += side * disc * forward * float(norm.pdf(d1)) * sqrt_t
    return float(total)


def estimate_expiry_forward_and_iv(
    exp_chain: pd.DataFrame,
    spot: float,
    t_years: float,
    risk_free_rate: float,
    fallback_iv: float | None = None,
) -> tuple[float, float]:
    """Infer expiry implied forward via put-call parity and invert expiry ATM IV."""
    theoretical_fwd = float(spot * np.exp(risk_free_rate * t_years))
    default_iv = float(fallback_iv) if (fallback_iv is not None and fallback_iv > 0) else 0.15

    if exp_chain.empty or t_years <= 0:
        return theoretical_fwd, default_iv

    valid = exp_chain[
        pd.to_numeric(exp_chain["close"], errors="coerce").gt(0)
        & exp_chain["option_type"].isin(["CE", "PE"])
    ].copy()
    if valid.empty:
        return theoretical_fwd, default_iv

    valid["close"] = pd.to_numeric(valid["close"], errors="coerce")
    valid["strike"] = pd.to_numeric(valid["strike"], errors="coerce")
    valid["volume"] = pd.to_numeric(valid["volume"], errors="coerce").fillna(0)

    ce = valid[valid["option_type"] == "CE"].groupby("strike")[["close", "volume"]].last()
    pe = valid[valid["option_type"] == "PE"].groupby("strike")[["close", "volume"]].last()
    paired = ce.merge(
        pe,
        how="inner",
        left_index=True,
        right_index=True,
        suffixes=("_ce", "_pe"),
    )
    if paired.empty:
        return theoretical_fwd, default_iv

    liquid = paired[(paired["volume_ce"] > 0) & (paired["volume_pe"] > 0)]
    pool = liquid if not liquid.empty else paired
    pool = pool.copy()
    pool["dist"] = np.abs(pool.index.to_numpy(dtype=float) - spot)
    nearest = pool.sort_values("dist").head(3)

    # Put-call parity: F = K + exp(rT) * (C - P)
    ert = float(np.exp(risk_free_rate * t_years))
    strikes = nearest.index.to_numpy(dtype=float)
    implied_fwds = strikes + ert * (
        nearest["close_ce"].to_numpy(dtype=float) - nearest["close_pe"].to_numpy(dtype=float)
    )
    fwd = float(np.median(implied_fwds))
    if not np.isfinite(fwd) or abs(fwd / spot - 1.0) > 0.05:
        fwd = theoretical_fwd

    # Invert Black-76 on the closest ATM straddle for expiry-specific ATM IV
    atm_row = nearest.iloc[0]
    atm_k = float(nearest.index[0])
    mkt_straddle = float(atm_row["close_ce"] + atm_row["close_pe"])

    low_val = _black76_straddle(fwd, atm_k, t_years, risk_free_rate, 0.01) - mkt_straddle
    high_val = _black76_straddle(fwd, atm_k, t_years, risk_free_rate, 3.00) - mkt_straddle
    if low_val < 0.0 < high_val:
        expiry_iv = float(
            brentq(
                lambda sig: _black76_straddle(fwd, atm_k, t_years, risk_free_rate, sig) - mkt_straddle,
                0.01,
                3.00,
                xtol=1e-6,
            )
        )
    else:
        expiry_iv = default_iv

    return fwd, expiry_iv


def blend_horizon_volatility(
    forecast_vol: float | None,
    expiry_atm_iv: float,
    dte: int,
    forecast_horizon_days: int = 7,
) -> float:
    """Additive-variance blend of ML horizon forecast and expiry ATM IV.

    Var(0, T) = h * sigma_ML^2 + (T - h) * sigma_IV^2 for T > h.
    """
    if forecast_vol is None or not np.isfinite(forecast_vol) or forecast_vol <= 0:
        return float(expiry_atm_iv)
    weight = min(1.0, float(forecast_horizon_days) / float(max(dte, 1)))
    eff_var = weight * (forecast_vol ** 2) + (1.0 - weight) * (expiry_atm_iv ** 2)
    return float(np.sqrt(max(eff_var, 1e-8)))


def evaluate_payoff_distribution(
    forward: float,
    t_years: float,
    sigma: float,
    legs: list[OptionLeg],
    qty: int,
    entry_cost: float,
) -> tuple[float, float, float, list[float]]:
    """Compute exact E[PnL], Std[PnL], cost-adjusted POP, and breakeven levels.

    Uses closed-form truncated lognormal moments for E[PnL] and POP, and
    24-node piecewise Gauss-Legendre integration in z-space between strikes
    for cancellation-free Std[PnL].
    """
    if forward <= 0 or t_years <= 0 or sigma <= 0:
        raise ValueError("forward, t_years, and sigma must be strictly positive.")

    s_sqrt_t = sigma * np.sqrt(t_years)
    strikes = sorted(set(float(k) for _, k, _, _ in legs))
    bounds = [0.0] + strikes + [np.inf]

    def z_of(level: float) -> float:
        if level <= 0.0:
            return -np.inf
        if np.isinf(level):
            return np.inf
        return float((np.log(level / forward) + 0.5 * sigma * sigma * t_years) / s_sqrt_t)

    segments: list[tuple[float, float, float, float, float]] = []
    exp_pnl = 0.0
    pop = 0.0
    breakevens: list[float] = []

    for j in range(len(bounds) - 1):
        low, high = bounds[j], bounds[j + 1]
        mid = 0.5 * (low + high) if np.isfinite(high) else (low + 1.0 if low > 0 else 1.0)

        # On [low, high], net expiry PnL(S) = a + b * S
        a = -float(entry_cost)
        b = 0.0
        for opt_type, strike, side, prem in legs:
            a -= qty * side * prem
            if opt_type == "CE" and mid > strike:
                b += qty * side
                a -= qty * side * strike
            elif opt_type == "PE" and mid < strike:
                b -= qty * side
                a += qty * side * strike

        z_low, z_high = z_of(low), z_of(high)
        m0 = float(norm.cdf(z_high) - norm.cdf(z_low))
        m1 = float(forward * (norm.cdf(z_high - s_sqrt_t) - norm.cdf(z_low - s_sqrt_t)))
        exp_pnl += a * m0 + b * m1
        segments.append((low, high, a, b, m0))

        # Exact cost-adjusted POP and breakeven roots on [low, high]
        if abs(b) < 1e-12:
            if a > 0.0:
                pop += m0
        else:
            root = -a / b
            if low <= root <= high and np.isfinite(root) and root > 0:
                breakevens.append(float(root))
            if b > 0.0:
                p_low = max(low, root)
                if p_low < high:
                    pop += float(norm.cdf(z_of(high)) - norm.cdf(z_of(p_low)))
            else:
                p_high = min(high, root)
                if low < p_high:
                    pop += float(norm.cdf(z_of(p_high)) - norm.cdf(z_of(low)))

    # Cancellation-free variance via smooth piecewise Gauss-Legendre in z-space
    var_pnl = 0.0
    for low, high, a, b, m0 in segments:
        if m0 < 1e-15:
            continue
        z_low = max(z_of(low), -9.0)
        z_high = min(z_of(high), 9.0)
        if z_high <= z_low:
            continue
        half = 0.5 * (z_high - z_low)
        mid_z = 0.5 * (z_high + z_low)
        z_nodes = mid_z + half * _GL_X
        s_nodes = forward * np.exp(-0.5 * sigma * sigma * t_years + s_sqrt_t * z_nodes)
        diff = (a + b * s_nodes) - exp_pnl
        var_pnl += float(half * np.sum(_GL_W * (diff * diff) * norm.pdf(z_nodes)))

    std_pnl = float(np.sqrt(max(var_pnl, 0.0)))
    breakevens = sorted(set(round(be, 2) for be in breakevens))
    return float(exp_pnl), std_pnl, float(np.clip(pop, 0.0, 1.0)), breakevens


def _size_position(
    max_loss_per_lot: float,
    profile: UserRiskProfile,
) -> tuple[int, str]:
    """Compute executable lot count with soft risk tolerance and max-lot cap."""
    if max_loss_per_lot <= 0 or max_loss_per_lot > profile.hard_max_risk_rupees:
        return 0, "exceeds_limit"
    if max_loss_per_lot > profile.target_risk_rupees:
        return 1, "within_tolerance"
    raw_lots = max(1, int(profile.target_risk_rupees // max_loss_per_lot))
    lots = min(raw_lots, profile.max_lots)
    return lots, "exact"


def _direction_matches(direction: str, view: MarketView) -> bool:
    if view == "auto":
        return True
    return direction == view


def _format_breakevens(
    direction: str,
    vol_bias: str,
    breakevens: list[float],
) -> str:
    if not breakevens:
        return "N/A"
    if len(breakevens) == 1:
        op = ">" if direction == "bullish" else "<"
        return f"{op} {breakevens[0]:,.0f}"
    if len(breakevens) >= 2:
        low_be, high_be = breakevens[0], breakevens[-1]
        if vol_bias == "long_vol":
            return f"< {low_be:,.0f} or > {high_be:,.0f}"
        return f"{low_be:,.0f} to {high_be:,.0f}"
    return f"{breakevens[0]:,.0f}"


def recommend_strategies(
    entry_chain: pd.DataFrame,
    profile: UserRiskProfile,
    *,
    underlying: str = "NIFTY",
    forecast_vol: float | None = None,
    atm_iv: float | None = None,
    cost_model: NSEOptionCostModel = NSEOptionCostModel(),
) -> list[StrategyRecommendation]:
    """Generate and rank top strategies by annualized expected return on max loss."""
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

    # Precompute expiry-specific implied forward, expiry ATM IV, and blended effective vol
    expiry_params: dict[pd.Timestamp, tuple[int, float, float, float]] = {}
    for exp_ts in sorted(chain["actual_expiry_date"].dropna().unique()):
        expiry = pd.Timestamp(exp_ts).normalize()
        dte = int((expiry - trade_date).days)
        if not (profile.min_dte <= dte <= profile.max_dte):
            continue
        exp_chain = chain[chain["actual_expiry_date"].eq(expiry)]
        fwd, exp_iv = estimate_expiry_forward_and_iv(
            exp_chain,
            spot=spot,
            t_years=dte / 365.0,
            risk_free_rate=profile.risk_free_rate,
            fallback_iv=atm_iv,
        )
        eff_vol = blend_horizon_volatility(
            forecast_vol=forecast_vol,
            expiry_atm_iv=exp_iv,
            dte=dte,
            forecast_horizon_days=profile.forecast_horizon_days,
        )
        expiry_params[expiry] = (dte, fwd, exp_iv, eff_vol)

    if not expiry_params:
        return []

    raw_recs: list[dict] = []

    def _register_candidate(
        *,
        strategy_name: str,
        direction: str,
        expiry: pd.Timestamp,
        legs: list[OptionLeg],
        legs_summary: str,
        lots: int,
        lot_size: int,
        total_max_loss: float,
        total_max_profit: float | None,
        entry_cost: float,
        fit_status: str,
    ) -> None:
        if total_max_loss <= 0 or total_max_loss > profile.hard_max_risk_rupees * 1.02:
            return
        reward_to_risk: float | None = None
        if total_max_profit is not None:
            if total_max_profit <= 0.0:
                return
            reward_to_risk = float(total_max_profit / total_max_loss)
            if reward_to_risk < profile.min_reward_to_risk:
                return

        dte, fwd, exp_iv, eff_vol = expiry_params[expiry]
        t_years = dte / 365.0

        # No-arbitrage quote hygiene: every leg must have a valid positive Black-76 IV
        leg_ivs: list[float] = []
        for opt_tp, strike, _, prem in legs:
            iv_val = _black76_implied_vol(fwd, strike, t_years, profile.risk_free_rate, prem, opt_tp)
            if iv_val is None:
                return
            leg_ivs.append(iv_val)

        # For 2-leg same-type vertical spreads, reject asynchronous EOD IV jumps
        if len(legs) == 2 and legs[0][0] == legs[1][0]:
            width = abs(legs[0][1] - legs[1][1])
            max_allowed_iv_gap = 0.025 * max(width / 100.0, 0.5)
            if abs(leg_ivs[0] - leg_ivs[1]) > max_allowed_iv_gap:
                return

        # Skew-preserving valuation: scale local leg IV by ML/IV ratio rather than flat ATM vol
        mean_leg_iv = float(np.mean(leg_ivs))
        vol_scale = (eff_vol / exp_iv) if exp_iv > 1e-6 else 1.0
        eval_vol = float(np.clip(mean_leg_iv * vol_scale, 0.01, 3.00))

        net_vega = _black76_net_vega(fwd, t_years, profile.risk_free_rate, mean_leg_iv, legs)
        if net_vega > 1e-6:
            vol_bias = "long_vol"
        elif net_vega < -1e-6:
            vol_bias = "short_vol"
        else:
            vol_bias = "vol_neutral"

        qty = lots * lot_size
        exp_pnl, pnl_std, pop, breakevens = evaluate_payoff_distribution(
            forward=fwd,
            t_years=t_years,
            sigma=eval_vol,
            legs=legs,
            qty=qty,
            entry_cost=entry_cost,
        )
        if pnl_std <= 1e-6:
            return
        if profile.require_positive_ev and exp_pnl <= 0.0:
            return
        if pop < profile.min_pop:
            return

        exp_ror = exp_pnl / total_max_loss
        ann_exp_ror = exp_ror * (365.0 / float(max(dte, 1)))
        exp_sharpe = (exp_pnl / pnl_std) * float(np.sqrt(365.0 / dte))
        risk_pct = total_max_loss / profile.investment_capital
        be_text = _format_breakevens(direction, vol_bias, breakevens)

        fit_note = (
            f"within +{int(round((profile.risk_tolerance_multiplier - 1) * 100))}% soft cap"
            if fit_status == "within_tolerance"
            else "exact budget"
        )
        rr_text = f"R:R {reward_to_risk:.2f}x" if reward_to_risk is not None else "Uncapped upside"
        rationale = (
            f"E[P&L] ₹{exp_pnl:+,.0f} ({exp_ror:+.1%} on risk, {ann_exp_ror:+.0%} ann., {rr_text}); "
            f"Fwd {fwd:,.0f}, skew-adj vol {eval_vol:.2%} vs leg IV {mean_leg_iv:.2%}; "
            f"{lots} lot(s) ({fit_note})."
        )

        raw_recs.append(
            {
                "strategy_name": strategy_name,
                "direction": direction,
                "vol_bias": vol_bias,
                "underlying": sym,
                "trade_date": trade_day,
                "expiry_date": expiry.strftime("%Y-%m-%d"),
                "dte": dte,
                "legs": list(legs),
                "legs_summary": legs_summary,
                "lots": lots,
                "lot_size": lot_size,
                "implied_forward": float(fwd),
                "expiry_atm_iv": float(exp_iv),
                "effective_vol": float(eval_vol),
                "max_loss_total": float(total_max_loss),
                "max_profit_total": None if total_max_profit is None else float(total_max_profit),
                "reward_to_risk": reward_to_risk,
                "expected_pnl": float(exp_pnl),
                "pnl_std": float(pnl_std),
                "expected_return_on_risk": float(exp_ror),
                "annualized_expected_ror": float(ann_exp_ror),
                "expected_sharpe": float(exp_sharpe),
                "risk_pct_of_capital": float(risk_pct),
                "risk_fit_status": fit_status,
                "estimated_entry_cost": float(entry_cost),
                "breakeven_summary": be_text,
                "prob_of_profit": float(pop),
                "rationale": rationale,
            }
        )

    # 1. Vertical spreads (OTM/ATM legs only)
    strike_step = 50.0 if sym == "NIFTY" else 100.0
    max_spread_width = 500.0 if sym == "NIFTY" else 1000.0
    spread_candidates = generate_vertical_spreads(chain, max_width=max_spread_width)
    vol_map = chain.set_index("contract_symbol")["volume"].to_dict()

    for cand in spread_candidates:
        spread = cand.spread
        expiry = pd.Timestamp(cand.expiry_date).normalize()
        if expiry not in expiry_params:
            continue

        _, fwd, _, _ = expiry_params[expiry]
        opt_tp: Literal["CE", "PE"] = "CE" if cand.option_type == "CE" else "PE"

        # Use OTM/ATM side of the chain to avoid deep-ITM stale prints & fee drag
        if opt_tp == "CE" and min(spread.long_strike, spread.short_strike) < fwd - strike_step:
            continue
        if opt_tp == "PE" and max(spread.long_strike, spread.short_strike) > fwd + strike_step:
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
        direction = "bullish" if stype in (SpreadType.BULL_CALL, SpreadType.BULL_PUT) else "bearish"
        if not _direction_matches(direction, profile.market_view):
            continue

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

        legs: list[OptionLeg] = [
            (opt_tp, float(spread.long_strike), +1, float(spread.long_premium)),
            (opt_tp, float(spread.short_strike), -1, float(spread.short_premium)),
        ]
        legs_summary = (
            f"BUY {spread.long_strike:.0f} {opt_tp} @ ₹{spread.long_premium:.1f} / "
            f"SELL {spread.short_strike:.0f} {opt_tp} @ ₹{spread.short_premium:.1f}"
        )

        _register_candidate(
            strategy_name=stype.value,
            direction=direction,
            expiry=expiry,
            legs=legs,
            legs_summary=legs_summary,
            lots=lots,
            lot_size=int(cand.lot_size),
            total_max_loss=max_loss_lot * lots + entry_cost,
            total_max_profit=max_profit_lot * lots - entry_cost,
            entry_cost=entry_cost,
            fit_status=fit_status,
        )

    # 2. Neutral Volatility Structures (Long ATM Straddle & Short ATM Iron Butterfly)
    if _direction_matches("neutral", profile.market_view):
        wing_width = 500.0 if sym == "NIFTY" else 1000.0
        straddle_cfg = StraddleBacktestConfig(
            underlying=sym,
            wing_width=wing_width,
            min_leg_volume=profile.min_leg_volume,
            min_wing_volume=max(50, profile.min_leg_volume // 5),
            max_risk_per_lot=profile.hard_max_risk_rupees,
            risk_free_rate=profile.risk_free_rate,
        )

        for expiry in expiry_params:
            exp_chain = chain[chain["actual_expiry_date"].eq(expiry)]
            struct = select_atm_structure(exp_chain, trade_date, spot, straddle_cfg)
            if struct is None:
                continue

            strike = float(struct["strike"])
            lot_size = int(struct["lot_size"])
            call_p = float(struct["call_premium"])
            put_p = float(struct["put_premium"])

            # 2a. Long ATM Straddle
            lots, fit_status = _size_position(float(struct["long_max_loss_per_lot"]), profile)
            if lots > 0:
                qty = lots * lot_size
                entry_cost = sum_costs(
                    [
                        calculate_option_order_cost(call_p, qty, "BUY", cost_model),
                        calculate_option_order_cost(put_p, qty, "BUY", cost_model),
                    ]
                ).total_cost
                _register_candidate(
                    strategy_name="long_straddle",
                    direction="neutral",
                    expiry=expiry,
                    legs=[("CE", strike, +1, call_p), ("PE", strike, +1, put_p)],
                    legs_summary=f"BUY {strike:.0f} CE @ ₹{call_p:.1f} + BUY {strike:.0f} PE @ ₹{put_p:.1f}",
                    lots=lots,
                    lot_size=lot_size,
                    total_max_loss=float(struct["long_max_loss_per_lot"]) * lots + entry_cost,
                    total_max_profit=None,
                    entry_cost=entry_cost,
                    fit_status=fit_status,
                )

            # 2b. Short ATM Iron Butterfly
            if struct["has_wings"]:
                lots, fit_status = _size_position(float(struct["short_max_loss_per_lot"]), profile)
                if lots > 0:
                    qty = lots * lot_size
                    wc_p = float(struct["wing_call_premium"])
                    wp_p = float(struct["wing_put_premium"])
                    entry_cost = sum_costs(
                        [
                            calculate_option_order_cost(call_p, qty, "SELL", cost_model),
                            calculate_option_order_cost(put_p, qty, "SELL", cost_model),
                            calculate_option_order_cost(wc_p, qty, "BUY", cost_model),
                            calculate_option_order_cost(wp_p, qty, "BUY", cost_model),
                        ]
                    ).total_cost
                    _register_candidate(
                        strategy_name="short_iron_butterfly",
                        direction="neutral",
                        expiry=expiry,
                        legs=[
                            ("CE", strike, -1, call_p),
                            ("PE", strike, -1, put_p),
                            ("CE", strike + wing_width, +1, wc_p),
                            ("PE", strike - wing_width, +1, wp_p),
                        ],
                        legs_summary=(
                            f"SELL {strike:.0f} CE/PE + BUY {strike + wing_width:.0f} CE / "
                            f"{strike - wing_width:.0f} PE"
                        ),
                        lots=lots,
                        lot_size=lot_size,
                        total_max_loss=float(struct["short_max_loss_per_lot"]) * lots + entry_cost,
                        total_max_profit=float(struct["iron_butterfly_credit"]) * lot_size * lots - entry_cost,
                        entry_cost=entry_cost,
                        fit_status=fit_status,
                    )

    if not raw_recs:
        return []

    # Rank strictly by Annualized Expected Return on Max Loss (diversified by strategy + expiry)
    raw_recs.sort(key=lambda r: (r["annualized_expected_ror"], r["expected_pnl"]), reverse=True)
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