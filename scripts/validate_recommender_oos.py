"""Out-of-sample historical validation of the OptionLab strategy recommender.

Steps through historical dates with existing walk-forward volatility forecasts,
generates recommendations using only information available on each trade date,
settles the #1 recommended trade at its actual expiry date net of NSE costs,
and reports POP calibration, edge accuracy, tail risk, and drawdown metrics.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from optionlab.backtesting.costs import (
    NSEOptionCostModel,
    calculate_option_order_cost,
    sum_costs,
)
from optionlab.strategies.recommender import (
    MarketView,
    OptionLeg,
    UserRiskProfile,
    recommend_strategies,
)


ROOT = Path(__file__).resolve().parents[1]
OPTIONS_PATH = (
    ROOT
    / "data/processed/historical_options/"
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)


def _default_forecast_path(underlying: str) -> Path:
    sym = underlying.lower()
    return ROOT / f"data/processed/volatility_forecasts/{sym}_walk_forward_5d_forecasts.csv"


def _pick_forecast_column(df: pd.DataFrame) -> str:
    preferred = [
        "Ensemble (HAR+HGB)",
        "ensemble_har_hgb",
        "forecast_vol",
        "pred_vol",
        "Ensemble (HAR+GARCH+XGB)",
    ]
    for col in preferred:
        if col in df.columns:
            return col
    numeric_cols = [
        c for c in df.columns
        if c not in ("trade_date", "underlying")
        and not c.startswith("target_")
        and "actual" not in c.lower()
        and "realized" not in c.lower()
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not numeric_cols:
        raise ValueError("Could not find a forecast column in walk-forward forecasts CSV.")
    return numeric_cols[0]


def _parse_legs_from_summary(summary: str) -> list[tuple[int, str, float, float]]:
    """Parse (side_sign, opt_type, strike, entry_prem) tuples from legs_summary."""
    legs: list[tuple[int, str, float, float]] = []

    # 1. Vertical spread: BUY 25500 PE @ ₹135.1 / SELL 25550 PE @ ₹155.3
    parts = [p.strip() for p in summary.split("/")]
    if len(parts) == 2:
        pat = re.compile(r"(BUY|SELL)\s+(\d+(?:\.\d+)?)\s+(CE|PE)\s+@\s+₹?(\d+(?:\.\d+)?)")
        for part in parts:
            m = pat.search(part)
            if m:
                side = +1 if m.group(1) == "BUY" else -1
                strike = float(m.group(2))
                opt_type = m.group(3)
                prem = float(m.group(4))
                legs.append((side, opt_type, strike, prem))
        if len(legs) == 2:
            return legs

    # 2. Long straddle: BUY 25750 CE @ ₹210.0 + BUY 25750 PE @ ₹205.0
    if "+" in summary and "@" in summary:
        pat = re.compile(r"(BUY|SELL)\s+(\d+(?:\.\d+)?)\s+(CE|PE)\s+@\s+₹?(\d+(?:\.\d+)?)")
        for m in pat.finditer(summary):
            side = +1 if m.group(1) == "BUY" else -1
            strike = float(m.group(2))
            opt_type = m.group(3)
            prem = float(m.group(4))
            legs.append((side, opt_type, strike, prem))
        if len(legs) == 2:
            return legs

    # 3. Short iron butterfly: SELL 25750 CE/PE + BUY 26250 CE / 25250 PE
    m_short = re.search(
        r"SELL\s+(\d+(?:\.\d+)?)\s+CE/PE\s+\+\s+BUY\s+(\d+(?:\.\d+)?)\s+CE\s*/\s*(\d+(?:\.\d+)?)\s+PE",
        summary,
    )
    if m_short:
        atm_k = float(m_short.group(1))
        wing_ce = float(m_short.group(2))
        wing_pe = float(m_short.group(3))
        legs.extend(
            [
                (-1, "CE", atm_k, 0.0),
                (-1, "PE", atm_k, 0.0),
                (+1, "CE", wing_ce, 0.0),
                (+1, "PE", wing_pe, 0.0),
            ]
        )
        return legs

    return legs


def _settle_trade_at_expiry(
    market_df: pd.DataFrame,
    underlying: str,
    expiry_str: str,
    legs_summary: str,
    lots: int,
    lot_size: int,
    entry_cost: float,
    cost_model: NSEOptionCostModel,
) -> float | None:
    """Compute realized P&L at expiry net of entry and exit NSE costs."""
    parsed = _parse_legs_from_summary(legs_summary)
    if not parsed:
        return None

    exp_ts = pd.Timestamp(expiry_str).normalize()
    exp_rows = market_df[
        market_df["underlying"].astype(str).str.upper().eq(underlying.upper())
        & market_df["actual_expiry_date"].eq(exp_ts)
    ]
    if exp_rows.empty:
        return None

    # Use the expiry settlement date (latest trade_date on or before expiry_date)
    valid_dates = sorted(exp_rows["trade_date"].dropna().unique())
    if not valid_dates:
        return None
    settle_day = valid_dates[-1]
    settle_chain = exp_rows[exp_rows["trade_date"].eq(settle_day)]

    spot_vals = pd.to_numeric(settle_chain["underlying_price"], errors="coerce").dropna()
    if spot_vals.empty:
        return None
    settle_spot = float(spot_vals.median())

    qty = lots * lot_size
    gross_exit_value = 0.0
    exit_cost_items = []

    for side, opt_type, strike, entry_prem in parsed:
        # Look up leg on settlement day; if short iron butterfly, also fill entry_prem if 0
        leg_match = settle_chain[
            (settle_chain["option_type"] == opt_type)
            & np.isclose(pd.to_numeric(settle_chain["strike"], errors="coerce"), strike, atol=1e-3)
        ]

        intrinsic = (
            max(settle_spot - strike, 0.0)
            if opt_type == "CE"
            else max(strike - settle_spot, 0.0)
        )

        if not leg_match.empty:
            row = leg_match.iloc[0]
            vol = float(pd.to_numeric(row["volume"], errors="coerce") or 0.0)
            close_px = float(pd.to_numeric(row["close"], errors="coerce") or 0.0)
            settle_px = close_px if (vol > 0 and close_px > 0) else intrinsic
        else:
            settle_px = intrinsic

        exit_side = "SELL" if side > 0 else "BUY"
        gross_exit_value += side * settle_px * qty
        exit_cost_items.append(
            calculate_option_order_cost(max(settle_px, 0.01), qty, exit_side, cost_model)
        )

        # If iron butterfly had placeholder entry_prem == 0, use entry chain close if available
        if entry_prem == 0.0:
            entry_match = market_df[
                market_df["underlying"].astype(str).str.upper().eq(underlying.upper())
                & market_df["actual_expiry_date"].eq(exp_ts)
                & (market_df["option_type"] == opt_type)
                & np.isclose(pd.to_numeric(market_df["strike"], errors="coerce"), strike, atol=1e-3)
            ]
            if not entry_match.empty:
                entry_prem = float(pd.to_numeric(entry_match["close"], errors="coerce").iloc[0] or 0.0)

    exit_cost = sum_costs(exit_cost_items).total_cost
    # Note: for vertical spreads and straddles, entry_cost already reflects the entry legs;
    # for iron butterfly we approximate net credit from entry chain if entry_prem was 0.
    if "SELL" in legs_summary and "+" in legs_summary and "CE/PE" in legs_summary:
        # Recompute net cashflow cleanly for iron butterfly
        net_credit_unit = 0.0
        for side, opt_type, strike, _ in parsed:
            m_entry = market_df[
                market_df["underlying"].astype(str).str.upper().eq(underlying.upper())
                & market_df["actual_expiry_date"].eq(exp_ts)
                & (market_df["option_type"] == opt_type)
                & np.isclose(pd.to_numeric(market_df["strike"], errors="coerce"), strike, atol=1e-3)
            ]
            px = float(pd.to_numeric(m_entry["close"], errors="coerce").iloc[0]) if not m_entry.empty else 0.0
            net_credit_unit += (-side) * px
        return float(net_credit_unit * qty + gross_exit_value - entry_cost - exit_cost)

    # For vertical spreads & long straddles:
    # entry_cashflow_unit = sum((-side) * entry_prem)
    net_entry_cashflow_unit = sum((-side) * entry_prem for side, _, _, entry_prem in parsed)
    return float(net_entry_cashflow_unit * qty + gross_exit_value - entry_cost - exit_cost)


def _max_consecutive_losses(pnls: np.ndarray) -> int:
    streak = 0
    best = 0
    for val in pnls:
        if val < 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return best


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OptionLab — Out-of-Sample Historical Recommender Validation"
    )
    parser.add_argument("--underlying", default="NIFTY", choices=["NIFTY", "BANKNIFTY"])
    parser.add_argument("--capital", type=float, default=200_000.0)
    parser.add_argument("--risk", type=float, default=0.05)
    parser.add_argument("--view", default="auto", choices=["auto", "bullish", "bearish", "neutral"])
    parser.add_argument("--step-days", type=int, default=5, help="Rebalance spacing in calendar days (default: 5).")
    parser.add_argument("--forecast-csv", default=None, help="Optional path to walk-forward forecasts CSV.")
    args = parser.parse_args()

    forecast_path = Path(args.forecast_csv) if args.forecast_csv else _default_forecast_path(args.underlying)
    wf_df = pd.read_csv(forecast_path)
    wf_df["trade_date"] = pd.to_datetime(wf_df["trade_date"]).dt.normalize()
    wf_df = wf_df.sort_values("trade_date").reset_index(drop=True)
    f_col = _pick_forecast_column(wf_df)

    cols = [
        "trade_date", "underlying", "expiry_date", "actual_expiry_date",
        "strike", "option_type", "contract_symbol", "close", "volume",
        "lot_size", "underlying_price", "is_traded", "has_valid_ohlc",
    ]
    market_df = pd.read_csv(OPTIONS_PATH, usecols=cols)
    market_df["trade_date"] = pd.to_datetime(market_df["trade_date"]).dt.normalize()
    market_df["expiry_date"] = pd.to_datetime(market_df["expiry_date"]).dt.normalize()
    market_df["actual_expiry_date"] = pd.to_datetime(market_df["actual_expiry_date"]).dt.normalize()

    sym_chain_all = market_df[
        market_df["underlying"].astype(str).str.upper().eq(args.underlying)
    ]
    max_market_date = sym_chain_all["trade_date"].max()

    profile = UserRiskProfile(
        investment_capital=args.capital,
        max_risk_pct=args.risk,
        market_view=args.view,  # type: ignore[arg-type]
        top_n=1,
    )
    cost_model = NSEOptionCostModel()

    records: list[dict] = []
    last_eval_date: pd.Timestamp | None = None

    for _, row in wf_df.iterrows():
        t_date = pd.Timestamp(row["trade_date"]).normalize()
        if last_eval_date is not None and (t_date - last_eval_date).days < args.step_days:
            continue

        f_vol = float(row[f_col]) if pd.notna(row[f_col]) else None
        atm_iv = float(row["atm_iv"]) if "atm_iv" in row and pd.notna(row["atm_iv"]) else None
        if f_vol is None or not np.isfinite(f_vol) or f_vol <= 0:
            continue

        day_chain = sym_chain_all[sym_chain_all["trade_date"].eq(t_date)]
        if day_chain.empty:
            continue

        recs = recommend_strategies(
            day_chain,
            profile,
            underlying=args.underlying,
            forecast_vol=f_vol,
            atm_iv=atm_iv,
            cost_model=cost_model,
        )
        if not recs:
            last_eval_date = t_date
            continue

        top1 = recs[0]
        exp_ts = pd.Timestamp(top1.expiry_date).normalize()
        if exp_ts > max_market_date:
            continue

        realized_pnl = _settle_trade_at_expiry(
            market_df=sym_chain_all,
            underlying=args.underlying,
            expiry_str=top1.expiry_date,
            legs_summary=top1.legs_summary,
            lots=top1.lots,
            lot_size=top1.lot_size,
            entry_cost=top1.estimated_entry_cost,
            cost_model=cost_model,
        )
        if realized_pnl is None:
            continue

        last_eval_date = t_date
        records.append(
            {
                "trade_date": top1.trade_date,
                "expiry_date": top1.expiry_date,
                "dte": top1.dte,
                "strategy": top1.strategy_name,
                "pred_pop": top1.prob_of_profit,
                "realized_win": 1.0 if realized_pnl > 0.0 else 0.0,
                "pred_exp_pnl": top1.expected_pnl,
                "realized_pnl": realized_pnl,
                "max_loss": top1.max_loss_total,
            }
        )

    print(
        f"\n{'=' * 96}\n"
        f"OptionLab Out-of-Sample Recommender Validation | {args.underlying} | View: {args.view.upper()}\n"
        f"Forecast Model: {f_col} | Capital: ₹{args.capital:,.0f} | Target Risk: {args.risk:.1%}\n"
        f"{'=' * 96}"
    )

    if not records:
        print("\nNo settled out-of-sample trades generated under these filters.")
        return

    res = pd.DataFrame(records)
    pnls = res["realized_pnl"].to_numpy(dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]

    mean_pred_pop = float(res["pred_pop"].mean())
    realized_win_rate = float(res["realized_win"].mean())
    mean_pred_ev = float(res["pred_exp_pnl"].mean())
    mean_realized_pnl = float(pnls.mean())
    std_realized_pnl = float(pnls.std(ddof=1)) if len(pnls) > 1 else 0.0

    trades_per_year = 365.0 / float(max(args.step_days, 1))
    ts_sharpe = (
        (mean_realized_pnl / std_realized_pnl) * float(np.sqrt(trades_per_year))
        if std_realized_pnl > 1e-9
        else 0.0
    )

    cum_pnl = np.cumsum(pnls)
    peaks = np.maximum.accumulate(cum_pnl)
    drawdowns = cum_pnl - peaks
    max_dd = float(drawdowns.min())

    p05 = float(np.percentile(pnls, 5))
    tail_losses = pnls[pnls <= p05]
    es_05 = float(tail_losses.mean()) if len(tail_losses) > 0 else p05

    print(f"Settled OOS Trades:     {len(res)} ({res['trade_date'].iloc[0]} to {res['trade_date'].iloc[-1]})")
    print(f"Strategy Mix:         {res['strategy'].value_counts().to_dict()}")
    print("\n--- Probability & Expected Edge Calibration ---")
    print(f"Avg Predicted POP:    {mean_pred_pop:.1%}  vs.  Realized Win Rate: {realized_win_rate:.1%}  "
          f"(Diff: {realized_win_rate - mean_pred_pop:+.1%})")
    print(f"Avg Predicted E[P&L]: ₹{mean_pred_ev:+,.0f}  vs.  Realized Avg P&L:  ₹{mean_realized_pnl:+,.0f}")
    print(f"Total Realized P&L:   ₹{pnls.sum():+,.0f} ({pnls.sum() / args.capital:+.2%} on capital)")

    print("\n--- Realized Payoff & Tail Risk ---")
    print(f"Time-Series Sharpe:   {ts_sharpe:+.2f}  |  Max Drawdown:       ₹{max_dd:,.0f} ({max_dd / args.capital:.2%})")
    print(f"Avg Win / Avg Loss:   ₹{wins.mean() if len(wins) else 0:+,.0f}  /  ₹{losses.mean() if len(losses) else 0:+,.0f}")
    print(f"Median / P05 / ES5%:  ₹{np.median(pnls):+,.0f}  /  ₹{p05:+,.0f}  /  ₹{es_05:+,.0f}")
    print(f"Max Consec. Losses:   {_max_consecutive_losses(pnls)}")


if __name__ == "__main__":
    main()