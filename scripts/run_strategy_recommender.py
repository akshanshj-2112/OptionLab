"""CLI runner: get Top N capital- & risk-sized NIFTY/BANKNIFTY strategies."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from optionlab.backtesting.costs import NSEOptionCostModel
from optionlab.strategies.recommender import UserRiskProfile, recommend_strategies


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    ROOT
    / "data/processed/historical_options/"
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)
FEATURES_PATH = (
    ROOT / "data/processed/volatility/enriched_volatility_features.csv"
)


def forecast_live_volatility(
    features_df: pd.DataFrame,
    underlying: str,
    target_date: str | None = None,
) -> tuple[str, float, float]:
    """Train Ensemble (HAR+HGB) on completed history and forecast the target day."""
    df = features_df[
        features_df["underlying"].astype(str).str.upper().eq(underlying.upper())
    ].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    df = df.sort_values("trade_date").reset_index(drop=True)

    feature_cols = [
        c
        for c in df.columns
        if c not in ("trade_date", "underlying")
        and not c.startswith("target_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    if target_date is not None:
        target_ts = pd.Timestamp(target_date).normalize()
        target_rows = df[df["trade_date"].eq(target_ts)]
        if target_rows.empty:
            raise ValueError(f"Date {target_date} not found for {underlying}.")
        target_row = target_rows.iloc[-1]
    else:
        valid_live = df.dropna(subset=["atm_iv"])
        target_row = valid_live.iloc[-1]

    live_ts = pd.Timestamp(target_row["trade_date"])
    train_df = df[
        (df["trade_date"] < live_ts) & df["target_rv_5d"].notna()
    ].dropna(subset=feature_cols + ["target_rv_5d"])

    if len(train_df) < 60:
        raise RuntimeError(f"Insufficient training rows ({len(train_df)}) for {underlying}.")

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["target_rv_5d"].to_numpy(dtype=float)

    medians = train_df[feature_cols].median()
    X_live = target_row[feature_cols].fillna(medians).to_numpy(dtype=float).reshape(1, -1)

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    hgb = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=150, random_state=42
    )
    ridge.fit(X_train, y_train)
    hgb.fit(X_train, y_train)

    pred_vol = float(0.5 * ridge.predict(X_live)[0] + 0.5 * hgb.predict(X_live)[0])
    pred_vol = float(np.clip(pred_vol, 0.04, 1.00))
    atm_iv = float(target_row["atm_iv"])

    return live_ts.strftime("%Y-%m-%d"), pred_vol, atm_iv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OptionLab — Quantitative Strategy Recommender"
    )
    parser.add_argument(
        "--underlying",
        default="NIFTY",
        choices=["NIFTY", "BANKNIFTY"],
        help="Index to analyze (default: NIFTY).",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=200_000.0,
        help="Total investment capital in INR (default: 200000).",
    )
    parser.add_argument(
        "--risk",
        type=float,
        default=0.05,
        help="Target max risk per trade as a decimal, e.g. 0.05 for 5%% (default: 0.05).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1.20,
        help="Soft risk tolerance multiplier (default: 1.20).",
    )
    parser.add_argument(
        "--view",
        default="auto",
        choices=["auto", "bullish", "bearish", "neutral"],
        help="Directional market view (default: auto).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of top strategies to display (default: 5).",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Optional trade date (YYYY-MM-DD). Defaults to the latest available date.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features_df = pd.read_csv(FEATURES_PATH)
    target_day, forecast_vol, atm_iv = forecast_live_volatility(
        features_df, args.underlying, args.date
    )

    cols = [
        "trade_date", "underlying", "expiry_date", "actual_expiry_date",
        "strike", "option_type", "contract_symbol", "close", "volume",
        "lot_size", "underlying_price", "is_traded", "has_valid_ohlc",
    ]
    market = pd.read_csv(DATA_PATH, usecols=cols)
    chain = market[
        market["underlying"].astype(str).str.upper().eq(args.underlying)
        & market["trade_date"].astype(str).str[:10].eq(target_day)
    ].copy()

    profile = UserRiskProfile(
        investment_capital=args.capital,
        max_risk_pct=args.risk,
        risk_tolerance_multiplier=args.tolerance,
        market_view=args.view,
        top_n=args.top_n,
    )

    recs = recommend_strategies(
        entry_chain=chain,
        profile=profile,
        underlying=args.underlying,
        forecast_vol=forecast_vol,
        atm_iv=atm_iv,
        cost_model=NSEOptionCostModel(),
    )

    print(
        f"\n{'=' * 100}\n"
        f"OptionLab Quant Recommender | {args.underlying} | Date: {target_day} | View: {args.view.upper()}\n"
        f"Capital: ₹{args.capital:,.0f} | Target Risk: {args.risk:.1%} (₹{profile.target_risk_rupees:,.0f}, "
        f"soft cap ₹{profile.hard_max_risk_rupees:,.0f})\n"
        f"5d ML Forecast Vol: {forecast_vol:.2%} | Near ATM IV: {atm_iv:.2%} | Vol/IV: {forecast_vol / atm_iv:.2f}\n"
        f"{'=' * 100}"
    )

    if not recs:
        print("\nNo positive-EV liquid strategies fit your capital/risk constraints today (stay in cash).")
        return

    for rec in recs:
        max_prof = f"₹{rec.max_profit_total:,.0f}" if rec.max_profit_total is not None else "Uncapped"
        print(
            f"\n#{rec.rank} {rec.strategy_name.upper()} ({rec.direction}, {rec.vol_bias}) "
            f"| Exp: {rec.expiry_date} ({rec.dte}d) | Ann. Sharpe: {rec.expected_sharpe:+.2f}"
        )
        print(f"   Legs:     {rec.legs_summary}  [{rec.lots} lot(s) x {rec.lot_size}]")
        print(
            f"   ML Edge:  E[P&L] ₹{rec.expected_pnl:+,.0f} ({rec.expected_return_on_risk:+.2%} on risk) | "
            f"Std ₹{rec.pnl_std:,.0f} | POP {rec.prob_of_profit:.1%}"
        )
        print(
            f"   Payoff:   Max Loss ₹{rec.max_loss_total:,.0f} ({rec.risk_pct_of_capital:.2%} - {rec.risk_fit_status}) | "
            f"Max Profit: {max_prof} | Est. NSE Cost: ₹{rec.estimated_entry_cost:,.0f}"
        )
        print(
            f"   Pricing:  Implied Fwd {rec.implied_forward:,.0f} | Blended Vol {rec.effective_vol:.2%} vs "
            f"Expiry IV {rec.expiry_atm_iv:.2%} | Breakeven: {rec.breakeven_summary}"
        )


if __name__ == "__main__":
    main()