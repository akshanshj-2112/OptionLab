"""CLI demo: get Top 5 capital- & risk-sized NIFTY/BANKNIFTY strategies."""

from pathlib import Path

import pandas as pd

from optionlab.backtesting.costs import NSEOptionCostModel
from optionlab.strategies.recommender import UserRiskProfile, recommend_strategies


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    ROOT
    / "data/processed/historical_options/"
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)
FORECAST_DIR = ROOT / "data/processed/volatility_forecasts"


def main() -> None:
    underlying = "NIFTY"
    capital = 200_000.0
    max_risk_pct = 0.05  # 5% target (₹10,000), soft tolerance up to 6% (₹12,000)

    forecasts = pd.read_csv(
        FORECAST_DIR / f"{underlying.lower()}_walk_forward_5d_forecasts.csv",
        parse_dates=["trade_date"],
    )
    latest = forecasts.iloc[-1]
    target_day = latest["trade_date"].strftime("%Y-%m-%d")
    forecast_vol = float(latest["Ensemble (HAR+HGB)"])
    atm_iv = float(latest["ATM IV (Market)"])

    cols = [
        "trade_date", "underlying", "expiry_date", "actual_expiry_date",
        "strike", "option_type", "contract_symbol", "close", "volume",
        "lot_size", "underlying_price", "is_traded", "has_valid_ohlc",
    ]
    market = pd.read_csv(DATA_PATH, usecols=cols)
    chain = market[
        market["underlying"].astype(str).str.upper().eq(underlying)
        & market["trade_date"].astype(str).str[:10].eq(target_day)
    ].copy()

    profile = UserRiskProfile(
        investment_capital=capital,
        max_risk_pct=max_risk_pct,
        risk_tolerance_multiplier=1.20,
        market_view="auto",
        top_n=5,
    )

    recs = recommend_strategies(
        entry_chain=chain,
        profile=profile,
        underlying=underlying,
        forecast_vol=forecast_vol,
        atm_iv=atm_iv,
        cost_model=NSEOptionCostModel(),
    )

    print(
        f"\n{'=' * 96}\n"
        f"OptionLab Strategy Recommender | {underlying} | Date: {target_day}\n"
        f"Capital: ₹{capital:,.0f} | Target Max Risk: {max_risk_pct:.1%} (₹{profile.target_risk_rupees:,.0f}, "
        f"soft cap ₹{profile.hard_max_risk_rupees:,.0f})\n"
        f"ML Forecast Vol: {forecast_vol:.2%} | ATM IV: {atm_iv:.2%} | Vol/IV Ratio: {forecast_vol / atm_iv:.2f}\n"
        f"{'=' * 96}"
    )

    for rec in recs:
        max_prof = f"₹{rec.max_profit_total:,.0f}" if rec.max_profit_total is not None else "Uncapped"
        print(
            f"\n#{rec.rank} {rec.strategy_name.upper()} ({rec.direction}, {rec.vol_bias}) "
            f"| Exp: {rec.expiry_date} ({rec.dte}d) | Score: {rec.composite_score:.3f}"
        )
        print(f"   Legs:     {rec.legs_summary}  [{rec.lots} lot(s) x {rec.lot_size}]")
        print(
            f"   Risk:     Max Loss ₹{rec.max_loss_total:,.0f} ({rec.risk_pct_of_capital:.2%} - {rec.risk_fit_status}) | "
            f"Max Profit: {max_prof} | Est. NSE Cost: ₹{rec.estimated_entry_cost:,.0f}"
        )
        print(f"   Metrics:  POP {rec.prob_of_profit:.1%} | Breakeven: {rec.breakeven_summary}")
        print(f"   Why:      {rec.rationale}")


if __name__ == "__main__":
    main()