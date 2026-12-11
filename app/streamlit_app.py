"""OptionLab — Quantitative Options Strategy Studio (Streamlit Dashboard)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from optionlab.backtesting.costs import NSEOptionCostModel
from optionlab.strategies.recommender import (
    StrategyRecommendation,
    UserRiskProfile,
    recommend_strategies,
)


ROOT = Path(__file__).resolve().parents[1]
OPTIONS_PATH = (
    ROOT
    / "data/processed/historical_options/"
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)
FEATURES_PATH = (
    ROOT / "data/processed/volatility/enriched_volatility_features.csv"
)
FORECAST_DIR = ROOT / "data/processed/volatility_forecasts"

st.set_page_config(
    page_title="OptionLab — Quant Strategy Studio",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(show_spinner="Loading volatility features...")
def load_features() -> pd.DataFrame:
    df = pd.read_csv(FEATURES_PATH)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    return df


@st.cache_data(show_spinner="Loading NSE options chain...")
def load_options_chain() -> pd.DataFrame:
    cols = [
        "trade_date",
        "underlying",
        "expiry_date",
        "actual_expiry_date",
        "strike",
        "option_type",
        "contract_symbol",
        "close",
        "volume",
        "lot_size",
        "underlying_price",
        "is_traded",
        "has_valid_ohlc",
    ]
    df = pd.read_csv(OPTIONS_PATH, usecols=cols)
    df["trade_date_str"] = df["trade_date"].astype(str).str[:10]
    return df


@st.cache_data(show_spinner="Running Ensemble (HAR+HGB) volatility forecast...")
def forecast_live_volatility(
    underlying: str,
    target_date: str,
) -> tuple[str, float, float]:
    """Train Ensemble (HAR+HGB) strictly on trade_date < target_date."""
    features_df = load_features()
    df = features_df[
        features_df["underlying"].astype(str).str.upper().eq(underlying.upper())
    ].copy()
    df = df.sort_values("trade_date").reset_index(drop=True)

    feature_cols = [
        c
        for c in df.columns
        if c not in ("trade_date", "underlying")
        and not c.startswith("target_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    target_ts = pd.Timestamp(target_date).normalize()
    target_rows = df[df["trade_date"].eq(target_ts)]
    if target_rows.empty:
        raise ValueError(f"Date {target_date} not found for {underlying}.")
    target_row = target_rows.iloc[-1]

    train_df = df[
        (df["trade_date"] < target_ts) & df["target_rv_5d"].notna()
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
    return target_ts.strftime("%Y-%m-%d"), pred_vol, atm_iv


def build_payoff_curve(rec: StrategyRecommendation) -> pd.DataFrame | None:
    """Compute net expiry P&L across +/- 4% around the implied forward."""
    if not rec.legs:
        return None

    fwd = rec.implied_forward
    strikes = [k for _, k, _, _ in rec.legs]
    low = min(min(strikes) * 0.985, fwd * 0.96)
    high = max(max(strikes) * 1.015, fwd * 1.04)
    grid = np.linspace(low, high, 140)

    qty = rec.lots * rec.lot_size
    pnl = np.full_like(grid, -rec.estimated_entry_cost, dtype=float)
    for opt_type, strike, side, prem in rec.legs:
        intrinsic = (
            np.maximum(grid - strike, 0.0)
            if opt_type == "CE"
            else np.maximum(strike - grid, 0.0)
        )
        pnl += qty * side * (intrinsic - prem)

    return pd.DataFrame(
        {"Underlying Price": np.round(grid, 1), "Net Expiry P&L (₹)": pnl}
    ).set_index("Underlying Price")


def main() -> None:
    st.title("OptionLab — Quantitative Strategy Studio")
    st.caption(
        "ML-assisted volatility forecasting, skew-preserving payoff integration, "
        "and NSE-cost-adjusted strategy generation."
    )

    features_df = load_features()
    market_df = load_options_chain()

    # --- Sidebar Controls ---
    st.sidebar.header("Capital & Risk Budget")
    underlying = st.sidebar.selectbox("Underlying", ["NIFTY", "BANKNIFTY"], index=0)

    avail_dates = sorted(
        features_df[
            features_df["underlying"].astype(str).str.upper().eq(underlying)
            & features_df["atm_iv"].notna()
        ]["trade_date"]
        .dt.strftime("%Y-%m-%d")
        .unique()
    )
    selected_date = st.sidebar.selectbox(
        "Trade Date",
        options=avail_dates[::-1],
        index=0,
    )

    capital = st.sidebar.number_input(
        "Investment Capital (₹)",
        min_value=25_000,
        max_value=50_000_000,
        value=250_000,
        step=25_000,
    )
    risk_pct = (
        st.sidebar.slider(
            "Target Max Risk per Trade (%)",
            min_value=1.0,
            max_value=15.0,
            value=7.0,
            step=0.5,
        )
        / 100.0
    )
    tolerance = st.sidebar.slider(
        "Soft Risk Tolerance Multiplier",
        min_value=1.00,
        max_value=1.50,
        value=1.10,
        step=0.05,
    )
    max_lots = st.sidebar.slider(
        "Max Lots per Trade",
        min_value=1,
        max_value=25,
        value=5,
        step=1,
    )

    st.sidebar.header("Payoff & Quality Filters")
    market_view = st.sidebar.selectbox(
        "Market View",
        ["auto", "bullish", "bearish", "neutral"],
        index=0,
    )
    min_rr = st.sidebar.slider(
        "Min Reward : Risk (Max Profit / Max Loss)",
        min_value=0.20,
        max_value=2.00,
        value=0.75,
        step=0.05,
    )
    min_pop = (
        st.sidebar.slider(
            "Min Win Probability (POP %)",
            min_value=20,
            max_value=80,
            value=45,
            step=5,
        )
        / 100.0
    )
    top_n = st.sidebar.slider("Top N Strategies", min_value=1, max_value=10, value=5)

    # --- Run Forecast & Recommender ---
    try:
        trade_day, forecast_vol, atm_iv = forecast_live_volatility(underlying, selected_date)
    except Exception as exc:
        st.error(f"Forecast error: {exc}")
        return

    day_chain = market_df[
        market_df["underlying"].astype(str).str.upper().eq(underlying)
        & market_df["trade_date_str"].eq(trade_day)
    ].copy()

    profile = UserRiskProfile(
        investment_capital=float(capital),
        max_risk_pct=float(risk_pct),
        risk_tolerance_multiplier=float(tolerance),
        market_view=market_view,  # type: ignore[arg-type]
        min_reward_to_risk=float(min_rr),
        min_pop=float(min_pop),
        max_lots=int(max_lots),
        top_n=int(top_n),
    )

    recs = recommend_strategies(
        entry_chain=day_chain,
        profile=profile,
        underlying=underlying,
        forecast_vol=forecast_vol,
        atm_iv=atm_iv,
        cost_model=NSEOptionCostModel(),
    )

    # --- Top KPI Strip ---
    vol_iv_ratio = forecast_vol / atm_iv if atm_iv > 0 else np.nan
    regime_label = (
        "Short-Vol Edge (IV > ML)"
        if vol_iv_ratio < 0.95
        else ("Long-Vol Edge (ML > IV)" if vol_iv_ratio > 1.05 else "Neutral Vol Regime")
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("5d ML Forecast Vol", f"{forecast_vol:.2%}")
    k2.metric("Near ATM IV", f"{atm_iv:.2%}")
    k3.metric("Vol / IV Ratio", f"{vol_iv_ratio:.2f}", regime_label)
    k4.metric(
        "Risk Budget",
        f"₹{profile.target_risk_rupees:,.0f}",
        f"Soft cap ₹{profile.hard_max_risk_rupees:,.0f}",
    )

    tab_studio, tab_vol = st.tabs(["Strategy Studio", "Walk-Forward Volatility History"])

    with tab_studio:
        if not recs:
            st.warning(
                "No positive-EV liquid strategies match your current Reward:Risk, POP, and capital "
                "constraints (recommended action: stay in cash or lower Min Reward:Risk)."
            )
        else:
            table_rows = [
                {
                    "Rank": r.rank,
                    "Strategy": r.strategy_name.upper(),
                    "Direction": r.direction,
                    "Vol Bias": r.vol_bias,
                    "Expiry": f"{r.expiry_date} ({r.dte}d)",
                    "Lots": f"{r.lots} x {r.lot_size}",
                    "E[P&L] (₹)": round(r.expected_pnl, 0),
                    "POP": f"{r.prob_of_profit:.1%}",
                    "Max Loss (₹)": round(r.max_loss_total, 0),
                    "Max Profit (₹)": (
                        round(r.max_profit_total, 0) if r.max_profit_total is not None else "Uncapped"
                    ),
                    "Reward : Risk": (
                        f"{r.reward_to_risk:.2f}x" if r.reward_to_risk is not None else "Uncapped"
                    ),
                    "NSE Cost (₹)": round(r.estimated_entry_cost, 0),
                    "Ann. ROR": f"{r.annualized_expected_ror:.0%}",
                }
                for r in recs
            ]
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            st.subheader("Inspect Strategy & Expiry Payoff")
            labels = [
                f"#{r.rank} {r.strategy_name.upper()} | Exp {r.expiry_date} ({r.dte}d) | E[P&L] ₹{r.expected_pnl:+,.0f}"
                for r in recs
            ]
            chosen_idx = st.selectbox(
                "Select a strategy to inspect",
                options=range(len(recs)),
                format_func=lambda i: labels[i],
            )
            chosen = recs[chosen_idx]

            c_left, c_right = st.columns([1, 1.4])
            with c_left:
                st.markdown(f"**Legs:** `{chosen.legs_summary}`")
                st.markdown(f"**Position Size:** {chosen.lots} lot(s) × {chosen.lot_size}")
                st.markdown(
                    f"**Implied Forward:** `{chosen.implied_forward:,.0f}` | "
                    f"**Skew-Adj Vol:** `{chosen.effective_vol:.2%}` vs **Expiry IV:** `{chosen.expiry_atm_iv:.2%}`"
                )
                st.markdown(
                    f"**Expected P&L:** `₹{chosen.expected_pnl:+,.0f}` "
                    f"(`{chosen.expected_return_on_risk:+.2%}` on risk) | **Std:** `₹{chosen.pnl_std:,.0f}`"
                )
                st.markdown(
                    f"**POP:** `{chosen.prob_of_profit:.1%}` | **Breakeven:** `{chosen.breakeven_summary}`"
                )
                st.markdown(
                    f"**Risk Fit:** `{chosen.risk_pct_of_capital:.2%}` of capital (`{chosen.risk_fit_status}`)"
                )
                st.info(chosen.rationale)

            with c_right:
                payoff_df = build_payoff_curve(chosen)
                if payoff_df is not None:
                    st.line_chart(payoff_df, height=320)

    with tab_vol:
        wf_path = FORECAST_DIR / f"{underlying.lower()}_walk_forward_5d_forecasts.csv"
        if wf_path.exists():
            wf_df = pd.read_csv(wf_path)
            wf_df["trade_date"] = pd.to_datetime(wf_df["trade_date"])
            plot_cols = [
                c
                for c in ["Ensemble (HAR+HGB)", "ATM IV (Market)", "target_rv_5d", "atm_iv"]
                if c in wf_df.columns
            ]
            if plot_cols:
                st.subheader(f"{underlying} Purged Walk-Forward 5d Volatility")
                st.line_chart(wf_df.set_index("trade_date")[plot_cols], height=380)
            else:
                st.dataframe(wf_df.tail(20), use_container_width=True)
        else:
            st.info(f"Walk-forward forecast file not found at `{wf_path}`.")


if __name__ == "__main__":
    main()