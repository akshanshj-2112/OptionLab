"""Run out-of-sample volatility backtests (NIFTY & BANKNIFTY, gross vs net NSE costs)."""

from pathlib import Path

import pandas as pd

from optionlab.backtesting import (
    NSEOptionCostModel,
    StraddleBacktestConfig,
    build_volatility_entry_records,
    run_non_overlapping_backtest,
)
from optionlab.strategies.historical_evaluation import build_expiry_price_lookup


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    ROOT
    / "data/processed/historical_options/"
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)
FORECAST_PATH = (
    ROOT
    / "data/processed/ml_dataset/model_comparison/"
    / "model_forecasts.csv"
)
OUTPUT_DIR = ROOT / "data/processed/volatility_forecasts"

MODELS = ("Random Forest", "Historical baseline")


def load_market_data() -> pd.DataFrame:
    columns = [
        "trade_date", "underlying", "expiry_date", "actual_expiry_date",
        "strike", "option_type", "contract_symbol", "close", "volume",
        "lot_size", "underlying_price", "is_traded", "has_valid_ohlc",
    ]
    df = pd.read_csv(DATA_PATH, usecols=columns)
    for col in ("trade_date", "expiry_date", "actual_expiry_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("strike", "close", "volume", "lot_size", "underlying_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["option_type"] = df["option_type"].astype(str).str.upper()
    df["underlying"] = df["underlying"].astype(str).str.upper()
    return df


def load_test_forecasts(underlying: str, horizon: int = 5) -> pd.DataFrame:
    df = pd.read_csv(FORECAST_PATH, parse_dates=["trade_date"])
    df = df[
        df["symbol"].astype(str).str.upper().eq(underlying.upper())
        & df["split"].eq("test")
        & df["horizon_days"].eq(horizon)
        & df["model"].isin(MODELS)
    ].copy()
    wide = df.pivot(index="trade_date", columns="model", values="forecast").reset_index()
    return wide.dropna(subset=list(MODELS)).sort_values("trade_date").reset_index(drop=True)


def run_for_underlying(market_data: pd.DataFrame, expiry_lookup: dict, underlying: str) -> None:
    wing_width = 500.0 if underlying == "NIFTY" else 1000.0
    max_risk = 30_000.0 if underlying == "NIFTY" else 60_000.0
    cost_model = NSEOptionCostModel()
    forecasts = load_test_forecasts(underlying, horizon=5)

    base_config = StraddleBacktestConfig(
        underlying=underlying,
        forecast_horizon=5,
        forecast_scale="cumulative_horizon",
        mode="adaptive",
        long_entry_ratio=1.10,
        short_entry_ratio=0.85,
        wing_width=wing_width,
        max_risk_per_lot=max_risk,
    )

    entries = build_volatility_entry_records(
        market_data=market_data,
        forecasts=forecasts,
        expiry_lookup=expiry_lookup,
        config=base_config,
        cost_model=cost_model,
        model_columns=MODELS,
    )

    print(f"\n{'=' * 72}\n{underlying} | Eligible entry dates: {len(entries)}\n{'=' * 72}")
    summary_rows = []
    all_trades = []

    for mode in ("long_straddle", "short_iron_butterfly", "adaptive"):
        cfg = StraddleBacktestConfig(
            underlying=underlying,
            forecast_horizon=5,
            forecast_scale="cumulative_horizon",
            mode=mode,
            long_entry_ratio=1.10,
            short_entry_ratio=0.85,
            wing_width=wing_width,
            max_risk_per_lot=max_risk,
        )
        print(f"\n--- Mode: {mode} ---")
        for method in MODELS:
            trades, metrics = run_non_overlapping_backtest(entries, method, cfg)
            if not trades.empty:
                trades["mode"] = mode
                all_trades.append(trades)
            summary_rows.append({"underlying": underlying, "mode": mode, "model": method, **metrics.to_dict()})
            print(
                f"{method:20s} | trades={metrics.trades:2d} | win={metrics.win_rate:5.1%} | "
                f"gross=₹{metrics.gross_total_pnl:+10,.0f} | cost=₹{metrics.total_costs:6,.0f} | "
                f"net=₹{metrics.net_total_pnl:+10,.0f} | RoR={metrics.return_on_total_max_loss:+6.1%} | "
                f"DD={metrics.max_drawdown_r:.2f}R"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / f"{underlying.lower()}_volatility_backtest_summary.csv", index=False
    )
    if all_trades:
        pd.concat(all_trades, ignore_index=True).to_csv(
            OUTPUT_DIR / f"{underlying.lower()}_volatility_backtest_trades.csv", index=False
        )


def main() -> None:
    print("Loading historical option-chain data...")
    market_data = load_market_data()
    expiry_lookup = build_expiry_price_lookup(
        market_data[["trade_date", "underlying", "actual_expiry_date", "underlying_price"]]
    )
    for underlying in ("NIFTY", "BANKNIFTY"):
        run_for_underlying(market_data, expiry_lookup, underlying)


if __name__ == "__main__":
    main()