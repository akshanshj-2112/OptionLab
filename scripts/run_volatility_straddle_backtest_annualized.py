"""Out-of-sample volatility signal test using long ATM straddles.

Research prototype:
- Uses saved test-set forecasts; does not retrain on test outcomes.
- Compares Random Forest forecasts with the 20-day historical baseline.
- Uses identical entry rules and option-chain screens for both methods.
- Holds at most one position at a time per method.
- Expiry underlying price is a historical proxy.
- EOD close premiums; transaction costs and slippage excluded.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from optionlab.pricing.market_analysis import analyze_option_chain_slice
from optionlab.strategies.historical_evaluation import (
    build_expiry_price_lookup,
)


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

UNDERLYING = "NIFTY"
FORECAST_HORIZON = 5
ML_MODEL = "Random Forest"

# Require forecast volatility to exceed ATM IV by 10%.
ENTRY_RATIO = 1.10

# Provisional liquidity and defined-risk screens.
MIN_LEG_VOLUME = 1_000
MIN_LEG_PREMIUM = 5.0
MAX_STRADDLE_RISK_PER_LOT = 30_000.0
RISK_FREE_RATE = 0.065


def load_market_data() -> pd.DataFrame:
    """Load historical option-chain data required by this experiment."""
    columns = [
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

    data = pd.read_csv(DATA_PATH, usecols=columns)

    for column in ("trade_date", "expiry_date", "actual_expiry_date"):
        data[column] = pd.to_datetime(data[column], errors="coerce")

    numeric_columns = (
        "strike",
        "close",
        "volume",
        "lot_size",
        "underlying_price",
    )
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["option_type"] = data["option_type"].astype(str).str.upper()
    data["underlying"] = data["underlying"].astype(str).str.upper()

    return data


def load_test_forecasts() -> pd.DataFrame:
    """Load only test-set ML and historical-baseline forecasts."""
    forecasts = pd.read_csv(
        FORECAST_PATH,
        parse_dates=["trade_date"],
    )

    forecasts = forecasts[
        forecasts["symbol"].astype(str).str.upper().eq(UNDERLYING)
        & forecasts["split"].eq("test")
        & forecasts["horizon_days"].eq(FORECAST_HORIZON)
        & forecasts["model"].isin(
            [ML_MODEL, "Historical baseline"]
        )
    ].copy()

    if forecasts.empty:
        raise ValueError(
            "No matching test forecasts found. Check model_forecasts.csv "
            "and the configured model/horizon."
        )

    wide = forecasts.pivot(
        index="trade_date",
        columns="model",
        values="forecast",
    ).reset_index()

    required = [ML_MODEL, "Historical baseline"]
    wide = wide.dropna(subset=required)

    return wide.sort_values("trade_date").reset_index(drop=True)


def get_expiry_chain(
    market_data: pd.DataFrame,
    entry_date: pd.Timestamp,
    entry_spot: float,
) -> tuple[pd.DataFrame, pd.Timestamp] | None:
    """Choose the first listed actual expiry at least 7 calendar days away."""
    chain = market_data[
        market_data["trade_date"].eq(entry_date)
        & market_data["underlying"].eq(UNDERLYING)
    ].copy()

    if chain.empty:
        return None

    target_expiry = entry_date + pd.Timedelta(days=7)

    expiries = (
        chain.loc[
            chain["actual_expiry_date"].ge(target_expiry),
            "actual_expiry_date",
        ]
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    if expiries.empty:
        return None

    expiry = pd.Timestamp(expiries.iloc[0])

    expiry_chain = chain[
        chain["actual_expiry_date"].eq(expiry)
    ].copy()

    if expiry_chain.empty:
        return None

    return expiry_chain, expiry


def select_atm_straddle(
    expiry_chain: pd.DataFrame,
    entry_date: pd.Timestamp,
    spot: float,
) -> dict | None:
    """Select the closest strike with valid call and put IVs and liquidity."""
    analyzed = analyze_option_chain_slice(
        chain=expiry_chain,
        trade_date=entry_date.strftime("%Y-%m-%d"),
        underlying=UNDERLYING,
        risk_free_rate=RISK_FREE_RATE,
    )

    iv_columns = [
        "contract_symbol",
        "analysis_status",
        "implied_volatility",
    ]

    analyzed = analyzed[iv_columns].drop_duplicates(
        "contract_symbol"
    )

    chain = expiry_chain.merge(
        analyzed,
        on="contract_symbol",
        how="left",
        validate="many_to_one",
    )

    chain = chain[
        chain["analysis_status"].eq("analyzed")
        & chain["implied_volatility"].between(0.05, 0.80)
        & chain["close"].ge(MIN_LEG_PREMIUM)
        & chain["volume"].ge(MIN_LEG_VOLUME)
        & chain["lot_size"].gt(0)
    ].copy()

    calls = chain[chain["option_type"].eq("CE")].copy()
    puts = chain[chain["option_type"].eq("PE")].copy()

    paired = calls.merge(
        puts,
        on=["strike", "actual_expiry_date"],
        suffixes=("_call", "_put"),
        how="inner",
    )

    if paired.empty:
        return None

    paired["moneyness_distance"] = (
        paired["strike"] / spot - 1.0
    ).abs()

    paired["total_premium"] = (
        paired["close_call"] + paired["close_put"]
    )

    paired["max_loss_per_lot"] = (
        paired["total_premium"] * paired["lot_size_call"]
    )

    paired = paired[
        paired["lot_size_call"].eq(paired["lot_size_put"])
        & paired["max_loss_per_lot"].le(
            MAX_STRADDLE_RISK_PER_LOT
        )
    ].copy()

    if paired.empty:
        return None

    paired = paired.sort_values(
        ["moneyness_distance", "total_premium"]
    )

    row = paired.iloc[0]

    return {
        "strike": float(row["strike"]),
        "call_symbol": row["contract_symbol_call"],
        "put_symbol": row["contract_symbol_put"],
        "call_premium": float(row["close_call"]),
        "put_premium": float(row["close_put"]),
        "call_iv": float(row["implied_volatility_call"]),
        "put_iv": float(row["implied_volatility_put"]),
        "atm_iv": float(
            (row["implied_volatility_call"]
             + row["implied_volatility_put"]) / 2.0
        ),
        "lot_size": int(row["lot_size_call"]),
        "max_loss_per_lot": float(row["max_loss_per_lot"]),
        "call_volume": int(row["volume_call"]),
        "put_volume": int(row["volume_put"]),
    }


def build_entry_records(
    market_data: pd.DataFrame,
    forecasts: pd.DataFrame,
    expiry_lookup: dict,
) -> pd.DataFrame:
    """Build one entry-date record using only data available at entry."""
    records = []

    # Use Series row access: model names contain spaces and cannot be
    # safely accessed as namedtuple attributes.
    for _, forecast_row in forecasts.iterrows():
        entry_date = pd.Timestamp(forecast_row["trade_date"])
        # Saved forecasts represent volatility over the forecast horizon.
        # Convert to annualized volatility before comparing with annualized IV.
        annualization_factor = np.sqrt(252.0 / FORECAST_HORIZON)
        ml_forecast = (
            float(forecast_row[ML_MODEL]) * annualization_factor
        )
        historical_forecast = (
            float(forecast_row["Historical baseline"])
            * annualization_factor
        )

        entry_chain = market_data[
            market_data["trade_date"].eq(entry_date)
            & market_data["underlying"].eq(UNDERLYING)
        ]

        if entry_chain.empty:
            continue

        spots = entry_chain["underlying_price"].dropna().unique()
        if len(spots) != 1:
            continue

        spot = float(spots[0])
        if not np.isfinite(spot) or spot <= 0:
            continue

        expiry_result = get_expiry_chain(
            market_data,
            entry_date,
            spot,
        )
        if expiry_result is None:
            continue

        expiry_chain, expiry_date = expiry_result

        selected = select_atm_straddle(
            expiry_chain,
            entry_date,
            spot,
        )
        if selected is None:
            continue

        expiry_spot = expiry_lookup.get(
            (UNDERLYING, expiry_date.strftime("%Y-%m-%d"))
        )
        if expiry_spot is None:
            continue

        strike = selected["strike"]

        call_intrinsic = max(float(expiry_spot) - strike, 0.0)
        put_intrinsic = max(strike - float(expiry_spot), 0.0)

        payoff_per_unit = (
            call_intrinsic
            + put_intrinsic
            - selected["call_premium"]
            - selected["put_premium"]
        )

        pnl_per_lot = payoff_per_unit * selected["lot_size"]

        records.append(
            {
                "trade_date": entry_date,
                "expiry_date": expiry_date,
                "entry_spot": spot,
                "expiry_spot_proxy": float(expiry_spot),
                "strike": strike,
                "atm_iv": selected["atm_iv"],
                "ml_forecast": ml_forecast,
                "historical_forecast": historical_forecast,
                "ml_forecast_iv_ratio": ml_forecast / selected["atm_iv"],
                "historical_forecast_iv_ratio": (
                    historical_forecast / selected["atm_iv"]
                ),
                "call_premium": selected["call_premium"],
                "put_premium": selected["put_premium"],
                "total_premium": (
                    selected["call_premium"]
                    + selected["put_premium"]
                ),
                "lot_size": selected["lot_size"],
                "max_loss_per_lot": selected["max_loss_per_lot"],
                "pnl_per_lot": pnl_per_lot,
                "call_volume": selected["call_volume"],
                "put_volume": selected["put_volume"],
            }
        )

    return pd.DataFrame(records)


def select_non_overlapping_trades(
    entries: pd.DataFrame,
    method: str,
) -> pd.DataFrame:
    """Apply one signal and allow only one open position at a time."""
    if method == "Random Forest":
        signal_column = "ml_forecast_iv_ratio"
    elif method == "Historical baseline":
        signal_column = "historical_forecast_iv_ratio"
    else:
        raise ValueError(f"Unknown method: {method}")

    eligible = entries[
        entries[signal_column].ge(ENTRY_RATIO)
    ].sort_values("trade_date")

    selected = []
    last_exit = pd.Timestamp.min

    # iterrows preserves the original column names and avoids namedtuple
    # attribute conversion for columns that contain spaces.
    for _, row in eligible.iterrows():
        entry_date = pd.Timestamp(row["trade_date"])
        if entry_date <= last_exit:
            continue

        selected.append(row.to_dict())
        last_exit = pd.Timestamp(row["expiry_date"])

    # Preserve the schema when there are no signals, so downstream
    # concatenation and summary generation still work.
    result = pd.DataFrame(selected, columns=eligible.columns)

    result["selection_method"] = method
    result["signal_ratio"] = result[signal_column]

    return result


def summarize_trades(trades: pd.DataFrame) -> dict:
    """Calculate basic trade-level metrics."""
    if trades.empty:
        return {
            "trades": 0,
            "win_rate": np.nan,
            "total_pnl": 0.0,
            "mean_pnl": np.nan,
            "return_on_total_max_loss": np.nan,
            "max_drawdown_r": np.nan,
        }

    pnl = trades["pnl_per_lot"].astype(float).to_numpy()
    risk = trades["max_loss_per_lot"].astype(float).to_numpy()
    returns_r = pnl / risk

    cumulative = np.cumsum(returns_r)
    peaks = np.maximum.accumulate(
        np.maximum(cumulative, 0.0)
    )
    drawdown = peaks - cumulative

    return {
        "trades": len(trades),
        "win_rate": float(np.mean(pnl > 0)),
        "total_pnl": float(np.sum(pnl)),
        "mean_pnl": float(np.mean(pnl)),
        "return_on_total_max_loss": float(
            np.sum(pnl) / np.sum(risk)
        ),
        "max_drawdown_r": float(np.max(drawdown)),
    }


def main() -> None:
    print("Loading historical option-chain data...")
    market_data = load_market_data()

    print("Loading saved out-of-sample forecasts...")
    forecasts = load_test_forecasts()

    expiry_lookup = build_expiry_price_lookup(
        market_data[
            [
                "trade_date",
                "underlying",
                "actual_expiry_date",
                "underlying_price",
            ]
        ]
    )

    print(f"Test forecast dates: {len(forecasts)}")
    print("Building entry-date ATM straddles...")

    entries = build_entry_records(
        market_data,
        forecasts,
        expiry_lookup,
    )

    if entries.empty:
        raise RuntimeError(
            "No eligible straddles were built. Check data coverage, "
            "expiry selection, IV analysis, and risk/liquidity screens."
        )

    print(f"Eligible entry dates: {len(entries)}")

    all_trades = []

    for method in (ML_MODEL, "Historical baseline"):
        trades = select_non_overlapping_trades(entries, method)
        all_trades.append(trades)

        metrics = summarize_trades(trades)

        print(f"\n=== {method} ===")
        print(f"Trades:                     {metrics['trades']}")
        print(f"Win rate:                   {metrics['win_rate']:.1%}")
        print(f"Total P&L per lot:          ₹{metrics['total_pnl']:,.2f}")
        print(f"Mean P&L per lot:           ₹{metrics['mean_pnl']:,.2f}")
        print(
            "Return on total max loss:  "
            f"{metrics['return_on_total_max_loss']:.2%}"
        )
        print(
            f"Maximum drawdown:           "
            f"{metrics['max_drawdown_r']:.2f}R"
        )

    trade_log = pd.concat(all_trades, ignore_index=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    entries_path = OUTPUT_DIR / "nifty_straddle_entry_records.csv"
    trades_path = OUTPUT_DIR / "nifty_straddle_test_trades.csv"
    summary_path = OUTPUT_DIR / "nifty_straddle_test_summary.csv"

    entries.to_csv(entries_path, index=False)
    trade_log.to_csv(trades_path, index=False)

    summary_rows = []
    for method in (ML_MODEL, "Historical baseline"):
        method_trades = trade_log[
            trade_log["selection_method"].eq(method)
        ]
        summary_rows.append(
            {
                "underlying": UNDERLYING,
                "model": method,
                "forecast_horizon_days": FORECAST_HORIZON,
                "entry_ratio_threshold": ENTRY_RATIO,
                **summarize_trades(method_trades),
            }
        )

    pd.DataFrame(summary_rows).to_csv(
        summary_path,
        index=False,
    )

    print("\nSaved:")
    print(entries_path)
    print(trades_path)
    print(summary_path)


if __name__ == "__main__":
    main()
