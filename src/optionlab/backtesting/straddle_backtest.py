"""Unit-safe volatility backtesting engine for ATM straddles and iron butterflies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from optionlab.backtesting.costs import (
    NSEOptionCostModel,
    calculate_expiry_exercise_cost,
    calculate_option_order_cost,
    sum_costs,
)
from optionlab.backtesting.metrics import BacktestMetrics, calculate_backtest_metrics
from optionlab.pricing.market_analysis import analyze_option_chain_slice


TRADING_DAYS_PER_YEAR = 252.0

ForecastScale = Literal["cumulative_horizon", "annualized"]
StrategyMode = Literal["long_straddle", "short_iron_butterfly", "adaptive"]


@dataclass(frozen=True)
class StraddleBacktestConfig:
    """Configuration for volatility-signal straddle / iron-butterfly backtests."""

    underlying: str = "NIFTY"
    forecast_horizon: int = 5
    forecast_scale: ForecastScale = "cumulative_horizon"
    mode: StrategyMode = "adaptive"
    long_entry_ratio: float = 1.10
    short_entry_ratio: float = 0.85
    min_dte_days: int = 7
    wing_width: float = 500.0
    min_leg_volume: int = 1_000
    min_wing_volume: int = 100
    min_leg_premium: float = 5.0
    max_risk_per_lot: float = 30_000.0
    risk_free_rate: float = 0.065
    min_iv: float = 0.05
    max_iv: float = 0.80

    def __post_init__(self) -> None:
        if self.forecast_horizon < 1:
            raise ValueError("forecast_horizon must be at least 1.")
        if self.forecast_scale not in ("cumulative_horizon", "annualized"):
            raise ValueError(f"Unsupported forecast_scale: {self.forecast_scale!r}")
        if self.mode not in ("long_straddle", "short_iron_butterfly", "adaptive"):
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.short_entry_ratio >= self.long_entry_ratio:
            raise ValueError("short_entry_ratio must be strictly less than long_entry_ratio.")
        if self.wing_width <= 0 or self.max_risk_per_lot <= 0:
            raise ValueError("wing_width and max_risk_per_lot must be positive.")


def annualize_forecast(
    value: float,
    horizon_days: int,
    scale: ForecastScale,
) -> float:
    """Convert a volatility forecast to annualized decimal units."""
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"Forecast must be finite and non-negative, got {value}.")
    if scale == "annualized":
        return float(value)
    if scale == "cumulative_horizon":
        return float(value) * float(np.sqrt(TRADING_DAYS_PER_YEAR / horizon_days))
    raise ValueError(f"Unsupported forecast scale: {scale!r}")


def select_expiry_chain(
    market_data: pd.DataFrame,
    entry_date: pd.Timestamp,
    underlying: str,
    min_dte_days: int = 7,
) -> tuple[pd.DataFrame, pd.Timestamp] | None:
    """Select the first listed actual expiry at least min_dte_days away."""
    chain = market_data[
        market_data["trade_date"].eq(entry_date)
        & market_data["underlying"].eq(underlying.upper())
    ].copy()
    if chain.empty:
        return None

    target_expiry = entry_date + pd.Timedelta(days=min_dte_days)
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
    expiry_chain = chain[chain["actual_expiry_date"].eq(expiry)].copy()
    if expiry_chain.empty:
        return None
    return expiry_chain, expiry


def select_atm_structure(
    expiry_chain: pd.DataFrame,
    entry_date: pd.Timestamp,
    spot: float,
    config: StraddleBacktestConfig,
) -> dict | None:
    """Select the closest liquid ATM straddle and optional symmetric OTM wings."""
    analyzed = analyze_option_chain_slice(
        chain=expiry_chain,
        trade_date=entry_date.strftime("%Y-%m-%d"),
        underlying=config.underlying.upper(),
        risk_free_rate=config.risk_free_rate,
    )
    analyzed = analyzed[
        ["contract_symbol", "analysis_status", "implied_volatility"]
    ].drop_duplicates("contract_symbol")

    full_chain = expiry_chain.merge(
        analyzed,
        on="contract_symbol",
        how="left",
        validate="many_to_one",
    )

    atm_eligible = full_chain[
        full_chain["analysis_status"].eq("analyzed")
        & full_chain["implied_volatility"].between(config.min_iv, config.max_iv)
        & full_chain["close"].ge(config.min_leg_premium)
        & full_chain["volume"].ge(config.min_leg_volume)
        & full_chain["lot_size"].gt(0)
    ].copy()

    calls = atm_eligible[atm_eligible["option_type"].eq("CE")].copy()
    puts = atm_eligible[atm_eligible["option_type"].eq("PE")].copy()

    paired = calls.merge(
        puts,
        on=["strike", "actual_expiry_date"],
        suffixes=("_call", "_put"),
        how="inner",
    )
    if paired.empty:
        return None

    paired["moneyness_distance"] = (paired["strike"] / spot - 1.0).abs()
    paired["total_premium"] = paired["close_call"] + paired["close_put"]
    paired = paired[paired["lot_size_call"].eq(paired["lot_size_put"])].copy()
    if paired.empty:
        return None

    paired = paired.sort_values(["moneyness_distance", "total_premium"])
    row = paired.iloc[0]

    strike = float(row["strike"])
    lot_size = int(row["lot_size_call"])
    call_prem = float(row["close_call"])
    put_prem = float(row["close_put"])
    long_max_loss = (call_prem + put_prem) * lot_size

    # Look for symmetric OTM protective wings at strike +/- wing_width
    wing_call_strike = strike + config.wing_width
    wing_put_strike = strike - config.wing_width

    wing_calls = full_chain[
        full_chain["option_type"].eq("CE")
        & np.isclose(full_chain["strike"], wing_call_strike)
        & full_chain["close"].gt(0)
        & full_chain["volume"].ge(config.min_wing_volume)
        & full_chain["lot_size"].eq(lot_size)
    ]
    wing_puts = full_chain[
        full_chain["option_type"].eq("PE")
        & np.isclose(full_chain["strike"], wing_put_strike)
        & full_chain["close"].gt(0)
        & full_chain["volume"].ge(config.min_wing_volume)
        & full_chain["lot_size"].eq(lot_size)
    ]

    wing_call_prem = float(wing_calls.iloc[0]["close"]) if not wing_calls.empty else np.nan
    wing_put_prem = float(wing_puts.iloc[0]["close"]) if not wing_puts.empty else np.nan
    has_wings = bool(np.isfinite(wing_call_prem) and np.isfinite(wing_put_prem))

    if has_wings:
        net_credit = (call_prem + put_prem) - (wing_call_prem + wing_put_prem)
        short_max_loss = (config.wing_width - net_credit) * lot_size
        if net_credit <= 0 or short_max_loss <= 0:
            has_wings = False
            net_credit = np.nan
            short_max_loss = np.nan
    else:
        net_credit = np.nan
        short_max_loss = np.nan

    return {
        "strike": strike,
        "lot_size": lot_size,
        "call_premium": call_prem,
        "put_premium": put_prem,
        "call_iv": float(row["implied_volatility_call"]),
        "put_iv": float(row["implied_volatility_put"]),
        "atm_iv": float((row["implied_volatility_call"] + row["implied_volatility_put"]) / 2.0),
        "call_volume": int(row["volume_call"]),
        "put_volume": int(row["volume_put"]),
        "long_max_loss_per_lot": float(long_max_loss),
        "has_wings": has_wings,
        "wing_width": float(config.wing_width),
        "wing_call_premium": wing_call_prem,
        "wing_put_premium": wing_put_prem,
        "iron_butterfly_credit": float(net_credit) if has_wings else np.nan,
        "short_max_loss_per_lot": float(short_max_loss) if has_wings else np.nan,
    }


def evaluate_long_straddle(
    structure: dict,
    expiry_spot: float,
    cost_model: NSEOptionCostModel,
) -> dict[str, float]:
    """Price a long ATM straddle held to expiry with itemized NSE costs."""
    strike = structure["strike"]
    lot_size = structure["lot_size"]
    call_prem = structure["call_premium"]
    put_prem = structure["put_premium"]

    call_int = max(expiry_spot - strike, 0.0)
    put_int = max(strike - expiry_spot, 0.0)
    gross_pnl = (call_int + put_int - call_prem - put_prem) * lot_size

    costs = sum_costs(
        [
            calculate_option_order_cost(call_prem, lot_size, "BUY", cost_model),
            calculate_option_order_cost(put_prem, lot_size, "BUY", cost_model),
            calculate_expiry_exercise_cost(call_int, lot_size, "BUY", cost_model),
            calculate_expiry_exercise_cost(put_int, lot_size, "BUY", cost_model),
        ]
    )

    return {
        "gross_pnl_per_lot": float(gross_pnl),
        "total_cost": float(costs.total_cost),
        "pnl_per_lot": float(gross_pnl - costs.total_cost),
        "brokerage": float(costs.brokerage),
        "stt": float(costs.stt),
        "slippage": float(costs.slippage),
    }


def evaluate_short_iron_butterfly(
    structure: dict,
    expiry_spot: float,
    cost_model: NSEOptionCostModel,
) -> dict[str, float]:
    """Price a short ATM iron butterfly held to expiry with itemized NSE costs."""
    strike = structure["strike"]
    width = structure["wing_width"]
    lot_size = structure["lot_size"]
    short_call_prem = structure["call_premium"]
    short_put_prem = structure["put_premium"]
    long_call_prem = structure["wing_call_premium"]
    long_put_prem = structure["wing_put_premium"]

    net_credit = (short_call_prem + short_put_prem) - (long_call_prem + long_put_prem)
    short_call_int = max(expiry_spot - strike, 0.0)
    short_put_int = max(strike - expiry_spot, 0.0)
    long_call_int = max(expiry_spot - (strike + width), 0.0)
    long_put_int = max((strike - width) - expiry_spot, 0.0)

    payoff_per_unit = (
        net_credit
        - (short_call_int + short_put_int)
        + (long_call_int + long_put_int)
    )
    gross_pnl = payoff_per_unit * lot_size

    costs = sum_costs(
        [
            calculate_option_order_cost(short_call_prem, lot_size, "SELL", cost_model),
            calculate_option_order_cost(short_put_prem, lot_size, "SELL", cost_model),
            calculate_option_order_cost(long_call_prem, lot_size, "BUY", cost_model),
            calculate_option_order_cost(long_put_prem, lot_size, "BUY", cost_model),
            calculate_expiry_exercise_cost(long_call_int, lot_size, "BUY", cost_model),
            calculate_expiry_exercise_cost(long_put_int, lot_size, "BUY", cost_model),
        ]
    )

    return {
        "gross_pnl_per_lot": float(gross_pnl),
        "total_cost": float(costs.total_cost),
        "pnl_per_lot": float(gross_pnl - costs.total_cost),
        "brokerage": float(costs.brokerage),
        "stt": float(costs.stt),
        "slippage": float(costs.slippage),
    }


def build_volatility_entry_records(
    market_data: pd.DataFrame,
    forecasts: pd.DataFrame,
    expiry_lookup: dict[tuple[str, str], float],
    config: StraddleBacktestConfig,
    cost_model: NSEOptionCostModel = NSEOptionCostModel(),
    *,
    model_columns: tuple[str, ...] = ("Random Forest", "Historical baseline"),
) -> pd.DataFrame:
    """Build entry-date records with annualized forecasts and long/short payoffs."""
    records = []
    underlying = config.underlying.upper()

    for _, forecast_row in forecasts.iterrows():
        entry_date = pd.Timestamp(forecast_row["trade_date"])

        entry_chain = market_data[
            market_data["trade_date"].eq(entry_date)
            & market_data["underlying"].eq(underlying)
        ]
        if entry_chain.empty:
            continue

        spots = entry_chain["underlying_price"].dropna().unique()
        if len(spots) != 1:
            continue
        spot = float(spots[0])
        if not np.isfinite(spot) or spot <= 0:
            continue

        expiry_result = select_expiry_chain(
            market_data,
            entry_date,
            underlying,
            min_dte_days=config.min_dte_days,
        )
        if expiry_result is None:
            continue
        expiry_chain, expiry_date = expiry_result

        structure = select_atm_structure(expiry_chain, entry_date, spot, config)
        if structure is None:
            continue

        expiry_spot = expiry_lookup.get((underlying, expiry_date.strftime("%Y-%m-%d")))
        if expiry_spot is None:
            continue
        expiry_spot = float(expiry_spot)

        long_eval = evaluate_long_straddle(structure, expiry_spot, cost_model)
        long_eligible = structure["long_max_loss_per_lot"] <= config.max_risk_per_lot

        short_eligible = bool(
            structure["has_wings"]
            and structure["short_max_loss_per_lot"] <= config.max_risk_per_lot
        )
        if short_eligible:
            short_eval = evaluate_short_iron_butterfly(structure, expiry_spot, cost_model)
        else:
            short_eval = {
                "gross_pnl_per_lot": np.nan,
                "total_cost": np.nan,
                "pnl_per_lot": np.nan,
                "brokerage": np.nan,
                "stt": np.nan,
                "slippage": np.nan,
            }

        row: dict[str, object] = {
            "trade_date": entry_date,
            "expiry_date": expiry_date,
            "underlying": underlying,
            "entry_spot": spot,
            "expiry_spot_proxy": expiry_spot,
            "strike": structure["strike"],
            "lot_size": structure["lot_size"],
            "atm_iv": structure["atm_iv"],
            "call_premium": structure["call_premium"],
            "put_premium": structure["put_premium"],
            "long_eligible": long_eligible,
            "long_max_loss_per_lot": structure["long_max_loss_per_lot"],
            "long_gross_pnl_per_lot": long_eval["gross_pnl_per_lot"],
            "long_total_cost": long_eval["total_cost"],
            "long_pnl_per_lot": long_eval["pnl_per_lot"],
            "short_eligible": short_eligible,
            "short_max_loss_per_lot": structure["short_max_loss_per_lot"],
            "short_gross_pnl_per_lot": short_eval["gross_pnl_per_lot"],
            "short_total_cost": short_eval["total_cost"],
            "short_pnl_per_lot": short_eval["pnl_per_lot"],
        }

        for model_name in model_columns:
            ann_forecast = annualize_forecast(
                float(forecast_row[model_name]),
                horizon_days=config.forecast_horizon,
                scale=config.forecast_scale,
            )
            slug = model_name.lower().replace(" ", "_")
            row[f"{slug}_forecast"] = ann_forecast
            row[f"{slug}_iv_ratio"] = ann_forecast / structure["atm_iv"]

        records.append(row)

    return pd.DataFrame(records)


def run_non_overlapping_backtest(
    entries: pd.DataFrame,
    method: str,
    config: StraddleBacktestConfig,
) -> tuple[pd.DataFrame, BacktestMetrics]:
    """Run a non-overlapping trade simulation for one forecasting method."""
    slug = method.lower().replace(" ", "_")
    ratio_col = f"{slug}_iv_ratio"
    forecast_col = f"{slug}_forecast"

    if entries.empty:
        empty = pd.DataFrame()
        return empty, calculate_backtest_metrics(empty)

    if ratio_col not in entries.columns:
        raise ValueError(f"Missing signal column {ratio_col!r} in entries.")

    ordered = entries.sort_values("trade_date")
    selected_rows: list[dict] = []
    last_exit = pd.Timestamp.min

    for _, row in ordered.iterrows():
        entry_date = pd.Timestamp(row["trade_date"])
        if entry_date <= last_exit:
            continue

        ratio = float(row[ratio_col])
        trade_type: str | None = None

        if (
            config.mode in ("long_straddle", "adaptive")
            and ratio >= config.long_entry_ratio
            and bool(row["long_eligible"])
        ):
            trade_type = "long_straddle"
        elif (
            config.mode in ("short_iron_butterfly", "adaptive")
            and ratio <= config.short_entry_ratio
            and bool(row["short_eligible"])
        ):
            trade_type = "short_iron_butterfly"

        if trade_type is None:
            continue

        prefix = "long" if trade_type == "long_straddle" else "short"
        selected_rows.append(
            {
                "selection_method": method,
                "trade_type": trade_type,
                "underlying": row["underlying"],
                "trade_date": entry_date,
                "expiry_date": pd.Timestamp(row["expiry_date"]),
                "strike": float(row["strike"]),
                "lot_size": int(row["lot_size"]),
                "atm_iv": float(row["atm_iv"]),
                "forecast_vol": float(row[forecast_col]),
                "signal_ratio": ratio,
                "max_loss_per_lot": float(row[f"{prefix}_max_loss_per_lot"]),
                "gross_pnl_per_lot": float(row[f"{prefix}_gross_pnl_per_lot"]),
                "total_cost": float(row[f"{prefix}_total_cost"]),
                "pnl_per_lot": float(row[f"{prefix}_pnl_per_lot"]),
            }
        )
        last_exit = pd.Timestamp(row["expiry_date"])

    trades = pd.DataFrame(selected_rows)
    metrics = calculate_backtest_metrics(trades)
    return trades, metrics