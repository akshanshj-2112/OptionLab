"""Standardized performance metrics for defined-risk option backtests."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestMetrics:
    """Summary metrics for a sequence of closed defined-risk option trades."""

    trades: int
    win_rate: float
    gross_total_pnl: float
    total_costs: float
    net_total_pnl: float
    mean_net_pnl: float
    median_net_pnl: float
    return_on_total_max_loss: float
    mean_return_on_risk: float
    profit_factor: float
    max_drawdown_inr: float
    max_drawdown_r: float
    downside_deviation_r: float
    trade_sharpe: float
    trade_sortino: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def calculate_max_drawdown(values: np.ndarray) -> float:
    """Calculate peak-to-trough drawdown from realized P&L or R-multiples."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    equity = np.cumsum(arr)
    peaks = np.maximum.accumulate(np.maximum(equity, 0.0))
    return float(np.max(peaks - equity))


def calculate_backtest_metrics(
    trades: pd.DataFrame,
    *,
    net_pnl_col: str = "pnl_per_lot",
    risk_col: str = "max_loss_per_lot",
    gross_pnl_col: str = "gross_pnl_per_lot",
    cost_col: str = "total_cost",
    exit_date_col: str = "expiry_date",
) -> BacktestMetrics:
    """Compute expiry-ordered, net-of-cost performance metrics for a trade log."""
    if trades.empty:
        return BacktestMetrics(
            trades=0,
            win_rate=np.nan,
            gross_total_pnl=0.0,
            total_costs=0.0,
            net_total_pnl=0.0,
            mean_net_pnl=np.nan,
            median_net_pnl=np.nan,
            return_on_total_max_loss=np.nan,
            mean_return_on_risk=np.nan,
            profit_factor=np.nan,
            max_drawdown_inr=0.0,
            max_drawdown_r=0.0,
            downside_deviation_r=np.nan,
            trade_sharpe=np.nan,
            trade_sortino=np.nan,
        )

    for required in (net_pnl_col, risk_col):
        if required not in trades.columns:
            raise ValueError(f"Missing required column: {required}")

    ordered = trades.copy()
    if exit_date_col in ordered.columns:
        ordered["_sort_exit"] = pd.to_datetime(
            ordered[exit_date_col], errors="coerce"
        )
        ordered = ordered.sort_values("_sort_exit", kind="mergesort")

    net_pnl = ordered[net_pnl_col].astype(float).to_numpy()
    risk = ordered[risk_col].astype(float).to_numpy()

    if np.any(risk <= 0) or not np.all(np.isfinite(risk)):
        raise ValueError(f"{risk_col} must contain finite positive values.")
    if not np.all(np.isfinite(net_pnl)):
        raise ValueError(f"{net_pnl_col} must contain finite values.")

    if gross_pnl_col in ordered.columns:
        gross_pnl = ordered[gross_pnl_col].astype(float).to_numpy()
    else:
        gross_pnl = net_pnl.copy()

    if cost_col in ordered.columns:
        costs = ordered[cost_col].astype(float).to_numpy()
    else:
        costs = gross_pnl - net_pnl

    returns_r = net_pnl / risk

    gross_wins = float(np.sum(net_pnl[net_pnl > 0.0]))
    gross_losses = float(np.abs(np.sum(net_pnl[net_pnl < 0.0])))

    if gross_losses > 0.0:
        profit_factor = gross_wins / gross_losses
    elif gross_wins > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    mean_r = float(np.mean(returns_r))
    downside_r = float(np.sqrt(np.mean(np.minimum(returns_r, 0.0) ** 2)))

    if len(returns_r) >= 2:
        std_r = float(np.std(returns_r, ddof=1))
        trade_sharpe = mean_r / std_r if std_r > 0.0 else np.nan
        if downside_r > 0.0:
            trade_sortino = mean_r / downside_r
        elif mean_r > 0.0:
            trade_sortino = float("inf")
        else:
            trade_sortino = np.nan
    else:
        trade_sharpe = np.nan
        trade_sortino = np.nan

    return BacktestMetrics(
        trades=int(len(ordered)),
        win_rate=float(np.mean(net_pnl > 0.0)),
        gross_total_pnl=float(np.sum(gross_pnl)),
        total_costs=float(np.sum(costs)),
        net_total_pnl=float(np.sum(net_pnl)),
        mean_net_pnl=float(np.mean(net_pnl)),
        median_net_pnl=float(np.median(net_pnl)),
        return_on_total_max_loss=float(np.sum(net_pnl) / np.sum(risk)),
        mean_return_on_risk=mean_r,
        profit_factor=float(profit_factor),
        max_drawdown_inr=calculate_max_drawdown(net_pnl),
        max_drawdown_r=calculate_max_drawdown(returns_r),
        downside_deviation_r=downside_r,
        trade_sharpe=float(trade_sharpe),
        trade_sortino=float(trade_sortino),
    )