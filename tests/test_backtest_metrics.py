import math

import pandas as pd
import pytest

from optionlab.backtesting.metrics import (
    calculate_backtest_metrics,
    calculate_max_drawdown,
)


def test_empty_trades_returns_zero_count_and_nans() -> None:
    metrics = calculate_backtest_metrics(pd.DataFrame())
    assert metrics.trades == 0
    assert metrics.net_total_pnl == 0.0
    assert metrics.max_drawdown_r == 0.0
    assert math.isnan(metrics.win_rate)
    assert math.isnan(metrics.trade_sharpe)


def test_metrics_separate_gross_costs_and_net() -> None:
    df = pd.DataFrame(
        [
            {
                "expiry_date": "2026-08-11",
                "max_loss_per_lot": 20_000.0,
                "gross_pnl_per_lot": 10_000.0,
                "total_cost": 200.0,
                "pnl_per_lot": 9_800.0,
            },
            {
                "expiry_date": "2026-08-18",
                "max_loss_per_lot": 20_000.0,
                "gross_pnl_per_lot": -5_000.0,
                "total_cost": 150.0,
                "pnl_per_lot": -5_150.0,
            },
        ]
    )
    m = calculate_backtest_metrics(df)

    assert m.trades == 2
    assert m.win_rate == pytest.approx(0.5)
    assert m.gross_total_pnl == pytest.approx(5_000.0)
    assert m.total_costs == pytest.approx(350.0)
    assert m.net_total_pnl == pytest.approx(4_650.0)
    assert m.profit_factor == pytest.approx(9_800.0 / 5_150.0)
    assert m.return_on_total_max_loss == pytest.approx(4_650.0 / 40_000.0)
    assert m.max_drawdown_inr == pytest.approx(5_150.0)
    assert m.max_drawdown_r == pytest.approx(5_150.0 / 20_000.0)


def test_drawdown_sorts_by_expiry_date_not_input_order() -> None:
    # Out of chronological order: two losses actually happen back-to-back
    # before the big win, so true max drawdown is 2000 (not 1000).
    df = pd.DataFrame(
        [
            {"expiry_date": "2026-08-25", "max_loss_per_lot": 10_000.0, "pnl_per_lot": 5_000.0},
            {"expiry_date": "2026-08-11", "max_loss_per_lot": 10_000.0, "pnl_per_lot": -1_000.0},
            {"expiry_date": "2026-08-18", "max_loss_per_lot": 10_000.0, "pnl_per_lot": -1_000.0},
        ]
    )
    m = calculate_backtest_metrics(df)
    assert m.max_drawdown_inr == pytest.approx(2_000.0)
    assert m.max_drawdown_r == pytest.approx(0.20)


def test_all_winning_trades_gives_infinite_profit_factor_and_sortino() -> None:
    df = pd.DataFrame(
        [
            {"expiry_date": "2026-08-11", "max_loss_per_lot": 10_000.0, "pnl_per_lot": 2_000.0},
            {"expiry_date": "2026-08-18", "max_loss_per_lot": 10_000.0, "pnl_per_lot": 4_000.0},
        ]
    )
    m = calculate_backtest_metrics(df)
    assert math.isinf(m.profit_factor)
    assert math.isinf(m.trade_sortino)
    assert m.max_drawdown_r == 0.0
    assert m.downside_deviation_r == 0.0


def test_invalid_risk_or_missing_columns_raise() -> None:
    with pytest.raises(ValueError):
        calculate_backtest_metrics(pd.DataFrame([{"pnl_per_lot": 100.0}]))
    with pytest.raises(ValueError):
        calculate_backtest_metrics(
            pd.DataFrame([{"pnl_per_lot": 100.0, "max_loss_per_lot": 0.0}])
        )


def test_calculate_max_drawdown_helper() -> None:
    assert calculate_max_drawdown([]) == 0.0
    assert calculate_max_drawdown([1.0, -0.5, -0.5, 2.0]) == pytest.approx(1.0)