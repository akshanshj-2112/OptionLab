import numpy as np
import pandas as pd
import pytest

from optionlab.backtesting.costs import NSEOptionCostModel
from optionlab.backtesting.straddle_backtest import (
    StraddleBacktestConfig,
    annualize_forecast,
    evaluate_long_straddle,
    evaluate_short_iron_butterfly,
    run_non_overlapping_backtest,
)


def test_annualize_forecast_handles_both_scales() -> None:
    assert annualize_forecast(0.15, 5, "annualized") == pytest.approx(0.15)
    assert annualize_forecast(0.015, 5, "cumulative_horizon") == pytest.approx(
        0.015 * np.sqrt(252.0 / 5.0)
    )
    with pytest.raises(ValueError):
        annualize_forecast(-0.01, 5, "annualized")


def test_evaluate_long_straddle_gross_and_net() -> None:
    structure = {
        "strike": 24000.0,
        "lot_size": 75,
        "call_premium": 150.0,
        "put_premium": 150.0,
    }
    gross_only = evaluate_long_straddle(structure, 24500.0, NSEOptionCostModel.zero())
    net = evaluate_long_straddle(structure, 24500.0, NSEOptionCostModel())

    # Intrinsic = 500, paid = 300 -> +200 * 75 = +15,000
    assert gross_only["gross_pnl_per_lot"] == pytest.approx(15_000.0)
    assert gross_only["total_cost"] == 0.0
    assert net["gross_pnl_per_lot"] == pytest.approx(15_000.0)
    assert net["total_cost"] > 0.0
    assert net["pnl_per_lot"] == pytest.approx(15_000.0 - net["total_cost"])


def test_evaluate_short_iron_butterfly_caps_max_loss() -> None:
    structure = {
        "strike": 24000.0,
        "wing_width": 500.0,
        "lot_size": 75,
        "call_premium": 180.0,
        "put_premium": 170.0,
        "wing_call_premium": 35.0,
        "wing_put_premium": 40.0,
    }
    zero = NSEOptionCostModel.zero()
    # Net credit = 350 - 75 = 275; max loss = (500 - 275) * 75 = 16,875
    at_pin = evaluate_short_iron_butterfly(structure, 24000.0, zero)
    far_crash = evaluate_short_iron_butterfly(structure, 22000.0, zero)

    assert at_pin["gross_pnl_per_lot"] == pytest.approx(275.0 * 75)
    assert far_crash["gross_pnl_per_lot"] == pytest.approx(-225.0 * 75)


def test_adaptive_mode_selects_long_and_short_without_overlap() -> None:
    entries = pd.DataFrame(
        [
            {
                "trade_date": pd.Timestamp("2026-08-03"),
                "expiry_date": pd.Timestamp("2026-08-11"),
                "underlying": "NIFTY",
                "strike": 24000.0,
                "lot_size": 75,
                "atm_iv": 0.10,
                "random_forest_forecast": 0.12,
                "random_forest_iv_ratio": 1.20,
                "long_eligible": True,
                "long_max_loss_per_lot": 20_000.0,
                "long_gross_pnl_per_lot": 8_000.0,
                "long_total_cost": 150.0,
                "long_pnl_per_lot": 7_850.0,
                "short_eligible": True,
                "short_max_loss_per_lot": 15_000.0,
                "short_gross_pnl_per_lot": -5_000.0,
                "short_total_cost": 200.0,
                "short_pnl_per_lot": -5_200.0,
            },
            # Overlaps with first trade (Aug 5 <= Aug 11) -> must be skipped
            {
                "trade_date": pd.Timestamp("2026-08-05"),
                "expiry_date": pd.Timestamp("2026-08-18"),
                "underlying": "NIFTY",
                "strike": 24000.0,
                "lot_size": 75,
                "atm_iv": 0.15,
                "random_forest_forecast": 0.10,
                "random_forest_iv_ratio": 0.67,
                "long_eligible": True,
                "long_max_loss_per_lot": 20_000.0,
                "long_gross_pnl_per_lot": -10_000.0,
                "long_total_cost": 150.0,
                "long_pnl_per_lot": -10_150.0,
                "short_eligible": True,
                "short_max_loss_per_lot": 15_000.0,
                "short_gross_pnl_per_lot": 6_000.0,
                "short_total_cost": 200.0,
                "short_pnl_per_lot": 5_800.0,
            },
            # After Aug 11 -> should trigger short iron butterfly
            {
                "trade_date": pd.Timestamp("2026-08-12"),
                "expiry_date": pd.Timestamp("2026-08-25"),
                "underlying": "NIFTY",
                "strike": 24100.0,
                "lot_size": 75,
                "atm_iv": 0.16,
                "random_forest_forecast": 0.12,
                "random_forest_iv_ratio": 0.75,
                "long_eligible": True,
                "long_max_loss_per_lot": 20_000.0,
                "long_gross_pnl_per_lot": -9_000.0,
                "long_total_cost": 150.0,
                "long_pnl_per_lot": -9_150.0,
                "short_eligible": True,
                "short_max_loss_per_lot": 15_000.0,
                "short_gross_pnl_per_lot": 6_000.0,
                "short_total_cost": 200.0,
                "short_pnl_per_lot": 5_800.0,
            },
        ]
    )

    config = StraddleBacktestConfig(mode="adaptive", long_entry_ratio=1.10, short_entry_ratio=0.85)
    trades, metrics = run_non_overlapping_backtest(entries, "Random Forest", config)

    assert len(trades) == 2
    assert list(trades["trade_type"]) == ["long_straddle", "short_iron_butterfly"]
    assert metrics.net_total_pnl == pytest.approx(7_850.0 + 5_800.0)
    assert metrics.total_costs == pytest.approx(350.0)