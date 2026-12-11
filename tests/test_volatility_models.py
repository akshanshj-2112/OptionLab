import numpy as np
import pandas as pd
import pytest

from optionlab.volatility.features import ALL_FEATURE_COLUMNS
from optionlab.volatility.models import (
    calculate_qlike_loss,
    run_walk_forward_volatility_suite,
)


def _make_synthetic_enriched_dataset(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-01", periods=n)
    base_vol = np.clip(0.14 + 0.04 * np.sin(np.linspace(0, 8, n)) + rng.normal(0, 0.01, n), 0.06, 0.40)

    data: dict[str, object] = {
        "trade_date": dates,
        "underlying": "NIFTY",
        "target_rv_5d": np.clip(base_vol + rng.normal(0, 0.012, n), 0.05, 0.50),
    }
    for col in ALL_FEATURE_COLUMNS:
        if "iv" in col or "rv" in col or "ewma" in col:
            data[col] = np.clip(base_vol + rng.normal(0, 0.015, n), 0.05, 0.50)
        else:
            data[col] = rng.normal(0, 0.01, n)
    return pd.DataFrame(data)


def test_qlike_loss_zero_at_exact_and_asymmetric() -> None:
    actual = np.array([0.12, 0.16, 0.22])
    assert calculate_qlike_loss(actual, actual) == pytest.approx(0.0)
    # Under-predicting vol spikes is penalized more heavily than over-predicting
    assert calculate_qlike_loss(actual, actual * 0.8) > calculate_qlike_loss(
        actual, actual * 1.2
    )


def test_walk_forward_suite_produces_complete_oos_and_no_leakage() -> None:
    df = _make_synthetic_enriched_dataset(180)
    oos_base, summary = run_walk_forward_volatility_suite(
        df,
        underlying="NIFTY",
        horizon_days=5,
        min_train_rows=100,
        step_size=5,
    )

    assert len(oos_base) == 180 - 105
    assert not oos_base.isna().any().any()
    assert len(summary) == 9
    assert set(summary["model"]) == {
        "ATM IV (Market)",
        "EWMA (0.94)",
        "GJR-GARCH(1,1)-t",
        "HAR-RV-IV (Ridge)",
        "Random Forest",
        "HistGradientBoosting",
        "XGBoost (QLIKE)",
        "Ensemble (HAR+HGB)",
        "Ensemble (HAR+GARCH+XGB)",
    }

    # Perturb the final 10 targets drastically: earlier OOS forecasts must be identical
    perturbed = df.copy()
    perturbed.loc[170:, "target_rv_5d"] = 0.90
    oos_alt, _ = run_walk_forward_volatility_suite(
        perturbed,
        underlying="NIFTY",
        horizon_days=5,
        min_train_rows=100,
        step_size=5,
    )

    cols_to_check = [
        "GJR-GARCH(1,1)-t",
        "HAR-RV-IV (Ridge)",
        "Random Forest",
        "HistGradientBoosting",
        "XGBoost (QLIKE)",
    ]
    pd.testing.assert_frame_equal(
        oos_base.iloc[:50][cols_to_check],
        oos_alt.iloc[:50][cols_to_check],
    )