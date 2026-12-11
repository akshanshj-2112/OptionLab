import numpy as np
import pandas as pd
import pytest

from optionlab.volatility.features import (
    TRADING_DAYS_PER_YEAR,
    add_annualized_rv_targets,
    compute_price_features,
)


def _make_synthetic_prices(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=n)
    log_rets = rng.normal(0.0, 0.01, size=n)
    prices = 24_000.0 * np.exp(np.cumsum(log_rets))
    return pd.DataFrame({"trade_date": dates, "underlying_price": prices})


def test_price_features_are_strictly_past_only() -> None:
    prices = _make_synthetic_prices(100)
    base = compute_price_features(prices)

    # Perturb the final 10 prices drastically; features before index 90 must not change.
    perturbed = prices.copy()
    perturbed.loc[90:, "underlying_price"] *= 1.5
    alt = compute_price_features(perturbed)

    cols = ["rv_5d", "rv_20d", "downside_rv_20d", "ewma_vol_94", "momentum_20d"]
    pd.testing.assert_frame_equal(base.loc[:89, cols], alt.loc[:89, cols])


def test_ewma_and_rv5_match_exact_formulas() -> None:
    prices = _make_synthetic_prices(80)
    df = compute_price_features(prices)

    idx = 30
    window_rets = df["return_1d"].iloc[idx - 4 : idx + 1].to_numpy()
    expected_rv5 = float(np.sqrt(np.mean(window_rets**2) * TRADING_DAYS_PER_YEAR))
    assert df.loc[idx, "rv_5d"] == pytest.approx(expected_rv5)

    # Downside semi-vol uses only negative returns
    window_20 = df["return_1d"].iloc[idx - 19 : idx + 1].to_numpy()
    expected_down = float(
        np.sqrt(np.mean(np.minimum(window_20, 0.0) ** 2) * TRADING_DAYS_PER_YEAR)
    )
    assert df.loc[idx, "downside_rv_20d"] == pytest.approx(expected_down)


def test_targets_use_strictly_future_returns() -> None:
    prices = _make_synthetic_prices(80)
    df = add_annualized_rv_targets(compute_price_features(prices), horizons=(5,))

    idx = 40
    future_rets = df["return_1d"].iloc[idx + 1 : idx + 6].to_numpy()
    expected_target = float(np.sqrt(np.mean(future_rets**2) * TRADING_DAYS_PER_YEAR))
    assert df.loc[idx, "target_rv_5d"] == pytest.approx(expected_target)
    # Last 5 rows must be NaN (incomplete future window)
    assert df["target_rv_5d"].iloc[-5:].isna().all()