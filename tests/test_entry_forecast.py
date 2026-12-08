
import numpy as np
import pandas as pd
import pytest

from optionlab.volatility.entry_forecast import (
    forecast_volatility_at_date,
)


def make_sample_data(
    number_of_days: int = 360,
) -> pd.DataFrame:
    rng = np.random.default_rng(17)

    dates = pd.bdate_range(
        start="2024-01-01",
        periods=number_of_days,
    )

    returns = rng.normal(
        loc=0.0002,
        scale=0.012,
        size=number_of_days,
    )

    prices = 22000.0 * np.exp(np.cumsum(returns))

    daily = pd.DataFrame(
        {
            "trade_date": dates,
            "underlying": "NIFTY",
            "underlying_price": prices,
        }
    )

    return pd.concat(
        [daily, daily],
        ignore_index=True,
    )


def test_entry_forecast_training_targets_end_by_forecast_date():
    data = make_sample_data()
    forecast_date = pd.Timestamp("2025-03-03")

    result = forecast_volatility_at_date(
        data,
        underlying="NIFTY",
        forecast_date=forecast_date,
        forecast_horizon=5,
    )

    assert result.forecast_date == forecast_date
    assert result.training_observations >= 50
    assert result.training_target_end_date <= forecast_date
    assert result.training_last_feature_date < forecast_date
    assert np.isfinite(result.forecast)
    assert result.forecast >= 0


def test_entry_forecast_ignores_data_after_forecast_date():
    data = make_sample_data()
    forecast_date = pd.Timestamp("2025-03-03")

    original_result = forecast_volatility_at_date(
        data,
        underlying="NIFTY",
        forecast_date=forecast_date,
    )

    # Add extreme future prices. They must not affect this forecast.
    future_dates = pd.bdate_range(
        start=forecast_date + pd.Timedelta(days=1),
        periods=10,
    )

    future_data = pd.DataFrame(
        {
            "trade_date": future_dates,
            "underlying": "NIFTY",
            "underlying_price": np.linspace(
                50000,
                100000,
                len(future_dates),
            ),
        }
    )

    data_with_future = pd.concat(
        [data, future_data],
        ignore_index=True,
    )

    result_with_future = forecast_volatility_at_date(
        data_with_future,
        underlying="NIFTY",
        forecast_date=forecast_date,
    )

    assert result_with_future.forecast == pytest.approx(
        original_result.forecast
    )


def test_entry_forecast_requires_a_trading_date():
    data = make_sample_data()

    with pytest.raises(ValueError, match="No underlying price"):
        forecast_volatility_at_date(
            data,
            underlying="NIFTY",
            forecast_date="2025-03-08",
        )
