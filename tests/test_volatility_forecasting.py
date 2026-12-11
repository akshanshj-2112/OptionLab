
import numpy as np
import pandas as pd

from optionlab.volatility.forecasting import (
    build_volatility_dataset,
    evaluate_random_forest_forecast,
)


def make_sample_data(
    number_of_days: int = 320,
) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    dates = pd.bdate_range(
        start="2024-01-01",
        periods=number_of_days,
    )

    returns = rng.normal(
        loc=0.0003,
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

    # Simulate the same underlying price repeated across option contracts.
    return pd.concat(
        [daily, daily, daily],
        ignore_index=True,
    )


def test_dataset_has_one_row_per_date():
    data = make_sample_data()

    dataset = build_volatility_dataset(
        data,
        underlying="NIFTY",
    )

    assert dataset["trade_date"].is_unique
    assert dataset["trade_date"].is_monotonic_increasing


def test_future_volatility_target_uses_next_five_returns():
    data = make_sample_data()
    dataset = build_volatility_dataset(data, "NIFTY")

    prices = (
        data.drop_duplicates("trade_date")
        .sort_values("trade_date")["underlying_price"]
        .to_numpy()
    )

    returns = np.log(prices[1:] / prices[:-1])

    row_date = dataset["trade_date"].iloc[100]
    original_dates = (
        data.drop_duplicates("trade_date")
        .sort_values("trade_date")["trade_date"]
        .reset_index(drop=True)
    )

    original_index = int(
        np.flatnonzero(original_dates == row_date)[0]
    )

    future_returns = returns[
        original_index:original_index + 5
    ]

    expected = np.sqrt(
        np.sum(future_returns ** 2) * 252 / 5
    )

    actual = dataset.loc[
        dataset["trade_date"] == row_date,
        "target_future_volatility",
    ].iloc[0]

    assert np.isclose(actual, expected)


def test_random_forest_uses_chronological_test_data():
    data = make_sample_data()

    result = evaluate_random_forest_forecast(
        data,
        underlying="NIFTY",
    )

    assert result.train_rows > 0
    assert result.test_rows > 0
    assert result.train_end_date < result.test_start_date

    assert np.isfinite(result.random_forest_mae)
    assert np.isfinite(result.historical_baseline_mae)

    assert (
        result.forecasts["random_forest_forecast"] >= 0
    ).all()
