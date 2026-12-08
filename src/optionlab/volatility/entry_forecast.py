
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from optionlab.volatility.forecasting import (
    FEATURE_COLUMNS,
    TRADING_DAYS_PER_YEAR,
    _build_daily_price_series,
    build_volatility_dataset,
)


@dataclass
class EntryDateVolatilityForecast:
    underlying: str
    forecast_date: pd.Timestamp
    training_observations: int
    training_last_feature_date: pd.Timestamp
    training_target_end_date: pd.Timestamp
    forecast: float
    model: RandomForestRegressor


def _calculate_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Calculate the same past-only features used during model training."""
    features = daily.copy()

    features["return_1d"] = np.log(
        features["underlying_price"]
        / features["underlying_price"].shift(1)
    )

    features["momentum_5d"] = (
        features["underlying_price"].pct_change(5)
    )
    features["momentum_20d"] = (
        features["underlying_price"].pct_change(20)
    )

    for window in (5, 10, 20, 60):
        features[f"historical_volatility_{window}d"] = (
            features["return_1d"]
            .rolling(window)
            .std(ddof=1)
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

    features["volatility_ratio_5d_20d"] = (
        features["historical_volatility_5d"]
        / features["historical_volatility_20d"]
    )

    return features.replace([np.inf, -np.inf], np.nan)


def forecast_volatility_at_date(
    data: pd.DataFrame,
    underlying: str,
    forecast_date: str | pd.Timestamp,
    forecast_horizon: int = 5,
) -> EntryDateVolatilityForecast:
    """
    Train using only information observable by forecast_date,
    then forecast future realised volatility for that date.

    The forecast is made using the underlying's closing price on
    forecast_date. Training target windows must end no later than
    forecast_date.
    """
    if forecast_horizon < 1:
        raise ValueError("forecast_horizon must be at least 1")

    forecast_date = pd.Timestamp(forecast_date).normalize()

    # Hard cutoff: data after the requested entry date is not used.
    date_values = pd.to_datetime(data["trade_date"], errors="coerce")
    historical_data = data.loc[
        date_values.dt.normalize() <= forecast_date
    ].copy()

    daily = _build_daily_price_series(
        historical_data,
        underlying,
    )

    daily_dates = daily["trade_date"].dt.normalize()
    matching_indices = np.flatnonzero(
        daily_dates.to_numpy() == forecast_date.to_datetime64()
    )

    if len(matching_indices) == 0:
        raise ValueError(
            f"No underlying price available for {underlying} "
            f"on {forecast_date.date()}"
        )

    forecast_index = int(matching_indices[0])

    if forecast_index < 70:
        raise ValueError(
            "Not enough historical data before forecast date"
        )

    # Build supervised examples from data cut off at the forecast date.
    training_dataset = build_volatility_dataset(
        historical_data,
        underlying=underlying,
        forecast_horizon=forecast_horizon,
    )

    date_to_index = {
        date: index
        for index, date in enumerate(daily_dates)
    }

    # A training label is usable only if its entire future-return
    # window has finished by the forecast date.
    latest_training_feature_index = (
        forecast_index - forecast_horizon
    )

    training_dataset["_daily_index"] = (
        training_dataset["trade_date"]
        .dt.normalize()
        .map(date_to_index)
    )

    training_dataset = training_dataset.loc[
        training_dataset["_daily_index"]
        <= latest_training_feature_index
    ].copy()

    if len(training_dataset) < 50:
        raise ValueError(
            "Not enough completed historical target windows "
            "to train the model"
        )

    # Calculate the feature row for the actual forecast date.
    features = _calculate_features(daily)
    forecast_row = features.iloc[[forecast_index]]

    if forecast_row[FEATURE_COLUMNS].isna().any(axis=None):
        raise ValueError(
            "Forecast-date features contain missing values"
        )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        training_dataset[FEATURE_COLUMNS],
        training_dataset["target_future_volatility"],
    )

    forecast = float(
        model.predict(forecast_row[FEATURE_COLUMNS])[0]
    )

    training_last_feature_date = pd.Timestamp(
        training_dataset["trade_date"].max()
    )

    last_feature_index = int(
        training_dataset["_daily_index"].max()
    )

    target_end_index = last_feature_index + forecast_horizon
    training_target_end_date = pd.Timestamp(
        daily["trade_date"].iloc[target_end_index]
    )

    return EntryDateVolatilityForecast(
        underlying=underlying.upper(),
        forecast_date=forecast_date,
        training_observations=len(training_dataset),
        training_last_feature_date=training_last_feature_date,
        training_target_end_date=training_target_end_date,
        forecast=forecast,
        model=model,
    )
