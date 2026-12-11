
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


TRADING_DAYS_PER_YEAR = 252

_REQUIRED_COLUMNS = {
    "trade_date",
    "underlying",
    "underlying_price",
}

FEATURE_COLUMNS = [
    "return_1d",
    "momentum_5d",
    "momentum_20d",
    "historical_volatility_5d",
    "historical_volatility_10d",
    "historical_volatility_20d",
    "historical_volatility_60d",
    "volatility_ratio_5d_20d",
]

BASELINE_COLUMN = "historical_volatility_20d"


@dataclass
class VolatilityForecastResult:
    underlying: str
    train_rows: int
    test_rows: int
    train_end_date: pd.Timestamp
    test_start_date: pd.Timestamp
    random_forest_mae: float
    historical_baseline_mae: float
    baseline_mae_reduction_pct: float
    forecasts: pd.DataFrame
    model: RandomForestRegressor


def _build_daily_price_series(
    data: pd.DataFrame,
    underlying: str,
) -> pd.DataFrame:
    """Extract one underlying price per trading date."""
    missing = _REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    selected = data.loc[
        data["underlying"].astype(str).str.upper() == underlying.upper(),
        ["trade_date", "underlying_price"],
    ].copy()

    if selected.empty:
        raise ValueError(f"No data found for underlying: {underlying}")

    selected["trade_date"] = pd.to_datetime(
        selected["trade_date"],
        errors="coerce",
    )
    selected["underlying_price"] = pd.to_numeric(
        selected["underlying_price"],
        errors="coerce",
    )

    selected = selected.dropna(
        subset=["trade_date", "underlying_price"]
    )
    selected = selected.loc[selected["underlying_price"] > 0]

    daily = (
        selected.groupby("trade_date", as_index=False)
        .agg(underlying_price=("underlying_price", "median"))
        .sort_values("trade_date")
        .reset_index(drop=True)
    )

    if len(daily) < 70:
        raise ValueError(
            f"Not enough daily observations for {underlying}: {len(daily)}"
        )

    return daily


def build_volatility_dataset(
    data: pd.DataFrame,
    underlying: str,
    forecast_horizon: int = 5,
) -> pd.DataFrame:
    """
    Build a supervised dataset for forecasting future realised volatility.

    Features at date t use information available through date t.
    The target uses returns from t+1 through t+forecast_horizon.

    Volatility is annualised using 252 trading days.
    """
    if forecast_horizon < 1:
        raise ValueError("forecast_horizon must be at least 1")

    daily = _build_daily_price_series(data, underlying)

    daily["return_1d"] = np.log(
        daily["underlying_price"]
        / daily["underlying_price"].shift(1)
    )

    daily["momentum_5d"] = daily["underlying_price"].pct_change(5)
    daily["momentum_20d"] = daily["underlying_price"].pct_change(20)

    for window in (5, 10, 20, 60):
        daily[f"historical_volatility_{window}d"] = (
            daily["return_1d"]
            .rolling(window)
            .std(ddof=1)
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

    daily["volatility_ratio_5d_20d"] = (
        daily["historical_volatility_5d"]
        / daily["historical_volatility_20d"]
    )

    # Future returns are used only to construct the prediction target.
    future_squared_returns = pd.Series(
        0.0,
        index=daily.index,
    )

    for step in range(1, forecast_horizon + 1):
        future_squared_returns += (
            daily["return_1d"].shift(-step).pow(2)
        )

    daily["target_future_volatility"] = np.sqrt(
        future_squared_returns
        * TRADING_DAYS_PER_YEAR
        / forecast_horizon
    )

    # The baseline volatility is already one of the model features.
    required_for_model = (
        FEATURE_COLUMNS + ["target_future_volatility"]
    )

    daily = daily.replace([np.inf, -np.inf], np.nan)
    daily = daily.dropna(subset=required_for_model)

    # Do not select BASELINE_COLUMN separately: it is already in
    # FEATURE_COLUMNS and selecting it twice creates duplicate columns.
    return daily[
        [
            "trade_date",
            "underlying_price",
            *FEATURE_COLUMNS,
            "target_future_volatility",
        ]
    ].reset_index(drop=True)


def evaluate_random_forest_forecast(
    data: pd.DataFrame,
    underlying: str,
    forecast_horizon: int = 5,
    test_fraction: float = 0.20,
) -> VolatilityForecastResult:
    """
    Train a Random Forest and evaluate it on the latest chronological
    portion of the available dataset.

    Training rows whose future target window overlaps the test period
    are purged from the training set.
    """
    if forecast_horizon < 1:
        raise ValueError("forecast_horizon must be at least 1")

    if not 0.10 <= test_fraction <= 0.50:
        raise ValueError("test_fraction must be between 0.10 and 0.50")

    dataset = build_volatility_dataset(
        data=data,
        underlying=underlying,
        forecast_horizon=forecast_horizon,
    )

    split_index = int(len(dataset) * (1.0 - test_fraction))

    # Purge training labels whose future-return window reaches
    # into the test period.
    train_end_index = split_index - forecast_horizon

    if train_end_index < 50 or len(dataset) - split_index < 10:
        raise ValueError(
            "Insufficient observations for chronological train/test split"
        )

    train = dataset.iloc[:train_end_index].copy()
    test = dataset.iloc[split_index:].copy()

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train[FEATURE_COLUMNS],
        train["target_future_volatility"],
    )

    predictions = model.predict(test[FEATURE_COLUMNS])
    actual = test["target_future_volatility"].to_numpy()
    baseline = test[BASELINE_COLUMN].to_numpy()

    rf_mae = float(mean_absolute_error(actual, predictions))
    baseline_mae = float(mean_absolute_error(actual, baseline))

    if baseline_mae > 0:
        reduction_pct = (
            (baseline_mae - rf_mae) / baseline_mae * 100.0
        )
    else:
        reduction_pct = 0.0

    forecasts = pd.DataFrame(
        {
            "trade_date": test["trade_date"].to_numpy(),
            "actual_future_volatility": actual,
            "random_forest_forecast": predictions,
            "historical_volatility_baseline": baseline,
        }
    )

    return VolatilityForecastResult(
        underlying=underlying.upper(),
        train_rows=len(train),
        test_rows=len(test),
        train_end_date=pd.Timestamp(train["trade_date"].iloc[-1]),
        test_start_date=pd.Timestamp(test["trade_date"].iloc[0]),
        random_forest_mae=rf_mae,
        historical_baseline_mae=baseline_mae,
        baseline_mae_reduction_pct=float(reduction_pct),
        forecasts=forecasts,
        model=model,
    )
