
"""
OptionLab — Volatility Model Comparison

Models:
1. Historical volatility baseline
2. GARCH(1,1)
3. Random Forest
4. XGBoost

Evaluation:
- NIFTY and BANKNIFTY
- 5, 10 and 20 trading-day horizons
- Validation and test sets
- MAE and RMSE

GARCH parameters are fitted using training returns only.
ML models are fitted using training rows only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "ml_dataset"
FULL_PATH = DATA / "ml_dataset_full.csv"
TRAIN_PATH = DATA / "train.csv"
VAL_PATH = DATA / "validation.csv"
TEST_PATH = DATA / "test.csv"

OUTPUT_DIR = DATA / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["NIFTY", "BANKNIFTY"]
HORIZONS = [5, 10, 20]

FEATURES = [
    "log_return",
    "simple_return",
    "rolling_vol_5d",
    "rolling_vol_10d",
    "rolling_vol_20d",
    "rolling_mean_return_5d",
    "rolling_mean_return_10d",
    "rolling_mean_return_20d",
    "rolling_mean_abs_return_5d",
    "rolling_mean_abs_return_10d",
    "rolling_mean_abs_return_20d",
]


def metrics(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

    return {
        "observations": len(actual),
        "MAE": mean_absolute_error(actual, forecast),
        "RMSE": np.sqrt(mean_squared_error(actual, forecast)),
    }


def load_data():
    full = pd.read_csv(FULL_PATH, parse_dates=["trade_date"])
    train = pd.read_csv(TRAIN_PATH, parse_dates=["trade_date"])
    val = pd.read_csv(VAL_PATH, parse_dates=["trade_date"])
    test = pd.read_csv(TEST_PATH, parse_dates=["trade_date"])

    return full, train, val, test


# ============================================================
# GARCH(1,1)
# ============================================================

def garch_nll(params, returns):
    omega, alpha, beta = params

    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return 1e12

    n = len(returns)
    variance = np.empty(n)
    variance[0] = np.var(returns)

    for i in range(1, n):
        variance[i] = (
            omega
            + alpha * returns[i - 1] ** 2
            + beta * variance[i - 1]
        )

    variance = np.maximum(variance, 1e-12)

    return 0.5 * np.sum(
        np.log(variance) + returns**2 / variance
    )


def fit_garch(train_returns):
    # Scale returns by 100 for numerical stability.
    r = np.asarray(train_returns, dtype=float) * 100.0
    r = r[np.isfinite(r)]

    if len(r) < 50:
        raise ValueError("Not enough training returns for GARCH.")

    initial_var = max(np.var(r), 1e-6)

    result = minimize(
        garch_nll,
        x0=[initial_var * 0.05, 0.08, 0.88],
        args=(r,),
        method="SLSQP",
        bounds=[
            (1e-10, None),
            (0.0, 0.999),
            (0.0, 0.999),
        ],
        constraints=[
            {
                "type": "ineq",
                "fun": lambda p: 0.999 - p[1] - p[2],
            }
        ],
        options={"maxiter": 2000, "ftol": 1e-10},
    )

    if not result.success:
        raise RuntimeError(f"GARCH estimation failed: {result.message}")

    return result.x


def garch_forecasts(full, train, symbol):
    """
    Estimate parameters on training returns only.
    Filter conditional variance through time using observed returns.
    At each date, forecast future cumulative realized volatility.
    """

    symbol_full = (
        full[full["symbol"] == symbol]
        .sort_values("trade_date")
        .copy()
    )

    symbol_train = train[train["symbol"] == symbol]

    train_dates = set(symbol_train["trade_date"])

    train_returns = symbol_full.loc[
        symbol_full["trade_date"].isin(train_dates),
        "log_return",
    ].dropna()

    omega, alpha, beta = fit_garch(train_returns)

    # Keep the same 100x return scaling used in fitting.
    returns = symbol_full["log_return"].to_numpy(dtype=float) * 100.0

    conditional_var = np.full(len(returns), np.nan)
    valid = np.flatnonzero(np.isfinite(returns))

    if len(valid) == 0:
        raise ValueError(f"No valid returns for {symbol}")

    first = valid[0]
    train_scaled = np.asarray(train_returns, dtype=float) * 100.0
    conditional_var[first] = max(np.var(train_scaled), 1e-8)

    for i in range(first + 1, len(returns)):
        if not np.isfinite(returns[i - 1]):
            conditional_var[i] = conditional_var[i - 1]
            continue

        conditional_var[i] = (
            omega
            + alpha * returns[i - 1] ** 2
            + beta * conditional_var[i - 1]
        )

    forecasts = {}

    for i, date in enumerate(symbol_full["trade_date"]):
        if not np.isfinite(conditional_var[i]) or not np.isfinite(returns[i]):
            continue

        next_var = (
            omega
            + alpha * returns[i] ** 2
            + beta * conditional_var[i]
        )

        for horizon in HORIZONS:
            total_variance = 0.0
            forecast_var = max(next_var, 1e-12)

            for step in range(horizon):
                total_variance += forecast_var

                # Expected variance recursion for future steps.
                forecast_var = (
                    omega + (alpha + beta) * forecast_var
                )

            # Convert from 100x return scale back to decimal.
            forecasts[(date, horizon)] = np.sqrt(
                total_variance / 10000.0
            )

    print(
        f"GARCH fitted: {symbol} | "
        f"omega={omega:.6g}, alpha={alpha:.4f}, beta={beta:.4f}"
    )

    return forecasts


# ============================================================
# ML MODELS
# ============================================================

def build_rf():
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )


def build_xgb():
    return XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )


# ============================================================
# EVALUATION
# ============================================================

def main():
    full, train, val, test = load_data()

    splits = {
        "validation": val,
        "test": test,
    }

    results = []
    forecasts_output = []

    for symbol in SYMBOLS:
        print(f"\n{'=' * 70}\n{symbol}\n{'=' * 70}")

        train_symbol = train[train["symbol"] == symbol].copy()

        # Fit GARCH parameters using training returns only.
        garch_prediction = garch_forecasts(full, train, symbol)

        for horizon in HORIZONS:
            target = f"future_realized_vol_{horizon}d"

            train_h = train_symbol.dropna(
                subset=FEATURES + [target]
            )

            X_train = train_h[FEATURES]
            y_train = train_h[target]

            rf = build_rf()
            xgb = build_xgb()

            rf.fit(X_train, y_train)
            xgb.fit(X_train, y_train)

            for split_name, split_df in splits.items():
                split_symbol = split_df[
                    split_df["symbol"] == symbol
                ].dropna(subset=FEATURES + [target]).copy()

                if split_symbol.empty:
                    continue

                X = split_symbol[FEATURES]
                actual = split_symbol[target].to_numpy()

                rf_pred = np.maximum(rf.predict(X), 0.0)
                xgb_pred = np.maximum(xgb.predict(X), 0.0)

                baseline_col = f"baseline_forecast_{horizon}d"
                baseline = full[
                    ["trade_date", "symbol", baseline_col]
                ]

                eval_df = split_symbol[
                    ["trade_date", "symbol", target]
                ].merge(
                    baseline,
                    on=["trade_date", "symbol"],
                    how="left",
                    validate="one_to_one",
                )

                baseline_pred = eval_df[baseline_col].to_numpy()

                garch_pred = np.array([
                    garch_prediction.get((date, horizon), np.nan)
                    for date in split_symbol["trade_date"]
                ])

                model_predictions = {
                    "Historical baseline": baseline_pred,
                    "GARCH(1,1)": garch_pred,
                    "Random Forest": rf_pred,
                    "XGBoost": xgb_pred,
                }

                for model_name, prediction in model_predictions.items():
                    valid_mask = (
                        np.isfinite(actual)
                        & np.isfinite(prediction)
                    )

                    if not valid_mask.any():
                        continue

                    actual_valid = actual[valid_mask]
                    prediction_valid = prediction[valid_mask]

                    score = metrics(actual_valid, prediction_valid)

                    results.append({
                        "split": split_name,
                        "symbol": symbol,
                        "horizon_days": horizon,
                        "model": model_name,
                        **score,
                    })

                    valid_rows = split_symbol.loc[valid_mask, [
                        "trade_date", "symbol"
                    ]].copy()

                    valid_rows["split"] = split_name
                    valid_rows["horizon_days"] = horizon
                    valid_rows["model"] = model_name
                    valid_rows["actual"] = actual_valid
                    valid_rows["forecast"] = prediction_valid
                    valid_rows["absolute_error"] = np.abs(
                        actual_valid - prediction_valid
                    )

                    forecasts_output.append(valid_rows)

                print(
                    f"{split_name:10s} | {horizon:2d}d | "
                    f"RF MAE={metrics(actual, rf_pred)['MAE']:.6f} | "
                    f"XGB MAE={metrics(actual, xgb_pred)['MAE']:.6f}"
                )

    results_df = pd.DataFrame(results)
    forecasts_df = pd.concat(forecasts_output, ignore_index=True)

    metrics_path = OUTPUT_DIR / "model_metrics.csv"
    forecasts_path = OUTPUT_DIR / "model_forecasts.csv"

    results_df.to_csv(metrics_path, index=False)
    forecasts_df.to_csv(forecasts_path, index=False)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.sort_values(
            ["split", "symbol", "horizon_days", "MAE"]
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(f"\nMetrics saved: {metrics_path}")
    print(f"Forecasts saved: {forecasts_path}")
    print("\nMODEL EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
