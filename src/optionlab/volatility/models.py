"""Purged expanding-window walk-forward volatility forecasting models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from optionlab.volatility.features import ALL_FEATURE_COLUMNS
from optionlab.volatility.garch import fit_gjr_garch, forecast_gjr_garch_annualized
from optionlab.volatility.qlike_xgb import QLIKEXGBVolatilityRegressor


HAR_IV_FEATURES = [
    "abs_return_1d",
    "rv_5d",
    "rv_20d",
    "downside_rv_20d",
    "atm_iv",
    "iv_skew",
    "iv_term_slope",
    "iv_rv20_ratio",
]


@dataclass(frozen=True)
class ModelMetrics:
    """Out-of-sample accuracy and VRP signal metrics for one volatility model."""

    model: str
    underlying: str
    horizon_days: int
    observations: int
    mae: float
    rmse: float
    qlike: float
    r2: float
    mean_bias: float
    vrp_hit_rate: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def calculate_qlike_loss(
    actual_vol: np.ndarray,
    forecast_vol: np.ndarray,
    *,
    eps: float = 1e-6,
) -> float:
    """Calculate QLIKE variance loss (0.0 is perfect; asymmetric spike penalty)."""
    a_var = np.maximum(np.asarray(actual_vol, dtype=float), eps) ** 2
    f_var = np.maximum(np.asarray(forecast_vol, dtype=float), eps) ** 2
    ratio = a_var / f_var
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def evaluate_forecast_series(
    actual: np.ndarray,
    forecast: np.ndarray,
    atm_iv: np.ndarray,
    *,
    model_name: str,
    underlying: str,
    horizon_days: int,
) -> ModelMetrics:
    """Compute MAE, RMSE, QLIKE, R2, bias, and VRP directional hit rate."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    iv = np.asarray(atm_iv, dtype=float)

    if len(a) == 0:
        raise ValueError("Cannot evaluate empty forecast series.")

    err = f - a
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    qlike = calculate_qlike_loss(a, f)

    ss_res = float(np.sum((a - f) ** 2))
    ss_tot = float(np.sum((a - np.mean(a)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else np.nan
    mean_bias = float(np.mean(err))

    pred_above_iv = f > iv
    actual_above_iv = a > iv
    vrp_hit_rate = float(np.mean(pred_above_iv == actual_above_iv))

    return ModelMetrics(
        model=model_name,
        underlying=underlying.upper(),
        horizon_days=horizon_days,
        observations=int(len(a)),
        mae=mae,
        rmse=rmse,
        qlike=qlike,
        r2=float(r2),
        mean_bias=mean_bias,
        vrp_hit_rate=vrp_hit_rate,
    )


def _make_model_factories(
    random_state: int = 42,
) -> dict[str, tuple[list[str], Callable[[], object]]]:
    """Return (feature_columns, estimator_factory) for each tabular model."""
    return {
        "HAR-RV-IV (Ridge)": (
            HAR_IV_FEATURES,
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=10.0)),
                ]
            ),
        ),
        "Random Forest": (
            ALL_FEATURE_COLUMNS,
            lambda: RandomForestRegressor(
                n_estimators=200,
                max_depth=5,
                min_samples_leaf=8,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "HistGradientBoosting": (
            ALL_FEATURE_COLUMNS,
            lambda: HistGradientBoostingRegressor(
                max_iter=150,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=random_state,
            ),
        ),
        "XGBoost (QLIKE)": (
            ALL_FEATURE_COLUMNS,
            lambda: QLIKEXGBVolatilityRegressor(random_state=random_state),
        ),
    }


def run_walk_forward_volatility_suite(
    dataset: pd.DataFrame,
    underlying: str,
    *,
    horizon_days: int = 5,
    min_train_rows: int = 120,
    step_size: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run purged expanding-window walk-forward evaluation for all models."""
    if horizon_days < 1 or step_size < 1:
        raise ValueError("horizon_days and step_size must be at least 1.")

    target_col = f"target_rv_{horizon_days}d"
    required = ["trade_date", "underlying", *ALL_FEATURE_COLUMNS, target_col]
    missing = set(required) - set(dataset.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    sym = underlying.upper()
    df = dataset[dataset["underlying"].astype(str).str.upper().eq(sym)].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df.dropna(subset=required).sort_values("trade_date").reset_index(drop=True)

    start_idx = min_train_rows + horizon_days
    if len(df) <= start_idx + 10:
        raise ValueError(
            f"Not enough complete rows for {sym}: {len(df)} (need > {start_idx + 10})."
        )

    factories = _make_model_factories(random_state=random_state)
    returns_all = df["return_1d"].to_numpy(dtype=float)

    oos = pd.DataFrame(
        {
            "trade_date": df["trade_date"].iloc[start_idx:].to_numpy(),
            "underlying": sym,
            "horizon_days": horizon_days,
            "actual_rv": df[target_col].iloc[start_idx:].to_numpy(dtype=float),
            "ATM IV (Market)": df["atm_iv"].iloc[start_idx:].to_numpy(dtype=float),
            "EWMA (0.94)": df["ewma_vol_94"].iloc[start_idx:].to_numpy(dtype=float),
            "GJR-GARCH(1,1)-t": np.nan,
        }
    )

    for model_name in factories:
        oos[model_name] = np.nan

    garch_col_idx = oos.columns.get_loc("GJR-GARCH(1,1)-t")

    for block_start in range(start_idx, len(df), step_size):
        block_end = min(block_start + step_size, len(df))
        train_end_exclusive = block_start - horizon_days + 1
        train_slice = df.iloc[:train_end_exclusive]
        test_slice = df.iloc[block_start:block_end]

        y_train = train_slice[target_col].to_numpy(dtype=float)
        oos_pos_start = block_start - start_idx
        oos_pos_end = block_end - start_idx

        for model_name, (feat_cols, factory) in factories.items():
            estimator = factory()
            estimator.fit(train_slice[feat_cols], y_train)
            preds = np.clip(estimator.predict(test_slice[feat_cols]), 1e-4, None)
            oos.iloc[oos_pos_start:oos_pos_end, oos.columns.get_loc(model_name)] = preds

        # Fit GJR-GARCH(1,1)-t once per block on returns strictly <= block_start - horizon_days,
        # then step the variance filter forward through each forecast date without lookahead.
        garch_fit = fit_gjr_garch(returns_all[:train_end_exclusive])
        for idx in range(block_start, block_end):
            extras = returns_all[train_end_exclusive : idx + 1]
            pred_vol = forecast_gjr_garch_annualized(
                garch_fit,
                horizon_days=horizon_days,
                extra_returns=extras,
            )
            oos.iloc[idx - start_idx, garch_col_idx] = max(pred_vol, 1e-4)

    oos["Ensemble (HAR+HGB)"] = (
        0.5 * oos["HAR-RV-IV (Ridge)"] + 0.5 * oos["HistGradientBoosting"]
    )
    oos["Ensemble (HAR+GARCH+XGB)"] = (
        0.40 * oos["HAR-RV-IV (Ridge)"]
        + 0.20 * oos["GJR-GARCH(1,1)-t"]
        + 0.40 * oos["XGBoost (QLIKE)"]
    )

    model_order = [
        "ATM IV (Market)",
        "EWMA (0.94)",
        "GJR-GARCH(1,1)-t",
        "HAR-RV-IV (Ridge)",
        "Random Forest",
        "HistGradientBoosting",
        "XGBoost (QLIKE)",
        "Ensemble (HAR+HGB)",
        "Ensemble (HAR+GARCH+XGB)",
    ]

    summary_rows = [
        evaluate_forecast_series(
            actual=oos["actual_rv"].to_numpy(),
            forecast=oos[m].to_numpy(),
            atm_iv=oos["ATM IV (Market)"].to_numpy(),
            model_name=m,
            underlying=sym,
            horizon_days=horizon_days,
        ).to_dict()
        for m in model_order
    ]

    summary = pd.DataFrame(summary_rows).sort_values("qlike").reset_index(drop=True)
    return oos, summary