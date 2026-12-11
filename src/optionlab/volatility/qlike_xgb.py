"""XGBoost volatility forecaster trained directly on QLIKE variance loss."""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


def qlike_logvar_objective(
    y_true_var: np.ndarray,
    y_pred_logvar: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact QLIKE gradient and Hessian in log-variance space z = ln(sigma^2).

    Loss:     L(z) = y * exp(-z) + z - ln(y) - 1
    Gradient: dL/dz = 1 - y * exp(-z)
    Hessian:  d2L/dz2 = y * exp(-z) > 0
    """
    z = np.clip(np.asarray(y_pred_logvar, dtype=float), -12.0, 4.0)
    y = np.maximum(np.asarray(y_true_var, dtype=float), 1e-8)
    ratio = y * np.exp(-z)
    grad = 1.0 - ratio
    hess = np.maximum(ratio, 1e-6)
    return grad, hess


class QLIKEXGBVolatilityRegressor:
    """Wrapper around XGBRegressor optimizing QLIKE loss in log-variance space."""

    def __init__(
        self,
        *,
        n_estimators: int = 160,
        max_depth: int = 3,
        learning_rate: float = 0.04,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: float = 5.0,
        reg_lambda: float = 2.0,
        reg_alpha: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            random_state=random_state,
            n_jobs=-1,
        )
        self._model: XGBRegressor | None = None

    def fit(self, X: pd.DataFrame | np.ndarray, y_vol: np.ndarray) -> QLIKEXGBVolatilityRegressor:
        y_arr = np.maximum(np.asarray(y_vol, dtype=float), 1e-4)
        y_var = y_arr**2
        init_logvar = float(np.log(np.mean(y_var)))

        self._model = XGBRegressor(
            objective=qlike_logvar_objective,
            base_score=init_logvar,
            **self.params,
        )
        self._model.fit(X, y_var)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        pred_logvar = np.clip(self._model.predict(X), -12.0, 4.0)
        return np.sqrt(np.exp(pred_logvar))