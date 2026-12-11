import numpy as np
import pytest

from optionlab.volatility.garch import fit_gjr_garch, forecast_gjr_garch_annualized
from optionlab.volatility.qlike_xgb import (
    QLIKEXGBVolatilityRegressor,
    qlike_logvar_objective,
)


def test_qlike_objective_gradient_matches_finite_difference() -> None:
    y_var = np.array([0.0225, 0.04, 0.01])
    z = np.log(np.array([0.02, 0.03, 0.015]))
    grad, hess = qlike_logvar_objective(y_var, z)

    eps = 1e-6
    loss_plus = y_var * np.exp(-(z + eps)) + (z + eps) - np.log(y_var) - 1.0
    loss_minus = y_var * np.exp(-(z - eps)) + (z - eps) - np.log(y_var) - 1.0
    grad_num = (loss_plus - loss_minus) / (2.0 * eps)

    assert np.allclose(grad, grad_num, atol=1e-7)
    assert np.all(hess > 0.0)


def test_qlike_xgb_predicts_positive_reasonable_volatility() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(150, 5))
    y = np.clip(0.14 + 0.03 * X[:, 0] + rng.normal(0, 0.01, size=150), 0.05, 0.40)

    model = QLIKEXGBVolatilityRegressor(n_estimators=40, random_state=42)
    model.fit(X[:120], y[:120])
    preds = model.predict(X[120:])

    assert preds.shape == (30,)
    assert np.all(np.isfinite(preds))
    assert np.all(preds > 0.0)
    assert float(np.mean(np.abs(preds - y[120:]))) < 0.03


def test_gjr_garch_fits_and_forecasts_higher_vol_after_negative_shock() -> None:
    rng = np.random.default_rng(123)
    returns = rng.normal(0.0, 0.01, size=200)
    # Inject a few asymmetric negative shocks so gamma > 0
    returns[50] = -0.04
    returns[100] = -0.05
    returns[150] = -0.035

    fit = fit_gjr_garch(returns)
    assert 0.0 <= fit.persistence < 1.0
    assert fit.nu > 2.0

    vol_calm = forecast_gjr_garch_annualized(fit, horizon_days=5, extra_returns=np.array([0.002]))
    vol_shock = forecast_gjr_garch_annualized(fit, horizon_days=5, extra_returns=np.array([-0.04]))

    assert vol_calm > 0.0
    assert vol_shock > vol_calm