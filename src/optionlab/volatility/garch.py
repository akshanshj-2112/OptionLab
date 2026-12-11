"""From-scratch GJR-GARCH(1,1) with Student-t innovations via MLE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


TRADING_DAYS_PER_YEAR = 252.0


@dataclass(frozen=True)
class GJRGARCHFit:
    """Fitted GJR-GARCH(1,1) Student-t parameters (in percentage-return scale)."""

    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    last_variance_pct: float
    last_return_pct: float
    converged: bool

    @property
    def persistence(self) -> float:
        return self.alpha + 0.5 * self.gamma + self.beta


def _filter_variance(
    returns_pct: np.ndarray,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
) -> np.ndarray:
    """Run the GJR-GARCH(1,1) conditional variance recursion."""
    n = len(returns_pct)
    h = np.empty(n, dtype=float)
    var0 = float(np.var(returns_pct, ddof=1)) if n > 1 else 1.0
    h[0] = max(var0, 1e-8)

    for t in range(1, n):
        r_prev = returns_pct[t - 1]
        ind = 1.0 if r_prev < 0.0 else 0.0
        val = omega + (alpha + gamma * ind) * (r_prev * r_prev) + beta * h[t - 1]
        h[t] = val if val > 1e-10 else 1e-10

    return h


def _neg_log_likelihood_student_t(
    params: np.ndarray,
    returns_pct: np.ndarray,
) -> float:
    """Negative log-likelihood for zero-mean Student-t GJR-GARCH(1,1)."""
    omega, alpha, gamma, beta, nu = params
    persistence = alpha + 0.5 * gamma + beta

    if (
        omega <= 1e-10
        or alpha < 0.0
        or gamma < 0.0
        or beta < 0.0
        or persistence >= 0.998
        or nu <= 2.05
    ):
        return 1e12

    h = _filter_variance(returns_pct, omega, alpha, gamma, beta)
    const = (
        gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * np.log(np.pi * (nu - 2.0))
    )
    ll = (
        const
        - 0.5 * np.log(h)
        - 0.5 * (nu + 1.0) * np.log1p((returns_pct**2) / ((nu - 2.0) * h))
    )
    nll = -float(np.sum(ll))
    return nll if np.isfinite(nll) else 1e12


def fit_gjr_garch(returns: np.ndarray) -> GJRGARCHFit:
    """Fit GJR-GARCH(1,1) with Student-t tails on decimal daily log returns."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 30:
        raise ValueError(f"Need at least 30 return observations, got {len(r)}.")

    # Scale by 100 for numerical stability in L-BFGS-B.
    r_pct = r * 100.0
    var_pct = max(float(np.var(r_pct, ddof=1)), 1e-4)

    init = np.array([0.05 * var_pct, 0.05, 0.08, 0.85, 8.0], dtype=float)
    bounds = [
        (1e-8, 5.0 * var_pct),
        (0.0, 0.50),
        (0.0, 0.50),
        (0.0, 0.98),
        (2.1, 60.0),
    ]

    result = minimize(
        _neg_log_likelihood_student_t,
        init,
        args=(r_pct,),
        method="L-BFGS-B",
        bounds=bounds,
    )

    omega, alpha, gamma, beta, nu = (float(x) for x in result.x)
    persistence = alpha + 0.5 * gamma + beta
    if persistence >= 0.998 or not np.isfinite(result.fun):
        # Stable EWMA-like fallback if MLE hits the non-stationary boundary.
        omega, alpha, gamma, beta, nu = 0.05 * var_pct, 0.05, 0.04, 0.88, 8.0
        converged = False
    else:
        converged = bool(result.success)

    h = _filter_variance(r_pct, omega, alpha, gamma, beta)
    return GJRGARCHFit(
        omega=omega,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        nu=nu,
        last_variance_pct=float(h[-1]),
        last_return_pct=float(r_pct[-1]),
        converged=converged,
    )


def forecast_gjr_garch_annualized(
    fit: GJRGARCHFit,
    horizon_days: int = 5,
    *,
    extra_returns: np.ndarray | None = None,
) -> float:
    """Forecast h-day annualized volatility from a fitted GJR-GARCH(1,1) model.

    If extra_returns are provided (returns observed after the training cutoff
    up to the forecast date), the variance recursion is updated without
    refitting parameters—preventing lookahead while keeping h_t current.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")

    h_curr = fit.last_variance_pct
    r_prev = fit.last_return_pct

    if extra_returns is not None:
        extras = np.asarray(extra_returns, dtype=float)
        for r_dec in extras:
            if not np.isfinite(r_dec):
                continue
            ind = 1.0 if r_prev < 0.0 else 0.0
            h_curr = max(
                fit.omega + (fit.alpha + fit.gamma * ind) * (r_prev**2) + fit.beta * h_curr,
                1e-10,
            )
            r_prev = float(r_dec) * 100.0

    # 1-step ahead conditional variance h_{T+1}
    ind_last = 1.0 if r_prev < 0.0 else 0.0
    h_next = max(
        fit.omega + (fit.alpha + fit.gamma * ind_last) * (r_prev**2) + fit.beta * h_curr,
        1e-10,
    )

    # Analytical multi-step recursion: E[h_{T+k}] = omega + persistence * E[h_{T+k-1}]
    persistence = fit.persistence
    step_variances = [h_next]
    for _ in range(1, horizon_days):
        step_variances.append(fit.omega + persistence * step_variances[-1])

    mean_daily_var_pct = float(np.mean(step_variances))
    return float(np.sqrt(mean_daily_var_pct * TRADING_DAYS_PER_YEAR) / 100.0)