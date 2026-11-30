"""Weibull accelerated failure time model, written from the likelihood up.

Time to failure from the current cycle, ``T = RUL + 1``, is modelled as

    log T = x·β + σ·ε,   ε ~ standard minimum Gumbel   ⇔   T ~ Weibull(k = 1/σ, λ = exp(x·β))

The piecewise-linear label used by the point models is expressed here as *right censoring*:
a snapshot taken more than ``cap`` cycles before failure only tells the model that the engine
survives at least ``cap`` more cycles. That is the honest statement of what a healthy engine
reveals, and it lets the model output a full distribution: a median, an interval and the
probability of failing within a maintenance horizon.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from rulstream.config import RUL_CAP
from rulstream.features import window_features
from rulstream.models.base import Prediction


@dataclass
class WeibullAFT:
    """Plain Weibull AFT regression with L2 penalty on the slopes. Supports right censoring."""

    l2: float = 1e-3
    coef_: np.ndarray | None = None  # intercept first
    log_shape_: float = 0.0
    converged_: bool = False

    def _unpack(self, theta: np.ndarray) -> tuple[np.ndarray, float]:
        return theta[:-1], float(theta[-1])

    def _nll(self, theta: np.ndarray, Z: np.ndarray, t: np.ndarray, event: np.ndarray):
        beta, log_k = self._unpack(theta)
        k = np.exp(log_k)
        eta = Z @ beta  # log scale
        u = np.log(t) - eta  # log(t / λ)
        # (t/λ)^k, the cumulative hazard; clipped so wild line-search steps cannot overflow
        h = np.exp(np.minimum(k * u, 50.0))
        n = len(t)
        ll = np.sum(event * (log_k + (k - 1.0) * u - eta) - h)
        reg = 0.5 * self.l2 * n * np.sum(beta[1:] ** 2)
        # Gradient of the negative log likelihood.
        # ∂ll/∂η = event·(-(k-1) - 1) + h·k, since ∂u/∂η = -1
        d_eta = event * k - k * h
        g_beta = Z.T @ d_eta
        g_beta[1:] += self.l2 * n * beta[1:]
        g_logk = -np.sum(event * (1.0 + k * u) - h * k * u)
        return (-ll + reg) / n, np.append(g_beta, g_logk) / n

    def fit(self, Z: np.ndarray, t: np.ndarray, event: np.ndarray) -> WeibullAFT:
        Z1 = np.hstack([np.ones((len(Z), 1)), Z])
        theta0 = np.zeros(Z1.shape[1] + 1)
        theta0[0] = np.log(np.mean(t))
        res = minimize(
            self._nll,
            theta0,
            args=(Z1, np.asarray(t, float), np.asarray(event, float)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 2000},
        )
        self.coef_, self.log_shape_ = self._unpack(res.x)
        self.converged_ = bool(res.success)
        return self

    @property
    def shape_(self) -> float:
        return float(np.exp(self.log_shape_))

    def scale(self, Z: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None, "fit first"
        return np.exp(self.coef_[0] + Z @ self.coef_[1:])

    def quantile(self, Z: np.ndarray, q: float) -> np.ndarray:
        return self.scale(Z) * (-np.log1p(-q)) ** (1.0 / self.shape_)

    def cdf(self, Z: np.ndarray, t: float | np.ndarray) -> np.ndarray:
        return 1.0 - np.exp(-((np.asarray(t, float) / self.scale(Z)) ** self.shape_))


@dataclass
class WeibullRUL:
    """RUL model wrapper: standardised window features -> Weibull AFT."""

    name: str = "weibull_aft"
    cap: int = RUL_CAP
    horizon: int = 20  # maintenance planning horizon for ``p_fail``, in cycles
    l2: float = 1e-3
    aft_: WeibullAFT = field(default_factory=WeibullAFT)
    mu_: np.ndarray | None = None
    sd_: np.ndarray | None = None

    def _z(self, X: np.ndarray, cycles: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.sd_ is not None, "fit first"
        return (window_features(X, cycles) - self.mu_) / self.sd_

    def fit(self, X, cycles, y, X_val=None, cycles_val=None, y_val=None) -> WeibullRUL:
        """``y`` is the *uncapped* RUL; anything at or beyond ``cap`` becomes censored."""
        F = window_features(X, cycles)
        self.mu_ = F.mean(axis=0)
        sd = F.std(axis=0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        y = np.asarray(y, float)
        event = (y < self.cap).astype(float)
        t = np.minimum(y, self.cap) + 1.0
        self.aft_ = WeibullAFT(l2=self.l2).fit((F - self.mu_) / self.sd_, t, event)
        return self

    def predict(self, X: np.ndarray, cycles: np.ndarray) -> Prediction:
        Z = self._z(X, cycles)
        med = self.aft_.quantile(Z, 0.5) - 1.0
        lo = self.aft_.quantile(Z, 0.1) - 1.0
        hi = self.aft_.quantile(Z, 0.9) - 1.0
        p_fail = self.aft_.cdf(Z, self.horizon + 1.0)
        clip = lambda a: np.clip(a, 0, self.cap)  # noqa: E731
        return Prediction(rul=clip(med), lower=clip(lo), upper=clip(hi), p_fail=p_fail)
