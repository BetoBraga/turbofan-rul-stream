"""Split conformal calibration of prediction intervals (conformalised quantile regression).

Quantile trees, MC dropout and a misspecified Weibull all produce intervals whose nominal 80%
is not what they deliver. CQR (Romano, Patterson & Candès, 2019) fixes that with one number
per model: on engines the model never saw, take the conformity score

    E_i = max(lower_i - y_i, y_i - upper_i)

and widen (or shrink, if negative) every interval by its finite-sample (1 - α) quantile.
If calibration and test engines are exchangeable this gives marginal coverage of at
least 1 - α; see :func:`cuts_per_engine` for why it is approximate here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rulstream.config import RUL_CAP
from rulstream.models.base import Prediction


@dataclass
class ConformalCalibrator:
    alpha: float = 0.2
    cap: int = RUL_CAP
    q_: float = 0.0
    n_: int = 0

    def fit(self, pred: Prediction, y: np.ndarray) -> ConformalCalibrator:
        y = np.asarray(y, float)
        scores = np.maximum(pred.lower - y, y - pred.upper)
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q_ = float(np.quantile(scores, level, method="higher"))
        self.n_ = n
        return self

    def apply(self, pred: Prediction) -> Prediction:
        lo = np.clip(pred.lower - self.q_, 0, self.cap)
        hi = np.clip(pred.upper + self.q_, 0, self.cap)
        return Prediction(
            rul=pred.rul,
            lower=np.minimum(lo, pred.rul),
            upper=np.maximum(hi, pred.rul),
            p_fail=pred.p_fail,
        )


def cuts_per_engine(units: np.ndarray, per_engine: int = 5, seed: int = 0) -> np.ndarray:
    """Pick a few random rows per engine, mimicking the random truncation of the test set.

    Rows of the same engine are strongly dependent; calibrating on all of them would let a few
    long-lived engines dominate the quantile. A fixed number of draws per engine weights every
    engine equally; the draws within an engine are still dependent, so coverage is approximate.
    """
    rng = np.random.default_rng(seed)
    idx = []
    for u in np.unique(units):
        rows = np.flatnonzero(units == u)
        idx.extend(rng.choice(rows, size=min(per_engine, len(rows)), replace=False).tolist())
    return np.sort(np.asarray(idx))
