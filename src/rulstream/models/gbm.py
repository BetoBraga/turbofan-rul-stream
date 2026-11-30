"""Gradient boosted trees on window summary features, with quantile models for the interval."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from rulstream.config import RUL_CAP
from rulstream.features import window_features
from rulstream.models.base import Prediction


def _hgb(loss: str, seed: int, **kw: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss=loss,
        learning_rate=0.05,
        max_iter=600,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
        **kw,
    )


@dataclass
class GradientBoostingRUL:
    name: str = "gbm"
    cap: int = RUL_CAP
    seed: int = 0
    models_: dict[str, HistGradientBoostingRegressor] = field(default_factory=dict)

    def fit(self, X, cycles, y, X_val=None, cycles_val=None, y_val=None) -> GradientBoostingRUL:
        F = window_features(X, cycles)
        self.models_ = {
            "point": _hgb("squared_error", self.seed).fit(F, y),
            "lower": _hgb("quantile", self.seed, quantile=0.1).fit(F, y),
            "upper": _hgb("quantile", self.seed, quantile=0.9).fit(F, y),
        }
        return self

    def predict(self, X: np.ndarray, cycles: np.ndarray) -> Prediction:
        F = window_features(X, cycles)
        p = {k: np.clip(m.predict(F), 0, self.cap) for k, m in self.models_.items()}
        lower = np.minimum(p["lower"], p["point"])
        upper = np.maximum(p["upper"], p["point"])
        return Prediction(rul=p["point"], lower=lower, upper=upper)
