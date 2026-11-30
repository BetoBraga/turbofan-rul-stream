from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Prediction:
    """Point RUL plus an 80% interval (10th to 90th percentile), all in cycles."""

    rul: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    # Probability that the engine fails within ``horizon`` cycles, when the model can say.
    p_fail: np.ndarray | None = None


class RULModel(Protocol):
    name: str

    def fit(
        self,
        X: np.ndarray,
        cycles: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        cycles_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> RULModel: ...

    def predict(self, X: np.ndarray, cycles: np.ndarray) -> Prediction: ...
