"""Prognostics metrics."""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """PHM08 challenge score. Late predictions (d > 0) cost more than early ones.

    s = sum(exp(-d/13) - 1) for d < 0 and sum(exp(d/10) - 1) for d >= 0, with d = pred - true.
    Predicting a failure too late is the dangerous error in maintenance, hence the asymmetry.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of truths inside the prediction interval (PICP)."""
    y = np.asarray(y_true)
    return float(np.mean((y >= lower) & (y <= upper)))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> dict[str, float]:
    out = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
    }
    if lower is not None and upper is not None:
        out["coverage_80"] = coverage(y_true, lower, upper)
        out["interval_width"] = mean_width(lower, upper)
    return out
