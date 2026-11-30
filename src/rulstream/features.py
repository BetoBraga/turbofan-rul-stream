"""Causal window features.

Every prediction for cycle *t* is computed only from the ``WINDOW`` most recent cycles of that
engine (``t - WINDOW + 1 .. t``). The same function, :func:`window_features`, is applied to
batch windows built by :func:`build_windows` and to the bounded buffer kept by the streaming
scorer, so training and serving share one code path by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from rulstream.config import WINDOW

STATS = ("last", "mean", "std", "slope")


def build_windows(
    df: pd.DataFrame, sensors: list[str], window: int = WINDOW
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, cycles)`` of shape ``(n_rows, window, n_sensors)`` and ``(n_rows, window)``.

    Row *i* of the output is the window that ends at row *i* of ``df``. Windows that start
    before the first cycle of an engine are padded with NaN, so no engine sees another's data.
    ``df`` must be sorted by unit then cycle.
    """
    xs, cs = [], []
    for _, g in df.groupby("unit", sort=False):
        x = g[sensors].to_numpy(float)
        c = g["cycle"].to_numpy(float)
        xp = np.vstack([np.full((window - 1, x.shape[1]), np.nan), x])
        cp = np.concatenate([np.full(window - 1, np.nan), c])
        xs.append(sliding_window_view(xp, window, axis=0).transpose(0, 2, 1))
        cs.append(sliding_window_view(cp, window))
    return np.concatenate(xs), np.concatenate(cs)


def window_features(X: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """Summarise each window into last value, mean, std and least-squares slope per sensor.

    ``X`` is ``(n, window, n_sensors)`` with NaN rows marking padding; ``cycles`` is
    ``(n, window)``. The engine's age (current cycle) is appended as the last column.
    """
    valid = ~np.isnan(cycles)  # (n, w)
    count = valid.sum(axis=1, keepdims=True).astype(float)  # (n, 1)
    t = np.where(valid, cycles, 0.0)
    x = np.where(valid[..., None], X, 0.0)

    mean = x.sum(axis=1) / count
    t_mean = t.sum(axis=1, keepdims=True) / count
    dt = np.where(valid, t - t_mean, 0.0)
    dx = np.where(valid[..., None], x - mean[:, None, :], 0.0)
    var = (dx**2).sum(axis=1) / count
    t_var = (dt**2).sum(axis=1, keepdims=True)
    cov = (dt[..., None] * dx).sum(axis=1)
    slope = np.divide(cov, t_var, out=np.zeros_like(cov), where=t_var > 0)
    last = X[:, -1, :]
    age = cycles[:, -1:]
    return np.hstack([last, mean, np.sqrt(var), slope, age])


def feature_names(sensors: list[str]) -> list[str]:
    return [f"{s}_{stat}" for stat in STATS for s in sensors] + ["age"]


def fill_padding(X: np.ndarray) -> np.ndarray:
    """Replace leading NaN padding with each window's first real row (for sequence models)."""
    out = X.copy()
    first_valid = (~np.isnan(out[:, :, 0])).argmax(axis=1)
    idx = np.arange(out.shape[1])[None, :]
    take = np.maximum(idx, first_valid[:, None])
    return np.take_along_axis(out, take[..., None], axis=1)
