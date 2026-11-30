"""Operating-regime normalisation.

FD002 and FD004 are flown at six altitude / Mach / throttle conditions. The raw sensors jump
between those conditions far more than they drift with wear, so every sensor is standardised
against the statistics of its own operating regime. Regimes are found by clustering the three
operational settings, which form tight, well separated clusters in this dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from rulstream.config import SENSOR_COLS, SETTING_COLS


@dataclass
class RegimeNormalizer:
    n_regimes: int | None = None  # None: detect from the spread of the settings
    min_unique: int = 3  # a sensor with this few distinct values in a regime carries no signal
    seed: int = 0
    sensors_: list[str] = field(default_factory=list)
    centers_: np.ndarray | None = None
    mean_: np.ndarray | None = None  # (n_regimes, n_sensors)
    std_: np.ndarray | None = None

    def _detect_regimes(self, settings: np.ndarray) -> int:
        # Single-condition subsets vary only by sensor noise in setting_1 (|x| < 0.01).
        return 6 if np.ptp(settings[:, 0]) > 1.0 else 1

    def fit(self, df: pd.DataFrame) -> RegimeNormalizer:
        settings = df[SETTING_COLS].to_numpy(float)
        k = self.n_regimes or self._detect_regimes(settings)
        if k == 1:
            self.centers_ = settings.mean(axis=0, keepdims=True)
        else:
            km = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(settings)
            # Sort centres so regime ids are stable across runs and machines.
            order = np.lexsort(km.cluster_centers_.T[::-1])
            self.centers_ = km.cluster_centers_[order]
        regime = self.assign(df)

        keep = []
        for s in SENSOR_COLS:
            col = df[s].to_numpy(float)
            if all(np.unique(col[regime == r]).size >= self.min_unique for r in range(k)):
                keep.append(s)
        self.sensors_ = keep

        x = df[keep].to_numpy(float)
        self.mean_ = np.vstack([x[regime == r].mean(axis=0) for r in range(k)])
        std = np.vstack([x[regime == r].std(axis=0) for r in range(k)])
        self.std_ = np.where(std > 1e-12, std, 1.0)
        return self

    @property
    def n_regimes_(self) -> int:
        assert self.centers_ is not None, "fit first"
        return len(self.centers_)

    def assign_array(self, settings: np.ndarray) -> np.ndarray:
        assert self.centers_ is not None, "fit first"
        d = ((settings[:, None, :] - self.centers_[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    def assign(self, df: pd.DataFrame) -> np.ndarray:
        return self.assign_array(df[SETTING_COLS].to_numpy(float))

    def transform_array(self, settings: np.ndarray, sensors: np.ndarray) -> np.ndarray:
        """Normalise raw sensors (already restricted to ``sensors_``, in that order)."""
        assert self.mean_ is not None and self.std_ is not None, "fit first"
        regime = self.assign_array(settings)
        return (sensors - self.mean_[regime]) / self.std_[regime]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ids, labels (if present) and normalised sensors, one row per cycle."""
        z = self.transform_array(
            df[SETTING_COLS].to_numpy(float), df[self.sensors_].to_numpy(float)
        )
        keep = [c for c in ("unit", "cycle", "rul", "rul_true") if c in df.columns]
        out = df[keep].reset_index(drop=True).copy()
        out[self.sensors_] = z
        out["regime"] = self.assign(df)
        return out
