"""Multivariate statistical process control for engine health.

Each engine is its own reference. Engines leave the factory with different initial wear and
manufacturing variation, which in C-MAPSS is larger than early degradation, so comparing an
engine against the fleet raises alarms on engines that are merely different. Instead:

1. the engine's **baseline** is the mean of its first ``baseline_cycles`` regime-normalised
   cycles;
2. the monitored vector is the mean of its last ``smooth`` cycles minus that baseline;
3. a PCA model of that deviation is fitted on the early, healthy life of the training fleet,
   and each cycle is summarised by two classic statistics:

   * Hotelling's T², distance inside the principal subspace (the engine moves in a known
     direction, such as a uniform efficiency loss, but too far);
   * SPE / Q, the squared reconstruction error (the sensors break their usual correlation
     structure, a new fault signature).

Control limits are set on the healthy reference at a fixed per-cycle false-alarm rate, and an
alarm is only latched after ``persistence`` consecutive excursions (a run rule), which keeps
false alarms rare at the cost of a few cycles of delay.

Everything the streaming scorer needs per engine is O(1): a running baseline sum, plus the
last ``smooth`` cycles that it already keeps in its window buffer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rulstream.config import HEALTHY_CYCLES


@dataclass
class HealthMonitor:
    sensors: list[str]
    baseline_cycles: int = HEALTHY_CYCLES
    reference_cycles: int = 50  # healthy reference: ages baseline+1 .. baseline+reference
    smooth: int = 10
    variance: float = 0.95
    false_alarm: float = 0.001  # per-cycle exceedance rate on the healthy reference
    persistence: int = 5
    mean_: np.ndarray | None = None
    components_: np.ndarray | None = None  # (k, d)
    eigvals_: np.ndarray | None = None
    t2_limit_: float = np.inf
    spe_limit_: float = np.inf

    # ---------------------------------------------------------------- batch helpers
    def deviations(self, df: pd.DataFrame) -> np.ndarray:
        """Causal deviation vector per row; NaN until the baseline is complete.

        ``df`` holds regime-normalised sensors sorted by unit and cycle.
        """
        g = df.groupby("unit", sort=False)[self.sensors]
        b = self.baseline_cycles
        baseline = g.transform(lambda x: x.iloc[:b].mean() if len(x) >= b else x.iloc[:0].mean())
        recent = g.transform(lambda x: x.rolling(self.smooth, min_periods=self.smooth).mean())
        dev = np.array((recent - baseline).to_numpy(float), copy=True)
        rank = df.groupby("unit", sort=False).cumcount().to_numpy() + 1
        dev[rank <= b] = np.nan
        return dev

    def fit(self, df: pd.DataFrame) -> HealthMonitor:
        dev = self.deviations(df)
        rank = df.groupby("unit", sort=False).cumcount().to_numpy() + 1
        ref = dev[
            (rank > self.baseline_cycles) & (rank <= self.baseline_cycles + self.reference_cycles)
        ]
        ref = ref[~np.isnan(ref).any(axis=1)]
        if len(ref) < 10:
            raise ValueError("not enough healthy cycles to fit the monitor")
        self.mean_ = ref.mean(axis=0)
        w, vecs = np.linalg.eigh(np.cov(ref - self.mean_, rowvar=False))
        order = np.argsort(w)[::-1]
        w, vecs = w[order], vecs[:, order]
        k = int(np.searchsorted(np.cumsum(w) / w.sum(), self.variance) + 1)
        self.components_ = vecs[:, :k].T
        self.eigvals_ = w[:k]
        t2, spe = self.statistics(ref)
        self.t2_limit_ = float(np.quantile(t2, 1 - self.false_alarm))
        self.spe_limit_ = float(np.quantile(spe, 1 - self.false_alarm))
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-row T², SPE, exceedance and latched alarm, computed causally."""
        dev = self.deviations(df)
        available = ~np.isnan(dev).any(axis=1)
        t2, spe = self.statistics(np.nan_to_num(dev))
        t2[~available], spe[~available] = np.nan, np.nan
        exceed = available & ((t2 > self.t2_limit_) | (spe > self.spe_limit_))
        alarm = run_rule(exceed, df["unit"].to_numpy(), self.persistence)
        return pd.DataFrame(
            {"t2": t2, "spe": spe, "available": available, "exceed": exceed, "alarm": alarm}
        )

    # ---------------------------------------------------------------- shared core
    def statistics(self, dev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.mean_ is not None and self.components_ is not None and self.eigvals_ is not None
        D = np.atleast_2d(dev) - self.mean_
        scores = D @ self.components_.T
        t2 = np.sum(scores**2 / self.eigvals_, axis=1)
        spe = np.sum((D - scores @ self.components_) ** 2, axis=1)
        return t2, spe

    def exceeds(self, t2: float, spe: float) -> bool:
        return bool(t2 > self.t2_limit_ or spe > self.spe_limit_)

    @property
    def n_components_(self) -> int:
        assert self.components_ is not None
        return len(self.components_)


def run_rule(exceed: np.ndarray, units: np.ndarray, persistence: int) -> np.ndarray:
    """Latch an alarm once ``persistence`` consecutive exceedances occur, per engine."""
    out = np.zeros(len(exceed), dtype=bool)
    run, prev, alarmed = 0, None, False
    for i, (e, u) in enumerate(zip(exceed, units, strict=True)):
        if u != prev:
            run, alarmed, prev = 0, False, u
        run = run + 1 if e else 0
        alarmed = alarmed or run >= persistence
        out[i] = alarmed
    return out


def detection_report(
    alarm: np.ndarray, units: np.ndarray, rul_true: np.ndarray, early: int = 150
) -> dict[str, float]:
    """How much warning the alarm gives on engines whose failure time is known.

    ``early`` marks alarms raised with more than that many cycles left. Degradation is rarely
    observable that far out in C-MAPSS, so those are counted as false alarms.
    """
    first_rul = []
    for u in pd.unique(units):
        m = units == u
        a = alarm[m]
        first_rul.append(rul_true[m][a.argmax()] if a.any() else np.nan)
    first = np.asarray(first_rul, float)
    detected = ~np.isnan(first)
    any_detected = bool(detected.any())
    return {
        "engines": float(len(first)),
        "detected": float(detected.mean()),
        "median_rul_at_alarm": float(np.nanmedian(first)) if any_detected else float("nan"),
        "p10_rul_at_alarm": float(np.nanpercentile(first, 10)) if any_detected else float("nan"),
        "early_alarm_rate": float(np.mean(first[detected] > early)) if any_detected else 0.0,
    }
