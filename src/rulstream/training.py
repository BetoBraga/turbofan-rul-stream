"""Train, calibrate and evaluate every model on one C-MAPSS subset, and package the result."""

from __future__ import annotations

import json
import pickle
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rulstream import __version__
from rulstream.anomaly import HealthMonitor, detection_report
from rulstream.config import RUL_CAP, WINDOW
from rulstream.data import Subset, split_units
from rulstream.features import build_windows
from rulstream.metrics import report
from rulstream.models import GradientBoostingRUL, Prediction, WeibullRUL
from rulstream.models.conformal import ConformalCalibrator, cuts_per_engine
from rulstream.preprocessing import RegimeNormalizer

MODEL_NAMES = ("gbm", "weibull_aft", "cnn_gru")


def make_model(name: str, seed: int = 0) -> Any:
    if name == "gbm":
        return GradientBoostingRUL(seed=seed)
    if name == "weibull_aft":
        return WeibullRUL()
    if name == "cnn_gru":
        from rulstream.models.deep import DeepRUL

        return DeepRUL(seed=seed)
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


@dataclass
class ModelBundle:
    """Everything the scorer needs, in one picklable object. Load only bundles you built."""

    subset: str
    normalizer: RegimeNormalizer
    models: dict[str, Any]
    calibrators: dict[str, ConformalCalibrator]
    monitor: HealthMonitor
    window: int = WINDOW
    cap: int = RUL_CAP
    primary: str = "gbm"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def sensors(self) -> list[str]:
        return self.normalizer.sensors_

    def predict(self, name: str, X: np.ndarray, cycles: np.ndarray) -> Prediction:
        raw = self.models[name].predict(X, cycles)
        cal = self.calibrators.get(name)
        return cal.apply(raw) if cal is not None else raw

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> ModelBundle:
        with path.open("rb") as fh:
            bundle = pickle.load(fh)  # trusted, self-built artifact only
        if not isinstance(bundle, ModelBundle):
            raise TypeError(f"{path} is not a ModelBundle")
        return bundle


def _last_rows(df: pd.DataFrame) -> np.ndarray:
    return df.groupby("unit", sort=False).cumcount(ascending=False).to_numpy() == 0


def _round(d: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in d.items()}


def train_and_evaluate(
    subset: Subset,
    models: tuple[str, ...] = MODEL_NAMES,
    *,
    seed: int = 0,
    val_fraction: float = 0.2,
    log: Any = print,
) -> tuple[ModelBundle, dict[str, Any]]:
    """Fit on 80% of the training engines; use the other 20% (run to failure) for early stopping,
    conformal calibration and monitor evaluation; score the official test set once."""
    t_start = time.perf_counter()
    fit_df, val_df = split_units(subset.train, val_fraction=val_fraction, seed=seed)
    norm = RegimeNormalizer(seed=seed).fit(fit_df)
    tr, va, te = (norm.transform(d) for d in (fit_df, val_df, subset.test))
    S = norm.sensors_
    X, c = build_windows(tr, S)
    Xv, cv = build_windows(va, S)
    Xt, ct = build_windows(te, S)
    last = _last_rows(te)
    y_test = te["rul"].to_numpy()[last]
    cut = cuts_per_engine(va["unit"].to_numpy(), seed=seed)
    log(f"[{subset.name}] {norm.n_regimes_} regime(s), {len(S)} sensors, {len(X)} train windows")

    fitted: dict[str, Any] = {}
    calibrators: dict[str, ConformalCalibrator] = {}
    results: dict[str, Any] = {"subset": subset.name, "models": {}}
    for name in models:
        t0 = time.perf_counter()
        model = make_model(name, seed)
        # The survival model wants the uncapped target: it censors at the cap itself.
        target = "rul_true" if name == "weibull_aft" else "rul"
        model.fit(X, c, tr[target].to_numpy(), Xv, cv, va[target].to_numpy())
        fit_s = time.perf_counter() - t0
        cal = ConformalCalibrator(cap=RUL_CAP).fit(
            model.predict(Xv[cut], cv[cut]), va["rul"].to_numpy()[cut]
        )
        t1 = time.perf_counter()
        raw = model.predict(Xt[last], ct[last])
        latency_ms = (time.perf_counter() - t1) / last.sum() * 1e3
        calibrated = cal.apply(raw)
        res = {
            "test": _round(report(y_test, raw.rul, raw.lower, raw.upper)),
            "test_calibrated": _round(
                report(y_test, calibrated.rul, calibrated.lower, calibrated.upper)
            ),
            "conformal_q": round(cal.q_, 3),
            "fit_seconds": round(fit_s, 1),
            "predict_ms_per_engine": round(latency_ms, 3),
        }
        results["models"][name] = res
        fitted[name] = model
        calibrators[name] = cal
        log(f"[{subset.name}] {name}: RMSE {res['test']['rmse']:.2f} in {fit_s:.0f}s")

    monitor = HealthMonitor(sensors=S).fit(tr)
    val_scores = monitor.score(va)
    test_scores = monitor.score(te)
    # Test engines are cut before failure; only those close to it can be expected to alarm.
    near = te["unit"].map(subset.test_rul <= 50).to_numpy()
    results["monitor"] = {
        "components": monitor.n_components_,
        "validation": _round(
            detection_report(
                val_scores["alarm"].to_numpy(), va["unit"].to_numpy(), va["rul_true"].to_numpy()
            )
        ),
        "test_engines_within_50_cycles": _round(
            detection_report(
                test_scores["alarm"].to_numpy()[near],
                te["unit"].to_numpy()[near],
                te["rul_true"].to_numpy()[near],
            )
        ),
    }
    results["meta"] = {
        "rulstream": __version__,
        "python": platform.python_version(),
        "seed": seed,
        "train_engines": int(tr["unit"].nunique()),
        "val_engines": int(va["unit"].nunique()),
        "test_engines": int(te["unit"].nunique()),
        "regimes": norm.n_regimes_,
        "sensors": S,
        "window": WINDOW,
        "rul_cap": RUL_CAP,
        "seconds": round(time.perf_counter() - t_start, 1),
    }
    bundle = ModelBundle(
        subset=subset.name,
        normalizer=norm,
        models=fitted,
        calibrators=calibrators,
        monitor=monitor,
        primary="gbm" if "gbm" in fitted else next(iter(fitted)),
        metadata=results,
    )
    return bundle, results


def write_results(results: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
