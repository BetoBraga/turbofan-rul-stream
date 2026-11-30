"""Synthetic C-MAPSS-shaped fleets, so the suite runs in seconds without the real dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rulstream.config import RAW_COLS, SENSOR_COLS
from rulstream.data import Subset, add_test_rul, add_train_rul

CONSTANT = {"s1", "s5", "s10", "s16", "s18", "s19"}
REGIME_SETTINGS = np.array(
    [
        [0.0, 0.0, 100.0],
        [10.0, 0.25, 100.0],
        [20.0, 0.7, 100.0],
        [25.0, 0.62, 60.0],
        [35.0, 0.84, 100.0],
        [42.0, 0.84, 100.0],
    ]
)


def make_fleet(
    n_units: int = 24, *, regimes: int = 1, seed: int = 0, life: tuple[int, int] = (90, 150)
) -> pd.DataFrame:
    """Run-to-failure fleet: health index grows quadratically-exponentially towards failure."""
    # The engine type (sensor gains and regime offsets) is fixed; only the fleet is random.
    design = np.random.default_rng(1234)
    informative = [s for s in SENSOR_COLS if s not in CONSTANT]
    signs = design.choice([-1, 1], len(informative))
    gains = dict(zip(informative, signs * design.uniform(0.5, 2, len(informative)), strict=True))
    offsets = design.normal(0, 20, size=(len(REGIME_SETTINGS), len(SENSOR_COLS))) + 500
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        n = int(rng.integers(*life))
        t = np.arange(1, n + 1)
        health = np.expm1(3.0 * (t / n) ** 3)  # flat early, steep near failure
        reg = rng.integers(0, regimes, size=n) if regimes > 1 else np.zeros(n, int)
        settings = REGIME_SETTINGS[reg] + rng.normal(0, 1e-3, size=(n, 3))
        if regimes == 1:
            settings = rng.normal(0, 1e-3, size=(n, 3)) + [0, 0, 100]
        block = {"unit": np.full(n, u), "cycle": t}
        for j, c in enumerate(["setting_1", "setting_2", "setting_3"]):
            block[c] = settings[:, j]
        for k, s in enumerate(SENSOR_COLS):
            if s in CONSTANT:
                block[s] = np.full(n, 100.0 + k)
            else:
                block[s] = offsets[reg, k] + gains[s] * health * 3 + rng.normal(0, 0.3, n)
        rows.append(pd.DataFrame(block))
    return pd.concat(rows, ignore_index=True)[RAW_COLS]


def truncate(df: pd.DataFrame, seed: int = 1) -> tuple[pd.DataFrame, pd.Series]:
    """Cut each engine at a random point, like the official test sets."""
    rng = np.random.default_rng(seed)
    parts, rul = [], {}
    for u, g in df.groupby("unit"):
        keep = int(rng.integers(35, len(g)))
        parts.append(g.iloc[:keep])
        rul[int(u)] = len(g) - keep
    s = pd.Series(rul, name="rul")
    s.index.name = "unit"
    return pd.concat(parts, ignore_index=True), s


def make_subset(name: str = "FD001", regimes: int = 1, seed: int = 0) -> Subset:
    train = make_fleet(30, regimes=regimes, seed=seed)
    test_full = make_fleet(12, regimes=regimes, seed=seed + 100)
    test, rul = truncate(test_full)
    return Subset(name, add_train_rul(train), add_test_rul(test, rul), rul)


def write_cmapss(root: Path, seed: int = 0) -> Path:
    """Write all four subsets in the original whitespace format."""
    root.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(("FD001", "FD002", "FD003", "FD004")):
        regimes = 6 if name in ("FD002", "FD004") else 1
        train = make_fleet(16, regimes=regimes, seed=seed + i)
        test, rul = truncate(make_fleet(6, regimes=regimes, seed=seed + 50 + i))
        for df, fname in ((train, f"train_{name}.txt"), (test, f"test_{name}.txt")):
            lines = [
                " ".join(f"{v:.4f}" if j > 1 else str(int(v)) for j, v in enumerate(r)) + "  "
                for r in df.to_numpy()
            ]
            (root / fname).write_text("\n".join(lines) + "\n")
        (root / f"RUL_{name}.txt").write_text("\n".join(f"{v} " for v in rul.to_numpy()) + "\n")
    return root


@pytest.fixture(scope="session")
def subset() -> Subset:
    return make_subset()


@pytest.fixture(scope="session")
def trained(subset):
    from rulstream.training import train_and_evaluate

    return train_and_evaluate(subset, ("gbm", "weibull_aft"), log=lambda *_: None)


@pytest.fixture(scope="session")
def bundle(trained):
    return trained[0]


@pytest.fixture(scope="session")
def results(trained):
    return trained[1]
