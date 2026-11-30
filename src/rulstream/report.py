"""Figures for the README, drawn from a trained bundle and held-out engines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rulstream.data import Subset, split_units
from rulstream.features import build_windows
from rulstream.training import ModelBundle

INK = "#1f2933"
ACCENT = "#d9480f"
BAND = "#f4a261"
MUTED = "#7b8794"


def _style(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.tick_params(colors=INK, labelsize=8)


def trajectories(bundle: ModelBundle, subset: Subset, out: Path, n: int = 4, seed: int = 0) -> Path:
    """RUL estimate with its calibrated 80% band against truth for held-out engines."""
    _, val = split_units(subset.train, seed=seed)
    va = bundle.normalizer.transform(val)
    X, c = build_windows(va, bundle.sensors)
    pred = bundle.predict(bundle.primary, X, c)
    mon = bundle.monitor.score(va)
    units = np.sort(va["unit"].unique())[:n]
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 2.8), sharey=True)
    for ax, u in zip(np.atleast_1d(axes), units, strict=False):
        m = (va["unit"] == u).to_numpy()
        cyc = va["cycle"].to_numpy()[m]
        ax.fill_between(cyc, pred.lower[m], pred.upper[m], color=BAND, alpha=0.35, lw=0)
        ax.plot(cyc, va["rul"].to_numpy()[m], color=INK, lw=1.2, label="true RUL (capped)")
        ax.plot(cyc, pred.rul[m], color=ACCENT, lw=1.2, label=f"{bundle.primary} estimate")
        alarm = mon["alarm"].to_numpy()[m]
        if alarm.any():
            first = cyc[alarm.argmax()]
            ax.axvline(first, color=MUTED, ls="--", lw=0.9, label="health alarm")
        ax.set_title(f"{subset.name} engine {u}", fontsize=9, color=INK)
        ax.set_xlabel("cycle", fontsize=8)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("RUL (cycles)", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    path = out / f"trajectories_{subset.name}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def control_chart(bundle: ModelBundle, subset: Subset, out: Path, unit: int | None = None) -> Path:
    _, val = split_units(subset.train)
    va = bundle.normalizer.transform(val)
    u = unit if unit is not None else int(np.sort(va["unit"].unique())[0])
    g = va[va["unit"] == u].reset_index(drop=True)
    s = bundle.monitor.score(g)
    fig, axes = plt.subplots(2, 1, figsize=(7, 3.8), sharex=True)
    for ax, stat, limit in (
        (axes[0], "t2", bundle.monitor.t2_limit_),
        (axes[1], "spe", bundle.monitor.spe_limit_),
    ):
        ax.semilogy(g["cycle"], s[stat], color=INK, lw=1)
        ax.axhline(limit, color=ACCENT, lw=1, ls="--", label="99.9% control limit")
        ax.set_ylabel("Hotelling T²" if stat == "t2" else "SPE (Q)", fontsize=8)
        _style(ax)
    if s["alarm"].any():
        first = g["cycle"][s["alarm"].to_numpy().argmax()]
        for ax in axes:
            ax.axvline(first, color=MUTED, ls=":", lw=1)
        rul_at = int(g["rul_true"][s["alarm"].to_numpy().argmax()])
        axes[0].set_title(
            f"{subset.name} engine {u}: alarm latched at cycle {first}, "
            f"{rul_at} cycles before failure",
            fontsize=9,
            color=INK,
        )
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_xlabel("cycle", fontsize=8)
    fig.tight_layout()
    path = out / f"control_chart_{subset.name}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def test_scatter(bundle: ModelBundle, subset: Subset, out: Path) -> Path:
    te = bundle.normalizer.transform(subset.test)
    X, c = build_windows(te, bundle.sensors)
    last = te.groupby("unit").cumcount(ascending=False).to_numpy() == 0
    y = te["rul"].to_numpy()[last]
    names = list(bundle.models)
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.1), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names, strict=True):
        p = bundle.predict(name, X[last], c[last])
        order = np.argsort(y)
        ax.vlines(y[order], p.lower[order], p.upper[order], color=BAND, alpha=0.5, lw=1)
        ax.scatter(y, p.rul, s=9, color=ACCENT, zorder=3)
        ax.plot([0, bundle.cap], [0, bundle.cap], color=MUTED, lw=0.8)
        rmse = float(np.sqrt(np.mean((p.rul - y) ** 2)))
        ax.set_title(f"{name}: RMSE {rmse:.1f}", fontsize=9, color=INK)
        ax.set_xlabel("true RUL", fontsize=8)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("predicted RUL (80% interval)", fontsize=8)
    fig.tight_layout()
    path = out / f"test_scatter_{subset.name}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def results_table(results: list[dict[str, Any]]) -> str:
    """Markdown table of test metrics, one row per subset and model."""
    rows = [
        "| Subset | Model | RMSE | MAE | NASA score | 80% coverage (raw → conformal) | Width |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for res in results:
        for name, m in res["models"].items():
            t, c = m["test"], m["test_calibrated"]
            rows.append(
                f"| {res['subset']} | {name} | {t['rmse']:.2f} | {t['mae']:.2f} | "
                f"{t['nasa_score']:.0f} | {t['coverage_80']:.2f} → {c['coverage_80']:.2f} | "
                f"{c['interval_width']:.1f} |"
            )
    return "\n".join(rows)


def monitor_table(results: list[dict[str, Any]]) -> str:
    rows = [
        "| Subset | PCs | Validation engines detected | Median warning (cycles) | "
        "10th pct warning | Early alarms (>150 cycles) | "
        "Test engines ≤50 cycles from failure detected |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for res in results:
        m = res["monitor"]
        v, t = m["validation"], m["test_engines_within_50_cycles"]
        rows.append(
            f"| {res['subset']} | {m['components']} | {v['detected']:.0%} | "
            f"{v['median_rul_at_alarm']:.0f} | {v['p10_rul_at_alarm']:.0f} | "
            f"{v['early_alarm_rate']:.0%} | {t['detected']:.0%} of {t['engines']:.0f} |"
        )
    return "\n".join(rows)


def write_tables(results: list[dict[str, Any]], path: Path) -> None:
    path.write_text(
        "## RUL on the official test sets\n\n"
        + results_table(results)
        + "\n\n## Health monitor\n\n"
        + monitor_table(results)
        + "\n"
    )


def frame_summary(df: pd.DataFrame) -> dict[str, int]:
    return {"engines": int(df["unit"].nunique()), "rows": len(df)}
