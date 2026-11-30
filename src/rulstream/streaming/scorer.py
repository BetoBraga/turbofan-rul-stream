"""Stateful, micro-batched scoring of engine telemetry.

Per engine the scorer keeps O(window) state: the last ``window`` normalised cycles, the running
health baseline and the alarm run counters. Each micro-batch is normalised in one vectorised
call, every accepted cycle gets its own window snapshot, and all snapshots are scored together,
so throughput scales with batch size while each prediction still equals the batch prediction
for that exact cycle (tested in ``tests/test_scorer.py``).

Delivery semantics: the Kafka runner commits offsets only after outputs are flushed, which is
at-least-once. Redelivered or stale cycles are dropped here (``cycle <= last seen``), and every
output is keyed by engine and carries its cycle, so downstream consumers can de-duplicate.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from rulstream.streaming.metrics import ScorerMetrics
from rulstream.streaming.schema import Alert, RulEstimate, Telemetry
from rulstream.training import ModelBundle


@dataclass
class EngineState:
    first_cycle: int
    last_cycle: int = 0
    cycles: deque[float] = field(default_factory=deque)
    rows: deque[np.ndarray] = field(default_factory=deque)
    seen: int = 0
    baseline_sum: np.ndarray | None = None
    baseline_n: int = 0
    exceed_run: int = 0
    health_alarm: bool = False
    rul_critical: bool = False

    @property
    def complete_history(self) -> bool:
        return self.first_cycle == 1


@dataclass
class ScoreResult:
    estimates: list[RulEstimate]
    alerts: list[Alert]
    dropped: int


class StreamScorer:
    def __init__(
        self,
        bundle: ModelBundle,
        *,
        model: str | None = None,
        survival_model: str | None = "weibull_aft",
        critical_rul: float = 20.0,
        metrics: ScorerMetrics | None = None,
    ) -> None:
        self.bundle = bundle
        self.model = model or bundle.primary
        if self.model not in bundle.models:
            raise ValueError(f"model {self.model!r} not in bundle: {list(bundle.models)}")
        self.survival = survival_model if survival_model in bundle.models else None
        self.critical_rul = critical_rul
        self.metrics = metrics
        self.monitor = bundle.monitor
        self.window = bundle.window
        self.sensors = bundle.sensors
        self.state: dict[tuple[str, int], EngineState] = {}

    # ------------------------------------------------------------------ public API
    def process(self, batch: list[Telemetry]) -> ScoreResult:
        t0 = time.perf_counter()
        accepted: list[Telemetry] = []
        dropped = 0
        last_seen: dict[tuple[str, int], int] = {}
        for msg in batch:
            k = (msg.fleet, msg.unit)
            prev = last_seen.get(k, self.state[k].last_cycle if k in self.state else 0)
            if msg.cycle <= prev:
                dropped += 1  # duplicate or out-of-order redelivery
                continue
            last_seen[k] = msg.cycle
            accepted.append(msg)
        if not accepted:
            self._observe(t0, 0, dropped, [])
            return ScoreResult([], [], dropped)

        settings = np.array([m.settings for m in accepted], float)
        raw = np.array([[m.sensors[s] for s in self.sensors] for m in accepted], float)
        z = self.bundle.normalizer.transform_array(settings, raw)

        n, w, d = len(accepted), self.window, len(self.sensors)
        X = np.full((n, w, d), np.nan)
        C = np.full((n, w), np.nan)
        dev = np.full((n, d), np.nan)
        states: list[EngineState] = []
        for i, msg in enumerate(accepted):
            st = self._state(msg)
            self._append(st, msg.cycle, z[i])
            filled = len(st.rows)
            X[i, w - filled :] = np.asarray(st.rows)
            C[i, w - filled :] = np.asarray(st.cycles)
            dev[i] = self._deviation(st)
            states.append(st)

        pred = self.bundle.predict(self.model, X, C)
        p_fail = None
        if self.survival is not None:
            p_fail = self.bundle.models[self.survival].predict(X, C).p_fail
        has_dev = ~np.isnan(dev).any(axis=1)
        t2 = np.full(n, np.nan)
        spe = np.full(n, np.nan)
        if has_dev.any():
            t2[has_dev], spe[has_dev] = self.monitor.statistics(dev[has_dev])

        now = time.time()
        estimates, alerts = [], []
        for i, (msg, st) in enumerate(zip(accepted, states, strict=True)):
            alarm_before = st.health_alarm
            if has_dev[i]:
                exceed = self.monitor.exceeds(t2[i], spe[i])
                st.exceed_run = st.exceed_run + 1 if exceed else 0
                st.health_alarm = st.health_alarm or st.exceed_run >= self.monitor.persistence
            rul = float(pred.rul[i])
            est = RulEstimate(
                fleet=msg.fleet,
                unit=msg.unit,
                cycle=msg.cycle,
                model=self.model,
                rul=round(rul, 3),
                rul_lower=round(float(pred.lower[i]), 3),
                rul_upper=round(float(pred.upper[i]), 3),
                p_fail_horizon=None if p_fail is None else round(float(p_fail[i]), 4),
                horizon=getattr(self.bundle.models.get(self.survival or ""), "horizon", 0),
                t2=None if not has_dev[i] else round(float(t2[i]), 4),
                spe=None if not has_dev[i] else round(float(spe[i]), 4),
                health_alarm=st.health_alarm,
                complete_history=st.complete_history,
                sent_at=msg.sent_at,
                scored_at=now,
            )
            estimates.append(est)
            if st.health_alarm and not alarm_before:
                alerts.append(
                    Alert(
                        msg.fleet,
                        msg.unit,
                        msg.cycle,
                        "health_anomaly",
                        {"t2": est.t2, "spe": est.spe, "rul": est.rul},
                        now,
                    )
                )
            # Latched like the health alarm: an engine does not heal, so a noisy estimate that
            # dips under the threshold and back must not raise the alert twice.
            if rul <= self.critical_rul and not st.rul_critical:
                st.rul_critical = True
                alerts.append(
                    Alert(
                        msg.fleet,
                        msg.unit,
                        msg.cycle,
                        "rul_critical",
                        {"rul": est.rul, "rul_lower": est.rul_lower, "p_fail": est.p_fail_horizon},
                        now,
                    )
                )
        self._observe(t0, len(accepted), dropped, estimates, alerts)
        return ScoreResult(estimates, alerts, dropped)

    # ------------------------------------------------------------------ internals
    def _state(self, msg: Telemetry) -> EngineState:
        k = (msg.fleet, msg.unit)
        if k not in self.state:
            self.state[k] = EngineState(
                first_cycle=msg.cycle,
                cycles=deque(maxlen=self.window),
                rows=deque(maxlen=self.window),
            )
        return self.state[k]

    def _append(self, st: EngineState, cycle: int, z: np.ndarray) -> None:
        st.last_cycle = cycle
        st.cycles.append(float(cycle))
        st.rows.append(z)
        st.seen += 1
        # The health baseline is only meaningful from the engine's first cycle.
        if st.complete_history and st.baseline_n < self.monitor.baseline_cycles:
            st.baseline_sum = z.copy() if st.baseline_sum is None else st.baseline_sum + z
            st.baseline_n += 1

    def _deviation(self, st: EngineState) -> np.ndarray:
        m = self.monitor
        ready = (
            st.baseline_sum is not None
            and st.baseline_n == m.baseline_cycles
            and st.seen > m.baseline_cycles
            and len(st.rows) >= m.smooth
        )
        if not ready:
            return np.full(len(self.sensors), np.nan)
        assert st.baseline_sum is not None
        recent = np.mean(np.asarray(st.rows)[-m.smooth :], axis=0)
        return recent - st.baseline_sum / st.baseline_n

    def _observe(
        self,
        t0: float,
        n: int,
        dropped: int,
        estimates: list[RulEstimate],
        alerts: list[Alert] | None = None,
    ) -> None:
        if self.metrics is None:
            return
        self.metrics.observe_batch(
            seconds=time.perf_counter() - t0,
            scored=n,
            dropped=dropped,
            estimates=estimates,
            alerts=alerts or [],
            engines=len(self.state),
        )
