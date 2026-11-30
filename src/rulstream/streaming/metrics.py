"""Prometheus instrumentation for the scorer."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

if TYPE_CHECKING:
    from rulstream.streaming.schema import Alert, RulEstimate


class ScorerMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        r = registry if registry is not None else CollectorRegistry()
        self.registry = r
        self.scored = Counter("rulstream_cycles_scored", "Telemetry cycles scored", registry=r)
        self.dropped = Counter(
            "rulstream_cycles_dropped", "Duplicate or out-of-order cycles dropped", registry=r
        )
        self.alerts = Counter("rulstream_alerts", "Alerts raised", ["kind"], registry=r)
        self.batch_seconds = Histogram(
            "rulstream_batch_seconds",
            "Wall time to score one micro-batch",
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
            registry=r,
        )
        self.batch_size = Histogram(
            "rulstream_batch_size",
            "Messages per micro-batch",
            buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000),
            registry=r,
        )
        self.e2e_seconds = Histogram(
            "rulstream_end_to_end_seconds",
            "Producer send to scored, per cycle",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
            registry=r,
        )
        self.engines = Gauge("rulstream_engines_tracked", "Engines with live state", registry=r)
        self.rul = Gauge(
            "rulstream_engine_rul", "Latest RUL estimate", ["fleet", "unit"], registry=r
        )
        self.rul_lower = Gauge(
            "rulstream_engine_rul_lower",
            "Lower bound of the 80% interval",
            ["fleet", "unit"],
            registry=r,
        )
        self.p_fail = Gauge(
            "rulstream_engine_p_fail", "P(failure within horizon)", ["fleet", "unit"], registry=r
        )
        self.t2 = Gauge("rulstream_engine_t2", "Hotelling T2", ["fleet", "unit"], registry=r)
        self.spe = Gauge("rulstream_engine_spe", "SPE / Q statistic", ["fleet", "unit"], registry=r)
        self.alarm = Gauge(
            "rulstream_engine_health_alarm",
            "1 when the health alarm is latched",
            ["fleet", "unit"],
            registry=r,
        )
        self.lag = Gauge(
            "rulstream_consumer_lag", "Messages behind the log end", ["partition"], registry=r
        )
        self.limits = Gauge(
            "rulstream_control_limit", "Monitor control limits", ["stat"], registry=r
        )

    def observe_batch(
        self,
        *,
        seconds: float,
        scored: int,
        dropped: int,
        estimates: list[RulEstimate],
        alerts: list[Alert],
        engines: int,
    ) -> None:
        self.batch_seconds.observe(seconds)
        self.batch_size.observe(scored + dropped)
        self.scored.inc(scored)
        self.dropped.inc(dropped)
        self.engines.set(engines)
        now = time.time()
        latest: dict[tuple[str, int], RulEstimate] = {}
        for e in estimates:
            self.e2e_seconds.observe(max(0.0, now - e.sent_at))
            latest[(e.fleet, e.unit)] = e
        for (fleet, unit), e in latest.items():
            labels = (fleet, str(unit))
            self.rul.labels(*labels).set(e.rul)
            self.rul_lower.labels(*labels).set(e.rul_lower)
            if e.p_fail_horizon is not None:
                self.p_fail.labels(*labels).set(e.p_fail_horizon)
            if e.t2 is not None and e.spe is not None:
                self.t2.labels(*labels).set(e.t2)
                self.spe.labels(*labels).set(e.spe)
            self.alarm.labels(*labels).set(1.0 if e.health_alarm else 0.0)
        for a in alerts:
            self.alerts.labels(a.kind).inc()
