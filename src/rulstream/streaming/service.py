"""The scorer's consume -> score -> produce -> commit loop."""

from __future__ import annotations

import logging
import signal
import time
from dataclasses import dataclass
from typing import Any

from rulstream.streaming.bus import Sink, Source
from rulstream.streaming.metrics import ScorerMetrics
from rulstream.streaming.schema import ALERTS_TOPIC, PREDICTIONS_TOPIC, Telemetry
from rulstream.streaming.scorer import StreamScorer

log = logging.getLogger("rulstream.service")


@dataclass
class LoopStats:
    batches: int = 0
    consumed: int = 0
    estimates: int = 0
    alerts: int = 0
    invalid: int = 0


def run_once(
    source: Source,
    sink: Sink,
    scorer: StreamScorer,
    *,
    max_messages: int = 500,
    timeout: float = 0.5,
    stats: LoopStats | None = None,
) -> int:
    """One micro-batch. Offsets are committed only after every output is flushed."""
    stats = stats if stats is not None else LoopStats()
    records = source.poll(max_messages, timeout)
    if not records:
        return 0
    batch: list[Telemetry] = []
    for r in records:
        try:
            batch.append(Telemetry.decode(r.value))
        except (ValueError, KeyError, TypeError) as exc:
            stats.invalid += 1  # poison message: skip it rather than wedge the partition
            log.warning("skipping invalid record %s/%s@%s: %s", r.topic, r.partition, r.offset, exc)
    result = scorer.process(batch)
    for e in result.estimates:
        sink.send(PREDICTIONS_TOPIC, e.key, e.encode())
    for a in result.alerts:
        sink.send(ALERTS_TOPIC, a.key, a.encode())
        log.info(
            "ALERT %s fleet=%s unit=%s cycle=%s %s", a.kind, a.fleet, a.unit, a.cycle, a.detail
        )
    sink.flush()
    source.commit()
    stats.batches += 1
    stats.consumed += len(records)
    stats.estimates += len(result.estimates)
    stats.alerts += len(result.alerts)
    return len(records)


def run_forever(
    source: Source,
    sink: Sink,
    scorer: StreamScorer,
    metrics: ScorerMetrics | None = None,
    *,
    max_messages: int = 500,
    idle_exit: float | None = None,
    **kw: Any,
) -> LoopStats:
    stats = LoopStats()
    stop = False

    def _stop(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    last_data = time.monotonic()
    last_lag = 0.0
    try:
        while not stop:
            n = run_once(source, sink, scorer, max_messages=max_messages, stats=stats, **kw)
            now = time.monotonic()
            if n:
                last_data = now
            elif idle_exit is not None and now - last_data > idle_exit:
                break
            if metrics is not None and now - last_lag > 2.0:
                for p, lag in source.lag().items():
                    metrics.lag.labels(str(p)).set(lag)
                last_lag = now
    finally:
        source.close()
        log.info("scorer stopped: %s", stats)
    return stats
