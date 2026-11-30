import json

import numpy as np
from prometheus_client import generate_latest

from rulstream.features import build_windows
from rulstream.streaming.bus import InMemoryBus, Message
from rulstream.streaming.metrics import ScorerMetrics
from rulstream.streaming.producer import replay, to_message
from rulstream.streaming.schema import (
    ALERTS_TOPIC,
    PREDICTIONS_TOPIC,
    TELEMETRY_TOPIC,
    Telemetry,
)
from rulstream.streaming.scorer import StreamScorer
from rulstream.streaming.service import LoopStats, run_once


def _drain(consumer, bus, scorer, batch=64):
    stats = LoopStats()
    while run_once(consumer, bus, scorer, max_messages=batch, stats=stats):
        pass
    return stats


def _by_key(bus, topic=PREDICTIONS_TOPIC):
    return {(d["unit"], d["cycle"]): d for d in (json.loads(m.value) for m in bus.messages(topic))}


def test_streaming_equals_batch_for_every_cycle(bundle, subset):
    bus = InMemoryBus(partitions=4)
    replay(subset.test, bus, fleet="FD001", stagger=0.5, speed=1.0, realtime=False)
    _drain(bus.consumer(TELEMETRY_TOPIC), bus, StreamScorer(bundle))

    te = bundle.normalizer.transform(subset.test)
    X, c = build_windows(te, bundle.sensors)
    batch = bundle.predict("gbm", X, c)
    mon = bundle.monitor.score(te)
    est = _by_key(bus)
    keys = list(zip(te["unit"], te["cycle"], strict=True))
    stream_rul = np.array([est[k]["rul"] for k in keys])
    np.testing.assert_allclose(stream_rul, batch.rul, atol=1e-3)
    np.testing.assert_allclose([est[k]["rul_lower"] for k in keys], batch.lower, atol=1e-3)
    assert [est[k]["health_alarm"] for k in keys] == mon["alarm"].tolist()
    t2 = np.array([np.nan if est[k]["t2"] is None else est[k]["t2"] for k in keys])
    np.testing.assert_allclose(t2, mon["t2"].to_numpy(), rtol=1e-3, atol=1e-3)
    assert all(e["complete_history"] for e in est.values())


def test_redelivery_after_crash_is_idempotent(bundle, subset):
    bus = InMemoryBus(partitions=2)
    replay(subset.test, bus, fleet="FD001", realtime=False)
    consumer = bus.consumer(TELEMETRY_TOPIC)
    scorer = StreamScorer(bundle)
    run_once(consumer, bus, scorer, max_messages=100)
    # crash after scoring but before commit: the next poll redelivers the same records
    first = consumer.poll(50)
    scorer.process([Telemetry.decode(m.value) for m in first])
    consumer.rewind_to_committed()
    stats = _drain(consumer, bus, scorer)
    assert stats.estimates == len(subset.test) - 150
    result = scorer.process([to_message("FD001", subset.test.iloc[0])])
    assert result.dropped == 1 and not result.estimates


def test_alerts_fire_once_per_engine(bundle, subset):
    bus = InMemoryBus()
    replay(subset.train, bus, fleet="FD001", realtime=False)  # run-to-failure engines
    _drain(bus.consumer(TELEMETRY_TOPIC), bus, StreamScorer(bundle, critical_rul=15))
    alerts = [json.loads(m.value) for m in bus.messages(ALERTS_TOPIC)]
    for kind in ("health_anomaly", "rul_critical"):
        units = [a["unit"] for a in alerts if a["kind"] == kind]
        assert len(units) == len(set(units)) > 0.8 * subset.train["unit"].nunique()


def test_cold_start_is_flagged_and_monitor_waits_for_a_baseline(bundle, subset):
    g = subset.test[subset.test["unit"] == 1]
    scorer = StreamScorer(bundle)
    res = scorer.process([to_message("FD001", r) for _, r in g.iloc[10:].iterrows()])
    assert not any(e.complete_history for e in res.estimates)
    assert all(e.t2 is None and not e.health_alarm for e in res.estimates)


def test_poison_messages_are_skipped_and_metrics_exported(bundle, subset):
    metrics = ScorerMetrics()
    scorer = StreamScorer(bundle, metrics=metrics)

    class OneShot:
        def __init__(self, records):
            self.records = records

        def poll(self, n, timeout):
            out, self.records = self.records, []
            return out

        def commit(self):
            pass

    good = to_message("FD001", subset.test.iloc[0])
    records = [
        Message(TELEMETRY_TOPIC, 0, 0, None, b"not json"),
        Message(TELEMETRY_TOPIC, 0, 1, good.key, good.encode()),
    ]
    bus = InMemoryBus()
    stats = LoopStats()
    assert run_once(OneShot(records), bus, scorer, stats=stats) == 2
    assert stats.invalid == 1 and stats.estimates == 1
    text = generate_latest(metrics.registry).decode()
    assert "rulstream_cycles_scored_total 1.0" in text
    assert 'rulstream_engine_rul{fleet="FD001",unit="1"}' in text


def test_unknown_model_is_rejected(bundle):
    import pytest

    with pytest.raises(ValueError):
        StreamScorer(bundle, model="nope")
