"""Integration test against a real broker. CI runs it with a Redpanda service container."""

import json
import os
import time
import uuid

import pytest

pytestmark = pytest.mark.kafka
BOOTSTRAP = os.environ.get("RULSTREAM_BOOTSTRAP")


@pytest.mark.skipif(not BOOTSTRAP, reason="RULSTREAM_BOOTSTRAP not set")
def test_end_to_end_through_kafka(bundle, subset, monkeypatch):  # pragma: no cover - needs a broker
    from confluent_kafka import Consumer
    from confluent_kafka.admin import AdminClient, NewTopic

    from rulstream.streaming.bus import KafkaSink, KafkaSource
    from rulstream.streaming.producer import replay
    from rulstream.streaming.scorer import StreamScorer
    from rulstream.streaming.service import LoopStats, run_once

    suffix = uuid.uuid4().hex[:8]
    tel, rul, alerts = (f"{t}.{suffix}" for t in ("telemetry", "rul", "alerts"))
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP})
    for f in admin.create_topics(
        [NewTopic(t, num_partitions=3) for t in (tel, rul, alerts)]
    ).values():
        f.result(30)

    import rulstream.streaming.service as service

    monkeypatch.setattr(service, "PREDICTIONS_TOPIC", rul)
    monkeypatch.setattr(service, "ALERTS_TOPIC", alerts)
    sink = KafkaSink(BOOTSTRAP)
    df = subset.test[subset.test["unit"] <= 4]
    replay(df, sink, fleet="FD001", topic=tel, realtime=False)

    source = KafkaSource(BOOTSTRAP, tel, f"it-{suffix}")
    scorer = StreamScorer(bundle)
    stats = LoopStats()
    deadline = time.time() + 60
    while stats.consumed < len(df) and time.time() < deadline:
        run_once(source, sink, scorer, max_messages=200, timeout=1.0, stats=stats)
    source.close()
    assert stats.estimates == len(df)

    out = Consumer(
        {
            "bootstrap.servers": BOOTSTRAP,
            "group.id": f"read-{suffix}",
            "auto.offset.reset": "earliest",
        }
    )
    out.subscribe([rul])
    got = 0
    deadline = time.time() + 30
    while got < len(df) and time.time() < deadline:
        for m in out.consume(500, 1.0):
            if not m.error():
                json.loads(m.value())
                got += 1
    out.close()
    assert got == len(df)
