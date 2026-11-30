import pandas as pd

from rulstream.streaming.bus import InMemoryBus, partition_for
from rulstream.streaming.producer import replay, schedule
from rulstream.streaming.schema import TELEMETRY_TOPIC, Telemetry
from tests.conftest import make_fleet


def test_schedule_staggers_engines_and_keeps_cycle_order():
    df = make_fleet(3, life=(5, 6))
    events = list(schedule(df, speed=1.0, stagger=2.0))
    assert [round(t, 1) for t, _ in events[:4]] == [0.0, 1.0, 2.0, 2.0]
    for u in (1, 2, 3):
        cycles = [int(r["cycle"]) for _, r in events if r["unit"] == u]
        assert cycles == sorted(cycles)
    assert [t for t, _ in events] == sorted(t for t, _ in events)


def test_replay_publishes_every_cycle_keyed_by_engine():
    df = make_fleet(4, life=(10, 12))
    bus = InMemoryBus(partitions=3)
    waits: list[float] = []
    n = replay(df, bus, fleet="FD001", speed=100.0, stagger=0.01, sleep=waits.append)
    assert n == len(df)
    msgs = bus.messages(TELEMETRY_TOPIC)
    assert len(msgs) == len(df)
    for m in msgs:
        t = Telemetry.decode(m.value)
        assert m.partition == partition_for(t.key, 3)
    # per-partition order is per-engine cycle order
    for part in bus.log[TELEMETRY_TOPIC]:
        seen: dict[int, int] = {}
        for m in part:
            t = Telemetry.decode(m.value)
            assert t.cycle > seen.get(t.unit, 0)
            seen[t.unit] = t.cycle


def test_replay_fast_mode_never_sleeps():
    bus = InMemoryBus()
    calls: list[float] = []
    replay(make_fleet(2, life=(5, 6)), bus, fleet="X", speed=0, sleep=calls.append)
    assert calls == []
    assert isinstance(bus.messages(TELEMETRY_TOPIC)[0].value, bytes)
    assert pd.notna(bus.consumer(TELEMETRY_TOPIC).lag()[0])
