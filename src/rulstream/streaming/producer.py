"""Replay a C-MAPSS fleet as live telemetry.

Engines do not all start at once: engine *i* enters service ``i * stagger`` seconds into the
replay and then reports one cycle every ``1 / speed`` seconds. Events from all engines are
merged into one time-ordered stream, so the broker sees an interleaved, realistic workload.
"""

from __future__ import annotations

import heapq
import time
from collections.abc import Callable, Iterator

import pandas as pd

from rulstream.config import SENSOR_COLS, SETTING_COLS
from rulstream.streaming.bus import Sink
from rulstream.streaming.schema import TELEMETRY_TOPIC, Telemetry


def schedule(df: pd.DataFrame, speed: float, stagger: float) -> Iterator[tuple[float, pd.Series]]:
    """Yield ``(due_seconds, row)`` in due-time order across all engines."""
    groups = [g for _, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=True)]
    heap: list[tuple[float, int, int]] = []
    for i in range(len(groups)):
        heapq.heappush(heap, (i * stagger, i, 0))
    period = 1.0 / speed if speed > 0 else 0.0
    while heap:
        due, i, j = heapq.heappop(heap)
        g = groups[i]
        yield due, g.iloc[j]
        if j + 1 < len(g):
            heapq.heappush(heap, (due + period, i, j + 1))


def to_message(fleet: str, row: pd.Series) -> Telemetry:
    return Telemetry(
        fleet=fleet,
        unit=int(row["unit"]),
        cycle=int(row["cycle"]),
        settings=[float(row[c]) for c in SETTING_COLS],
        sensors={c: float(row[c]) for c in SENSOR_COLS},
    )


def replay(
    df: pd.DataFrame,
    sink: Sink,
    *,
    fleet: str,
    speed: float = 0.0,
    stagger: float = 0.0,
    topic: str = TELEMETRY_TOPIC,
    realtime: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    on_sent: Callable[[int], None] | None = None,
) -> int:
    """Publish the fleet. ``speed <= 0`` or ``realtime=False`` sends as fast as possible."""
    start = time.monotonic()
    sent = 0
    for due, row in schedule(df, speed, stagger):
        if realtime and speed > 0:
            wait = due - (time.monotonic() - start)
            if wait > 0:
                sleep(wait)
        msg = to_message(fleet, row)
        sink.send(topic, msg.key, msg.encode())
        sent += 1
        if on_sent is not None:
            on_sent(sent)
    sink.flush()
    return sent
