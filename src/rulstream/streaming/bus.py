"""Minimal message-bus interface with an in-memory implementation and a Kafka adapter.

The scorer and the replay producer only talk to :class:`Source` and :class:`Sink`, so the
whole pipeline runs and is tested without a broker, and runs unchanged against Kafka or
Redpanda through :class:`KafkaSource` / :class:`KafkaSink`.
"""

from __future__ import annotations

import zlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Message:
    topic: str
    partition: int
    offset: int
    key: bytes | None
    value: bytes


class Sink(Protocol):
    def send(self, topic: str, key: bytes, value: bytes) -> None: ...
    def flush(self) -> None: ...


class Source(Protocol):
    def poll(self, max_messages: int, timeout: float) -> list[Message]: ...
    def commit(self) -> None: ...
    def lag(self) -> dict[int, int]: ...
    def close(self) -> None: ...


def partition_for(key: bytes, partitions: int) -> int:
    return zlib.crc32(key) % partitions


class InMemoryBus:
    """A partitioned log good enough to exercise ordering, offsets and redelivery."""

    def __init__(self, partitions: int = 3) -> None:
        self.partitions = partitions
        self.log: dict[str, list[list[Message]]] = defaultdict(
            lambda: [[] for _ in range(self.partitions)]
        )

    # Sink
    def send(self, topic: str, key: bytes, value: bytes) -> None:
        p = partition_for(key, self.partitions)
        part = self.log[topic][p]
        part.append(Message(topic, p, len(part), key, value))

    def flush(self) -> None:
        return None

    def consumer(self, topic: str) -> InMemoryConsumer:
        return InMemoryConsumer(self, topic)

    def messages(self, topic: str) -> list[Message]:
        return [m for part in self.log[topic] for m in part]


class InMemoryConsumer:
    def __init__(self, bus: InMemoryBus, topic: str) -> None:
        self.bus, self.topic = bus, topic
        self.position = [0] * bus.partitions
        self.committed = [0] * bus.partitions

    def poll(self, max_messages: int, timeout: float = 0.0) -> list[Message]:
        out: list[Message] = []
        parts = self.bus.log[self.topic]
        progressed = True
        while len(out) < max_messages and progressed:
            progressed = False
            for p, part in enumerate(parts):
                if self.position[p] < len(part) and len(out) < max_messages:
                    out.append(part[self.position[p]])
                    self.position[p] += 1
                    progressed = True
        return out

    def commit(self) -> None:
        self.committed = list(self.position)

    def rewind_to_committed(self) -> None:
        """Simulate a crash before commit: everything since the last commit is redelivered."""
        self.position = list(self.committed)

    def lag(self) -> dict[int, int]:
        return {p: len(part) - self.position[p] for p, part in enumerate(self.bus.log[self.topic])}

    def close(self) -> None:
        return None


class KafkaSink:  # pragma: no cover - covered by the kafka-marked integration test
    def __init__(self, bootstrap: str, **conf: Any) -> None:
        from confluent_kafka import Producer

        self.producer = Producer(
            {
                "bootstrap.servers": bootstrap,
                "enable.idempotence": True,
                "acks": "all",
                "linger.ms": 5,
                "compression.type": "lz4",
                **conf,
            }
        )

    def send(self, topic: str, key: bytes, value: bytes) -> None:
        while True:
            try:
                self.producer.produce(topic, key=key, value=value)
                break
            except BufferError:
                self.producer.poll(0.1)  # local queue full: let deliveries drain
        self.producer.poll(0)

    def flush(self) -> None:
        remaining = self.producer.flush(30)
        if remaining:
            raise RuntimeError(f"{remaining} messages not delivered")


class KafkaSource:  # pragma: no cover - covered by the kafka-marked integration test
    def __init__(self, bootstrap: str, topic: str, group: str, **conf: Any) -> None:
        from confluent_kafka import Consumer

        self.consumer = Consumer(
            {
                "bootstrap.servers": bootstrap,
                "group.id": group,
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
                "partition.assignment.strategy": "cooperative-sticky",
                **conf,
            }
        )
        self.consumer.subscribe([topic])

    def poll(self, max_messages: int, timeout: float) -> list[Message]:
        out = []
        for m in self.consumer.consume(num_messages=max_messages, timeout=timeout):
            err = m.error()
            if err is not None:
                from confluent_kafka import KafkaError

                if err.code() == KafkaError._PARTITION_EOF:
                    continue
                raise RuntimeError(err)
            out.append(
                Message(
                    str(m.topic()),
                    int(m.partition() or 0),
                    int(m.offset() or 0),
                    m.key(),
                    m.value() or b"",
                )
            )
        return out

    def commit(self) -> None:
        try:
            self.consumer.commit(asynchronous=False)
        except Exception as exc:  # nothing consumed yet: no offsets to commit
            if "NO_OFFSET" not in str(exc):
                raise

    def lag(self) -> dict[int, int]:
        out = {}
        for tp in self.consumer.assignment():
            _, high = self.consumer.get_watermark_offsets(tp, timeout=1, cached=True)
            pos = self.consumer.position([tp])[0].offset
            if high >= 0 and pos >= 0:
                out[tp.partition] = max(0, high - pos)
        return out

    def close(self) -> None:
        self.consumer.close()
