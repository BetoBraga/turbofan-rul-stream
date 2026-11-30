"""Wire format. JSON keeps the topics readable in Redpanda Console; every record is keyed by
engine so a topic partition preserves per-engine cycle order."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

TELEMETRY_TOPIC = "engine.telemetry"
PREDICTIONS_TOPIC = "engine.rul"
ALERTS_TOPIC = "engine.alerts"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Telemetry:
    fleet: str
    unit: int
    cycle: int
    settings: list[float]
    sensors: dict[str, float]
    sent_at: float = field(default_factory=time.time)
    v: int = SCHEMA_VERSION

    @property
    def key(self) -> bytes:
        return f"{self.fleet}:{self.unit}".encode()

    def encode(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":")).encode()

    @staticmethod
    def decode(raw: bytes) -> Telemetry:
        d = json.loads(raw)
        if d.get("v") != SCHEMA_VERSION:
            raise ValueError(f"unsupported telemetry schema version {d.get('v')!r}")
        return Telemetry(
            fleet=str(d["fleet"]),
            unit=int(d["unit"]),
            cycle=int(d["cycle"]),
            settings=[float(x) for x in d["settings"]],
            sensors={k: float(x) for k, x in d["sensors"].items()},
            sent_at=float(d["sent_at"]),
            v=int(d["v"]),
        )


@dataclass(frozen=True)
class RulEstimate:
    fleet: str
    unit: int
    cycle: int
    model: str
    rul: float
    rul_lower: float
    rul_upper: float
    p_fail_horizon: float | None
    horizon: int
    t2: float | None
    spe: float | None
    health_alarm: bool
    complete_history: bool  # False when the scorer joined the engine mid-life
    sent_at: float
    scored_at: float

    @property
    def key(self) -> bytes:
        return f"{self.fleet}:{self.unit}".encode()

    def encode(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":")).encode()


@dataclass(frozen=True)
class Alert:
    fleet: str
    unit: int
    cycle: int
    kind: str  # "health_anomaly" | "rul_critical"
    detail: dict[str, Any]
    scored_at: float

    @property
    def key(self) -> bytes:
        return f"{self.fleet}:{self.unit}".encode()

    def encode(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":")).encode()
