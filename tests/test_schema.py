import json

import pytest

from rulstream.streaming.schema import Telemetry


def test_telemetry_roundtrip_and_key():
    t = Telemetry("FD001", 7, 3, [0.1, 0.2, 100.0], {"s2": 642.1})
    back = Telemetry.decode(t.encode())
    assert back == t
    assert t.key == b"FD001:7"


def test_rejects_unknown_schema_version():
    raw = json.loads(Telemetry("F", 1, 1, [0, 0, 0], {}).encode())
    raw["v"] = 99
    with pytest.raises(ValueError, match="schema version"):
        Telemetry.decode(json.dumps(raw).encode())
