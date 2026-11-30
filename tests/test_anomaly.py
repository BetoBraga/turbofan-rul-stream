import numpy as np

from rulstream.anomaly import HealthMonitor, detection_report, run_rule
from rulstream.preprocessing import RegimeNormalizer


def test_monitor_alarms_before_failure_and_not_when_healthy(subset):
    n = RegimeNormalizer().fit(subset.train)
    tr = n.transform(subset.train)
    mon = HealthMonitor(sensors=n.sensors_).fit(tr)
    s = mon.score(tr)
    rank = tr.groupby("unit").cumcount().to_numpy() + 1
    assert not s["available"][rank <= mon.baseline_cycles].any()
    rep = detection_report(s["alarm"].to_numpy(), tr["unit"].to_numpy(), tr["rul_true"].to_numpy())
    assert rep["detected"] == 1.0
    assert rep["median_rul_at_alarm"] > 5
    assert rep["early_alarm_rate"] == 0.0
    # healthy early life barely exceeds the limits
    early = (rank > mon.baseline_cycles) & (rank < 60)
    assert s["exceed"][early].mean() < 0.02


def test_run_rule_needs_consecutive_exceedances_and_resets_per_engine():
    exceed = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1], bool)
    units = np.array([1, 1, 1, 1, 1, 1, 1, 2, 2, 2])
    out = run_rule(exceed, units, persistence=3)
    np.testing.assert_array_equal(out, [0, 0, 0, 0, 0, 1, 1, 0, 0, 1])


def test_detection_report_counts_misses_and_early_alarms():
    units = np.array([1, 1, 2, 2, 3, 3])
    rul = np.array([200, 199, 50, 49, 10, 9])
    alarm = np.array([1, 1, 0, 1, 0, 0], bool)
    r = detection_report(alarm, units, rul)
    assert r["detected"] == 2 / 3
    assert r["early_alarm_rate"] == 0.5
    none = detection_report(np.zeros(6, bool), units, rul)
    assert none["detected"] == 0 and np.isnan(none["median_rul_at_alarm"])
