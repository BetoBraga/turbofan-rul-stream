import numpy as np
import pytest

from rulstream import metrics


def test_nasa_score_penalises_late_more_than_early():
    late = metrics.nasa_score(np.array([50]), np.array([60]))
    early = metrics.nasa_score(np.array([50]), np.array([40]))
    assert late == pytest.approx(np.e - 1)
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late > early
    assert metrics.nasa_score(np.array([1, 2]), np.array([1, 2])) == 0


def test_report_includes_interval_metrics():
    y = np.array([10.0, 20, 30, 40])
    r = metrics.report(y, y + 1, y - 5, y + [5, 5, -2, 5])
    assert r["rmse"] == 1 and r["mae"] == 1
    assert r["coverage_80"] == 0.75
    assert r["interval_width"] == pytest.approx(8.25)
    assert "coverage_80" not in metrics.report(y, y)
