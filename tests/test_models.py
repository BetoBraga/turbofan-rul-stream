import numpy as np
import pytest

from rulstream.features import build_windows
from rulstream.metrics import coverage, rmse
from rulstream.models import GradientBoostingRUL, Prediction
from rulstream.models.conformal import ConformalCalibrator, cuts_per_engine
from rulstream.preprocessing import RegimeNormalizer
from rulstream.training import make_model


@pytest.fixture(scope="module")
def windows(subset):
    n = RegimeNormalizer().fit(subset.train)
    tr, te = n.transform(subset.train), n.transform(subset.test)
    return build_windows(tr, n.sensors_), build_windows(te, n.sensors_), tr, te


def test_gbm_learns_degradation(windows):
    (X, c), (Xt, ct), tr, te = windows
    m = GradientBoostingRUL().fit(X, c, tr["rul"].to_numpy())
    p = m.predict(Xt, ct)
    assert rmse(te["rul"].to_numpy(), p.rul) < 20
    assert (p.lower <= p.rul).all() and (p.rul <= p.upper).all()
    assert p.rul.min() >= 0 and p.rul.max() <= 125


def test_conformal_reaches_target_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(50, 10, 4000)
    point = y + rng.normal(0, 5, 4000)
    narrow = Prediction(rul=point, lower=point - 1, upper=point + 1)  # badly overconfident
    cal = ConformalCalibrator(alpha=0.2, cap=1000).fit(
        Prediction(narrow.rul[:2000], narrow.lower[:2000], narrow.upper[:2000]), y[:2000]
    )
    out = cal.apply(Prediction(narrow.rul[2000:], narrow.lower[2000:], narrow.upper[2000:]))
    assert coverage(y[:2000], narrow.lower[:2000], narrow.upper[:2000]) < 0.3
    assert 0.77 < coverage(y[2000:], out.lower, out.upper) < 0.84
    assert cal.q_ > 0


def test_cuts_per_engine_weights_engines_equally():
    units = np.repeat([1, 2, 3], [100, 10, 3])
    idx = cuts_per_engine(units, per_engine=5)
    counts = np.bincount(units[idx])
    assert counts[1] == 5 and counts[2] == 5 and counts[3] == 3


def test_make_model_rejects_unknown():
    with pytest.raises(ValueError):
        make_model("svm")
