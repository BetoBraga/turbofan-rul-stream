import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_deep_model_trains_and_samples_intervals(subset):
    from rulstream.features import build_windows
    from rulstream.models.deep import DeepRUL
    from rulstream.preprocessing import RegimeNormalizer

    n = RegimeNormalizer().fit(subset.train)
    tr = n.transform(subset.train)
    X, c = build_windows(tr, n.sensors_)
    y = tr["rul"].to_numpy()
    m = DeepRUL(epochs=3, hidden=16, mc_samples=8, patience=1).fit(
        X, c, y, X[:200], c[:200], y[:200]
    )
    p = m.predict(X[:50], c[:50])
    assert p.rul.shape == (50,)
    assert (p.lower <= p.rul).all() and (p.rul <= p.upper).all()
    assert len(m.history_) >= 1 and "val_rmse" in m.history_[0]
    # deterministic given the seed
    np.testing.assert_allclose(m.predict(X[:5], c[:5]).rul, m.predict(X[:5], c[:5]).rul)
