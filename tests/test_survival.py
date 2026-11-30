import numpy as np
from scipy.optimize import check_grad

from rulstream.models.survival import WeibullAFT, WeibullRUL


def _weibull_data(n=4000, seed=0, censor_at=None):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 2))
    beta = np.array([3.0, 0.5, -0.3])
    k = 2.5
    lam = np.exp(beta[0] + Z @ beta[1:])
    t = lam * rng.weibull(k, n)
    event = np.ones(n)
    if censor_at is not None:
        event = (t < censor_at).astype(float)
        t = np.minimum(t, censor_at)
    return Z, t, event, beta, k


def test_gradient_matches_finite_differences():
    Z, t, e, *_ = _weibull_data(200, censor_at=25)
    m = WeibullAFT(l2=0.01)
    Z1 = np.hstack([np.ones((len(Z), 1)), Z])
    theta = np.array([2.0, 0.1, 0.1, 0.3])
    err = check_grad(lambda th: m._nll(th, Z1, t, e)[0], lambda th: m._nll(th, Z1, t, e)[1], theta)
    assert err < 1e-5


def test_recovers_parameters_without_and_with_censoring():
    for censor in (None, 25.0):
        Z, t, e, beta, k = _weibull_data(censor_at=censor)
        if censor:
            assert 0.2 < 1 - e.mean() < 0.6  # a real share is censored
        m = WeibullAFT(l2=0.0).fit(Z, t, e)
        assert m.converged_
        np.testing.assert_allclose(m.coef_, beta, atol=0.06)
        assert abs(m.shape_ - k) < 0.15


def test_ignoring_censoring_would_bias_low():
    Z, t, e, *_ = _weibull_data(censor_at=20.0)
    naive = WeibullAFT(l2=0).fit(Z, t, np.ones_like(e))
    proper = WeibullAFT(l2=0).fit(Z, t, e)
    assert naive.coef_[0] < proper.coef_[0] - 0.1


def test_quantile_and_cdf_are_inverse():
    Z, t, e, *_ = _weibull_data(500)
    m = WeibullAFT().fit(Z, t, e)
    q = m.quantile(Z[:5], 0.3)
    np.testing.assert_allclose(m.cdf(Z[:5], q), 0.3)


def test_rul_wrapper_orders_interval_and_gives_failure_probability(subset):
    from rulstream.features import build_windows
    from rulstream.preprocessing import RegimeNormalizer

    n = RegimeNormalizer().fit(subset.train)
    tr = n.transform(subset.train)
    X, c = build_windows(tr, n.sensors_)
    m = WeibullRUL().fit(X, c, tr["rul_true"].to_numpy())
    p = m.predict(X, c)
    assert (p.lower <= p.rul).all() and (p.rul <= p.upper).all()
    assert p.p_fail is not None
    near = tr["rul_true"].to_numpy() < 10
    assert p.p_fail[near].mean() > 0.5 > p.p_fail[tr["rul_true"].to_numpy() > 80].mean()
