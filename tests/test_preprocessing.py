import numpy as np

from rulstream.preprocessing import RegimeNormalizer
from tests.conftest import make_fleet


def test_single_regime_detected_and_constant_sensors_dropped():
    df = make_fleet(6)
    n = RegimeNormalizer().fit(df)
    assert n.n_regimes_ == 1
    assert "s1" not in n.sensors_ and "s2" in n.sensors_
    assert len(n.sensors_) == 15


def test_six_regimes_are_normalised_separately():
    df = make_fleet(10, regimes=6)
    n = RegimeNormalizer().fit(df)
    assert n.n_regimes_ == 6
    out = n.transform(df)
    for _, g in out.groupby("regime"):
        np.testing.assert_allclose(g[n.sensors_].mean().to_numpy(), 0, atol=1e-8)
        np.testing.assert_allclose(g[n.sensors_].std(ddof=0).to_numpy(), 1, atol=1e-8)
    # Raw sensors jump between regimes by tens of units; normalised ones do not.
    assert out[n.sensors_].abs().max().max() < 15


def test_regime_ids_are_stable_across_seeds():
    df = make_fleet(10, regimes=6)
    a = RegimeNormalizer(seed=0).fit(df)
    b = RegimeNormalizer(seed=7).fit(df)
    np.testing.assert_allclose(a.centers_, b.centers_, atol=1e-6)


def test_transform_array_matches_frame_transform():
    df = make_fleet(4, regimes=6)
    n = RegimeNormalizer().fit(df)
    frame = n.transform(df)[n.sensors_].to_numpy()
    arr = n.transform_array(
        df[["setting_1", "setting_2", "setting_3"]].to_numpy(), df[n.sensors_].to_numpy()
    )
    np.testing.assert_allclose(frame, arr)
