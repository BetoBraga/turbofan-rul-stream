import pickle

import pytest

from rulstream.training import ModelBundle, write_results


def test_results_have_every_section(results):
    assert set(results["models"]) == {"gbm", "weibull_aft"}
    for m in results["models"].values():
        assert {"rmse", "mae", "nasa_score", "coverage_80"} <= set(m["test"])
        assert m["test"]["rmse"] < 30
    assert results["monitor"]["validation"]["detected"] > 0.8
    assert results["meta"]["val_engines"] == 6


def test_bundle_roundtrip(bundle, tmp_path, subset):
    path = tmp_path / "b.pkl"
    bundle.save(path)
    loaded = ModelBundle.load(path)
    assert loaded.sensors == bundle.sensors and loaded.primary == "gbm"
    (tmp_path / "x.pkl").write_bytes(pickle.dumps({"not": "a bundle"}))
    with pytest.raises(TypeError):
        ModelBundle.load(tmp_path / "x.pkl")


def test_write_results(tmp_path, results):
    write_results(results, tmp_path / "r" / "out.json")
    assert (tmp_path / "r" / "out.json").read_text().startswith("{")
