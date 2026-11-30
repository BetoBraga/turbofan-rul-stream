import json

from typer.testing import CliRunner

from rulstream.cli import app
from tests.conftest import write_cmapss

runner = CliRunner()


def test_train_and_simulate_end_to_end(tmp_path, monkeypatch):
    write_cmapss(tmp_path / "cmapss")
    monkeypatch.setenv("RULSTREAM_DATA", str(tmp_path))
    out = tmp_path / "art"
    r = runner.invoke(
        app, ["train", "--subset", "FD002", "--models", "gbm,weibull_aft", "--out", str(out)]
    )
    assert r.exit_code == 0, r.output
    assert (out / "FD002.pkl").exists() and (out / "FD002.json").exists()
    r = runner.invoke(app, ["simulate", "--bundle", str(out / "FD002.pkl"), "--split", "val"])
    assert r.exit_code == 0, r.output
    summary = json.loads(r.output[r.output.index("{") :])
    assert summary["cycles"] > 0 and summary["engines"] > 0


def test_benchmark_writes_tables_and_figures(tmp_path, monkeypatch):
    write_cmapss(tmp_path / "cmapss")
    monkeypatch.setenv("RULSTREAM_DATA", str(tmp_path))
    out, figs = tmp_path / "art", tmp_path / "figs"
    r = runner.invoke(
        app,
        [
            "benchmark",
            "--subsets",
            "FD001",
            "--models",
            "gbm,weibull_aft",
            "--out",
            str(out),
            "--figures",
            str(figs),
        ],
    )
    assert r.exit_code == 0, r.output
    assert "| FD001 | gbm |" in (out / "results.md").read_text()
    assert len(list(figs.glob("*.png"))) == 3


def test_unknown_model_is_a_usage_error(tmp_path):
    r = runner.invoke(app, ["train", "--models", "svm", "--out", str(tmp_path)])
    assert r.exit_code != 0
