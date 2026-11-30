"""Command line interface: ``rulstream --help``."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import typer

from rulstream.config import SUBSETS

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


def _single_threaded_inference() -> None:
    """Pin BLAS/OpenMP pools to one thread for the low-latency scoring path.

    Scoring runs many small micro-batches. With OpenMP's default of one thread per core,
    scikit-learn's tree predictor spends its time waking and spinning a pool that has almost
    nothing to do, and on a busy host that shows up as multi-second p99 stalls (measured:
    p99 13.5 s at 10 cycles per batch, versus 11 ms single threaded). Scale out with replicas
    in the consumer group instead.
    """
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


ARTIFACTS = Path("artifacts")


def _models(spec: str) -> tuple[str, ...]:
    from rulstream.training import MODEL_NAMES

    names = tuple(s.strip() for s in spec.split(",") if s.strip())
    unknown = set(names) - set(MODEL_NAMES)
    if unknown:
        raise typer.BadParameter(f"unknown model(s) {sorted(unknown)}; choose from {MODEL_NAMES}")
    return names


@app.command()
def download(
    dest: Path | None = typer.Option(None, help="Defaults to $RULSTREAM_DATA/cmapss"),
) -> None:
    """Fetch C-MAPSS from the NASA PCoE mirror and verify its SHA-256."""
    from rulstream.data import download as fetch

    typer.echo(f"data in {fetch(dest)}")


@app.command()
def train(
    subset: str = typer.Option("FD001", help=f"One of {', '.join(SUBSETS)}"),
    models: str = typer.Option("gbm,weibull_aft,cnn_gru", help="Comma separated"),
    out: Path = typer.Option(ARTIFACTS),
    seed: int = 0,
) -> None:
    """Train, calibrate and evaluate; writes ``<out>/<subset>.pkl`` and ``<subset>.json``."""
    from rulstream.data import download as fetch
    from rulstream.data import load_subset
    from rulstream.training import train_and_evaluate, write_results

    data = load_subset(subset, fetch())
    bundle, results = train_and_evaluate(data, _models(models), seed=seed, log=typer.echo)
    bundle.save(out / f"{subset}.pkl")
    write_results(results, out / f"{subset}.json")
    typer.echo(json.dumps({k: v["test"] for k, v in results["models"].items()}, indent=2))


@app.command()
def benchmark(
    subsets: str = typer.Option(",".join(SUBSETS)),
    models: str = typer.Option("gbm,weibull_aft,cnn_gru"),
    out: Path = typer.Option(ARTIFACTS),
    figures: Path = typer.Option(Path("docs/figures")),
    seed: int = 0,
) -> None:
    """Run every subset, write ``results.json``, ``results.md`` and the README figures."""
    from rulstream import report
    from rulstream.data import download as fetch
    from rulstream.data import load_subset
    from rulstream.training import train_and_evaluate, write_results

    root = fetch()
    figures.mkdir(parents=True, exist_ok=True)
    all_results = []
    for name in (s.strip() for s in subsets.split(",")):
        data = load_subset(name, root)
        bundle, results = train_and_evaluate(data, _models(models), seed=seed, log=typer.echo)
        bundle.save(out / f"{name}.pkl")
        write_results(results, out / f"{name}.json")
        all_results.append(results)
        for fig in (report.trajectories, report.control_chart, report.test_scatter):
            typer.echo(f"  wrote {fig(bundle, data, figures)}")
    (out / "results.json").write_text(json.dumps(all_results, indent=2) + "\n")
    report.write_tables(all_results, out / "results.md")
    typer.echo((out / "results.md").read_text())


@app.command()
def replay(
    subset: str = typer.Option("FD001"),
    split: str = typer.Option("val", help="val: held-out run-to-failure engines; test; train"),
    bootstrap: str = typer.Option("localhost:9092", envvar="RULSTREAM_BOOTSTRAP"),
    speed: float = typer.Option(2.0, help="Cycles per second per engine; 0 = as fast as possible"),
    stagger: float = typer.Option(3.0, help="Seconds between engines entering service"),
    engines: int = typer.Option(0, help="Only the first N engines (0 = all)"),
    seed: int = 0,
) -> None:
    """Publish a fleet to ``engine.telemetry`` as if it were flying now."""
    from rulstream.data import download as fetch
    from rulstream.data import load_subset, split_units
    from rulstream.streaming.bus import KafkaSink
    from rulstream.streaming.producer import replay as run

    data = load_subset(subset, fetch())
    frames = {"train": data.train, "test": data.test, "val": split_units(data.train, seed=seed)[1]}
    if split not in frames:
        raise typer.BadParameter("split must be val, test or train")
    df = frames[split]
    if engines:
        keep = sorted(df["unit"].unique())[:engines]
        df = df[df["unit"].isin(keep)]
    t0 = time.time()
    sent = run(df, KafkaSink(bootstrap), fleet=subset, speed=speed, stagger=stagger)
    typer.echo(f"sent {sent} cycles from {df['unit'].nunique()} engines in {time.time() - t0:.1f}s")


@app.command()
def score(
    bundle_path: Path = typer.Option(ARTIFACTS / "FD001.pkl", "--bundle"),
    bootstrap: str = typer.Option("localhost:9092", envvar="RULSTREAM_BOOTSTRAP"),
    group: str = typer.Option("rulstream-scorer"),
    model: str | None = typer.Option(None, help="Defaults to the bundle's primary model"),
    metrics_port: int = typer.Option(9108, help="Prometheus /metrics port; 0 disables"),
    max_messages: int = 500,
    idle_exit: float | None = typer.Option(None, help="Stop after this many idle seconds"),
) -> None:
    """Consume telemetry, publish RUL estimates and alerts, expose Prometheus metrics."""
    from prometheus_client import start_http_server

    from rulstream.streaming.bus import KafkaSink, KafkaSource
    from rulstream.streaming.metrics import ScorerMetrics
    from rulstream.streaming.schema import TELEMETRY_TOPIC
    from rulstream.streaming.scorer import StreamScorer
    from rulstream.streaming.service import run_forever
    from rulstream.training import ModelBundle

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _single_threaded_inference()
    bundle = ModelBundle.load(bundle_path)
    metrics = ScorerMetrics()
    metrics.limits.labels("t2").set(bundle.monitor.t2_limit_)
    metrics.limits.labels("spe").set(bundle.monitor.spe_limit_)
    if metrics_port:
        start_http_server(metrics_port, registry=metrics.registry)
    scorer = StreamScorer(bundle, model=model, metrics=metrics)
    stats = run_forever(
        KafkaSource(bootstrap, TELEMETRY_TOPIC, group),
        KafkaSink(bootstrap),
        scorer,
        metrics,
        max_messages=max_messages,
        idle_exit=idle_exit,
    )
    typer.echo(json.dumps(stats.__dict__))


@app.command()
def simulate(
    bundle_path: Path = typer.Option(ARTIFACTS / "FD001.pkl", "--bundle"),
    split: str = typer.Option("test"),
    partitions: int = 6,
    max_messages: int = 500,
) -> None:
    """Broker-free end-to-end run on an in-memory log; prints throughput and alerts."""
    from rulstream.data import download as fetch
    from rulstream.data import load_subset, split_units
    from rulstream.streaming.bus import InMemoryBus
    from rulstream.streaming.producer import replay as run
    from rulstream.streaming.schema import ALERTS_TOPIC, TELEMETRY_TOPIC
    from rulstream.streaming.scorer import StreamScorer
    from rulstream.streaming.service import LoopStats, run_once
    from rulstream.training import ModelBundle

    _single_threaded_inference()
    bundle = ModelBundle.load(bundle_path)
    data = load_subset(bundle.subset, fetch())
    df = data.test if split == "test" else split_units(data.train)[1]
    bus = InMemoryBus(partitions)
    run(df, bus, fleet=bundle.subset)
    consumer = bus.consumer(TELEMETRY_TOPIC)
    scorer = StreamScorer(bundle)
    stats = LoopStats()
    t0 = time.perf_counter()
    while run_once(consumer, bus, scorer, max_messages=max_messages, stats=stats):
        pass
    elapsed = time.perf_counter() - t0
    kinds: dict[str, int] = {}
    for m in bus.messages(ALERTS_TOPIC):
        k = json.loads(m.value)["kind"]
        kinds[k] = kinds.get(k, 0) + 1
    typer.echo(
        json.dumps(
            {
                "cycles": stats.consumed,
                "engines": len(scorer.state),
                "seconds": round(elapsed, 2),
                "cycles_per_second": round(stats.consumed / elapsed),
                "alerts": kinds,
            },
            indent=2,
        )
    )


if __name__ == "__main__":  # pragma: no cover
    app()
