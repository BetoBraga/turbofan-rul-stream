# turbofan-rul-stream

[![CI](https://github.com/BetoBraga/turbofan-rul-stream/actions/workflows/ci.yml/badge.svg)](https://github.com/BetoBraga/turbofan-rul-stream/actions/workflows/ci.yml)

Streaming predictive maintenance for a fleet of turbofan engines. Telemetry flows through
Kafka (Redpanda) one cycle at a time. A stateful scorer estimates each engine's
**remaining useful life (RUL) with a calibrated interval** and its **probability of failing
within the next 20 cycles**, and runs a **multivariate health monitor** that raises an alarm
long before failure. Everything is observable in Prometheus and Grafana and runs with one
`docker compose up`.

The data is NASA's C-MAPSS run-to-failure simulation, the standard prognostics benchmark.
The problem has the same shape as life management of any component with a limited allocation,
such as a racing power unit or gearbox: noisy multichannel telemetry, operating conditions
that move the sensors more than wear does, a hard cost for predicting failure too late, and
decisions that have to be made while the data is still arriving.

![Grafana dashboard during a live replay](docs/figures/grafana_dashboard.png)

## What is in here

| Piece | What it does | Where |
|---|---|---|
| Regime normalisation | Clusters the 3 operating settings (6 flight conditions in FD002/FD004) and standardises every sensor within its regime | `preprocessing.py` |
| Causal window features | Last value, mean, std and least-squares slope over the last 30 cycles, from one function shared by training and serving | `features.py` |
| Gradient boosting | Point RUL plus 10th and 90th percentile quantile models | `models/gbm.py` |
| Weibull AFT survival model | Written from the likelihood with an analytic gradient. The RUL cap becomes **right censoring**, so the model returns a full distribution and `P(failure within h cycles)` | `models/survival.py` |
| CNN + GRU | Temporal convolutions and a GRU over the raw window, with Monte Carlo dropout | `models/deep.py` |
| Conformal calibration | Split conformalised quantile regression on held-out engines, so the stated 80% interval actually covers about 80% | `models/conformal.py` |
| Health monitor | PCA on deviations from each engine's own baseline, with Hotelling T² and SPE/Q control limits and a run rule | `anomaly.py` |
| Stream scorer | Per-engine bounded state, micro-batched inference, de-duplication, alerts on state change, Prometheus metrics | `streaming/scorer.py` |
| Kafka plumbing | Idempotent producer, manual commits after flush (at-least-once), poison-message handling, consumer lag | `streaming/bus.py`, `streaming/service.py` |
| Replay producer | Replays a fleet as live traffic: engines enter service staggered and report at a fixed rate, keyed by engine | `streaming/producer.py` |
| Stack | Redpanda, Redpanda Console, trainer, 2 scorer replicas in one consumer group, Prometheus, provisioned Grafana | `docker-compose.yml`, `deploy/` |

## Architecture

```mermaid
flowchart LR
    P["replay producer<br/>(C-MAPSS fleet)"] -- "engine.telemetry<br/>6 partitions, key = engine" --> K[(Redpanda)]
    K --> S1["scorer replica 1"]
    K --> S2["scorer replica 2"]
    S1 & S2 -- "engine.rul" --> K
    S1 & S2 -- "engine.alerts" --> K
    T["trainer (one-shot)"] -- "model bundle" --> S1 & S2
    S1 & S2 -- "/metrics" --> PR[(Prometheus)] --> G[Grafana]
    K --> C[Redpanda Console]
```

Keying by engine puts every cycle of an engine in one partition, so its order is preserved
and exactly one scorer replica owns its state. Adding replicas rebalances partitions across
the consumer group.

## Results

All numbers come from `rulstream benchmark` (seed 0, about 20 minutes on 4 CPU cores) and are
saved in `artifacts/results.json`. Each subset's training engines are split 80/20 by engine.
The 80% fit the models, and the 20% held-out engines, which also run to failure, are used for
early stopping, conformal calibration and evaluating the monitor. The official test set is
scored once. Following the literature, the RUL target and the test truth are capped at 125
cycles.

### RUL on the official test sets

| Subset | Conditions / faults | Model | RMSE | MAE | NASA score | 80% coverage (raw → conformal) | Interval width |
|---|---|---|---:|---:|---:|---:|---:|
| FD001 | 1 / 1 | **gbm** | **13.51** | 9.86 | 290 | 0.63 → 0.82 | 31.6 |
| | | cnn_gru | 14.38 | 10.84 | 475 | 0.45 → 0.80 | 29.2 |
| | | weibull_aft | 19.58 | 13.62 | 1060 | 0.88 → 0.88 | 41.7 |
| FD002 | 6 / 1 | **gbm** | **12.46** | 9.01 | 694 | 0.82 → 0.86 | 30.5 |
| | | cnn_gru | 14.72 | 10.33 | 1211 | 0.51 → 0.89 | 36.9 |
| | | weibull_aft | 17.60 | 11.53 | 2637 | 0.92 → 0.92 | 45.8 |
| FD003 | 1 / 2 | **gbm** | **11.06** | 7.73 | 218 | 0.64 → 0.71 | 23.4 |
| | | cnn_gru | 11.58 | 8.20 | 260 | 0.56 → 0.88 | 28.1 |
| | | weibull_aft | 20.56 | 13.58 | 4459 | 0.85 → 0.85 | 37.3 |
| FD004 | 6 / 2 | **gbm** | **13.42** | 8.91 | 812 | 0.72 → 0.78 | 31.1 |
| | | cnn_gru | 15.03 | 10.23 | 1325 | 0.52 → 0.79 | 28.7 |
| | | weibull_aft | 24.24 | 16.44 | 8068 | 0.89 → 0.89 | 51.6 |

The NASA score is the PHM08 challenge metric, which penalises late predictions exponentially
more than early ones (lower is better).

![Test set predictions with calibrated intervals](docs/figures/test_scatter_FD001.png)

### Health monitor

Validation engines are held out and run to failure, so the warning time is exact. Test
engines stop before failure, so only those within 50 cycles of it are expected to alarm.

| Subset | Principal components | Validation engines alarmed | Median warning (cycles before failure) | 10th percentile warning | Alarms more than 150 cycles out | Test engines ≤ 50 cycles from failure alarmed |
|---|---:|---:|---:|---:|---:|---:|
| FD001 | 12 | 100% | 96 | 58 | 5% | 33 of 33 |
| FD002 | 11 | 100% | 70 | 47 | 8% | 88 of 88 |
| FD003 | 10 | 100% | 90 | 53 | 30% | 29 of 29 |
| FD004 | 12 | 100% | 96 | 45 | 14% | 79 of 80 |

![Control chart](docs/figures/control_chart_FD001.png)

![RUL trajectories with calibrated bands](docs/figures/trajectories_FD001.png)

### Streaming

* Throughput: about 7,700 cycles/s for a single scorer process on an in-memory log
  (`rulstream simulate`), with gradient boosting, the survival model and the monitor scoring
  every cycle.
* Parity: replaying a fleet through the scorer reproduces the batch prediction for every
  cycle to within 1e-3, and the latched alarms match exactly (`tests/test_scorer.py`).
* In the compose stack (2 replicas, 20 engines at 2 cycles/s, everything on one 4-core
  host): end-to-end latency from producer send to scored estimate p50 0.28 s and p99 0.93 s,
  scoring time per micro-batch p99 37 ms, consumer lag 0. Most of the end-to-end time is the
  scorer's 0.5 s poll window, which trades latency for larger batches.
* Against a real broker: the integration test runs produce, score, publish and consume
  through Redpanda in CI.

## What I found along the way

1. **Gradient boosting on good features beat the deep model on every subset.** The CNN+GRU
   reaches a training RMSE of about 10 but 14 to 15 on the test sets, while boosting on
   30-cycle summaries generalises better, even trained on 80% of the engines. With about 100
   to 250 training engines, the inductive bias of explicit slope and level features is worth
   more than learned filters. The deep model is kept because its intervals are useful once
   calibrated, and it is close on FD003.
2. **Raw intervals cannot be trusted; calibrated ones can.** MC dropout covered 45 to 56% for
   a nominal 80%, and quantile trees covered 63 to 82%. One conformal offset per model,
   estimated on held-out engines, brings most of them to between 0.78 and 0.89. FD003
   gradient boosting stays under (0.71), because 20 validation engines make a noisy
   calibration set.
3. **Censoring is the honest form of the RUL cap.** The point models are told that a healthy
   engine has exactly 125 cycles left. The survival model is told only that it has at least
   125 left, and that still yields a working `P(fail within 20 cycles)`. It is a linear AFT
   model, so its point accuracy trails the others. Its job is the probability, and its
   intervals are conservative (about 0.88 coverage).
4. **Each engine has to be its own baseline.** Comparing every engine with the fleet's
   healthy average raised 65% of FD001's alarms more than 150 cycles before failure, because
   manufacturing variation is larger than early wear. Subtracting each engine's own first 30
   cycles cut that to 5% on FD001 and still gave about 96 cycles of median warning.
   FD003, with its second fault mode (fan), still alarms early on 30% of engines.
5. **The dashboard caught a latency bug that the tests could not.** The first compose run
   showed p99 end-to-end latency above 10 seconds and growing consumer lag at only 40
   cycles/s. scikit-learn's tree predictor starts an OpenMP pool with one thread per core on
   every call, and on a host shared with the broker and the other replica that pool stalls
   on tiny micro-batches. Measured with 10 cycles per batch, p99 was 13.5 s with default
   threads and 11 ms single-threaded. The scorer now pins its thread pools to 1 and scales
   out with replicas instead. After the fix, the same stack runs at p99 0.93 s end to end with
   zero lag.

## Delivery semantics and failure handling

* **At-least-once.** Offsets are committed only after every output of a batch is flushed. A
  crash between scoring and commit replays the batch.
* **Idempotent per engine.** The scorer drops any cycle at or below the last one it saw for
  that engine, and every output is keyed by engine and carries its cycle, so downstream
  consumers can de-duplicate. A test simulates a crash before commit and checks that the
  redelivered records produce no duplicate estimates.
* **Poison messages** that fail to decode, or carry an unknown schema version, are logged and
  skipped rather than blocking the partition.
* **Cold start.** If a replica takes over an engine mid-life after a rebalance, estimates are
  flagged `complete_history=false` and the monitor stays off until a baseline exists. State
  is in memory by design, since a window is 30 cycles. A changelog topic for state is the
  next step if replays after a rebalance ever matter.
* **Alerts are latched.** `health_anomaly` and `rul_critical` fire once per engine, so an
  estimate that flickers around the threshold does not page twice.

## Quickstart

```bash
pip install -e ".[dev,deep]"      # or ".[kafka]" for just the streaming parts
rulstream download                # NASA Open Data Portal, Zenodo fallback; SHA-256 pinned
rulstream benchmark               # all subsets and models; writes artifacts/ and docs/figures/
rulstream simulate --bundle artifacts/FD001.pkl --split val   # broker-free end to end
```

The full stack, from a clean checkout:

```bash
docker compose up --build
# Grafana          http://localhost:3000  (dashboard "Turbofan fleet: streaming RUL")
# Redpanda Console http://localhost:8080  (topics engine.telemetry, engine.rul, engine.alerts)
# Prometheus       http://localhost:9090
```

The trainer downloads the data and fits FD001 on first start (about 30 s). The producer then
replays the 20 held-out engines at 2 cycles/s each, so within a few minutes you see estimates
converge to zero and alerts arrive. To run against your own broker:

```bash
rulstream score  --bundle artifacts/FD001.pkl --bootstrap broker:9092 --metrics-port 9108
rulstream replay --subset FD001 --split val --speed 5 --stagger 1 --bootstrap broker:9092
```

![Alerts topic in Redpanda Console](docs/figures/redpanda_alerts.png)

## Development

```bash
make check                        # ruff, ruff format, mypy, pytest
RULSTREAM_BOOTSTRAP=localhost:9092 pytest -m kafka   # with a local Redpanda
```

49 tests and 94% line coverage. They run on synthetic C-MAPSS-shaped fleets, so the suite
needs no download and finishes in about two minutes. They cover:

* recovery of known Weibull parameters, with and without censoring, and a finite-difference
  gradient check;
* conformal coverage reaching its target from an overconfident model;
* no leakage across engines in the windows, and exact slope features;
* stream and batch parity, crash-and-redeliver idempotency, cold starts and poison messages;
* the CLI end to end, and a real Kafka round trip.

CI runs on Python 3.11 to 3.13 against a Redpanda container, builds the Docker image and
validates the compose file. A weekly job downloads the real dataset, trains and replays it,
so a change in the upstream mirror shows up even when nobody pushes.

## Layout

```
src/rulstream/
  data.py            download + verify + parse C-MAPSS, labels, engine-level splits
  preprocessing.py   operating-regime normalisation
  features.py        causal windows and window features (shared by batch and stream)
  models/            gbm, survival (Weibull AFT), deep (CNN+GRU), conformal
  anomaly.py         PCA T²/SPE health monitor and detection metrics
  training.py        train, calibrate, evaluate; ModelBundle
  streaming/         schema, bus (in-memory + Kafka), producer, scorer, service, metrics
  report.py          figures and tables
  cli.py             rulstream download | train | benchmark | replay | score | simulate
deploy/              Prometheus scrape config, Grafana provisioning and dashboard
```

## Limitations

* C-MAPSS is a simulation with one or two fault modes. Real fleets add sensor dropouts,
  maintenance resets and censored histories. The survival likelihood already handles
  censoring, but nothing here has been tested on field data.
* The models are trained offline and loaded at start-up. Drift detection and shadow
  deployment of a retrained bundle are not implemented.
* The model bundle is a pickle. Load only bundles you built yourself.

## Data and references

* A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft
  Engine Run-to-Failure Simulation", PHM 2008. Dataset from the NASA Prognostics Center of
  Excellence data repository. It is downloaded at run time from the [NASA Open Data Portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), with a [Zenodo fallback](https://zenodo.org/records/15346912) referenced by NASA progpy. Both sources must match the pinned SHA-256 of CMAPSSData.zip; the dataset is not redistributed here.
* Y. Romano, E. Patterson and E. Candès, "Conformalized Quantile Regression", NeurIPS 2019.
* Y. Gal and Z. Ghahramani, "Dropout as a Bayesian Approximation", ICML 2016.
* J. E. Jackson, *A User's Guide to Principal Components*, Wiley, 1991 (T² and Q statistics).

MIT licensed. Author: Roberto Braga.
