# v2 Arm 1 test, and the v1.1 versus v2.1 decision

The Arm 1 out-of-sample (test-period) run of STGNN v2, and the three tables that choose between
v1.1 and v2.1. Arms 4 and 5 are not part of that choice.

**Decision: execute v2.1 next.** On the registered comparison with the six benchmarks, v2's
standing improves on v1's at h=3: v2 beats the matched random walk (win, p = 0.075 and 0.065)
where v1 did not (inconclusive, p = 0.13), and v2 no longer loses to SARIMA (inconclusive,
p = 0.11 and 0.13) where v1 lost (p = 0.076). That h=3 pattern is why v2.1 was chosen; the direct
v2-vs-v1 test is inconclusive at every horizon and does not show v2 is better. h=1 has the same
shape as v1: a win against the random walk and a loss to SARIMA. The h=6 gate fails in both
cases, as it did for v1. That direct test is a second pass, not the registered gate.

| Field | Value |
|---|---|
| Run | `v2-test-arm1-r2`, stopped on purpose during the XGBoost cell |
| Code | `e1f812736151e580bb3a0852209974be0ee329e6` (includes #242) |
| Image | `abacus-gpu:e1f812736151-886bd720a318` |
| Hardware | Vast instance 64145711, one RTX 5090, driver 580.95.05, Torch 2.8.0+cu128 |
| Period | test, 2010-01 to 2025-12, Arm 1, both cases, five seeds |
| STGNN fits | 2,560 on CUDA, 1,695 s of fitting, mean 2.53 s, 4 workers |
| Panel | `root/panels/stgnn-v2`, 1,528 rows, freeze digest `26e765a47ea48a86…ff3ef20` |
| MASE scales | `2a6d96391981f13b…fd842f02`, the same digest as the v1 Arm 1 panel |
| h=6 gate | fail, both cases |

`r2` is the second attempt: `r1` (`v2-test-arm1`, code `f04bc0dc`) stopped after 2,374 s with a
`FreezeViolation`, because the v1 freeze checker did not recognise the v2 variant.

## What happened

The notebook was launched with `ABACUS_6A_FULL=1`, `ABACUS_6A_PERIOD=test`, `ABACUS_6A_DEVICE=cuda`,
`ABACUS_6A_WORKERS=4`, `ABACUS_6A_NETWORK=v2` and `ABACUS_6A_ROOT=/outputs/v2-test-arm1-r2/root`,
against the v2 validation freeze and the v1 freeze at `verification/6a-freeze/freeze.json`.

1. The STGNN fits finished. Cell 59 (6a.EXE) took 1,992.5 s and wrote 2,560 fits, `ensemble.csv`,
   `root/timing.json` and the `stgnn-v2` panel. The panel's `freeze_digest` is the v2 freeze.
2. SARIMA (cell 62) then took 5,534 s. On this host the re-tune picks S4, S1, S2, S1. The v2 freeze,
   and the v1 Arm 1 run, have S4, S4, S3, S3. That is issue #241: SARIMA is not reproducible across
   hosts. The run's own `root/benchmarks/freeze.json` holds this mismatched SARIMA, so it is not in
   this record.
3. The feature snapshot (cell 63) took 269 s. XGBoost (cell 64) started at 03:28 UTC and was still
   in its first candidates when the run was stopped at 13:45 UTC. The same cell took about 12 minutes
   in the v2 bundle on this same box, and about 9 minutes in the v1 Arm 1 test. A sample of the live
   process showed one thread, about 95% of its time in the kernel, and about 0.05 s per tree, roughly
   40 times the bundle's rate. `OMP_NUM_THREADS=1` is set in the image and was set for the fast bundle
   too, and the v1 test also ran on CUDA, so neither the pin nor the GPU explains it. The cause was
   not found. A fresh process running the same code on this box was fast.
4. The 15-hour cap lived in the wrapper `serve_notebook.py`, not in the notebook. Stopping that
   wrapper (and only that process) removed the cap and left the container running. Because the
   wrapper never exited, it never wrote `run/timing.json`. There is no run-level timing file.
5. The benchmark numbers do not depend on the graph, and the v1 Arm 1 benchmark winners in
   `verification/6a-arm1-oos/root` are the v2 freeze's own twelve rows (bridge B1/B1/B5/B1, SARIMA
   S4/S4/S3/S3, XGBoost X12/X4/X5/X2). #242, which scores GATE-A from a recorded root, was merged
   before this release and is an ancestor of `e1f81273`. The tables below were produced by running
   the notebook's own scoring cells (`crosscheck/score.py`) with `ABACUS_BENCH_ROOT` pointed at that
   v1 root and `ABACUS_6B_ROOT` pointed at this run. The replay check accepted the recorded cheap
   benchmarks within 1e-12, and both panels use the same MASE scales. Nothing was refitted for the
   tables.
6. A separate refit on this box (`crosscheck/run_bench.py`, 40 workers, 772 s) was a check, not an
   input. `run_bench.py` itself checks only the bridge and SARIMA freeze records. The forecast
   comparison below is a separate check of the refit's persisted benchmark panel against the v1
   panel (`crosscheck/compare_benchmarks.py`; its output is `crosscheck/compare_benchmarks.log`).
   XGBoost's test forecasts matched v1 on all 768 rows, and its winners are the registered ones
   (X12, X4, X5, X2). Bridge matched within 3e-14 (764 rows compared, 4 unscored). Random walk,
   Atkeson–Ohanian and seasonal naive matched exactly. SARIMA did not, at any horizon: the refit
   picks S4, S1, S2, S1, the same winners this run wrote, and `run_bench.py`'s own check matched
   that run freeze to the last digit. The refit was not used for the tables. Its freeze is
   `crosscheck/benchmarks/freeze.json` and its log is `crosscheck/bench.log`.
7. After the tables were saved, the container was stopped with SIGTERM during cell 64. The log line
   is `received SIGTERM; saved the notebook as far as it got and stopped`. The Vast instance was
   left running. The executed notebook is not tracked.

## Median MASE, test (lower is better)

Own scored rows. Case 1 is `cpi_only`, case 2 is `forecast_all`. Required origins are 192 at every
horizon. Paired origins are 189, 188, 185 and 179 at h=1, 3, 6 and 12.

| | h=1 | h=3 | h=6 | h=12 |
|---|---|---|---|---|
| STGNN v2, case 1 | 0.474 | 0.429 | 0.527 | 0.656 |
| STGNN v2, case 2 | 0.483 | 0.448 | 0.526 | 0.656 |
| Matched random walk | 0.819 | 0.792 | 0.714 | 0.575 |
| Atkeson–Ohanian | 0.606 | 0.509 | 0.475 | 0.575 |
| Seasonal naive | 0.576 | 0.435 | 0.413 | 0.575 |
| Bridge | 0.609 | 0.467 | 0.392 | 0.727 |
| SARIMA | 0.441 | 0.353 | 0.415 | 0.548 |
| XGBoost | 0.544 | 0.377 | 0.454 | 0.615 |

## Giacomini–White, STGNN v2 against the six benchmarks, test

A cell is the verdict and the p-value. Win or loss means significant at α = 0.10; inc means not
significant. z < 0 means STGNN v2 has the lower squared loss. h=12 is descriptive and inconclusive:
it cannot gate, and no h=12 cell is significant. The cell shows the verdict the same rule would
give, with "(desc)".

| Row | Matched RW | AO | Seasonal naive | Bridge | SARIMA | XGBoost |
|---|---|---|---|---|---|---|
| Case 1, h=1 | win 0.025 | inc 0.53 | inc 0.77 | inc 0.49 | loss 0.058 | inc 0.45 |
| Case 2, h=1 | win 0.023 | inc 0.56 | inc 0.73 | inc 0.48 | loss 0.072 | inc 0.49 |
| Case 1, h=3 | win 0.075 | inc 0.41 | inc 0.58 | inc 0.65 | inc 0.11 | inc 0.45 |
| Case 2, h=3 | win 0.065 | inc 0.44 | inc 0.60 | inc 0.62 | inc 0.13 | inc 0.50 |
| Case 1, h=6 | inc 1.00 | inc 0.33 | inc 0.38 | inc 0.87 | inc 0.17 | inc 0.22 |
| Case 2, h=6 | inc 0.99 | inc 0.34 | inc 0.39 | inc 0.80 | inc 0.17 | inc 0.23 |
| Case 1, h=12 | inc 0.16 (desc) | inc 0.16 (desc) | inc 0.16 (desc) | inc 0.37 (desc) | inc 0.18 (desc) | inc 0.48 (desc) |
| Case 2, h=12 | inc 0.16 (desc) | inc 0.16 (desc) | inc 0.16 (desc) | inc 0.37 (desc) | inc 0.18 (desc) | inc 0.48 (desc) |

| Row | Matched RW | AO | Seasonal naive | Bridge | SARIMA | XGBoost |
|---|---|---|---|---|---|---|
| Case 1, h=1 | −2.35 | +0.64 | −0.30 | −0.70 | +1.97 | +0.77 |
| Case 2, h=1 | −2.39 | +0.60 | −0.35 | −0.72 | +1.87 | +0.70 |
| Case 1, h=3 | −1.87 | +0.85 | +0.57 | −0.47 | +1.69 | +0.78 |
| Case 2, h=3 | −1.94 | +0.80 | +0.54 | −0.50 | +1.56 | +0.70 |
| Case 1, h=6 | +0.00 | +1.04 | +0.92 | −0.18 | +1.50 | +1.32 |
| Case 2, h=6 | −0.02 | +1.02 | +0.91 | −0.26 | +1.47 | +1.29 |
| Case 1, h=12 | +1.68 | +1.68 | +1.68 | +1.01 | +1.57 | +0.79 |
| Case 2, h=12 | +1.68 | +1.68 | +1.68 | +1.01 | +1.58 | +0.79 |

At h=12 the matched random walk, Atkeson–Ohanian and seasonal naive are the same forecast, so those
three cells match. No h=12 cell would be significant even if h=12 could gate. The h=6 gate is fail
for both cases (`results/h6-gate.csv`).

The v1 Arm 1 table, for comparison:

| Row | Matched RW | AO | Seasonal naive | Bridge | SARIMA | XGBoost |
|---|---|---|---|---|---|---|
| Case 1, h=1 | win 0.010 | inc 0.63 | inc 0.66 | inc 0.41 | loss 0.086 | inc 0.61 |
| Case 2, h=1 | win 0.010 | inc 0.62 | inc 0.68 | inc 0.42 | loss 0.083 | inc 0.60 |
| Case 1, h=3 | inc 0.13 | inc 0.32 | inc 0.44 | inc 0.91 | loss 0.076 | inc 0.34 |
| Case 2, h=3 | inc 0.13 | inc 0.32 | inc 0.44 | inc 0.91 | loss 0.076 | inc 0.34 |
| Case 1, h=6 | inc 0.96 | inc 0.33 | inc 0.38 | inc 0.78 | inc 0.18 | inc 0.25 |
| Case 2, h=6 | inc 0.97 | inc 0.32 | inc 0.37 | inc 0.80 | inc 0.18 | inc 0.25 |
| Case 1, h=12 | desc 0.16 | desc 0.16 | desc 0.16 | desc 0.37 | desc 0.18 | desc 0.48 |
| Case 2, h=12 | desc 0.16 | desc 0.16 | desc 0.16 | desc 0.37 | desc 0.18 | desc 0.48 |

## v2 Arm 1 against v1 Arm 1, test

Computed from the two saved panels on their shared origins. z < 0 means v2 has the lower squared
loss. h=12 is descriptive and inconclusive.

| Row | MASE v2 | MASE v1 | GW z | GW p | Verdict |
|---|---|---|---|---|---|
| Case 1, h=1 | 0.474 | 0.489 | +0.45 | 0.66 | inc |
| Case 2, h=1 | 0.483 | 0.493 | +0.28 | 0.78 | inc |
| Case 1, h=3 | 0.429 | 0.411 | −0.98 | 0.34 | inc |
| Case 2, h=3 | 0.448 | 0.411 | −1.06 | 0.31 | inc |
| Case 1, h=6 | 0.527 | 0.449 | +0.32 | 0.76 | inc |
| Case 2, h=6 | 0.526 | 0.453 | +0.15 | 0.89 | inc |
| Case 1, h=12 | 0.656 | 0.653 | −0.99 | 0.38 | inc (desc) |
| Case 2, h=12 | 0.656 | 0.646 | −0.85 | 0.45 | inc (desc) |

No difference is significant. Median MASE is slightly better for v2 at h=1, worse at h=3, worse at
h=6 (0.53 against 0.45) and about level at h=12. These MASE figures are medians over the origins
both panels share, which is why the h=3 case-1 figure here (0.429) matches the benchmark table
while the comparison can still point the other way: MASE is a median of scaled errors, and
Giacomini–White tests mean squared loss.

## Files

- `root/`: the run's `ABACUS_6A_ROOT` without `benchmarks/`. `panels/stgnn-v2/` is what the tables
  read. `ensemble.csv`, `timing.json` and `device_class.json` are the notebook's. Each fit is one
  directory under `cpi_only/arm1/` or `forecast_all/arm1/` with `forecasts.json`, `manifest.json`
  and `outputs.npz`.
- `run/`: `notebook.log` (through the SIGTERM), `run.log` and `nvidia-smi.csv`. No `timing.json`.
- `results/`: the three tables as CSV (`median-mase-test.csv`, `gw-test.csv`,
  `stgnn-v2-vs-benchmarks-test.csv`, `v2-vs-v1-arm1-test.csv`), `h6-gate.csv`, the scoring log, and
  `resultsofv2vsbenchamrksandv1.md` (the readout these tables were first reported from).
- `crosscheck/`: `score.py` and `run_bench.py`, the refit log, the refit freeze, and
  `compare_benchmarks.py` with its log (the forecast comparison in step 6). `score.py` and
  `run_bench.py` execute the notebook export's own cells. They are the record of how the tables
  and the refit were produced. They are not part of the notebook.
