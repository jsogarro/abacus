# v2 Arm 1 test results: STGNN v2 vs the six benchmarks, and v2 vs v1

Produced 2026-12-06 (UTC 13:12) on Vast instance 64145711 (RTX 5090 host), code commit
`e1f812736151e580bb3a0852209974be0ee329e6`, test period 2010-01 to 2025-12, Arm 1.

- Case 1 = `cpi_only`, Case 2 = `forecast_all`.
- Required origins per case and horizon: 192. Paired origins: 189 (h=1), 188 (h=3), 185 (h=6), 179 (h=12).
- h=6 is the registered gate. h=12 is descriptive only: its p-values are reported but can never count as significant.

## Where the inputs come from

- **STGNN v2:** the panel written by the Arm 1 test run `v2-test-arm1-r2` (`root/panels/stgnn-v2`, 2560 fits). The
  scoring code verified it against the v2 freeze digest `26e765a4…`.
- **Benchmarks:** the recorded test panels of the v1 Arm 1 test (`verification/6a-arm1-oos/root`). All 12 of its
  benchmark winners (bridge B1/B1/B5/B1, SARIMA S4/S4/S3/S3, XGBoost X12/X4/X5/X2) equal the v2 freeze's benchmark rows,
  and benchmarks do not use the graph, so these are the freeze's own benchmark test forecasts. The notebook's replay
  check accepted them against the v2 freeze. Random walk, Atkeson–Ohanian and seasonal naive equal this code's own values
  within 1e-12, and both panels use the same MASE scales (`2a6d9639…`).
- **Cross-check, a full benchmark refit on this box** (40 cores, 12.9 minutes):
  - XGBoost: the same winners, and test forecasts identical to v1 on all 768 rows.
  - Bridge: identical within 3e-14.
  - Random walk, Atkeson–Ohanian, seasonal naive: identical.
  - SARIMA: re-tuning on this box picks S4/S1/S2/S1, not the freeze's S4/S4/S3/S3, and its forecasts differ by up to
    4.6 points even where the winner is the same. This is issue #241: SARIMA is not reproducible across hosts. The
    refit's SARIMA was therefore not used.

## Median MASE, test (lower is better)

| | h=1 | h=3 | h=6 | h=12 |
|---|---|---|---|---|
| STGNN v2, Case 1 (cpi_only) | 0.474 | 0.429 | 0.528 | 0.656 |
| STGNN v2, Case 2 (forecast_all) | 0.484 | 0.448 | 0.526 | 0.656 |
| Matched random walk | 0.819 | 0.792 | 0.714 | 0.575 |
| Atkeson–Ohanian | 0.606 | 0.509 | 0.475 | 0.575 |
| Seasonal naive | 0.576 | 0.435 | 0.413 | 0.575 |
| Bridge | 0.609 | 0.467 | 0.392 | 0.727 |
| SARIMA | 0.441 | 0.353 | 0.415 | 0.548 |
| XGBoost | 0.544 | 0.377 | 0.454 | 0.615 |

## Giacomini–White, STGNN v2 vs each benchmark, test

Each cell is the verdict and the p-value.
- Verdicts: win or loss means significant at α = 0.10; inc means not significant.
- z < 0 means STGNN has the lower squared loss.
- h=12 cells show the verdict the numbers would give at α = 0.10, with "(desc)" because h=12 is descriptive only.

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

GW z-statistics for the same cells (z < 0 favours STGNN v2):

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

At h=12, the matched random walk, Atkeson–Ohanian and seasonal naive give the same forecast, so their rows are identical.

**h=6 gate: fail in both cases.**

### For reference: the v1 Arm 1 table in the same layout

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

## v2 Arm 1 vs v1 Arm 1, test

This is a GW contrast of the two saved STGNN panels on their shared origins; z < 0 means v2 has the lower squared loss.
It is a second pass for the decision, not a registered gate.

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

No v1-vs-v2 difference is significant at any horizon. On MASE, v2 is slightly better at h=1, worse at h=3, clearly
worse at h=6 (0.53 vs 0.45), and about level at h=12. Here the MASE is each pair's median over the origins both panels
share. On the h=3 rows, MASE and GW point in opposite directions: MASE is a median of fold-scaled errors, while GW tests
mean squared loss.

## Files

Under `abacus-v2-run/vast-outputs/`:

- `v2-test-arm1-r2-snapshot-20261206T1240Z/` is the full Arm 1 run output copied at 12:40 UTC (7,691 files,
  checksum-verified against the box).
- `v2-test-arm1-results-20261206/v2-test-arm1-score2/` holds:
  - `median-mase-test.csv`
  - `gw-test.csv`
  - `stgnn-v2-vs-benchmarks-test.csv` (every pair: MASE, GW z/p/verdict, coverage)
  - `h6-gate.csv`
  - `v2-vs-v1-arm1-test.csv`
- `v2-test-arm1-results-20261206/v2-test-arm1-bench/` holds the benchmark refit (log and root, used only as the
  cross-check).
- `v2-test-arm1-results-20261206/bench-runner/` holds `run_bench.py` and `score.py`, the scripts that produced these
  results.
