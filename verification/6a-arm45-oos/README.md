# 6a Arms 4 and 5 out-of-sample run, with attribution

The graph-ablation controls for Arm 1 (#234, plan 2.2), executed on 2026-11-25 from the registered freeze in
`verification/6a-freeze/` (#237), and the 6b.ATTRIBUTION report that compares them with the recorded Arm 1 run
in `verification/6a-arm1-oos/` (#238). Arm 4 is Arm 1 with each fit's source graph degree-preservingly
rewired. Arm 5 is Arm 1 with an empty graph. Both inherit the matching Arm 1 cell's frozen settings; only the arm
differs.

| Field | Value |
|---|---|
| Source | `d762891` (`main`, after #234) |
| Code digest | `5c79930d3be07cc6144c0a53ec1856cd53ef4a98e7078f7fbd8ec8388ba8daae` |
| Freeze | `abacus-6a-registered-20261125`, digest `edfda81a…b6f0f3`, the one Arm 1 ran under |
| Hardware | one RTX 5090 on a different Vast host from the Arm 1 run (61 CPUs), driver 580.95.05, pinned image `abacus-gpu:d762891109fd-886bd720a318` |
| Wall time | 7,323 s, exit 0, not timed out, GPU peak 95% |
| ST-GNN fits | 2,560 per arm on CUDA (2 cases x 4 horizons x 5 seeds over the test folds) |
| Panels | `root/panels/stgnn-arm4` and `stgnn-arm5`: period `test`, 1,528 rows each, freeze digest `edfda81a…` |

## Steps

1. Preflight, on the box: `ABACUS_6A_PREFLIGHT=1` over the Arm 1 root wrote `preflight/arm1-digest.json`
   (SHA-256 `df41ea58…4589cd`). Its cell printed "384 graph keys over 2560 Arm 1 fits in 1 root(s): 12 degenerate,
   91 low-change". The 91 low-change keys include all 12 degenerate keys. It fits nothing. Its own log was not
   kept: the box was destroyed after the control run.
2. Control run, on the box:

   ```
   ABACUS_6A_FULL=1 ABACUS_6A_PERIOD=test ABACUS_6A_DEVICE=cuda ABACUS_6A_WORKERS=4 ABACUS_6A_ARMS=arm4,arm5
   ABACUS_6A_ARM1_DIGEST=/outputs/arm1-digest/arm1-digest.json
   ABACUS_6A_FREEZE=/work/verification/6a-freeze/freeze.json ABACUS_6A_EXPECT=/work/verification/6a-freeze/inputs/expect.json
   ABACUS_6A_ROOT=/outputs/arm45-oos-20261125T224444Z/root ABACUS_6A_COMMIT=d762891109fd6f544c6a6fda042bcaf7395cfbd2
   python3 scripts/vast/serve_notebook.py --root "$HOME/abacus" --execute arm45-oos-20261125T224444Z --max-hours 6
   ```

   All 15,393 output files were copied back and their SHA-256 sums matched the box before it was destroyed.
3. Attribution, locally in the project image, offline: `ABACUS_6B_ATTRIBUTION=1`, `ABACUS_6A_ARM1_ROOTS` = the
   Arm 1 root, `ABACUS_6B_ROOT` = a copy of this control root, with the same FREEZE and EXPECT. Attribution used
   commit `818fdbd1324e8dc71f69abc0db0537458eb3970b` from the PR #242 branch `fix/6b-read-recorded-root`, where the
   cell wrote `attribution.json` into `ABACUS_6B_ROOT`. This README is the only place that records that commit.
   Since #242 merged (`4d8a1b6b`), the cell on `main` reads a recorded root through `ABACUS_6B_ROOT` and also
   requires `ABACUS_6B_ATTRIBUTION_OUT`, a new JSON file outside the input roots. A rerun on that code with
   `ABACUS_6B_ROOT` set to `root/` here reproduces `attribution/attribution.json` byte for byte.

## Rewiring

From `root/rewire_report.json`: Arm 4 rewired 384 graph keys, with 91 low-change keys including all 12 degenerate
keys, and 2 estimator fallbacks. Arm 5 has 384 keys, all empty graphs, as designed.

## Attribution at h = 6

`adjusted_mase_delta` is control minus Arm 1, so a positive value means Arm 1's adjusted MASE is lower.
The GW test is on squared error at alpha 0.10.

| Case | Control | MASE delta, median | GW | Pair gate |
|---|---|---|---|---|
| cpi_only | Arm 4 (rewired) | -0.031 | win, p = 0.054 | fail: no MASE improvement |
| cpi_only | Arm 5 (empty) | -0.013 | inconclusive, p = 0.77 | fail |
| forecast_all | Arm 4 (rewired) | -0.024 | inconclusive, p = 0.59 | fail |
| forecast_all | Arm 5 (empty) | -0.017 | inconclusive, p = 0.70 | fail |

On this run, the source graph does not improve on a rewired graph or no graph at the gating horizon, in either
case. The one GW win (cpi_only, Arm 4) points the other way from the median MASE delta, so the pair still fails.
Excluding the degenerate or low-change keys does not change any h = 6 verdict. All horizons and all three
subsets are in `attribution/output.txt`; the full report is `attribution/attribution.json`.

## A benchmark difference to know about

This run re-tunes the benchmarks on validation as every full run does, and on this host SARIMA did not reproduce
the freeze. The winners were S4, S1, S2, S1 at h = 1, 3, 6, 12, where the freeze has S4, S4, S3, S3, and even the
unchanged h = 1 winner scores a different pooled MSE (21.42 against 20.66). Bridge and XGBoost match the freeze.
No benchmark code changed between the freeze commit and `d762891`, so this is SARIMA fitting depending on the host.

It does not touch the results above: attribution compares ST-GNN panels only, and GATE-A reads the benchmarks in
`verification/6a-arm1-oos/`, which are byte-identical to the freeze. Do not score anything against
`root/panels/benchmarks-test` here.

## Files

- `root/`: the run's `ABACUS_6A_ROOT`: `panels/`, `benchmarks/`, `rewire_report.json`, `ensemble.csv`,
  `timing.json`, `device_class.json`, and one directory per fit under `{cpi_only,forecast_all}/{arm4,arm5}/` with its
  `forecasts.json`, `manifest.json` and `outputs.npz`.
- `run/`: the control run's cell log, `timing.json` and GPU sampler.
- `preflight/`: the Arm 1 source-graph digest the control run consumed.
- `attribution/`: `attribution.json`, the cell's printed output, and the local run's cell log.
- The executed notebooks are not tracked.
