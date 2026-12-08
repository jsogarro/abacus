# v2 Arms 4 and 5 out-of-sample run, with attribution

The graph-ablation controls for v2 Arm 1, executed on 2026-12-06 from the v2 freeze
(`26e765a47ea48a86…ff3ef20`), and the 6b.ATTRIBUTION report that compares them with the recorded
v2 Arm 1 run in `verification/v2-arm1-test/` (#254). Arm 4 is Arm 1 with each fit's source graph
degree-preservingly rewired. Arm 5 is Arm 1 with an empty graph. Both inherit the matching Arm 1
cell's frozen settings; only the arm differs.

Benchmarks were not fitted. The notebook read the recorded v1 Arm 1 panels at
`verification/6a-arm1-oos/root` through `ABACUS_BENCH_ROOT`. This record has no `root/benchmarks/`.

| Field | Value |
|---|---|
| Run | `v2-test-arm45` |
| Code | `e1f812736151e580bb3a0852209974be0ee329e6` |
| Image | `abacus-gpu:e1f812736151-886bd720a318` |
| Hardware | Vast instance 64428803 (`abacus-gpu-uk`), one RTX 5090, 61 CPUs, driver 580.95.05, Torch 2.8.0+cu128 |
| Wall time | 3,694.6 s, exit 0, not timed out, GPU peak 93% |
| ST-GNN fits | 5,120 on CUDA (2,560 per arm; 2 cases × 4 horizons × 5 seeds over the test folds), mean 1.26 s |
| Panels | `root/panels/stgnn-v2-arm4` and `stgnn-v2-arm5`: period `test`, 1,528 rows each, freeze digest `26e765a47ea48a86…ff3ef20` |
| h=6 gate | fail, both cases |

## Steps

1. Preflight, on the box: the v2 freeze check against `load_authority` refused the freeze (the same
   v1-checker issue as the first v2 Arm 1 test). The digest was then written by the v2 branch of that
   cell: `ABACUS_6A_NETWORK=v2` and `ABACUS_6A_V1_FREEZE=/work/verification/6a-freeze/freeze.json`,
   from `/outputs/v2-test-arm1-r2/root`. It wrote `preflight/arm1-digest.json` (384 graph keys over
   2,560 Arm 1 fits in 1 root: 12 degenerate, 91 low-change). It fits nothing.
2. Control run, on the box:

   ```
   ABACUS_6A_FULL=1 ABACUS_6A_PERIOD=test ABACUS_6A_NETWORK=v2 ABACUS_6A_DEVICE=cuda
   ABACUS_6A_WORKERS=4 ABACUS_6A_ARMS=arm4,arm5
   ABACUS_6A_ROOT=/outputs/v2-test-arm45/root
   ABACUS_6A_FREEZE=/outputs/v2-validation/freeze.json
   ABACUS_6A_EXPECT=/outputs/v2-validation/expect.json
   ABACUS_6A_V1_FREEZE=/work/verification/6a-freeze/freeze.json
   ABACUS_6A_ARM1_DIGEST=/outputs/v2-arm1-digest/arm1-digest.json
   python3 scripts/vast/serve_notebook.py --root "$HOME/abacus" --execute v2-test-arm45 --max-hours 15
   ```

   `serve_notebook.py` at `e1f81273` forwards only `ABACUS_6A_*` variables, so
   `ABACUS_BENCH_ROOT=/work/verification/6a-arm1-oos/root` was set directly on the container, not
   through that command. A replay must add it to the container environment explicitly — for
   example `--env ABACUS_BENCH_ROOT=/work/verification/6a-arm1-oos/root` on a direct `docker run`,
   as `docs/development.md` shows.

   15,375 output files were copied back before the box was destroyed. Bridge, SARIMA and XGBoost
   printed "not fitted".
3. Attribution, locally, offline, against the v2 Arm 1 panel in `verification/v2-arm1-test/root`.
   The same freeze, `ABACUS_6A_NETWORK=v2` and `ABACUS_6A_V1_FREEZE`. The step is
   `attribution/run_attribution.py`: it reads the three saved panels, relabels their `model_id`
   from `stgnn-v2`, `stgnn-v2-arm4` and `stgnn-v2-arm5` to the registered `stgnn`, `stgnn-arm4`
   and `stgnn-arm5` that `evaluate_attribution` accepts, and calls it. Arm 1's panel is pinned at
   `panel_digest` `5265afeb7db608b06825525078752c4cb7499e88b14ad1a6e1d7911ae35ada47` (code
   `e1f81273`, #254). Nothing was fitted.

   ```
   python verification/v2-arm45-oos/attribution/run_attribution.py \
       --arm1-root verification/v2-arm1-test/root \
       --control-root verification/v2-arm45-oos/root \
       --freeze verification/v2-arm1-validation/freeze.json \
       --out /tmp/attribution.json
   ```

   Re-running it reproduces `attribution/attribution.json`: every verdict, p-value, MASE and
   count matches, and `gw_signed` differs only in its last bits (at most 8.9e-16).

## Rewiring

From `root/rewire_report.json`: Arm 4 rewired 384 graph keys, with 91 low-change keys including all
12 degenerate keys. Arm 5 has 384 keys, all empty graphs, as designed.

## Attribution

Headline only. Delta is control MASE minus Arm 1 MASE. Positive means Arm 1 is lower. Alpha 0.10.
h=12 is descriptive; p and z are still shown. The gate is the PR-8.3 conjunction at h=6 only.

**h = 1**

| Case | Control | Arm 1 MASE | Control MASE | Delta | GW | p | z | n |
|---|---|---|---|---|---|---|---|---|
| cpi_only | Arm 4 | 0.474 | 0.487 | +0.013 | inconclusive | 0.721 | −0.36 | 189 |
| cpi_only | Arm 5 | 0.474 | 0.508 | +0.034 | inconclusive | 0.647 | −0.47 | 189 |
| forecast_all | Arm 4 | 0.483 | 0.491 | +0.008 | inconclusive | 0.936 | −0.08 | 189 |
| forecast_all | Arm 5 | 0.483 | 0.508 | +0.024 | inconclusive | 0.517 | −0.66 | 189 |

**h = 3**

| Case | Control | Arm 1 MASE | Control MASE | Delta | GW | p | z | n |
|---|---|---|---|---|---|---|---|---|
| cpi_only | Arm 4 | 0.429 | 0.479 | +0.049 | inconclusive | 0.971 | +0.04 | 188 |
| cpi_only | Arm 5 | 0.429 | 0.410 | −0.019 | inconclusive | 0.367 | −0.93 | 188 |
| forecast_all | Arm 4 | 0.448 | 0.418 | −0.029 | inconclusive | 0.774 | +0.29 | 188 |
| forecast_all | Arm 5 | 0.448 | 0.409 | −0.038 | inconclusive | 0.319 | −1.03 | 188 |

**h = 6**

| Case | Control | Arm 1 MASE | Control MASE | Delta | GW | p | z | n | Gate |
|---|---|---|---|---|---|---|---|---|---|
| cpi_only | Arm 4 | 0.527 | 0.487 | −0.040 | inconclusive | 0.504 | −0.71 | 185 | fail |
| cpi_only | Arm 5 | 0.527 | 0.442 | −0.085 | inconclusive | 0.891 | +0.14 | 185 | fail |
| forecast_all | Arm 4 | 0.526 | 0.436 | −0.091 | inconclusive | 0.138 | +1.61 | 185 | fail |
| forecast_all | Arm 5 | 0.526 | 0.444 | −0.082 | inconclusive | 0.979 | +0.03 | 185 | fail |

**h = 12** (descriptive)

| Case | Control | Arm 1 MASE | Control MASE | Delta | GW | p | z | n |
|---|---|---|---|---|---|---|---|---|
| cpi_only | Arm 4 | 0.656 | 0.656 | 0.000 | descriptive | 0.445 | −0.85 | 179 |
| cpi_only | Arm 5 | 0.656 | 0.653 | −0.003 | descriptive | 0.382 | −0.99 | 179 |
| forecast_all | Arm 4 | 0.656 | 0.656 | −0.0004 | descriptive | 0.281 | +1.24 | 179 |
| forecast_all | Arm 5 | 0.656 | 0.651 | −0.005 | descriptive | 0.406 | −0.93 | 179 |

On this run, the source graph does not improve on a rewired graph or no graph at the gating
horizon, in either case. All 12 degenerate keys are at h=12 (dropping them leaves h=6 at n=185),
so that variant cannot change h=6. The 91 low-change keys are the variant that moves h=6: the
MASE gaps shrink from −0.040/−0.085 (cpi_only) and −0.091/−0.082 (forecast_all) to
−0.006/+0.010 and −0.014/+0.006, and cpi_only against Arm 4 becomes a win for Arm 1 (z −2.21,
p 0.051, n 167). Both h=6 gates still fail, so the verdict stands. Those variants are in
`attribution/attribution.json`; they never replace the headline.

## Files

- `root/`: the run's `ABACUS_6A_ROOT`: `panels/stgnn-v2-arm4`, `panels/stgnn-v2-arm5`,
  `rewire_report.json`, `ensemble.csv`, `timing.json`, `device_class.json`, and one directory per
  fit under `{cpi_only,forecast_all}/{arm4,arm5}/` with its `forecasts.json`, `manifest.json` and
  `outputs.npz`. No benchmark panels.
- `run/`: the control run's cell log, `timing.json`, GPU sampler and `run.log`.
- `preflight/`: the Arm 1 source-graph digest the control run consumed.
- `attribution/`: `attribution.json`, the printed output, and `run_attribution.py`, the step that
  rebuilds the JSON from the saved panels.
- The executed notebook is not tracked.
