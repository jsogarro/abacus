# 6a Arm 1 out-of-sample run

The Arm 1 out-of-sample (test-period) run, executed on 2026-11-25 from the registered freeze in
`verification/6a-freeze/` (#237). It fits only the eight frozen cells and the twelve frozen benchmark
winners on the test folds. Scoring (6b.EXE) and GATE-A read the panels here; this record makes no claim
about them.

| Field | Value |
|---|---|
| Source | `755d99a` (`main`), code digest `7da6a57e…eff06`, the freeze's |
| Freeze | `abacus-6a-registered-20261125`, digest `edfda81a…b6f0f3` (`freeze.json` SHA-256 `19828286…74802d`) |
| Hardware | one RTX 5090, driver 580.95.05, Torch 2.8.0+cu128, pinned image `abacus-gpu:755d99a55568-886bd720a318` |
| Wall time | 6,412 s, exit 0, not timed out |
| ST-GNN fits | 2,560 on CUDA (2 cases x 4 horizons x 5 seeds over the test folds), 743 s of fitting |
| Declared test exclusions | 4 per case and seed, stored in every fit record |

## Settings

```
ABACUS_6A_FULL=1 ABACUS_6A_PERIOD=test ABACUS_6A_DEVICE=cuda ABACUS_6A_WORKERS=4
ABACUS_6A_FREEZE=/outputs/freeze-authority/freeze.json   # verification/6a-freeze/freeze.json
ABACUS_6A_EXPECT=/outputs/freeze-authority/expect.json   # verification/6a-freeze/inputs/expect.json
ABACUS_6A_ROOT=/outputs/arm1-oos-20261125T162051Z/root
ABACUS_6A_COMMIT=755d99a55568d2341ec603f2639733807430ec48
python3 scripts/vast/serve_notebook.py --root "$HOME/abacus" --execute arm1-oos-20261125T162051Z --max-hours 6
```

The two files uploaded as the freeze and expect file have the SHA-256 of the committed ones
(`19828286…` and `f006dcac…`).

## What ties it to the freeze

- `root/panels/stgnn/panel_manifest.json` records `freeze_digest` `edfda81a…`, period `test`, 1,528 rows.
- `root/benchmarks/freeze.json` and the validation tables (`a14-validation.csv`, `a14-headline-validation.csv`,
  `selection-trace.csv`) are byte-identical to the ones in `verification/6a-freeze/benchmarks/`, so the
  benchmark winners refit on test are the frozen ones.

## Files

- `root/`: the run's `ABACUS_6A_ROOT`. `panels/` (what 6b reads), `benchmarks/` (validation and test
  tables), `ensemble.csv`, `timing.json`, `device_class.json`, and one directory per fit under
  `cpi_only/arm1/` and `forecast_all/arm1/` with its `forecasts.json` and `manifest.json`.
- `root/outputs-npz.sha256`: SHA-256 of each fit's `outputs.npz` (2,560 files, about 50 MB of encoder
  output and attention). They are kept with the run outputs, not in git.
- `run/`: the cell log, the run's `timing.json` and the GPU sampler.
- `provenance/`: the box's runtime and GPU preflight records.
- The executed notebook is not tracked.
