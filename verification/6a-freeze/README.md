# 6a freeze

The registered 6a freeze, built on 2026-11-25 from the validation run recorded in
`verification/6a-validation-run/` (#232). It fixes the eight selected ST-GNN cells and the
twelve benchmark winners before any out-of-sample fit. Nothing here is a test-period result.

| Field | Value |
|---|---|
| Freeze id | `abacus-6a-registered-20261125` |
| Freeze digest (in the record) | `edfda81aac6793ba1289bdf401672a81b6ecde40fd1dea8b4705cd3193f6b0f3` |
| `freeze.json` SHA-256 | `19828286c930910b919a52ab4c949c46891b5945e3a91aa71d4b6eee9b74802d` |
| Selection | `verification/6a-validation-run/selection/selection.json`, SHA-256 `7c1f62d6…d790a` |
| Bundle | content digest `57098a27…9479`, code digest `7da6a57e…eff06` (built at `504d885`) |
| Gate | `check-freeze --require-real --inputs <bundle>`: PASS, authorises real execution |

## Cells and benchmarks

| Cell | Candidate | Folds | | Benchmark | h=1 | h=3 | h=6 | h=12 |
|---|---|---|---|---|---|---|---|---|
| h1 cpi_only | `C-A2-N9-G15` | 39 | | Bridge | B1 | B1 | B5 | B1 |
| h1 forecast_all | `C-A2-F16-G15` | 39 | | SARIMA | S4 | S4 | S3 | S3 |
| h3 cpi_only | `C-A2-N8-G30` | 39 | | XGBoost | X12 | X4 | X5 | X2 |
| h3 forecast_all | `C-A2-N8-G30` | 39 | | | | | | |
| h6 cpi_only | `C-A1-N9-G20` | 38 | | | | | | |
| h6 forecast_all | `C-A1-F16-G30` | 38 | | | | | | |
| h12 cpi_only | `C-A3-N5-G15` | 36 | | | | | | |
| h12 forecast_all | `C-A3-F14-G20` | 36 | | | | | | |

Each cell is scored on three origins per fold. The benchmark winners and their validation pooled MSE
match the ones the #232 bundle run printed, to every printed digit.

## How it was built

1. **Benchmark freeze file.** The notebook was re-run headless at `755d99a` (`main`; its code digest is
   still `7da6a57e…`, the bundle's) with `ABACUS_6A_ROOT` and `ABACUS_6A_WRITE_FREEZE_INPUTS=1`, on one
   RTX 5090 in the pinned runtime image, 3,789 s, exit 0. No `ABACUS_6A_FULL`, so no test fold was fit.
   It wrote `benchmarks/freeze.json` and the benchmark tables in `benchmarks/`. It also rebuilt the bundle:
   its code, content and fold-set digests equal the #232 bundle's, so the selection's inputs reproduce.
2. **Inputs.** `inputs/expect.json` is written by `scripts/write_6a_freeze_expect.py` from the bundle
   (D-108: what each manifest digest covers, and geometry and masks from the PR-3.14 trim through two code
   paths that must agree). `inputs/mase-reference.json` carries Bonnie's MASE table digest from #230.
   `inputs/benchmark-status.json` is `write-freeze-inputs --benchmark-freeze benchmarks/freeze.json`.
3. **Freeze.** `python -m abacus_core.tuning freeze --inputs <bundle> --selection … --expect inputs/expect.json
   --mase-reference inputs/mase-reference.json --benchmark-status inputs/benchmark-status.json
   --freeze-id abacus-6a-registered-20261125`, then `check-freeze --require-real` and
   `oos.load_authority(freeze.json, inputs/expect.json)`, which is what the out-of-sample cells call.

## Manifest digests (D-108)

| Digest | Value | Hash of |
|---|---|---|
| code | `7da6a57e…eff06` | `tuning.bundle.code_digest`, equal to the bundle's |
| data | `3c8ac03a…e747` | `data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv` |
| backend | `886bd720…2e0c` | `infra/vast/requirements-gpu.lock` (the runtime image's lock) |
| stationarity | `24eeca48…ff27` | `arm1_stationarity` in `config/frozen_series_config_v1.json`, canonical JSON |
| overlap pairs | `7c1cc80d…c048` | `construction_overlap_pairs` in the same config, canonical JSON |
| MASE table | `4650196a…4918` | all 416 `(fold_id, h, scale)` rows, `model/artefacts._canonical_csv` form |

## The code digest after this

The freeze records `7da6a57e…`. Nothing compares the running tree with it after the freeze (Bonnie on
#230), so until the Arm 1 out-of-sample run is recorded no change to `src/abacus_core` should merge
(#230, #229, #234).

## Files

- `freeze.json`: the freeze record.
- `inputs/`: the three files `freeze` read.
- `benchmarks/`: the benchmark harness freeze and its validation tables, from the notebook run.
- `notebook-run/`: that run's cell log, `timing.json` and the rebuilt bundle's manifest. The executed
  notebook and the bundle are not tracked.
