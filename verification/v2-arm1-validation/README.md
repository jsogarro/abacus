# v2 Arm 1 validation and freeze

DU-014 and DU-020 registered this search in `docs/DECISIONS.md` before the December 5 run. No amendment to the frozen pre-registration was filed only due to limitations on time.

The search ran once on CUDA on 2026-12-05. One command, `run-v2-validation`, wrote the
selection and the freeze. There was no second notebook run to build a benchmark
freeze. The twelve benchmark rows are the v1 harness winners carried forward
(`detail` is `harness freeze.json winner`).

Nothing here is a test-period result. The bundle and the executed notebook are
not in this record.

`python -m abacus_core.tuning check-freeze freeze.json --expect expect.json`
builds only the v1 context, so it fails on this freeze (`the freeze carries a
variant the expected context does not`). The v2 check is the one
`run-v2-validation` used when it wrote these files. That check passed. Do not
treat the v1 CLI failure as a failed freeze.

| Field | Value |
|---|---|
| Freeze id | `abacus-v2-arm1-validation-20261204` |
| Source commit | `f04bc0dcf64da1c2360da860ab624e3015c7c94c` |
| Device | `cuda`, `registered_device` true, `development_run` false |
| Started | `2026-12-05T00:46:19Z` |
| Files written | `2026-12-05T20:45Z` |
| Selection digest | `eb654ca2e1e7b6c0c26244b8155379cee965156506bc5b3fa9cad2b4fa71d891` |
| `selection.json` SHA-256 | `1d7ff38c1610459f0944103f5e068c4b802752dd2f8d0991ccefd81c662bdba0` |
| Freeze digest | `26e765a47ea48a869a075499d7b9f3e458738ae262dd1ffef7e5f2586ff3ef20` |
| Plan digest | `c6996989619891082850cbc16516caf8ab451760929d62ce1663a9a8d6fd63c0` |
| Registry digest | `fc1d1b3c77589b6f89397affed630ff035ddd8560cba590f142c22b26ec2adb2` |
| Bundle content digest | `0fe67326994306393ef916a0d67d79881947f0943b16ecfbcc6b6d30685f418c` |
| Code digest | `35760c2967b604a88a1cc04dc7d98f0b4ca2a57ead59a30d0744e39b914c90e9` |
| Variant | `network=v2`, screen absent (original) |
| Cells | 8, `complete` true |

## Cells

Loss is the selected row's pooled loss in `selection.json`.

| Cell | Candidate | Head | Floor | Lambda | Loss |
|---|---|---|---|---|---|
| h1 cpi_only | `V2B-D2-L03-H08-P00-F00-G15` | A2 | 15 | 0.0 | 20.557652 |
| h1 forecast_all | `V2B-D2-L03-H08-P00-F05-G15` | A2 | 15 | 0.5 | 20.780829 |
| h3 cpi_only | `V2B-D2-L03-H08-P00-F00-G30` | A2 | 30 | 0.0 | 11.641084 |
| h3 forecast_all | `V2B-D2-L03-H06-P00-F01-G30` | A2 | 30 | 0.1 | 12.087932 |
| h6 cpi_only | `V2B-D1-L03-H08-P00-F00-G20` | A1 | 20 | 0.0 | 5.797599 |
| h6 forecast_all | `V2B-D1-L03-H08-P00-F01-G30` | A1 | 30 | 0.1 | 5.767242 |
| h12 cpi_only | `V2B-D2-L03-H06-P00-F00-G15` | A3 | 15 | 0.0 | 2.690610 |
| h12 forecast_all | `V2B-D2-L06-H06-P00-F05-G20` | A3 | 20 | 0.5 | 2.680493 |

## Benchmark rows carried forward

These are the v1 winners. This run did not re-tune them.

| Family | h=1 | h=3 | h=6 | h=12 |
|---|---|---|---|---|
| SARIMA | S4 | S4 | S3 | S3 |
| XGBoost | X12 | X4 | X5 | X2 |
| Bridge | B1 | B1 | B5 | B1 |

## Files

- `selection.json`, `selection.json.sha256`: the selection and the receipt written beside it.
- `freeze.json`: the freeze from the same command. Its `selection_sha256` is the receipt above.
- `expect.json`: the expectation file that command checked.
