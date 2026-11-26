# Out-of-sample graph diagnostics (D-109)

Descriptive tables over the Arm 1 graphs each test fit used, compared with
Arm 4 (the degree-preserving rewire) and Arm 5 (the empty graph). Nothing
here replaces PR 240's PR-8.3 verdict. Isolation splits are labelled
**post hoc, descriptive, does not replace the verdict**.

## Inputs

| Input | Path |
|---|---|
| Arm 1 root | `verification/6a-arm1-oos/root` (this checkout) |
| Arm 4/5 root | `verification/6a-arm45-oos/root` on `record/6a-arm45-oos` (PR #240) |
| Arm 1 digest | `inputs/arm1-digest.json` (copied from that branch's preflight file; 384 keys; freeze `edfda81a…`) |
| Freeze / expect | `verification/6a-freeze/freeze.json`, `verification/6a-freeze/inputs/expect.json` |
| Selection | `verification/6a-validation-run/selection/selection.json` |
| Rewire report | `<arm45-root>/rewire_report.json` |

## How to read Arm 4 and Arm 5

Arm 1 against Arm 4 isolates the edges: the rewire keeps every in-degree, so
a node with none under Arm 1 has none under Arm 4. On a fold where CPI has
no incoming edge, a remaining Arm 1 vs Arm 5 gap is consistent with the
root transform and is not a CPI-edge effect; it also includes retraining
(`forecast_all` more so).

## Folders

- `offline/` — structure, model-use, ranking, floor-choice, roll-up, and
  the joined explanation without screen columns. Written by
  `ABACUS_6A_GRAPHDIAG_OFFLINE=1` / `run_offline_diagnostics`.
- `screen/` — the same explanation with screen columns copied on after a
  SHA-256 check of the offline file, plus `screen.csv` and
  `screen_cpi_pairs.jsonl`. Full `GraphRecord.to_dict()` maps are **not**
  here: they stay gzipped as `screen_records.jsonl.gz` in the local run
  directory (`ABACUS_6A_GRAPHDIAG_OUT`) and are not committed.
- `graphdiagnosticsanalysisoutput.md` — written after both runs, before
  the draft PR.

## Switches

Both notebook cells are off by default. Every path is an environment
variable; there is no default.

On a Windows checkout with `core.autocrlf=true`, `read_panel` refuses the
panel CSVs because they must match `write_panel`'s LF bytes. This branch
marks `verification/**/*.csv` as `-text`. Copy or renormalize the Arm 4/5
panels the same way before a local `GD-offline` run.
