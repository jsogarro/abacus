# Quarterly re-estimation: implementation sweep of origin/main

Sweep of `origin/main` as it stood on 2026-10-28, kept as the implementation
record. It was read-only until #201; the `status` column now says which rows
that branch applied. For Heera's cross-check of Amendment 3 item 6.

- `origin/main` = `d1dbe675e6151a11d63d5d8b48257c258a8e775d`
- Committed 2026-10-28 20:11:08 -0700 (2026-10-29T03:11:08Z)
- Subject: `Task 1.1.6 Amendment: Pre-registration Amendment 3`
- Swept 2026-10-28.

Note on method: the local checkout is at `cc47231`, which differs from
`origin/main` only in `AGENTS.md`, `docs/preregistration.md` and
`docs/technical-specification.md`. Code, notebook, config, tests and scripts
are byte-identical between the two, so greps over those trees are greps over
`origin/main`. The three documents were read from `git show origin/main:<path>`.
Line numbers for those three are `origin/main` line numbers.

---

## 1. Spec: what the amendment requires

Quoted from `origin/main:docs/preregistration.md`.

**PR-3.3, L882** (locked row, rewritten by the amendment):

> | PR-3.3 | Quarterly re-estimation · monthly origins · monthly vintage slicing | [LOCKED — Amendment 3] |

**Amendment log item 6, L1395-1414:**

> Re-estimation moves to quarterly. Origins and vintage slicing are unchanged
> at monthly. Each quarter's edges are estimated at that quarter's first
> origin, so the backward leak D-022 rejects within an annual fold does not
> arise.

> The run matrix follows the test period set in item 7: 64 quarterly test
> folds, 12,800 core OOS fits and 1,280 N-sensitivity fits, 14,080 in total
> against the previous 5,720. PR-13.6's N-sensitivity count moves from 520
> fits to 1,280 with the fold count. The budget restates to 78.2 / 117.3 /
> 234.7 / 469.3 GPU-hours at 20 / 30 / 60 / 120 seconds per fit

**PR-3.9, L888** (locked row):

> | PR-3.9 | Development sample: 1990–1999, carrying the frozen Arm 1
> stationarity determination and the frozen Arm 2 d\*/L_max determination.
> Validation period: 2000–2009, forecast from rolling windows ending before
> each validation origin under the same geometry as the test folds, used for
> hyperparameter tuning. Test period: 2010–2025, never touched by tuning or
> validation | [LOCKED — Amendment 3] |

**Amendment log item 7, L1416-1445:**

> The validation period becomes 2000–2009, forecast from rolling windows
> ending before each validation origin, under the same geometry as the test
> folds. 1990–1999 remains the training history those windows draw on and
> keeps the two frozen determinations that must sit on pre-2000 data

> the test period falls from 26 fold years to 16, test origins from 312 to
> 192, and n_eff at h = 6 from roughly 51 to roughly 31, at h = 12 from
> roughly 25 to roughly 15

**PR-11.1, L979:**

> Tuning uses the same fold geometry as the test period: 120-month rolling
> windows ending before each validation origin, with the same purge and the
> same embargo. Inner windows shorter than the outer design are not used

**PR-13.6, L1001:**

> | PR-13.6 | N-sensitivity: N = 20 and N = 40, Arm 1 only, primary horizon,
> real-data OOS, 1,280 fits. Does not extend to Arm 2 | [LOCKED — Amendment 3] |

**PR-18.1, L1052:**

> | PR-18.1 | Run matrix: 64 quarterly test folds. 12,800 core OOS + 1,280
> N-sensitivity = 14,080 OOS fits. Validation-period fits are additional and
> run a reduced matrix per PR-18.5. Benchmarks CPU, outside the GPU budget |
> [LOCKED — Amendment 3] |

**PR-18.2, L1053:**

> | PR-18.2 | Budget: 78.2 / 117.3 / 234.7 / 469.3 GPU-hours at 20/30/60/120 s
> per fit | [LOCKED — Amendment 3] |

**PR-18.5, L1056:**

> | PR-18.5 | Validation-period compute: tuning runs a reduced matrix relative
> to PR-18.1. What is reduced, and by how much, is recorded in
> `docs/DECISIONS.md` before tuning runs. The reduction is chosen on compute
> grounds and never on tuning outcomes | [LOCKED — Amendment 3] |

**PR-3.13, L892:**

> | PR-3.13 | Hyperparameter identification: for every phase, the owner
> identifies the hyperparameters that phase exposes and records them in
> `docs/DECISIONS.md` before that phase's results are seen. The record names
> the parameter, its frozen or tunable status, and its value or search range |
> [LOCKED — Amendment 3] |

**Amendment log item 9, L1469-1483:**

> D-031 pins the SHA-256 of the edge lists for all 104 (fold, horizon) graphs,
> 26 annual folds by four horizons, and the notebook asserts it on every run.
> Quarterly re-estimation produces 256 test graphs over 64 folds, and each
> graph is built from a different as-of history than its annual predecessor,
> so neither the count nor the contents survive. The assert will fail on the
> first quarterly build.

> A new digest is computed and pinned after the first quarterly build,
> approved by the owner as D-031 requires, and D-031's rule resumes against
> that new value. The old digest is retained in the decision log as the record
> of the annual-fold design.

**PR-3.2, L881** (relevant because the study index start fixes every fold
position):

> | PR-3.2 | Study start = 1990. Pool vintage coverage is computed and reported
> as a measurement, not a gate | [LOCKED — Amendment 3, V-1 discharged] |

**Unchanged and load-bearing.** These rows were not amended and constrain the
rewrite:

- PR-3.1, L880: `Window: 120 months, rolling, fixed-width | [LOCKED]`
- PR-3.4, L883: `Purge: t ∈ [win_start, win_end − h] | [LOCKED]`
- PR-3.5, L884: `Embargo: E = max(3, h−1) | [LOCKED]`
- PR-3.6, L885: `Labels/fold: 116 / 114 / 109 / 97 at h = 1/3/6/12 | [LOCKED]`
- PR-3.8, L887: `No early stopping; fixed epoch budget; no in-fold validation carve-out | [LOCKED]`

PR-3.13 is not reachable from any file on main (verified: no `docs/DECISIONS.md`
row records a per-phase hyperparameter inventory). It is a process obligation,
listed under questions rather than as a code change.

---

## 2. Arithmetic the implementation has to land on

Derived from the quoted rows. Each line is verified arithmetic, not a quote.

| Quantity | Value | How |
| :-- | :-- | :-- |
| Study index | 432 months, 1990-01 to 2025-12 | PR-3.2, unchanged |
| Fold step | 3 months | PR-3.3 |
| Window span | 120 months | PR-3.1, unchanged |
| Labels per fold | 116 / 114 / 109 / 97 | `120 − h − max(3, h−1)`, PR-3.6 unchanged |
| First fold test start | index position 120 = 2000-01 | `window + purge + embargo` = 120 |
| Folds that fit the index at step 3 | 104 | `(429 − 120)/3 + 1` |
| Validation folds, test block in 2000-2009 | 40 (fold ids 0 to 39) | `(237 − 120)/3 + 1` |
| Test folds, test block in 2010-2025 | 64 (fold ids 40 to 103) | `(429 − 240)/3 + 1` |
| Validation origins | 120 | 40 × 3 |
| Test origins | 192 | 64 × 3 |
| Arm 1 test graphs | 256 | 64 × 4 horizons |
| Core OOS fits | 12,800 | 2 arms × 4 h × 5 seeds × 5 × 64 |
| N-sensitivity fits | 1,280 | 2 N × 2 × 5 seeds × 64 |
| n_eff at h = 6 | 31 | (192 − 6)/6 |
| n_eff at h = 12 | 15 | (192 − 12)/12 |
| GPU-hours | 78.2 / 117.3 / 234.7 / 469.3 | 14,080 × {20,30,60,120} / 3600 |

The 104 total folds collide numerically with the 104 annual `(fold, horizon)`
graphs the current code asserts. They are unrelated. Anyone reading a `104` in
the new code should check which one it is.

---

## 3. Code

`notebook/Abacus_Unified_STGNN_FINAL.py` and `.ipynb` must change together, and
the `.py` export is regenerated in the pinned image (AGENTS.md). Line numbers
are given for both: `.py` first, `.ipynb` in parentheses.

| file:line | current | required | spec row | status |
| :-- | :-- | :-- | :-- | :-- |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1600` (`.ipynb:1782`) | `TEST_MONTHS = 12` | `TEST_MONTHS = 3` | PR-3.3 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1517` (`.ipynb:1690`) | `FOLD_ASOF = [pd.Timestamp(f"{year}-01-31") for year in range(2000, 2026)]` | 104 quarter-start anchors: Jan/Apr/Jul/Oct month-ends, 2000-01 to 2025-10 | PR-3.3, PR-3.9 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1518` (`.ipynb:1691`) | `assert len(FOLD_ASOF) == 26` | `== 104`. Item 9 settles this: one fold-id sequence 0 to 103, so `FOLD_ASOF` is not narrowed to the 64 test folds | PR-18.1 | verified, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1522` (`.ipynb:1695`) | `for t311_fold_id, t311_asof in enumerate(FOLD_ASOF, start=1)` | unchanged in form, iterates 104 anchors | PR-3.3 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1555-1557` (`.ipynb:1728-1730`) | history built at `FOLD_ASOF[0]` | unchanged mechanically; `FOLD_ASOF[0]` stays 2000-01-31 | item 6 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1671` (`.ipynb:1853`) | `train_end = window + TEST_MONTHS * fold_id` | correct once `TEST_MONTHS = 3`; no edit | PR-3.3 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1674` (`.ipynb:1856`) | `test_end = embargo_end + TEST_MONTHS` | correct once `TEST_MONTHS = 3`; no edit | PR-3.3 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1653-1654` (`.ipynb:1835-1836`) | `phase3_policy`: `validation_months=0, test_months=TEST_MONTHS` | `validation_months=0` only holds if validation is a separate span of folds, not a block inside a fold. PR-3.8 bars an in-fold carve-out, so keep 0 and build validation as its own fold range | PR-3.8, PR-3.9 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1920` (`.ipynb:2106`) | `assert len(t312_fold_list) == 26` | `== 104` | PR-18.1 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1913` (`.ipynb:2099`) | `assert len(FOLD_ASOF) == 26` | matches whatever L1518 becomes | PR-18.1 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1923` (`.ipynb:2109`) | `assert t312_fold.test_start == FOLD_ASOF[t312_fold.fold_id]` | unchanged in form; depends on the new `FOLD_ASOF` | PR-3.3 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1926` (`.ipynb:2112`) | `assert t312_fold_list[25].test_end == pd.Timestamp("2025-12-31")` | `t312_fold_list[103]` | PR-3.3 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1918` (`.ipynb:2104`) | `t312_train_counts = {1: 116, 3: 114, 6: 109, 12: 97}` | unchanged. The window, purge and embargo are untouched, so labels per fold do not move | PR-3.6 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:2237` (`.ipynb:2423`) | `assert len(GRANGER_RESULTS) == 104` | `== 416`. Item 9 settles the scope: 256 test graphs plus 160 validation graphs, one digest, one fold-id sequence | item 9 | verified, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:2552` (`.ipynb:2751`) | `assert len(RAW_EDGES) == 104` | `== 416`, same as above | item 9 | verified, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:2874-2875` (`.ipynb:3086-3087`) | `assert len(FINAL_EDGES) == 104` and `len(t342_diagnostics) == 104` | both `== 416`, same as above | item 9 | verified, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3349` (`.ipynb:3574`) | `assert len(t341_coverage) == 104` | `== 416`, same as above | item 9 | verified, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3416` (`.ipynb:3655`) | `assert sum(key.arm == "arm1" for key in EDGE_INDEX) == 104  # Arm 1: 26 folds x 4 horizons` | `== 416  # Arm 1: 104 folds x 4 horizons`. Validation graphs are built and the digest covers them | item 9 | verified, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3309` (`.ipynb:3534`) | `EDGES_DIGEST = "4b5c3d93af1fd00c9cae78e8ce8dc8d25b5d3c6803ccea269d6a35d0cca0e072"` | recomputed after the first quarterly build, approved by Heera before pinning. Old value moves to `docs/DECISIONS.md` | item 9, D-031 | verified; #201 pins `d8188bababe1b8446c19de739716196420556f997c9435c88e9d13e115ed7286` and the old value is now in D-031. Heera's approval is open |
| `src/abacus_core/timing.py:540` | `step = test  # annual re-estimation: contiguous test blocks` | comment only: "quarterly re-estimation". The code is already generic | PR-3.3 | verified |
| `src/abacus_core/timing.py:507` | docstring: `Rolling folds step annually by ``test_months``` | "step by `test_months`" | PR-3.3 | verified |
| `src/abacus_core/model/dataset.py:21-22` | docstring example citing "PAYNSA's reference month 1999-12, used at the 2000-01 origin" | no change needed. 2000-01 is now a validation origin, and the example is about vintage lag, not fold role | none | inferred |
| `src/abacus_core/materialize.py:294` | `if len(origins) != 432 or origins[0] != "1990-01-31" or origins[-1] != "2025-12-31"` | no change. The study index is unchanged | PR-3.2 | verified |

**New code the amendment implies, with nothing on main to point at:**

- A validation fold range (ids 0 to 39) and a test fold range (ids 40 to 103),
  with whatever marks one from the other. Nothing on main distinguishes them;
  `FoldWindow` has `fold_id` and no period field. Verified by reading
  `src/abacus_core/timing.py:140-290`.
- A validation scoring path. `validation_months` exists on `TimingPolicy`
  (`timing.py:158`) but every caller on main passes 0, and PR-3.8 keeps it 0.
  Verified.
- The PR-18.5 reduced validation matrix. Nothing exists; see questions.

---

## 4. Tests

| file:line | current | required | spec row | status |
| :-- | :-- | :-- | :-- | :-- |
| `tests/shared/test_timing.py:149` | `self.assertEqual(len(folds), 26)` | `104` | PR-18.1 | verified |
| `tests/shared/test_timing.py:145` | `test_months=12` | `test_months=3` | PR-3.3 | verified |
| `tests/shared/test_timing.py:159` | `self.assertEqual(len(first.test_positions), 12)` | `3` | PR-3.3 | verified |
| `tests/shared/test_timing.py:141` | `for horizon, expected_labels in ((1, 116), (3, 114), (6, 109), (12, 97))` | unchanged | PR-3.6 | verified |
| `tests/shared/test_timing.py:158` | `first.test_origins[0] == pd.Timestamp("2000-01-31")` | unchanged. The first fold still opens at 2000-01, now as validation | PR-3.9 | verified |
| `tests/shared/test_timing.py:160` | `folds[-1].test_origins[-1] == pd.Timestamp("2025-12-31")` | unchanged. Fold 103 covers 2025-10 to 2025-12 | PR-3.3 | verified |
| `tests/shared/test_timing.py:138-139` | docstring `"A-3 / PR-3.6: 120-month span..."` | add the step, since the test now pins a quarterly cadence | PR-3.3 | verified |
| `tests/shared/test_experiment_contracts.py:45` | `test_months=12` in `blueprint_folds` | `test_months=3` | PR-3.3 | verified |
| `tests/shared/test_experiment_contracts.py:37` | docstring `"PR-3.1 window, PR-3.3 annual re-estimation, PR-3.4 purge..."` | `PR-3.3 quarterly re-estimation` | PR-3.3 | verified |
| `tests/shared/test_experiment_contracts.py:31` | `BLUEPRINT_LABELS = {1: 116, 3: 114, 6: 109, 12: 97}` | unchanged | PR-3.6 | verified |
| `tests/shared/test_mocks.py:49` | `test_months=12` in a mock policy | `3`, or leave it. This is a harness policy, not the blueprint geometry | none | inferred |
| `tests/shared/_synthetic_validation.py:158-159` | `rolling_window_years=10, test_months=12` | leave. The synthetic harness builds one fold from generated months and does not claim the blueprint geometry | none | inferred |
| `tests/shared/test_synthetic_validation.py:335-367` | long docstring quoting 109/116/114/97 month economies | unchanged. These are label counts, not fold counts | PR-3.6 | verified |
| `tests/shared/test_model_edges.py:20-23` | `train_positions=range(0, 109)`, `purge_positions=range(109, 115)` | unchanged. A hand-built single fold at h = 6 | PR-3.6 | verified |

No test in `notebook/tests/` asserts a fold or origin count. Verified by grep
over `notebook/tests/*.py`.

---

## 5. Config

| file:line | current | required | spec row | status |
| :-- | :-- | :-- | :-- | :-- |
| `config/frozen_series_config_v1.json` | `"arm1_stationarity": {"asof": "1999-12-31", ..., "window": ["1990-01", "1999-12"]}` | unchanged. PR-3.9 keeps the Arm 1 determination on 1990-1999 | PR-3.9, item 7 | verified |
| `config/frozen_series_config_v1.json` | `invariant9.exceptions`, 106 rows keyed by origin | unchanged. Monthly origins and monthly vintage slicing are untouched | PR-3.3 | verified |

No configuration file on main carries a fold count, a fold step, a test window
length or a period boundary. Verified by grep over `config/`.

---

## 6. Docs

| file:line | current | required | spec row | status |
| :-- | :-- | :-- | :-- | :-- |
| `docs/DECISIONS.md:96` (D-031) | "All 104 final graphs are built twice... `EDGES_DIGEST` is the SHA-256 ... for all 104 (fold, h)" | the new graph count, plus the old digest retained as the record of the annual design | item 9 | verified |
| `docs/DECISIONS.md:87` (D-022) | "each fold's edges use the as-of history at the fold's first test origin (the January month-end)" | "the quarter's first origin", which is a Jan/Apr/Jul/Oct month-end | item 6 | verified |
| `docs/DECISIONS.md:85` (D-020) | "Phase 3 builds its rolling folds by hand from the pre-registered geometry" | restate the geometry it builds by hand, since that geometry has changed | PR-3.3 | verified |
| `docs/DECISIONS.md:113` (D-047) | "fold 0 (training 1990-01 to 1999-01, test year 2000) at h = 6" | fold 0 is now a quarterly validation fold covering 2000-01 to 2000-03. The dry run is already merged, so this is a historical record; decide whether to annotate or leave | item 7 | verified |
| `docs/DECISIONS.md:150` (DU-003) | overlap rule keyed on `ORIGIN_STEP_MONTHS = 1` | unchanged. Origins stay monthly | PR-3.3 | verified; cited `:135` until #190's renumbering moved the DU rows to `:148`-`:153` |
| `docs/technical-specification.md:504-512` | `### 8.1 The study-start / vintage-coverage conflict (unresolved, highest impact)` and the 312-origin argument | resolved by amendment item 1. The section states an open conflict that is closed | PR-3.2 | verified |
| `docs/technical-specification.md:544-548` | "Resolving it changes the study window, the fold count, `n_eff` at every horizon" | same section, same fix | PR-3.2 | verified |
| `docs/technical-specification.md:580-584` | "**312 monthly test origins across 26 folds (2000-01 to 2025-12)**" and `h=1 → 311/≈311, h=3 → 309/≈103, h=6 → 306/≈51, h=12 → 300/≈25` | 192 test origins across 64 quarterly folds, 2010-01 to 2025-12, with `h=1 → 191/≈191, h=3 → 189/≈63, h=6 → 186/≈31, h=12 → 180/≈15` | item 7 | verified |
| `docs/technical-specification.md:653-658` | "The pre-registered run matrix is 5,720 OOS fits (5,200 core + 520 N-sensitivity), budgeted at 31.8-190.7 GPU-hours" | 14,080 fits (12,800 core + 1,280 N-sensitivity), 78.2-469.3 GPU-hours | PR-18.1, PR-18.2 | verified |
| `docs/technical-specification.md:586-589` | "The working-tree `docs/preregistration.md` hashes to `afd42140...`, matching the ledger's v1.1 entry" | stale at v1.1. The current ledger entry is v1.3, `28436a0a...`. Adjacent to this sweep, not caused by it | none | verified |
| `docs/module-reference.md:869-872` | "rolling folds use a fixed span ... and step by `test_months`" | unchanged. The description is cadence-neutral | PR-3.3 | verified |

`docs/architecture.md`, `docs/data-pipeline.md`, `docs/data-contracts.md`,
`docs/development.md`, `docs/README.md` and `README.md` carry no fold count,
fold cadence or test-period boundary. Verified by grep.

`docs/preregistration.FROZEN.md` is append-only and is excluded by instruction.
The amendment log in `docs/preregistration.md` is excluded by instruction.

---

## 7. Artifacts that do not exist yet

- **No compute ledger.** Task 6a.0.1 has produced no file. Verified: nothing
  under `docs/`, `scripts/` or the repo root matches "compute ledger" or
  "6a.0.1". Whatever the ledger becomes, it starts from 14,080 fits and
  78.2 / 117.3 / 234.7 / 469.3 GPU-hours, and must carry the PR-18.5 validation
  matrix separately.
- **No per-phase hyperparameter inventory.** PR-3.13 requires one row in
  `docs/DECISIONS.md` per phase before that phase's results are seen. None
  exists for any phase. Verified by grep over `docs/DECISIONS.md`.
- **No validation-period scoring code.** Nothing on main scores a non-test
  fold.

---

## 8. Questions for Heera

Not resolved here.

1. **Does the 120-month training window change?** PR-3.1 is untouched at
   `[LOCKED]`, and PR-11.1 says tuning uses "120-month rolling windows", so the
   sweep assumes it does not. Confirm, because every label count in PR-3.6
   depends on it.
2. **Is the validation period also quarterly?** PR-3.9 says "the same geometry
   as the test folds". Read literally that gives 40 validation folds of 3
   months, 120 validation origins. The amendment states the test count (64) and
   not the validation count. Confirm 40.
3. **Do validation and test folds share one fold-id sequence?** Under one
   sequence, validation is ids 0 to 39 and test is 40 to 103, and the first
   test fold is `fold_id = 40`. Under two sequences both start at 0. This
   changes `FoldWindow.fold_id`, `EdgeKey`, the digest payload and every log
   line. Nothing in the amendment says which.
4. **Are Granger graphs estimated on validation folds?** The amendment counts
   "256 test graphs over 64 folds". If tuning needs a graph per validation fold
   that is 160 more, and `GRANGER_RESULTS`, `RAW_EDGES`, `FINAL_EDGES` and
   `t341_coverage` would assert 416, not 256. If tuning reuses a test-period
   graph it would read the test period, which PR-3.9 forbids.
5. **What does `EDGES_DIGEST` cover?** D-031 pins "all 104 (fold, h)". If
   validation graphs exist, does the new digest cover all of them, or test
   folds only? One digest or two?
6. **Issue #199, the validation/test label overlap.** A validation origin at
   2009-12 at h = 12 realises its label at 2010-12, inside the test period, so
   tuning would score against test-period CPI. It predates this amendment.
   Does the fix belong in the quarterly switch PR, or separately before it? A
   fix here changes the validation origin count and therefore the PR-18.5
   matrix.
7. **What is the PR-18.5 reduced validation matrix?** It must be recorded in
   `docs/DECISIONS.md` before tuning runs. Task 6a.0.1 cannot produce a total
   without it.
8. **Does the N-sensitivity arm run on validation?** PR-13.6's 1,280 is
   test-only by PR-18.1's wording. Confirm it does not.
9. **D-047 and the merged 4.2.3 dry run.** It ran on "fold 0 (test year 2000)",
   which is now validation and now three months rather than twelve. Annotate
   the row, or leave it as the record of what was run?
10. **Does item 6's "each quarter's edges are estimated at that quarter's first
    origin" replace D-022's text, or sit alongside it?** D-022 names "the
    January month-end" explicitly.

---

## 9. Merge-conflict surface

Open PRs that touch a file this sweep would change. `origin/main` is `d1dbe67`.

| PR | Author | Overlapping files | Collision |
| :-- | :-- | :-- | :-- |
| #190 Task 4.2.4a AR/skip head | HTM3 | `notebook/*.ipynb`, `notebook/*.py`, `docs/DECISIONS.md`, `docs/module-reference.md`, `notebook/tests/test_starter_notebook.py` | High. Already `CONFLICTING` against main. It adds notebook cells and `docs/DECISIONS.md` rows |
| #197 Task 4.2.4a merge main and renumber | jsogarro | `notebook/*.ipynb`, `notebook/*.py`, `docs/DECISIONS.md`, `docs/module-reference.md`, `AGENTS.md` | High. Base is `tasks/Task_4.2.4a_AR_skip_Head`, not main. It renumbers decision IDs, which moves D-020, D-022, D-031 and D-047 if the renumbering is inverted per Heera's review |
| #198 Task 4.2.5a decomposition head | bonniewng | `notebook/*.ipynb`, `notebook/*.py`, `docs/DECISIONS.md`, `docs/module-reference.md`, `notebook/tests/test_starter_notebook.py` | High. Same notebook region and the same decision log |
| #193 Benchmark baselines 5.1 to 5.4 | Nirali282 | `notebook/*.ipynb`, `notebook/*.py` | High. Notebook only, and its baselines are scored per fold |
| #194 Task 5.1.1 SARIMA | taowayne2 | `notebook/*.ipynb`, `notebook/*.py`, `notebook/tests/test_starter_notebook.py` | High. Base is `tasks/Task_5.2.1_xgboost`, not main. SARIMA refits per test year, which is the cadence this sweep changes |
| #188 Task 5.2.1 XGBoost | taowayne2 | none of the sweep's files | Low. `src/abacus_core/benchmarks/` and its tests only |

No open PR touches `src/abacus_core/timing.py`, `tests/shared/test_timing.py`,
`tests/shared/test_experiment_contracts.py`, `docs/technical-specification.md`
or `config/`. Verified from `gh pr diff <N> --name-only` on each.

The notebook is the whole conflict. Five of the six open PRs edit it, and the
quarterly switch edits the Task 3.1.1, 3.1.2 and 4.1.3 cells plus every graph
count downstream. Landing the quarterly switch before #190, #193, #194, #197
and #198 would make each of them conflict. Landing it after means every merged
benchmark is written against the annual cadence.

---

## 10. Review additions (chat review, 2026-10-28)

Spot-checked against `origin/main` d1dbe67. Sections 3 and 4 confirmed at the
lines cited for `timing.py:507/540`, `TEST_MONTHS`, `FOLD_ASOF`, the 26-fold
asserts and `EDGES_DIGEST`. Four locations the sweep missed. The first
three came from the chat review; the fourth came from the timing build on
2026-10-30, where it was the only thing that failed a full quarterly run.

| file:line | current | required | spec row | status |
| :-- | :-- | :-- | :-- | :-- |
| `tests/shared/_walkforward.py:9` | docstring "Annual re-estimation means each fold is a fresh fit" | "Quarterly re-estimation"; the state-leak reasoning is unchanged | PR-3.3 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1349` (markdown) | "116/114/109/97 labels per fold at h=1/3/6/12, 26 folds" | 104 folds (40 validation, 64 test) | PR-18.1 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1936` | `t312_bad_fold` test block hard-coded `+ 12` | `+ TEST_MONTHS`, or leave: it is a negative fixture for the purge check and its length does not affect what it tests | none | inferred |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3355` (`.ipynb:3580`) | `edge_cache_get(EDGE_CACHE, 99, 6)` inside a `try`, asserting it raises `KeyError` | use `len(FOLD_ASOF)` as the fold id. Fold 99 is out of range at 26 folds and in range at 104, so the lookup succeeds and `assert t341_cache_raised` fails | PR-3.3 | verified |

---

## 11. Review additions (pull request #201, 2026-11-04)

Jamal's adversarial review of #201 and a second grep over the whole branch.
Every row here is applied on `tasks/Amend3_quarterly_switch`. The sweep missed
all of them: it searched for fold counts and `TEST_MONTHS`, and these are loop
bounds, batch shapes, prose and docstrings that carry the cadence without
naming it.

| file:line | current on `origin/main` d1dbe67 | required | spec row | status |
| :-- | :-- | :-- | :-- | :-- |
| `notebook/Abacus_Unified_STGNN_FINAL.py:2153`, `:2229`, `:3253`, `:3299` | four `for ... in range(26):` loops over folds | `range(len(FOLD_ASOF))` | PR-3.3 | J1, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:1549` | `assert len(records) == 26 * 4` | `len(FOLD_ASOF) * 4` | PR-3.3 | J1, applied #201 |
| `tests/shared/test_timing.py:162` | `later.train_positions[0] - earlier.train_positions[0] == 12` | `3` | PR-3.3 | J1, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3562`, `:3597` | 4.2.3 test-batch shape asserts pinned `(12, ...)` | `(TEST_MONTHS, ...)` | PR-3.3 | J2a, applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3630` | `assert 0.8 <= t423_mase <= 1.3` | Amendment 3 item 12's PR-19.1 (a) asserted on fold 0, with (c) printed and not asserted. The band fails at 1.3862 under the quarterly geometry | item 12 | applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:4603` (markdown, `:4740` after #194 and #188) | "Both are scored here on the same 26 rolling folds this notebook already built" | drop the count: "the same rolling folds this notebook already built, one per entry in `FOLD_ASOF`" | PR-3.3 | applied #201 |
| `notebook/Abacus_Unified_STGNN_FINAL.py:4657`, `:4742` (`:4794`, `:4879` after the merge) | `len(SARIMA_FORECASTS) + len(SARIMA_FIT_FAILURES) == 26 * len(HORIZONS)` and `len(XGBOOST_FORECASTS) == 26 * len(HORIZONS)` | `len(FOLD_ASOF) * len(HORIZONS)`. Both landed after this sweep, in #194 and #188, and both fail outright at 104 folds | PR-3.3 | applied #201 |
| `tests/shared/test_model_ar_skip.py:127-147`, `:714-786` | `real_folds()` builds `test_months=12` and `RealFoldTests` pins 26 folds, `folds[25]`, 12-origin test blocks and a `(12, 10)` matrix, under a docstring claiming "the pre-registration's 26 rolling folds per horizon" | `test_months=3`, 104 folds, `folds[103]`, 3-origin blocks, `(3, 10)`. The last fold's block is 2025-10 to 2025-12, so the December refusal leaves two origins standing rather than eleven. Landed in #190, after this sweep. It builds its own folds, so it would not have failed CI; it would have gone on asserting a geometry the pre-registration no longer has | PR-3.3 | applied #201 |
| `src/abacus_core/benchmarks/sarima_baseline.py:7-8` | docstring quoting PR-3.3 as "annual parameter re-estimation" | PR-3.3 no longer contains that phrase. Fitting once per fold is what the row requires at either cadence, so the behaviour is unchanged and only the quotation moves. Landed in #194, after this sweep | PR-3.3 | applied #201 |
| `src/abacus_core/timing.py:507`, `:540` | docstring "Rolling folds step annually by ``test_months``" and comment `# annual re-estimation` | the step is whatever the policy declares; the code was already generic | PR-3.3 | applied #201 |
| nothing on main | no code enforces PR-3.14's validation/test boundary trim | `timing.scoreable_validation_origins`, with 117 / 117 / 114 / 108 origins over 39 / 39 / 38 / 36 folds asserted in `tests/shared/test_timing.py` and in the notebook | PR-3.14 | applied #201 |
| `src/abacus_core/experiment_contracts.py:429` | `FROZEN_PREREG_HASH = None  # set once 1.1.6 is frozen` | the v1.3 digest from the freeze ledger, now that #200 has receipted it | PR-19.7 | applied #201 |
