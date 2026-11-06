# Amendment 3: documentation sweep

Read-only sweep of prose on `origin/main` at
`d1dbe675e6151a11d63d5d8b48257c258a8e775d` (2026-10-28 20:11:08 -0700),
read with `git archive origin/main`, not from a working tree.

Companion to `docs/sweeps/quarterly-switch-sweep.md`, which covers amendment
item 6 (quarterly re-estimation) in code, tests, config and docs. This sweep
covers the prose for the other nine items, and the item 6 prose that sweep
did not reach. A location already listed in sections 3 to 6 or section 10 of
that file is referenced by row and not repeated.

## 1. The ask

Heera Mathew on #201, 2026-10-29T23:44:37Z:

> HI @bonniewng - one quick question... should the scope of this sweep
> include the documentation ? decisions.md and techspec.md? that was the
> previous amendment 3 PR right? i am wondering if this is an unnecessary
> distraction here - which is focused on code changes?

He also wrote, same comment:

> And to be clear - i have NOT reviewed this PR. I recommend @jsogarro runs
> an adversarial review using superagent alongside an independent subagent
> run.. so the question is a broader question for both of u

Bonnie replied at 2026-10-29T23:52:20Z: "Code fix is the first order of
business but I'll do a sweep of documentation too."

**Scope difference, stated.** Heera named two files, `DECISIONS.md` and
`technical-specification.md`, and questioned whether documentation belongs
in #201 at all. This sweep covers every prose file in the repo, which is
wider than his two, because his question is about which fixes land where and
that cannot be answered without knowing how many there are. His narrower
reading is the one Q11 proposes to settle: the sweep is a list, not a commit
plan. No file is edited by this sweep.

**Excluded by instruction:** the amendment log in `docs/preregistration.md`
(lines 1305 to 1493), `docs/preregistration.FROZEN.md`, `docs/sweeps/`.

**Classes.** FIX is current-tense prose that is now wrong. ANNOTATE is a
historical record that stays as written and gains a bracket naming the
superseding row, the pattern #192 used for A-5 at `preregistration.md:129`.
SUPERSEDED DOC is a whole document mostly stale, counted rather than listed.

## 2. The ten items

Quoted from `docs/preregistration.md` on origin/main.

| # | Log line | What changed | Register row it rewrites |
| :-- | :-- | :-- | :-- |
| 1 | 1313 | Study start is 1990. The 80% pool-coverage rule is withdrawn as a gate and becomes a measurement | PR-3.2, line 881: "Study start = 1990. Pool vintage coverage is computed and reported as a measurement, not a gate; the ≥80% coverage date is the documented boundary between the proxied era and the genuine point-in-time era" |
| 2 | 1326 | Masking replaced by the oldest-vintage proxy, with a carve-out in Invariant 12 | PR-4.3, line 900: "fall back to the series' oldest available vintage ... Never masked, never any vintage other than the oldest"; PR-19.12, line 1073: "except values proxied under PR-4.3, which come from a post-dated vintage by design" |
| 3 | 1353 | N = 30 left unamended, deliberately. The sensitivity arm is not a contingency ladder | PR-13.3, line 998, unchanged: "N = 30, unconditional. No contingency ladder" |
| 4 | 1360 | SPGSCI and GOLDAMGBD228NLBM withdrawn from FRED, both dropped; four Part D rows unavailable | V-5, line 842: "GOLDAMGBD228NLBM availability ... Substitute (documented) or drop (documented) per A-8's mechanical rule" |
| 5 | 1371 | 56 reconciled candidates, 52 swept, node set 30 including the target, family m = 860 | PR-7.4, line 937: "m = 860 at N = 30"; PR-7.6, line 939: "the same m = 860 pairs" |
| 6 | 1395 | Annual re-estimation becomes quarterly. 64 test folds, 14,080 fits | PR-3.3, line 882: "Quarterly re-estimation · monthly origins · monthly vintage slicing"; PR-18.1, line 1052; PR-18.2, line 1053 |
| 7 | 1416 | Validation period 2000 to 2009 at test geometry. Test period 2010 to 2025 | PR-3.9, line 888: "Validation period: 2000–2009 ... under the same geometry as the test folds"; PR-11.1, line 979 |
| 8 | 1446 | Per-phase hyperparameter identification recorded before results. Validation runs a reduced matrix | PR-3.13, line 892; PR-18.5, line 1056: "What is reduced, and by how much, is recorded in `docs/DECISIONS.md` before tuning runs" |
| 9 | 1466 | `EDGES_DIGEST` invalidated. New digest pinned after the first quarterly build | No register row. D-031 is the governing decision |
| 10 | 1482 | V-7 re-timed from Task 1.1.4 to the ablation block | V-7, line 844: "Ablation block, before any Arm 2 run" |

Items 3 and 5 are already carried in the register and in `docs/DECISIONS.md`
D-026 (line 91, "Full coverage is 860"). They need no prose fix beyond the
hits listed below.

## 3. Item 1: study start

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `docs/technical-specification.md:417-420` | "the literal application of PR-3.2's rule to the 29 Part C predictors' real ALFRED vintage histories selects a study start of **2015-02-18**, not 1990" | PR-3.2 no longer sets study start by coverage. Study start is 1990 and 2014-11-25 is the proxied / point-in-time boundary | FIX | PR-3.2 | verified |
| `docs/technical-specification.md:198-203` | "One executed verification gate, `V-1` ... This is the most consequential open item in the repository right now" | V-1 is discharged, line 838 | FIX | V-1 | verified |
| `docs/technical-specification.md:514-542` | the §8.1 argument: "No subsequent document in this repository ... leaves the choice open" | A subsequent document does resolve it. Amendment 3 item 1 | FIX | PR-3.2 | verified, applied #201 |
| `docs/technical-specification.md:719-720` | "1. Resolve the study-start conflict (§8.1): everything else about the CPI wave's fold geometry depends on it" | first next step is discharged | FIX | PR-3.2 | verified, applied #201 |
| `docs/technical-specification.md:761` | traceability row "§8.1 Study-start conflict" | retarget at the amendment | FIX | PR-3.2 | verified |
| `verification/v1-alfred-vintages/report.md:3-9` | SUPERSEDED banner listing three things that replaced the 2015-02-18 result | add a fourth: PR-3.2 discharged V-1 under Amendment 3 item 1 | ANNOTATE | PR-3.2 | verified |

`docs/technical-specification.md:504-512` and `:544-548` are
quarterly-switch-sweep section 6.

`docs/preregistration.md:130`, `:138` and `:838` already carry the
`[Superseded ...]` bracket from #192. No change.

## 4. Item 2: masking replaced by the oldest-vintage proxy

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `docs/technical-specification.md:401-402` | "revision-prone releases whose first vintage postdates the fold origin are masked, never backfilled" | proxied from the oldest vintage, logged `vintage_proxy=True` | FIX | PR-4.3 | verified |
| `docs/technical-specification.md:94` | "a fully specified vintage-masking rule (pre-registration A-5, PR-4.1–PR-4.5)" | vintage-proxy rule; A-5's revision-prone masking is superseded, PR-4.5 stands | FIX | PR-4.3 | verified |
| `docs/technical-specification.md:526-530` | "at a 1990 start, 23–24 of the 29 Part C predictors would be masked (PR-4.3: no vintage, no feature)" | under DU-001 none is masked for want of a vintage; they are proxied | FIX | PR-4.3 | verified |
| `docs/technical-specification.md:754` | traceability row "§6 Vintage masking supersedes the fallback" | the fallback is reinstated in a restricted form | FIX | PR-4.3 | verified, applied #201 |
| `src/abacus_core/model/dataset.py:24-25` | "The reference months stay at or before the origin; the publication dates do not. PR-19.12 therefore holds for non-proxied series only." | PR-19.12 now carries the carve-out, so the invariant holds with proxied values exempted by the row itself, not broken | FIX | PR-19.12 | verified |
| `src/abacus_core/model/tensors.py:17` | "Nothing is carried forward, interpolated or read from a later vintage (PR-19.12)." | add the DU-001 exception, or cite the carve-out | FIX | PR-19.12 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3459` (`.ipynb:3703`) | "Invariant 12 is therefore not asserted here for proxied series." | same reword as `dataset.py` | FIX | PR-19.12 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3629` (`.ipynb:3878`) | printed line "Invariant 12 holds for non-proxied series only" | same reword | FIX | PR-19.12 | verified |
| `docs/DECISIONS.md:148` (DU-001) | "it supersedes PR-4.3 and Blueprint A-5. PR-4.3 will be amended." | PR-4.3 was amended, 2026-10-21, Amendment 3 item 2 | ANNOTATE | PR-4.3 | verified; cited `:133` when swept, now `:148` after #190's renumbering |
| `docs/DECISIONS.md:106` (D-044) | the same clause a second time: "DU-001 superseded it for the whole pipeline and says PR-4.3 will be amended, which has not happened yet" | same annotation. The sweep found only the DU-001 copy | ANNOTATE | PR-4.3 | verified, applied #201 |

`docs/preregistration.md:129` and `:140` already carry the bracket. No change.
`docs/DECISIONS.md:103` (D-038) already reads "under DU-001". No change.
`src/abacus_core/model/dataset.py:21-22` is quarterly-switch-sweep section 3.

## 5. Item 3: N = 30

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `docs/technical-specification.md:259-270` | the N = 30 arithmetic, ending "Amendment 3 settles this: N = 30 counts the CPI target among the thirty" | none. #192 patched this passage | none | PR-13.3 | verified |

No other prose states a contingency ladder over N. `docs/preregistration.md:998`
is unchanged by design, per the log.

## 6. Item 4: two series withdrawn

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `docs/preregistration.md:728-729` | stretch table rows 43 and 44, `SPGSCI†` and `GOLDAMGBD228NLBM† — verify availability` | both return HTTP 400 and are dropped under A-8 | ANNOTATE | V-5 | verified |
| `docs/preregistration.md:842` (V-5) | "GOLDAMGBD228NLBM availability" listed as a pending fact check | discharged: dropped | ANNOTATE | V-5 | verified |
| `verification/v1-alfred-vintages/pool_classified.md:61-62` | both rows marked **UNAVAILABLE**, "not on FRED" | none. The record agrees with the amendment | none | V-5 | verified |

`research/` and `resources/evidence/` name neither series. Verified by grep.

## 7. Item 5: node count and the Granger family

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `docs/technical-specification.md:289` | "A frozen list of ~15 construction-overlap pairs (e.g., `TCU`↔`INDPRO`, `T10Y3M`↔`GS10`)" | 5 pairs, frozen in `config/frozen_series_config_v1.json`. TCU-INDPRO is omitted because neither endpoint is a node | FIX | PR-7.4 | verified |
| `docs/DECISIONS.md:78` (D-013) | "The vintage check documents all 55 candidates — Part C's 30, Part D's 21, and 4 target/surrogate channels" | the reconciled universe is 56, of which 52 were swept. Dated 2026-09-24 | ANNOTATE | PR-7.4 | verified, applied #201 |
| `docs/DECISIONS.md:91` (D-026) | "Full coverage is 860: 30 nodes give 870 ordered pairs, minus 10 for the 5 overlap pairs" | none. Already the amended figure | none | PR-7.4 | verified |

The figure 918 appears nowhere on origin/main outside the amendment log.
Verified by grep over every `.md`, `.py`, `.ipynb` and `.json`.

## 8. Item 6: quarterly re-estimation, prose not in the other sweep

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3458` (`.ipynb:3702`) | "in some cases years after the fold's test year" | "the fold's test quarter" | FIX | PR-3.3 | verified, applied #201 |
| `src/abacus_core/timing.py:508` | "so every fold's test block picks up immediately where" | none. Cadence-neutral | none | PR-3.3 | verified |
| `notebook/Abacus_Unified_STGNN_FINAL.py:3521` (`.ipynb:3771`) | "the history as known at the fold's first test origin (D-022)" | none. Correct under quarterly; the stale text is inside D-022 itself | none | PR-3.3 | verified |

Already listed: `timing.py:507`, `:540`, `DECISIONS.md:85` (D-020), `:87`
(D-022), `:96` (D-031), `:113` (D-047) in section 6; the notebook asserts and
constants in section 3; `tests/shared/test_experiment_contracts.py:37` in
section 4; `tests/shared/_walkforward.py:9` and
`notebook/Abacus_Unified_STGNN_FINAL.py:1349` in section 10.

## 9. Item 7: validation period

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `docs/preregistration.md:224` | "Freezing on the development sample rather than the full span mirrors the isolation the Build Plan already applies to hyperparameter tuning (Task 6a.1.1)" | tuning no longer sits in 1990-1999, so the analogy no longer holds. The isolation argument for the stationarity freeze stands on its own | FIX | PR-3.9 | verified |
| `docs/DECISIONS.md:129` (D-064) | "an empirical question for the dev-sample tuning and the Phase 6 benchmark comparison" | tuning runs on the 2000-2009 validation period. Dated 2026-10-19, two days before the call | ANNOTATE | PR-3.9 | verified; this row cited `:122` (D-057) when swept. #190 renumbered: `:122` is now a different decision (AR weight decay, EX-05) and this text sits at `:129` (D-064) |
| `docs/DECISIONS.md:131` (D-066) | "the dev-sample lr grid (PR-3.9, PR-11.1) must span from 3e-5 ... up to 1e-2" | same. The grid itself is unaffected; the period it runs on is not the dev sample | ANNOTATE | PR-3.9 | verified; cited `:124` (D-059) when swept, now `:131` (D-066) |
| `notebook/oneoff_checks_report.md:153-181` | §8.4 table, `origins_checked` 312 for full-history series | none. A dated measurement over the 2000-2025 origin grid, not a fold or test-origin count | none | PR-3.9 | verified |

`docs/preregistration.md:79`, `:170`, `:230`, `:304` and `:888` were rewritten
by #192 and already state 2000-2009 validation and 192 test origins. No change.
`docs/technical-specification.md:507` and `:580-584` are quarterly-switch-sweep
section 6.

## 10. Item 8: hyperparameters and the cost of tuning

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `docs/technical-specification.md:660` | "the response is reactive (seed count, horizon count, or graph-arm count reductions), not a pre-committed contingency ladder" | PR-18.5 now requires the validation reduction to be recorded before tuning runs. The test-matrix statement stands; the tuning one does not | FIX | PR-18.5 | verified, applied #201 |
| `docs/DECISIONS.md` | no row records any phase's hyperparameter inventory | No DECISIONS.md row yet records a per-phase hyperparameter inventory. PR-3.13 postdates Phases 3 and 4. Their frozen settings are recorded: Phase 3 in D-029, Phase 4 in the regularisation and epoch-budget rows (D-064 and D-066 on main since #190's renumbering; they were D-057 and D-059 when this was swept). The hyperparameter sweep fills the gap | FIX, new content | PR-3.13 | verified |
| `src/abacus_core/model/tcn.py:32` | `HIDDEN_WIDTH = 16  # PR-11.1 starting default` | none. Still the starting default | none | PR-11.1 | verified |

`docs/preregistration.md:304` (A-10) was rewritten by #192. No change.

The PR-3.13 gap is the same finding as quarterly-switch-sweep section 7
("artifacts that do not exist yet"). It is listed here because it is a
documentation obligation, not a code one, and it is the one item on this
sweep that cannot be closed by editing existing prose.

## 11. Item 9: EDGES_DIGEST

All locations are quarterly-switch-sweep section 3
(`notebook/Abacus_Unified_STGNN_FINAL.py:3309`, the six `== 104` asserts) and
section 6 (`docs/DECISIONS.md:96`, D-031). No further prose on origin/main
states the digest or the 104 graph count. Verified by grep.

## 11a. Errata found while applying the sweep, not caused by any amendment

These are wrong on `origin/main` independently of Amendment 3. Logged, not
fixed: `docs/preregistration.md` is frozen at v1.3 and a correction needs an
amendment of its own.

**Ruled 2026-11-05 by Heera** ([#201 comment](https://github.com/jsogarro/abacus/pull/201#issuecomment-6670806614)):
no separate v1.4 for these four. None is load-bearing, and a v1.4 would change
the pre-registration hash and the freeze ledger for no analytical effect while
invalidating every manifest written under v1.3. All four are folded into the
next substantive amendment, Amendment 4. The rows below are relabelled
accordingly; `docs/preregistration.FROZEN.md` stays untouched.

| file:line | current | the fact | class | status |
| :-- | :-- | :-- | :-- | :-- |
| `docs/preregistration.md:294` (A-9, "Not bloat") | "A frozen list of ~15 pairs and one set-membership check" | `config/frozen_series_config_v1.json` carries exactly 5 `construction_overlap_pairs`, and the notebook asserts `len(t312_overlap) == 5`. The argument the sentence makes (a small frozen list, one membership check) is unaffected by the count | LOG ONLY | verified 2026-11-04 (#201). Not an erratum worth an amendment on its own; folded into Amendment 4 (Heera, 2026-11-05) |
| `docs/preregistration.md:224` | "Freezing on the development sample rather than the full span mirrors the isolation the Build Plan already applies to hyperparameter tuning (Task 6a.1.1)" | tuning sits in 2000-2009 now, so the analogy does not hold. The isolation argument for the stationarity freeze stands on its own | LOG ONLY | verified 2026-11-04 (#201). The sweep classed this FIX, which cannot be done: v1.3 is frozen and editing the file would break the ledger's hash and `FROZEN_PREREG_HASH`. Folded into Amendment 4 (Heera, 2026-11-05) |
| `docs/preregistration.md:728-729` | stretch table rows 43 and 44, `SPGSCI†` and `GOLDAMGBD228NLBM† — verify availability` | both return HTTP 400 and are dropped under A-8 | LOG ONLY | verified 2026-11-04 (#201). Classed ANNOTATE, same obstacle: the file is frozen. Folded into Amendment 4 (Heera, 2026-11-05) |
| `docs/preregistration.md:842` (V-5) | "GOLDAMGBD228NLBM availability" listed as a pending fact check | discharged: dropped | LOG ONLY | verified 2026-11-04 (#201). Same obstacle. Folded into Amendment 4 (Heera, 2026-11-05) |

## 12. Item 10: V-7 timing

| file:line | current | required | class | row | status |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `docs/technical-specification.md:590-598` | "§8.3 Verification executions `V-2` through `V-8`: not yet run ... remain open" | V-7 is re-timed to the ablation block, not Task 1.1.4. The section lists all seven under one timing | FIX | V-7 | verified |
| `docs/technical-specification.md:721` | "2. Execute `V-2`–`V-8` (§8.3) to certify the node set, transformation flags, and construction-overlap list" | V-7 is not a next step; it precedes the Arm 2 run | FIX | V-7 | verified, applied #201 |

`docs/preregistration.md:844` already reads "Ablation block, before any Arm 2
run". No change. Nothing in `src/`, `tests/` or the notebook names V-7.

## 13. SUPERSEDED DOC: docs/technical-specification.md

**Yes, and a banner would cover it.**

Line 3 reads:

> Status: draft, tracking the repository as of the pre-registration v1.1
> freeze (2026-09-24T04:10:27Z).

The current ledger entry is v1.3. The document is 769 lines and states its own
vintage, which is what makes a banner honest rather than a patch.

**Twenty stale passages, by cause:**

| Cause | Count | Lines |
| :-- | :-- | :-- |
| Item 1, study start | 6 | 198-203, 417-420, 504-512, 514-542, 544-548, 719-720, 761 (two of these are in the other sweep) |
| Item 2, masking | 4 | 94, 401-402, 526-530, 754 |
| Item 5, overlap pairs | 1 | 289 |
| Items 6 and 7, folds and origins | 2 | 507, 580-584 |
| Items 6 and 8, compute | 2 | 653-658, 660 |
| Item 10, V-7 | 2 | 590-598, 721 |
| Version vintage | 3 | 3, 44, 195-197 |

Five of those (504-512, 544-548, 580-584, 586-589, 653-658) are already in
quarterly-switch-sweep section 6, so fifteen are new here.

**What a banner would say.** That the document tracks v1.1; that Amendment 2
and Amendment 3 have landed since; that `docs/preregistration.md` and
`docs/DECISIONS.md` are the current authority wherever the two disagree; and
that §8.1 and the V-1 passages are discharged. Three sentences at the top,
next to the existing status line. That covers every row in sections 3, 4, 7,
10 and 12 above that lives in this file, which is thirteen of the fifteen.
The two it would not cover are §8.1's heading, which says "unresolved" in its
own title and reads as a live claim even under a banner, and line 289's
"~15 construction-overlap pairs", which is a figure a reader would take as
current. Those two are worth fixing in place.

No other document meets the bar. `docs/architecture.md`,
`docs/data-pipeline.md`, `docs/data-contracts.md`, `docs/development.md`,
`docs/module-reference.md`, `docs/README.md`, `README.md`, `AGENTS.md`,
`CLAUDE.md`, `CONTRIBUTING.md`, `data/README.md`, `docs/vscode-setup.md`,
`research/`, `resources/` and the `.claude/skills/` files carry no statement
any amendment item supersedes. Verified by grep for fold cadence, fold and
origin counts, study start, masking, the run matrix, the Granger family size
and the verification gates.

## 14. Summary

**Hits per item.** Rows classed `none` are counted separately as "checked,
no change".

| Item | FIX | ANNOTATE | Checked, no change | Total |
| :-- | --: | --: | --: | --: |
| 1 study start | 5 | 1 | 0 | 6 |
| 2 vintage proxy | 8 | 1 | 0 | 9 |
| 3 N = 30 | 0 | 0 | 1 | 1 |
| 4 withdrawn series | 0 | 2 | 1 | 3 |
| 5 Granger family | 1 | 1 | 1 | 3 |
| 6 quarterly | 1 | 0 | 2 | 3 |
| 7 validation period | 1 | 2 | 1 | 4 |
| 8 hyperparameters | 2 | 0 | 1 | 3 |
| 9 EDGES_DIGEST | 0 | 0 | 0 | 0 |
| 10 V-7 timing | 2 | 0 | 0 | 2 |
| **Total** | **20** | **7** | **7** | **34** |

One SUPERSEDED DOC, `docs/technical-specification.md`, holding 15 of the 20
FIX rows. A banner covers 13 of its 15.

**Hits per class and where they live.** `gate-scope.sh`'s `DOC_ONLY` pattern
is `^(docs/|\.cursor/|\.vscode/|README\.md$|AGENTS\.md$|CLAUDE\.md$|\.github/CODEOWNERS$)`,
so a diff confined to it runs no CI steps. Anything under `notebook/`,
`src/`, `tests/` or `verification/` falls outside it, and a notebook change
also triggers the heavy tier, a full notebook execution over an hour.

| Class | docs/ only | notebook/ or src/ | other | Total |
| :-- | --: | --: | --: | --: |
| FIX | 16 | 4 | 0 | 20 |
| ANNOTATE | 6 | 0 | 1 (`verification/`) | 7 |
| **Total** | **22** | **4** | **1** | **27** |

The four outside `docs/` are all item 2, all one clause each:

- `src/abacus_core/model/dataset.py:24-25`
- `src/abacus_core/model/tensors.py:17`
- `notebook/Abacus_Unified_STGNN_FINAL.py:3459` (`.ipynb:3703`)
- `notebook/Abacus_Unified_STGNN_FINAL.py:3629` (`.ipynb:3878`)

Plus one item 6 notebook line, `:3458` (`.ipynb:3702`), already counted under
item 6.

A `src/abacus_core/model/*.py` edit does not stale the `data/derived-v5`
manifests: `materialize._source_digest` hashes top-level `abacus_core/*.py`
only (D-036, `DECISIONS.md:101`). A notebook edit needs the export
regenerated in the pinned image and will run the heavy tier.

## 15. Method

Read from `git archive origin/main`, extracted to a scratch directory, not
from any working tree. Every line number above was taken from that
extraction. Searched: all 36 `.md` files outside `.git`, the notebook's
markdown cells through its Python export, every docstring and comment in
`src/`, `tests/`, `notebook/`, `scripts/` and `ci/`, and `config/*.json`.
Search terms, per item: the 80% coverage rule and 2014-11-25; mask, masking,
latest-revision, vintage_proxy, revision-prone; contingency ladder; SPGSCI
and GOLDAMGBD228NLBM; 918, 930, 55 candidates, m = 860; annual, annually,
fold year, test year, test block, re-estimation, 26 folds; 1990-1999,
development sample, nested walk-forward, inner window, 60-84, 312 origins;
hyperparameter, A-10; V-7, L_max, Task 1.1.4; EDGES_DIGEST and 104.

Nothing was edited. No file outside `docs/sweeps/` was touched.
