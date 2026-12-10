# Pre-registration freeze ledger

Append-only. Each entry records the exact bytes of `docs/preregistration.md` at
the moment a version was frozen.

**Entries are never edited and never removed.** A frozen version stays in this
ledger verbatim even once it is superseded, because the point of the record is
to make it checkable after the fact that a result was declared before the data
was seen. Correcting an entry in place would destroy the only thing it is for.

A change to the pre-registration after a freeze is a **dated amendment**: a new
entry appended below, with its own version, hash, commit and timestamp, plus
what changed and why. It is never an edit to the entry above it.

**Which commit an entry cites.** An active ruleset permits squash merging only,
so a branch commit cannot survive a merge: squashing rewrites the amendment's
bytes into a new commit on `main` and leaves the original unreachable from
`main`'s ancestry. A ledger entry is therefore written **after** the amendment
merges, and cites **the squash commit on `main`** that carries the bytes — never
a commit on the amendment's own branch, and never a pull-request ref. The test
an entry must pass is `git merge-base --is-ancestor <commit> origin/main`.

---

## v1.0

| Field | Value |
| --- | --- |
| Version | 1.0 |
| SHA-256 | `cc2e071a9e0726168eb77cc5665506d3384d6b1089c3f5ab1907001b67e5a11e` |
| Commit | `7496f6727dfc8cebe73eac06457fc437878255a2` |
| Frozen at | 2026-09-24T01:23:40Z |

**Content.** `docs/preregistration.md` is Blueprint v5 Part F.2 verbatim, committed
as-is apart from Google Docs export escapes.

**Open at the time of freezing.** Two §20 decisions were still open when this
version was frozen, and neither is resolved by it:

- **O-1** — the operational success criterion, and whether it is h = 6 alone or
  h = 6 and h = 1.
- **O-2** — the significance level. The blueprint recommends 10%. O-2 is settled
  first, because O-1 cites it.

Freezing v1.0 does not close them. Whichever way they are decided, the decision
arrives as a dated amendment below, not as a change to the text this entry
hashes.

### Verify this entry

From the repository root, at the recorded commit:

```
git show 7496f6727dfc8cebe73eac06457fc437878255a2:docs/preregistration.md | shasum -a 256
```

Expected output:

```
cc2e071a9e0726168eb77cc5665506d3384d6b1089c3f5ab1907001b67e5a11e  -
```

To check the working tree against the same entry instead:

```
shasum -a 256 docs/preregistration.md
```

A mismatch means the working copy is not v1.0. That is not in itself a fault —
it is what an amendment looks like before its entry is appended — but no result
may be reported against a pre-registration whose hash matches no entry in this
ledger.

---

## v1.1

| Field | Value |
| --- | --- |
| Version | 1.1 |
| SHA-256 | `afd42140da3405b0a99a34cc25b3a2dd7ef6ef766edb6e20806d879ff9e44d32` |
| Commit | `a2bc830199a0145df2236d383f2b4702868616d0` |
| Frozen at | 2026-09-24T04:10:27Z |
| Amends | v1.0 |

**Content.** Blueprint v5 Part F.2 as amended by Amendment 1, which is recorded
in the amendment log at the end of `docs/preregistration.md`.

**What changed from v1.0.** Amendment 1, decided by Heera Mathew on 2026-09-23
and recorded in #phase-1-data-engine, closes the three items left open at the
v1.0 freeze:

- **O-2 / PR-16.6** — significance level set to 10% for the primary
  Giacomini–White test, with n_eff reported alongside every significance
  statistic.
- **O-1 / PR-1.5** — operational success criterion set, with h = 6 as the sole
  gating horizon. h = 1, h = 3 and h = 12 are reported in full but do not gate.
- **Test-origin count** — 312 across 26 folds (2000-01 to 2025-12), with the
  scoreable count and n_eff now stated per horizon rather than conflated.
- **Correction (a)** — §20's O-2 row repointed from PR-15.6 to PR-16.6.

**No out-of-sample result existed at the time of this amendment.** Both §20
items that the v1.0 entry records as open are closed by this version.

### Verify this entry

```
git show a2bc830199a0145df2236d383f2b4702868616d0:docs/preregistration.md | shasum -a 256
```

Expected output:

```
afd42140da3405b0a99a34cc25b3a2dd7ef6ef766edb6e20806d879ff9e44d32  -
```

---

## v1.2

| Field | Value |
| --- | --- |
| Version | 1.2 |
| SHA-256 | `7e42212ffa099b79772b9c952e45abd01f8211486d3158f24fe1fe7a87523e4c` |
| Commit | `3963978a4313f4f5389a2a440c9bcb2310796d6c` |
| Frozen at | 2026-09-28T15:41:22Z |
| Amends | v1.1 |

**Content.** Blueprint v5 Part F.2 as amended by Amendments 1 and 2, both
recorded in the amendment log at the end of `docs/preregistration.md`.

**What changed from v1.1.** Amendment 2 widens PR-19.1 from an exact equality to
a tolerance band. The invariant now reads that a naive random-walk forecast
scores *approximately* MASE = 1.000, with a tolerance range of 0.8 to 1.3, on
every fold and every target.

**Why PR-19.1 changed.** PR-15.1 defines the MASE denominator in-sample per
fold. A held-out random-walk MAE need not equal that training-window MAE, so its
MASE need not be exactly 1.000. The
[review of #12](https://github.com/jsogarro/abacus/pull/12#discussion_r4089081394)
reported 0.878970 on a synthetic fold. That is what moved the invariant away
from exact equality; the particular 0.8 to 1.3 band is the rule proposed in
[the approval of #15](https://github.com/jsogarro/abacus/pull/15#pullrequestreview-5320826734).

**No out-of-sample result existed at the time of this amendment.**

**Commit reachability.** The commit recorded against v1.1 above,
`a2bc830199a0145df2236d383f2b4702868616d0`, is not in `main`'s ancestry: #16 was
squash-merged, so the bytes reached `main` as a new commit and the original
remained only on the amendment branch and GitHub's `refs/pull/16/head`. v1.1's
verify command therefore reproduces only where that object is still fetchable,
not from `main` alone. This entry is recorded under the convention stated in the
preamble — it cites the squash commit on `main` — and so verifies from a fresh
clone with no branch or pull-request ref. **v1.1's entry is left exactly as
written**, because the ledger is append-only and a correction belongs in a later
entry rather than in the one it corrects.

### Verify this entry

```
git show 3963978a4313f4f5389a2a440c9bcb2310796d6c:docs/preregistration.md | shasum -a 256
```

Expected output:

```
7e42212ffa099b79772b9c952e45abd01f8211486d3158f24fe1fe7a87523e4c  -
```

To confirm the cited commit is reachable from `main` rather than from a branch:

```
git merge-base --is-ancestor 3963978a4313f4f5389a2a440c9bcb2310796d6c origin/main && echo ok
```

---

## v1.3

| Field | Value |
| --- | --- |
| Version | 1.3 |
| SHA-256 | `7b09a3c5febe9344709c74d4414bb51edaa386e19473c3e3691376669ad25ead` |
| Commit | `55c33135d8fa4feaf6980d879c7f72500b0aff40` |
| Frozen at | 2026-11-02T23:31:11Z |
| Amends | v1.2 |

**Content.** Blueprint v5 Part F.2 as amended by Amendments 1, 2 and 3, all
recorded in the amendment log at the end of `docs/preregistration.md`.

**What changed from v1.2.** Amendment 3, twelve items. Items 1 to 10 were
decided by the team on the 21 October call and by Heera Mathew in
[#144](https://github.com/jsogarro/abacus/pull/144), with the vintage evidence
in [#122](https://github.com/jsogarro/abacus/pull/122). Items 11 and 12 were
ruled by Heera Mathew on [#199](https://github.com/jsogarro/abacus/issues/199),
[#201](https://github.com/jsogarro/abacus/pull/201) and
[#204](https://github.com/jsogarro/abacus/pull/204), and reached `main` in the
revision that #204 merged.

1. **PR-3.2, study start.** The ≥80% pool-coverage rule cannot be satisfied
   under any of the three defensible readings of A-5's candidate pool. The
   study start stays 1990, coverage becomes a reported measurement rather than
   a gate, and the ≥80% date under the harshest reading, 2014-11-25, becomes
   the documented boundary between the proxied era and the genuine
   point-in-time era. V-1 is discharged.
2. **PR-4.3 and PR-19.12, masking replaced by the oldest-vintage proxy.** Under
   DU-001 a revision-prone series whose origin precedes its first ALFRED
   vintage falls back to its oldest available vintage instead of being masked.
   Invariant 12 gains a carve-out confined to proxied values, which are logged
   `vintage_proxy=True`, and five control steps are recorded, two ex ante and
   three ex post.
3. **PR-13.3, N = 30 left unamended, deliberately.** The N-sensitivity arm at
   N = 20 and N = 40 is a sensitivity analysis, not a contingency ladder, so
   the row stands and the entry records why.
4. **V-5, two series withdrawn from FRED.** `SPGSCI` and `GOLDAMGBD228NLBM`
   both return HTTP 400 and are dropped under A-8's mechanical rule. Neither is
   in the 30-node set, so V1 is unaffected.
5. **PR-7.4, PR-7.6 and §A, the node count and the Granger family.** N = 30
   counts the CPI target among the thirty, so the family is 870 ordered pairs
   less 10 construction-overlap pairs, giving m = 860. The earlier m ≈ 918 is
   arithmetically impossible at N = 30 and is superseded wherever it appears.
6. **PR-3.3, PR-18.1 and PR-18.2, quarterly re-estimation.** Re-estimation
   moves from annual to quarterly, with origins and vintage slicing unchanged
   at monthly. The run matrix becomes 64 quarterly test folds, 12,800 core OOS
   fits plus 1,280 N-sensitivity fits for 14,080 in total, and the budget
   restates to 78.2 / 117.3 / 234.7 / 469.3 GPU-hours at 20 / 30 / 60 / 120
   seconds per fit.
7. **PR-3.9, a real validation period.** Tuning moves off sub-windows inside
   the 1990-1999 development sample and onto a validation period of its own,
   2000-2009 at 120 monthly origins, under the same 120-month rolling geometry,
   purge and embargo as the test folds. The test period is 2010-2025 at 192
   monthly origins and is never touched by tuning or validation. PR-11.1 and
   A-10 carried the superseded nested walk-forward mechanism and are replaced.
   The cost is stated rather than hidden: the test period falls from 26 fold
   years to 16 and n_eff at h = 6 from roughly 51 to roughly 31, which is
   accepted because Amendment 1 made h = 6 the sole gating horizon and PR-15.5
   made h = 12 descriptive.
8. **PR-3.13 and PR-18.5, hyperparameters and the cost of tuning them.** Each
   phase owner records the hyperparameters that phase exposes in
   `docs/DECISIONS.md` before that phase's results are seen, and the reduced
   validation-period matrix, what is reduced and by how much, is recorded
   before tuning runs.
9. **`EDGES_DIGEST`.** Item 6 invalidates the pinned hash of the 104 annual
   (fold, horizon) graphs: quarterly re-estimation produces 256 test graphs
   over 64 test folds, built from different as-of histories. A new digest is
   computed and pinned after the first quarterly build and D-031's rule resumes
   against that value. The old digest is retained in the decision log.
10. **V-7 timing.** The Arm 2 d\*/L_max determination moves from Task 1.1.4 to
    the ablation block, before any Arm 2 run, following D-046. The data window
    is unchanged at each series' own history up to 1999-12.
11. **PR-3.9 and PR-3.14, validation forecasts whose labels land in the test
    period.** A target at origin t and horizon h is realised at t+h (A-1), so a
    forecast from an origin in the last h months of the validation period has
    its label realised at or after 2010-01, and tuning would score it against a
    CPI value drawn from the test period. A validation forecast at horizon h is
    now scored only if its label is realised on or before 2009-12, trimmed to
    whole quarters so that no quarterly fold is partly scored. Scoreable
    validation origins are 117 / 117 / 114 / 108 across 39 / 39 / 38 / 36 folds
    at h = 1 / 3 / 6 / 12, the last scored quarter being Q3 2009 / Q3 2009 /
    Q2 2009 / Q4 2008. PR-3.5's embargo is not applied at this boundary:
    validation folds and test folds are fitted separately on separate windows,
    and the trim removes the offending forecasts outright rather than buffering
    them. The fold geometry is unchanged, including the 120-month span, the
    purge, the in-fold embargo, the quarterly step and the fold-id sequence.
    Ruled by Heera Mathew on #199 and #201, 2026-10-30, before any tuning run.
12. **PR-19.1, naive random-walk MASE, rewritten to test the code rather than
    the economy.** Amendment 2 replaced exact equality with the 0.8 to 1.3 band
    when the only measurement available was 0.879, on a synthetic fold. Measured
    on validation folds only, at h = 6, the band does not hold: the median
    out-of-sample random-walk MASE is 1.97 under quarterly re-estimation, 8 of
    40 folds inside the band, and 2.29 under annual, 1 of 10. The computation
    was checked before the band was, numerator and denominator reading the same
    horizon and the same target transform. The ratio is the random walk's
    test-window mean absolute error over its own training-window mean absolute
    error, so it measures how much more volatile a test window was than the
    window the model trained on. That is a property of the economy, and no fixed
    band separates a scoring bug from a volatile period. The middle cell of
    PR-19.1 is therefore replaced by three checks: **(a)** the MASE scorer,
    applied to the matched-horizon random walk over each fold's own training
    window, returns 1.000 to floating-point tolerance on every fold and every
    horizon; **(b)** on synthetic data without regime change, the random walk's
    out-of-sample MASE averages 1.000 within a tolerance fixed by simulation
    before any real result; **(c)** real-data out-of-sample random-walk MASE is
    reported per fold and not asserted. Status is unchanged at [LOCKED] and only
    the middle cell moves. (a) and (b) are implemented in Task 6b.1.1's MASE
    scorer; until that scorer exists, the Task 4.2.3 notebook cell asserts (a)
    on fold 0 and reports the out-of-sample ratio without asserting it. Ruled by
    Heera Mathew on #204.

v1.3 also carries consistency edits from Heera Mathew's review that are not
amendment items: A-5's masking row, study-start row, "Why necessary" and "Why
masking, not backfilling" paragraphs, and the V-1 gate row each gain a bracket
naming the row that supersedes them, with original text unchanged; and the Part
C heading is corrected to 31 candidate rows (N = 30).

The revision in #204 carries five more that are likewise not amendment items.
PR-3.9's row is qualified by PR-3.14, so it no longer overstates itself. A-3
states the validation fold count the section never gave, 40 quarterly folds at
ids 0 to 39, and which of them carry scoreable origins at each horizon. B.2 no
longer says the A-5 verification gates the study-period lock, because PR-3.2
discharged that gate under item 1. B.1's reactive lever moves from Arm 4 to
Arm 3, because A-7 credits relational structure only against Arm 4 and Arm 5, so
neither of those can be a lever. And item 9 records that the 40 validation folds
carry 160 graphs on the same terms as the test folds' 256, so the digest covers
all 416 (fold, horizon) graphs under one fold-id sequence, 0 to 103, rather than
the 256 test subset.

**Where the validation and test boundary came from.** Items 6 and 7 were
reviewed by Heera Mathew in
[the review of #192](https://github.com/jsogarro/abacus/pull/192#pullrequestreview-5688205937),
which moved the split from 2000-2010 and 2011-2025 to 2000-2009 and 2010-2025,
on the grounds that 2000 to 2010 is eleven years of validation rather than ten.
Every figure derived from those spans moved with them: the origin and fold
counts, the per-horizon scoreable counts and n_eff, the fits table, the budget,
and the test-graph count in item 9. The figures above are the post-review ones.
Item 11 is the remaining consequence of that split, raised on #199 once the
quarterly fold geometry was built.

**The superseded earlier text.** `d1dbe675e6151a11d63d5d8b48257c258a8e775d`
carried an earlier Amendment 3 text, SHA-256
`28436a0a1d329b5af515f8b0436cc27cb726c4dee399b555503e5f1d16f2988b`, on `main`
from 2026-10-29 until #204 merged on 2026-11-02. It was revised before any run
used it: `FROZEN_PREREG_HASH` was never set, so no `ExperimentRun` ever recorded
that text's hash, and no fold of the pre-registered run matrix had been fitted.
This entry supersedes it. The earlier text was never frozen and has no entry of
its own, so no entry above is edited and the ledger stays append-only.

**No test-period result existed at the time of this amendment, with one
disclosed exception:** the decomposition-head comparison of 27 October, which
read 2000-2010 and is withdrawn under
[#198](https://github.com/jsogarro/abacus/pull/198). It bears on none of these
items. Item 12's measurements are of the random-walk benchmark on validation
folds only, 2000 to 2009, and score no test origin.

**Not part of the amendment.** The superseded commit
`d1dbe675e6151a11d63d5d8b48257c258a8e775d` also carried two `AGENTS.md`
repository rules agreed on the 25 October call, which are working conventions
rather than pre-registered design: every `.py` module built outside the notebook
is called from the notebook in the same pull request that adds it, and a
pull-request branch is kept current by merging `main` into it, never by rebasing
or force-pushing. They change no row of the pre-registration and are recorded
here only because they arrived with the text this entry supersedes. The commit
this entry cites touches `docs/preregistration.md` and nothing else.

### Verify this entry

```
git show 55c33135d8fa4feaf6980d879c7f72500b0aff40:docs/preregistration.md | shasum -a 256
```

Expected output:

```
7b09a3c5febe9344709c74d4414bb51edaa386e19473c3e3691376669ad25ead  -
```

To confirm the cited commit is reachable from `main` rather than from a branch:

```
git merge-base --is-ancestor 55c33135d8fa4feaf6980d879c7f72500b0aff40 origin/main && echo ok
```

---

## v1.4

| Field | Value |
| --- | --- |
| Version | 1.4 |
| SHA-256 | `b3c206d9c3a47c19de52518a748b41a08a38da2df007c562389e21ad8f98f814` |
| Commit | `12ecc7ef5b17719fe94f985ecde1cb550e279718` |
| Frozen at | 2026-11-22T19:58:53Z |
| Amends | v1.3 |

**Content.** Blueprint v5 Part F.2 as amended by Amendments 1, 2, 3 and 4, all
recorded in the amendment log at the end of `docs/preregistration.md`.

**What changed from v1.3.** Amendment 4, dated 2026-11-22, thirteen items,
recorded in [#218](https://github.com/jsogarro/abacus/pull/218). Items 1 to 9
and 11 to 13 were decided by Heera Mathew, and item 10 by the team (DU-010).
Items 1 to 7 register the hyperparameter search that DU-007 approves, as
PR-3.13 and PR-18.5 require. Items 8 to 10 record the measured fit rate and the
device rule. Item 11 folds in four errata. Item 12 registers the Granger
reference at h = 1, and item 13 the forecast-comparison battery of
[#225](https://github.com/jsogarro/abacus/pull/225).

1. **PR-11.1 and A-10, the tuned settings and the search.** Eight settings are
   tuned over the fixed candidate values of DU-007: the AR-head short-lag
   count, the volatility SD window, learning rate, hidden width, shared
   dropout, the epoch budget, the forecast-all loss weight λ and the minimum
   Granger residual df. The candidates are fixed joint profiles held in
   `src/abacus_core/tuning/registry.py`, registry digest
   `7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb`. The
   search runs on Arm 1 at N = 30 in eight cells, the four horizons by CPI-only
   and forecast-all, as a head screen, an initial-profile pass and one
   cross-block, and then stops. The winner of a cell is the complete candidate
   with the minimum pooled MSE of the 3-seed ensemble-mean CPI forecast. Arms 2
   to 5 and the N = 20 and N = 40 sensitivity inherit the selected settings and
   are fitted anew without retuning. PR-11.1's middle cell is replaced, and
   A-10's "Not a separately named, separately costed pre-registered exercise"
   is withdrawn and annotated in place.
2. **PR-3.8, the epoch budget.** The three bars stand: no early stopping, a
   fixed epoch budget, no in-fold validation carve-out. The budget becomes a
   tuned setting of 20 or 40 epochs per candidate profile, and the selected
   profile's budget is frozen for the out-of-sample run. DU-007 supersedes
   D-066's fixed 20 epochs only.
3. **PR-10.3 and A-4, six head profiles.** The AR head's short-lag count (1, 3
   or 6) and SD window (6 or 12 months) are tuned together as six joint
   profiles. Three lags and 12 months is A-4's head and the baseline.
4. **PR-15.6, A-14 and PR-18.5, seeds and the validation matrix.** The
   out-of-sample run keeps five seeds. Validation-period tuning uses three and
   runs on Arm 1 at N = 30 only, which is the reduction PR-18.5 requires to be
   recorded, chosen on compute grounds. The budget is at most 24,000 validation
   fits on 40 folds, of which at most 22,800 contribute a scored forecast under
   PR-3.14's trim. Two de-escalation scenarios are pre-specified and inactive.
5. **PR-11.3, minimum Granger residual df.** A new row. The floor below which a
   pair is left untested (D-025) is tuned over 15, 20 and 30, with 30 the
   baseline. PR-11.2's p = 6 and Fourier-2 and PR-7.5's q = 0.05 stay frozen.
   One caveat is carried: the floor is selected by forecast loss, so q = 0.05
   does not by itself guarantee nominal FDR for the selected graphs.
6. **PR-14.3, A-13 and PR-1.5, benchmark tuning.** The bridge regression (six
   profiles), SARIMA (four order rules) and XGBoost (13 profiles) are tuned per
   horizon on validation folds only, by minimum pooled MSE on the common
   scored-origin mask, with exact ties to the candidate ID that sorts first as
   text (DU-009). One configuration per benchmark per horizon is frozen and
   refitted out of sample, and validation and test metrics are never pooled.
   One SARIMA fitting ladder applies on validation and test folds alike, with
   S1 as the labelled fallback, and SARIMA estimates on as-of CPI levels
   (DU-011). Each model is scored on every origin it forecast; a comparison
   between two models, PR-1.5's gate included, uses the origins both reached
   (D-094, corrected 2026-11-19). PR-14.3's "one configuration" is reworded to
   "one feature pool".
7. **PR-12.6, the auxiliary target.** A new row, closing §12. The forecast-all
   label for a non-CPI node is the horizon-average change of its level
   representation, entering the loss only when the node is present at the
   origin and both endpoints are published by the cutoff or are verified DU-001
   proxies. n_aux = K − 1 stays fixed when a node is masked. DU-007 resolves
   D-063.
8. **PR-18.3, the fit was timed.** PR-18.3 said no timing pilot would run. The
   matrix has since been timed to size compute, on CPU in D-079 and on GPU in
   D-084.
9. **PR-18.2 and Amendment 3 item 6, the measured rate.** Amendment 3 item 6
   said no fit had been timed on GPU. PR-18.2's four rates stay as the planning
   ledger, and the rate measured on 8 and 9 November 2026 for the Arm 1 model
   trained on CPI alone is recorded beside them as a measurement that is not
   asserted.
10. **PR-19.6, determinism is read per device class.** The same seed and
    configuration produce identical numbers on a fresh machine of the same
    device class. The registered run fits on CUDA only, in validation tuning
    and out of sample alike, and CPU and CUDA numbers are neither equated nor
    held to a tolerance. The team confirmed DU-008 on 2026-11-17 (DU-010).
11. **A-9, A-6, the stretch table and V-5, four errata.** Found by the
    Amendment 3 documentation sweep and ruled by Heera Mathew on
    [#201](https://github.com/jsogarro/abacus/pull/201): A-9's frozen list
    carries 5 construction-overlap pairs where the text said about 15; A-6's
    analogy to tuning isolation no longer holds; stretch-table rows 43 and 44,
    `SPGSCI` and `GOLDAMGBD228NLBM`, are dropped under A-8; and V-5's
    availability check for the second is discharged by that drop.
12. **PR-7.3, A-6.1 and DU-003, the Granger reference at h = 1.** The edge test
    at h = 1 uses a restricted wild bootstrap of the HC3 Wald statistic:
    Rademacher weights on the restricted residuals, 1,999 draws extended to
    19,999 when p < 0.05, and a seed hashed from (fold, h, cause, effect)
    (DU-003 as amended on 2026-11-21 in #224; DU-012). Its smallest p-value is
    1/20,000, so the h = 1 BY count is floor-limited and reported as such. At
    h = 3, 6 and 12 the test keeps fixed-b, with its shared-volatility rejection
    rates disclosed in D-034. The h = 1 edges moved `EDGES_DIGEST` to
    `ad3da7a483c2738af48bbbed962195c94a774434db8116bbf19ac43c7013c353`
    (D-031). The BH family at q = 0.05 and DU-002 are unchanged, and no gate
    limit was changed.
13. **A-15, PR-1.5, PR-15.5 and PR-16, the forecast-comparison battery.**
    Registered from #225's D-096, D-098 and D-099 (DU-013): Giacomini-White is
    the primary test against every benchmark, with a fixed-b Monte Carlo
    reference; Clark-West is supplementary, for the AR/SARIMA comparison
    only; squared-error loss at alpha 0.10; HAC weight 1 on lags 1 to h − 1;
    a non-positive variance refused, never floored; a tail-aware direction
    guard; each pair on its own origins, with its counts reported; typed
    not-estimable records, h = 12 descriptive and n_eff never used as T. The
    freeze's MASE reference follows PR-15.1. No coverage floor is registered,
    PR-16.3 stands, and no registered quantity, test, threshold or family
    changes.

**How the rows moved.** In Parts A to C every edit is a bracketed annotation
appended to the passage it qualifies, with the original text unchanged: A-4's
AR-head row, A-6, A-6.1's test-statistic row, A-9, A-10's table row and
rationale, A-13's XGBoost row, A-14's seed-aggregation row, B.1's timing
bullet, stretch-table rows 43 and 44, and V-5. In the Part F register PR-1.5,
PR-3.8, PR-7.3, PR-10.3, PR-11.1, PR-14.3, PR-15.6, PR-18.2, PR-18.3, PR-18.5
and PR-19.6 are rewritten in place and marked `[LOCKED - Amendment 4]`, and
PR-11.3 and PR-12.6 are new rows. The version line at the head of the file
moves from 1.3 to 1.4.

**No ST-GNN test-period forecast error existed at the time of this amendment;
benchmark test-period error did, and is disclosed.** The candidate registry was
fixed on the #213 branch on 2026-11-06 and reached `main` byte-identical in
`c5975a1` on 2026-11-14; its candidate tables are unchanged since, and its
h = 1 reference constant changed in #224 (`5d40393`). No ST-GNN forecast error
on a test origin had been computed. Timing runs fitted the test folds, on CPU
under D-079 and on GPU on 8 and 9 November 2026, and wrote forecasts with no
labels attached. For the benchmarks, the SARIMA and XGBoost pooled-error code
has been on `main` since 2026-11-02, D-070's count dates from 2026-11-01, and
four executed notebooks carrying pooled benchmark error were tracked on the
#215 branch from 2026-11-09 until 2026-11-15. A repo-wide review on 17 and 18
November 2026 fitted the benchmarks on test folds 40 to 103 to count
convergence, and the rule that the SARIMA ladder applies on test folds was
adopted after those counts were seen. The amendment discloses these as
limitations of the benchmark tuning in item 6. D-069's withdrawn run stands as
Amendment 3 disclosed it.

The commit this entry cites touches `docs/preregistration.md` and
`docs/DECISIONS.md`, where it adds DU-010, DU-012 and DU-013 and dated notes on
D-024, D-027 and D-094.

### Verify this entry

```
git show 12ecc7ef5b17719fe94f985ecde1cb550e279718:docs/preregistration.md | shasum -a 256
```

Expected output:

```
b3c206d9c3a47c19de52518a748b41a08a38da2df007c562389e21ad8f98f814  -
```

To confirm the cited commit is reachable from `main` rather than from a branch:

```
git merge-base --is-ancestor 12ecc7ef5b17719fe94f985ecde1cb550e279718 origin/main && echo ok
```

---

## Note, 2026-12-09: design updates after v1.4 (Amendment 5)

This is a dated note. It adds no version. v1.4 remains the final frozen
pre-registration: `docs/preregistration.md` is unchanged and
`ExperimentRun.FROZEN_PREREG_HASH` still pins the v1.4 digest recorded above.
There is no v1.5 because every recorded fit carries the v1.4 hash and
`read_fit` refuses a fit whose hash differs from the pin.

Amendment 5 is the set of rows below, registered in `docs/DECISIONS.md`, which
holds their full text. DU-015 keeps Arm 1 v1 as the frozen primary.

**Rows, each with the pull request and the date it reached `main`.**

- DU-014 (2026-11-28): Step 0, Arm 1 v2, a new network design from the D-066
  leak-down trace. Amendment 5 item 1. #245, 2026-12-04.
- DU-015 (2026-11-28): Step 1 power options, Arm 1 v1.1 and/or v2.1 with a
  20-year Granger screen. Item 2. #245, 2026-12-04.
- DU-016 (2026-11-28): Arm 3 as an independent BH graph on lag-1 Spearman
  p-values. Item 3. #245, 2026-12-04.
- DU-017 (2026-11-29): Arm 2 keeps headline inflation at its Arm 1
  representation and searches every other node. Item 4. #245, 2026-12-04.
- DU-018 (2026-11-28): optional runs, including N = 20 and N = 10. Item 5.
  #245, 2026-12-04.
- DU-019 (2026-11-28): the order of the work. Item 6. #245, 2026-12-04.
- DU-020 (2026-12-03): the v2 light network as built. #248, 2026-12-04.
- DU-021 (2026-12-03): the power screen as built. #249, 2026-12-06.
- D-110 (2026-12-05): the v2 validation freeze,
  `abacus-v2-arm1-validation-20261204`. #251, 2026-12-08.
- D-111 (2026-12-07): CUDA MPS for the v2.1 fits. #257, 2026-12-08.
- D-113 (2026-12-08): the power-screen feasibility gate `n_obs`, amending
  DU-015(e) and DU-021 for the test path. #258, 2026-12-09.

**What ran and where it is recorded.**

- v2 Arm 1 validation and freeze: `verification/v2-arm1-validation/`, #251,
  merged as `b3ebd91d86f8ea0b1aae22da1421221c7c2e2a37`.
- v2 Arm 1 test: `verification/v2-arm1-test/`, #254, unmerged on 2026-12-09
  (head `4fcc76fe`).
- v2 Arms 4 and 5 test and attribution: `verification/v2-arm45-oos/`, #256,
  unmerged on 2026-12-09 (head `f4f8c425`).
- v2.1 results are recorded separately in #259; a later note will cover them.

**What did not run.** v1.1. Arms 2 and 3, whose code is in #244, open and
unmerged. The node-count sensitivity of DU-018.

**Timing.**

- Every row above was written after the v1 test results reached `main` on
  2026-11-25 (#238, `41f87620b46054cfda43c5f84c8766d66327960e`).
- DU-014 to DU-019 reached `main` on 2026-12-04 at 15:57 UTC and DU-020 at
  20:04 UTC, before the v2 validation started on 2026-12-05 at 00:46 UTC.
- D-110 was committed on #251's branch on 2026-12-06 at 00:19 UTC, before the
  v2 Arm 1 test record was first committed on #254's branch at 14:06 UTC that
  day. D-110 reached `main` on 2026-12-08.
- DU-021 reached `main` on 2026-12-06 at 00:29 UTC and D-111 on 2026-12-08 at
  15:29 UTC, before the v2.1 validation started on 2026-12-08 at 19:55 UTC.
- D-113 reached `main` on 2026-12-09 at 13:18 UTC. The v2.1 test ran at 05:35
  UTC that day from #258's branch, before it merged.
- This note was filed on 2026-12-09, after the v2 test results (#254, #256) and
  the v2.1 test results (#259) existed.

**Carry-over from v1.4.** Jamal O'Garro's review of #228 qualified the v1.4
disclosure paragraph in commit `ea047e0`, which stayed on #228's branch and
never reached `main`. Heera Mathew deferred it to Amendment 5 on 2026-11-22.
In its wording, "that review" is the repo-wide review of 17 and 18 November
2026 and "this amendment" is Amendment 4:

> That review computed, printed and saved no test-period forecast error, with
> one qualification: a notebook run executed the Atkeson-Ohanian, seasonal
> naive, bridge and matched random walk cells over every fold, and its output
> file was deleted with only graph timing lines and a four-line tail read. The
> same review ran the capped benchmark validation on folds 0 to 39 and saw its
> winners and validation errors before this amendment, and earlier full
> notebook runs fitted the decomposition heads on every fold, folds 40 to 103
> included, with nothing scored.

The same commit added, after "No ST-GNN forecast error on a test origin had
been computed":

> none is held on `main` at `48e8953` or on the #223 branch at `9f07952`, as
> read on 2026-11-22.

The same statements are already on main in the Amendment 4 log of
`docs/preregistration.md`, lines 2064 to 2075; this note adds them to the
ledger summary.

**Results.** This note records no result values or verdicts. They are in the
records listed above.
