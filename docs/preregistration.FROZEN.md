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
| SHA-256 | `28436a0a1d329b5af515f8b0436cc27cb726c4dee399b555503e5f1d16f2988b` |
| Commit | `d1dbe675e6151a11d63d5d8b48257c258a8e775d` |
| Frozen at | 2026-10-29T03:11:08Z |
| Amends | v1.2 |

**Content.** Blueprint v5 Part F.2 as amended by Amendments 1, 2 and 3, all
recorded in the amendment log at the end of `docs/preregistration.md`.

**What changed from v1.2.** Amendment 3, ten items, decided by the team on the
21 October call and by Heera Mathew in
[#144](https://github.com/jsogarro/abacus/pull/144), with the vintage evidence
in [#122](https://github.com/jsogarro/abacus/pull/122).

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
   over 64 folds, built from different as-of histories. A new digest is
   computed and pinned after the first quarterly build and D-031's rule resumes
   against that value. The old digest is retained in the decision log.
10. **V-7 timing.** The Arm 2 d\*/L_max determination moves from Task 1.1.4 to
    the ablation block, before any Arm 2 run, following D-046. The data window
    is unchanged at each series' own history up to 1999-12.

v1.3 also carries consistency edits from Heera Mathew's review that are not
amendment items: A-5's masking row, study-start row, "Why necessary" and "Why
masking, not backfilling" paragraphs, and the V-1 gate row each gain a bracket
naming the row that supersedes them, with original text unchanged; and the Part
C heading is corrected to 31 candidate rows (N = 30).

**Where the validation and test boundary came from.** Items 6 and 7 were
reviewed by Heera Mathew in
[the review of #192](https://github.com/jsogarro/abacus/pull/192#pullrequestreview-5688205937),
which moved the split from 2000-2010 and 2011-2025 to 2000-2009 and 2010-2025,
on the grounds that 2000 to 2010 is eleven years of validation rather than ten.
Every figure derived from those spans moved with them: the origin and fold
counts, the per-horizon scoreable counts and n_eff, the fits table, the budget,
and the test-graph count in item 9. The figures above are the post-review ones.

**No out-of-sample result existed at the time of this amendment.**

**Not part of the amendment.** The squash commit cited above also carries two
`AGENTS.md` repository rules agreed on the 25 October call, which are working
conventions rather than pre-registered design: every `.py` module built outside
the notebook is called from the notebook in the same pull request that adds it,
and a pull-request branch is kept current by merging `main` into it, never by
rebasing or force-pushing. They change no row of the pre-registration and are
recorded here only because the same commit contains them.

### Verify this entry

```
git show d1dbe675e6151a11d63d5d8b48257c258a8e775d:docs/preregistration.md | shasum -a 256
```

Expected output:

```
28436a0a1d329b5af515f8b0436cc27cb726c4dee399b555503e5f1d16f2988b  -
```

To confirm the cited commit is reachable from `main` rather than from a branch:

```
git merge-base --is-ancestor d1dbe675e6151a11d63d5d8b48257c258a8e775d origin/main && echo ok
```
