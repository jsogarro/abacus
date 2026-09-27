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
| Commit | `7edd32cbc930507a8dbc4538aaaf6dd901c9bc46` |
| Frozen at | 2026-09-27T00:06:01Z |
| Amends | v1.1 |

**Content.** Blueprint v5 Part F.2 as amended by Amendments 1 and 2, both
recorded in the amendment log at the end of `docs/preregistration.md`.

**What changed from v1.1.** Amendment 2, proposed by Heera Mathew in review of
#15 on 2026-09-25 and recorded in that pull request's approval comment:

- **PR-19.1** — the naive random-walk MASE invariant is widened from exact
  equality to *approximately* 1.000, with a tolerance range of 0.8 to 1.3.
  Status unchanged at [LOCKED]; only the middle cell of the row is replaced.

**No out-of-sample result existed at the time of this amendment.**

### Note on v1.1's commit reference

**v1.1's recorded commit `a2bc830199a0145df2236d383f2b4702868616d0` is orphaned
from `main`.** #16 was squash-merged, so that commit was not carried across; it
survives only on the `origin/prereg/amendment-1` branch and will become
unreachable if that branch is deleted.

**v1.1's digest is unaffected and remains correct.** The commit on `main` that
carries the v1.1 bytes is `f1cb40f`, and

```
git show f1cb40f:docs/preregistration.md | shasum -a 256
```

reproduces `afd42140da3405b0a99a34cc25b3a2dd7ef6ef766edb6e20806d879ff9e44d32`,
exactly as the v1.1 entry records.

This note is recorded here rather than by editing the v1.1 entry, because
entries in this ledger are never edited. The v1.1 entry stands as written; this
is the correction to its commit address, dated and appended.

### Verify this entry

```
git show 7edd32cbc930507a8dbc4538aaaf6dd901c9bc46:docs/preregistration.md | shasum -a 256
```

Expected output:

```
7e42212ffa099b79772b9c952e45abd01f8211486d3158f24fe1fe7a87523e4c  -
```

---

## Clarification to v1.2 — 2026-09-27T03:16:17Z

**Commit reachability correction.** The v1.2 note above overstates the effect
of deleting `origin/prereg/amendment-1`. At this clarification's timestamp,
both that branch and GitHub's `refs/pull/16/head` point to
`8b9df77e059434a497c4f23830ce3bfc4c3ce8f3`, which contains the recorded v1.1
commit `a2bc830199a0145df2236d383f2b4702868616d0`. The branch is therefore not
its only retaining ref; deleting it does not by itself establish that the
commit becomes unreachable. The commit is still absent from `main`'s
ancestry. PR #18 must use a merge commit preserving `7edd32c`, rather than
a squash or rebase merge, so v1.2 remains verifiable from `main` without
depending on a separate branch or GitHub pull-request ref.

**Why PR-19.1 changed.** PR-15.1 defines the MASE denominator in-sample per
fold. A held-out random-walk MAE need not equal that training-window MAE,
so its MASE need not be exactly 1.000. The
[review of #12](https://github.com/jsogarro/abacus/pull/12#discussion_r4089081394)
reported 0.878970 on a synthetic fold. This explains the move away from exact
equality; the particular 0.8 to 1.3 band is the rule proposed in
[the approval of #15](https://github.com/jsogarro/abacus/pull/15#pullrequestreview-5320826734).

This clarification corrects the reachability explanation and records the
amendment's rationale. It leaves `docs/preregistration.md`, its v1.2 hash,
its cited commit and freeze timestamp, and all existing ledger bytes intact.
