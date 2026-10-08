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
