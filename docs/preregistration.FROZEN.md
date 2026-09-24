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
