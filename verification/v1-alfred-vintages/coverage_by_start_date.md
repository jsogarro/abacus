# Study start under three readings of A-5's "candidate pool"

PR-3.2 sets `study start = max(1990, earliest date at which >=80% of the
candidate pool has vintage coverage)`. A-5 does not say whether the
never-revised market prices it exempts from vintage retrieval are inside
that pool. Three readings are defensible; all three are computed here.

| Reading | n | 1990-01-01 | 2000-01-01 | 2015-01-01 | >=80% first met |
| --- | --- | --- | --- | --- | --- |
| (a) all candidates in the denominator | 52 | 5/52 = 9.6% | 18/52 = 34.6% | 43/52 = 82.7% | **2014-11-25** |
| (b) GREEN excluded from the denominator | 39 | 5/39 = 12.8% | 15/39 = 38.5% | 33/39 = 84.6% | **2014-03-07** |
| (c) GREEN counted as covered at every date | 52 | 18/52 = 34.6% | 28/52 = 53.8% | 46/52 = 88.5% | **2013-06-03** |

## What each reading assumes

- **(a) all candidates in the denominator** — GREEN series counted like any other: covered only from their own first vintage.
- **(b) GREEN excluded from the denominator** — A-5 exempts never-revised market prices from vintage retrieval, so they are removed from the pool the gate measures.
- **(c) GREEN counted as covered at every date** — Same exemption, applied by treating market prices as always available rather than by removing them.

## Consequences

**No reading permits a 1990 start.** The best is 34.6%, under the reading
most favourable to an early start.

**No reading permits the documented 2000-2025 fallback either.** The best is
53.8%. `docs/preregistration.md` line 63 offers that fallback and the
document provides no third branch, so the gate as written cannot be
satisfied at any start date the rest of the design can absorb.

All three qualifying dates fall in 2013-2015. The spread between readings
is about 18 months, which is far less than the gap to either 1990 or 2000:
the choice of reading does not rescue the study period.

A 2015 start leaves roughly 130 months against the 432-month index that
produces PR-3.6's 116/114/109/97 labels per fold and 26 folds.
