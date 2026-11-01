# V-1: earliest ALFRED vintage per candidate series

> **SUPERSEDED — see [pool_classified.md](pool_classified.md) and
> [coverage_by_start_date.md](coverage_by_start_date.md).**
>
> Everything below is the original V-1 sweep: 33 series from
> `config/alfred_series.json`, coverage measured over the 29 Part C entries,
> giving a study start of **2015-02-18**. That result is kept as written
> because it is what was reported at the time, and it is still correct for the
> pool it measured. Three things have replaced it since:
>
> 1. **The pool.** The sweep now covers Heera's full candidate list — 51
>    predictors (C-1 to D-51) plus the target and surrogates, 52 rows
>    resolvable to FRED IDs — not the 33 in `config/alfred_series.json`.
> 2. **D-006.** Heera ruled on 2026-09-19 that the IMF commodity indices are
>    market prices, because a rebasing is not a restatement. `PFOODINDEXM` and
>    `PALLFNFINDEXM` are therefore GREEN, not vintage-tainted.
> 3. **The denominator.** A-5 exempts never-revised market prices from vintage
>    retrieval but does not say whether they sit inside PR-3.2's "candidate
>    pool". All three defensible readings are now computed; they give
>    2014-11-25, 2014-03-07 and 2013-06-03. **None permits a 1990 start, and
>    none permits the documented 2000-2025 fallback either.**
>
> The single figure below — 2015-02-18 against n = 29 — should not be quoted.

---


Generated 2026-09-22T22:41:11 · endpoint `series/vintagedates` · raw responses in `raw/`

Pool for coverage: the 29 Part C entries (M02-M30). `CPIAUCNS` is the target and CPILFENS, CPIUFDNS, CPIENGNS are Route A decomposition inputs, fetched but not counted.


## Earliest vintage by series

| Series | Group | Earliest vintage |
| --- | --- | --- |
| `CPIAUCNS` | target | 1949-03-24 |
| `CPIUFDNS` | route_a | 1949-03-24 |
| `FEDFUNDS` | part_c | 1996-12-03 |
| `GS10` | part_c | 1996-12-03 |
| `TOTALNS` | part_c | 1996-12-06 |
| `PPIACO` | part_c | 1996-12-11 |
| `CPIENGNS` | route_a | 1996-12-12 |
| `CPILFENS` | route_a | 1996-12-12 |
| `M2NS` | part_c | 1996-12-12 |
| `MICH` | part_c | 1999-02-26 |
| `RSAFSNA` | part_c | 2001-06-13 |
| `PAYNSA` | part_c | 2008-09-23 |
| `ICNSA` | part_c | 2009-05-28 |
| `GASREGW` | part_c | 2009-09-28 |
| `IR` | part_c | 2010-03-16 |
| `CEU0500000008` | part_c | 2011-03-04 |
| `CEU3000000007` | part_c | 2011-03-04 |
| `UNRATENSA` | part_c | 2011-03-04 |
| `HOUSTNSA` | part_c | 2011-03-16 |
| `PERMITNSA` | part_c | 2011-03-16 |
| `DCOILWTICO` | part_c | 2011-04-06 |
| `NFCI` | part_c | 2011-05-25 |
| `MEDCPIM158SFRBCLE` | part_c | 2014-02-19 |
| `TRMMEANCPIM158SFRBCLE` | part_c | 2014-02-19 |
| `CORESTICKM159SFRBATL` | part_c | 2014-03-07 |
| `CSUSHPINSA` | part_c | 2014-11-25 |
| `DHHNGSP` | part_c | 2014-12-10 |
| `IPB50001N` | part_c | 2015-02-18 |
| `WPUFD49207` | part_c | 2015-03-13 |
| `WPUID61` | part_c | 2015-03-13 |
| `WPUID62` | part_c | 2015-03-13 |
| `PALLFNFINDEXM` | part_c | 2015-11-06 |
| `PFOODINDEXM` | part_c | 2015-11-06 |

## Part C coverage by candidate study start (n = 29)

| Study start | Series covered | Coverage | Meets 80% |
| --- | --- | --- | --- |
| 1990-01-01 | 0/29 |   0.0% | no |
| 1991-01-01 | 0/29 |   0.0% | no |
| 1992-01-01 | 0/29 |   0.0% | no |
| 1993-01-01 | 0/29 |   0.0% | no |
| 1994-01-01 | 0/29 |   0.0% | no |
| 1995-01-01 | 0/29 |   0.0% | no |
| 1996-01-01 | 0/29 |   0.0% | no |
| 1997-01-01 | 5/29 |  17.2% | no |
| 1998-01-01 | 5/29 |  17.2% | no |
| 1999-01-01 | 5/29 |  17.2% | no |
| 2000-01-01 | 6/29 |  20.7% | no |
| 2001-01-01 | 6/29 |  20.7% | no |
| 2002-01-01 | 7/29 |  24.1% | no |
| 2003-01-01 | 7/29 |  24.1% | no |
| 2004-01-01 | 7/29 |  24.1% | no |
| 2005-01-01 | 7/29 |  24.1% | no |

## Result

**No candidate study start from 1990 to 2005 reaches 80% coverage.**

## Addendum: coverage beyond 2005

Computed from the same persisted responses; no additional calls. The 1990-2005
range requested never reaches 80%, so the range is extended here to locate the
date the rule actually selects.

| Threshold | Series needed | First met |
| --- | --- | --- |
| 50% | 15/29 | 2011-03-16 |
| 80% | 24/29 | 2015-02-18 |
| 90% | 27/29 | 2015-03-13 |
| 100% | 29/29 | 2015-11-06 |

| Study start | Series covered | Coverage |
| --- | --- | --- |
| 2006-01-01 | 7/29 | 24.1% |
| 2007-01-01 | 7/29 | 24.1% |
| 2008-01-01 | 7/29 | 24.1% |
| 2009-01-01 | 8/29 | 27.6% |
| 2010-01-01 | 10/29 | 34.5% |
| 2011-01-01 | 11/29 | 37.9% |
| 2012-01-01 | 18/29 | 62.1% |
| 2013-01-01 | 18/29 | 62.1% |
| 2014-01-01 | 18/29 | 62.1% |
| 2015-01-01 | 23/29 | 79.3% |
| 2016-01-01 | 29/29 | 100.0% |
| 2017-01-01 | 29/29 | 100.0% |

**Literal result of the rule:** the earliest date at which >=80% of the Part C
pool has an ALFRED vintage is **2015-02-18**, so
`study_start = max(1990, 2015-02-18) = 2015-02-18`. At year granularity the
first qualifying start is 2016-01-01 (2015-01-01 reaches 79.3%, just short).

**This measures when ALFRED began archiving real-time snapshots, not how far
back each series observes.** See the caveat raised with this report before
using either number.

## Reproducing the raw responses

`raw/` is deliberately not tracked: 66 API responses (33 `series/vintagedates`
and 33 `series/observations`), and nothing in them is authored. Everything in
this directory that *is* tracked was derived from them, and they regenerate
from scratch with:

```
export FRED_API_KEY=...          # or write the key to ~/.fred_api_key
python3 fetch_vintages.py        # 33 calls -> raw/<SERIES>.vintagedates.json
python3 fetch_first_obs.py       # 33 calls -> raw/<SERIES>.firstobs.json
python3 analyze.py               # no network; needs abacus_core for the fold geometry
```

Both fetch scripts persist each response before parsing it and skip any series
whose response is already on disk, so a re-run costs nothing and `--refresh`
is the only way to call ALFRED twice for the same series.

Two things the scripts need that are **not on `main`**: `config/alfred_series.json`
supplies the series list, and `analyze.py` imports `abacus_core.timing` for the
fold geometry. Both arrive with PR #5, so run these from a branch in that
lineage — or from any branch stacked on it — rather than from `main`.
