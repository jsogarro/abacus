# V-1: observation history vs ALFRED vintage history

Sorted by first vintage date. `gap` is how long the series had been published before ALFRED began archiving real-time snapshots of it.

| Series | Group | First observation | First vintage | Gap (years) |
| --- | --- | --- | --- | --- |
| `CPIAUCNS` | target | 1913-01-01 | 1949-03-24 | 36.2 |
| `CPIUFDNS` | route_a | 1913-01-01 | 1949-03-24 | 36.2 |
| `FEDFUNDS` | part_c | 1954-07-01 | 1996-12-03 | 42.4 |
| `GS10` | part_c | 1953-04-01 | 1996-12-03 | 43.7 |
| `TOTALNS` | part_c | 1943-01-01 | 1996-12-06 | 53.9 |
| `PPIACO` | part_c | 1913-01-01 | 1996-12-11 | 83.9 |
| `CPIENGNS` | route_a | 1957-01-01 | 1996-12-12 | 39.9 |
| `CPILFENS` | route_a | 1957-01-01 | 1996-12-12 | 39.9 |
| `M2NS` | part_c | 1959-01-01 | 1996-12-12 | 37.9 |
| `MICH` | part_c | 1978-01-01 | 1999-02-26 | 21.2 |
| `RSAFSNA` | part_c | 1992-01-01 | 2001-06-13 | 9.4 |
| `PAYNSA` | part_c | 1939-01-01 | 2008-09-23 | 69.7 |
| `ICNSA` | part_c | 1967-01-07 | 2009-05-28 | 42.4 |
| `GASREGW` | part_c | 1990-08-20 | 2009-09-28 | 19.1 |
| `IR` | part_c | 1982-09-01 | 2010-03-16 | 27.5 |
| `CEU0500000008` | part_c | 1964-01-01 | 2011-03-04 | 47.2 |
| `CEU3000000007` | part_c | 1939-01-01 | 2011-03-04 | 72.2 |
| `UNRATENSA` | part_c | 1948-01-01 | 2011-03-04 | 63.2 |
| `HOUSTNSA` | part_c | 1959-01-01 | 2011-03-16 | 52.2 |
| `PERMITNSA` | part_c | 1959-01-01 | 2011-03-16 | 52.2 |
| `DCOILWTICO` | part_c | 1986-01-02 | 2011-04-06 | 25.3 |
| `NFCI` | part_c | 1971-01-08 | 2011-05-25 | 40.4 |
| `MEDCPIM158SFRBCLE` | part_c | 1983-01-01 | 2014-02-19 | 31.1 |
| `TRMMEANCPIM158SFRBCLE` | part_c | 1983-01-01 | 2014-02-19 | 31.1 |
| `CORESTICKM159SFRBATL` | part_c | 1967-12-01 | 2014-03-07 | 46.3 |
| `CSUSHPINSA` | part_c | 1975-01-01 | 2014-11-25 | 39.9 |
| `DHHNGSP` | part_c | 1997-01-07 | 2014-12-10 | 17.9 |
| `IPB50001N` | part_c | 1919-01-01 | 2015-02-18 | 96.1 |
| `WPUFD49207` | part_c | 1947-01-01 | 2015-03-13 | 68.2 |
| `WPUID61` | part_c | 1947-01-01 | 2015-03-13 | 68.2 |
| `WPUID62` | part_c | 1947-01-01 | 2015-03-13 | 68.2 |
| `PALLFNFINDEXM` | part_c | 1992-01-01 | 2015-11-06 | 23.8 |
| `PFOODINDEXM` | part_c | 1991-01-01 | 2015-11-06 | 24.8 |

Part C gap: min 9.4y, median 42.4y, max 96.1y (n = 29).


## Fold 1 masking by study start

Fold 1 is fold 0 from `build_monthly_folds` at the blueprint per-horizon configuration: rolling, 10-year span, purge h, embargo max(3, h-1), 12-month test, no validation block.

A predictor is **available** if its first vintage is at or before the training window opens, **partial** if the vintage begins inside the window, and **masked** if it has no vintage by the time the window closes — nothing to fit on.


### h = 1

| Study start | Train window (fold 1) | Available | Partial | Masked |
| --- | --- | --- | --- | --- |
| 1990 | 1990-01-31 → 1999-08-31 | 0 | 6 | **23** / 29 |
| 2000 | 2000-01-31 → 2009-08-31 | 6 | 3 | **20** / 29 |
| 2015 | 2015-01-31 → 2024-08-31 | 23 | 6 | **0** / 29 |

### h = 3

| Study start | Train window (fold 1) | Available | Partial | Masked |
| --- | --- | --- | --- | --- |
| 1990 | 1990-01-31 → 1999-06-30 | 0 | 6 | **23** / 29 |
| 2000 | 2000-01-31 → 2009-06-30 | 6 | 3 | **20** / 29 |
| 2015 | 2015-01-31 → 2024-06-30 | 23 | 6 | **0** / 29 |

### h = 6

| Study start | Train window (fold 1) | Available | Partial | Masked |
| --- | --- | --- | --- | --- |
| 1990 | 1990-01-31 → 1999-01-31 | 0 | 5 | **24** / 29 |
| 2000 | 2000-01-31 → 2009-01-31 | 6 | 2 | **21** / 29 |
| 2015 | 2015-01-31 → 2024-01-31 | 23 | 6 | **0** / 29 |

### h = 12

| Study start | Train window (fold 1) | Available | Partial | Masked |
| --- | --- | --- | --- | --- |
| 1990 | 1990-01-31 → 1998-01-31 | 0 | 5 | **24** / 29 |
| 2000 | 2000-01-31 → 2008-01-31 | 6 | 1 | **22** / 29 |
| 2015 | 2015-01-31 → 2023-01-31 | 23 | 6 | **0** / 29 |

### Which series are masked at h = 6


**1990** — 24 masked, 5 partial
- masked: `MICH`, `RSAFSNA`, `PAYNSA`, `ICNSA`, `GASREGW`, `IR`, `CEU0500000008`, `CEU3000000007`, `UNRATENSA`, `HOUSTNSA`, `PERMITNSA`, `DCOILWTICO`, `NFCI`, `MEDCPIM158SFRBCLE`, `TRMMEANCPIM158SFRBCLE`, `CORESTICKM159SFRBATL`, `CSUSHPINSA`, `DHHNGSP`, `IPB50001N`, `WPUFD49207`, `WPUID61`, `WPUID62`, `PALLFNFINDEXM`, `PFOODINDEXM`
- partial: `FEDFUNDS`, `GS10`, `TOTALNS`, `PPIACO`, `M2NS`

**2000** — 21 masked, 2 partial
- masked: `ICNSA`, `GASREGW`, `IR`, `CEU0500000008`, `CEU3000000007`, `UNRATENSA`, `HOUSTNSA`, `PERMITNSA`, `DCOILWTICO`, `NFCI`, `MEDCPIM158SFRBCLE`, `TRMMEANCPIM158SFRBCLE`, `CORESTICKM159SFRBATL`, `CSUSHPINSA`, `DHHNGSP`, `IPB50001N`, `WPUFD49207`, `WPUID61`, `WPUID62`, `PALLFNFINDEXM`, `PFOODINDEXM`
- partial: `RSAFSNA`, `PAYNSA`

**2015** — 0 masked, 6 partial
- masked: _none_
- partial: `IPB50001N`, `WPUFD49207`, `WPUID61`, `WPUID62`, `PALLFNFINDEXM`, `PFOODINDEXM`
