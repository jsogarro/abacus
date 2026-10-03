# One-off checks report (Section 7)

## 7.3 Data integrity

events_sha256_lf: 9fbafe0ffa809a58694c230e123b53b0cd62342958cd7cd174e211b62a5741a3

- events_sha256_working_tree: `da7b4ba1068027e0b61c49890ecdb41b5bd8c6e198ad2d6002b92ba6bc1b6efe` (98178106 bytes)
- events_sha256_lf: `9fbafe0ffa809a58694c230e123b53b0cd62342958cd7cd174e211b62a5741a3`
- manifest file_sha256: `9fbafe0ffa809a58694c230e123b53b0cd62342958cd7cd174e211b62a5741a3`
- manifest row_count: 689671
- manifest column_count: 10
- integrity rule: SHA-256 of the file after CRLF is replaced with LF. Owner accepted this on 2026-10-01. The CSV was not edited.

- columns match the 10-field schema: True
- row count 689671 matches manifest: True
- series set equals model_v1 (33 ids): True
- state counts: `{'finite': 686092, 'withdrawn': 2957, 'missing': 622}`

- finite rows used for vintage and revision scans: 686092

## 7.4 First-vintage reconciliation

| series | operative_first_vintage | earliest_vintages.csv | observation_start |
|---|---|---|---|
| CPIAUCNS | 1990-02-21 | 1949-03-24 | 1990-01-01 informational ALFRED source |
| MEDCPIM158SFRBCLE | 2014-02-19 | 2014-02-19 | 1990-01-01 |
| TRMMEANCPIM158SFRBCLE | 2014-02-19 | 2014-02-19 | 1990-01-01 |
| CORESTICKM159SFRBATL | 2014-03-07 | 2014-03-07 | 1990-01-01 |
| PPIACO | 1996-12-11 | 1996-12-11 | 1990-01-01 |
| WPUFD49207 | 2015-03-13 | 2015-03-13 | 1990-01-01 |
| WPUID61 | 2015-03-13 | 2015-03-13 | 1990-01-01 |
| WPUID62 | 2015-03-13 | 2015-03-13 | 1990-01-01 |
| IR | 2010-03-16 | 2010-03-16 | 1990-01-01 |
| DCOILWTICO | 2011-04-06 | 2011-04-06 | 1990-01-01 |
| GASREGW | 2009-09-28 | 2009-09-28 | 1990-08-20 |
| DHHNGSP | 2014-12-10 | 2014-12-10 | 1997-01-07 |
| PFOODINDEXM | 2015-11-06 | 2015-11-06 | 1991-01-01 |
| PALLFNFINDEXM | 2015-11-06 | 2015-11-06 | 1992-01-01 |
| UNRATENSA | 2011-03-04 | 2011-03-04 | 1990-01-01 |
| PAYNSA | 2008-09-23 | 2008-09-23 | 1990-01-01 |
| CEU3000000007 | 2011-03-04 | 2011-03-04 | 1990-01-01 |
| CEU0500000008 | 2011-03-04 | 2011-03-04 | 1990-01-01 |
| ICNSA | 2009-05-28 | 2009-05-28 | 1989-12-31 |
| IPB50001N | 2015-02-18 | 2015-02-18 | 1990-01-01 |
| RSAFSNA | 2001-06-13 | 2001-06-13 | 1992-01-01 |
| HOUSTNSA | 2011-03-16 | 2011-03-16 | 1990-01-01 |
| PERMITNSA | 2011-03-16 | 2011-03-16 | 1990-01-01 |
| CSUSHPINSA | 2014-11-25 | 2014-11-25 | 1990-01-01 |
| FEDFUNDS | 1996-12-03 | 1996-12-03 | 1990-01-01 |
| GS10 | 1996-12-03 | 1996-12-03 | 1990-01-01 |
| M2NS | 1996-12-12 | 1996-12-12 | 1990-01-01 |
| TOTALNS | 1996-12-06 | 1996-12-06 | 1990-01-01 |
| MICH | 1999-02-26 | 1999-02-26 | 1990-01-01 |
| NFCI | 2011-05-25 | 2011-05-25 | 1989-12-30 |
| CPILFENS | 1996-12-12 | 1996-12-12 | 1990-01-01 |
| CPIUFDNS | 1990-02-21 | 1949-03-24 | 1990-01-01 informational ALFRED source |
| CPIENGNS | 1996-12-12 | 1996-12-12 | 1990-01-01 |

STOP-3 cleared for CPIAUCNS and CPIUFDNS. Operative first vintage is the events-derived date 1990-02-21. earliest_vintages.csv 1949-03-24 is the ALFRED-source first vintage, labelled informational, because the events file only holds vintages with data from 1990-01 onward. Vintage class stays CLEAN. No as-of date in these tasks precedes 1990-02-21.
- observation_start on disk before 1990-01-01: ICNSA period_start 1989-12-31 period_end 1990-01-06; NFCI period_start 1989-12-30 period_end 1990-01-05

## 7.5 Market-price revision check

Distinct `value`s are counted on `state == finite` rows, per (`series`, `period_start`, `period_end`).

STOP-4 cleared 2026-10-01. DCOILWTICO, GASREGW, DHHNGSP, FEDFUNDS and GS10 stay GREEN. The class is the Blueprint A-5 / Part C market-quoted class. The counts below are a disclosure, not an exclusion criterion. classify.py was not changed.

| series | revised_reference_periods | reference_periods | revised_share | largest_relative_revision | zero_base | green_role |
|---|---:|---:|---:|---:|---|---|
| CPIAUCNS | 12 | 431 | 0.027842 | 0.00116754 | False |  |
| MEDCPIM158SFRBCLE | 431 | 432 | 0.997685 | 3 | True |  |
| TRMMEANCPIM158SFRBCLE | 432 | 432 | 1.000000 | 3.38686 | True |  |
| CORESTICKM159SFRBATL | 432 | 432 | 1.000000 | 0.0798201 | False |  |
| PPIACO | 291 | 432 | 0.673611 | 0.013986 | False |  |
| WPUFD49207 | 120 | 432 | 0.277778 | 0.00591133 | False |  |
| WPUID61 | 125 | 432 | 0.289352 | 0.00567303 | False |  |
| WPUID62 | 133 | 432 | 0.307870 | 0.0856593 | False |  |
| IR | 185 | 431 | 0.429234 | 0.0078853 | False |  |
| DCOILWTICO | 30 | 9076 | 0.003305 | 0.316406 | False | GREEN market price |
| GASREGW | 5 | 1840 | 0.002717 | 0.00366524 | False | GREEN market price |
| DHHNGSP | 72 | 7301 | 0.009862 | 0.115854 | True | GREEN market price |
| PFOODINDEXM | 420 | 420 | 1.000000 | 0.659979 | False | GREEN D-006 (rebase allowed) |
| PALLFNFINDEXM | 408 | 408 | 1.000000 | 0.931095 | False | GREEN D-006 (rebase allowed) |
| UNRATENSA | 0 | 431 | 0.000000 | 0 | False |  |
| PAYNSA | 432 | 432 | 1.000000 | 0.0105446 | False |  |
| CEU3000000007 | 140 | 432 | 0.324074 | 0.00777202 | False |  |
| CEU0500000008 | 373 | 432 | 0.863426 | 0.0046412 | False |  |
| ICNSA | 920 | 1878 | 0.489883 | 0.127038 | False |  |
| IPB50001N | 432 | 432 | 1.000000 | 0.0780375 | False |  |
| RSAFSNA | 408 | 408 | 1.000000 | 0.0404103 | False |  |
| HOUSTNSA | 178 | 432 | 0.412037 | 0.111111 | False |  |
| PERMITNSA | 430 | 432 | 0.995370 | 0.0613861 | False |  |
| CSUSHPINSA | 430 | 432 | 0.995370 | 0.0021884 | False |  |
| FEDFUNDS | 2 | 432 | 0.004630 | 0.0555556 | False | GREEN market price |
| GS10 | 0 | 432 | 0.000000 | 0 | False | GREEN market price |
| M2NS | 432 | 432 | 1.000000 | 0.0129205 | False |  |
| TOTALNS | 432 | 432 | 1.000000 | 999.443 | False |  |
| MICH | 4 | 432 | 0.009259 | 0.0243902 | False |  |
| NFCI | 1878 | 1878 | 1.000000 | 1999 | True |  |
| CPILFENS | 12 | 431 | 0.027842 | 0.00110681 | False |  |
| CPIUFDNS | 0 | 431 | 0.000000 | 0 | False |  |
| CPIENGNS | 0 | 431 | 0.000000 | 0 | False |  |

## 7.6 Monthly-grid sanity

- rows with period_end < period_start: 0
- duplicate (series, period_start, period_end, version) rows: 0

| series | registry_cadence | inferred_cadence | agreement_share | known_at_before_period_end |
|---|---|---|---:|---:|
| CPIAUCNS | M | M | 1.0000 | 0 |
| MEDCPIM158SFRBCLE | M | M | 1.0000 | 0 |
| TRMMEANCPIM158SFRBCLE | M | M | 1.0000 | 0 |
| CORESTICKM159SFRBATL | M | M | 1.0000 | 0 |
| PPIACO | M | M | 1.0000 | 0 |
| WPUFD49207 | M | M | 1.0000 | 0 |
| WPUID61 | M | M | 1.0000 | 0 |
| WPUID62 | M | M | 1.0000 | 0 |
| IR | M | M | 1.0000 | 0 |
| DCOILWTICO | D | D | 1.0000 | 0 |
| GASREGW | W | W | 1.0000 | 0 |
| DHHNGSP | D | D | 1.0000 | 0 |
| PFOODINDEXM | M | M | 1.0000 | 0 |
| PALLFNFINDEXM | M | M | 1.0000 | 0 |
| UNRATENSA | M | M | 1.0000 | 0 |
| PAYNSA | M | M | 1.0000 | 0 |
| CEU3000000007 | M | M | 1.0000 | 0 |
| CEU0500000008 | M | M | 1.0000 | 0 |
| ICNSA | W | W | 1.0000 | 0 |
| IPB50001N | M | M | 1.0000 | 0 |
| RSAFSNA | M | M | 1.0000 | 0 |
| HOUSTNSA | M | M | 1.0000 | 0 |
| PERMITNSA | M | M | 1.0000 | 0 |
| CSUSHPINSA | M | M | 1.0000 | 0 |
| FEDFUNDS | M | M | 1.0000 | 0 |
| GS10 | M | M | 1.0000 | 0 |
| M2NS | M | M | 1.0000 | 0 |
| TOTALNS | M | M | 1.0000 | 0 |
| MICH | M | M | 1.0000 | 214 |
| NFCI | W | W | 1.0000 | 0 |
| CPILFENS | M | M | 1.0000 | 0 |
| CPIUFDNS | M | M | 1.0000 | 0 |
| CPIENGNS | M | M | 1.0000 | 0 |

`known_at < period_end` rows are legal releases that precede the period end. They must be excluded by the completed-period filter in 9.2.

## 8.4 Invariant 9 dry run

Real-time slice only (`known_at <= origin`), finite rows, completed calendar months (`period_end <= origin`). Reference month is the calendar month of `period_end`. `last_ref_after_truncation = min(last_ref, expected)` with `expected = origin month - L_s`. A shortfall is `last_ref < expected`.

| series | L_s | origins_checked | last_ref_later | last_ref_equal | shortfalls |
|---|---:|---:|---:|---:|---:|
| CPIAUCNS | 1 | 312 | 0 | 311 | 1 |
| MEDCPIM158SFRBCLE | 1 | 143 | 0 | 142 | 1 |
| TRMMEANCPIM158SFRBCLE | 1 | 143 | 0 | 142 | 1 |
| CORESTICKM159SFRBATL | 1 | 142 | 0 | 140 | 2 |
| PPIACO | 2 | 312 | 307 | 4 | 1 |
| WPUFD49207 | 2 | 130 | 125 | 3 | 2 |
| WPUID61 | 2 | 130 | 125 | 3 | 2 |
| WPUID62 | 2 | 130 | 125 | 3 | 2 |
| IR | 2 | 190 | 187 | 1 | 2 |
| DCOILWTICO | 1 | 177 | 176 | 1 | 0 |
| GASREGW | 1 | 196 | 196 | 0 | 0 |
| DHHNGSP | 1 | 133 | 133 | 0 | 0 |
| PFOODINDEXM | 1 | 122 | 0 | 84 | 38 |
| PALLFNFINDEXM | 1 | 122 | 0 | 84 | 38 |
| UNRATENSA | 1 | 178 | 0 | 176 | 2 |
| PAYNSA | 1 | 208 | 0 | 205 | 3 |
| CEU3000000007 | 1 | 178 | 0 | 176 | 2 |
| CEU0500000008 | 1 | 178 | 0 | 176 | 2 |
| ICNSA | 1 | 200 | 199 | 1 | 0 |
| IPB50001N | 2 | 131 | 129 | 1 | 1 |
| RSAFSNA | 2 | 295 | 289 | 6 | 0 |
| HOUSTNSA | 2 | 178 | 171 | 4 | 3 |
| PERMITNSA | 2 | 178 | 172 | 4 | 2 |
| CSUSHPINSA | 3 | 134 | 114 | 20 | 0 |
| FEDFUNDS | 1 | 312 | 0 | 312 | 0 |
| GS10 | 1 | 312 | 0 | 312 | 0 |
| M2NS | 2 | 312 | 311 | 1 | 0 |
| TOTALNS | 2 | 312 | 0 | 311 | 1 |
| MICH | 1 | 312 | 241 | 71 | 0 |
| NFCI | 1 | 176 | 176 | 0 | 0 |

- truncation shortfalls: 106
STOP-A3 shortfalls, grouped by series then origin:

- CPIAUCNS 2025-11-30 last_ref=2025-09 expected=2025-10
- MEDCPIM158SFRBCLE 2025-11-30 last_ref=2025-09 expected=2025-10
- TRMMEANCPIM158SFRBCLE 2025-11-30 last_ref=2025-09 expected=2025-10
- CORESTICKM159SFRBATL 2017-04-30 last_ref=2017-02 expected=2017-03
- CORESTICKM159SFRBATL 2025-11-30 last_ref=2025-09 expected=2025-10
- PPIACO 2025-12-31 last_ref=2025-09 expected=2025-10
- WPUFD49207 2015-06-30 last_ref=2015-03 expected=2015-04
- WPUFD49207 2025-12-31 last_ref=2025-09 expected=2025-10
- WPUID61 2015-06-30 last_ref=2015-03 expected=2015-04
- WPUID61 2025-12-31 last_ref=2025-09 expected=2025-10
- WPUID62 2015-06-30 last_ref=2015-03 expected=2015-04
- WPUID62 2025-12-31 last_ref=2025-09 expected=2025-10
- IR 2025-11-30 last_ref=2025-08 expected=2025-09
- IR 2025-12-31 last_ref=2025-09 expected=2025-10
- PFOODINDEXM 2016-02-29 last_ref=2015-12 expected=2016-01
- PFOODINDEXM 2016-03-31 last_ref=2015-12 expected=2016-02
- PFOODINDEXM 2017-08-31 last_ref=2017-06 expected=2017-07
- PFOODINDEXM 2017-09-30 last_ref=2017-06 expected=2017-08
- PFOODINDEXM 2017-10-31 last_ref=2017-06 expected=2017-09
- PFOODINDEXM 2017-11-30 last_ref=2017-06 expected=2017-10
- PFOODINDEXM 2017-12-31 last_ref=2017-06 expected=2017-11
- PFOODINDEXM 2018-01-31 last_ref=2017-06 expected=2017-12
- PFOODINDEXM 2018-02-28 last_ref=2017-06 expected=2018-01
- PFOODINDEXM 2018-03-31 last_ref=2017-06 expected=2018-02
- PFOODINDEXM 2018-04-30 last_ref=2017-06 expected=2018-03
- PFOODINDEXM 2018-05-31 last_ref=2017-06 expected=2018-04
- PFOODINDEXM 2018-06-30 last_ref=2017-06 expected=2018-05
- PFOODINDEXM 2018-07-31 last_ref=2017-06 expected=2018-06
- PFOODINDEXM 2018-08-31 last_ref=2017-06 expected=2018-07
- PFOODINDEXM 2018-09-30 last_ref=2017-06 expected=2018-08
- PFOODINDEXM 2018-10-31 last_ref=2017-06 expected=2018-09
- PFOODINDEXM 2018-11-30 last_ref=2017-06 expected=2018-10
- PFOODINDEXM 2018-12-31 last_ref=2017-06 expected=2018-11
- PFOODINDEXM 2019-01-31 last_ref=2017-06 expected=2018-12
- PFOODINDEXM 2019-02-28 last_ref=2017-06 expected=2019-01
- PFOODINDEXM 2019-03-31 last_ref=2017-06 expected=2019-02
- PFOODINDEXM 2019-04-30 last_ref=2017-06 expected=2019-03
- PFOODINDEXM 2019-05-31 last_ref=2017-06 expected=2019-04
- PFOODINDEXM 2019-06-30 last_ref=2019-04 expected=2019-05
- PFOODINDEXM 2019-07-31 last_ref=2019-05 expected=2019-06
- PFOODINDEXM 2021-01-31 last_ref=2020-11 expected=2020-12
- PFOODINDEXM 2021-02-28 last_ref=2020-12 expected=2021-01
- PFOODINDEXM 2022-03-31 last_ref=2022-01 expected=2022-02
- PFOODINDEXM 2022-06-30 last_ref=2022-04 expected=2022-05
- PFOODINDEXM 2022-07-31 last_ref=2022-05 expected=2022-06
- PFOODINDEXM 2022-12-31 last_ref=2022-10 expected=2022-11
- PFOODINDEXM 2023-01-31 last_ref=2022-11 expected=2022-12
- PFOODINDEXM 2025-08-31 last_ref=2025-06 expected=2025-07
- PFOODINDEXM 2025-09-30 last_ref=2025-06 expected=2025-08
- PFOODINDEXM 2025-10-31 last_ref=2025-06 expected=2025-09
- PFOODINDEXM 2025-11-30 last_ref=2025-06 expected=2025-10
- PFOODINDEXM 2025-12-31 last_ref=2025-06 expected=2025-11
- PALLFNFINDEXM 2016-02-29 last_ref=2015-12 expected=2016-01
- PALLFNFINDEXM 2016-03-31 last_ref=2015-12 expected=2016-02
- PALLFNFINDEXM 2017-08-31 last_ref=2017-06 expected=2017-07
- PALLFNFINDEXM 2017-09-30 last_ref=2017-06 expected=2017-08
- PALLFNFINDEXM 2017-10-31 last_ref=2017-06 expected=2017-09
- PALLFNFINDEXM 2017-11-30 last_ref=2017-06 expected=2017-10
- PALLFNFINDEXM 2017-12-31 last_ref=2017-06 expected=2017-11
- PALLFNFINDEXM 2018-01-31 last_ref=2017-06 expected=2017-12
- PALLFNFINDEXM 2018-02-28 last_ref=2017-06 expected=2018-01
- PALLFNFINDEXM 2018-03-31 last_ref=2017-06 expected=2018-02
- PALLFNFINDEXM 2018-04-30 last_ref=2017-06 expected=2018-03
- PALLFNFINDEXM 2018-05-31 last_ref=2017-06 expected=2018-04
- PALLFNFINDEXM 2018-06-30 last_ref=2017-06 expected=2018-05
- PALLFNFINDEXM 2018-07-31 last_ref=2017-06 expected=2018-06
- PALLFNFINDEXM 2018-08-31 last_ref=2017-06 expected=2018-07
- PALLFNFINDEXM 2018-09-30 last_ref=2017-06 expected=2018-08
- PALLFNFINDEXM 2018-10-31 last_ref=2017-06 expected=2018-09
- PALLFNFINDEXM 2018-11-30 last_ref=2017-06 expected=2018-10
- PALLFNFINDEXM 2018-12-31 last_ref=2017-06 expected=2018-11
- PALLFNFINDEXM 2019-01-31 last_ref=2017-06 expected=2018-12
- PALLFNFINDEXM 2019-02-28 last_ref=2017-06 expected=2019-01
- PALLFNFINDEXM 2019-03-31 last_ref=2017-06 expected=2019-02
- PALLFNFINDEXM 2019-04-30 last_ref=2017-06 expected=2019-03
- PALLFNFINDEXM 2019-05-31 last_ref=2017-06 expected=2019-04
- PALLFNFINDEXM 2019-06-30 last_ref=2019-04 expected=2019-05
- PALLFNFINDEXM 2019-07-31 last_ref=2019-05 expected=2019-06
- PALLFNFINDEXM 2021-01-31 last_ref=2020-11 expected=2020-12
- PALLFNFINDEXM 2021-02-28 last_ref=2020-12 expected=2021-01
- PALLFNFINDEXM 2022-03-31 last_ref=2022-01 expected=2022-02
- PALLFNFINDEXM 2022-06-30 last_ref=2022-04 expected=2022-05
- PALLFNFINDEXM 2022-07-31 last_ref=2022-05 expected=2022-06
- PALLFNFINDEXM 2022-12-31 last_ref=2022-10 expected=2022-11
- PALLFNFINDEXM 2023-01-31 last_ref=2022-11 expected=2022-12
- PALLFNFINDEXM 2025-08-31 last_ref=2025-06 expected=2025-07
- PALLFNFINDEXM 2025-09-30 last_ref=2025-06 expected=2025-08
- PALLFNFINDEXM 2025-10-31 last_ref=2025-06 expected=2025-09
- PALLFNFINDEXM 2025-11-30 last_ref=2025-06 expected=2025-10
- PALLFNFINDEXM 2025-12-31 last_ref=2025-06 expected=2025-11
- UNRATENSA 2025-10-31 last_ref=2025-08 expected=2025-09
- UNRATENSA 2025-11-30 last_ref=2025-09 expected=2025-10
- PAYNSA 2009-02-28 last_ref=2008-12 expected=2009-01
- PAYNSA 2025-10-31 last_ref=2025-08 expected=2025-09
- PAYNSA 2025-11-30 last_ref=2025-09 expected=2025-10
- CEU3000000007 2025-10-31 last_ref=2025-08 expected=2025-09
- CEU3000000007 2025-11-30 last_ref=2025-09 expected=2025-10
- CEU0500000008 2025-10-31 last_ref=2025-08 expected=2025-09
- CEU0500000008 2025-11-30 last_ref=2025-09 expected=2025-10
- IPB50001N 2025-11-30 last_ref=2025-08 expected=2025-09
- HOUSTNSA 2013-11-30 last_ref=2013-08 expected=2013-09
- HOUSTNSA 2025-11-30 last_ref=2025-08 expected=2025-09
- HOUSTNSA 2025-12-31 last_ref=2025-08 expected=2025-10
- PERMITNSA 2025-11-30 last_ref=2025-08 expected=2025-09
- PERMITNSA 2025-12-31 last_ref=2025-08 expected=2025-10
- TOTALNS 2019-05-31 last_ref=2019-02 expected=2019-03

