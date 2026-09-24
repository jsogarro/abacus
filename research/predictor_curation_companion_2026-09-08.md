# Predictor curation companion — retailer revenue and CPI

September 8, 2026 · For team selection and acquisition planning, not a certified data registry.

Read alongside the [combined verified report](exogenous_predictors_COMBINED_verified_2026-09-07.md). This companion reconciles **all 50 rows of the supplied predictor inventory**, supplies a separate CPI candidate table, and proposes a small V1 qualification set. It does not repeat the literature review or claim exhaustive coverage, universal predictor rankings, completed acquisition, or measured forecasting gains.

## How to use this document

The supplied inventory is a useful starting list, not an empirically established ranking. The combined report does not establish that traditional macro variables are definitively inadequate or that alternative data universally dominate. Priorities depend on target, horizon, retailer exposure, historical information availability and access.

- **Retain:** pursue the specified candidate; qualification is still required. **Qualify:** retain the idea with the stated correction or restriction. **Defer:** reserve until the core panel or access is established. **Reject label:** reject an incorrect identity/description, not necessarily the economic hypothesis.
- **P1/P2/Reserve:** conditional research priorities inherited from, or proposed using, the combined report; not numerical feature importance. **F:** forecast before the target interval starts. **N:** within-period/pre-release nowcast. Every F use below means only information published by that origin; it does not authorize use of future realized observations.
- **M/W/D/Q:** monthly/weekly/daily/quarterly. **Public:** a public route is identified, not unrestricted redistribution or a working authenticated API. **Gated:** product, entitlement or historical contract remains unresolved. **Unverified:** exact metadata was not established in the combined report or this companion.
- **H** in the revenue table is the supplied list's stated earliest observation history, reproduced for checking—not independently verified. **For every row, earliest usable publication/vintage history and our accessible/licensed history remain unqualified.** These are three separate fields; H is not a proposed sample start. Do not use an old observation date as proof the data were available then.
- **RF/CF and D references** point to the combined report's [family priorities](exogenous_predictors_COMBINED_verified_2026-09-07.md#conditional-combined-priorities-and-complete-family-inventory) and [official-data ledger](exogenous_predictors_COMBINED_verified_2026-09-07.md#official-data-product-and-series-dispositions-d01d60). Family support does not verify a newly named series or demonstrate its isolated effect. Rows marked “new exact-series check” require additional metadata/evidence work.

**Readiness:** rows supported by D entries or the spot-checks below are candidates for a source probe; unverified IDs and gated products are not implementation inputs. None is approved as point-in-time acquisition-ready yet. This reconciles the inventory without disguising unfinished verification.

## 1. Revenue: disposition of the supplied list's 50 rows

The outcome remains company revenue over its actual fiscal quarter. Aggregate retail sales, PCE, scanner sales, visits and same-store sales are not interchangeable company revenue labels. Disclosed operating variables are a separate endogenous block.

| # | Candidate | Disposition / priority / task | Provider or exact proposed ID | Frequency / access | H (unverified) | Evidence and next qualification |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Credit/debit transactions | Qualify · P1 N; F unproven | Earnest / Facteus / Yodlee; exact product unresolved | D/W claimed; gated | ~2010 | RF4; D27–D29. Merchant-to-company mapping, panel bias, latency and license; public aggregates are not these panels. |
| 2 | Mobile foot traffic | Qualify · P1 N | Placer.ai; Advan Patterns via Dewey rather than assuming unchanged SafeGraph product | D/W claimed; gated | ~2015 | RF4; D40. Audit product lineage, store coverage and firm mapping. |
| 3 | POS/scanner SKU sales | Qualify · P1/P2 N | NielsenIQ/Kilts; Circana separate unresolved product | W; academic/commercial gated | ~1990s | RF4; D34. Participating chains/categories need not cover consolidated firm revenue. |
| 4 | Advance retail sales | Retain · P1 F | FRED `RSAFS`; Census categories to select | M; public | 1992 | RF2; D10. Sales amount, not a generic index; category/fiscal alignment and revisions. |
| 5 | Real PCE | Qualify · P1/P2 F | FRED `PCEC96` | M; public | 1959 | RF2; spot-check A below. Real SAAR spending, not nominal company sales; qualify overlap with other demand inputs. |
| 6 | Real disposable income | Retain · P1 F | FRED `DSPIC96` | M; public | 1959 | RF2; D09. Revised real SAAR; not a monthly dollar total. |
| 7 | Brand/product search | Qualify · P2 N; lagged F hypothesis | Google Trends; queries/geography and API entitlement unresolved | D/W; UI versus API differ | 2004 | RF4; D30. UI history is not API/vintage access; normalization and query stability matter. |
| 8 | Web traffic/app activity | Defer · Reserve N | Similarweb / SensorTower; exact product unresolved | D/W claimed; gated | ~2012 | RF4. Vendor estimates, retailer mapping and history need a contract. |
| 9 | Initial claims | Retain · P2 F | FRED `ICSA` | W; public | 1967 | RF2; D12. Use only released weeks; alternative labor input, not automatic additive signal. |
| 10 | Average hourly earnings | Qualify · P2 F | FRED `CES0500000003` | M; public | 2006; production series 1964 | RF2; D11. Do not splice all-employee and production-worker series as identical. |
| 11 | Michigan sentiment | Qualify · P2 F | FRED `UMCSENT` | M; public, delayed route | 1952 | RF3; D17. FRED access has a one-month delay; earlier history requires separate series qualification. |
| 12 | Nonfarm payrolls | Retain · P2 F | FRED `PAYEMS` | M; public | 1939 | RF2; D11. Benchmark revisions and release lags; choose versus other labor measures. |
| 13 | Retail inventory/sales ratio | Qualify · P2 F | Supplied ID: `ISRTC`; exact ID unresolved | M claimed; unverified | 1992 | RF1/RF2 analogy only. Aggregate ratio is not firm inventory; resolve ID before use. |
| 14 | Pump gasoline | Qualify · P2 exposure-specific F/N | FRED `GASREGW` | W; public | 1990 | RF6; D05. Fuel-selling and fuel-consuming retailers differ; origin-safe aggregation. |
| 15 | Institutional spending tracker | Defer · Reserve N | BofA Global Research; product/feed unresolved | W claimed; gated | ~2015 | RF4 analogy, not verification of BofA feed. Research-note access is not raw historical panel access. |
| 16 | Personal saving rate | Qualify · P2 F | Supplied ID: FRED `PSAVERT` | M claimed; public route, new exact-series check | 1959 | RF2 demand mechanism; revisions, denominator and income overlap need checks. |
| 17 | Revolving credit | Qualify · P2 F | FRED `REVOLSL` | M; public | 1968 | RF3; D14. Outstanding balance is not spending flow. |
| 18 | Core CPI | Qualify · P2 F control | FRED `CPILFESL` | M; public | 1957 | RF2; D01. Price control; distinguish nominal versus real revenue specification. |
| 19 | Card delinquency | Qualify · P2 F | Supplied ID: FRED `DRCCLACBS` | Q claimed; public route, new exact-series check | 1991 | RF3 mechanism. Release-aware quarterly carry; do not invent monthly observations. |
| 20 | Household debt service | Qualify · P2 F | Supplied ID: FRED `TDSP` | Q claimed; public route, new exact-series check | 1980 | RF3 mechanism; definition changes and historical vintages unresolved. |
| 21 | Weather anomalies | Qualify · P2 exposure-specific F/N | NOAA CDO `GHCND`; station/datatype selection pending | D; public token route | ~1880s | RF5; D31. Future realized weather is unavailable to F; use archived forecasts or prior observations. |
| 22 | Housing starts | Qualify · P2 F | FRED `HOUST` | M; public | 1959 | RF3; D13. Exposure-specific for home-related firms; SAAR/revisions. |
| 23 | National house prices | Qualify · P2 F | FRED `CSUSHPINSA` | M; public, rights restricted | 1987 | RF3; D35. National wealth proxy, not store-area exposure; lag/revisions. |
| 24 | Existing home sales | Defer · Reserve F | NAR/FRED; exact series and access unresolved | M claimed; gated | 1968 | RF3 analogy only. Do not invent an ID or assume full free history. |
| 25 | Mortgage rate | Qualify · P2 F | Supplied ID: FRED `MORTGAGE30US` | W claimed; public route, new exact-series check | 1971 | RF3 mechanism; survey methodology, vintage and exposure checks. |
| 26 | Cass shipments | Qualify · Reserve F | Cass/FRED `FRGSHPUSM649NCIS` | M; public release, rights check | 1990 | RF6; D42. Shipments, not expenditures; release archive unresolved. |
| 27 | Services PMI | Defer · Reserve F | ISM/Bloomberg; licensed series contract unresolved | M; gated | 1997 | RF6; D41. No assumption of a live free FRED ISM feed. |
| 28 | Consumer-goods import prices | Defer · Reserve F; reject readiness | Supplied ID: `IRQCGDEF`, unverified | M claimed; unresolved | 1982 | RF6; D16 is broader import-price context, not validation of this ID. Failed open does not prove nonexistence. |
| 29 | Dollar index | Qualify · P2 exposure-specific F | ICE DXY; alternatively FRED `DTWEXBGS` as a distinct hypothesis | D observations; rights/release check | 1973 | RF6; D16. Broad trade-weighted dollar is not DXY; no silent replacement or inherited start date. |
| 30 | Effective fed funds | Qualify · Reserve F; correct frequency | FRED `FEDFUNDS` M; `DFF` D | M or D; public | 1954 | RF6; D14; spot-check B. Choose one definition/aggregation. |
| 31 | Vehicle sales | Qualify · Reserve/exposure F | Supplied ID: FRED `TOTALSA` | M claimed; public route, new exact-series check | 1976 | RF2 analogy. Automotive demand is not every retailer's demand. |
| 32 | E-commerce share | Qualify · P2 structural F | FRED `ECOMPCTSA` | Q; public | 1999 | RF7; D57. Released share, not contemporaneously known firm online revenue. |
| 33 | Card interest rate | Qualify · P2 F | Supplied ID: FRED `TERMCBCCALLNS` | Q claimed; public route, new exact-series check | 1994 | RF3 mechanism. Define account population/APR and release lag. |
| 34 | SNAP participation | Qualify · P2 exposure-specific F | USDA FNS; national/state series and endpoint pending | M claimed; public route to qualify | 1969 | RF7; NEW1/D58 context. Participation differs from benefits/payment timing; PCTR is not SNAP. |
| 35 | Brand social sentiment | Defer · Reserve N | Brandwatch / Meltwater; corpus unresolved | D claimed; gated | ~2010 | RF5. Need timestamped corpus, stable brand mapping and independent validation. |
| 36 | Retail property vacancy | Defer · Reserve F | CBRE / CoStar; product/geography unresolved | Q claimed; gated | ~1990s | RF3/RF5 analogy only. No direct firm-F support or data contract established. |
| 37 | Conference Board confidence | Qualify · P2 F | Conference Board CCI; product/license unresolved | M; gated | 1967 | RF3; D17. OECD confidence and Michigan sentiment are not this series. |
| 38 | Retail JOLTS openings | Qualify · P2 F | Supplied ID: FRED `JTU4400JOL` | M claimed; public route, new exact-series check | 2000 | RF2/RF6 labor hypothesis; industry coverage, units and release lag to verify. |
| 39 | Participation rate | Qualify · Reserve F | Supplied ID: FRED `CIVPART` | M claimed; public route, new exact-series check | 1948 | RF2 labor hypothesis; incremental value beyond payrolls/unemployment unproven. |
| 40 | Apparel CPI | Qualify · P2 exposure F | FRED `CPIAPPSL` | M; public | 1935 | RF2; D02. Lagged category price control, not retailer promotion data. |
| 41 | Food-at-home CPI | Qualify · P2 exposure F | FRED `CUSR0000SAF11` | M; public | 1952 | RF2; D02. Grocery exposure and nominal-revenue interpretation. |
| 42 | Baa–Aaa spread | Qualify · Reserve F | FRED `BAA10Y` minus `AAA10Y` | D; public viewing, restrictive rights | 1919 | RF3; D47 plus spot-check D. Derived same-date spread; neither input alone is Baa–Aaa. Earliest common history and matching Treasury leg require checks. |
| 43 | Minimum wage | Qualify · Reserve known-policy F | DOL/state schedules; exact panel unresolved | Event-driven; M/A claimed | 1938 | RF7 mechanism only. Effective dates, announcement dates and geographic/store weights are necessary. |
| 44 | Baltic Dry Index | Defer · Reserve F | Baltic Exchange/licensed distributor; exact feed unresolved | D; gated | 1985 | RF6; D54. Public quote is not redistributable historical access. |
| 45 | Bloomberg consumer comfort | Defer · Reserve F | Bloomberg; exact series/status unresolved | W claimed; gated | 1985 | RF3 analogy only. Confirm continuity, provider and overlap with chosen sentiment input. |
| 46 | Consumer-goods production | Qualify · Reserve F | Supplied ID: FRED `IPCONGD` | M claimed; public route, new exact-series check | 1939 | RF6; D13 verifies broader INDPRO, not this subseries. Manufacturing output is not retail revenue. |
| 47 | Consumer-goods PPI | Reject broad label; qualify food-specific P2 F | FRED `WPSFD4111` = finished consumer foods | M SA; public | 1947 | RF6; D03 context; spot-check C. Food-only cost input, not all consumer goods. |
| 48 | Redbook same-store sales | Defer · Reserve N | Redbook/Bloomberg; raw feed unresolved | W claimed; gated | ~1990s | RF4/RF6; D36. “Discontinued” claim not established here; a WEI constituent does not grant raw-feed access. |
| 49 | VIX | Qualify · Reserve F | Supplied ID: FRED `VIXCLS` | D claimed; public route, new exact-series check | 1990 | RF3 risk hypothesis, not demonstrated firm revenue gain; verify source rights. |
| 50 | Real GDP | Qualify · Reserve F | Supplied ID: FRED `GDPC1` | Q claimed; public route, new exact-series check | 1947 | RF2/RF6 broad activity hypothesis; publication lag/revisions, redundancy and limited fiscal sample. |

Rows with “new exact-series check” are dispositions, not verified acquisitions. Product pricing and dates in the Slack inventory have not been independently re-certified. New identifiers should not inherit verification from a related series in the combined report.

## 2. CPI: separate candidate table

Do not copy the revenue ranking into CPI. The proposed ordering below is conditional on the approved target and horizon. History/components are not exogenous inputs, and neither frequency nor backfilled length establishes usefulness.

| Candidate / role | Priority and suitability | Provider / exact candidate | Frequency / access | Historical availability to qualify | Combined evidence |
| --- | --- | --- | --- | --- | --- |
| Headline CPI target + own history | Required F baseline | FRED `CPIAUCSL` | M SA; public | Extract first usable vintage, seasonal revisions and missing releases; freeze MoM/YoY | CF0; D01/D60 |
| Core CPI target or lagged history | Secondary target/control | FRED `CPILFESL` | M SA; public | Same checks; contemporaneous unreleased core cannot predict headline | CF0; D01 |
| Unemployment / production | P1 F, choose one activity alternative first | FRED `UNRATE` or `INDPRO` | M; public | Actual release calendar, revisions and sample overlap; no common start assumed | CF4; D11/D13 |
| Professional expectations | P1 F if target/horizon match | Philadelphia Fed SPF CPI files; exact horizon/field pending | Q survey; public download | Earliest matching forecast field and archived release dates not extracted | CF2; D18; I02/I04 |
| Gasoline prices | P1 headline N; lower-priority lagged F test | FRED `GASREGW` | W NSA; public | Published weeks only; choose monthly aggregation; historical latency unknown | CF1; D05 |
| Oil prices | Incremental/alternative energy test | FRED `DCOILWTICO` or `DCOILBRENTEU` | D; public | Completed released periods; negative WTI values prohibit unconditional logs | CF1; D04 |
| Shelter/rent CPI history | P2 lagged control | FRED `CUSR0000SAH1`, `CUSR0000SEHA` | M SA; public | Released with CPI; only lagged values under F | CF0/CF3; D02 |
| Asking/new-tenant rents | P1/P2 medium-horizon core/shelter; later | Zillow ZORI; BLS New Tenant Rent Index | M / Q; public routes | ZORI launch 2020 versus backfill; BLS observation history 2005 does not establish publication then | CF3; D24/D25 |
| Household expectations | P2 F; horizon matching required | FRED `MICH` | M; public route | One-year construct; exact release lag and origin-complete archive unresolved | CF2; D17 |
| Alternative activity composite | P2 F instead of large redundant block | FRED `CFNAI` | M; public | Revised values require vintages; avoid logs of signed index | CF4; D07 |
| Wages / labor costs | P2 component-specific F | `CES0500000003`, `ECIWAG`, `ULCNFB` | M / Q / Q; public | Distinct units, target relevance and publication lags; never future-interpolate | CF5; D11/D49 |
| Producer/import prices | P2 cost comparison | `PPIFIS`, `WPUFD49116`, `IR` | M; public | Exact SA/NSA definitions and release order; not guaranteed to precede CPI | CF5; D03/D16 |
| Broad dollar | P2 exposure/cost F | FRED `DTWEXBGS` | D observations; public | Dissemination timing versus daily observation; distinguish from DXY | CF5; D16 |
| Supply-chain pressure | Reserve / shorter-sample P2 | NY Fed GSCPI | M; public | Introduced 2022; 1997 backfill is not a 1997 real-time feed | CF6; D26 |
| Financial conditions / breakevens | Reserve F | `NFCI`, `T5YIE`, `T10YIE` | W / D / D; public | Revised composites; long-horizon risk premia differ from near-term CPI expectations | CF6; D15/D52 |
| Robust CPI history | P2 control, not external | `MEDCPIM158SFRBCLE`, `TRMMEANCPIM158SFRBCLE`, `STICKCPIM157SFRBATL` | M; public | Annualized-MoM versus YoY units and release timing must be fixed | CF0; D56 |
| Online prices / scanner / search | Defer until access; conditional N | PriceStats / NielsenIQ / Google Trends; precise products pending | Product-specific; gated | Corpus license, timestamps, revisions and target coverage unresolved | CF7; D30/D34/D46 |

## 3. Proposed V1 qualification subset — decision, not implementation claim

For the macro-only first pilot, start with **headline CPI history (`CPIAUCSL`) and one activity input (`UNRATE` or `INDPRO`)**. This is a minimal integration/coverage test, not the final sufficient CPI predictor panel. Freeze the precise inflation transformation and forecast origin/horizon before acquisition. A three-month offset is not automatically an approved “1Q” aggregate target.

Then qualify **one horizon-matched SPF CPI expectation** as a candidate input or external forecast benchmark. It has a separate public download route, not an assumed FRED series. If the requested horizon is not supplied, defer it rather than relabel an annual forecast. For headline energy, test one **lagged** oil signal only after source timing is established; the strongest gasoline-nowcast rationale belongs in a separate N protocol, not silently in V1 F.

Do not initially require all 30–50 macro series, proprietary spending feeds, rents with unresolved vintages, or WRDS. Retain these in the backlog. Revenue expansion starts after choosing the five retailers and qualifying fiscal labels: own history/calendar controls, category retail demand and `DSPIC96`, followed by separate disclosed-operations experiments.

The notebook and app are not automatically aligned to this selection. Approval here does not enable TreeSHAP, new baselines, new series or statistical tests; see the [V1–V5 meeting brief](../docs/team_meeting_brief_2026-09-09.md).

## 4. Metadata spot-checks and acquisition gate

These checks supplement the combined report; they are not a full re-verification of all 50 entries:

- **A — PCE:** [PCEC96](https://fred.stlouisfed.org/series/PCEC96) is monthly real PCE in chained dollars at a seasonally adjusted annual rate. It is distinct from nominal `PCE` in D09. Earliest vintage/history claims were not checked.
- **B — policy rate:** [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) is monthly, an average of daily figures; [DFF](https://fred.stlouisfed.org/series/DFF) is daily. Correct row 30 rather than resampling under the wrong identity.
- **C — PPI:** [WPSFD4111](https://fred.stlouisfed.org/series/WPSFD4111) is monthly SA finished consumer foods, not a broad consumer-goods index. Its supplied 1947 start is not verified.
- **D — credit spread:** [BAA10Y](https://fred.stlouisfed.org/series/BAA10Y) and [AAA10Y](https://fred.stlouisfed.org/series/AAA10Y) are daily corporate-versus-Treasury spreads. The proposed subtraction is a derived candidate, not one series. Verify matching dates/Treasury inputs and rights; do not transfer a historical Moody's yield start date to the derived feed.
- Opens for `IRQCGDEF` and `ISRTC` did not establish their identities. Keep unresolved; failed retrieval is not proof of discontinuation or nonexistence. Likewise, the Slack Redbook discontinuation claim remains unverified.

Before marking a selected candidate **ready**, record: exact provider/ID and definition; transformation/unit; observation interval; observation-history start/end; earliest usable release/vintage and complete-origin range; accessible/licensed range; release timestamp/timezone; retrieval timestamp/source hash; corporate/category mapping; and exclusion reasons. Test at several historical origins and count usable target outcomes before fitting. No latest-data fallback may silently replace missing historical information.

**Team decision:** approve the V1 target and small shortlist, nominate owners for unresolved source probes, then freeze the registry. Status: literature review delivered; all 50 starting candidates dispositioned; metadata qualification and acquisition readiness remain explicitly partial. No datasets were acquired and no performance claims added by this companion.
