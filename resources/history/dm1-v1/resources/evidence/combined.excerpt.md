<!-- ABACUS EVIDENCE EXCERPT: combined; NOT THE FULL DOCUMENT.
Original relative path: research/exogenous_predictors_COMBINED_verified_2026-09-07.md
Source gaps are labeled; provenance is in snapshot.json. -->

<!-- Original source resumes at line 1. -->
# Exogenous predictors of retailer revenue and US CPI: a literature review

Research and source-verification date: September 7, 2026. Project Abacus. Implementation status appears in Appendix G. This review adds no forecast experiment or measured performance result.

*Revised September 12, 2026. The predictor rationale appears as a literature review (Sections 2 to 3) with a selection summary (Section 4) and verified references (Section 5). The correction ledger, family inventory, rank mappings and citation/data ledgers appear in Appendices A to E; data-feasibility and implementation-status material appears in Appendices F and G and is updated as runs are performed.*

## 1. Introduction and scope

The strongest practical starting point is a small public-data experiment with correct historical information sets: retailer own-history and fiscal-calendar baselines, then category demand and income; CPI own-history baselines, then a horizon-matched expectation, an activity/slack measure, and energy for headline nowcasting. Test disclosed retailer operations separately because inventory, margins and store capacity are endogenous information. Merchant cards, visits and search deserve a separate nowcast protocol, with verified access and historical timestamps.

The wider candidate space includes scanner panels, credit conditions, uncertainty, logistics, business surveys and textual indicators. Many of these are mechanisms, aggregate or foreign-country results, or data products rather than validated quarterly retailer or monthly US CPI predictors, and annual operating evidence, preliminary papers, study-specific performance figures and indirect CPI evidence all carry the qualifications recorded in the citation ledgers (Appendix D).

This review does not claim exhaustive literature coverage, universal state of the art, or measured feature importance.

### 1.1 Targets and evidence rules

Revenue is nominal consolidated company revenue over its actual fiscal quarter, with dollar errors and a separately specified positive-revenue YoY growth target. Aggregate retail sales, domestic card spending, same-store sales, units and manufacturer sales are related outcomes, not interchangeable ground truth. International exposure, fuel, fees, acquisitions and store expansion matter. Fiscal weeks, 52/53-week years and movable holidays are design controls.

CPI is monthly US headline or core inflation. Register either monthly `100 × Δlog(CPI)` or YoY `100 × (CPI/CPI[-12] − 1)` and evaluate each horizon separately; accurate index levels do not establish accurate inflation changes. Core PCE, foreign inflation, annual survey targets and shelter components provide indirect evidence unless the study also tests the exact task.

**F** means an origin before the target period begins. **N** means an origin within the target period or after its end but before release. A previous-period observation may still be unpublished. Published firm accounting belongs in an operating block; own inflation and CPI components belong in a history block; calendars belong in controls. External predictors are outside that accounting/index construction, not necessarily causally exogenous.

Priorities below are qualitative: **P1** = first conditional comparison for the stated task; **P2** = subsequent focused comparison; **reserve** = unproven, redundant, access-limited or mismatched evidence. P1 does not certify a ready dataset or a replicated isolated effect. Evidence distinguishes direct forecasts, contemporaneous information/analyst-error tests, mechanisms and provider descriptions. Repeated citations across reports count once; success of a model bundle does not validate every member.

<!-- Original source resumes at line 184. -->
## Appendix B. Family inventory and conditional priorities

For a public **revenue F** pilot, qualify category retail demand plus one income measure first (RF2), then broad market returns (RF3). Disclosed operations (RF1) are a separate companion experiment; manually reconstructed store histories can follow. For licensed **revenue N**, prioritize merchant cards, then matched device/scanner observations (RF4); search is a separate access-gated comparison, followed by satellite counts. This order reflects exact-task relevance and feasibility, not pooled effect sizes.

For **headline CPI N**, compare released pump prices against the history baseline first, with oil as an incremental or alternative input (CF1). For **6 to 12 month/core F**, prioritize horizon-matched professional expectations, rental signals on a supported shorter sample, and one activity/slack specification (CF2–CF4). Wages, PPI and other costs follow as component-specific comparisons. Rent readiness can change execution order without changing scientific priority.

| Family | Inventory and classification | Conditional priority and evidence boundary |
| --- | --- | --- |
<!-- Original source resumes at line 194. -->
| RF2 | Category retail sales/goods PCE; category CPI; DPI, wage income/payrolls, claims | P1 small public F demand block; labor variants P2 or substitutes. Category and exposure matching matter; mechanism/aggregate evidence exceeds direct firm-F evidence. R8–R10; D09–D12. |
<!-- Original source resumes at line 196. -->
| RF4 | Merchant cards, scanner/POS purchases, mobile visits/device activity, search, satellite parking, external web/app traffic | P1 licensed N cards and matched activity; conditional search comparison; P2 satellite/web. Observed target-quarter activity is N. Product coverage and samples differ; manufacturer data do not cover total retailer revenue. R4–R6/R13; D23/D27–D30/D33–D34/D40. |
<!-- Original source resumes at line 200. -->
| CF0 | Own inflation, CPI components, median/trimmed/sticky inflation, learned distributions/weights; calendar/release metadata | Baseline/history, not external. P1 seasonal-naive/AR and a feasible trend/UCSV comparator plus compact lagged components; P2 robust-core history; learned weights reserve and fitted within folds. C4/C8/C11–C12; D01–D02/D56. |
| CF1 | Pump gasoline, WTI/Brent; optional natural gas/electricity/food commodities | P1 headline N gasoline; test oil separately/incrementally. Medium-horizon/core use lower priority; unqualified other energy/food feeds reserve. C1/C6; D04–D05. |
| CF2 | Professional SPF/Blue Chip/Livingston; household MICH/SCE; BIE own costs; SoFIE CPI expectations | P1 matched professional F benchmark/input; P2 household/BIE comparison on supported samples. BIE has one-year CPI evaluation despite measuring own costs; SoFIE remains reserve. Survey target/horizon and access differ. I02/I04; D17–D20. |
<!-- Original source resumes at line 204. -->
| CF4 | Activity factors/CFNAI; unemployment/gap/duration; payrolls/hours/IP/utilization/starts | P1 one compact F activity/slack alternative; larger factor block P2. Revised NAIRU cannot be interpolated backward. Historical data-rich evidence does not isolate each member. C3–C5; D06–D07/D11/D13/D45/D50. |
| CF5 | PPI/import prices/dollar; wages/ECI/ULC/Atlanta/Indeed; survey prices; labor vacancies/quits | P2 component/cost comparisons; alternative wages and tightness reserve. Core-PCE/system or foreign evidence is indirect. Unknown series/products excluded from ready registry. C5–C6/C8–C9; D03/D16/D41/D48–D49/D55. |
| CF6 | GSCPI; BDI/Cass; financial conditions/EBP; yields/policy/breakevens; money/debt | Reserve, with focused GSCPI shorter-sample P2 option. Mechanisms are not forecast ablations; overlapping composites and components are not independent corroboration. C3/C9; D14–D15/D26/D42/D47/D52/D54. |
<!-- Original source resumes at line 208. -->

## Appendix C. Original ranking entries mapped

A and B refer to the earlier revenue and CPI candidate rankings. KR, KC and H refer to a second, independent candidate ranking (revenue, CPI and history series); bare R# and C# entries cite that ranking's study capsules. “Merged” preserves a candidate in the named family; it is not automatic implementation. Split entries retain their different constructs. Study audit IDs in the ledger are distinct from these rank IDs.

| Original revenue entry | Combined family and disposition | Original revenue entry | Combined family and disposition |
| --- | --- | --- | --- |
| A1 cards | RF4 merged N; public aggregates RF2 conditional | A16 starts | RF3 merged, exposure-specific |
| A2 search | RF4 retained conditional | A17 analyst revisions | RF5 benchmark/reserve; thesis found, revenue-support claim rejected |
| A3 DPI | RF2 retained, tier/frequency corrected | A18 SLOOS | RF3 merged, conditional |
<!-- Original source resumes at line 219. -->
| A5 payrolls | RF2 merged, P2 alternative | A20 CPI | RF2 merged price block |
<!-- Original source resumes at line 221. -->
| A7 satellite | RF4 retained N, Tobin's q attribution corrected | A22 EPU | RF3 reserve |
| A8 scanner | RF4 retained conditional | A23 mobile visits | RF4 merged N |
<!-- Original source resumes at line 226. -->
| A12 claims | RF2 merged P2 alternative | A27 port imports | RF6 reserve |
<!-- Original source resumes at line 230. -->

| Revenue rank entry | Combined family and disposition | Revenue rank entry | Combined family and disposition |
| --- | --- | --- | --- |
<!-- Original source resumes at line 234. -->
| KR2 store capacity | RF1 retained operations, later manual work | KR15 web/app | RF4 external; RF1 internal, conditional |
| KR3 margin/COGS | RF1 retained operations | KR16 satellite | RF4 merged N |
| KR4 search | RF4 retained conditional | KR17 promotions | RF1/RF5 known plans, conditional |
| KR5 cards | RF4 retained N | KR18 employment/claims | RF2 merged P2 |
| KR6 device visits | RF4 retained N | KR19 housing | RF3 merged |
<!-- Original source resumes at line 241. -->
| KR9 category demand | RF2 retained | KR22 SG&A/investment | RF1 merged operations |
| KR10 category CPI | RF2 retained | KR23 energy | RF6 exposure-specific |
| KR11 income | RF2 retained | KR24 peers | RF5 reserve |
<!-- Original source resumes at line 246. -->

| Original CPI entry | Combined family and disposition | Original CPI entry | Combined family and disposition |
| --- | --- | --- | --- |
| B1 surveys/BIE | CF2 split professional P1 and qualified own-cost comparison | B16 ISM prices | CF5 reserve/component test |
| B2 household surveys | CF2 P2 | B17 Atlanta wages | CF5 reserve |
| B3 rents | CF3 retained conditional | B18 ULC/ECI/AHE | CF5 merged P2/component |
| B4 macro factors | CF4 retained P2 | B19 curve | CF6 reserve |
| B5 crude oil | CF1 retained short-headline | B20 duration slack | CF4 reserve alternative |
| B6 slack | CF4 retained comparator | B21 commodities | CF1 food reserve; CF5 PPI merged |
| B7 PPI | CF5 retained conditional, ID corrected | B22 NFCI | CF6 reserve |
| B8 breakevens | CF6 reserve | B23 search | CF7 reserve; online-price attribution rejected |
| B9 imports/dollar | CF5 merged | B24 SoFIE | CF2 reserve, short sample |
| B10 GSCPI | CF6 conditional P2 | B25 news | CF7 reserve |
| B11 activity | CF4 merged | B26 BDI | CF6 reserve/overlap |
| B12 online prices | CF7 retained conditional N | B27 Cass | CF6 reserve |
| B13 EBP | CF6 reserve | B28 Indeed wages | CF5 reserve |
| B14 money/debt | CF6 reserve | B29 cards | CF7 reserve demand control |
| B15 scanner | CF7 retained conditional N | CPI gap histories | CF0 baseline/history |

| CPI/history rank entry | Combined family and disposition | CPI/history rank entry | Combined family and disposition |
| --- | --- | --- | --- |
| KC1 gasoline | CF1 retained P1 N | KC15 household expectations | CF2 P2 |
| KC2 professional expectations | CF2 retained P1 | KC16 yields/policy | CF6 reserve |
| KC3 crude | CF1 merged | KC17 breakeven | CF6 reserve |
| KC4 rents | CF3 retained conditional | KC18 food commodities | CF1 reserve |
| KC5 activity factor | CF4 retained | KC19 IP/utilization | CF4 merged alternatives |
| KC6 slack | CF4 retained comparator | KC20 tightness | CF5 reserve |
| KC7 PPI | CF5 retained conditional | KC21 online/scanner/used-car | CF7 split conditional N/reserve |
| KC8 payrolls/hours | CF4 merged alternatives | KC22 money/financial conditions | CF6 reserve |
| KC9 wages | CF5 retained component comparison | H1 own inflation | CF0 baseline |
| KC10 survey prices | CF5 conditional/reserve | H2 components | CF0 history |
| KC11 supply/GSCPI | CF6 conditional P2 | H3 median/trimmed | CF0 history |
| KC12 housing/vacancies | CF3 merged | H4 learned weights | CF0 research reserve |
| KC13 imports | CF5 merged | H5 calendar/release metadata | CF0 baseline controls |
| KC14 dollar | CF5 merged | CPI gap fiscal/global | CF7 unresolved research reserve |

## Appendix D. Canonical citation and data ledgers

The following ledgers preserve every audit ID, original-entry mapping and explicit access/claim qualification. Identity verification means a paper or provider was located; it does not establish the quoted claim. Full-text inspection, abstract/metadata inspection, search-only discovery, inaccessible text and unidentified references remain distinct. Shared papers may appear in both domain ledgers to preserve mappings; they represent one source, not independent replication. No exact numerical result was independently recomputed, and no plagiarism/similarity percentage was measured. Primary-source checks were performed September 7, 2026 under a primary-source audit workflow that separates citation identity from claim support.


<!-- Original source resumes at line 442. -->
### Official data, product and series dispositions (D01–D60)

K refers to the companion source matrix or release contract of the KR/KC ranking. All original Data source lines are covered. Official metadata verification does not mean local acquisition, unrestricted licensing, complete vintage coverage or predictive gain. Canonical `/series/ID` links normalize that ranking's equivalent `/data/ID` links. No bulk vintage extraction or end-to-end pipeline validation was performed. Unless specifically noted, earliest usable vintage and origin-by-origin completeness remain unknown.

| ID / mappings | Official citation / identifiers | Verified metadata and disposition; remaining gap |
| --- | --- | --- |
| D01 K; A20; B target | [CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL), [CPILFESL](https://fred.stlouisfed.org/series/CPILFESL) | Monthly SA headline and all-items-less-food-energy index levels. Retain targets/lagged history; specify MoM versus YoY. First usable vintage/complete historical calendar not audited. |
| D02 K; A19; B3 | [CUSR0000SAH1](https://fred.stlouisfed.org/series/CUSR0000SAH1), [CUSR0000SETB01](https://fred.stlouisfed.org/series/CUSR0000SETB01), [CUSR0000SEHA](https://fred.stlouisfed.org/series/CUSR0000SEHA), [CPIAPPSL](https://fred.stlouisfed.org/series/CPIAPPSL), [CUSR0000SEHE](https://fred.stlouisfed.org/series/CUSR0000SEHE), [CUSR0000SAF11](https://fred.stlouisfed.org/series/CUSR0000SAF11) | Monthly SA shelter, gasoline, rent of primary residence, apparel, fuel oil/other fuels, food-at-home respectively. Components released with CPI; require lags for unreleased aggregate prediction. Retail deflators are not firm-level item prices/promotions. |
| D03 K; B7/B21 | [PPIACO](https://fred.stlouisfed.org/series/PPIACO), [PPIFIS](https://fred.stlouisfed.org/series/PPIFIS), [WPUFD49207](https://fred.stlouisfed.org/series/WPUFD49207), [WPUFD49116](https://fred.stlouisfed.org/series/WPUFD49116), [BLS classification](https://www.bls.gov/ppi/fd-id/ppi-final-demand-intermediate-demand-aggregation-indexes-by-title-and-series-id.htm) | Monthly all commodities, final demand, finished goods, and final demand less foods/energy/trade services. Correct mislabelled third identifier. PPIACO and WPU series NSA; PPIFIS SA. Release ordering and vintage availability unresolved by origin; no generic same-month lead assumed. |
| D04 K; A6; B5 | [DCOILWTICO](https://fred.stlouisfed.org/series/DCOILWTICO), [MCOILWTICO](https://fred.stlouisfed.org/series/MCOILWTICO), [WTISPLC](https://fred.stlouisfed.org/series/WTISPLC), [DCOILBRENTEU](https://fred.stlouisfed.org/series/DCOILBRENTEU) | Daily WTI/Brent and monthly WTI variants, dollars/barrel. Retain energy candidates; observation date is not release time. Avoid unconditional logs of WTI. Monthly variant definitions must be fixed rather than spliced casually; complete history/vintages not extracted. |
| D05 K; A6; CPI energy proposal | [GASREGW](https://fred.stlouisfed.org/series/GASREGW), [GASREGM](https://fred.stlouisfed.org/series/GASREGM) | Weekly Monday regular gasoline, dollars/gallon NSA; GASREGM monthly end-of-period. Public candidate; archive publication timing and choose aggregation deliberately. Vintage coverage unknown. |
<!-- Original source resumes at line 454. -->
| D07 K; B activity | [CFNAI](https://fred.stlouisfed.org/series/CFNAI) | Monthly Chicago activity index; can be negative. Retain levels/differences, not log/growth transform. Revised composite; origin-vintage support not established. |
<!-- Original source resumes at line 456. -->
| D09 K; A3 | [DSPIC96](https://fred.stlouisfed.org/series/DSPIC96), [A067RO1Q156NBEA](https://fred.stlouisfed.org/series/A067RO1Q156NBEA), [PCE](https://fred.stlouisfed.org/series/PCE) | Monthly real DPI (chained 2017 dollars SAAR), quarterly YoY real-DPI change, monthly nominal PCE SAAR. Income is revised, so “available macro” is not first-release history. Annual rates are not monthly totals; no finding that DPI is revision-proof or reliably strongest exogenous predictor. |
| D10 K; A10 sector analogue | [RSAFS](https://fred.stlouisfed.org/series/RSAFS), [RETAILSMNSA](https://fred.stlouisfed.org/series/RETAILSMNSA), [Census category tables](https://www.census.gov/retail/marts/www/timeseries.html), [archives](https://www.census.gov/retail/data.html) | Monthly advance retail/food-services SA and retailers sales NSA are distinct releases/coverage. Category file discovery verified; precise sector codes, classification bridges, historical original releases and fiscal weights remain unresolved. Aggregate retail is a covariate/analogue, not firm ground truth. |
| D11 K; A5; B6/B11 | [PAYEMS](https://fred.stlouisfed.org/series/PAYEMS), [USTRADE](https://fred.stlouisfed.org/series/USTRADE), [UNRATE](https://fred.stlouisfed.org/series/UNRATE), [U6RATE](https://fred.stlouisfed.org/series/U6RATE), [CES0500000003](https://fred.stlouisfed.org/series/CES0500000003) | Monthly total nonfarm/retail payrolls, unemployment/U6, private average hourly earnings. USTRADE source CES4200000001. Retain conditional labor block with release-specific revisions/benchmarks; distinct series coverage and vintages not assumed identical. |
| D12 K; A12 | [ICSA](https://fred.stlouisfed.org/series/ICSA), [IC4WSA](https://fred.stlouisfed.org/series/IC4WSA) | Weekly claims and four-week moving average, SA. Aggregating only released weeks yields partial-quarter features; week-end labels alone are insufficient. History/vintage extraction unresolved. |
| D13 K; A16; B11 | [INDPRO](https://fred.stlouisfed.org/series/INDPRO), [TCU](https://fred.stlouisfed.org/series/TCU), [HOUST](https://fred.stlouisfed.org/series/HOUST), [HOUST1F](https://fred.stlouisfed.org/series/HOUST1F) | Monthly production index/capacity percent, total/single-family starts SAAR. Revised public data; no contemporaneous lead automatically implied. JCHS LIRA is a separately named A16 adjunct: exact release series/access/vintages not audited, do not retain as ready feed. |
| D14 K; A13/A30; B14 | [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS), [M2SL](https://fred.stlouisfed.org/series/M2SL), [M2REAL](https://fred.stlouisfed.org/series/M2REAL), [TOTALSL](https://fred.stlouisfed.org/series/TOTALSL), [REVOLSL](https://fred.stlouisfed.org/series/REVOLSL), [GFDEBTN](https://fred.stlouisfed.org/series/GFDEBTN) | Monthly rate, nominal/real money, total/revolving credit; debt GFDEBTN quarterly. Rate levels/pp changes; money/credit growth conditional. M2REAL embeds a deflator and revisions. Do not describe money/debt ratio as entirely monthly without an availability-aware quarterly join. Exact definitional-break treatment remains open. |
| D15 K; A15; B8/B19 | [T10Y3M](https://fred.stlouisfed.org/series/T10Y3M), [T10Y2Y](https://fred.stlouisfed.org/series/T10Y2Y), [T10YIE](https://fred.stlouisfed.org/series/T10YIE), [T5YIE](https://fred.stlouisfed.org/series/T5YIE), [T5YIFR](https://fred.stlouisfed.org/series/T5YIFR) | Daily spreads/breakevens, percent. Long tenors and liquidity/risk premia differ from 1–12 month CPI forecasts. Use pre-origin published values and pp changes; negative spreads invalidate unconditional log/growth. Claim “only daily free market expectation” is unjustified exclusivity. |
| D16 K; B9 | [DTWEXBGS](https://fred.stlouisfed.org/series/DTWEXBGS), [IR](https://fred.stlouisfed.org/series/IR); attempted IREXFDFDS | Daily nominal broad dollar, monthly NSA all-commodity import prices. H.10 observation frequency is not dissemination frequency. `IREXFDFDS` open failed and exact identifier search did not verify it: unresolved, do not implement or silently substitute. |
| D17 K; A14; B2 | [UMCSENT](https://fred.stlouisfed.org/series/UMCSENT), [MICH](https://fred.stlouisfed.org/series/MICH), [CSCICP03USM665S](https://fred.stlouisfed.org/series/CSCICP03USM665S) | Monthly sentiment, inflation expectation, OECD amplitude-adjusted confidence. UMCSENT explicitly delayed one month on FRED; earlier history points to UMCSENT1 (not separately opened). MICH is not both one-year and five-year series under the same ID. MICH-specific lag/history and NY Fed SCE detailed file/horizon not independently qualified. OECD confidence is not raw Conference Board CCI; CCI license/history unverified. |
| D18 K; B1 | [Philadelphia SPF CPI files](https://www.philadelphiafed.org/surveys-and-data/cpi-spf) | Quarterly survey, public CPI files with release/history documentation. Carry from publication, align forecast target/horizon. CPI-specific earliest complete forecast/vintage interval not extracted. Blue Chip exact product/subscription history unresolved; cannot certify all B1 alternatives free. |
<!-- Original source resumes at line 469. -->
| D22 K; A10/A29 | [S&P/WRDS](https://wrds-www.wharton.upenn.edu/documents/2180/WRDS_SP_Webinar_Feb_002.pdf) | Official product slides explicitly say North America quarterly income-statement revisions overwrite values; Snapshot retains iterations with effective/thru delivery dates. Retain conditional licensed route; ordinary quarterly + rdq is not PIT. Exact saleq/revtq/invtq/cogsq/oancfy/fiscal-field dictionary and CRSP contract not acquired. Snapshot delivery dates are not first public release timestamps. |
<!-- Original source resumes at line 471. -->
| D24 K; B3 | [ZORI methodology](https://www.zillow.com/research/methodology-zori-repeat-rent-27092/), [downloads](https://www.zillow.com/research/data/) | Monthly asking-rent product; launch documented May 2020 for April data. Back history is not prelaunch availability. File/geography coverage/vintage completeness unverified; “~2014–15” not a universal start. ZORF is a forecast product, not ZORI. |
<!-- Original source resumes at line 473. -->
| D26 K; B10/B26 | [GSCPI](https://www.newyorkfed.org/research/policy/gscpi), [2022 introduction](https://libertystreeteconomics.newyorkfed.org/2022/01/a-new-barometer-of-global-supply-chain-pressures/) | Public monthly composite introduced 2022 with backfilled 1997 history; source components have differing availability/imputation. Retain conditional shorter real-time or labelled retrospective test. Neither public component rights nor full early vintages follow from public composite. |
<!-- Original source resumes at line 488. -->
| D41 A24/B16 | [FRED ISM removal](https://news.research.stlouisfed.org/2016/06/institute-for-supply-management-data-to-be-removed-from-fred/), [LEI component description](https://www.conference-board.org/data/bci/index.cfm?id=2160), [AMTMNO](https://fred.stlouisfed.org/series/AMTMNO) | All 22 ISM series removed June 24, 2016; NAPMPI/NAPMPRI failed, no live FRED choice. LEI page verifies monthly ISM new-orders diffusion construct only. AMTMNO monthly manufacturers' hard-dollar orders is different, later data. ISM licensed current/historical products not acquired; predictor efficacy not proven by methodology. |
<!-- Original source resumes at line 496. -->
| D49 B18 | [ULCNFB](https://fred.stlouisfed.org/series/ULCNFB), [ECIWAG](https://fred.stlouisfed.org/series/ECIWAG); CES0500000003 in D11 | ULC and private-industry ECI wages are quarterly, AHE monthly. Units/seasonality differ; release-aware carry only. Revisions/complete history not audited. |
<!-- Original source resumes at line 499. -->
| D52 B22 | [NFCI](https://fred.stlouisfed.org/series/NFCI), [ANFCI](https://fred.stlouisfed.org/series/ANFCI) | Weekly Chicago financial conditions indexes verified. Exact Chicago citation “National Financial Conditions Index: Frequently Asked Questions” remains unresolved after the attempted URL failed; 2023 date/105 constituents not independently verified here. The exact Atlanta macroblog was subsequently verified in I44: it concerns FCI-G, not NFCI CPI forecast validation. Retain series identity only, not inferred forecasting evidence. |
<!-- Original source resumes at line 503. -->
| D56 B gap; K component/history candidates | [MEDCPIM158SFRBCLE](https://fred.stlouisfed.org/series/MEDCPIM158SFRBCLE), [TRMMEANCPIM158SFRBCLE](https://fred.stlouisfed.org/series/TRMMEANCPIM158SFRBCLE), [STICKCPIM157SFRBATL](https://fred.stlouisfed.org/series/STICKCPIM157SFRBATL) | Verified monthly median, 16% trimmed-mean and sticky-price CPI series. Add as CPI-internal history benchmark family, not external variables; chosen units (annualized monthly versus YoY variants) must be read before transformation. Not same as optimized research-only history. |
<!-- Original source resumes at line 508. -->


<!-- Original source resumes at line 521. -->
## Appendix E. Coverage reconciliation and limits

### Coverage reconciliation and remaining limits

The ledger contains 69 revenue, 66 CPI, 60 data-contract and three new-source disposition records. These are not counts of independently verified studies: RV11/I10, RV38/I15 and RV32/I39 repeat the same papers across domains; data-provider citations also recur, and I08 summarizes I06. Source versions retain their separate inspection limits. All original A1–A30/B1–B29 candidates and KR1–KR25/KC1–KC22/H1–H5 map above; all R1–R16/C1–C13 study capsules map in the ledgers. Explicit unresolved placeholders are retained instead of guessed citations.

Cross-ledger reconciliations: I44 supersedes D52's earlier inability to locate Atlanta's exact macroblog; RV51 resolves the February 2025 retail-postings blog without validating revenue forecasts. RV33/LIRA remains unresolved despite its initial descriptive-document label. The exact July 2025 Indeed wage blog, Cass FRED blog, Forex.com item and JPMC pandemic-title reference remain unverified as identified in D28/D42/D54/D55 and RV48. B3's unnamed Zillow/Econbrowser quantitative self-report is not adopted. Unnamed traditions, generic vendor alternatives and author-only gaps supply no extra evidence weight.

This review used the audit distinction between citation identity and claim support to set priorities and correct earlier candidate rankings. Primary metadata, abstracts, selected full-text passages and official provider contracts were checked; exact forecast results were not replicated. Previously inspected drafts/slides not reread in this audit remain labelled, and search-only/inaccessible papers have not been upgraded. Neither source access nor public-series existence certifies the proposed historical information set. The run guide records software verification of the implemented bounded contract; any empirical claim additionally requires the source qualification and tested real-data comparison described above.

## Appendix F. Data feasibility and release contract

The D01–D60 ledger below records official metadata and unresolved products separately. An opened series page is not an approved registry entry: access, earliest usable vintage, origin completeness, release timestamps and selected coverage still require validation. Public viewing does not establish unrestricted redistribution rights. Unvalidated IDs, including `IREXFDFDS`, must not enter the approved registry.

For each candidate, freeze entity/series, definition, units/adjustment, observation interval, public release timestamp/timezone, vintage-valid interval, retrieval timestamp and source hash. Accounting additionally requires concept, accession, form, duration and consolidated scope. Determine scoring-target vintage separately from predictor vintage. Select the latest version actually known at each origin, retaining all SEC filings before selection. Ordinary revised Compustat plus `rdq` does not recreate overwritten history; Snapshot delivery time also differs from first public disclosure. [SEC documentation](https://www.sec.gov/search-filings/edgar-application-programming-interfaces), [WRDS/S&P documentation](https://wrds-www.wharton.upenn.edu/documents/2180/WRDS_SP_Webinar_Feb_002.pdf).

Use publication-aware fiscal aggregation, retaining released counts, age and missingness. Stocks, flows, SAAR values, indexes and rates require distinct treatment. Carry quarterly surveys only after publication; never interpolate using the next survey. Fit imputation, factors, scaling and selection inside training folds. Historical FRED requests need explicit real-time bounds; failed vintage retrieval must fail or produce separately labelled retrospective results, never silently use latest data. [FRED real-time semantics](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html).

The first pilot should have a compact coverage table showing eligible origins and exclusions before fitting. Restrict rent/GSCPI/search extensions to demonstrably supported information histories; prelaunch backfill is not contemporaneous availability. Observe annual CPI seasonal revisions, and preserve genuinely unpublished target months if extending into the October 2025 funding-lapse interval. [BLS seasonal-adjustment FAQ](https://www.bls.gov/cpi/seasonal-adjustment/questions-and-answers.htm).

