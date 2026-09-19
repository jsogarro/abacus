<!-- ABACUS EVIDENCE EXCERPT: companion; NOT THE FULL DOCUMENT.
Original relative path: research/predictor_curation_companion_2026-09-08.md
Source gaps are labeled; provenance is in snapshot.json. -->

<!-- Original source resumes at line 1. -->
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
<!-- Original source resumes at line 74. -->
| 50 | Real GDP | Qualify · Reserve F | Supplied ID: FRED `GDPC1` | Q claimed; public route, new exact-series check | 1947 | RF2/RF6 broad activity hypothesis; publication lag/revisions, redundancy and limited fiscal sample. |

Rows with “new exact-series check” are dispositions, not verified acquisitions. Product pricing and dates in the Slack inventory have not been independently re-certified. New identifiers should not inherit verification from a related series in the combined report.

<!-- Original source resumes at line 102. -->
## 3. Proposed V1 qualification subset — decision, not implementation claim

For the macro-only first pilot, start with **headline CPI history (`CPIAUCSL`) and one activity input (`UNRATE` or `INDPRO`)**. This is a minimal integration/coverage test, not the final sufficient CPI predictor panel. Freeze the precise inflation transformation and forecast origin/horizon before acquisition. A three-month offset is not automatically an approved “1Q” aggregate target.

Then qualify **one horizon-matched SPF CPI expectation** as a candidate input or external forecast benchmark. It has a separate public download route, not an assumed FRED series. If the requested horizon is not supplied, defer it rather than relabel an annual forecast. For headline energy, test one **lagged** oil signal only after source timing is established; the strongest gasoline-nowcast rationale belongs in a separate N protocol, not silently in V1 F.

Do not initially require all 30–50 macro series, proprietary spending feeds, rents with unresolved vintages, or WRDS. Retain these in the backlog. Revenue expansion starts after choosing the five retailers and qualifying fiscal labels: own history/calendar controls, category retail demand and `DSPIC96`, followed by separate disclosed-operations experiments.

The notebook and app are not automatically aligned to this selection. Approval here does not enable TreeSHAP, new baselines, new series or statistical tests; see the [V1–V5 meeting brief](../docs/team_meeting_brief_2026-09-09.md).

## 4. Metadata spot-checks and acquisition gate

These checks supplement the combined report; they are not a full re-verification of all 50 entries:

- **A — PCE:** [PCEC96](https://fred.stlouisfed.org/series/PCEC96) is monthly real PCE in chained dollars at a seasonally adjusted annual rate. It is distinct from nominal `PCE` in D09. Earliest vintage/history claims were not checked.
- **B — policy rate:** [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) is monthly, an average of daily figures; [DFF](https://fred.stlouisfed.org/series/DFF) is daily. Correct row 30 rather than resampling under the wrong identity.
<!-- Original source resumes at line 120. -->
- Opens for `IRQCGDEF` and `ISRTC` did not establish their identities. Keep unresolved; failed retrieval is not proof of discontinuation or nonexistence. Likewise, the Slack Redbook discontinuation claim remains unverified.

Before marking a selected candidate **ready**, record: exact provider/ID and definition; transformation/unit; observation interval; observation-history start/end; earliest usable release/vintage and complete-origin range; accessible/licensed range; release timestamp/timezone; retrieval timestamp/source hash; corporate/category mapping; and exclusion reasons. Test at several historical origins and count usable target outcomes before fitting. No latest-data fallback may silently replace missing historical information.

**Team decision:** approve the V1 target and small shortlist, nominate owners for unresolved source probes, then freeze the registry. Status: literature review delivered; all 50 starting candidates dispositioned; metadata qualification and acquisition readiness remain explicitly partial. No datasets were acquired and no performance claims added by this companion.
