# Decision log

Decisions made outside the repository — in Slack, in a sync, on a call. Git records
*what* changed; this records *why*, and who said so.

## Why this exists

**The final report.** The Methodology and Limitations chapters have to explain why we
chose a 10% significance level, why h=6 alone gates the success criterion, why the study
period rests on a documented proxy. Without this file the final report writers' only route
to the reasoning is reading three months of Slack.

**The pre-registration's integrity.** Every amendment needs an outcome-independent
justification. This is the evidence that each decision was made before results existed —
which is the entire claim the freeze rests on.

**The weekly report.** The narrative half cannot be derived from git. Everything of
substance in the status summaries has come from decisions recorded here.

**Not relitigating.** Theoretical positions can be argued endlessly, and LLMs will argue
them on request. When something resurfaces, the answer should be a row and a date rather
than another round.

**The open-source release.** Task 7.3.2 needs design rationale, not only a run guide. A
reader who cannot tell why a choice was made cannot evaluate it.

## How it gets maintained

**What belongs here.** A choice that constrains later work and isn't captured anywhere
else: a methodology call, a scope change, a process rule, a resolution of an open item.

**What doesn't.** Anything already recorded in a pull request description, a commit
message, or the amendment log in `docs/preregistration.md`. Duplication is how logs rot.

**How rows get added.** Anyone may append a row when they make a decision, but the log
does not depend on that happening. In practice it is refreshed once a week, as part of
preparing the weekly report: the week's Slack threads and meeting notes are read,
candidate rows are drafted, and each is confirmed, edited or rejected before it lands.

That confirmation step is the point. Drafting a row from a message someone already wrote
is transcription, not authorship — the decision was made by a person, in a conversation.
But judging whether something was a decision or merely a discussion is not transcription,
and that judgement stays with a human.

**IDs never change.** They are assigned in order of entry, not date. A decision found
late gets the next free number and is filed in date order, so the ID column will not always
read in sequence. That is deliberate — a row cited elsewhere must keep its identifier.

**Never delete or edit a row.** If a decision is superseded, add a new row and note which
ID it replaces. The history of what we thought is part of the record.

**Deduplication.** Some decisions are later codified — in a pre-registration amendment, a
merged pull request, a config file. The weekly pass therefore works from that week's merges
rather than re-reading the whole log: for each amendment and each merged documentation PR,
check whether an existing row is now fully captured elsewhere.

Full duplication is rarer than it looks. An amendment records what a rule now says; a row
records who chose it, when, and against which alternatives. Remove a row only when the
artefact carries all three — date, decider and rationale. Otherwise reword the row to hold
what the artefact does not.

---

| ID | Date | Decision | Decided by | Recorded in |
|---|---|---|---|---|
| D-001 | 2026-09-12 | Twice-weekly syncs, Saturday and Wednesday, 10:00 ET | Team | Kickoff call |
| D-002 | 2026-09-13 | Non-code artefacts stay on Google Drive; code and finalised artefacts go to Git | Heera | `#phase-1-data-engine` |
| D-003 | 2026-09-13 | Review protocol: reviews are the assignee's responsibility first; any review must be human-reasoned and defensible independently of an LLM; bar is criticality, not completeness | Heera | `#phase-1-data-engine` |
| D-004 | 2026-09-16 | Blueprint v5 LOCKED supersedes the pre-capstone proposal as the governing specification | Heera | Blueprint v5 |
| D-005 | 2026-09-19 | Plan A adopted — V1 scope only, phases run sequentially across nine build cycles | Team | Sync |
| D-006 | 2026-09-19 | PFOODINDEXM treated as a market price: use observations back to 1992 without vintage chasing, since a rebasing is not a restatement. Noted in dataset, code and report | Heera | `#phase-2-walk-fwd-infra` |
| D-007 | 2026-09-19 | Vintage handling is decided series by series against the 55-row config dictionary, not by a blanket rule | Heera | `#phase-2-walk-fwd-infra` |
| D-008 | 2026-09-20 | Phase 1 topics stay in `#phase-1-data-engine` so they remain trackable | Heera | `#phase-2-walk-fwd-infra` |
| D-009 | 2026-09-21 | Where the blueprint and the code disagree, the code moves to match the blueprint | Heera | `#phase-1-data-engine` |
| D-010 | 2026-09-22 | Vintage approach: use each series' earliest available vintage as a documented proxy for earlier origins (Option 4), under a five-part control process — two ex-ante classification steps, three ex-post lookback tests, with no feedback loop into selection or design | Heera | `#phase-1-data-engine` |
| D-011 | 2026-09-23 | A task is Done only when merged to `main` and confirmed by its owner — not when a PR is opened | Heera | `#phase-1-data-engine` |
| D-012 | 2026-09-24 | Pre-registration freeze procedure: `docs/preregistration.md` is frozen by hash and never edited; every change is a dated amendment with its own ledger entry | Bonnie | `docs/preregistration.FROZEN.md` |
| D-013 | 2026-09-24 | The vintage check documents all 55 candidates — Part C's 30, Part D's 21, and 4 target/surrogate channels — regardless of which arm or node range is eventually run | Heera | `#phase-1-data-engine` |
| D-014 | 2026-09-30 | GREEN is the Blueprint A-5 / Part C market-quoted class (consistent with D-006); 7.5 revision counts (DCOILWTICO 30, GASREGW 5, DHHNGSP 72, FEDFUNDS 2, GS10 0) are disclosed, not exclusion criteria; no class rule or computed value changes. | Heera | `1.1.4a executed during Phase 3 before 3.1.1` (STOP-4) |
| D-015 | 2026-09-30 | The 106 Invariant 9 shortfalls are exceptions, not a tolerance. Invariant 9 stays exact for every other (series, origin) pair. Each listed shortfall carries a data-evidence label. A shortfall means the series was behind at that origin because the data had not yet been published or recorded in the vintage archive. The labelled list was accepted at STOP-A6 on 2026-10-01, and STOP-A3 is closed. Regenerate the list if the node set or L_s values change. | Heera | draft core `frozen_series_config_v1.json`; accepted at STOP-A6 |
| D-016 | 2026-09-30 | D-04: the Arm 1 stationarity window is reference months 1990-01 through 1999-12, or the series' own start if later, as known at as-of 1999-12-31, with the D-01 vintage fallback. Pre-1990 history is not on disk (the snapshot starts at observation_start 1990-01-01). Blueprint A-6.2 / PR-5.1 ask for each series' history back to its observation start; meeting that would need a new ALFRED pull, so the shorter window is a disclosed limitation, not a new pull. | Heera | `1.1.4a executed during Phase 3 before 3.1.1` before the freeze run (STOP-C0) |
| D-017 | 2026-09-30 | D-06: publication lag uses the repo's month-end clock. Blueprint A-16(a) L_s is applied verbatim: the latest admissible reference month is the origin month minus L_s. This is conservative relative to PR-3.10. NFCI is not in the A-16(a) table; its L_s is 1. | Heera | `1.1.4a executed during Phase 3 before 3.1.1` before the freeze run (STOP-C0) |
| D-018 | 2026-09-30 | D-09: ADF is adfuller with regression="c", maxlag=12, autolag="AIC", reject at p < 0.05. KPSS is kpss with regression="c", nlags="auto", reject at p < 0.05. Levels only if ADF rejects and KPSS does not; every other combination is differenced. A Δlog-class series is tested on its log level; a rate or diffusion series is tested on its raw level. A KPSS InterpolationWarning is logged and is not a failure. | Heera | `1.1.4a executed during Phase 3 before 3.1.1` before the freeze run (STOP-C0) |
| D-019 | 2026-09-30 | D-10: a series with fewer than 60 monthly observations in the D-04 window is differenced by default and recorded as short_history_default. The known case is DHHNGSP, which starts in 1997-01 and therefore has 36 observations in that window. | Heera | `1.1.4a executed during Phase 3 before 3.1.1` before the freeze run (STOP-C0) |

## Design updates during execution superseding pre-registration and blueprint

Design updates made during execution that supersede a pre-registration or blueprint
rule. Numbered DU-n, separate from the D-n log above. IDs never change.

| ID | Date | Decision | Decided by | Recorded in |
|---|---|---|---|---|
| DU-001 | 2026-09-30 | For revision-prone series, when a fold or origin precedes the series' first ALFRED vintage FV_s, the series falls back to its oldest available vintage (`known_at == min known_at` for that series), restricted to reference months ≤ month(A) − L_s, with a logged note (`vintage_proxy=True`, `proxy_vintage=FV_s`); it is not masked. Market-price series (GREEN class) are handled identically but tagged GREEN. For A ≥ FV_s, the normal real-time slice applies (`known_at ≤ A`). Never use any vintage other than the oldest for A < FV_s. This is Build Plan v10.3's `acquire.macro` rule; it supersedes PR-4.3 and Blueprint A-5. PR-4.3 will be amended. | Heera | Build Plan v10.3; `Decision made in Phase 1 during 1.1.4 and 1.1.6 recorded during Phase 3 execution before 1.1.4a` |
