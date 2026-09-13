#!/usr/bin/env python
# coding: utf-8

# # Project Abacus — Unified macroeconomic and fiscal-revenue forecasting
# 
# ## WORKING RESEARCH NOTEBOOK — NOT THE FINAL CAPSTONE DELIVERABLE
# 
# **Team review copy — September 8, 2026.** The word `FINAL` in this file's name is a legacy build identifier, not an approval or completion status. This is a tested research implementation and starting point for the project's Data Module 1 and forecasting experiments. It is not the final submission, a production model, an exhaustive implementation of the predictor research, or evidence of forecast improvements.
# 
# **What is still missing from the data foundation:**
# 
# - A team-approved target, forecast-origin, source and sample contract, with a verified coverage/attrition table for every target and horizon. Requested dates and tickers are not guaranteed usable coverage.
# - Real-source qualification: manually checked original releases and SEC concepts/accessions, reliable earliest usable vintages, fiscal year-ago matches, retrieval provenance and source hashes. The earliest record supplied by an archive is not necessarily the first public announcement. Date-only releases use a conservative next-day UTC convention, not verified intraday publication times.
# - A complete selected predictor panel. The ranked research includes category demand, disposable income, expectations, rental signals and retailer operating variables that are not all integrated or empirically tested here. Card spending, visits, search and other proprietary/alternative data require confirmed access and historical timestamps; WRDS is not implemented.
# - Complete corporate histories: only directly disclosed quarterly USD facts are admitted. Missing Q4 facts or year-ago matches remain missing; annual/YTD values are not silently converted into quarters. No interpolation creates additional quarterly outcomes.
# - A new source-qualified real-data run, protected-holdout evaluation, robustness checks and final team review. Local synthetic tests establish software behavior only. Historical results from earlier notebook versions do not validate this repaired pipeline.
# 
# **How the team should use this notebook:** review the timing rules and candidate experiment design, agree on a small source-qualified pilot, then run controlled same-origin comparisons against the supported baselines. Treat reported associations and graph edges as predictive hypotheses, not causal effects. Do not quote synthetic or historical metrics as current project findings, choose hyperparameters by repeatedly optimizing the final test set, or describe all research candidates as implemented. The current scope is F (before-period forecasting), not within-period nowcasting; formal significance/IC are disabled and some horizons (including h=12 under the fixed validation window) can be unavailable.
# 
# **Read alongside:** `exogenous_predictors_COMBINED_verified_2026-09-07.md` for qualified evidence and priorities, and `notebook/COLAB_RUN_GUIDE.md` for the supported protocol and remaining acceptance gates. A PDF export is a static reading copy of this unexecuted delivery notebook, not a new model run. Final status requires the outstanding data qualification, real experiments and team signoff.
# 
# ---
# 
# This standalone notebook preserves the heterogeneous ST-GNN architecture while enforcing an explicit release-event protocol. Every feature row uses versions available at that forecast origin. Targets are first-disclosed year-over-year changes: fractional changes for positive macro levels and quarterly revenue; percentage-point changes for unemployment.
# 
# Delivery defaults to `QUICK_CHECK=False`. Set it to `True` for an offline synthetic run, including sparse quarterly revenue at multiple horizons. Synthetic execution verifies software behavior only; it supplies no real-data forecasting evidence.
# 
# The baseline panel includes last-disclosed value, the mean of the last `ANCHOR_K` disclosed outcomes, a strictly matched prior-year disclosed outcome, and fixed-penalty direct ridge regression. Monthly YoY CPI at lead 1 additionally supports fixed development SARIMA and information-matched XGBoost, with per-fold availability reported. Legacy tuned-tree and neural peers remain unsupported. Formal significance tests, hypothesis verdicts, corporate IC and claims of attention validation are disabled pending a separately justified statistical protocol.
# 
# Real execution requires FRED archive access and, for SEC revenue, a valid `SEC_USER_AGENT` contact. Source failures stop execution. WRDS is not implemented. Historical caches and reported runs predate this protocol and cannot validate it.

# ### Readable delivery and explicit roots
# 
# This notebook is the durable source. Its sibling `.py` is a genuine, unexecuted
# nbconvert 7.17.1 Python export. The local synchronizer is optional. After editing
# any payload or ordinary code, use the prior export to refresh derived identities,
# then run the pinned exporter and check the result:
# 
# ```sh
# python Abacus_Unified_STGNN_FINAL.py --abacus-refresh-identities /absolute/Abacus_Unified_STGNN_FINAL.ipynb --abacus-expected-sha256 EDITED_NOTEBOOK_SHA256
# python -m nbconvert --to script /absolute/Abacus_Unified_STGNN_FINAL.ipynb
# python Abacus_Unified_STGNN_FINAL.py --abacus-check-export
# python Abacus_Unified_STGNN_FINAL.py --abacus-materialize /absolute/new-or-equal-root
# python Abacus_Unified_STGNN_FINAL.py --abacus-self-test /absolute/new-or-equal-root
# ```
# 
# Use an isolated nbconvert configuration and stock templates. The checker uses
# the pinned genuine exporter and rejects differences. No helper installs packages,
# reads credentials, acquires data or fits models. CSV-first macro acquisition and
# the CSV quality gate are later integrations.
# 
# Materialization uses Python 3.12 stdlib alone. Verified package imports and the
# data-only self-test require provisioned NumPy 2.0.2, pandas 2.3.3 and Pydantic
# 2.13.5. Export/check require nbconvert 7.17.1 and nbformat 5.10.4. The existing P0
# Colab `torch_geometric` installation capability is retained; these delivery checks
# do not certify Colab dependency provisioning or a complete kernel/model run.
# 
# Before running the notebook's start cell, set `ABACUS_NOTEBOOK_PATH`,
# `ABACUS_CODE_ROOT`, `ABACUS_DATA_ROOT` and `ABACUS_OUTPUT_ROOT` to explicit,
# absolute resolved paths. The code root's parent must exist; recovery creates a
# new immutable root or verifies an identical one. Data and outputs stay separate.
# Script defaults use only the known script location. Equivalent notebook calls are
# `abacus_materialize`, `abacus_self_test`, `abacus_check_export`,
# `abacus_refresh_identities` and `abacus_start`. Restart the kernel after any source,
# resource or execution-identity change; equal reruns reuse the verified modules.
# 
# The next cells contain exactly 36 readable source/resource payloads. Research
# payloads are labeled excerpts, with config/excerpt commitments checked through the
# central validator. A clone cannot recompute undistributed original-file hashes,
# recover omitted research context or establish provider qualification. The legacy
# baseline implementation stays inline. Existing scientific defaults are retained.
# 

# In[ ]:


_ABACUS_FILES = {}


# In[ ]:


_ABACUS_FILES["config/alfred_series.json"] = """\
{
  "schema": "abacus-alfred-series-v1",
  "evidence_documents": {
    "combined": "research/exogenous_predictors_COMBINED_verified_2026-09-07.md",
    "companion": "research/predictor_curation_companion_2026-09-08.md"
  },
  "period_policies": {
    "calendar_month": {
      "cadence": "M",
      "observation_label": "month_start",
      "start": "calendar_month_start",
      "end": "calendar_month_end",
      "bounds": "inclusive_dates"
    },
    "month_end_sample": {
      "cadence": "M",
      "observation_label": "month_start",
      "start": "calendar_month_end",
      "end": "calendar_month_end",
      "bounds": "inclusive_dates"
    },
    "calendar_quarter": {
      "cadence": "Q",
      "observation_label": "quarter_start",
      "start": "calendar_quarter_start",
      "end": "calendar_quarter_end",
      "bounds": "inclusive_dates"
    },
    "observation_day": {
      "cadence": "D",
      "observation_label": "observation_day",
      "start": "observation_date",
      "end": "observation_date",
      "bounds": "inclusive_dates"
    },
    "week_ending_saturday": {
      "cadence": "W",
      "observation_label": "saturday",
      "start": "observation_date_minus_6_days",
      "end": "observation_date",
      "bounds": "inclusive_dates"
    },
    "week_ending_friday": {
      "cadence": "W",
      "observation_label": "friday",
      "start": "observation_date_minus_6_days",
      "end": "observation_date",
      "bounds": "inclusive_dates"
    },
    "monday_point": {
      "cadence": "W",
      "observation_label": "monday",
      "start": "observation_date",
      "end": "observation_date",
      "bounds": "inclusive_dates"
    }
  },
  "series": [
    {
      "id": "CPIAUCSL",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Consumer Price Index for All Urban Consumers: All Items in U.S. City Average",
      "role": "target_history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index 1982-1984=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/CPIAUCSL",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D01 "
        },
        {
          "document": "combined",
          "locator": "| CF0 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": null,
      "notes": "Headline CPI source and own-history input for the monthly development contract."
    },
    {
      "id": "UNRATE",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Unemployment Rate",
      "role": "activity",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Percent",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/UNRATE",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D11 "
        },
        {
          "document": "combined",
          "locator": "| CF4 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": null,
      "notes": "One activity/slack input from the companion's minimal macro proposal; no claim of superiority over INDPRO."
    },
    {
      "id": "DCOILWTICO",
      "provider": "ALFRED",
      "publisher": "U.S. Energy Information Administration",
      "title": "Crude Oil Prices: West Texas Intermediate (WTI) - Cushing, Oklahoma",
      "role": "energy",
      "native_cadence": "D",
      "provider_frequency": "Daily",
      "units": "Dollars per Barrel",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "signed_price",
      "transformation": "identity",
      "period_policy": "observation_day",
      "aggregation": {
        "mode": "mean",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 45,
      "source_url": "https://fred.stlouisfed.org/series/DCOILWTICO",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D04 "
        },
        {
          "document": "combined",
          "locator": "| CF1 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Cadence qualification only; lagged energy model use and the separate headline nowcast protocol remain unapproved.",
      "notes": "Daily mean probe using signed native prices; no unconditional logs."
    },
    {
      "id": "ICSA",
      "provider": "ALFRED",
      "publisher": "U.S. Employment and Training Administration",
      "title": "Initial Claims",
      "role": "activity",
      "native_cadence": "W",
      "provider_frequency": "Weekly, Ending Saturday",
      "units": "Number",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "period_flow",
      "transformation": "identity",
      "period_policy": "week_ending_saturday",
      "aggregation": {
        "mode": "sum",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "exclude",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 60,
      "source_url": "https://fred.stlouisfed.org/series/ICSA",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D12 "
        },
        {
          "document": "combined",
          "locator": "| RF2 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Cadence qualification only; an additional labor predictor is outside the one-activity model subset.",
      "notes": "Weekly sum probe: include only whole Sunday-Saturday weeks contained in a completed month; report partial coverage."
    },
    {
      "id": "GDPC1",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Economic Analysis",
      "title": "Real Gross Domestic Product",
      "role": "activity",
      "native_cadence": "Q",
      "provider_frequency": "Quarterly",
      "units": "Billions of Chained 2017 Dollars",
      "seasonal_adjustment": "Seasonally Adjusted Annual Rate",
      "value_kind": "annualized_flow",
      "transformation": "identity",
      "period_policy": "calendar_quarter",
      "aggregation": {
        "mode": "last_released",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 180,
      "source_url": "https://fred.stlouisfed.org/series/GDPC1",
      "evidence": [
        {
          "document": "companion",
          "locator": "| 50 | Real GDP"
        },
        {
          "document": "combined",
          "locator": "| CF4 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Cadence qualification only; broad quarterly activity overlaps the monthly activity input and is not a selected model feature.",
      "notes": "Quarterly last-released carry probe; preserve SAAR units and the original quarter."
    },
    {
      "id": "CPILFESL",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Consumer Price Index for All Urban Consumers: All Items Less Food and Energy in U.S. City Average",
      "role": "history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index 1982-1984=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/CPILFESL",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D01 "
        },
        {
          "document": "combined",
          "locator": "| CF0 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Secondary CPI history/target comparison is outside the minimal headline subset.",
      "notes": "Core CPI is internal history, not an exogenous predictor."
    },
    {
      "id": "CUSR0000SAH1",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Consumer Price Index for All Urban Consumers: Shelter in U.S. City Average",
      "role": "history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index 1982-1984=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/CUSR0000SAH1",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D02 "
        },
        {
          "document": "combined",
          "locator": "| CF0 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Lagged shelter-history expansion is deferred; same-month unreleased CPI components cannot be predictors.",
      "notes": "Shelter index component."
    },
    {
      "id": "CUSR0000SEHA",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Consumer Price Index for All Urban Consumers: Rent of Primary Residence in U.S. City Average",
      "role": "history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index 1982-1984=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/CUSR0000SEHA",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D02 "
        },
        {
          "document": "combined",
          "locator": "| CF0 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Lagged rent-history expansion is deferred; component overlap and publication eligibility need review.",
      "notes": "Rent of primary residence, distinct from asking/new-tenant rents."
    },
    {
      "id": "CPIAPPSL",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Consumer Price Index for All Urban Consumers: Apparel in U.S. City Average",
      "role": "history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index 1982-1984=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/CPIAPPSL",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D02 "
        },
        {
          "document": "combined",
          "locator": "| RF2 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Category-price controls are outside the minimal CPI model; retailer exposure belongs to later corporate work.",
      "notes": "Apparel CPI is not a promotion schedule."
    },
    {
      "id": "CUSR0000SAF11",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Consumer Price Index for All Urban Consumers: Food at Home in U.S. City Average",
      "role": "history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index 1982-1984=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/CUSR0000SAF11",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D02 "
        },
        {
          "document": "combined",
          "locator": "| RF2 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Category-price history/exposure comparison is outside the minimal CPI model.",
      "notes": "Food-at-home CPI is not firm revenue or an independently exogenous input."
    },
    {
      "id": "DCOILBRENTEU",
      "provider": "ALFRED",
      "publisher": "U.S. Energy Information Administration",
      "title": "Crude Oil Prices: Brent - Europe",
      "role": "energy",
      "native_cadence": "D",
      "provider_frequency": "Daily",
      "units": "Dollars per Barrel",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "price",
      "transformation": "identity",
      "period_policy": "observation_day",
      "aggregation": {
        "mode": "mean",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 45,
      "source_url": "https://fred.stlouisfed.org/series/DCOILBRENTEU",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D04 "
        },
        {
          "document": "combined",
          "locator": "| CF1 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Alternative to WTI; avoid redundant energy inputs before a separate target/horizon comparison.",
      "notes": "Brent retains its own identity and history; no splice to WTI."
    },
    {
      "id": "GASREGW",
      "provider": "ALFRED",
      "publisher": "U.S. Energy Information Administration",
      "title": "US Regular All Formulations Gas Price",
      "role": "energy",
      "native_cadence": "W",
      "provider_frequency": "Weekly, Ending Monday",
      "units": "Dollars per Gallon",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "price",
      "transformation": "identity",
      "period_policy": "monday_point",
      "aggregation": {
        "mode": "mean",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "point_date",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 60,
      "source_url": "https://fred.stlouisfed.org/series/GASREGW",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D05 "
        },
        {
          "document": "combined",
          "locator": "| CF1 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "The strongest rationale is headline nowcasting; model use and historical publication timing remain unresolved.",
      "notes": "Monday price observations use point dates, not invented seven-day totals."
    },
    {
      "id": "GASREGM",
      "provider": "ALFRED",
      "publisher": "U.S. Energy Information Administration",
      "title": "US Regular All Formulations Gas Price",
      "role": "energy",
      "native_cadence": "M",
      "provider_frequency": "Monthly, End of Period",
      "units": "Dollars per Gallon",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "price",
      "transformation": "identity",
      "period_policy": "month_end_sample",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/GASREGM",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D05 "
        },
        {
          "document": "combined",
          "locator": "| CF1 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "End-of-period monthly gasoline is a distinct definition; no silent replacement for a weekly-price average.",
      "notes": "Provider labels this monthly end-of-period; it is not a monthly mean."
    },
    {
      "id": "PAYEMS",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "All Employees, Total Nonfarm",
      "role": "activity",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Thousands of Persons",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "stock",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/PAYEMS",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D11 "
        },
        {
          "document": "combined",
          "locator": "| CF4 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Alternative labor specification deferred while UNRATE supplies the sole development activity input.",
      "notes": "Payroll employment levels have benchmark revisions."
    },
    {
      "id": "CES0500000003",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Average Hourly Earnings of All Employees, Total Private",
      "role": "cost",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Dollars per Hour",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "price",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/CES0500000003",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D11 "
        },
        {
          "document": "combined",
          "locator": "| CF5 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Wage comparison is component-specific and outside the minimal subset; composition and revisions need qualification.",
      "notes": "All-employee private hourly earnings; do not splice production-worker earnings."
    },
    {
      "id": "INDPRO",
      "provider": "ALFRED",
      "publisher": "Board of Governors of the Federal Reserve System (US)",
      "title": "Industrial Production: Total Index",
      "role": "activity",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index 2017=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/INDPRO",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D13 "
        },
        {
          "document": "combined",
          "locator": "| CF4 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Research-supported alternative to UNRATE; defer to keep the development activity block small.",
      "notes": "Production index is an alternative, not a rejected or proven inferior predictor."
    },
    {
      "id": "TCU",
      "provider": "ALFRED",
      "publisher": "Board of Governors of the Federal Reserve System (US)",
      "title": "Capacity Utilization: Total Index",
      "role": "activity",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Percent",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/TCU",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D13 "
        },
        {
          "document": "combined",
          "locator": "| CF4 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Capacity utilization is another activity alternative; incremental value and revisions remain untested.",
      "notes": "Capacity utilization is percent, not production-index units."
    },
    {
      "id": "HOUST",
      "provider": "ALFRED",
      "publisher": "U.S. Census Bureau; U.S. Department of Housing and Urban Development",
      "title": "New Privately-Owned Housing Units Started: Total Units",
      "role": "activity",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Thousands of Units",
      "seasonal_adjustment": "Seasonally Adjusted Annual Rate",
      "value_kind": "annualized_flow",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/HOUST",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D13 "
        },
        {
          "document": "combined",
          "locator": "| CF4 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Housing activity/exposure comparison is deferred beyond the minimal activity input.",
      "notes": "Annualized starts are not monthly counts."
    },
    {
      "id": "CFNAI",
      "provider": "ALFRED",
      "publisher": "Federal Reserve Bank of Chicago",
      "title": "Chicago Fed National Activity Index",
      "role": "activity",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "signed_index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/CFNAI",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D07 "
        },
        {
          "document": "combined",
          "locator": "| CF4 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Revised composite is an alternative to a larger activity block; overlap and real-time support remain unresolved.",
      "notes": "Signed index; no unconditional logs or percentage-change division."
    },
    {
      "id": "ECIWAG",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Employment Cost Index: Wages and Salaries: Private Industry Workers",
      "role": "cost",
      "native_cadence": "Q",
      "provider_frequency": "Quarterly",
      "units": "Index Dec 2005=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_quarter",
      "aggregation": {
        "mode": "last_released",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 180,
      "source_url": "https://fred.stlouisfed.org/series/ECIWAG",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D49 "
        },
        {
          "document": "combined",
          "locator": "| CF5 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Quarterly wage-cost comparison deferred; release timing, rebasing and target relevance need qualification.",
      "notes": "Private-industry wage index; carry only after disclosure."
    },
    {
      "id": "ULCNFB",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Nonfarm Business Sector: Unit Labor Costs for All Workers",
      "role": "cost",
      "native_cadence": "Q",
      "provider_frequency": "Quarterly",
      "units": "Index 2017=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_quarter",
      "aggregation": {
        "mode": "last_released",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 180,
      "source_url": "https://fred.stlouisfed.org/series/ULCNFB",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D49 "
        },
        {
          "document": "combined",
          "locator": "| CF5 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Quarterly unit-labor-cost comparison is outside the minimal model; revisions and component relevance remain open.",
      "notes": "Unit labor cost index, distinct from earnings and ECI."
    },
    {
      "id": "PPIFIS",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Producer Price Index by Commodity: Final Demand",
      "role": "cost",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index Nov 2009=100",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/PPIFIS",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D03 "
        },
        {
          "document": "combined",
          "locator": "| CF5 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Producer-price comparison deferred; PPI does not always precede CPI for the same month.",
      "notes": "Seasonally adjusted final demand."
    },
    {
      "id": "WPUFD49116",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Producer Price Index by Commodity: Final Demand: Final Demand Less Foods, Energy, and Trade Services",
      "role": "cost",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index Aug 2013=100",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/WPUFD49116",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D03 "
        },
        {
          "document": "combined",
          "locator": "| CF5 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Narrower producer-price comparison deferred until release order and specification are qualified.",
      "notes": "Final demand less foods, energy and trade services; not WPUFD49207 finished goods."
    },
    {
      "id": "IR",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Labor Statistics",
      "title": "Import Price Index (End Use): All Commodities",
      "role": "cost",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Index 2000=100",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/IR",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D16 "
        },
        {
          "document": "combined",
          "locator": "| CF5 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Import-price comparison deferred; exact release order and incremental information remain unqualified.",
      "notes": "All-commodity import prices; no substituted unverified subseries."
    },
    {
      "id": "DTWEXBGS",
      "provider": "ALFRED",
      "publisher": "Board of Governors of the Federal Reserve System (US)",
      "title": "Nominal Broad U.S. Dollar Index",
      "role": "cost",
      "native_cadence": "D",
      "provider_frequency": "Daily",
      "units": "Index Jan 2006=100",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "index",
      "transformation": "identity",
      "period_policy": "observation_day",
      "aggregation": {
        "mode": "mean",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 45,
      "source_url": "https://fred.stlouisfed.org/series/DTWEXBGS",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D16 "
        },
        {
          "document": "combined",
          "locator": "| CF5 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Dollar-cost comparison deferred; daily observations and H.10 dissemination dates differ.",
      "notes": "Broad trade-weighted dollar, not ICE DXY."
    },
    {
      "id": "NFCI",
      "provider": "ALFRED",
      "publisher": "Federal Reserve Bank of Chicago",
      "title": "Chicago Fed National Financial Conditions Index",
      "role": "financial",
      "native_cadence": "W",
      "provider_frequency": "Weekly, Ending Friday",
      "units": "Index",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "signed_index",
      "transformation": "identity",
      "period_policy": "week_ending_friday",
      "aggregation": {
        "mode": "last",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "end_date",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 60,
      "source_url": "https://fred.stlouisfed.org/series/NFCI",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D52 "
        },
        {
          "document": "combined",
          "locator": "| CF6 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Revised composite is a reserve; overlap and isolated CPI relevance are unproven.",
      "notes": "Weekly Friday index, not an additive flow."
    },
    {
      "id": "DFF",
      "provider": "ALFRED",
      "publisher": "Board of Governors of the Federal Reserve System (US)",
      "title": "Federal Funds Effective Rate",
      "role": "financial",
      "native_cadence": "D",
      "provider_frequency": "Daily, 7-Day",
      "units": "Percent",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "observation_day",
      "aggregation": {
        "mode": "mean",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 45,
      "source_url": "https://fred.stlouisfed.org/series/DFF",
      "evidence": [
        {
          "document": "companion",
          "locator": "- **B — policy rate:**"
        },
        {
          "document": "combined",
          "locator": "| CF6 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Policy-rate reserve; choose a distinct daily aggregation before any model use alongside FEDFUNDS.",
      "notes": "Daily, seven-day effective rate; source rates remain percent."
    },
    {
      "id": "FEDFUNDS",
      "provider": "ALFRED",
      "publisher": "Board of Governors of the Federal Reserve System (US)",
      "title": "Federal Funds Effective Rate",
      "role": "financial",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Percent",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/FEDFUNDS",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D14 "
        },
        {
          "document": "combined",
          "locator": "| CF6 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Monthly policy-rate reserve; do not include both this and a daily-rate aggregate by default.",
      "notes": "Provider monthly average of daily figures."
    },
    {
      "id": "T5YIE",
      "provider": "ALFRED",
      "publisher": "Federal Reserve Bank of St. Louis",
      "title": "5-Year Breakeven Inflation Rate",
      "role": "financial",
      "native_cadence": "D",
      "provider_frequency": "Daily",
      "units": "Percent",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "observation_day",
      "aggregation": {
        "mode": "mean",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 45,
      "source_url": "https://fred.stlouisfed.org/series/T5YIE",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D15 "
        },
        {
          "document": "combined",
          "locator": "| CF6 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Five-year horizon and risk/liquidity premia do not match near-term CPI; reserve only.",
      "notes": "Breakeven rate, not a one-year professional CPI forecast."
    },
    {
      "id": "T10YIE",
      "provider": "ALFRED",
      "publisher": "Federal Reserve Bank of St. Louis",
      "title": "10-Year Breakeven Inflation Rate",
      "role": "financial",
      "native_cadence": "D",
      "provider_frequency": "Daily",
      "units": "Percent",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "observation_day",
      "aggregation": {
        "mode": "mean",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 45,
      "source_url": "https://fred.stlouisfed.org/series/T10YIE",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D15 "
        },
        {
          "document": "combined",
          "locator": "| CF6 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Ten-year horizon and risk/liquidity premia differ from the development target; reserve only.",
      "notes": "Ten-year breakeven remains a distinct series."
    },
    {
      "id": "M2SL",
      "provider": "ALFRED",
      "publisher": "Board of Governors of the Federal Reserve System (US)",
      "title": "M2",
      "role": "financial",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Billions of Dollars",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "stock",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/M2SL",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D14 "
        },
        {
          "document": "combined",
          "locator": "| CF6 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Money-supply reserve; definitional breaks, revised history and incremental information remain unresolved.",
      "notes": "Money stock, not a monthly spending flow."
    },
    {
      "id": "MICH",
      "provider": "ALFRED",
      "publisher": "University of Michigan",
      "title": "University of Michigan: Inflation Expectation",
      "role": "expectations",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Percent",
      "seasonal_adjustment": "Not Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/MICH",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D17 "
        },
        {
          "document": "combined",
          "locator": "| CF2 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Next-12-month expectation differs from horizon 1; delayed FRED access, rights and archive completeness require qualification.",
      "notes": "Household median expected price change; latest value is withheld by source agreement."
    },
    {
      "id": "MEDCPIM158SFRBCLE",
      "provider": "ALFRED",
      "publisher": "Federal Reserve Bank of Cleveland",
      "title": "Median Consumer Price Index",
      "role": "history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Percent Change at Annual Rate",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/MEDCPIM158SFRBCLE",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D56 "
        },
        {
          "document": "combined",
          "locator": "| CF0 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Robust CPI history comparison is outside the minimal subset; annualized provider units require separate interpretation.",
      "notes": "Provider annualized monthly rate; retain identity instead of treating it as an index level."
    },
    {
      "id": "TRMMEANCPIM158SFRBCLE",
      "provider": "ALFRED",
      "publisher": "Federal Reserve Bank of Cleveland",
      "title": "16% Trimmed-Mean Consumer Price Index",
      "role": "history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Percent Change at Annual Rate",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/TRMMEANCPIM158SFRBCLE",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D56 "
        },
        {
          "document": "combined",
          "locator": "| CF0 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Trimmed CPI history comparison deferred; definition and provider rate units must remain distinct.",
      "notes": "Provider annualized monthly rate, not an exogenous input."
    },
    {
      "id": "STICKCPIM157SFRBATL",
      "provider": "ALFRED",
      "publisher": "Federal Reserve Bank of Atlanta",
      "title": "Sticky Price Consumer Price Index",
      "role": "history",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Percent Change",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "rate",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/STICKCPIM157SFRBATL",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D56 "
        },
        {
          "document": "combined",
          "locator": "| CF0 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Sticky-price history comparison deferred; exact change horizon and original release history require qualification.",
      "notes": "Provider percent-change series, not a price-index level or a raw CPI fraction."
    },
    {
      "id": "RSAFS",
      "provider": "ALFRED",
      "publisher": "U.S. Census Bureau",
      "title": "Advance Retail Sales: Retail Trade and Food Services",
      "role": "demand",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Millions of Dollars",
      "seasonal_adjustment": "Seasonally Adjusted",
      "value_kind": "period_flow",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/RSAFS",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D10 "
        },
        {
          "document": "combined",
          "locator": "| RF2 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Aggregate demand extension deferred; it is not a corporate revenue target or the chosen activity input.",
      "notes": "Monthly sales amount; no fiscal-company mapping is asserted."
    },
    {
      "id": "DSPIC96",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Economic Analysis",
      "title": "Real Disposable Personal Income",
      "role": "demand",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Billions of Chained 2017 Dollars",
      "seasonal_adjustment": "Seasonally Adjusted Annual Rate",
      "value_kind": "annualized_flow",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/DSPIC96",
      "evidence": [
        {
          "document": "combined",
          "locator": "| D09 "
        },
        {
          "document": "combined",
          "locator": "| RF2 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Demand/income extension deferred; revised income and overlap with other activity inputs require qualification.",
      "notes": "Real disposable income at an annual rate, not monthly dollar totals."
    },
    {
      "id": "PCEC96",
      "provider": "ALFRED",
      "publisher": "U.S. Bureau of Economic Analysis",
      "title": "Real Personal Consumption Expenditures",
      "role": "demand",
      "native_cadence": "M",
      "provider_frequency": "Monthly",
      "units": "Billions of Chained 2017 Dollars",
      "seasonal_adjustment": "Seasonally Adjusted Annual Rate",
      "value_kind": "annualized_flow",
      "transformation": "identity",
      "period_policy": "calendar_month",
      "aggregation": {
        "mode": "passthrough",
        "partial_month_policy": "completed_months_only",
        "cross_month_week": "not_applicable",
        "coverage": "observed_count_and_span_not_assumed_completeness"
      },
      "availability_convention": "alfred_realtime_start_next_day_utc",
      "staleness_threshold_days": 90,
      "source_url": "https://fred.stlouisfed.org/series/PCEC96",
      "evidence": [
        {
          "document": "companion",
          "locator": "- **A — PCE:**"
        },
        {
          "document": "combined",
          "locator": "| RF2 "
        }
      ],
      "metadata": {
        "status": "partial",
        "checked_on": "2026-09-12",
        "verified_fields": [
          "id",
          "title",
          "native_cadence",
          "units",
          "seasonal_adjustment"
        ],
        "pending_fields": [
          "economic_interval_semantics",
          "historical_publication_timing",
          "earliest_usable_vintage",
          "accessible_history_range",
          "source_rights_and_redistribution"
        ]
      },
      "qualification_status": "not_acquired",
      "model_deferral_reason": "Consumption extension deferred; it overlaps demand inputs and is not nominal company revenue.",
      "notes": "Real PCE at an annual rate, distinct from nominal PCE."
    }
  ]
}
\
"""


# In[ ]:


_ABACUS_FILES["config/macro_data_contract.json"] = """\
{
  "schema": "abacus-macro-data-contract-v1",
  "workflow": {
    "scope": "macro_only",
    "provider": "ALFRED",
    "revenue_source": "none",
    "corporate_targets": [],
    "wrds_enabled": false,
    "latest_vintage_fallback": false,
    "synthetic_fallback": false
  },
  "selection": {
    "model_v1": ["CPIAUCSL", "UNRATE"],
    "cadence_probes": ["DCOILWTICO", "ICSA", "GDPC1"],
    "purpose": "Development data integration and coverage; no predictor winner selection or fit authorization."
  },
  "monthly_grid": {
    "cadence": "M",
    "interval": "calendar_month_inclusive_dates",
    "partial_month_policy": "completed_months_only",
    "coverage": "observed_count_and_span_not_assumed_completeness"
  },
  "availability": {
    "convention": "alfred_realtime_start_next_day_utc",
    "date_only_precision": "day",
    "effective_known_at": "realtime_start + 1 calendar day at 00:00 UTC",
    "timestamp_representation": "UTC_timezone_naive",
    "features": "latest_eligible_version_per_interval_at_each_origin",
    "scoring_truth": "first_disclosed_in_supplied_archive",
    "filter_before_aggregation": true,
    "latest_value_order": "economic_period_end_then_period_start",
    "missing_or_withdrawn": "exclude_or_error_never_substitute_stale_version",
    "preserve_raw_fields": ["date", "realtime_start", "realtime_end"],
    "separate_clocks": ["economic_interval", "forecast_origin", "training_cutoff", "source_vintage", "retrieved_at"],
    "source_urls": [
      "https://fred.stlouisfed.org/docs/api/fred/realtime_period.html",
      "https://fred.stlouisfed.org/docs/api/fred/series_vintagedates.html"
    ]
  },
  "target_policy": {
    "source_series": "CPIAUCSL",
    "cadence": "M",
    "seasonal_adjustment": "inherit_source",
    "outputs": [
      {"id": "CPIAUCSL_level", "transformation": "identity", "lag_months": 0, "units": "Index 1982-1984=100", "formula": "level[t]"},
      {"id": "CPIAUCSL_mom_fraction", "transformation": "fractional_change", "lag_months": 1, "units": "fraction", "formula": "level[t] / level[t-k] - 1"},
      {"id": "CPIAUCSL_yoy_fraction", "transformation": "fractional_change", "lag_months": 12, "units": "fraction", "formula": "level[t] / level[t-k] - 1"}
    ],
    "denominator": "exact_calendar_month_no_fill",
    "missing_or_zero_denominator": "missing",
    "derived_availability": "max_operand_known_at",
    "target_fill": "none",
    "development_default": {
      "output_id": "CPIAUCSL_yoy_fraction",
      "legacy_target_key": "cpi",
      "task": "F",
      "horizon": 1,
      "horizon_unit": "monthly_origin_steps"
    },
    "final_primary_target_approved": false,
    "final_horizon_approved": false,
    "proposal_1Q_resolved": false,
    "training_enabled": false,
    "inference_enabled": false
  },
  "qualification": {
    "status": "not_acquired",
    "metadata_check_is_source_qualification": false,
    "required_gates": [
      "economic_interval_semantics",
      "historical_publication_timing",
      "observation_history_range",
      "earliest_usable_vintage",
      "accessible_history_range",
      "origin_coverage_and_eligible_labels",
      "original_and_revised_record_examples",
      "retrieval_timestamp_and_artifact_hashes",
      "source_rights_and_redistribution"
    ],
    "staleness": {
      "basis": "economic_period_end",
      "unit": "calendar_days",
      "threshold_status": "provisional_engineering",
      "action": "flag_only",
      "report_separately": ["economic_period_age", "release_age", "missingness", "aggregation_coverage"]
    }
  },
  "excluded_inputs": [
    {"name": "New corporate acquisition, five retailers, Other Corps and corporate filing/staleness extensions", "reason": "Deferred to V4; existing SEC, corporate demonstrations and model experiments retain their current behavior.", "evidence": {"document": "companion", "locator": "## 3. Proposed V1 qualification subset"}},
    {"name": "WRDS/Compustat", "reason": "Access unavailable and outside this ALFRED workflow; no client or credential requirement.", "evidence": {"document": "combined", "locator": "| D22 "}},
    {"name": "SPF CPI expectations", "reason": "Separate Philadelphia Fed download, no assumed ALFRED ID; exact forecast field/horizon and archived releases remain unresolved.", "evidence": {"document": "combined", "locator": "| D18 "}},
    {"name": "ZORI and BLS new-tenant rents", "reason": "Separate products with unresolved original vintages; backfilled observations do not establish historical availability.", "evidence": {"document": "combined", "locator": "| D24 "}},
    {"name": "NY Fed GSCPI", "reason": "Separate provider route; 1997 backfill predates its 2022 introduction and cannot certify a real-time history.", "evidence": {"document": "combined", "locator": "| D26 "}},
    {"name": "Merchant cards, scanner/POS, visits, search, satellite and text feeds", "reason": "Exact products, access, publication archives and target mappings remain unresolved; new corporate/alternative-data acquisition is outside the macro subset.", "evidence": {"document": "combined", "locator": "| RF4 "}},
    {"name": "IREXFDFDS, IRQCGDEF and ISRTC", "reason": "Exact identities remain unverified; related series do not validate these identifiers. They are not registry candidates.", "evidence": {"document": "companion", "locator": "Opens for `IRQCGDEF` and `ISRTC`"}},
    {"name": "FRED ISM and Wilshire feeds", "reason": "Removed feeds are excluded from the active source registry; hard orders and other market indexes are distinct hypotheses.", "evidence": {"document": "combined", "locator": "| D41 "}}
  ]
}
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_alfred.py"] = """\
\"\"\"Compatibility forwards to the canonical typed ALFRED client.

The notebook convention loads Colab userdata first, then the environment, only
when acquisition asks for a key. Pure functions and temporal rules are aliases;
the canonical package must be installed or supplied by the notebook bundle.
\"\"\"
from __future__ import annotations

import importlib
import os
import re
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Unpack

import pandas as pd

from abacus_core import alfred as _core
from abacus_core.alfred import (
    AlfredClient as AlfredClient,
    AcquisitionResult as AcquisitionResult,
    ResponseReceipt as ResponseReceipt,
    LegacyFetchKwargs, LegacyTransport,
    alfred_interval as alfred_interval,
    normalize_alfred_observations as normalize_alfred_observations,
    fred_get_json as fred_get_json,
)
from abacus_core.temporal import (
    EVENT_COLUMNS as EVENT_COLUMNS, validate_events as validate_events,
    events_asof as events_asof, first_disclosed as first_disclosed,
)
from abacus_core.types import SelectionPurpose

if TYPE_CHECKING:
    from abacus_core.cache import Snapshot, SnapshotExpectations, SnapshotStore
    from abacus_core.series import ResourceRoot, SeriesContract, SeriesDeclaration, SeriesRegistry

FRED_BASE_URL = _core.FRED_BASE_URL
FRED_REALTIME_START = _core.FRED_REALTIME_START
FRED_REALTIME_END = _core.FRED_REALTIME_END
FRED_OUTPUT_TYPE_ALL_VINTAGES = _core.FRED_OUTPUT_TYPE_ALL_VINTAGES
FRED_PAGE_LIMIT = _core.FRED_PAGE_LIMIT
FRED_TIMEOUT_SECONDS = _core.FRED_TIMEOUT_SECONDS
FRED_MAX_TIMEOUT_SECONDS = _core.FRED_MAX_TIMEOUT_SECONDS
FRED_RETRIES = _core.FRED_RETRIES
FRED_MAX_RETRIES = _core.FRED_MAX_RETRIES
RETRYABLE_HTTP_STATUSES = _core.RETRYABLE_HTTP_STATUSES
SUPPORTED_CADENCES = _core.SUPPORTED_CADENCES
OPEN_REALTIME_END = _core.OPEN_REALTIME_END


def _read_fred_key() -> str:
    \"\"\"Return FRED key from Colab userdata first, then os.environ.\"\"\"
    try:
        userdata = importlib.import_module("google.colab.userdata")
        lookup: object = getattr(userdata, "get")
        if callable(lookup):
            key: object = lookup("FRED_API_KEY")
            if key:
                return str(key)
    except Exception:
        pass
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not found (Colab Secrets or env var).")
    return str(key)


def acquire_csv_if_absent(
    store: SnapshotStore,
    expectations: SnapshotExpectations,
    *,
    client_factory: Callable[[], AlfredClient],
    source_code_sha256: str,
    snapshot_id: str | None = None,
) -> Snapshot:
    \"\"\"Explicitly acquire only after verified absence under an exclusive lease.

    The factory must remain inert until called here. Hits retain their historical
    provenance and detached data; invalid or missing pinned sources propagate
    without acquisition. Failed acquisition/publication retains writer state.
    \"\"\"
    from abacus_core.cache import Snapshot, SnapshotExpectations, SnapshotStore

    if not isinstance(store, SnapshotStore):
        raise TypeError("store must be a SnapshotStore")
    if not isinstance(expectations, SnapshotExpectations):
        raise TypeError("expectations must be SnapshotExpectations")
    if not callable(client_factory):
        raise TypeError("client_factory must be callable")
    if type(source_code_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", source_code_sha256) is None:
        raise ValueError("source_code_sha256 must be a full lowercase SHA256")

    purpose = expectations.request.purpose
    source = store.read(purpose, expectations=expectations, snapshot_id=snapshot_id)
    if isinstance(source, Snapshot):
        return source

    from abacus_core.cache_writer import SnapshotWriter

    with SnapshotWriter(store.root, limits=store.limits).lease(purpose) as lease:
        source = lease.prepare(expectations=expectations, snapshot_id=snapshot_id)
        if isinstance(source, Snapshot):
            return source
        client = client_factory()
        acquired = client.acquire_request(expectations.request, declarations=expectations.declarations)
        return lease.publish(acquired, expectations=expectations, source_code_sha256=source_code_sha256)


def build_macro_frame(series_ids: Iterable[str], start: str, end: str, as_of: object = None, *,
                      declarations: Iterable[Mapping[str, object]] | None = None,
                      transport: LegacyTransport | None = None,
                      timeout: float = FRED_TIMEOUT_SECONDS,
                      retries: int = FRED_RETRIES,
                      page_limit: int = FRED_PAGE_LIMIT) -> pd.DataFrame:
    \"\"\"Preserve the legacy frame API and notebook key-provider binding.\"\"\"
    return _core.build_macro_frame(
        series_ids, start, end, as_of, declarations=declarations, transport=transport,
        timeout=timeout, retries=retries, page_limit=page_limit, key_provider=_read_fred_key)


def load_series_config(project_root: ResourceRoot | None = None) -> tuple[SeriesRegistry, SeriesContract]:
    \"\"\"Preserve the legacy optional local resource root.\"\"\"
    from abacus_series import load_series_config as load
    return load(project_root)


def selected_series(registry: SeriesRegistry, contract: SeriesContract,
                    purpose: SelectionPurpose = "model_v1") -> list[SeriesDeclaration]:
    from abacus_series import selected_series as select
    return select(registry, contract, purpose)


def build_macro_frame_from_config(project_root: ResourceRoot, start: str, end: str,
                                  purpose: SelectionPurpose = "model_v1",
                                  **kwargs: Unpack[LegacyFetchKwargs]) -> pd.DataFrame:
    \"\"\"Fetch the central authority's typed selected declarations.\"\"\"
    registry, contract = _core._configuration_call(lambda: load_series_config(project_root))
    declarations = _core._configuration_call(lambda: selected_series(registry, contract, purpose))
    return build_macro_frame([row["id"] for row in declarations], start, end,
                             declarations=declarations, **kwargs)
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_alignment.py"] = """\
\"\"\"Compatibility imports for the canonical shared alignment rules.\"\"\"
from __future__ import annotations

from abacus_core.alignment import (
    ALIGNMENT_COLUMNS as ALIGNMENT_COLUMNS,
    AlignmentError as AlignmentError,
    AlignmentPolicy as AlignmentPolicy,
    align_monthly as align_monthly,
)

__all__ = ["AlignmentError", "AlignmentPolicy", "ALIGNMENT_COLUMNS", "align_monthly"]
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_diagnostics.py"] = """\
\"\"\"Notebook compatibility exports for the shared monthly diagnostics.\"\"\"
from abacus_core.diagnostics import (
    DiagnosticReport as DiagnosticReport,
    StationarityStatus as StationarityStatus,
    diagnose_monthly as diagnose_monthly,
)

__all__ = ["DiagnosticReport", "StationarityStatus", "diagnose_monthly"]
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_provenance.py"] = """\
\"\"\"Compatibility imports for the canonical, data-only provenance helpers.\"\"\"

from abacus_core.provenance import (
    canonical_hash as canonical_hash,
    capture_edges as capture_edges,
    capture_panel as capture_panel,
)

__all__ = ["canonical_hash", "capture_panel", "capture_edges"]
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_scaling.py"] = """\
\"\"\"Notebook compatibility exports for the shared channel scaler.\"\"\"
from __future__ import annotations

from abacus_core.scaling import (
    ChannelKind as ChannelKind,
    ChannelPolicy as ChannelPolicy,
    FeatureArray as FeatureArray,
    FittedScaler as FittedScaler,
    ScaledArray as ScaledArray,
    ScalerFitRecord as ScalerFitRecord,
    ScalingError as ScalingError,
    ScalingTreatment as ScalingTreatment,
    TrainingPositions as TrainingPositions,
    __all__ as __all__,
    fit_channel_scaler as fit_channel_scaler,
    fit_scaler as fit_scaler,
    inverse_transform_features as inverse_transform_features,
    transform_features as transform_features,
)
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_series.py"] = """\
\"\"\"Compatibility imports for the canonical ALFRED series declaration validator.

Only these legacy entry points discover the repository's default resource root.
\"\"\"
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from abacus_core.series import (
    ResourceRoot,
    SeriesConfigError as SeriesConfigError,
    SeriesContract,
    SeriesRegistry,
    canonical_config_digest as canonical_config_digest,
    load_series_config as _load_series_config,
    selected_series as selected_series,
    validate_series_config as _validate_series_config,
)

__all__ = [
    "SeriesConfigError", "canonical_config_digest", "validate_series_config",
    "load_series_config", "selected_series",
]


def validate_series_config(
    registry: object, contract: object, *, project_root: ResourceRoot | None = None,
    evidence_documents: Mapping[str, str] | None = None,
) -> None:
    \"\"\"Validate with the legacy local root, or explicit resources/evidence.\"\"\"
    if project_root is None and evidence_documents is None:
        project_root = Path(__file__).resolve().parents[1]
    _validate_series_config(registry, contract, project_root=project_root,
                            evidence_documents=evidence_documents)


def load_series_config(
    project_root: ResourceRoot | None = None, *,
    evidence_documents: Mapping[str, str] | None = None,
) -> tuple[SeriesRegistry, SeriesContract]:
    \"\"\"Load with the original optional project-root call shape.\"\"\"
    root = project_root if project_root is not None else Path(__file__).resolve().parents[1]
    return _load_series_config(root, evidence_documents=evidence_documents)


if __name__ == "__main__":
    registry, contract = load_series_config()
    print(json.dumps({"candidates": len(registry["series"]),
                      "model_v1": contract["selection"]["model_v1"],
                      "cadence_probes": contract["selection"]["cadence_probes"],
                      "sha256": canonical_config_digest(registry, contract)}, indent=2))
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_temporal.py"] = """\
\"\"\"Compatibility imports for the shared temporal rules in abacus_core.\"\"\"

from abacus_core.temporal import (
    TEMPORAL_SCHEMA as TEMPORAL_SCHEMA,
    EVENT_COLUMNS as EVENT_COLUMNS,
    LABEL_COLUMNS as LABEL_COLUMNS,
    validate_events as validate_events,
    events_asof as events_asof,
    first_disclosed as first_disclosed,
    history_asof as history_asof,
    fiscal_revenue_events as fiscal_revenue_events,
    revenue_targets as revenue_targets,
    shift_target as shift_target,
    available_labels as available_labels,
    typed_change as typed_change,
    validate_temporal_cache as validate_temporal_cache,
    monthly_targets as monthly_targets,
    target_from_history as target_from_history,
    disclosed_history as disclosed_history,
    target_aux as target_aux,
    fit_positions as fit_positions,
    forecast_ids as forecast_ids,
    fit_mase_history as fit_mase_history,
    causal_node_features as causal_node_features,
)

__all__ = [
    "TEMPORAL_SCHEMA",
    "EVENT_COLUMNS",
    "LABEL_COLUMNS",
    "validate_events",
    "events_asof",
    "first_disclosed",
    "history_asof",
    "fiscal_revenue_events",
    "revenue_targets",
    "shift_target",
    "available_labels",
    "typed_change",
    "validate_temporal_cache",
    "monthly_targets",
    "target_from_history",
    "disclosed_history",
    "target_aux",
    "fit_positions",
    "forecast_ids",
    "fit_mase_history",
    "causal_node_features",
]
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_timing.py"] = """\
\"\"\"Compatibility imports for the shared timing contract.\"\"\"
from __future__ import annotations

from abacus_core.timing import (
    DateLike as DateLike,
    FoldWindow as FoldWindow,
    RollingStatus as RollingStatus,
    RollingUnavailableError as RollingUnavailableError,
    TimingError as TimingError,
    TimingMode as TimingMode,
    TimingPolicy as TimingPolicy,
    build_monthly_folds as build_monthly_folds,
    eligible_label_positions as eligible_label_positions,
)

__all__ = [
    "TimingMode",
    "RollingStatus",
    "DateLike",
    "TimingError",
    "RollingUnavailableError",
    "TimingPolicy",
    "FoldWindow",
    "build_monthly_folds",
    "eligible_label_positions",
]
\
"""


# In[ ]:


_ABACUS_FILES["notebook/abacus_transformations.py"] = """\
\"\"\"Notebook compatibility exports for the shared monthly transformations.\"\"\"
from abacus_core.transformations import (
    CPIOutputs as CPIOutputs,
    DEFAULT_TRANSFORMATION_POLICY as DEFAULT_TRANSFORMATION_POLICY,
    OutputDefinition as OutputDefinition,
    SelectionMode as SelectionMode,
    TRANSFORMATION_COLUMNS as TRANSFORMATION_COLUMNS,
    TransformationError as TransformationError,
    TransformationPolicy as TransformationPolicy,
    TransformationRecord as TransformationRecord,
    cpi_outputs as cpi_outputs,
    transform_cpi as transform_cpi,
    transform_monthly as transform_monthly,
)

__all__ = [
    "CPIOutputs",
    "DEFAULT_TRANSFORMATION_POLICY",
    "OutputDefinition",
    "SelectionMode",
    "TRANSFORMATION_COLUMNS",
    "TransformationError",
    "TransformationPolicy",
    "TransformationRecord",
    "cpi_outputs",
    "transform_cpi",
    "transform_monthly",
]
\
"""


# In[ ]:


_ABACUS_FILES["pyproject.toml"] = """\
[build-system]
requires = ["setuptools==84.0.0"]
build-backend = "setuptools.build_meta"

[project]
name = "abacus-core"
version = "0.1.0"
description = "Shared data components for Abacus."
requires-python = ">=3.12"
dependencies = [
    "numpy==2.0.2",
    "pandas==2.3.3",
]

[project.optional-dependencies]
validation = ["pydantic==2.13.5"]

[tool.setuptools.packages.find]
where = ["src"]
include = ["abacus_core", "abacus_core.*"]
namespaces = false

[tool.setuptools.package-data]
abacus_core = ["py.typed"]

[tool.mypy]
python_version = "3.12"
files = ["src/abacus_core"]
strict = true
disallow_any_explicit = true
disallow_any_unimported = true
warn_unused_ignores = true
warn_unused_configs = true
show_error_codes = true
plugins = ["pydantic.mypy"]

[tool.pydantic-mypy]
init_typed = true
init_forbid_extra = true
warn_required_dynamic_aliases = true
\
"""


# In[ ]:


_ABACUS_FILES["requirements-ci.txt"] = """\
# Direct pins observed across local Python 3.9 dashboard / Python 3.12 notebook checks.
# This is NOT a full transitive lock; CI archives its actual resolved environment.
streamlit==1.50.0
plotly==6.9.0
numpy==2.0.2
pandas==2.3.3
torch==2.8.0
torch-geometric==2.6.1
scipy==1.13.1
statsmodels==0.14.6
networkx==3.2.1
requests==2.32.5
# Notebook regeneration dependency; not installed in the local Python 3.9 test env.
nbformat==5.10.4
xgboost==3.3.0
scikit-learn==1.6.1
\
"""


# In[ ]:


_ABACUS_FILES["requirements-typing.in"] = """\
# Development tools for CPython 3.12.8. Runtime pins remain in requirements-ci.txt.
# Preserve the existing lock while resolving jointly with runtime dependencies:
#   tool_constraints=$(mktemp /tmp/abacus-nbconvert-pins.XXXXXX)
#   cp requirements-typing.lock "$tool_constraints"
#   joint_lock=$(mktemp /tmp/abacus-nbconvert-joint.XXXXXX)
#   uv --no-config pip compile requirements-ci.txt requirements-typing.in -c "$tool_constraints" --default-index https://pypi.org/simple --universal --python-version 3.12.8 --only-binary :all: --no-header --no-annotate -o "$joint_lock"
#   uv --no-config pip compile requirements-typing.in -c "$joint_lock" -c "$tool_constraints" --default-index https://pypi.org/simple --universal --python-version 3.12.8 --only-binary :all: --no-header --no-annotate -o requirements-typing.lock
# Clear UV_* index/override settings before resolving; --no-config skips config files.
# For an existing environment, also constrain both resolutions to its installed
# versions and inspect a binary-only pip dry-run before installing new tools.
# Stop on conflicts; do not upgrade existing runtime, tool or transitive pins.
# Fresh environment: PIP_CONFIG_FILE=/dev/null python -m pip --isolated install --index-url https://pypi.org/simple --only-binary :all: -r requirements-ci.txt -r requirements-typing.lock
# Existing environments install only the reviewed additions after that dry-run.
# The tool lock does not select a Torch backend; deployment resolves its own runtime.
-c requirements-ci.txt

mypy==2.3.1
pydantic==2.13.5
pydantic-core==2.46.5
pandas-stubs==2.3.3.260113
types-requests==2.32.4.20260324
coverage==7.16.0
build==1.6.1
setuptools==84.0.0
pip==26.2.1
# Genuine notebook-to-Python export; nbformat is pinned in requirements-ci.txt.
# IPython magic/shell syntax transformation requires separately provisioned IPython.
nbconvert==7.17.1
\
"""


# In[ ]:


_ABACUS_FILES["requirements-typing.lock"] = """\
# Generated with uv 0.11.29 universal resolution for CPython 3.12.8.
# Tool dependencies are constrained by a joint runtime resolution and previous pins.
# Keep platform markers; install alongside requirements-ci.txt.
# Regeneration commands are in requirements-typing.in.
# This file does not lock the full runtime or select a Torch backend.
annotated-types==0.8.0
ast-serialize==0.11.1
attrs==26.1.0
beautifulsoup4==4.15.0
bleach==6.4.0
build==1.6.1
cffi==2.1.1 ; implementation_name == 'pypy'
colorama==0.4.6 ; os_name == 'nt'
coverage==7.16.0
defusedxml==0.7.1
fastjsonschema==2.22.2
jinja2==3.1.6
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
jupyter-client==8.10.0
jupyter-core==5.9.1
jupyterlab-pygments==0.3.0
librt==0.15.0 ; platform_python_implementation != 'PyPy'
markupsafe==3.0.3
mistune==3.3.4
mypy==2.3.1
mypy-extensions==1.1.0
nbclient==0.11.0
nbconvert==7.17.1
nbformat==5.10.4
numpy==2.0.2
packaging==25.0
pandas-stubs==2.3.3.260113
pandocfilters==1.5.1
pathspec==1.1.1
pip==26.2.1
platformdirs==4.11.8
pycparser==3.0 ; implementation_name == 'pypy'
pydantic==2.13.5
pydantic-core==2.46.5
pygments==2.21.0
pyproject-hooks==1.2.0
python-dateutil==2.9.0.post0
pyzmq==27.2.0
referencing==0.37.0
rpds-py==2026.6.3
setuptools==84.0.0
six==1.17.0
soupsieve==2.9.2
tinycss2==1.5.1
tornado==6.5.8
traitlets==5.16.1
types-pytz==2026.3.1.20260727
types-requests==2.32.4.20260324
typing-extensions==4.16.0
typing-inspection==0.4.4
urllib3==2.7.0
webencodings==0.6.1
\
"""


# In[ ]:


_ABACUS_FILES["resources/evidence/combined.excerpt.md"] = """\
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

\
"""


# In[ ]:


_ABACUS_FILES["resources/evidence/companion.excerpt.md"] = """\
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
\
"""


# In[ ]:


_ABACUS_FILES["resources/evidence/snapshot.json"] = """\
{
  "byte_offsets": "zero_based_half_open",
  "canonical_config_sha256": "6a360d041afab1561dcfd25e159ae856f2e1cab1a4df5c7e0ea8b1a1b196c87e",
  "config_files": [
    {
      "byte_length": 71603,
      "path": "config/alfred_series.json",
      "sha256": "fba3b57245545917162f07ed1090f262cc7cf39121c8cf2c650ac207a3d82663"
    },
    {
      "byte_length": 5626,
      "path": "config/macro_data_contract.json",
      "sha256": "dba329048d462ac2ceffd6129ce3be0ad2fbc17033bdffd14974f3869daaabc7"
    }
  ],
  "context_policy": "enclosing_prose_table_headers_and_named_caveats_v1",
  "documents": [
    {
      "excerpt": {
        "byte_length": 30732,
        "path": "resources/evidence/combined.excerpt.md",
        "sha256": "0868aedb4d5d3466ba79bdf802a56db2dbd20cc60a98b711c467c0fa45f6ee21"
      },
      "locators": {
        "| CF0 ": [
          34,
          82,
          94,
          95,
          96,
          97,
          98
        ],
        "| CF1 ": [
          35,
          72,
          73,
          86,
          88,
          89
        ],
        "| CF2 ": [
          36,
          68,
          69,
          76,
          86,
          87
        ],
        "| CF4 ": [
          37,
          71,
          72,
          73,
          78,
          90,
          91,
          93
        ],
        "| CF5 ": [
          38,
          68,
          69,
          70,
          74,
          76,
          80,
          91,
          92,
          94,
          95,
          98,
          99
        ],
        "| CF6 ": [
          39,
          71,
          74,
          75,
          77,
          78,
          79,
          80,
          81,
          87,
          88,
          93,
          96
        ],
        "| D01 ": [
          112
        ],
        "| D02 ": [
          113
        ],
        "| D03 ": [
          114
        ],
        "| D04 ": [
          115
        ],
        "| D05 ": [
          116
        ],
        "| D07 ": [
          117
        ],
        "| D09 ": [
          118
        ],
        "| D10 ": [
          119
        ],
        "| D11 ": [
          120
        ],
        "| D12 ": [
          121
        ],
        "| D13 ": [
          122
        ],
        "| D14 ": [
          123
        ],
        "| D15 ": [
          124
        ],
        "| D16 ": [
          125
        ],
        "| D17 ": [
          126
        ],
        "| D18 ": [
          127
        ],
        "| D22 ": [
          128
        ],
        "| D24 ": [
          129
        ],
        "| D26 ": [
          130
        ],
        "| D41 ": [
          131
        ],
        "| D49 ": [
          132
        ],
        "| D52 ": [
          133
        ],
        "| D56 ": [
          134
        ],
        "| RF2 ": [
          32,
          49,
          50,
          53,
          60,
          62,
          63,
          64
        ],
        "| RF4 ": [
          33,
          47,
          48,
          51,
          52,
          57,
          58,
          59,
          60,
          61
        ]
      },
      "name": "combined",
      "original": {
        "byte_length": 145669,
        "path": "research/exogenous_predictors_COMBINED_verified_2026-09-07.md",
        "sha256": "cdb046e73644ec8551d96c9f91802a1cc7b020c8f91ace55b74d23adca9d15f1"
      },
      "spans": [
        {
          "excerpt_byte_end": 330,
          "excerpt_byte_start": 255,
          "sha256": "a2c1c771536ff64f793c2cc286d124eb05664f9618a29708a54cc8c239d2b77f",
          "source_byte_end": 75,
          "source_byte_start": 0,
          "source_line": 1
        },
        {
          "excerpt_byte_end": 331,
          "excerpt_byte_start": 330,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 76,
          "source_byte_start": 75,
          "source_line": 2
        },
        {
          "excerpt_byte_end": 522,
          "excerpt_byte_start": 331,
          "sha256": "2d6f12ca0b6716a2ac19f9ca9685f5d17c485df42a4f03080fd7b8f56d74ef2d",
          "source_byte_end": 267,
          "source_byte_start": 76,
          "source_line": 3
        },
        {
          "excerpt_byte_end": 523,
          "excerpt_byte_start": 522,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 268,
          "source_byte_start": 267,
          "source_line": 4
        },
        {
          "excerpt_byte_end": 930,
          "excerpt_byte_start": 523,
          "sha256": "4c03adcdeb861cb40fbf2aac6f96c1d5b5f087dab06704f7539ebebc3f96eda0",
          "source_byte_end": 675,
          "source_byte_start": 268,
          "source_line": 5
        },
        {
          "excerpt_byte_end": 931,
          "excerpt_byte_start": 930,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 676,
          "source_byte_start": 675,
          "source_line": 6
        },
        {
          "excerpt_byte_end": 960,
          "excerpt_byte_start": 931,
          "sha256": "62e608a2af1da7c77420b761a2e995e83bac58f5cd88346ddcf884039ce7cd8e",
          "source_byte_end": 705,
          "source_byte_start": 676,
          "source_line": 7
        },
        {
          "excerpt_byte_end": 961,
          "excerpt_byte_start": 960,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 706,
          "source_byte_start": 705,
          "source_line": 8
        },
        {
          "excerpt_byte_end": 1526,
          "excerpt_byte_start": 961,
          "sha256": "2f7289b393613fddf1cf84eb1c5636cea024be1d83dfbc0eaee70016f845afee",
          "source_byte_end": 1271,
          "source_byte_start": 706,
          "source_line": 9
        },
        {
          "excerpt_byte_end": 1527,
          "excerpt_byte_start": 1526,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 1272,
          "source_byte_start": 1271,
          "source_line": 10
        },
        {
          "excerpt_byte_end": 2006,
          "excerpt_byte_start": 1527,
          "sha256": "9a23dcd684abfad03784bd57ee81c997d2846e11736d5c2ec750c71c8bb84eee",
          "source_byte_end": 1751,
          "source_byte_start": 1272,
          "source_line": 11
        },
        {
          "excerpt_byte_end": 2007,
          "excerpt_byte_start": 2006,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 1752,
          "source_byte_start": 1751,
          "source_line": 12
        },
        {
          "excerpt_byte_end": 2126,
          "excerpt_byte_start": 2007,
          "sha256": "33935761d87183c81d201a5523901e32baeaf208c8ce1c805bbe29b191832edf",
          "source_byte_end": 1871,
          "source_byte_start": 1752,
          "source_line": 13
        },
        {
          "excerpt_byte_end": 2127,
          "excerpt_byte_start": 2126,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 1872,
          "source_byte_start": 1871,
          "source_line": 14
        },
        {
          "excerpt_byte_end": 2162,
          "excerpt_byte_start": 2127,
          "sha256": "edf320ddd59143c00f690d7e904cd83d1728398137cd50d62f13471afcaaed35",
          "source_byte_end": 1907,
          "source_byte_start": 1872,
          "source_line": 15
        },
        {
          "excerpt_byte_end": 2163,
          "excerpt_byte_start": 2162,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 1908,
          "source_byte_start": 1907,
          "source_line": 16
        },
        {
          "excerpt_byte_end": 2626,
          "excerpt_byte_start": 2163,
          "sha256": "d3b8eccc3d598346d8c41c0660a21f5b8408c2e6d9c3d7fa6c833c59b75144c8",
          "source_byte_end": 2371,
          "source_byte_start": 1908,
          "source_line": 17
        },
        {
          "excerpt_byte_end": 2627,
          "excerpt_byte_start": 2626,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 2372,
          "source_byte_start": 2371,
          "source_line": 18
        },
        {
          "excerpt_byte_end": 3003,
          "excerpt_byte_start": 2627,
          "sha256": "89f3b604f78b8443521481e01173bbbaefe9684573fb9694f20655e28c3cae81",
          "source_byte_end": 2748,
          "source_byte_start": 2372,
          "source_line": 19
        },
        {
          "excerpt_byte_end": 3004,
          "excerpt_byte_start": 3003,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 2749,
          "source_byte_start": 2748,
          "source_line": 20
        },
        {
          "excerpt_byte_end": 3450,
          "excerpt_byte_start": 3004,
          "sha256": "efaa7a9009d53984c31cc73f15345fcb7c3e66c0be002db07ea56126c466ef61",
          "source_byte_end": 3195,
          "source_byte_start": 2749,
          "source_line": 21
        },
        {
          "excerpt_byte_end": 3451,
          "excerpt_byte_start": 3450,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 3196,
          "source_byte_start": 3195,
          "source_line": 22
        },
        {
          "excerpt_byte_end": 3959,
          "excerpt_byte_start": 3451,
          "sha256": "25401088401de20cf12ff48ea88f149f3be48af792ab28cf9aed78b032857c1e",
          "source_byte_end": 3704,
          "source_byte_start": 3196,
          "source_line": 23
        },
        {
          "excerpt_byte_end": 3960,
          "excerpt_byte_start": 3959,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 3705,
          "source_byte_start": 3704,
          "source_line": 24
        },
        {
          "excerpt_byte_end": 4065,
          "excerpt_byte_start": 4006,
          "sha256": "a57a80dfc36f73d8ee1c2e2f8e06b0baee1f92ca519244b8cbc45ab09a00e2e3",
          "source_byte_end": 32671,
          "source_byte_start": 32612,
          "source_line": 184
        },
        {
          "excerpt_byte_end": 4066,
          "excerpt_byte_start": 4065,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 32672,
          "source_byte_start": 32671,
          "source_line": 185
        },
        {
          "excerpt_byte_end": 4578,
          "excerpt_byte_start": 4066,
          "sha256": "698bc7182cdc87dcb84d29a28abc776992ba081a2f92ea0868cfc574c0519465",
          "source_byte_end": 33184,
          "source_byte_start": 32672,
          "source_line": 186
        },
        {
          "excerpt_byte_end": 4579,
          "excerpt_byte_start": 4578,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 33185,
          "source_byte_start": 33184,
          "source_line": 187
        },
        {
          "excerpt_byte_end": 5052,
          "excerpt_byte_start": 4579,
          "sha256": "21e3263c6b026c0817885596d5ce2eaf9a4c4439691137634131d6f46774fe56",
          "source_byte_end": 33658,
          "source_byte_start": 33185,
          "source_line": 188
        },
        {
          "excerpt_byte_end": 5053,
          "excerpt_byte_start": 5052,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 33659,
          "source_byte_start": 33658,
          "source_line": 189
        },
        {
          "excerpt_byte_end": 5140,
          "excerpt_byte_start": 5053,
          "sha256": "b3f5eb994da9c91709b9b8b98540b2758ff0d1833f9e49ace7ef6a3cfde3eafb",
          "source_byte_end": 33746,
          "source_byte_start": 33659,
          "source_line": 190
        },
        {
          "excerpt_byte_end": 5160,
          "excerpt_byte_start": 5140,
          "sha256": "a9e436d2babd638ade86791e162e7de5a6b1b3128c6ae9ed93504fbf3c53dc93",
          "source_byte_end": 33766,
          "source_byte_start": 33746,
          "source_line": 191
        },
        {
          "excerpt_byte_end": 5486,
          "excerpt_byte_start": 5206,
          "sha256": "2abec0dbda5378835ed560c03b75be99421a904d81d68379e470c1e1f01f20ea",
          "source_byte_end": 34570,
          "source_byte_start": 34290,
          "source_line": 194
        },
        {
          "excerpt_byte_end": 5930,
          "excerpt_byte_start": 5532,
          "sha256": "f064751fc5e815eb8af8a47b414f6969110383257ac627331ccae1af435f318f",
          "source_byte_end": 35307,
          "source_byte_start": 34909,
          "source_line": 196
        },
        {
          "excerpt_byte_end": 6336,
          "excerpt_byte_start": 5976,
          "sha256": "44fc93ae627ab7ace75fbafc6958cd19b1b5c0fa7f7a1e56a0fab96caa5c5142",
          "source_byte_end": 36734,
          "source_byte_start": 36374,
          "source_line": 200
        },
        {
          "excerpt_byte_end": 6586,
          "excerpt_byte_start": 6336,
          "sha256": "51eea486b3496297898e83b194d594ee7781c3b115d436469fc6913159a7e919",
          "source_byte_end": 36984,
          "source_byte_start": 36734,
          "source_line": 201
        },
        {
          "excerpt_byte_end": 6933,
          "excerpt_byte_start": 6586,
          "sha256": "3b334ed78bcec03a260f80d6a6250582c9f2d52429ee3543711a6d52e6f88d70",
          "source_byte_end": 37331,
          "source_byte_start": 36984,
          "source_line": 202
        },
        {
          "excerpt_byte_end": 7291,
          "excerpt_byte_start": 6979,
          "sha256": "c4658d43b554dc0956c499369ac429d11ededa0184575a9f49eb8b33a5a869c1",
          "source_byte_end": 37883,
          "source_byte_start": 37571,
          "source_line": 204
        },
        {
          "excerpt_byte_end": 7615,
          "excerpt_byte_start": 7291,
          "sha256": "7ceb91b9dc72b766614841ba314ef8e1f8c1b40e07f05cc87d56860960cd5c16",
          "source_byte_end": 38207,
          "source_byte_start": 37883,
          "source_line": 205
        },
        {
          "excerpt_byte_end": 7911,
          "excerpt_byte_start": 7615,
          "sha256": "86633170770a360a9fa32ede164d54ca99fe4752d4dcc78126371f889976f01a",
          "source_byte_end": 38503,
          "source_byte_start": 38207,
          "source_line": 206
        },
        {
          "excerpt_byte_end": 7958,
          "excerpt_byte_start": 7957,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 38844,
          "source_byte_start": 38843,
          "source_line": 208
        },
        {
          "excerpt_byte_end": 8005,
          "excerpt_byte_start": 7958,
          "sha256": "10d69f3bdb537ea3c78f0af3ea964b58798c69bdf8c68799944e7bb93b2a30c5",
          "source_byte_end": 38891,
          "source_byte_start": 38844,
          "source_line": 209
        },
        {
          "excerpt_byte_end": 8006,
          "excerpt_byte_start": 8005,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 38892,
          "source_byte_start": 38891,
          "source_line": 210
        },
        {
          "excerpt_byte_end": 8432,
          "excerpt_byte_start": 8006,
          "sha256": "344b542b6168543bea56cb91b26b6ee3fbe6d016727e4eafc895797784ea08b9",
          "source_byte_end": 39318,
          "source_byte_start": 38892,
          "source_line": 211
        },
        {
          "excerpt_byte_end": 8433,
          "excerpt_byte_start": 8432,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 39319,
          "source_byte_start": 39318,
          "source_line": 212
        },
        {
          "excerpt_byte_end": 8553,
          "excerpt_byte_start": 8433,
          "sha256": "b982d61ec0ef5b11e883767aa1e86c0a883d4104d7220d818c9117af2623b966",
          "source_byte_end": 39439,
          "source_byte_start": 39319,
          "source_line": 213
        },
        {
          "excerpt_byte_end": 8579,
          "excerpt_byte_start": 8553,
          "sha256": "e246b588984abccc6839146f115ed662307bfba56c0bb91c546a281636c81359",
          "source_byte_end": 39465,
          "source_byte_start": 39439,
          "source_line": 214
        },
        {
          "excerpt_byte_end": 8687,
          "excerpt_byte_start": 8579,
          "sha256": "8efe8f15b0d7f1c4e9cb6259977e56cbb6df81fc98b2bcd718359ff271e4d069",
          "source_byte_end": 39573,
          "source_byte_start": 39465,
          "source_line": 215
        },
        {
          "excerpt_byte_end": 8822,
          "excerpt_byte_start": 8687,
          "sha256": "578851c77c27e8140470d4565a9e471757c76f937c23447478e8b49efa23266e",
          "source_byte_end": 39708,
          "source_byte_start": 39573,
          "source_line": 216
        },
        {
          "excerpt_byte_end": 8912,
          "excerpt_byte_start": 8822,
          "sha256": "6e636464865226afb221fd80d70b14e88e6bdb544419ebf4942d8ad8a3dfda04",
          "source_byte_end": 39798,
          "source_byte_start": 39708,
          "source_line": 217
        },
        {
          "excerpt_byte_end": 9038,
          "excerpt_byte_start": 8958,
          "sha256": "0cd287b9474dd952ba9ccf718d89adae38d1c2530b346889f1a89dab32864586",
          "source_byte_end": 39993,
          "source_byte_start": 39913,
          "source_line": 219
        },
        {
          "excerpt_byte_end": 9175,
          "excerpt_byte_start": 9084,
          "sha256": "ae66550b74e10df7b5a6ef5891e8cc113bc3e338bac88d65da606947c2be20bd",
          "source_byte_end": 40198,
          "source_byte_start": 40107,
          "source_line": 221
        },
        {
          "excerpt_byte_end": 9252,
          "excerpt_byte_start": 9175,
          "sha256": "e77d637f9ed683280d76550fc53f48bff092e7ea8ca179b3e96487d7db42ba73",
          "source_byte_end": 40275,
          "source_byte_start": 40198,
          "source_line": 222
        },
        {
          "excerpt_byte_end": 9374,
          "excerpt_byte_start": 9298,
          "sha256": "d5cb5348a51d83a06eadf646da7b04c84f23a8ca01348c6f61e5c21a854b2e3d",
          "source_byte_end": 40603,
          "source_byte_start": 40527,
          "source_line": 226
        },
        {
          "excerpt_byte_end": 9421,
          "excerpt_byte_start": 9420,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 40845,
          "source_byte_start": 40844,
          "source_line": 230
        },
        {
          "excerpt_byte_end": 9533,
          "excerpt_byte_start": 9421,
          "sha256": "a8cc2538e14758707d4ea39fd845cc7dfb7bea298697864a69632455c0011331",
          "source_byte_end": 40957,
          "source_byte_start": 40845,
          "source_line": 231
        },
        {
          "excerpt_byte_end": 9559,
          "excerpt_byte_start": 9533,
          "sha256": "e246b588984abccc6839146f115ed662307bfba56c0bb91c546a281636c81359",
          "source_byte_end": 40983,
          "source_byte_start": 40957,
          "source_line": 232
        },
        {
          "excerpt_byte_end": 9730,
          "excerpt_byte_start": 9605,
          "sha256": "5d0b24a18cd85a034b7935827ac75cd63c96c59ef8c0686ebf66eec4c87efaf2",
          "source_byte_end": 41201,
          "source_byte_start": 41076,
          "source_line": 234
        },
        {
          "excerpt_byte_end": 9808,
          "excerpt_byte_start": 9730,
          "sha256": "52218e37a8f2d030245f8da7a38a889c158ebe070018a476394c6a1eb343c7d1",
          "source_byte_end": 41279,
          "source_byte_start": 41201,
          "source_line": 235
        },
        {
          "excerpt_byte_end": 9903,
          "excerpt_byte_start": 9808,
          "sha256": "b8680d9294b8b70e505d2c381d484e9f90baac1edc11130a3bbed7072b8dd25d",
          "source_byte_end": 41374,
          "source_byte_start": 41279,
          "source_line": 236
        },
        {
          "excerpt_byte_end": 9975,
          "excerpt_byte_start": 9903,
          "sha256": "e74c41307b2bf4e0ed10c4f7350f79aad7311508690d44f99acfaf6ba5d202b6",
          "source_byte_end": 41446,
          "source_byte_start": 41374,
          "source_line": 237
        },
        {
          "excerpt_byte_end": 10042,
          "excerpt_byte_start": 9975,
          "sha256": "6430951f6f80a9bc9173f4937c209a41cf7e97c6309a680a88275a6c44c4d3a0",
          "source_byte_end": 41513,
          "source_byte_start": 41446,
          "source_line": 238
        },
        {
          "excerpt_byte_end": 10174,
          "excerpt_byte_start": 10088,
          "sha256": "6bd5d831cc07247216069a1b6b3411b64586cdf0b8498a0f27a82f3350a9b98e",
          "source_byte_end": 41748,
          "source_byte_start": 41662,
          "source_line": 241
        },
        {
          "excerpt_byte_end": 10249,
          "excerpt_byte_start": 10174,
          "sha256": "c4f0c2bd3e6559f26a7f3063c63978448f5186349e561eb0e2637c57dbbb9cb2",
          "source_byte_end": 41823,
          "source_byte_start": 41748,
          "source_line": 242
        },
        {
          "excerpt_byte_end": 10307,
          "excerpt_byte_start": 10249,
          "sha256": "556ef8a0de631a46401a13b4182e47e8625112f6b8aa1bbfd3f6fff5626c4355",
          "source_byte_end": 41881,
          "source_byte_start": 41823,
          "source_line": 243
        },
        {
          "excerpt_byte_end": 10354,
          "excerpt_byte_start": 10353,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 42061,
          "source_byte_start": 42060,
          "source_line": 246
        },
        {
          "excerpt_byte_end": 10466,
          "excerpt_byte_start": 10354,
          "sha256": "8646b5c1622551a9334e82a1c8b782e296df9fd632950446b3ee3b24e81535c6",
          "source_byte_end": 42173,
          "source_byte_start": 42061,
          "source_line": 247
        },
        {
          "excerpt_byte_end": 10492,
          "excerpt_byte_start": 10466,
          "sha256": "e246b588984abccc6839146f115ed662307bfba56c0bb91c546a281636c81359",
          "source_byte_end": 42199,
          "source_byte_start": 42173,
          "source_line": 248
        },
        {
          "excerpt_byte_end": 10619,
          "excerpt_byte_start": 10492,
          "sha256": "da84e581614ec0f2eec8a4ef4a31e6952408ce295d1706013d9f0208c43f2ab2",
          "source_byte_end": 42326,
          "source_byte_start": 42199,
          "source_line": 249
        },
        {
          "excerpt_byte_end": 10687,
          "excerpt_byte_start": 10619,
          "sha256": "575dc13f57cb129e51009cf6a87894065ddc46fdb5855cde880e5b06d60c3fe1",
          "source_byte_end": 42394,
          "source_byte_start": 42326,
          "source_line": 250
        },
        {
          "excerpt_byte_end": 10771,
          "excerpt_byte_start": 10687,
          "sha256": "302bad51985a3c0dfe35f258c697b4f0ffbed6c59ff097c4abf3c4af3e30aa87",
          "source_byte_end": 42478,
          "source_byte_start": 42394,
          "source_line": 251
        },
        {
          "excerpt_byte_end": 10836,
          "excerpt_byte_start": 10771,
          "sha256": "b1e7e43f5890ac675b947d240fe60f051de3266fd281b364b113342f0b5c548b",
          "source_byte_end": 42543,
          "source_byte_start": 42478,
          "source_line": 252
        },
        {
          "excerpt_byte_end": 10930,
          "excerpt_byte_start": 10836,
          "sha256": "ad716cfd02271ced88b132850f60e82932d4e309a3d88ed134a76f555416b100",
          "source_byte_end": 42637,
          "source_byte_start": 42543,
          "source_line": 253
        },
        {
          "excerpt_byte_end": 11022,
          "excerpt_byte_start": 10930,
          "sha256": "3cc94b09c96d32e94001c56d617469f8dd3ff3bda0c5e4e103e573b17a806d72",
          "source_byte_end": 42729,
          "source_byte_start": 42637,
          "source_line": 254
        },
        {
          "excerpt_byte_end": 11099,
          "excerpt_byte_start": 11022,
          "sha256": "b5761dea8c1283dd008cdcc87f8eb5b24fa74724f9c9a56104135e6df28b7099",
          "source_byte_end": 42806,
          "source_byte_start": 42729,
          "source_line": 255
        },
        {
          "excerpt_byte_end": 11193,
          "excerpt_byte_start": 11099,
          "sha256": "9cd214870cfe8fdeeacee4f4c11a95da72bf5fdbc99995ee4ece5848d0fa1e26",
          "source_byte_end": 42900,
          "source_byte_start": 42806,
          "source_line": 256
        },
        {
          "excerpt_byte_end": 11268,
          "excerpt_byte_start": 11193,
          "sha256": "42f7bf0d15dd7b32fd10618861680cd69a8bc2f1929d953881f0a15d4731bf47",
          "source_byte_end": 42975,
          "source_byte_start": 42900,
          "source_line": 257
        },
        {
          "excerpt_byte_end": 11328,
          "excerpt_byte_start": 11268,
          "sha256": "661ca05d6a1f4fc2c66054828e0db7948b6dece81abe60568e8798182094324d",
          "source_byte_end": 43035,
          "source_byte_start": 42975,
          "source_line": 258
        },
        {
          "excerpt_byte_end": 11390,
          "excerpt_byte_start": 11328,
          "sha256": "49a1a4da401121a0cc06202c281a262571ee480aa10ebcaa2fb3c1adeb5d52fe",
          "source_byte_end": 43097,
          "source_byte_start": 43035,
          "source_line": 259
        },
        {
          "excerpt_byte_end": 11466,
          "excerpt_byte_start": 11390,
          "sha256": "8ba22ae29ea45a6b63f22808256fe002223fd00ed4098f62ee799387ac62f71b",
          "source_byte_end": 43173,
          "source_byte_start": 43097,
          "source_line": 260
        },
        {
          "excerpt_byte_end": 11525,
          "excerpt_byte_start": 11466,
          "sha256": "d5046b88113fbe98254252525d144104e0e0f4bb8474113347b405d50d06d42a",
          "source_byte_end": 43232,
          "source_byte_start": 43173,
          "source_line": 261
        },
        {
          "excerpt_byte_end": 11599,
          "excerpt_byte_start": 11525,
          "sha256": "ea491fb0d9e40aa1af9df9423ead81dc5d26fbdcacdefa63e6fa4758847ee0b9",
          "source_byte_end": 43306,
          "source_byte_start": 43232,
          "source_line": 262
        },
        {
          "excerpt_byte_end": 11687,
          "excerpt_byte_start": 11599,
          "sha256": "7857844a5fce093710664a2bb295d148c20643ec4ced45c55ac37ad7dabbd6c2",
          "source_byte_end": 43394,
          "source_byte_start": 43306,
          "source_line": 263
        },
        {
          "excerpt_byte_end": 11688,
          "excerpt_byte_start": 11687,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 43395,
          "source_byte_start": 43394,
          "source_line": 264
        },
        {
          "excerpt_byte_end": 11808,
          "excerpt_byte_start": 11688,
          "sha256": "ca2130495fc81fa3b84f1f8df2935176d3610d59e9fa48324b1fb0ea8550de1a",
          "source_byte_end": 43515,
          "source_byte_start": 43395,
          "source_line": 265
        },
        {
          "excerpt_byte_end": 11834,
          "excerpt_byte_start": 11808,
          "sha256": "e246b588984abccc6839146f115ed662307bfba56c0bb91c546a281636c81359",
          "source_byte_end": 43541,
          "source_byte_start": 43515,
          "source_line": 266
        },
        {
          "excerpt_byte_end": 11910,
          "excerpt_byte_start": 11834,
          "sha256": "04934e55f10fba54ad00f3536d9017348ff2c056c52547a058f5f37d8b1f744b",
          "source_byte_end": 43617,
          "source_byte_start": 43541,
          "source_line": 267
        },
        {
          "excerpt_byte_end": 11997,
          "excerpt_byte_start": 11910,
          "sha256": "cfc6eff2b3f36c9cfa1e69f2203564a347fcb8c50eb12953caca3281dfff54be",
          "source_byte_end": 43704,
          "source_byte_start": 43617,
          "source_line": 268
        },
        {
          "excerpt_byte_end": 12055,
          "excerpt_byte_start": 11997,
          "sha256": "3d211401a8aba4de528a43624087cc2c8dbff54efa4399655e051eeb22cb3651",
          "source_byte_end": 43762,
          "source_byte_start": 43704,
          "source_line": 269
        },
        {
          "excerpt_byte_end": 12134,
          "excerpt_byte_start": 12055,
          "sha256": "cb336cecb202794ca441e1ba21cceef711b3cc096bd9bbffdfac219dce3367fd",
          "source_byte_end": 43841,
          "source_byte_start": 43762,
          "source_line": 270
        },
        {
          "excerpt_byte_end": 12221,
          "excerpt_byte_start": 12134,
          "sha256": "40632ba5cfe1895336b5040954b1ebacb91989813a91a62214f3bf790872bb73",
          "source_byte_end": 43928,
          "source_byte_start": 43841,
          "source_line": 271
        },
        {
          "excerpt_byte_end": 12292,
          "excerpt_byte_start": 12221,
          "sha256": "a057d413e8b5f825be438af1ee81cc06f2eb357b82053ddd9d5a82adde1ba3e2",
          "source_byte_end": 43999,
          "source_byte_start": 43928,
          "source_line": 272
        },
        {
          "excerpt_byte_end": 12396,
          "excerpt_byte_start": 12292,
          "sha256": "e0fc86e3270d60ba1945e8fda6b9d6bec9769fad954f80df614d6cb813988730",
          "source_byte_end": 44103,
          "source_byte_start": 43999,
          "source_line": 273
        },
        {
          "excerpt_byte_end": 12493,
          "excerpt_byte_start": 12396,
          "sha256": "668c322435a6766f63281ce6cc3af6cad46cc86dd1660242de3aabfdedebad7f",
          "source_byte_end": 44200,
          "source_byte_start": 44103,
          "source_line": 274
        },
        {
          "excerpt_byte_end": 12577,
          "excerpt_byte_start": 12493,
          "sha256": "19a253198faf1c03f3b47daa9095630bd95f3501252e0877b977e8ffdf147ef9",
          "source_byte_end": 44284,
          "source_byte_start": 44200,
          "source_line": 275
        },
        {
          "excerpt_byte_end": 12656,
          "excerpt_byte_start": 12577,
          "sha256": "5bd39d9291b0a3001c345edad4629a8d55ad416beb8d2776cfc529633770872d",
          "source_byte_end": 44363,
          "source_byte_start": 44284,
          "source_line": 276
        },
        {
          "excerpt_byte_end": 12733,
          "excerpt_byte_start": 12656,
          "sha256": "7af85a11a817f9c28f467c4c85a155914c38d87966c104cf128a07ae59f541d6",
          "source_byte_end": 44440,
          "source_byte_start": 44363,
          "source_line": 277
        },
        {
          "excerpt_byte_end": 12817,
          "excerpt_byte_start": 12733,
          "sha256": "43bc374aaf5944f7c92b36a58cd1d8278c7cb83dd2ee95ac577823a8a52cd257",
          "source_byte_end": 44524,
          "source_byte_start": 44440,
          "source_line": 278
        },
        {
          "excerpt_byte_end": 12902,
          "excerpt_byte_start": 12817,
          "sha256": "d039c008fc3268f04b7ec57a02bde46d962cf146e432253eb002b271b466b736",
          "source_byte_end": 44609,
          "source_byte_start": 44524,
          "source_line": 279
        },
        {
          "excerpt_byte_end": 12989,
          "excerpt_byte_start": 12902,
          "sha256": "b2ae06a6ceee09da6c0ce04a2a8995cb07a153800dd4b93fd2786776e3b36fe8",
          "source_byte_end": 44696,
          "source_byte_start": 44609,
          "source_line": 280
        },
        {
          "excerpt_byte_end": 12990,
          "excerpt_byte_start": 12989,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 44697,
          "source_byte_start": 44696,
          "source_line": 281
        },
        {
          "excerpt_byte_end": 13041,
          "excerpt_byte_start": 12990,
          "sha256": "d252ea5cc27cf0f37caffe1ae84589d222d8afddc740d4b9bd80a3b9354c3dcd",
          "source_byte_end": 44748,
          "source_byte_start": 44697,
          "source_line": 282
        },
        {
          "excerpt_byte_end": 13042,
          "excerpt_byte_start": 13041,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 44749,
          "source_byte_start": 44748,
          "source_line": 283
        },
        {
          "excerpt_byte_end": 13774,
          "excerpt_byte_start": 13042,
          "sha256": "0fd267b5dfbeaa0de6c1856786270d59796964d9a52771f5aad2cf48dbfb70ee",
          "source_byte_end": 45481,
          "source_byte_start": 44749,
          "source_line": 284
        },
        {
          "excerpt_byte_end": 13775,
          "excerpt_byte_start": 13774,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 45482,
          "source_byte_start": 45481,
          "source_line": 285
        },
        {
          "excerpt_byte_end": 13776,
          "excerpt_byte_start": 13775,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 45483,
          "source_byte_start": 45482,
          "source_line": 286
        },
        {
          "excerpt_byte_end": 13885,
          "excerpt_byte_start": 13822,
          "sha256": "4beda55b25841f9d68481afb59a62b01cb1da66ce27e19456c9d5e1081f295fd",
          "source_byte_end": 106956,
          "source_byte_start": 106893,
          "source_line": 442
        },
        {
          "excerpt_byte_end": 13886,
          "excerpt_byte_start": 13885,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 106957,
          "source_byte_start": 106956,
          "source_line": 443
        },
        {
          "excerpt_byte_end": 14406,
          "excerpt_byte_start": 13886,
          "sha256": "7da5f4138fda05ba1ffbd25fc3936e81cf6d8798f8611d1ffe192804df81bf94",
          "source_byte_end": 107477,
          "source_byte_start": 106957,
          "source_line": 444
        },
        {
          "excerpt_byte_end": 14407,
          "excerpt_byte_start": 14406,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 107478,
          "source_byte_start": 107477,
          "source_line": 445
        },
        {
          "excerpt_byte_end": 14510,
          "excerpt_byte_start": 14407,
          "sha256": "24a4a0c482d49eefa3ebbef5d05b83a936ad1515f83927ef113132abd4fb2593",
          "source_byte_end": 107581,
          "source_byte_start": 107478,
          "source_line": 446
        },
        {
          "excerpt_byte_end": 14530,
          "excerpt_byte_start": 14510,
          "sha256": "a9e436d2babd638ade86791e162e7de5a6b1b3128c6ae9ed93504fbf3c53dc93",
          "source_byte_end": 107601,
          "source_byte_start": 107581,
          "source_line": 447
        },
        {
          "excerpt_byte_end": 14855,
          "excerpt_byte_start": 14530,
          "sha256": "35e74c0dc561e06cb0404264f3c68cadd6243d52c723db7d106ae76cd38b9cf8",
          "source_byte_end": 107926,
          "source_byte_start": 107601,
          "source_line": 448
        },
        {
          "excerpt_byte_end": 15520,
          "excerpt_byte_start": 14855,
          "sha256": "04e326c6264d912d6c7992f9093e9c4a1e6f24c776eb231d8b32ee3efdd86b10",
          "source_byte_end": 108591,
          "source_byte_start": 107926,
          "source_line": 449
        },
        {
          "excerpt_byte_end": 16188,
          "excerpt_byte_start": 15520,
          "sha256": "1a181c2911cc38b667466632337c9e347358a1c7cb37361231255d110cbeae0b",
          "source_byte_end": 109259,
          "source_byte_start": 108591,
          "source_line": 450
        },
        {
          "excerpt_byte_end": 16719,
          "excerpt_byte_start": 16188,
          "sha256": "f5582f54016b3bca798a206dd8242701d1f4930bff20cd9f99b471c215b98e4c",
          "source_byte_end": 109790,
          "source_byte_start": 109259,
          "source_line": 451
        },
        {
          "excerpt_byte_end": 17058,
          "excerpt_byte_start": 16719,
          "sha256": "72f109b7123a616be90bf171e88a9313b37807fcb7281741578dee39fbf78bc0",
          "source_byte_end": 110129,
          "source_byte_start": 109790,
          "source_line": 452
        },
        {
          "excerpt_byte_end": 17341,
          "excerpt_byte_start": 17104,
          "sha256": "8a068bc2afb78ec5522cf6f3a5f6b28ddff6fa532b36790dab3200865202617a",
          "source_byte_end": 110860,
          "source_byte_start": 110623,
          "source_line": 454
        },
        {
          "excerpt_byte_end": 17872,
          "excerpt_byte_start": 17387,
          "sha256": "c8ab5b62b8ae40f2384af2fb6b6701867be6357d6289585c4b55d1bf1824e0c8",
          "source_byte_end": 111875,
          "source_byte_start": 111390,
          "source_line": 456
        },
        {
          "excerpt_byte_end": 18464,
          "excerpt_byte_start": 17872,
          "sha256": "92096607f38e7c5027e5fa5491b40b614f8f930ca18ba6eb9df50ed1ed440a6b",
          "source_byte_end": 112467,
          "source_byte_start": 111875,
          "source_line": 457
        },
        {
          "excerpt_byte_end": 19025,
          "excerpt_byte_start": 18464,
          "sha256": "3bc135ad6cfc23f5b084cdf99316691678ec371a18a08949c598d96aa399b94b",
          "source_byte_end": 113028,
          "source_byte_start": 112467,
          "source_line": 458
        },
        {
          "excerpt_byte_end": 19337,
          "excerpt_byte_start": 19025,
          "sha256": "5d8923de6971e35dcc66599b395786dfcfb8e64fc9817b6f3bd52daf9c8d1f8d",
          "source_byte_end": 113340,
          "source_byte_start": 113028,
          "source_line": 459
        },
        {
          "excerpt_byte_end": 19834,
          "excerpt_byte_start": 19337,
          "sha256": "b8bef03254ffc870bff1f5e8b18897812228d93826a6c77d6a67978f0103b760",
          "source_byte_end": 113837,
          "source_byte_start": 113340,
          "source_line": 460
        },
        {
          "excerpt_byte_end": 20512,
          "excerpt_byte_start": 19834,
          "sha256": "77ccbbab2db069c5e3fc59770b5442688744ef67a06cfbd6b273e69d0c3bfb96",
          "source_byte_end": 114515,
          "source_byte_start": 113837,
          "source_line": 461
        },
        {
          "excerpt_byte_end": 21091,
          "excerpt_byte_start": 20512,
          "sha256": "3e98761e259b36c14fba1a85235c05b7a5283b7f6af3cf970784fc60fac69617",
          "source_byte_end": 115094,
          "source_byte_start": 114515,
          "source_line": 462
        },
        {
          "excerpt_byte_end": 21483,
          "excerpt_byte_start": 21091,
          "sha256": "2084fdd4d90dbb9bd3e178cca9c096f5e3281b8787e86f012bf6c08253e3cd08",
          "source_byte_end": 115486,
          "source_byte_start": 115094,
          "source_line": 463
        },
        {
          "excerpt_byte_end": 22103,
          "excerpt_byte_start": 21483,
          "sha256": "c751451055e3311ce55dd2656ab87cd7968be877d31e917cc72d6c4f95fea30b",
          "source_byte_end": 116106,
          "source_byte_start": 115486,
          "source_line": 464
        },
        {
          "excerpt_byte_end": 22504,
          "excerpt_byte_start": 22103,
          "sha256": "04bb4f3c8f108c311b8298e758aaa1445e5faf8a8f533e01088612aaaac507fe",
          "source_byte_end": 116507,
          "source_byte_start": 116106,
          "source_line": 465
        },
        {
          "excerpt_byte_end": 23065,
          "excerpt_byte_start": 22550,
          "sha256": "22e739c34c16433939346e428060d32a9feb28c48a8e96eb77c47ad02ed4c239",
          "source_byte_end": 118230,
          "source_byte_start": 117715,
          "source_line": 469
        },
        {
          "excerpt_byte_end": 23520,
          "excerpt_byte_start": 23111,
          "sha256": "60f940d64dd227a17e7e51108734b3e2bc1cf8fbb2f917ea4e8ae1aa619165bf",
          "source_byte_end": 118984,
          "source_byte_start": 118575,
          "source_line": 471
        },
        {
          "excerpt_byte_end": 24057,
          "excerpt_byte_start": 23566,
          "sha256": "719b4a4c392dabb3adbfc5825292d971e9d48fa1bcd3aedf6fc95fc2a35c547d",
          "source_byte_end": 119808,
          "source_byte_start": 119317,
          "source_line": 473
        },
        {
          "excerpt_byte_end": 24721,
          "excerpt_byte_start": 24103,
          "sha256": "32901b663220db3a13613e9d74791848e77992e5917699fb3e98e7b213df9445",
          "source_byte_end": 126559,
          "source_byte_start": 125941,
          "source_line": 488
        },
        {
          "excerpt_byte_end": 25065,
          "excerpt_byte_start": 24767,
          "sha256": "0c0f0ac576b30d12d103f9dfc6ad4bd40ef2579c9d75b14b9d509a500f6bc20f",
          "source_byte_end": 129661,
          "source_byte_start": 129363,
          "source_line": 496
        },
        {
          "excerpt_byte_end": 25663,
          "excerpt_byte_start": 25111,
          "sha256": "54be73f4bff3e90449c755005988252664f4a63fd57d56a06e7c30e69df06886",
          "source_byte_end": 130868,
          "source_byte_start": 130316,
          "source_line": 499
        },
        {
          "excerpt_byte_end": 26271,
          "excerpt_byte_start": 25709,
          "sha256": "f2d9a27aefc3218c891ef83f6ba189468915d24cf30756f3666deaa7d62581df",
          "source_byte_end": 132788,
          "source_byte_start": 132226,
          "source_line": 503
        },
        {
          "excerpt_byte_end": 26318,
          "excerpt_byte_start": 26317,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 134521,
          "source_byte_start": 134520,
          "source_line": 508
        },
        {
          "excerpt_byte_end": 26319,
          "excerpt_byte_start": 26318,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 134522,
          "source_byte_start": 134521,
          "source_line": 509
        },
        {
          "excerpt_byte_end": 26415,
          "excerpt_byte_start": 26365,
          "sha256": "988115593cb9a55569dee31f4078500c77ec9c2396b8c903bc3727732ce46000",
          "source_byte_end": 136846,
          "source_byte_start": 136796,
          "source_line": 521
        },
        {
          "excerpt_byte_end": 26416,
          "excerpt_byte_start": 26415,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 136847,
          "source_byte_start": 136846,
          "source_line": 522
        },
        {
          "excerpt_byte_end": 26465,
          "excerpt_byte_start": 26416,
          "sha256": "83e230a6f6ced9360bb96ba945a2f64164b89cc8a7d7f22de48972279b1ea8cd",
          "source_byte_end": 136896,
          "source_byte_start": 136847,
          "source_line": 523
        },
        {
          "excerpt_byte_end": 26466,
          "excerpt_byte_start": 26465,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 136897,
          "source_byte_start": 136896,
          "source_line": 524
        },
        {
          "excerpt_byte_end": 27029,
          "excerpt_byte_start": 26466,
          "sha256": "2c7dc3deb090218cc447adf6060315f364af713eccf428ffa9cd923dc7491948",
          "source_byte_end": 137460,
          "source_byte_start": 136897,
          "source_line": 525
        },
        {
          "excerpt_byte_end": 27030,
          "excerpt_byte_start": 27029,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 137461,
          "source_byte_start": 137460,
          "source_line": 526
        },
        {
          "excerpt_byte_end": 27643,
          "excerpt_byte_start": 27030,
          "sha256": "3edc66f7eaa96df28344182892ef30460185ab78c6607242fd56274c51d3a5af",
          "source_byte_end": 138074,
          "source_byte_start": 137461,
          "source_line": 527
        },
        {
          "excerpt_byte_end": 27644,
          "excerpt_byte_start": 27643,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 138075,
          "source_byte_start": 138074,
          "source_line": 528
        },
        {
          "excerpt_byte_end": 28367,
          "excerpt_byte_start": 27644,
          "sha256": "d51e8a1d1da460559cf64ebae33d22b4d4e2be8fe0b7c78b3d19f54d28e93d13",
          "source_byte_end": 138798,
          "source_byte_start": 138075,
          "source_line": 529
        },
        {
          "excerpt_byte_end": 28368,
          "excerpt_byte_start": 28367,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 138799,
          "source_byte_start": 138798,
          "source_line": 530
        },
        {
          "excerpt_byte_end": 28421,
          "excerpt_byte_start": 28368,
          "sha256": "5456cd059d49d18dae6b653c98e781517fe5561c21cbc949edde2b9b40dfb780",
          "source_byte_end": 138852,
          "source_byte_start": 138799,
          "source_line": 531
        },
        {
          "excerpt_byte_end": 28422,
          "excerpt_byte_start": 28421,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 138853,
          "source_byte_start": 138852,
          "source_line": 532
        },
        {
          "excerpt_byte_end": 28837,
          "excerpt_byte_start": 28422,
          "sha256": "d43b70d56eaa9b5b8c11ae6a4462a17f0cc2780ed3cf900b9339bc49815b7dd8",
          "source_byte_end": 139268,
          "source_byte_start": 138853,
          "source_line": 533
        },
        {
          "excerpt_byte_end": 28838,
          "excerpt_byte_start": 28837,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 139269,
          "source_byte_start": 139268,
          "source_line": 534
        },
        {
          "excerpt_byte_end": 29635,
          "excerpt_byte_start": 28838,
          "sha256": "837c86b771c562669bd17483546af8071210af7332d33256f42da9f8a1d0fc24",
          "source_byte_end": 140066,
          "source_byte_start": 139269,
          "source_line": 535
        },
        {
          "excerpt_byte_end": 29636,
          "excerpt_byte_start": 29635,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 140067,
          "source_byte_start": 140066,
          "source_line": 536
        },
        {
          "excerpt_byte_end": 30229,
          "excerpt_byte_start": 29636,
          "sha256": "695eda0503ed75019fb9b6cb4bbe13ab36e35abc6c8fa4e9008d9ca5607d6e62",
          "source_byte_end": 140660,
          "source_byte_start": 140067,
          "source_line": 537
        },
        {
          "excerpt_byte_end": 30230,
          "excerpt_byte_start": 30229,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 140661,
          "source_byte_start": 140660,
          "source_line": 538
        },
        {
          "excerpt_byte_end": 30731,
          "excerpt_byte_start": 30230,
          "sha256": "3182879b3f086a715f3e3db2bdfa1502f0a14956367684deab8d925f6b2aac03",
          "source_byte_end": 141162,
          "source_byte_start": 140661,
          "source_line": 539
        },
        {
          "excerpt_byte_end": 30732,
          "excerpt_byte_start": 30731,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 141163,
          "source_byte_start": 141162,
          "source_line": 540
        }
      ]
    },
    {
      "excerpt": {
        "byte_length": 7824,
        "path": "resources/evidence/companion.excerpt.md",
        "sha256": "6c09db917cea84bbff45f771de2136d1155ac73736bcd7f469c10831310e88ff"
      },
      "locators": {
        "## 3. Proposed V1 qualification subset": [
          28
        ],
        "- **A — PCE:**": [
          42
        ],
        "- **B — policy rate:**": [
          43
        ],
        "Opens for `IRQCGDEF` and `ISRTC`": [
          44
        ],
        "| 50 | Real GDP": [
          24
        ]
      },
      "name": "companion",
      "original": {
        "byte_length": 21946,
        "path": "research/predictor_curation_companion_2026-09-08.md",
        "sha256": "bb426e6ca658d9ef648d5a771e4eeb2a577bb5d3fcd3bab94e3554b34f39a3b5"
      },
      "spans": [
        {
          "excerpt_byte_end": 306,
          "excerpt_byte_start": 246,
          "sha256": "9e289efb90eca98bfdd34b50620a6e321ebcb5c93a72a99b43854a29cd45afb6",
          "source_byte_end": 60,
          "source_byte_start": 0,
          "source_line": 1
        },
        {
          "excerpt_byte_end": 307,
          "excerpt_byte_start": 306,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 61,
          "source_byte_start": 60,
          "source_line": 2
        },
        {
          "excerpt_byte_end": 404,
          "excerpt_byte_start": 307,
          "sha256": "181f107e8e8c879178df5cb8ca10916b5ab3e13258e9a088886aaa6ee477744a",
          "source_byte_end": 158,
          "source_byte_start": 61,
          "source_line": 3
        },
        {
          "excerpt_byte_end": 405,
          "excerpt_byte_start": 404,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 159,
          "source_byte_start": 158,
          "source_line": 4
        },
        {
          "excerpt_byte_end": 824,
          "excerpt_byte_start": 405,
          "sha256": "a9d58503d64b3cf83c0e76f4e3feb4f060b31408a4559b01d44faa4b214f9217",
          "source_byte_end": 578,
          "source_byte_start": 159,
          "source_line": 5
        },
        {
          "excerpt_byte_end": 825,
          "excerpt_byte_start": 824,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 579,
          "source_byte_start": 578,
          "source_line": 6
        },
        {
          "excerpt_byte_end": 853,
          "excerpt_byte_start": 825,
          "sha256": "29ef92f17ed6e550c097e0d76bae8e4fe24018c581c46eef8ff56e6d16859383",
          "source_byte_end": 607,
          "source_byte_start": 579,
          "source_line": 7
        },
        {
          "excerpt_byte_end": 854,
          "excerpt_byte_start": 853,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 608,
          "source_byte_start": 607,
          "source_line": 8
        },
        {
          "excerpt_byte_end": 1196,
          "excerpt_byte_start": 854,
          "sha256": "6e7030dca0a6859a9240e02647630beb7c330e191cf0d3a25308a6f9079f30e9",
          "source_byte_end": 950,
          "source_byte_start": 608,
          "source_line": 9
        },
        {
          "excerpt_byte_end": 1197,
          "excerpt_byte_start": 1196,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 951,
          "source_byte_start": 950,
          "source_line": 10
        },
        {
          "excerpt_byte_end": 1515,
          "excerpt_byte_start": 1197,
          "sha256": "8fbf399ebe7383ddec274a249fad93425ee55107db14f8a5cdfa2abea62987e0",
          "source_byte_end": 1269,
          "source_byte_start": 951,
          "source_line": 11
        },
        {
          "excerpt_byte_end": 1877,
          "excerpt_byte_start": 1515,
          "sha256": "1c7d0e79db3248408fb4e8a5b8c13f921579fa32732c6fce70e369e49dfd9efa",
          "source_byte_end": 1631,
          "source_byte_start": 1269,
          "source_line": 12
        },
        {
          "excerpt_byte_end": 2198,
          "excerpt_byte_start": 1877,
          "sha256": "0d1d7bd118efc6df810801e9bfe0fd758163b2ea9cabfb296ba5aa1639290262",
          "source_byte_end": 1952,
          "source_byte_start": 1631,
          "source_line": 13
        },
        {
          "excerpt_byte_end": 2601,
          "excerpt_byte_start": 2198,
          "sha256": "68b9a014b948fc0bf9fe3c5fbb51eaddb623ed73f7b50136a6657c4ca760b73a",
          "source_byte_end": 2355,
          "source_byte_start": 1952,
          "source_line": 14
        },
        {
          "excerpt_byte_end": 3104,
          "excerpt_byte_start": 2601,
          "sha256": "f23b430eb61135dcb3be2a15ccbbe829e15668396b8e54a4c0742f0845592dfc",
          "source_byte_end": 2858,
          "source_byte_start": 2355,
          "source_line": 15
        },
        {
          "excerpt_byte_end": 3105,
          "excerpt_byte_start": 3104,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 2859,
          "source_byte_start": 2858,
          "source_line": 16
        },
        {
          "excerpt_byte_end": 3404,
          "excerpt_byte_start": 3105,
          "sha256": "8c88c581ea5efdd0980e1ae9aa0de9093d9610a932570ced7fcd649fc1603ead",
          "source_byte_end": 3158,
          "source_byte_start": 2859,
          "source_line": 17
        },
        {
          "excerpt_byte_end": 3405,
          "excerpt_byte_start": 3404,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 3159,
          "source_byte_start": 3158,
          "source_line": 18
        },
        {
          "excerpt_byte_end": 3463,
          "excerpt_byte_start": 3405,
          "sha256": "348de82efe81a1c1e4ad60444e7de31b8cbf7189494eaaacb782b5b48a568255",
          "source_byte_end": 3217,
          "source_byte_start": 3159,
          "source_line": 19
        },
        {
          "excerpt_byte_end": 3464,
          "excerpt_byte_start": 3463,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 3218,
          "source_byte_start": 3217,
          "source_line": 20
        },
        {
          "excerpt_byte_end": 3715,
          "excerpt_byte_start": 3464,
          "sha256": "2c71e0ad26f4919dac37331502d906d5cb3ce855799e64a9b52a2e13434d5c79",
          "source_byte_end": 3469,
          "source_byte_start": 3218,
          "source_line": 21
        },
        {
          "excerpt_byte_end": 3716,
          "excerpt_byte_start": 3715,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 3470,
          "source_byte_start": 3469,
          "source_line": 22
        },
        {
          "excerpt_byte_end": 3870,
          "excerpt_byte_start": 3716,
          "sha256": "bb4b46116e7f2180536dc811b3866ec59abe4182b980d16d2fa434a19c4533e5",
          "source_byte_end": 3624,
          "source_byte_start": 3470,
          "source_line": 23
        },
        {
          "excerpt_byte_end": 3914,
          "excerpt_byte_start": 3870,
          "sha256": "aa7cc258a4eaa136c33f159a8f082cae88f4cac3ea112bec8a61296d8bdfd88b",
          "source_byte_end": 3668,
          "source_byte_start": 3624,
          "source_line": 24
        },
        {
          "excerpt_byte_end": 4187,
          "excerpt_byte_start": 3959,
          "sha256": "9392d118fbd105cdbe54fd8ab52eed06622490f79216bcec0d109541a3879f31",
          "source_byte_end": 14016,
          "source_byte_start": 13788,
          "source_line": 74
        },
        {
          "excerpt_byte_end": 4188,
          "excerpt_byte_start": 4187,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 14017,
          "source_byte_start": 14016,
          "source_line": 75
        },
        {
          "excerpt_byte_end": 4457,
          "excerpt_byte_start": 4188,
          "sha256": "f359f1df207a9c0adfad692e956e7660a65d93522079eb422bd15b6a8fb0a780",
          "source_byte_end": 14286,
          "source_byte_start": 14017,
          "source_line": 76
        },
        {
          "excerpt_byte_end": 4458,
          "excerpt_byte_start": 4457,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 14287,
          "source_byte_start": 14286,
          "source_line": 77
        },
        {
          "excerpt_byte_end": 4582,
          "excerpt_byte_start": 4504,
          "sha256": "16dc7eb7c00ad4e440574d275392e1d946097a10d4a5d0ccd3465fd418cbb1a3",
          "source_byte_end": 18191,
          "source_byte_start": 18113,
          "source_line": 102
        },
        {
          "excerpt_byte_end": 4583,
          "excerpt_byte_start": 4582,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 18192,
          "source_byte_start": 18191,
          "source_line": 103
        },
        {
          "excerpt_byte_end": 4975,
          "excerpt_byte_start": 4583,
          "sha256": "ba5bd5457b35437215a76bb6153bf569ef4da2130f2e73a2700112e12997a7d2",
          "source_byte_end": 18584,
          "source_byte_start": 18192,
          "source_line": 104
        },
        {
          "excerpt_byte_end": 4976,
          "excerpt_byte_start": 4975,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 18585,
          "source_byte_start": 18584,
          "source_line": 105
        },
        {
          "excerpt_byte_end": 5436,
          "excerpt_byte_start": 4976,
          "sha256": "a0181a02e2935a7785991d9a07181ea1be76b6660af106f52b5fbd92b377d822",
          "source_byte_end": 19045,
          "source_byte_start": 18585,
          "source_line": 106
        },
        {
          "excerpt_byte_end": 5437,
          "excerpt_byte_start": 5436,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 19046,
          "source_byte_start": 19045,
          "source_line": 107
        },
        {
          "excerpt_byte_end": 5799,
          "excerpt_byte_start": 5437,
          "sha256": "ac2deb9826c0650233969b351e8b482da666ca4446b5bb51fbbf07e8f04f5fb5",
          "source_byte_end": 19408,
          "source_byte_start": 19046,
          "source_line": 108
        },
        {
          "excerpt_byte_end": 5800,
          "excerpt_byte_start": 5799,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 19409,
          "source_byte_start": 19408,
          "source_line": 109
        },
        {
          "excerpt_byte_end": 6033,
          "excerpt_byte_start": 5800,
          "sha256": "23cd9ae3dc7411a8cc17eabf1233b045994a1041df778cea84c20b7bc84441ea",
          "source_byte_end": 19642,
          "source_byte_start": 19409,
          "source_line": 110
        },
        {
          "excerpt_byte_end": 6034,
          "excerpt_byte_start": 6033,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 19643,
          "source_byte_start": 19642,
          "source_line": 111
        },
        {
          "excerpt_byte_end": 6082,
          "excerpt_byte_start": 6034,
          "sha256": "8bddfb68e3f503f1d1ff073894dd0039ce5de731d73d9d1696ac9ec3537330c0",
          "source_byte_end": 19691,
          "source_byte_start": 19643,
          "source_line": 112
        },
        {
          "excerpt_byte_end": 6083,
          "excerpt_byte_start": 6082,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 19692,
          "source_byte_start": 19691,
          "source_line": 113
        },
        {
          "excerpt_byte_end": 6183,
          "excerpt_byte_start": 6083,
          "sha256": "d3345956954620f1ae279e04e894c2db8df2ddcd951843cd0f57c196b43881e9",
          "source_byte_end": 19792,
          "source_byte_start": 19692,
          "source_line": 114
        },
        {
          "excerpt_byte_end": 6184,
          "excerpt_byte_start": 6183,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 19793,
          "source_byte_start": 19792,
          "source_line": 115
        },
        {
          "excerpt_byte_end": 6422,
          "excerpt_byte_start": 6184,
          "sha256": "128e0a8954f58af2f3ec9bd15714a47d5ba70a804a0795763c7b44154add9bc3",
          "source_byte_end": 20031,
          "source_byte_start": 19793,
          "source_line": 116
        },
        {
          "excerpt_byte_end": 6664,
          "excerpt_byte_start": 6422,
          "sha256": "153edfc96eb58b1ae461f584e7166024a9bb1f85240e843e865ded5d2d8e3f89",
          "source_byte_end": 20273,
          "source_byte_start": 20031,
          "source_line": 117
        },
        {
          "excerpt_byte_end": 6934,
          "excerpt_byte_start": 6710,
          "sha256": "770946d1e3d36eba43136af2f45b7997a67548b6538895a1828081e64177b491",
          "source_byte_end": 21056,
          "source_byte_start": 20832,
          "source_line": 120
        },
        {
          "excerpt_byte_end": 6935,
          "excerpt_byte_start": 6934,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 21057,
          "source_byte_start": 21056,
          "source_line": 121
        },
        {
          "excerpt_byte_end": 7457,
          "excerpt_byte_start": 6935,
          "sha256": "d0ac50a599e462331a1760740f0265b1a817df869c6096661ee2311543f9a131",
          "source_byte_end": 21579,
          "source_byte_start": 21057,
          "source_line": 122
        },
        {
          "excerpt_byte_end": 7458,
          "excerpt_byte_start": 7457,
          "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
          "source_byte_end": 21580,
          "source_byte_start": 21579,
          "source_line": 123
        },
        {
          "excerpt_byte_end": 7824,
          "excerpt_byte_start": 7458,
          "sha256": "ee6a3ef34ab836081386514644d51c561ce4477b5eae1f6895aa498ef76e9c8a",
          "source_byte_end": 21946,
          "source_byte_start": 21580,
          "source_line": 124
        }
      ]
    }
  ],
  "exclusion_count": 8,
  "kind": "labeled_excerpts_not_full_documents",
  "locator_spans": "zero_based_indices_into_document_spans",
  "registry_count": 38,
  "schema": "abacus-evidence-snapshot-v1",
  "source_lines": "one_based_str_splitlines"
}
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/__init__.py"] = """\
\"\"\"Shared Abacus package; importing it performs no initialization.\"\"\"
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/alfred.py"] = """\
\"\"\"Canonical typed ALFRED normalization and explicitly injected acquisition.

The adapter preserves raw date-only vintage fields and converts observations to
the shared Abacus event contract. It never fetches a latest fallback, invents a
release timestamp, or substitutes stale values for missing/withdrawn versions.

Pure imports/normalization require only pandas/NumPy and stdlib. Credentials,
HTTP, clock and configuration resources are used only on acquisition paths.
Legacy call shapes forward to the same client and retain their attrs schema.
\"\"\"
from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard, TypedDict, Unpack, cast

import pandas as pd

from abacus_core.temporal import (
    CallableTemporalSidecar as CallableTemporalSidecar,
    DateLike as DateLike, EVENT_COLUMNS as EVENT_COLUMNS,
    TOMBSTONE_COLUMNS as TOMBSTONE_COLUMNS,
    events_asof_state as events_asof_state,
    events_asof_with_state as events_asof_with_state,
    events_with_state as events_with_state,
    TemporalSidecar as TemporalSidecar, attach_temporal_sidecar as attach_temporal_sidecar,
    events_asof as events_asof, first_disclosed as first_disclosed,
    validate_events as validate_events,
    validate_tombstone_events as validate_tombstone_events,
)
from abacus_core.alfred_types import (
    AcquisitionResult as AcquisitionResult, DateProvenance, RawObservation,
    RawMissingObservation, RequestScope, ResponseReceipt as ResponseReceipt, SeriesAcquisition,
)
from abacus_core.transport import HTTPTransport, KeyProvider, QueryParams, TransportError, UTCClock
from abacus_core.types import FetchOptions, JSONValue, SelectionPurpose, decode_json

if TYPE_CHECKING:
    from abacus_core.contracts import AcquisitionRequestV1
    from abacus_core.provenance import EconomicObservationV1
    from abacus_core.series import ResourceRoot, SeriesContract, SeriesDeclaration, SeriesRegistry


class LegacyResponse(Protocol):
    \"\"\"Compatibility response; status/content may be absent on JSON-only fakes.\"\"\"

    def raise_for_status(self) -> None: ...
    def json(self) -> object: ...


type LegacyTransport = Callable[[str, QueryParams, float], LegacyResponse]


class LegacyFetchKwargs(TypedDict, total=False):
    as_of: object
    transport: LegacyTransport | None
    timeout: float
    retries: int
    page_limit: int


def _dictionary(value: object) -> TypeGuard[dict[object, object]]:
    # Unvalidated legacy dictionaries can contain arbitrary extra keys.
    # Only evidence copying narrows those keys to strings.
    return type(value) is dict


def _list(value: object) -> TypeGuard[list[object]]:
    return type(value) is list


FRED_BASE_URL = "https://api.stlouisfed.org/fred/"
FRED_REALTIME_START = "1776-07-04"
FRED_REALTIME_END = "9999-12-31"
FRED_OUTPUT_TYPE_ALL_VINTAGES = 1
FRED_PAGE_LIMIT = 100000
FRED_TIMEOUT_SECONDS = 30
FRED_MAX_TIMEOUT_SECONDS = 120
FRED_RETRIES = 2
FRED_MAX_RETRIES = 5
RETRYABLE_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}
SUPPORTED_CADENCES = {"M", "D", "W", "Q"}
OPEN_REALTIME_END = date.fromisoformat(FRED_REALTIME_END)

_POLICY_CADENCE = {
    "calendar_month": "M",
    "month_end_sample": "M",
    "calendar_quarter": "Q",
    "observation_day": "D",
    "week_ending_saturday": "W",
    "week_ending_friday": "W",
    "monday_point": "W",
}
_ALLOWED_ENDPOINT_LABELS = {
    "series": "series",
    "series/observations": "series/observations",
}
_FREQUENCY_TO_POLICY = {
    "Monthly": "calendar_month",
    "Monthly, End of Period": "month_end_sample",
    "Quarterly": "calendar_quarter",
    "Daily": "observation_day",
    "Daily, 7-Day": "observation_day",
    "Weekly, Ending Saturday": "week_ending_saturday",
    "Weekly, Ending Friday": "week_ending_friday",
    "Weekly, Ending Monday": "monday_point",
}


class _RetryableHTTPStatus(RuntimeError):
    def __init__(self, status: int) -> None:
        self.status = int(status)


class _NonRetryableHTTPStatus(RuntimeError):
    def __init__(self, status: int) -> None:
        self.status = int(status)


def _read_fred_key() -> str:
    \"\"\"Explicit environment provider; the notebook adapter adds Colab support.\"\"\"
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not found (Colab Secrets or env var).")
    return str(key)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _retrieval_time(clock: UTCClock) -> datetime:
    try:
        value = clock()
        if isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() == timedelta(0):
            return value
    except Exception:
        pass
    raise RuntimeError("FRED retrieval clock must return an aware UTC datetime") from None


def _key_from(provider: KeyProvider) -> str:
    message = "FRED key provider failed"
    try:
        key = provider()
        if type(key) is str and key:
            return key
        message = "FRED_API_KEY not found (Colab Secrets or env var)."
    except Exception as error:
        if error.args == ("FRED_API_KEY not found (Colab Secrets or env var).",):
            message = "FRED_API_KEY not found (Colab Secrets or env var)."
    raise RuntimeError(message) from None


def _configuration_call[T](action: Callable[[], T]) -> T:
    \"\"\"Reuse registry validation while detaching parser/path exception state.

    The authority's primary diagnostics use fixed schema labels. Its exception
    causes can retain a supplied date, JSON document or local path, so those
    causes must not escape through an acquisition entry point.
    \"\"\"
    from abacus_core.series import SeriesConfigError
    try:
        return action()
    except SeriesConfigError as error:
        message = str(error)
    except Exception:
        message = "ALFRED configuration could not be loaded or validated"
    raise SeriesConfigError(message) from None


def _safe_endpoint(endpoint: str) -> str:
    if type(endpoint) is not str:
        raise ValueError("FRED endpoint must be a string")
    text = endpoint.split("?", 1)[0].strip("/")
    return _ALLOWED_ENDPOINT_LABELS.get(text, "endpoint")


def _validate_fetch_options(*, timeout: int | float, retries: int,
                            page_limit: int = FRED_PAGE_LIMIT) -> None:
    if type(timeout) not in (int, float) or not 0 < timeout <= FRED_MAX_TIMEOUT_SECONDS:
        raise ValueError("FRED timeout must be finite and between 0 and 120 seconds")
    if type(retries) is not int or retries < 0 or retries > FRED_MAX_RETRIES:
        raise ValueError("FRED retry count must be an integer between 0 and 5")
    if type(page_limit) is not int or not 1 <= page_limit <= FRED_PAGE_LIMIT:
        raise ValueError("FRED page limit must be an integer from 1 to 100000")


def _response_status(response: object) -> int | None:
    status: object = getattr(response, "status_code", None)
    if status is None:
        return None
    if type(status) is not int or not isinstance(status, int) or not 100 <= status <= 599:
        raise ValueError("FRED response status is malformed")
    return status


def _http_error_status(error: BaseException) -> int | None:
    response: object = getattr(error, "response", None)
    return _response_status(response) if response is not None else None


def _is_retryable_transport_error(error: BaseException) -> bool:
    if isinstance(error, TransportError):
        return error.retryable
    try:
        import requests
        retryable = (requests.exceptions.Timeout, requests.exceptions.ConnectionError)
        if isinstance(error, retryable):
            return True
        if isinstance(error, requests.exceptions.HTTPError):
            status = _http_error_status(error)
            return status in RETRYABLE_HTTP_STATUSES
    except Exception:
        return False
    return False


@dataclass(frozen=True)
class _FetchedJSON:
    payload: dict[object, object]
    entity_bytes: bytes | None
    status_code: int | None


def _requests_get(url: str, params: QueryParams, timeout: float) -> LegacyResponse:
    import requests
    return requests.get(url, params=params, timeout=timeout)


def _fetch_json(endpoint: str, params: QueryParams, *, timeout: float,
                retries: int, http: HTTPTransport | None = None,
                legacy: LegacyTransport | None = None) -> _FetchedJSON:
    _validate_fetch_options(timeout=timeout, retries=retries)
    safe = _safe_endpoint(endpoint)
    url = FRED_BASE_URL + endpoint.lstrip("/")
    attempts = retries + 1
    for attempt in range(attempts):
        retryable = False
        message = f"FRED {safe} request failed; check source access and retry"
        try:
            if http is not None:
                response = http.get(url, params=params, timeout=timeout)
                status = _response_status(response)
                if status is None:
                    raise ValueError("FRED response status is malformed")
            else:
                legacy_response = (legacy if legacy is not None else _requests_get)(url, params, timeout)
                status = _response_status(legacy_response)
            if status in RETRYABLE_HTTP_STATUSES:
                raise _RetryableHTTPStatus(status)
            if status is not None and status >= 400:
                raise _NonRetryableHTTPStatus(status)
            content: bytes | None
            if http is not None:
                content = response.content
                if type(content) is not bytes:
                    raise ValueError("FRED response content is malformed")
                payload: object = decode_json(content)
            else:
                legacy_response.raise_for_status()
                raw: object = getattr(legacy_response, "content", None)
                content = raw if isinstance(raw, bytes) else None
                payload = decode_json(content) if content is not None else legacy_response.json()
            if not _dictionary(payload):
                raise ValueError("JSON root must be an object")
            return _FetchedJSON(payload, content, status)
        except _RetryableHTTPStatus:
            retryable = True
        except _NonRetryableHTTPStatus as error:
            message = f"FRED {safe} request failed with HTTP status {error.status}"
        except TransportError as error:
            retryable = error.retryable
        except RuntimeError:
            pass
        except ValueError:
            message = f"FRED {safe} returned malformed JSON"
        except Exception as error:
            retryable = _is_retryable_transport_error(error) if http is None else False
        if retryable:
            if attempt < retries:
                continue
            message = (f"FRED {safe} request failed after {attempts} attempts; "
                       "retryable source access error")
        # Raise outside exception handlers: SDK/parser exception state may hold
        # authenticated URLs or input documents, even with 'from None'.
        raise RuntimeError(message) from None
    raise RuntimeError(f"FRED {safe} request failed; check source access and retry")


def fred_get_json(endpoint: str, params: QueryParams, *, timeout: float = FRED_TIMEOUT_SECONDS,
                  retries: int = FRED_RETRIES, transport: LegacyTransport | None = None) -> dict[object, object]:
    \"\"\"Legacy one-page API; optional callable responses may expose only json().\"\"\"
    return _fetch_json(endpoint, params, timeout=timeout, retries=retries, legacy=transport).payload


def _date_string(value: object, field: str) -> str:
    if type(value) is not str or not isinstance(value, str) or len(value) != 10:
        raise ValueError(f"ALFRED {field} is missing or not an ISO date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        pass
    else:
        if parsed.isoformat() == value:
            return value
    raise ValueError(f"ALFRED {field} is missing or not an ISO date") from None


def _pd_date(value: str, field: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(date.fromisoformat(value)).as_unit("ns")
    except Exception:
        raise ValueError(f"ALFRED {field} is outside the supported timestamp range") from None


type _ObservationKey = tuple[str, pd.Timestamp, pd.Timestamp]
type _MissingState = Literal["missing", "withdrawn"]


class AlfredTemporalPayload(TypedDict):
    \"\"\"Lossless ALFRED metadata needed by the shared temporal selector.\"\"\"

    raw_missing_observations: list[RawObservation]
    tombstone_observations: list[RawMissingObservation]
    period_policies: dict[str, str]
    state_explicit: bool


def _known_at_text(value: pd.Timestamp) -> str:
    return value.isoformat(timespec="microseconds") + "Z"


def _known_at_for(raw_start: str) -> pd.Timestamp:
    try:
        return _pd_date(raw_start, "realtime_start") + pd.Timedelta(days=1)
    except (ValueError, OverflowError):
        raise ValueError("ALFRED realtime_start is outside the supported timestamp range") from None


def _validated_missing_observations(
    supplied: object, period_policies: Mapping[str, str]
) -> tuple[list[RawObservation], list[RawMissingObservation]]:
    if supplied is None:
        return [], []
    if type(supplied) is not list:
        raise ValueError("ALFRED missing observation sidecar is malformed")
    fields = {"series", "date", "realtime_start", "realtime_end", "value"}
    state_fields = {"period_start", "period_end", "known_at", "version", "state"}
    raw_result: list[RawObservation] = []
    event_result: list[RawMissingObservation] = []
    seen: set[tuple[str, str, str, str]] = set()
    intervals: dict[tuple[str, str], list[tuple[date, date]]] = {}
    for item in supplied:
        if not _dictionary(item) or set(item) not in (fields, fields | state_fields):
            raise ValueError("ALFRED missing observation sidecar is malformed")
        series_id = _series_id(item["series"])
        raw_date = _date_string(item["date"], "date")
        raw_start = _date_string(item["realtime_start"], "realtime_start")
        raw_end = _date_string(item["realtime_end"], "realtime_end")
        if date.fromisoformat(raw_start) > date.fromisoformat(raw_end):
            raise ValueError("ALFRED realtime validity interval is invalid")
        value = item["value"]
        if value is not None and (type(value) is not str or value != "."):
            raise ValueError("ALFRED missing observation sidecar value is malformed")
        identity = (series_id, raw_date, raw_start, raw_end)
        if identity in seen:
            raise ValueError("Duplicate ALFRED raw observation version")
        seen.add(identity)
        intervals.setdefault((series_id, raw_date), []).append(
            (date.fromisoformat(raw_start), date.fromisoformat(raw_end)))
        raw_result.append({"series": series_id, "date": raw_date,
                           "realtime_start": raw_start, "realtime_end": raw_end,
                           "value": value})
        policy = period_policies.get(series_id)
        if policy is None:
            raise ValueError("ALFRED missing observation requires a period policy")
        period_start, period_end = alfred_interval(raw_date, policy)
        expected_known_at = _known_at_for(raw_start)
        expected_period_start = period_start.date().isoformat()
        expected_period_end = period_end.date().isoformat()
        if set(item) == fields:
            supplied_period_start = expected_period_start
            supplied_period_end = expected_period_end
            supplied_known_at = _known_at_text(expected_known_at)
            supplied_version = raw_start
            state: _MissingState = "missing"
        else:
            provided_period_start = item["period_start"]
            provided_period_end = item["period_end"]
            provided_known_at = item["known_at"]
            provided_version = item["version"]
            provided_state = item["state"]
            if type(provided_period_start) is not str or type(provided_period_end) is not str:
                raise ValueError("ALFRED missing observation sidecar is malformed")
            supplied_period_start = provided_period_start
            supplied_period_end = provided_period_end
            if _date_string(supplied_period_start, "period_start") != expected_period_start or \\
                    _date_string(supplied_period_end, "period_end") != expected_period_end:
                raise ValueError("ALFRED missing observation interval contradicts period policy")
            if type(provided_known_at) is not str:
                raise ValueError("ALFRED missing observation known_at is malformed")
            supplied_known_at = provided_known_at
            if supplied_known_at != _known_at_text(expected_known_at):
                try:
                    parsed_known_at = pd.Timestamp(supplied_known_at)
                except (TypeError, ValueError):
                    parsed_known_at = None
                if parsed_known_at is None or pd.isna(parsed_known_at):
                    raise ValueError("ALFRED missing observation known_at is malformed")
                if parsed_known_at.tzinfo is not None:
                    parsed_known_at = parsed_known_at.tz_convert("UTC").tz_localize(None)
                if parsed_known_at != expected_known_at:
                    raise ValueError("ALFRED missing observation known_at contradicts realtime_start")
                supplied_known_at = _known_at_text(expected_known_at)
            if type(provided_version) is not str or provided_version != raw_start:
                raise ValueError("ALFRED missing observation version contradicts realtime_start")
            supplied_version = provided_version
            if type(provided_state) is not str or provided_state not in ("missing", "withdrawn"):
                raise ValueError("ALFRED missing observation state is malformed")
            state = cast(_MissingState, provided_state)
        event_result.append({
            "series": series_id, "date": raw_date, "realtime_start": raw_start,
            "realtime_end": raw_end, "value": value,
            "period_start": expected_period_start, "period_end": expected_period_end,
            "known_at": supplied_known_at, "version": supplied_version, "state": state,
        })
    for versions in intervals.values():
        ordered = sorted(versions)
        if any(start <= previous_end for (start, _), (_, previous_end) in zip(ordered[1:], ordered)):
            raise ValueError("ALFRED missing observation validity intervals overlap")
    return raw_result, event_result


def _validated_period_policies(supplied: object) -> dict[str, str]:
    if supplied is None:
        return {}
    if not isinstance(supplied, Mapping):
        raise ValueError("ALFRED period policy sidecar is malformed")
    result: dict[str, str] = {}
    for series_id, policy in supplied.items():
        valid_series = _series_id(series_id)
        if type(policy) is not str or policy not in _POLICY_CADENCE:
            raise ValueError("ALFRED period policy sidecar is malformed")
        result[valid_series] = policy
    return result


def _validated_temporal_payload(raw_missing: object, period_policies: object,
                                tombstone_observations: object = None) -> AlfredTemporalPayload:
    policies = _validated_period_policies(period_policies)
    raw_result, derived_events = _validated_missing_observations(raw_missing, policies)
    if tombstone_observations is None:
        events = derived_events
    else:
        _, events = _validated_missing_observations(tombstone_observations, policies)
        if len(raw_result) != len(events) or any(
                _raw_missing_as_raw(event) != raw for raw, event in zip(raw_result, events)):
            raise ValueError("ALFRED missing observation sidecar is malformed")
    return {
        "raw_missing_observations": raw_result,
        "tombstone_observations": events,
        "period_policies": policies,
        "state_explicit": tombstone_observations is not None,
    }


def make_alfred_temporal_sidecar(
    raw_missing: object, period_policies: object, *, tombstone_observations: object = None
) -> TemporalSidecar[AlfredTemporalPayload]:
    \"\"\"Build the shared selector metadata from detached ALFRED raw evidence.\"\"\"
    payload = _validated_temporal_payload(raw_missing, period_policies, tombstone_observations)
    return CallableTemporalSidecar(
        payload, _select_alfred_tombstones, state_selector=_select_alfred_state,
        state_history_selector=_select_alfred_state_history,
    )


def attach_alfred_temporal_sidecar(events: pd.DataFrame, raw_missing: object,
                                   period_policies: object, *,
                                   tombstone_observations: object = None) -> pd.DataFrame:
    \"\"\"Attach validated ALFRED metadata without changing the finite event columns.\"\"\"
    return attach_temporal_sidecar(
        events, make_alfred_temporal_sidecar(
            raw_missing, period_policies, tombstone_observations=tombstone_observations))


def _period_policy(period_policies: Mapping[str, str], series_id: str) -> str | None:
    return period_policies.get(series_id)


def _raw_missing_as_raw(row: RawMissingObservation) -> RawObservation:
    return {
        "series": row["series"], "date": row["date"],
        "realtime_start": row["realtime_start"], "realtime_end": row["realtime_end"],
        "value": row["value"],
    }


def _event_key(series: object, period_start: object, period_end: object) -> _ObservationKey:
    series_id = _series_id(series)
    if not isinstance(period_start, pd.Timestamp) or not isinstance(period_end, pd.Timestamp):
        raise ValueError("ALFRED normalized event interval is malformed")
    return series_id, period_start, period_end


def _finite_event_index(events: pd.DataFrame) -> tuple[
        dict[tuple[str, str], set[_ObservationKey]], set[str]]:
    finite_by_date: dict[tuple[str, str], set[_ObservationKey]] = {}
    finite_series: set[str] = set()
    for _, row in events.iterrows():
        event_key = _event_key(row.get("series"), row.get("period_start"), row.get("period_end"))
        finite_series.add(event_key[0])
        raw_date = row.get("raw_date")
        if raw_date is not None:
            if type(raw_date) is not str:
                raise ValueError("ALFRED raw observation date is malformed")
            finite_by_date.setdefault((event_key[0], raw_date), set()).add(event_key)
    return finite_by_date, finite_series


def _missing_event_key(events: pd.DataFrame, row: RawObservation,
                       period_policies: Mapping[str, str],
                       finite_by_date: dict[tuple[str, str], set[_ObservationKey]],
                       finite_series: set[str]) -> _ObservationKey | None:
    series_id = row["series"]
    candidates = finite_by_date.get((series_id, row["date"]), set())
    policy = _period_policy(period_policies, series_id)
    derived: _ObservationKey | None = None
    if policy is not None:
        start, end = alfred_interval(row["date"], policy)
        derived = (series_id, start, end)
        if candidates and derived not in candidates:
            raise ValueError("ALFRED missing observation interval contradicts events")
    if len(candidates) > 1:
        raise ValueError("ALFRED missing observation matches multiple event intervals")
    selected_key: _ObservationKey | None = next(iter(candidates)) if candidates else derived
    if selected_key is None and series_id in finite_series and policy is None:
        raise ValueError("ALFRED missing observation cannot be aligned to events")
    return selected_key


def _missing_known_at(row: RawMissingObservation) -> pd.Timestamp:
    expected = _known_at_for(row["realtime_start"])
    if row["known_at"] != _known_at_text(expected):
        raise ValueError("ALFRED missing observation known_at is malformed")
    return expected


def _withdrawal_times(events: pd.DataFrame, missing: list[RawMissingObservation],
                      period_policies: Mapping[str, str],
                      cutoff: pd.Timestamp) -> dict[_ObservationKey, pd.Timestamp]:
    \"\"\"Return the latest known tombstone for each finite event interval.

    The finite snapshot supplied here has already been filtered by the legacy
    selector. A missing row can therefore suppress only a finite row for the
    same exact economic interval, and only after its conservative
    ``realtime_start + 1 day`` availability. A later finite version wins once
    its own availability is reached, even if the withdrawal's raw validity end
    has already passed.
    \"\"\"
    finite_by_date, finite_series = _finite_event_index(events)

    latest: dict[_ObservationKey, pd.Timestamp] = {}
    for missing_row in missing:
        raw_row = _raw_missing_as_raw(missing_row)
        selected_key = _missing_event_key(events, raw_row, period_policies,
                                          finite_by_date, finite_series)
        if selected_key is None:
            # A missing-before-first-finite row has no finite value to suppress.
            # Retaining it in the raw sidecar is sufficient until a later finite
            # version appears in the archive.
            continue
        known_at = _missing_known_at(missing_row)
        if known_at > cutoff:
            continue
        previous = latest.get(selected_key)
        if previous is not None and previous == known_at:
            raise ValueError("Conflicting ALFRED withdrawal versions")
        if previous is None or known_at > previous:
            latest[selected_key] = known_at
    return latest


def _select_alfred_tombstones(snapshot: pd.DataFrame, payload: AlfredTemporalPayload,
                              cutoff: pd.Timestamp, first: bool) -> pd.DataFrame:
    \"\"\"Apply ALFRED missing versions to an already selected finite snapshot.\"\"\"
    validated = _validated_temporal_payload(
        payload.get("raw_missing_observations"), payload.get("period_policies"),
        payload.get("tombstone_observations"))
    if first or not validated["tombstone_observations"] or snapshot.empty:
        return snapshot
    withdrawal_at = _withdrawal_times(
        snapshot, validated["tombstone_observations"], validated["period_policies"], cutoff)
    if not withdrawal_at:
        return snapshot
    keep: list[bool] = []
    for _, row in snapshot.iterrows():
        key = _event_key(row.get("series"), row.get("period_start"), row.get("period_end"))
        known_at = row.get("known_at")
        if not isinstance(known_at, pd.Timestamp):
            raise ValueError("ALFRED normalized event availability is malformed")
        keep.append(withdrawal_at.get(key, pd.Timestamp.min) < known_at)
    filtered = snapshot.loc[keep].reset_index(drop=True)
    filtered.attrs = deepcopy(snapshot.attrs)
    return filtered


def _missing_state(events: pd.DataFrame, row: RawMissingObservation,
                   period_policies: Mapping[str, str], *, state_explicit: bool) -> _MissingState:
    \"\"\"Classify legacy rows while preserving an explicitly supplied state.\"\"\"
    if state_explicit:
        return row["state"]
    finite_by_date, finite_series = _finite_event_index(events)
    raw_row = _raw_missing_as_raw(row)
    selected_key = _missing_event_key(events, raw_row, period_policies,
                                      finite_by_date, finite_series)
    if selected_key is None:
        return "missing"
    known_at = _missing_known_at(row)
    for _, finite_row in events.iterrows():
        finite_known_at = finite_row.get("known_at")
        if not isinstance(finite_known_at, pd.Timestamp):
            raise ValueError("ALFRED normalized event availability is malformed")
        if _event_key(finite_row.get("series"), finite_row.get("period_start"),
                      finite_row.get("period_end")) == selected_key and finite_known_at < known_at:
            return "withdrawn"
    return "missing"


def _state_row(events: pd.DataFrame, row: RawMissingObservation,
               state: _MissingState) -> dict[str, object]:
    period_start = _pd_date(row["period_start"], "period_start")
    period_end = _pd_date(row["period_end"], "period_end")
    known_at = _missing_known_at(row)
    template = events.loc[
        (events.series == row["series"]) &
        (events.period_start == period_start) &
        (events.period_end == period_end)]
    data: dict[str, object] = {
        column: template.iloc[0][column] if not template.empty else None
        for column in events.columns if column != "state"
    }
    data.update({
        "series": row["series"], "period_start": period_start, "period_end": period_end,
        "known_at": known_at, "value": math.nan, "version": row["version"],
        "raw_date": row["date"], "raw_realtime_start": row["realtime_start"],
        "raw_realtime_end": row["realtime_end"], "raw_value": row["value"],
        "date": row["date"], "realtime_start": row["realtime_start"],
        "realtime_end": row["realtime_end"], "state": state,
    })
    return data


def _state_frame(events: pd.DataFrame, rows: list[dict[str, object]]) -> pd.DataFrame:
    columns = [column for column in events.columns if column != "state"]
    columns.append("state")
    return pd.DataFrame(rows, columns=columns)


def _select_alfred_state(frame: pd.DataFrame, payload: AlfredTemporalPayload,
                         cutoff: pd.Timestamp, first: bool) -> pd.DataFrame:
    \"\"\"Materialize the latest ALFRED finite or masked state at ``cutoff``.\"\"\"
    validated = _validated_temporal_payload(
        payload.get("raw_missing_observations"), payload.get("period_policies"),
        payload.get("tombstone_observations"))
    available = frame.loc[frame.known_at <= cutoff]
    snapshot = available.drop_duplicates(["series", "period_start", "period_end"],
                                         keep="first" if first else "last")
    rows: list[dict[str, object]] = []
    for _, finite_row in snapshot.iterrows():
        data = {column: finite_row[column] for column in frame.columns if column != "state"}
        data["state"] = "finite"
        rows.append(data)
    if first:
        return _state_frame(frame, rows)

    finite_by_date, finite_series = _finite_event_index(frame)
    candidates: dict[_ObservationKey, tuple[pd.Timestamp, dict[str, object]]] = {}
    for data in rows:
        key = _event_key(data.get("series"), data.get("period_start"), data.get("period_end"))
        known_at = data.get("known_at")
        if not isinstance(known_at, pd.Timestamp):
            raise ValueError("ALFRED normalized event availability is malformed")
        candidates[key] = (known_at, data)
    for missing_row in validated["tombstone_observations"]:
        if missing_row["series"] not in finite_series:
            continue
        raw_row = _raw_missing_as_raw(missing_row)
        missing_key = _missing_event_key(frame, raw_row, validated["period_policies"],
                                         finite_by_date, finite_series)
        if missing_key is None:
            continue
        known_at = _missing_known_at(missing_row)
        if known_at > cutoff:
            continue
        state = _missing_state(
            frame, missing_row, validated["period_policies"],
            state_explicit=validated["state_explicit"])
        data = _state_row(frame, missing_row, state)
        previous = candidates.get(missing_key)
        if previous is not None and previous[0] == known_at:
            raise ValueError("Conflicting ALFRED state versions")
        if previous is None or known_at > previous[0]:
            candidates[missing_key] = (known_at, data)
    return _state_frame(frame, [data for _, data in candidates.values()])


def _select_alfred_state_history(frame: pd.DataFrame,
                                 payload: AlfredTemporalPayload) -> pd.DataFrame:
    \"\"\"Materialize every finite and missing ALFRED version in archive order.\"\"\"
    validated = _validated_temporal_payload(
        payload.get("raw_missing_observations"), payload.get("period_policies"),
        payload.get("tombstone_observations"))
    rows = [{**{column: finite_row[column] for column in frame.columns if column != "state"},
             "state": "finite"} for _, finite_row in frame.iterrows()]
    finite_by_date, finite_series = _finite_event_index(frame)
    for missing_row in validated["tombstone_observations"]:
        if missing_row["series"] not in finite_series:
            continue
        raw_row = _raw_missing_as_raw(missing_row)
        if _missing_event_key(frame, raw_row, validated["period_policies"],
                              finite_by_date, finite_series) is None:
            continue
        rows.append(_state_row(
            frame, missing_row,
            _missing_state(frame, missing_row, validated["period_policies"],
                           state_explicit=validated["state_explicit"])))
    return _state_frame(frame, rows)


def _series_id(value: object) -> str:
    if type(value) is not str or not isinstance(value, str) or re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", value) is None:
        raise ValueError("ALFRED series id must be a nonempty provider identifier string")
    return value


def _metadata_text(value: object) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise ValueError("ALFRED metadata fields must be nonempty strings")
    return value


def _declared_map(declarations: Iterable[Mapping[str, object]] | None) -> dict[str, dict[object, object]]:
    result: dict[str, dict[object, object]] = {}
    if isinstance(declarations, (str, bytes, dict, bool)):
        raise ValueError("ALFRED declarations must be a collection of rows")
    for row in () if declarations is None else declarations:
        if not _dictionary(row):
            raise ValueError("ALFRED declaration rows must include an id")
        sid = _series_id(row.get("id"))
        if sid in result:
            raise ValueError("Duplicate ALFRED declaration id")
        _validate_cadence_policy(row.get("native_cadence"), row.get("provider_frequency"),
                                 row.get("period_policy"))
        for key in ("provider_frequency", "units", "seasonal_adjustment"):
            if key in row:
                _metadata_text(row[key])
        result[sid] = row
    return result


def _metadata_frequency(metadata: Mapping[str, object]) -> tuple[str | None, str | None]:
    if type(metadata) is not dict:
        raise ValueError("FRED series metadata is malformed")
    for key in ("id", "frequency_short", "frequency", "units", "seasonal_adjustment"):
        if key in metadata:
            _metadata_text(metadata[key])
    if "id" in metadata:
        _series_id(metadata["id"])
    short = _metadata_text(metadata["frequency_short"]) if "frequency_short" in metadata else None
    label = _metadata_text(metadata["frequency"]) if "frequency" in metadata else None
    if short is not None and short not in SUPPORTED_CADENCES:
        raise ValueError("Unsupported ALFRED source cadence")
    if label is not None and label not in _FREQUENCY_TO_POLICY:
        raise ValueError("Unsupported ALFRED provider frequency")
    return short, label


def _metadata_matches(metadata: Mapping[str, object], key: str, expected: object, message: str) -> None:
    if expected is None:
        return
    actual = metadata.get(key)
    if actual is not None and actual != expected:
        raise ValueError(message)


def _validate_cadence_policy(native_cadence: object, provider_frequency: object,
                             period_policy: object) -> None:
    cadence = _metadata_text(native_cadence)
    policy = _metadata_text(period_policy)
    if cadence not in SUPPORTED_CADENCES or policy not in _POLICY_CADENCE:
        raise ValueError("Unsupported ALFRED source cadence")
    if _POLICY_CADENCE[policy] != cadence:
        raise ValueError("ALFRED declaration cadence contradicts period policy")
    if provider_frequency is not None:
        label = _metadata_text(provider_frequency)
        if label not in _FREQUENCY_TO_POLICY:
            raise ValueError("Unsupported ALFRED provider frequency")
        if _FREQUENCY_TO_POLICY[label] != policy:
            raise ValueError("FRED metadata frequency contradicts ALFRED declaration")


def _policy_from_metadata(metadata: Mapping[str, object]) -> tuple[str, str, str]:
    short, label = _metadata_frequency(metadata)
    if label is not None and label in _FREQUENCY_TO_POLICY:
        policy = _FREQUENCY_TO_POLICY[label]
        cadence = _POLICY_CADENCE[policy]
        if short and short != cadence:
            raise ValueError("FRED metadata cadence contradicts frequency label")
        return _POLICY_CADENCE[policy], label, policy
    if short == "M":
        return "M", label or "Monthly", "calendar_month"
    if short == "D":
        return "D", label or "Daily", "observation_day"
    if short == "Q":
        return "Q", label or "Quarterly", "calendar_quarter"
    raise ValueError("Unsupported ALFRED source cadence")


def _policy_from_declaration(series_id: str, declaration: dict[object, object] | None,
                             metadata: Mapping[str, object]) -> tuple[str, str, str]:
    short, label = _metadata_frequency(metadata)
    _metadata_matches(metadata, "id", series_id, "FRED metadata id contradicts request")
    if declaration is None:
        return _policy_from_metadata(metadata)
    if declaration.get("id") != series_id:
        raise ValueError("ALFRED declaration id does not match request")
    cadence = declaration.get("native_cadence")
    policy = declaration.get("period_policy")
    provider_frequency = declaration.get("provider_frequency")
    _validate_cadence_policy(cadence, provider_frequency, policy)
    cadence = _metadata_text(cadence)
    policy = _metadata_text(policy)
    provider_frequency = _metadata_text(provider_frequency) if provider_frequency is not None else None
    _metadata_matches(metadata, "units", declaration.get("units"),
                      "FRED metadata units contradict ALFRED declaration")
    _metadata_matches(metadata, "seasonal_adjustment", declaration.get("seasonal_adjustment"),
                      "FRED metadata adjustment contradicts ALFRED declaration")
    if short and short != cadence:
        raise ValueError("FRED metadata cadence contradicts ALFRED declaration")
    if label and provider_frequency and label != provider_frequency:
        raise ValueError("FRED metadata frequency contradicts ALFRED declaration")
    if label is not None and label in _FREQUENCY_TO_POLICY and _FREQUENCY_TO_POLICY[label] != policy:
        raise ValueError("FRED metadata frequency contradicts ALFRED declaration")
    frequency = provider_frequency or label or next(
        name for name, declared_policy in _FREQUENCY_TO_POLICY.items() if declared_policy == policy)
    return cadence, frequency, policy


def _require_weekday(obs: pd.Timestamp, weekday: int, policy: str) -> None:
    if obs.weekday() != weekday:
        raise ValueError(f"ALFRED observation date does not match {policy}")


def alfred_interval(raw_date: str, period_policy: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    \"\"\"Return the declared inclusive economic interval for one raw ALFRED date.\"\"\"
    if type(period_policy) is not str or period_policy not in _POLICY_CADENCE:
        raise ValueError("Unsupported ALFRED period policy")
    raw = _date_string(raw_date, "date")
    obs = _pd_date(raw, "date")
    if period_policy == "calendar_month":
        if obs.day != 1:
            raise ValueError("ALFRED monthly observation date must be month start")
        return obs.to_period("M").start_time, obs + pd.offsets.MonthEnd(0)
    if period_policy == "month_end_sample":
        if obs.day != 1:
            raise ValueError("ALFRED monthly observation date must be month start")
        end = obs + pd.offsets.MonthEnd(0)
        return end, end
    if period_policy == "calendar_quarter":
        start = obs.to_period("Q").start_time
        if obs != start:
            raise ValueError("ALFRED quarterly observation date must be quarter start")
        return start, obs + pd.offsets.QuarterEnd(0)
    if period_policy == "observation_day":
        return obs, obs
    if period_policy == "week_ending_saturday":
        _require_weekday(obs, 5, period_policy)
        return obs - pd.Timedelta(days=6), obs
    if period_policy == "week_ending_friday":
        _require_weekday(obs, 4, period_policy)
        return obs - pd.Timedelta(days=6), obs
    if period_policy == "monday_point":
        _require_weekday(obs, 0, period_policy)
        return obs, obs
    raise ValueError("Unsupported ALFRED period policy")


def _clean_value(value: object) -> float:
    if type(value) not in (str, int, float) or not isinstance(value, (str, int, float)):
        raise ValueError("ALFRED observation value must be a numeric string or number")
    if value == "." or value is None:
        raise ValueError("ALFRED missing or withdrawn observation version is unsupported")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        pass
    else:
        if not math.isfinite(numeric):
            raise ValueError("ALFRED observation value is not finite")
        return numeric
    raise ValueError("ALFRED observation value is not numeric") from None


class _NormalizedRow(TypedDict):
    raw_date: str
    raw_realtime_start: str
    raw_realtime_end: str
    raw_start_date: date
    raw_end_date: date
    value: float | None
    missing: bool
    state: Literal["finite", "missing", "withdrawn"]
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    known_at: pd.Timestamp
    date: str
    realtime_start: str
    realtime_end: str
    raw_value: str | int | float | None


def _raw_evidence(row: _NormalizedRow, *, series_id: str) -> RawObservation:
    return {
        "series": series_id,
        "date": row["raw_date"],
        "realtime_start": row["raw_realtime_start"],
        "realtime_end": row["raw_realtime_end"],
        "value": row["raw_value"],
    }


def _date_provenance() -> dict[str, JSONValue]:
    return DateProvenance().to_dict()


def _empty_event_frame(series_id: str, raw_observations: list[RawObservation],
                       raw_missing: list[RawObservation],
                       tombstone_observations: list[RawMissingObservation], *,
                       native_cadence: str, provider_frequency: str,
                       period_policy: str) -> pd.DataFrame:
    frame = validate_events(pd.DataFrame(columns=list(EVENT_COLUMNS) + [
        "raw_date", "raw_realtime_start", "raw_realtime_end", "raw_value",
        "date", "realtime_start", "realtime_end",
        "native_cadence", "provider_frequency", "period_policy", "availability_convention",
    ]))
    frame.attrs["raw_observations"] = raw_observations
    frame.attrs["raw_missing_observations"] = raw_missing
    frame.attrs["tombstone_observations"] = tombstone_observations
    frame.attrs["date_provenance"] = _date_provenance()
    frame.attrs["frequencies"] = {series_id: native_cadence}
    frame.attrs["period_policies"] = {series_id: period_policy}
    frame.attrs["provider_frequencies"] = {series_id: provider_frequency}
    return attach_alfred_temporal_sidecar(
        frame, raw_missing, {series_id: period_policy},
        tombstone_observations=tombstone_observations)


def _normalized_observation_rows(series_id: str, observations: Iterable[Mapping[str, object]],
                                 *, native_cadence: str, provider_frequency: str,
                                 period_policy: str) -> list[_NormalizedRow]:
    _series_id(series_id)
    _metadata_text(provider_frequency)
    _validate_cadence_policy(native_cadence, provider_frequency, period_policy)
    raw_records: list[_NormalizedRow] = []
    raw_seen: dict[tuple[str, str, str], str | int | float | None] = {}
    for row in observations:
        if not _dictionary(row) or "value" not in row:
            raise ValueError("ALFRED observation row is malformed")
        raw_date = _date_string(row.get("date"), "date")
        raw_start = _date_string(row.get("realtime_start"), "realtime_start")
        raw_end = _date_string(row.get("realtime_end"), "realtime_end")
        raw_start_date = date.fromisoformat(raw_start)
        raw_end_date = date.fromisoformat(raw_end)
        if raw_start_date > raw_end_date:
            raise ValueError("ALFRED realtime validity interval is invalid")
        value = row.get("value")
        if value is not None and not isinstance(value, (str, int, float)):
            raise ValueError("ALFRED observation value must be a numeric string or number")
        raw_value = value
        missing = value is None or (type(value) is str and value == ".")
        numeric = None if missing else _clean_value(value)
        raw_key = (raw_date, raw_start, raw_end)
        if raw_key in raw_seen:
            if raw_seen[raw_key] != raw_value:
                raise ValueError("Conflicting ALFRED raw observation versions")
            raise ValueError("Duplicate ALFRED raw observation version")
        raw_seen[raw_key] = raw_value
        period_start, period_end = alfred_interval(raw_date, period_policy)
        try:
            known_at = _pd_date(raw_start, "realtime_start") + pd.Timedelta(days=1)
        except (ValueError, OverflowError):
            raise ValueError("ALFRED realtime_start is outside the supported timestamp range") from None
        raw_records.append({
            "raw_date": raw_date,
            "raw_realtime_start": raw_start,
            "raw_realtime_end": raw_end,
            "raw_start_date": raw_start_date,
            "raw_end_date": raw_end_date,
            "value": numeric,
            "missing": missing,
            "state": "missing" if missing else "finite",
            "period_start": period_start,
            "period_end": period_end,
            "known_at": known_at,
            "date": raw_date,
            "realtime_start": raw_start,
            "realtime_end": raw_end,
            "raw_value": raw_value,
        })
    return raw_records


def normalize_alfred_observations(series_id: str, observations: Iterable[Mapping[str, object]],
                                  *, native_cadence: str, provider_frequency: str,
                                  period_policy: str) -> pd.DataFrame:
    \"\"\"Convert ALFRED rows to finite events plus lossless raw evidence.

    Missing or withdrawn rows are retained in ``raw_missing_observations`` and
    participate in latest-as-of selection as tombstones. They never enter the
    finite six-column event contract.
    \"\"\"
    raw_records = _normalized_observation_rows(
        series_id, observations, native_cadence=native_cadence,
        provider_frequency=provider_frequency, period_policy=period_policy)
    return _events_from_normalized_rows(series_id, raw_records, native_cadence=native_cadence,
                                        provider_frequency=provider_frequency, period_policy=period_policy)


def _events_from_normalized_rows(series_id: str, raw_records: list[_NormalizedRow], *,
                                 native_cadence: str, provider_frequency: str,
                                 period_policy: str) -> pd.DataFrame:
    \"\"\"Build finite events while validating the complete version timeline.

    Every version, including a missing/withdrawn one, must form one contiguous
    non-overlapping validity sequence. A closed withdrawal must be followed by
    a later finite version; an open terminal withdrawal is retained as a
    permanent tombstone. Missing rows before the first finite version remain
    ordinary unavailable history.
    \"\"\"
    raw_observations = [_raw_evidence(row, series_id=series_id) for row in raw_records]
    raw_missing: list[RawObservation] = [
        _raw_evidence(row, series_id=series_id) for row in raw_records if row["missing"]
    ]
    if not raw_records:
        return _empty_event_frame(series_id, raw_observations, raw_missing, [],
                                  native_cadence=native_cadence,
                                  provider_frequency=provider_frequency,
                                  period_policy=period_policy)

    records: list[dict[str, object]] = []
    groups: dict[tuple[pd.Timestamp, pd.Timestamp], list[_NormalizedRow]] = {}
    for row in raw_records:
        groups.setdefault((row["period_start"], row["period_end"]), []).append(row)
    for (_period_start, _period_end), group in groups.items():
        ordered = sorted(group, key=lambda item: (item["raw_start_date"], item["raw_end_date"]))
        last_raw_end: date | None = None
        saw_valid = False
        last_valid_end: date | None = None
        last_row_missing = False
        for row in ordered:
            if last_raw_end is not None:
                if row["raw_start_date"] <= last_raw_end:
                    raise ValueError("ALFRED realtime validity intervals overlap")
                if row["raw_start_date"] != last_raw_end + timedelta(days=1):
                    raise ValueError("ALFRED realtime validity intervals must be contiguous")
            if row["missing"]:
                row["state"] = "withdrawn" if saw_valid else "missing"
                last_raw_end = row["raw_end_date"]
                last_row_missing = True
                continue
            saw_valid = True
            last_valid_end = row["raw_end_date"]
            last_raw_end = row["raw_end_date"]
            last_row_missing = False
            records.append({
                "series": series_id,
                "period_start": row["period_start"],
                "period_end": row["period_end"],
                "known_at": row["known_at"],
                "value": row["value"],
                "version": row["raw_realtime_start"],
                "raw_date": row["raw_date"],
                "raw_realtime_start": row["raw_realtime_start"],
                "raw_realtime_end": row["raw_realtime_end"],
                "date": row["date"],
                "realtime_start": row["realtime_start"],
                "realtime_end": row["realtime_end"],
                "raw_value": row["raw_value"],
                "native_cadence": native_cadence,
                "provider_frequency": provider_frequency,
                "period_policy": period_policy,
                "availability_convention": "alfred_realtime_start_next_day_utc",
            })
        if saw_valid:
            if last_row_missing:
                if last_raw_end != OPEN_REALTIME_END:
                    raise ValueError("ALFRED terminal withdrawal interval must be open")
            elif last_valid_end != OPEN_REALTIME_END:
                raise ValueError("ALFRED terminal finite realtime validity interval is unsupported")
    tombstone_observations: list[RawMissingObservation] = [
        {
            **_raw_evidence(row, series_id=series_id),
            "period_start": row["period_start"].date().isoformat(),
            "period_end": row["period_end"].date().isoformat(),
            "known_at": _known_at_text(row["known_at"]),
            "version": row["raw_realtime_start"],
            "state": cast(_MissingState, row["state"]),
        }
        for row in raw_records if row["missing"]
    ]
    if not records:
        return _empty_event_frame(series_id, raw_observations, raw_missing, tombstone_observations,
                                  native_cadence=native_cadence,
                                  provider_frequency=provider_frequency,
                                  period_policy=period_policy)
    frame = validate_events(pd.DataFrame(records))
    frame.attrs["raw_observations"] = raw_observations
    frame.attrs["raw_missing_observations"] = raw_missing
    frame.attrs["tombstone_observations"] = tombstone_observations
    frame.attrs["date_provenance"] = _date_provenance()
    frame.attrs["frequencies"] = {series_id: native_cadence}
    frame.attrs["period_policies"] = {series_id: period_policy}
    frame.attrs["provider_frequencies"] = {series_id: provider_frequency}
    return attach_alfred_temporal_sidecar(
        frame, raw_missing, {series_id: period_policy},
        tombstone_observations=tombstone_observations)


def normalize_alfred_source(series_id: str, observations: Iterable[Mapping[str, object]], *,
                            native_cadence: str, provider_frequency: str, period_policy: str,
                            ) -> tuple[pd.DataFrame, tuple[EconomicObservationV1, ...]]:
    \"\"\"Pure full-history normalization, including ordinary missing economic rows.

    Both views use the acquisition normalizer's row/interval/availability logic
    and history validation. Missing rows remain in the economic history and raw
    sidecar; post-finite missing rows become tombstones for latest-as-of views.
    Missing-only series have zero finite events. This does not assert usable
    coverage, provider authenticity or qualification.
    \"\"\"
    from abacus_core.provenance import EconomicObservationV1, SourceObservationV1
    from abacus_core.types import as_series_id
    rows = _normalized_observation_rows(series_id, observations, native_cadence=native_cadence,
                                        provider_frequency=provider_frequency, period_policy=period_policy)
    events = _events_from_normalized_rows(series_id, rows, native_cadence=native_cadence,
                                          provider_frequency=provider_frequency, period_policy=period_policy)
    sid = as_series_id(series_id)
    economic = tuple(EconomicObservationV1(
        SourceObservationV1(sid, row["raw_date"], row["raw_realtime_start"], row["raw_realtime_end"], row["raw_value"]),
        row["period_start"].date().isoformat(), row["period_end"].date().isoformat(), row["raw_realtime_start"],
        row["known_at"].isoformat(timespec="microseconds") + "Z", row["value"],
    ) for row in rows)
    return events, economic


def _metadata_row(payload: Mapping[str, JSONValue]) -> dict[str, JSONValue]:
    rows = payload.get("seriess")
    if type(rows) is not list or not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("FRED series metadata is malformed")
    row = rows[0]
    if type(row) is not dict or not isinstance(row, dict):
        raise ValueError("FRED series metadata is malformed")
    return row


def validate_alfred_metadata(series_id: str, payload: Mapping[str, JSONValue], *,
                             declaration: SeriesDeclaration) -> tuple[str, str, str]:
    \"\"\"Pure acquisition metadata/cadence checks against an explicit declaration.\"\"\"
    declarations = _declared_map([declaration])
    return _policy_from_declaration(_series_id(series_id), next(iter(declarations.values())), _metadata_row(payload))


def _fetch_series_metadata(client: AlfredClient, series_id: str, api_key: str,
                           options: FetchOptions) -> tuple[dict[str, JSONValue], ResponseReceipt]:
    params = dict(series_id=series_id, api_key=api_key, file_type="json")
    receipt = client._receipt("series", params, api_key, options)
    return _metadata_row(receipt.payload), receipt


_SECRET_FIELDS = {
    "apikey", "authorization", "proxyauthorization", "token", "accesstoken",
    "password", "secret", "cookie", "setcookie", "headers", "requestheaders",
}
_AUTH_TEXT = re.compile(
    r"(?:api[_-]?key|(?:access[_-]?)?token|authorization|password|secret)\\s*[:=]"
    r"|https?://[^/\\s]*@", re.IGNORECASE)


def _sensitive_text(value: str, api_key: str) -> bool:
    return bool((api_key and api_key in value) or _AUTH_TEXT.search(value))


def _evidence_copy(value: object, api_key: str, *,
                   _ancestors: frozenset[int] = frozenset()) -> JSONValue:
    \"\"\"Detach JSON evidence, omitting credentials and authenticated URL text.\"\"\"
    if id(value) in _ancestors:
        raise ValueError("FRED evidence must be finite JSON data")
    if _dictionary(value):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if type(key) is not str or not isinstance(key, str):
                raise ValueError("FRED evidence must have string field names")
            field = re.sub(r"[^a-z]", "", key.lower())
            if field not in _SECRET_FIELDS and not _sensitive_text(key, api_key):
                result[key] = _evidence_copy(item, api_key, _ancestors=_ancestors | {id(value)})
        return result
    if _list(value):
        return [_evidence_copy(item, api_key, _ancestors=_ancestors | {id(value)}) for item in value]
    if type(value) is str and isinstance(value, str):
        return "[redacted]" if _sensitive_text(value, api_key) else value
    if value is None or (type(value) in (bool, int) and isinstance(value, (bool, int))):
        return value
    if type(value) is float and isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("FRED evidence must be finite JSON data")


def _evidence_object(value: object, api_key: str) -> dict[str, JSONValue]:
    copied = _evidence_copy(value, api_key)
    if not isinstance(copied, dict):
        raise ValueError("FRED evidence must be an object")
    return copied


def _page_integer(value: object, field: str) -> int:
    if type(value) is int and isinstance(value, int) and value >= 0:
        return value
    if type(value) is str and isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value.strip()):
        try:
            return int(value)
        except ValueError:
            pass
    raise ValueError(f"FRED observations page {field} is malformed") from None


def _page_count(payload: Mapping[str, object]) -> int:
    if "count" not in payload:
        raise ValueError("FRED observations page is missing count")
    return _page_integer(payload["count"], "count")


def _page_rows(payload: Mapping[str, JSONValue]) -> list[dict[str, JSONValue]]:
    rows = payload.get("observations")
    if type(rows) is not list or not isinstance(rows, list):
        raise ValueError("FRED observations page is malformed")
    result = []
    for row in rows:
        if type(row) is not dict or not isinstance(row, dict) or "value" not in row:
            raise ValueError("FRED observations page is malformed")
        result.append(row)
    return result


def validate_alfred_page(payload: Mapping[str, JSONValue], *, offset: int, page_limit: int,
                         expected_count: int | None = None) -> tuple[int, list[dict[str, JSONValue]]]:
    \"\"\"Pure acquisition page checks; caller checks interpage duplicates and scope.

    Returned rows are detached. Missing optional response offsets/limits keep
    the client's existing semantics; request scope and total counts remain bound.
    \"\"\"
    if (type(offset) is not int or offset < 0 or type(page_limit) is not int or not 1 <= page_limit <= FRED_PAGE_LIMIT
            or (expected_count is not None and (type(expected_count) is not int or expected_count < 0))):
        raise ValueError("ALFRED page bounds must be nonnegative integer counts and a supported page limit")
    count = _page_count(payload)
    if expected_count is not None and count != expected_count:
        raise ValueError("FRED archive changed during pagination; retry whole fetch")
    page = _page_rows(payload)
    if "offset" in payload and _page_integer(payload["offset"], "offset") != offset:
        raise ValueError("FRED observations page offset contradicts request")
    limit = _page_integer(payload["limit"], "limit") if "limit" in payload else page_limit
    if not 1 <= limit <= page_limit or len(page) > limit:
        raise ValueError("FRED observations page exceeds requested page limit")
    if not page and offset < count:
        raise ValueError("Incomplete FRED release pagination")
    if offset + len(page) > count:
        raise ValueError("FRED response count mismatch")
    from copy import deepcopy
    return count, deepcopy(page)


def _fetch_observations(client: AlfredClient, series_id: str, api_key: str,
                        start: str, end: str, options: FetchOptions,
                        ) -> tuple[list[dict[str, JSONValue]], list[ResponseReceipt]]:
    \"\"\"Check complete counts and raw identities; no atomic-source guarantee.

    Distinct rows mutating between pages without changing the total count cannot
    be detected by count/offset checks. Later qualification must cross-check them.
    \"\"\"
    offset = 0
    expected = None
    rows: list[dict[str, JSONValue]] = []
    pages: list[ResponseReceipt] = []
    seen: set[tuple[str, ...]] = set()
    page_limit = options.page_limit
    while True:
        params: dict[str, str | int] = dict(series_id=series_id, api_key=api_key, file_type="json",
                      observation_start=start, observation_end=end,
                      realtime_start=FRED_REALTIME_START, realtime_end=FRED_REALTIME_END,
                      output_type=FRED_OUTPUT_TYPE_ALL_VINTAGES, limit=page_limit,
                      offset=offset, sort_order="asc")
        receipt = client._receipt("series/observations", params, api_key, options)
        payload = receipt.payload
        count, page = validate_alfred_page(payload, offset=offset, page_limit=page_limit, expected_count=expected)
        expected = count
        for row in page:
            identity = tuple(_date_string(row.get(key), key) for key in ("date", "realtime_start"))
            if identity in seen:
                raise ValueError("Duplicate or conflicting ALFRED raw observation version during pagination")
            seen.add(identity)
        rows.extend(page)
        pages.append(receipt)
        offset += len(page)
        if offset == count:
            break
    return rows, pages


def _acquire(client: AlfredClient, series_ids: Iterable[str], start: str, end: str,
             as_of: object, declarations: Iterable[Mapping[str, object]] | None,
             options: FetchOptions) -> AcquisitionResult:
    \"\"\"Fetch ALFRED vintages for series and return validated event rows.

    ``as_of`` snapshots remain intentionally unsupported here; callers should
    load the full archive once and use ``events_asof`` for origin snapshots.

    ``attrs['alfred_acquisition']`` stores per-series metadata and successful
    observation pages, each with a sanitized request scope and actual UTC
    retrieval time. Responses are detached JSON copies with credential fields
    and authenticated URL text redacted. Raw missing rows remain in attrs even
    though only finite values enter the event frame. Retrieval is not release.
    \"\"\"
    if as_of is not None:
        raise ValueError("Fold snapshots are unsupported; load all actual release records")
    start = _date_string(start, "observation_start")
    end = _date_string(end, "observation_end")
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Observation start must not exceed end")
    _validate_fetch_options(timeout=options.timeout, retries=options.retries, page_limit=options.page_limit)
    if isinstance(series_ids, (str, bytes)):
        raise ValueError("ALFRED series ids must be a collection of identifiers")
    ids = [_series_id(item) for item in series_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate ALFRED requested series id")
    declaration_by_id = _declared_map(declarations)
    if declarations is not None and any(sid not in declaration_by_id for sid in ids):
        raise ValueError("ALFRED declaration is missing a requested series id")
    api_key = _key_from(client._key_provider) if ids else ""
    records: list[pd.DataFrame] = []
    acquisitions: list[SeriesAcquisition] = []
    acquisition: dict[str, JSONValue] = {}
    raw_observations: list[RawObservation] = []
    raw_missing: list[RawObservation] = []
    tombstone_observations: list[RawMissingObservation] = []
    frequencies: dict[str, str] = {}
    period_policies: dict[str, str] = {}
    provider_frequencies: dict[str, str] = {}
    for sid in ids:
        metadata, metadata_evidence = _fetch_series_metadata(
            client, sid, api_key, options)
        cadence, provider_frequency, period_policy = _policy_from_declaration(
            sid, declaration_by_id.get(sid), metadata)
        observations, pages = _fetch_observations(
            client, sid, api_key, start, end, options)
        events = normalize_alfred_observations(
            sid, observations, native_cadence=cadence,
            provider_frequency=provider_frequency, period_policy=period_policy)
        if events.empty:
            raise ValueError("ALFRED release archive has no usable observations")
        records.append(events)
        acquisitions.append(SeriesAcquisition(sid, metadata_evidence, tuple(pages)))
        acquisition[sid] = {"metadata": metadata_evidence.legacy_evidence(),
                            "observation_pages": [page.legacy_evidence() for page in pages]}
        raw_observations.extend(events.attrs["raw_observations"])
        raw_missing.extend(events.attrs["raw_missing_observations"])
        tombstone_observations.extend(events.attrs["tombstone_observations"])
        frequencies[sid] = cadence
        period_policies[sid] = period_policy
        provider_frequencies[sid] = provider_frequency
    if not records:
        result = validate_events(pd.DataFrame(columns=EVENT_COLUMNS))
    else:
        result = validate_events(pd.concat(records, ignore_index=True, sort=False))
    result.attrs["frequencies"] = frequencies
    result.attrs["period_policies"] = period_policies
    result.attrs["provider_frequencies"] = provider_frequencies
    result.attrs["alfred_acquisition"] = acquisition
    result.attrs["raw_observations"] = raw_observations
    result.attrs["raw_missing_observations"] = raw_missing
    result.attrs["tombstone_observations"] = tombstone_observations
    result.attrs["date_provenance"] = _date_provenance()
    result = attach_alfred_temporal_sidecar(
        result, raw_missing, period_policies,
        tombstone_observations=tombstone_observations)
    provenance: dict[str, JSONValue] = {
        "provider": "ALFRED/FRED",
        "observation_start": start,
        "observation_end": end,
        "realtime_start": FRED_REALTIME_START,
        "realtime_end": FRED_REALTIME_END,
        "output_type": FRED_OUTPUT_TYPE_ALL_VINTAGES,
        "raw_fields": ["date", "realtime_start", "realtime_end"],
        "effective_known_at": "realtime_start + 1 calendar day at 00:00 UTC",
        "pagination_limitation": "same-count distinct-row mutations between pages are not detectable",
    }
    result.attrs["alfred_provenance"] = provenance
    return AcquisitionResult(
        result, raw_observations, raw_missing, tuple(acquisitions), provenance,
        tombstone_observations=tombstone_observations)


def load_series_config(project_root: ResourceRoot | None = None) -> tuple[SeriesRegistry, SeriesContract]:
    \"\"\"Lazily load the central configuration authority; never load it at import.\"\"\"
    from abacus_core.series import load_series_config as load
    return load(project_root)


def selected_series(registry: SeriesRegistry, contract: SeriesContract,
                    purpose: SelectionPurpose = "model_v1") -> list[SeriesDeclaration]:
    \"\"\"Use the central selection authority for an already validated configuration.\"\"\"
    from abacus_core.series import selected_series as select
    return select(registry, contract, purpose)


def build_macro_frame_from_config(project_root: ResourceRoot, start: str, end: str,
                                  purpose: SelectionPurpose = "model_v1",
                                  **kwargs: Unpack[LegacyFetchKwargs]) -> pd.DataFrame:
    \"\"\"Load validated Wave-A declarations and fetch their ALFRED event histories.\"\"\"
    registry, contract = _configuration_call(lambda: load_series_config(project_root))
    declarations = _configuration_call(lambda: selected_series(registry, contract, purpose))
    return build_macro_frame([row["id"] for row in declarations], start, end,
                             declarations=declarations, **kwargs)


class AlfredClient:
    \"\"\"Acquire archives using injected HTTP/key/UTC time, with no constructor I/O.

    The optional legacy callable preserves JSON-only responses and positional
    transport calls. Ordinary clients use HTTPTransport and strict entity-byte
    decoding. Same-count distinct-row page mutations remain undetectable.
    \"\"\"

    def __init__(self, transport: HTTPTransport | None = None,
                 key_provider: KeyProvider | None = None, clock: UTCClock | None = None,
                 *, legacy_transport: LegacyTransport | None = None) -> None:
        if transport is not None and legacy_transport is not None:
            raise ValueError("Supply either HTTPTransport or legacy transport")
        self._transport = transport
        self._legacy_transport = legacy_transport
        self._key_provider = key_provider if key_provider is not None else _read_fred_key
        self._clock = clock if clock is not None else utc_now

    def _receipt(self, endpoint: str, params: QueryParams, api_key: str,
                 options: FetchOptions) -> ResponseReceipt:
        http = self._transport
        if http is None and self._legacy_transport is None:
            from abacus_core.transport import RequestsTransport
            http = RequestsTransport()
        fetched = _fetch_json(endpoint, params, timeout=options.timeout, retries=options.retries,
                              http=http, legacy=self._legacy_transport)
        retrieved = _retrieval_time(self._clock)
        scope = RequestScope(_safe_endpoint(endpoint), _evidence_object(dict(params), api_key))
        payload = _evidence_object(fetched.payload, api_key)
        raw = fetched.entity_bytes
        if raw is None:
            return ResponseReceipt(scope, retrieved, fetched.status_code,
                                   "unavailable_legacy_json", None, payload)
        if payload != fetched.payload or _sensitive_text(raw.decode("utf-8"), api_key):
            return ResponseReceipt(scope, retrieved, fetched.status_code,
                                   "withheld_sensitive_entity", None, payload)
        return ResponseReceipt(scope, retrieved, fetched.status_code, "http_entity_bytes", raw, payload)

    def acquire(self, series_ids: Iterable[str], start: str, end: str, *,
                declarations: Iterable[Mapping[str, object]] | None = None,
                as_of: object = None, options: FetchOptions | None = None) -> AcquisitionResult:
        \"\"\"Return finite events and detached evidence; no partial/fallback result.\"\"\"
        bounds = options if options is not None else FetchOptions(
            timeout=FRED_TIMEOUT_SECONDS, retries=FRED_RETRIES, page_limit=FRED_PAGE_LIMIT)
        return _acquire(self, series_ids, start, end, as_of, declarations, bounds)

    def acquire_from_config(self, project_root: ResourceRoot, start: str, end: str,
                            purpose: SelectionPurpose = "model_v1", *,
                            options: FetchOptions | None = None,
                            evidence_documents: Mapping[str, str] | None = None) -> AcquisitionResult:
        \"\"\"Load typed declarations through the single configuration authority.\"\"\"
        from abacus_core.series import load_series_config, selected_series
        registry, contract = _configuration_call(
            lambda: load_series_config(project_root, evidence_documents=evidence_documents))
        declarations = _configuration_call(lambda: selected_series(registry, contract, purpose))
        return self.acquire([row["id"] for row in declarations], start, end,
                            declarations=declarations, options=options)

    def acquire_configured(self, registry: SeriesRegistry, contract: SeriesContract,
                           start: str, end: str, purpose: SelectionPurpose = "model_v1", *,
                           project_root: ResourceRoot | None = None,
                           evidence_documents: Mapping[str, str] | None = None,
                           options: FetchOptions | None = None) -> AcquisitionResult:
        \"\"\"Validate supplied config/evidence without discovering a checkout.\"\"\"
        from abacus_core.series import selected_series, validate_series_config
        _configuration_call(lambda: validate_series_config(
            registry, contract, project_root=project_root, evidence_documents=evidence_documents))
        declarations = _configuration_call(lambda: selected_series(registry, contract, purpose))
        return self.acquire([row["id"] for row in declarations], start, end,
                            declarations=declarations, options=options)

    def acquire_request(self, request: AcquisitionRequestV1, *,
                        declarations: Iterable[SeriesDeclaration]) -> AcquisitionResult:
        \"\"\"Accept an explicitly validated optional envelope; no contract import.\"\"\"
        if request.realtime_start != FRED_REALTIME_START or request.realtime_end != FRED_REALTIME_END:
            raise ValueError("ALFRED acquisition requires the full realtime archive bounds")
        return self.acquire(request.series_ids, request.observation_start, request.observation_end,
                            declarations=declarations, options=request.options)


def build_macro_frame(series_ids: Iterable[str], start: str, end: str, as_of: object = None, *,
                      declarations: Iterable[Mapping[str, object]] | None = None,
                      transport: LegacyTransport | None = None,
                      timeout: float = FRED_TIMEOUT_SECONDS, retries: int = FRED_RETRIES,
                      page_limit: int = FRED_PAGE_LIMIT,
                      key_provider: KeyProvider | None = None, clock: UTCClock | None = None) -> pd.DataFrame:
    \"\"\"Legacy frame API; explicit providers are additive keyword-only seams.

    Defaults are forwarded from the legacy constants, independently of the
    foundation FetchOptions defaults. The client exposes receipts outside attrs.
    \"\"\"
    # Preserve the original validation order and error text before dependencies.
    if as_of is not None:
        raise ValueError("Fold snapshots are unsupported; load all actual release records")
    start = _date_string(start, "observation_start")
    end = _date_string(end, "observation_end")
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Observation start must not exceed end")
    _validate_fetch_options(timeout=timeout, retries=retries, page_limit=page_limit)
    request = transport if transport is not None else _requests_get

    def legacy_request(url: str, params: QueryParams, _timeout: float) -> LegacyResponse:
        # FetchOptions normalizes seconds to float. Legacy callables received
        # the caller's original numeric value, including the integer default.
        return request(url, params, timeout)

    client = AlfredClient(key_provider=key_provider, clock=clock,
                           legacy_transport=legacy_request)
    return client.acquire(series_ids, start, end, declarations=declarations,
                           options=FetchOptions(timeout, retries, page_limit)).events
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/alfred_types.py"] = """\
\"\"\"Detached ALFRED acquisition snapshots, without credentials or cache identities.

Containers and frames are copied on entry and on public access. Frozen records
alone do not make pandas/JSON immutable: private storage is owned by the record,
and each public mutable view belongs to its caller. Event object cells contain
validated scalar dates/strings/numbers; frame attrs are explicitly deep-copied.
\"\"\"
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, TypedDict

import pandas as pd

from abacus_core.types import JSONValue

__all__ = ["RequestScope", "ResponseReceipt", "SeriesAcquisition", "DateProvenance",
           "RawObservation", "RawMissingObservation", "AcquisitionResult"]


class RawObservation(TypedDict):
    series: str
    date: str
    realtime_start: str
    realtime_end: str
    value: str | int | float | None


class RawMissingObservation(TypedDict):
    \"\"\"A raw ALFRED missing row plus its explicit temporal interpretation.

    The provider fields remain byte-for-byte date/value text.  The additional
    fields are derived by the normalizer and make a missing row a first-class
    version record without changing the finite six-column event frame.
    \"\"\"

    series: str
    date: str
    realtime_start: str
    realtime_end: str
    value: str | int | float | None
    period_start: str
    period_end: str
    known_at: str
    version: str
    state: Literal["missing", "withdrawn"]


@dataclass(frozen=True, slots=True)
class DateProvenance:
    raw_realtime_start_source: str = "ALFRED date-only realtime_start"
    precision: Literal["day"] = "day"
    known_at_policy: str = "realtime_start + 1 calendar day at 00:00 UTC"
    verified_source_release_timestamp: None = None
    verified_source_release_timestamp_status: Literal["absent_unverified"] = "absent_unverified"
    scoring_truth_policy: str = "earliest supplied archive, not certified original release"

    def to_dict(self) -> dict[str, JSONValue]:
        return {"raw_realtime_start_source": self.raw_realtime_start_source,
                "precision": self.precision, "known_at_policy": self.known_at_policy,
                "verified_source_release_timestamp": self.verified_source_release_timestamp,
                "verified_source_release_timestamp_status": self.verified_source_release_timestamp_status,
                "scoring_truth_policy": self.scoring_truth_policy}


@dataclass(frozen=True, slots=True, init=False)
class RequestScope:
    endpoint: str
    _params: dict[str, JSONValue] = field(repr=False)

    def __init__(self, endpoint: str, params: dict[str, JSONValue]) -> None:
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "_params", deepcopy(params))

    @property
    def params(self) -> dict[str, JSONValue]:
        return deepcopy(self._params)

    def to_dict(self) -> dict[str, JSONValue]:
        return {"endpoint": self.endpoint, "params": self.params}


@dataclass(frozen=True, slots=True, init=False)
class ResponseReceipt:
    \"\"\"A successful response, with source-byte availability explicitly recorded.

    entity_bytes are decoded HTTP entity bytes, not compressed wire bytes. They
    are retained exactly only if safe to carry. Sensitive bodies are withheld,
    never redacted/re-encoded and labeled original. JSON-only legacy responses
    have no entity bytes. payload is always the detached, sanitized JSON view.
    This is evidence of retrieval, not an atomic-source or release certificate.
    \"\"\"

    scope: RequestScope
    retrieved_at_utc: datetime
    status_code: int | None
    body_kind: Literal["http_entity_bytes", "unavailable_legacy_json", "withheld_sensitive_entity"]
    entity_bytes: bytes | None = field(repr=False)
    _payload: dict[str, JSONValue] = field(repr=False)

    def __init__(
        self, scope: RequestScope, retrieved_at_utc: datetime, status_code: int | None,
        body_kind: Literal["http_entity_bytes", "unavailable_legacy_json", "withheld_sensitive_entity"],
        entity_bytes: bytes | None, payload: dict[str, JSONValue],
    ) -> None:
        if (body_kind == "http_entity_bytes") != (entity_bytes is not None):
            raise ValueError("Receipt byte availability contradicts body kind")
        object.__setattr__(self, "scope", deepcopy(scope))
        object.__setattr__(self, "retrieved_at_utc", retrieved_at_utc)
        object.__setattr__(self, "status_code", status_code)
        object.__setattr__(self, "body_kind", body_kind)
        object.__setattr__(self, "entity_bytes", entity_bytes)
        object.__setattr__(self, "_payload", deepcopy(payload))

    @property
    def payload(self) -> dict[str, JSONValue]:
        return deepcopy(self._payload)

    def legacy_evidence(self) -> dict[str, JSONValue]:
        \"\"\"The original attrs JSON schema, with no byte objects added to it.\"\"\"
        return {"retrieved_at_utc": self.retrieved_at_utc.isoformat(),
                "request_scope": self.scope.to_dict(), "response": self.payload}


@dataclass(frozen=True, slots=True)
class SeriesAcquisition:
    series_id: str
    metadata: ResponseReceipt
    observation_pages: tuple[ResponseReceipt, ...]


@dataclass(frozen=True, slots=True, init=False)
class AcquisitionResult:
    \"\"\"Finite events and durable source evidence with caller-owned copy views.

    Created by AlfredClient after the canonical event validator. Editing a
    returned frame, attrs, raw row, tombstone row, metadata payload or scope
    never edits this snapshot or another view. ``raw_missing_observations``
    preserves the raw five-field provider evidence; ``tombstone_events`` adds
    derived period timing, known-at, version and state fields. No credential,
    transport or client is retained.
    \"\"\"

    _events: pd.DataFrame = field(repr=False, compare=False)
    _raw_observations: tuple[RawObservation, ...] = field(repr=False)
    _raw_missing: tuple[RawObservation, ...] = field(repr=False)
    _tombstones: tuple[RawMissingObservation, ...] = field(repr=False)
    acquisitions: tuple[SeriesAcquisition, ...]
    date_provenance: DateProvenance
    _provenance: dict[str, JSONValue] = field(repr=False)

    def __init__(
        self, events: pd.DataFrame, raw_observations: list[RawObservation],
        raw_missing_observations: list[RawObservation],
        acquisitions: tuple[SeriesAcquisition, ...], provenance: dict[str, JSONValue],
        *, tombstone_observations: list[RawMissingObservation] | None = None,
    ) -> None:
        frame = events.copy(deep=True)
        frame.attrs = deepcopy(events.attrs)
        object.__setattr__(self, "_events", frame)
        object.__setattr__(self, "_raw_observations", tuple(deepcopy(raw_observations)))
        object.__setattr__(self, "_raw_missing", tuple(deepcopy(raw_missing_observations)))
        object.__setattr__(self, "_tombstones", tuple(deepcopy(tombstone_observations or [])))
        object.__setattr__(self, "acquisitions", deepcopy(acquisitions))
        object.__setattr__(self, "date_provenance", DateProvenance())
        object.__setattr__(self, "_provenance", deepcopy(provenance))

    @property
    def events(self) -> pd.DataFrame:
        frame = self._events.copy(deep=True)
        frame.attrs = deepcopy(self._events.attrs)
        return frame

    @property
    def raw_observations(self) -> tuple[RawObservation, ...]:
        return deepcopy(self._raw_observations)

    @property
    def raw_missing_observations(self) -> tuple[RawObservation, ...]:
        return deepcopy(self._raw_missing)

    @property
    def tombstone_events(self) -> tuple[RawMissingObservation, ...]:
        \"\"\"Detached missing/withdrawn version records with derived timing.\"\"\"
        return deepcopy(self._tombstones)

    @property
    def provenance(self) -> dict[str, JSONValue]:
        return deepcopy(self._provenance)

    @property
    def receipts(self) -> tuple[ResponseReceipt, ...]:
        return tuple(receipt for item in self.acquisitions
                     for receipt in (item.metadata, *item.observation_pages))
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/alignment.py"] = """\
\"\"\"Release-aware alignment of validated event records onto a monthly grid.

The module is deliberately data-only.  It consumes the shared event contract,
selects versions with :func:`abacus_core.temporal.events_asof`, and then applies
the declared economic-period aggregation.  It never fetches, fills, imputes, or
uses a later release to repair an earlier origin.
\"\"\"
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pandas as pd

from .temporal import DateLike, events_asof, validate_events

__all__ = ["AlignmentError", "AlignmentPolicy", "ALIGNMENT_COLUMNS", "align_monthly"]

Cadence = Literal["M", "D", "W", "Q"]
Mode = Literal["passthrough", "last_released", "last", "mean", "sum"]
CrossMonthWeek = Literal["not_applicable", "point_date", "exclude", "end_date"]

ALIGNMENT_COLUMNS: tuple[str, ...] = (
    "origin", "series", "period_start", "period_end", "known_at", "version", "value",
    "missing", "economic_period_age_days", "release_age_days", "observed_count",
    "observed_span_days", "aggregation_mode", "coverage",
)
_COVERAGE = "observed_count_and_span_not_assumed_completeness"
_PERIODS_BY_CADENCE: dict[Cadence, frozenset[str]] = {
    "M": frozenset({"calendar_month", "month_end_sample"}),
    "D": frozenset({"observation_day"}),
    "W": frozenset({"week_ending_saturday", "week_ending_friday", "monday_point"}),
    "Q": frozenset({"calendar_quarter"}),
}


class AlignmentError(ValueError):
    \"\"\"A source, policy, or monthly-origin contract cannot be satisfied.\"\"\"


@dataclass(frozen=True, slots=True)
class AlignmentPolicy:
    \"\"\"One validated source declaration for monthly alignment.

    The registry validator is the normal boundary for production declarations;
    this small immutable value object gives notebook and app callers a typed
    composable contract without making pandas rows or JSON mutable policy.
    \"\"\"

    series: str
    native_cadence: Cadence
    mode: Mode
    period_policy: str
    partial_month_policy: Literal["completed_months_only"] = "completed_months_only"
    cross_month_week: CrossMonthWeek = "not_applicable"

    def __post_init__(self) -> None:
        if type(self.series) is not str or not self.series:
            raise AlignmentError("Alignment series must be a nonempty identifier")
        if self.native_cadence not in _PERIODS_BY_CADENCE:
            raise AlignmentError("Unsupported alignment cadence")
        if self.period_policy not in _PERIODS_BY_CADENCE[self.native_cadence]:
            raise AlignmentError("Alignment period policy contradicts cadence")
        if self.partial_month_policy != "completed_months_only":
            raise AlignmentError("Only completed economic months are supported")
        allowed: dict[Cadence, frozenset[Mode]] = {
            "M": frozenset({"passthrough"}),
            "Q": frozenset({"last_released"}),
            "D": frozenset({"last", "mean", "sum"}),
            "W": frozenset({"last", "mean", "sum"}),
        }
        if self.mode not in allowed[self.native_cadence]:
            raise AlignmentError("Alignment mode contradicts cadence")
        if self.native_cadence != "W" and self.cross_month_week != "not_applicable":
            raise AlignmentError("Cross-month week policy applies only to weekly sources")
        if self.native_cadence == "W" and self.cross_month_week == "not_applicable":
            raise AlignmentError("Weekly alignment requires a cross-month policy")
        if self.native_cadence == "W" and self.period_policy == "monday_point" \\
                and self.cross_month_week != "point_date":
            raise AlignmentError("Point weekly samples require point_date assignment")


def _timestamp(value: object, label: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(cast(DateLike, value))
    except (TypeError, ValueError) as error:
        raise AlignmentError(f"Invalid {label}") from error
    if pd.isna(result):
        raise AlignmentError(f"Invalid {label}")
    if result.tzinfo is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


def _origins(values: Sequence[DateLike]) -> list[pd.Timestamp]:
    result = [_timestamp(value, "monthly origin") for value in values]
    if not result:
        raise AlignmentError("At least one monthly origin is required")
    if any(value != value.normalize() or value.day != value.days_in_month for value in result):
        raise AlignmentError("Origins must be midnight month-end dates")
    if len(set(result)) != len(result) or result != sorted(result):
        raise AlignmentError("Origins must be unique and increasing")
    return result


def _month_bounds(origin: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = origin.replace(day=1)
    return start, origin


def _empty_row(origin: pd.Timestamp, policy: AlignmentPolicy) -> dict[str, object]:
    month_start, month_end = _month_bounds(origin)
    period_start: object = month_start
    period_end: object = month_end
    if policy.native_cadence == "Q":
        period_start = pd.NaT
        period_end = pd.NaT
    return {
        "origin": origin, "series": policy.series, "period_start": period_start,
        "period_end": period_end, "known_at": pd.NaT, "version": "", "value": np.nan,
        "missing": True, "economic_period_age_days": np.nan, "release_age_days": np.nan,
        "observed_count": 0, "observed_span_days": 0, "aggregation_mode": policy.mode,
        "coverage": _COVERAGE,
    }


def _age(origin: pd.Timestamp, period_end: pd.Timestamp, known_at: pd.Timestamp) -> tuple[int, int]:
    return (origin - period_end).days, (origin - known_at).days


def _single_row(origin: pd.Timestamp, policy: AlignmentPolicy, row: pd.Series[float], *,
                count: int = 1, span: int | None = None) -> dict[str, object]:
    period_start = _timestamp(cast(DateLike, row["period_start"]), "event period start")
    period_end = _timestamp(cast(DateLike, row["period_end"]), "event period end")
    known_at = _timestamp(cast(DateLike, row["known_at"]), "event availability")
    economic_age, release_age = _age(origin, period_end, known_at)
    observed_span = (period_end - period_start).days + 1 if span is None else span
    return {
        "origin": origin, "series": policy.series, "period_start": period_start,
        "period_end": period_end, "known_at": known_at, "version": str(row["version"]),
        "value": float(row["value"]), "missing": False,
        "economic_period_age_days": economic_age, "release_age_days": release_age,
        "observed_count": count, "observed_span_days": observed_span,
        "aggregation_mode": policy.mode, "coverage": _COVERAGE,
    }


def _monthly(snapshot: pd.DataFrame, origin: pd.Timestamp, policy: AlignmentPolicy) -> dict[str, object]:
    start, end = _month_bounds(origin)
    if policy.period_policy == "month_end_sample":
        start = end
    candidates = snapshot.loc[
        (snapshot["series"] == policy.series)
        & (snapshot["period_start"] == start)
        & (snapshot["period_end"] == end)
    ]
    if len(candidates) > 1:
        raise AlignmentError("Multiple monthly events match one origin")
    if candidates.empty:
        return _empty_row(origin, policy)
    return _single_row(origin, policy, candidates.iloc[0])


def _quarterly(snapshot: pd.DataFrame, origin: pd.Timestamp,
               policy: AlignmentPolicy) -> dict[str, object]:
    candidates = snapshot.loc[
        (snapshot["series"] == policy.series) & (snapshot["period_end"] <= origin)
    ].sort_values(["period_end", "period_start", "known_at", "version"])
    if candidates.empty:
        return _empty_row(origin, policy)
    return _single_row(origin, policy, candidates.iloc[-1])


def _weekly_or_daily(snapshot: pd.DataFrame, origin: pd.Timestamp,
                     policy: AlignmentPolicy) -> dict[str, object]:
    month_start, month_end = _month_bounds(origin)
    source = snapshot.loc[
        (snapshot["series"] == policy.series)
        & (snapshot["period_end"] <= origin)
    ]
    if policy.native_cadence == "D":
        source = source.loc[
            (source["period_start"] >= month_start) & (source["period_end"] <= month_end)
        ]
    elif policy.cross_month_week == "exclude":
        source = source.loc[
            (source["period_start"] >= month_start) & (source["period_end"] <= month_end)
        ]
    elif policy.cross_month_week == "point_date":
        source = source.loc[
            (source["period_start"] == source["period_end"])
            & source["period_end"].between(month_start, month_end)
        ]
    elif policy.cross_month_week == "end_date":
        source = source.loc[source["period_end"].between(month_start, month_end)]
    if source.empty:
        return _empty_row(origin, policy)
    source = source.sort_values(["period_end", "period_start", "known_at", "version"])
    if policy.mode == "last":
        return _single_row(origin, policy, source.iloc[-1])
    values = pd.to_numeric(source["value"], errors="raise").astype(float)
    value = float(values.mean() if policy.mode == "mean" else values.sum())
    starts = pd.to_datetime(source["period_start"], errors="raise")
    ends = pd.to_datetime(source["period_end"], errors="raise")
    known = pd.to_datetime(source["known_at"], errors="raise")
    period_start = starts.min()
    period_end = ends.max()
    known_at = known.max()
    versions = "|".join(sorted(str(item) for item in source["version"].tolist()))
    observed_span = (period_end - period_start).days + 1
    economic_age, release_age = _age(origin, period_end, known_at)
    return {
        "origin": origin, "series": policy.series, "period_start": period_start,
        "period_end": period_end, "known_at": known_at, "version": versions,
        "value": value, "missing": False, "economic_period_age_days": economic_age,
        "release_age_days": release_age, "observed_count": len(source),
        "observed_span_days": observed_span, "aggregation_mode": policy.mode,
        "coverage": _COVERAGE,
    }


def _row_for(snapshot: pd.DataFrame, origin: pd.Timestamp,
             policy: AlignmentPolicy) -> dict[str, object]:
    if policy.native_cadence == "M":
        return _monthly(snapshot, origin, policy)
    if policy.native_cadence == "Q":
        return _quarterly(snapshot, origin, policy)
    return _weekly_or_daily(snapshot, origin, policy)


def align_monthly(events: pd.DataFrame, origins: Sequence[DateLike],
                  policies: Mapping[str, AlignmentPolicy]) -> pd.DataFrame:
    \"\"\"Align validated source events to each completed monthly origin.

    Versions are selected before high-frequency aggregation.  Consequently a
    correction released after an origin cannot change that origin's aggregate.
    The returned table has one row per origin and policy, including explicit
    missing rows, and never claims that observed spans are complete coverage.
    \"\"\"
    if not isinstance(policies, Mapping) or not policies:
        raise AlignmentError("At least one alignment policy is required")
    normalized: dict[str, AlignmentPolicy] = {}
    for key, policy in policies.items():
        if type(key) is not str or not isinstance(policy, AlignmentPolicy):
            raise AlignmentError("Policies must map identifiers to AlignmentPolicy values")
        if key != policy.series or key in normalized:
            raise AlignmentError("Policy keys must match unique series identifiers")
        normalized[key] = policy
    grid = _origins(origins)
    frame = validate_events(events)
    rows: list[dict[str, object]] = []
    for origin in grid:
        snapshot = events_asof(frame, origin)
        for policy in normalized.values():
            rows.append(_row_for(snapshot, origin, policy))
    result = pd.DataFrame.from_records(rows, columns=list(ALIGNMENT_COLUMNS))
    result.attrs = {
        key: deepcopy(events.attrs[key])
        for key in ("date_provenance", "raw_observations", "raw_missing_observations",
                    "frequencies", "period_policies", "provider_frequencies")
        if key in events.attrs
    }
    result.attrs["alignment_coverage"] = _COVERAGE
    result.attrs["alignment_policy_series"] = list(normalized)
    return result
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/cache.py"] = """\
\"\"\"Bounded, read-only CSV source replay from an explicit absolute data root.

Call SnapshotStore.read BEFORE deriving identities or consulting any tensor or
derived cache. Only SnapshotAbsent permits a later, separately authorized source
acquisition. This module has no client, key, clock, transport, writer or fallback.

Supply SnapshotExpectations from the explicitly chosen registry/contract/evidence
and resource fingerprint. Historical reads use snapshot_id and the historical
expectations, independently of selection.csv or the current panel. None means
resources are unavailable, never permission to substitute current resources.
inspect_manifest exposes bounded envelope metadata for resource resolution; it
is NOT a compatible hit or full integrity validation. CI can enumerate retained
directory names and call read for each, continuing after independent failures.

Source code hashes record acquisition provenance; supported wire/normalizer
versions and explicit scope/resources determine compatibility. CSV consistency
and even locally verified bodies do not establish authenticity or qualification.
\"\"\"
from __future__ import annotations

import hashlib
import math
import os
import re
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict, cast

import pandas as pd

from .alfred import (attach_alfred_temporal_sidecar, normalize_alfred_source,
                     validate_alfred_metadata, validate_alfred_page)
from .alfred_types import RawMissingObservation, RawObservation
from .contracts import (
    AcquisitionRequestV1, CsvObservationV1, CsvReceiptV1, CsvSnapshotManifestV1,
    CSV_SELECTION_COLUMNS_V1, CSV_MANIFEST_COLUMNS_V1, CSV_OBSERVATION_COLUMNS_V1,
    CSV_RECEIPT_COLUMNS_V1, CsvFileCommitmentV1,
)
from .provenance import (
    AcquisitionArtifactV1, EconomicContentV1, EconomicObservationV1, ReceiptReferenceV1,
    SourceMetadataV1, SourceObservationV1, acquisition_artifact_sha256_v1,
    declaration_sha256_v1, economic_content_sha256_v1, identity_bytes_v1,
)
from .series import (
    SeriesContract, SeriesDeclaration, SeriesRegistry, canonical_config_digest,
    selected_series, validate_series_config,
)
from . import temporal as _temporal
from .temporal import EVENT_COLUMNS, DateLike, validate_events
from .types import JSONValue, SelectionPurpose, decode_json

__all__ = ["SnapshotStore", "SnapshotExpectations", "Snapshot", "SnapshotAbsent",
           "SnapshotError", "SnapshotIssue", "SnapshotIssueCode", "SnapshotRole", "ReadLimits"]

type SnapshotRole = Literal["root", "purpose", "selection", "snapshot", "manifest",
                            "observations", "receipts", "raw_body", "resources"]
type SnapshotIssueCode = Literal[
    "UNSAFE_PATH", "UNREADABLE", "LIMIT_EXCEEDED", "INCOMPLETE", "ORPHANED_STORE",
    "PINNED_SNAPSHOT_MISSING", "UNSUPPORTED_SCHEMA", "INVALID_CSV", "INVALID_JSON",
    "INVALID_CONTRACT", "FILE_COMMITMENT_MISMATCH", "IDENTITY_MISMATCH",
    "INCOMPATIBLE_SCOPE", "INCOMPATIBLE_RESOURCES", "UNSUPPORTED_HISTORICAL_RESOURCES",
    "INVALID_OBSERVATIONS", "DUPLICATE_OBSERVATION", "INVALID_METADATA", "INVALID_PAGES",
    "PAYLOAD_MISMATCH", "RETRIEVAL_MISMATCH", "BODY_DIGEST_MISMATCH",
]


class SnapshotIssue(TypedDict):
    code: SnapshotIssueCode
    role: SnapshotRole


class SnapshotError(ValueError):
    \"\"\"Stable, input-independent diagnostics; no cells, paths or parser chains.\"\"\"

    def __init__(self, code: SnapshotIssueCode, role: SnapshotRole) -> None:
        self.code = code
        self.role = role
        super().__init__(f"CSV snapshot: {code} ({role}).")

    def errors(self) -> list[SnapshotIssue]:
        return [{"code": self.code, "role": self.role}]


def _require(condition: bool, code: SnapshotIssueCode, role: SnapshotRole) -> None:
    if not condition:
        raise SnapshotError(code, role)


def _checked[T](code: SnapshotIssueCode, role: SnapshotRole, action: Callable[[], T]) -> T:
    try:
        return action()
    except SnapshotError:
        raise
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
        pass
    # Deliberately outside the handler: even suppressed __context__ may hold data.
    raise SnapshotError(code, role) from None


def _digest(value: str, role: SnapshotRole) -> str:
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "INVALID_CONTRACT", role)
    return value


@dataclass(frozen=True, slots=True)
class ReadLimits:
    \"\"\"Per-call ceilings, including optional bodies; no global CSV parser changes.\"\"\"

    file_bytes: int = 64 * 1024 * 1024
    total_bytes: int = 256 * 1024 * 1024
    rows: int = 1_000_000
    directory_entries: int = 4096

    def __post_init__(self) -> None:
        for value, ceiling in ((self.file_bytes, 1 << 30), (self.total_bytes, 4 << 30),
                               (self.rows, 5_000_000), (self.directory_entries, 100_000)):
            _require(type(value) is int and 0 < value <= ceiling, "LIMIT_EXCEEDED", "root")


@dataclass(frozen=True, slots=True, init=False)
class SnapshotExpectations:
    \"\"\"Detached, centrally validated request/declarations and explicit resources.

    resource_sha256 is the caller's verified resource-table fingerprint, not an
    inferred hash of ambient research. Configuration identity is recomputed using
    canonical_config_digest. Supply the matching historical configuration for a
    pinned read. No current source-code digest or runtime/fit identity is needed.
    \"\"\"

    request: AcquisitionRequestV1
    config_sha256: str
    resource_sha256: str
    _declarations: tuple[SeriesDeclaration, ...] = field(repr=False)

    def __init__(self, *, request: AcquisitionRequestV1, registry: SeriesRegistry,
                 contract: SeriesContract, evidence_documents: Mapping[str, str], resource_sha256: str) -> None:
        registry, contract = deepcopy(registry), deepcopy(contract)
        def validate() -> tuple[SeriesDeclaration, ...]:
            validate_series_config(registry, contract, evidence_documents=evidence_documents)
            declarations = tuple(selected_series(registry, contract, request.purpose))
            _require(tuple(row["id"] for row in declarations) == request.series_ids,
                     "INCOMPATIBLE_SCOPE", "resources")
            _require((request.realtime_start, request.realtime_end) == ("1776-07-04", "9999-12-31"),
                     "INCOMPATIBLE_SCOPE", "resources")
            return deepcopy(declarations)
        # The nonoptional supplied-text mapping prevents central resource fallback.
        _require(isinstance(evidence_documents, Mapping), "INCOMPATIBLE_RESOURCES", "resources")
        declarations = _checked("INCOMPATIBLE_RESOURCES", "resources", validate)
        object.__setattr__(self, "request", AcquisitionRequestV1(request.to_dict()))
        object.__setattr__(self, "config_sha256", canonical_config_digest(registry, contract))
        object.__setattr__(self, "resource_sha256", _digest(resource_sha256, "resources"))
        object.__setattr__(self, "_declarations", declarations)

    @property
    def declarations(self) -> tuple[SeriesDeclaration, ...]:
        return deepcopy(self._declarations)


@dataclass(frozen=True, slots=True)
class SnapshotAbsent:
    \"\"\"Only an absent or literally empty purpose directory, never a pinned read.\"\"\"

    purpose: SelectionPurpose
    state: Literal["absent"] = field(default="absent", init=False)


@dataclass(frozen=True, slots=True, init=False)
class Snapshot:
    \"\"\"Complete compatible replay, with detached data and truthful evidence refs.\"\"\"

    state: Literal["complete_compatible"] = field(default="complete_compatible", init=False)
    _manifest: CsvSnapshotManifestV1 = field(repr=False)
    _events: pd.DataFrame = field(repr=False, compare=False)
    _economic: EconomicContentV1 = field(repr=False)
    _receipts: tuple[ReceiptReferenceV1, ...] = field(repr=False)

    def __init__(self, manifest: CsvSnapshotManifestV1, events: pd.DataFrame, economic: EconomicContentV1,
                 receipts: tuple[ReceiptReferenceV1, ...]) -> None:
        object.__setattr__(self, "state", "complete_compatible")
        object.__setattr__(self, "_manifest", CsvSnapshotManifestV1(manifest.to_dict()))
        object.__setattr__(self, "_events", deepcopy(events))
        object.__setattr__(self, "_economic", deepcopy(economic))
        object.__setattr__(self, "_receipts", deepcopy(receipts))

    @property
    def manifest(self) -> CsvSnapshotManifestV1:
        return CsvSnapshotManifestV1(self._manifest.to_dict())

    @property
    def snapshot_id(self) -> str:
        return self._manifest.acquisition_artifact_sha256

    @property
    def economic_content_sha256(self) -> str:
        return self._manifest.economic_content_sha256

    @property
    def events(self) -> pd.DataFrame:
        return deepcopy(self._events)

    def events_asof(self, origin: DateLike) -> pd.DataFrame:
        return _checked("INVALID_OBSERVATIONS", "observations",
                        lambda: _temporal.events_asof(self.events, origin))

    def events_asof_state(self, origin: DateLike, first: bool = False) -> pd.DataFrame:
        \"\"\"Return the explicit finite/missing/withdrawn view for an origin.\"\"\"
        return _checked("INVALID_OBSERVATIONS", "observations",
                        lambda: _temporal.events_asof_state(self.events, origin, first))

    def events_with_state(self) -> pd.DataFrame:
        \"\"\"Return the complete explicit state history for the cached events.\"\"\"
        return _checked("INVALID_OBSERVATIONS", "observations",
                        lambda: _temporal.events_with_state(self.events))

    @property
    def economic_content(self) -> EconomicContentV1:
        return deepcopy(self._economic)

    @property
    def raw_observations(self) -> tuple[RawObservation, ...]:
        return tuple(row.source.to_raw_observation() for row in self._economic.observations)

    @property
    def raw_missing_observations(self) -> tuple[RawObservation, ...]:
        return tuple(row.source.to_raw_observation() for row in self._economic.observations if row.native_value is None)

    @property
    def receipts(self) -> tuple[ReceiptReferenceV1, ...]:
        return deepcopy(self._receipts)

    @property
    def provenance(self) -> dict[str, JSONValue]:
        # This is the committed envelope, not an invented run or release record.
        return self._manifest.to_dict()


class _Reader:
    def __init__(self, root: Path, limits: ReadLimits) -> None:
        self.root = root
        self.limits = limits
        self.bytes_read = 0

    @contextmanager
    def directory(self, parts: tuple[str, ...], role: SnapshotRole) -> Iterator[int | None]:
        \"\"\"Walk descriptor-relative directories; never follow a symlink, even an ancestor.\"\"\"
        descriptor: int | None = None
        try:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            descriptor = _checked("UNREADABLE", role, lambda: os.open(self.root.anchor, flags))
            for component in (*self.root.parts[1:], *parts):
                parent = descriptor
                try:
                    child = os.open(component, flags, dir_fd=parent)
                except FileNotFoundError:
                    os.close(descriptor)
                    descriptor = None
                    break
                except OSError:
                    failed = True
                else:
                    failed = False
                    os.close(descriptor)
                    descriptor = child
                _require(not failed, "UNSAFE_PATH", role)
            yield descriptor
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def entries(self, parts: tuple[str, ...], role: SnapshotRole) -> tuple[str, ...] | None:
        with self.directory(parts, role) as descriptor:
            if descriptor is None:
                return None
            def scan() -> tuple[str, ...]:
                entries: list[str] = []
                with os.scandir(descriptor) as iterator:
                    for item in iterator:
                        _require(len(entries) < self.limits.directory_entries, "LIMIT_EXCEEDED", role)
                        entries.append(item.name)
                return tuple(sorted(entries))
            return _checked("UNREADABLE", role, scan)

    def file(self, parts: tuple[str, ...], role: SnapshotRole) -> bytes | None:
        with self.directory(parts[:-1], role) as directory:
            if directory is None:
                return None
            descriptor: int | None = None
            try:
                descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            except FileNotFoundError:
                return None
            except OSError:
                pass
            _require(descriptor is not None, "UNREADABLE", role)
            assert descriptor is not None
            try:
                def read() -> bytes:
                    before = os.fstat(descriptor)
                    _require(stat.S_ISREG(before.st_mode), "UNSAFE_PATH", role)
                    remaining = min(self.limits.file_bytes, self.limits.total_bytes - self.bytes_read)
                    _require(0 <= before.st_size <= remaining, "LIMIT_EXCEEDED", role)
                    chunks: list[bytes] = []
                    size = 0
                    while True:
                        chunk = os.read(descriptor, min(64 * 1024, remaining + 1 - size))
                        if not chunk:
                            break
                        chunks.append(chunk)
                        size += len(chunk)
                        _require(size <= remaining, "LIMIT_EXCEEDED", role)
                    after = os.fstat(descriptor)
                    _require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                             (after.st_size, after.st_mtime_ns, after.st_ctime_ns) and size == before.st_size,
                             "FILE_COMMITMENT_MISMATCH", role)
                    self.bytes_read += size
                    return b"".join(chunks)
                return _checked("UNREADABLE", role, read)
            finally:
                os.close(descriptor)

    def required_file(self, parts: tuple[str, ...], role: SnapshotRole) -> bytes:
        data = self.file(parts, role)
        _require(data is not None, "INCOMPLETE", role)
        assert data is not None
        return data


def _csv(data: bytes, columns: tuple[str, ...], limit: int, role: SnapshotRole) -> list[list[str]]:
    \"\"\"Linear strict QUOTE_ALL decoder, including embedded LF and doubled quotes.

    csv.reader's field ceiling is process-global and too small for archive pages.
    This fixed-dialect decoder instead shares the per-read byte/row bounds, never
    changing global state or allowing implicit NA, date or number conversion.
    \"\"\"
    text = _checked("INVALID_CSV", role, lambda: data.decode("utf-8", errors="strict"))
    _require(bool(text) and not text.startswith("\\ufeff"), "INVALID_CSV", role)
    rows: list[list[str]] = []
    row: list[str] = []
    position = 0
    while position < len(text):
        _require(text[position] == '"', "INVALID_CSV", role)
        position += 1
        pieces: list[str] = []
        while True:
            end = text.find('"', position)
            _require(end >= 0, "INVALID_CSV", role)
            pieces.append(text[position:end])
            position = end + 1
            if position < len(text) and text[position] == '"':
                pieces.append('"')
                position += 1
            else:
                break
        row.append("".join(pieces))
        _require(len(row) <= len(columns) and position < len(text), "INVALID_CSV", role)
        delimiter = text[position]
        position += 1
        _require(delimiter in (",", "\\n"), "INVALID_CSV", role)
        if delimiter == "\\n":
            _require(len(row) == len(columns), "INVALID_CSV", role)
            _require(len(rows) <= limit, "LIMIT_EXCEEDED", role)
            rows.append(row)
            row = []
        else:
            _require(position < len(text), "INVALID_CSV", role)
    _require(not row and bool(rows) and tuple(rows[0]) == columns, "INVALID_CSV", role)
    return rows[1:]


def _json(text: str, role: SnapshotRole) -> dict[str, JSONValue]:
    value = _checked("INVALID_JSON", role, lambda: decode_json(text))
    _require(isinstance(value, dict), "INVALID_JSON", role)
    assert isinstance(value, dict)
    _require(identity_bytes_v1(value).decode("utf-8") == text, "INVALID_JSON", role)
    return value


def _integer(text: str, role: SnapshotRole) -> int:
    value = _checked("INVALID_CONTRACT", role, lambda: int(text))
    _require(str(value) == text, "INVALID_CONTRACT", role)
    return value


def _observation(cells: list[str]) -> SourceObservationV1:
    payload: dict[str, JSONValue] = dict(zip(CSV_OBSERVATION_COLUMNS_V1, cells, strict=True))
    kind, text = cells[4:]
    if kind == "null":
        _require(text == "", "INVALID_CONTRACT", "observations")
        payload["raw_value"] = None
    elif kind == "int":
        payload["raw_value"] = _integer(text, "observations")
    elif kind == "float":
        value = _checked("INVALID_CONTRACT", "observations", lambda: float(text))
        _require(math.isfinite(value) and repr(value) == text, "INVALID_CONTRACT", "observations")
        payload["raw_value"] = value
    return _checked("INVALID_CONTRACT", "observations", lambda: CsvObservationV1(payload).to_source())


def _receipt(cells: list[str]) -> CsvReceiptV1:
    payload: dict[str, JSONValue] = dict(zip(CSV_RECEIPT_COLUMNS_V1, cells, strict=True))
    payload["page_index"] = _integer(cells[3], "receipts")
    payload["request_json"] = _json(cells[5], "receipts")
    payload["status_code"] = None if cells[7] == "" else _integer(cells[7], "receipts")
    payload["entity_sha256"] = cells[9] or None
    payload["payload_json"] = _json(cells[10], "receipts")
    receipt = _checked("INVALID_CONTRACT", "receipts", lambda: CsvReceiptV1(payload))
    _require(receipt.to_dict()["retrieved_at_utc"] == cells[6], "INVALID_CONTRACT", "receipts")
    return receipt


def _same(left: dict[str, JSONValue], right: dict[str, JSONValue]) -> bool:
    # Python's == conflates True/1 and 1/1.0, including inside nested JSON.
    return identity_bytes_v1(left) == identity_bytes_v1(right)


def _observation_key(row: SourceObservationV1) -> tuple[str, str, str]:
    return row.series, row.date, row.realtime_start


def _source_json(row: SourceObservationV1) -> dict[str, JSONValue]:
    return {"series": row.series, "date": row.date, "realtime_start": row.realtime_start,
            "realtime_end": row.realtime_end, "value": row.raw_value}


def _ordered_rows(rows: list[SourceObservationV1], request: AcquisitionRequestV1,
                  *, require_order: bool) -> list[SourceObservationV1]:
    keys = [_observation_key(row) for row in rows]
    _require(len(keys) == len(set(keys)), "DUPLICATE_OBSERVATION", "observations")
    for row in rows:
        _require(row.series in request.series_ids and request.observation_start <= row.date <= request.observation_end,
                 "INCOMPATIBLE_SCOPE", "observations")
    order = {sid: index for index, sid in enumerate(request.series_ids)}
    result = sorted(rows, key=lambda row: (order[row.series], row.date, row.realtime_start, row.realtime_end))
    _require(not require_order or rows == result, "INVALID_OBSERVATIONS", "observations")
    return result


def _committed(data: bytes, commitment: CsvFileCommitmentV1, role: SnapshotRole) -> None:
    _require(len(data) == commitment.byte_count and hashlib.sha256(data).hexdigest() == commitment.sha256,
             "FILE_COMMITMENT_MISMATCH", role)


class SnapshotStore:
    \"\"\"Read-only storage with absolute, non-symlink roots and no implicit discovery.

    All root ancestors must also be non-symlinks (use an explicitly resolved /tmp
    root on systems where /tmp is an alias). Bounds apply separately to each call.
    Reads never create files or rewrite a selector. Recheck absence under writer
    coordination before any future key access; SnapshotAbsent is not a lock.
    \"\"\"

    def __init__(self, root: str | os.PathLike[str], *, limits: ReadLimits = ReadLimits()) -> None:
        path = _checked("UNSAFE_PATH", "root", lambda: Path(root))
        _require(path.is_absolute() and ".." not in path.parts and "\\x00" not in str(path), "UNSAFE_PATH", "root")
        _checked("UNSAFE_PATH", "root", lambda: str(path).encode("utf-8"))
        self.root = path
        self.limits = limits

    def _manifest(self, reader: _Reader, purpose: SelectionPurpose, snapshot_id: str | None,
                  ) -> tuple[tuple[str, ...], CsvSnapshotManifestV1] | SnapshotAbsent:
        _require(purpose in ("model_v1", "cadence_probes"), "INCOMPATIBLE_SCOPE", "purpose")
        directory: tuple[str, ...] = ("alfred", purpose)
        expected_digest = None
        if snapshot_id is None:
            # Stable locks live outside the strict purpose inventory. A pending
            # acquisition survives process death and must never become absence.
            coordination = reader.entries(("alfred", ".writer"), "purpose")
            if coordination is not None:
                allowed = {f"{name}.{suffix}" for name in ("model_v1", "cadence_probes")
                           for suffix in ("lock", "pending")}
                _require(set(coordination) <= allowed and f"{purpose}.pending" not in coordination,
                         "ORPHANED_STORE", "purpose")
            entries = reader.entries(directory, "purpose")
            if not entries:
                return SnapshotAbsent(purpose)
            _require(set(entries) == {"selection.csv", "snapshots"}, "ORPHANED_STORE", "purpose")
            selection = _csv(reader.required_file((*directory, "selection.csv"), "selection"),
                             CSV_SELECTION_COLUMNS_V1, 1, "selection")
            _require(len(selection) == 1, "INVALID_CSV", "selection")
            schema, snapshot_id, expected_digest = selection[0]
            _require(schema == "abacus-csv-selection-v1", "UNSUPPORTED_SCHEMA", "selection")
            _digest(snapshot_id, "selection")
            _digest(expected_digest, "selection")
            retained = reader.entries((*directory, "snapshots"), "snapshot")
            _require(retained is not None, "INCOMPLETE", "snapshot")
            assert retained is not None
            _require(all(re.fullmatch(r"[0-9a-f]{64}", name) is not None for name in retained),
                     "ORPHANED_STORE", "snapshot")
        else:
            _digest(snapshot_id, "snapshot")
        directory = (*directory, "snapshots", snapshot_id)
        entries = reader.entries(directory, "snapshot")
        _require(entries is not None, "PINNED_SNAPSHOT_MISSING" if expected_digest is None else "INCOMPLETE", "snapshot")
        _require(set(entries or ()) == {"manifest.csv", "observations.csv", "receipts.csv"}, "INCOMPLETE", "snapshot")
        data = reader.required_file((*directory, "manifest.csv"), "manifest")
        if expected_digest is not None:
            _require(hashlib.sha256(data).hexdigest() == expected_digest, "FILE_COMMITMENT_MISMATCH", "manifest")
        rows = _csv(data, CSV_MANIFEST_COLUMNS_V1, 1, "manifest")
        _require(len(rows) == 1, "INVALID_CSV", "manifest")
        _require(rows[0][0] == "abacus-csv-snapshot-manifest-v1", "UNSUPPORTED_SCHEMA", "manifest")
        payload = _json(rows[0][1], "manifest")
        versions = payload.get("versions")
        _require(isinstance(versions, dict) and versions == {
            "serializer": "abacus-csv-utf8-lf-v1", "normalizer": "abacus-alfred-normalizer-v1",
            "observations": "abacus-csv-observations-v1", "receipts": "abacus-csv-receipts-v1",
            "selection": "abacus-csv-selection-v1"}, "UNSUPPORTED_SCHEMA", "manifest")
        manifest = _checked("INVALID_CONTRACT", "manifest", lambda: CsvSnapshotManifestV1(payload))
        _require(manifest.to_json() == rows[0][1], "INVALID_CONTRACT", "manifest")
        _require(manifest.request.purpose == purpose, "INCOMPATIBLE_SCOPE", "manifest")
        _require(manifest.acquisition_artifact_sha256 == snapshot_id, "IDENTITY_MISMATCH", "snapshot")
        return directory, manifest

    def inspect_manifest(self, purpose: SelectionPurpose, *, snapshot_id: str | None = None,
                         ) -> CsvSnapshotManifestV1 | SnapshotAbsent:
        \"\"\"Read an envelope for resource resolution; never treat it as validated data.\"\"\"
        result = self._manifest(_Reader(self.root, self.limits), purpose, snapshot_id)
        return result if isinstance(result, SnapshotAbsent) else result[1]

    def read(self, purpose: SelectionPurpose, *, expectations: SnapshotExpectations | None,
             snapshot_id: str | None = None) -> Snapshot | SnapshotAbsent:
        \"\"\"Verify bytes, scope, receipts and history before returning compatible data.

        Pinned reads address an immutable entry directly; they neither require nor
        change the current selector. Missing historical resources are explicitly
        incompatible. Every other invalid state raises SnapshotError, never absence.
        \"\"\"
        reader = _Reader(self.root, self.limits)
        located = self._manifest(reader, purpose, snapshot_id)
        if isinstance(located, SnapshotAbsent):
            return located
        directory, manifest = located
        resource_error: SnapshotIssueCode = ("UNSUPPORTED_HISTORICAL_RESOURCES" if snapshot_id is not None
                                            else "INCOMPATIBLE_RESOURCES")
        _require(expectations is not None, resource_error, "resources")
        assert expectations is not None
        _require(manifest.request.to_json() == expectations.request.to_json(), "INCOMPATIBLE_SCOPE", "manifest")
        _require((manifest.config_sha256, manifest.resource_sha256) ==
                 (expectations.config_sha256, expectations.resource_sha256), resource_error, "resources")
        declarations = expectations.declarations
        declaration_digests = _checked(resource_error, "resources", lambda: [
            (row["id"], declaration_sha256_v1(row)) for row in declarations])
        _require([(row.series, row.declaration_sha256) for row in manifest.declarations] == declaration_digests,
                 resource_error, "resources")
        data = reader.required_file((*directory, "observations.csv"), "observations")
        _committed(data, manifest.observations_file, "observations")
        rows = [_observation(row) for row in _csv(data, CSV_OBSERVATION_COLUMNS_V1, self.limits.rows, "observations")]
        _require(len(rows) == manifest.observations_file.row_count, "FILE_COMMITMENT_MISMATCH", "observations")
        rows = _ordered_rows(rows, manifest.request, require_order=True)
        data = reader.required_file((*directory, "receipts.csv"), "receipts")
        _committed(data, manifest.receipts_file, "receipts")
        receipts = [_receipt(row) for row in _csv(data, CSV_RECEIPT_COLUMNS_V1, self.limits.rows, "receipts")]
        _require(len(receipts) == manifest.receipts_file.row_count, "FILE_COMMITMENT_MISMATCH", "receipts")
        refs = tuple(self._body_reference(reader, receipt) for receipt in receipts)
        self._validate_receipts(manifest, refs, rows, declarations)
        frames: list[pd.DataFrame] = []
        economic_rows: list[EconomicObservationV1] = []
        tombstone_observations: list[RawMissingObservation] = []
        for declaration in declarations:
            sid = declaration["id"]
            source_rows = [row.to_raw_observation() for row in rows if row.series == sid]
            frame, normalized = _checked("INVALID_OBSERVATIONS", "observations", lambda: normalize_alfred_source(
                sid, source_rows, native_cadence=declaration["native_cadence"],
                provider_frequency=declaration["provider_frequency"], period_policy=declaration["period_policy"]))
            economic_rows.extend(normalized)
            supplied_tombstones = frame.attrs.get("tombstone_observations", [])
            _require(isinstance(supplied_tombstones, list), "INVALID_OBSERVATIONS", "observations")
            tombstone_observations.extend(cast(list[RawMissingObservation], supplied_tombstones))
            if not frame.empty:
                frames.append(frame)
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EVENT_COLUMNS)
        events = _checked("INVALID_OBSERVATIONS", "observations", lambda: validate_events(combined))
        _require(len(events) == sum(row.native_value is not None for row in economic_rows),
                 "DUPLICATE_OBSERVATION", "observations")
        content = EconomicContentV1(tuple(SourceMetadataV1.from_declaration(row) for row in declarations), tuple(economic_rows))
        economic_digest = _checked("INVALID_OBSERVATIONS", "observations", lambda: economic_content_sha256_v1(content))
        acquisition_digest = _checked("INVALID_CONTRACT", "receipts", lambda: acquisition_artifact_sha256_v1(
            AcquisitionArtifactV1(manifest.request, manifest.source, refs)))
        _require(economic_digest == manifest.economic_content_sha256, "IDENTITY_MISMATCH", "observations")
        _require(acquisition_digest == manifest.acquisition_artifact_sha256, "IDENTITY_MISMATCH", "receipts")
        events.attrs["date_provenance"] = manifest.date_provenance
        events.attrs["raw_observations"] = [row.to_raw_observation() for row in rows]
        raw_missing = [row.source.to_raw_observation() for row in economic_rows if row.native_value is None]
        events.attrs["raw_missing_observations"] = raw_missing
        events.attrs["frequencies"] = {row["id"]: row["native_cadence"] for row in declarations}
        period_policies = {row["id"]: row["period_policy"] for row in declarations}
        events.attrs["period_policies"] = period_policies
        events.attrs["provider_frequencies"] = {row["id"]: row["provider_frequency"] for row in declarations}
        events = _checked("INVALID_OBSERVATIONS", "observations", lambda: attach_alfred_temporal_sidecar(
            events, raw_missing, period_policies, tombstone_observations=tombstone_observations))
        return Snapshot(manifest, events, content, refs)

    @staticmethod
    def _body_reference(reader: _Reader, receipt: CsvReceiptV1) -> ReceiptReferenceV1:
        row = receipt.to_dict()
        if row["body_kind"] != "http_entity_bytes":
            return receipt.to_reference(local_body_availability="not_applicable")
        reference = receipt.to_reference()
        digest = reference.entity_sha256
        assert digest is not None
        body = reader.file(("_raw", "alfred", digest + ".body"), "raw_body")
        if body is None:
            return receipt.to_reference(local_body_availability="raw_bytes_not_distributed")
        _require(hashlib.sha256(body).hexdigest() == digest, "BODY_DIGEST_MISMATCH", "raw_body")
        payload = _checked("INVALID_JSON", "raw_body", lambda: decode_json(body))
        _require(isinstance(payload, dict), "PAYLOAD_MISMATCH", "raw_body")
        assert isinstance(payload, dict)
        _require(_same(payload, reference.payload), "PAYLOAD_MISMATCH", "raw_body")
        return receipt.to_reference(local_body_availability="verified")

    @staticmethod
    def _validate_receipts(manifest: CsvSnapshotManifestV1, refs: tuple[ReceiptReferenceV1, ...],
                           rows: list[SourceObservationV1], declarations: tuple[SeriesDeclaration, ...]) -> None:
        expected_ids = [name for count in manifest.series_counts for name in (
            f"{count.series}:metadata:0", *(f"{count.series}:observations:{page.page_index}" for page in count.pages))]
        _require([ref.receipt_id for ref in refs] == expected_ids, "INVALID_PAGES", "receipts")
        _require(max(datetime.fromisoformat(ref.retrieved_at_utc) for ref in refs) == manifest.archive.retrieved_at_utc,
                 "RETRIEVAL_MISMATCH", "receipts")
        by_id = {ref.receipt_id: ref for ref in refs}
        flattened: list[SourceObservationV1] = []
        request = manifest.request
        for count, declaration in zip(manifest.series_counts, declarations, strict=True):
            metadata = by_id[f"{count.series}:metadata:0"]
            _checked("INVALID_METADATA", "receipts", lambda: validate_alfred_metadata(
                count.series, metadata.payload, declaration=declaration))
            for page in count.pages:
                receipt = by_id[f"{count.series}:observations:{page.page_index}"]
                expected: dict[str, JSONValue] = {
                    "series_id": count.series, "file_type": "json", "observation_start": request.observation_start,
                    "observation_end": request.observation_end, "realtime_start": request.realtime_start,
                    "realtime_end": request.realtime_end, "output_type": 1, "limit": request.options.page_limit,
                    "offset": page.offset, "sort_order": "asc"}
                _require(_same(receipt.request, expected), "INCOMPATIBLE_SCOPE", "receipts")
                payload = receipt.payload
                for key in ("observation_start", "observation_end", "realtime_start", "realtime_end", "output_type", "sort_order", "units"):
                    if key in payload:
                        _require(_same({"value": payload[key]}, {"value": "lin" if key == "units" else expected[key]}),
                                 "INCOMPATIBLE_SCOPE", "receipts")
                total, raw = _checked("INVALID_PAGES", "receipts", lambda: validate_alfred_page(
                    payload, offset=page.offset, page_limit=request.options.page_limit, expected_count=count.observation_count))
                _require((total, len(raw)) == (page.total_count, page.row_count) and
                         (bool(raw) or len(count.pages) == 1), "INVALID_PAGES", "receipts")
                for item in raw:
                    _require("series" not in item or item["series"] == count.series, "INCOMPATIBLE_SCOPE", "receipts")
                    value = item["value"]
                    scalar = {"series": count.series, "date": item.get("date"), "realtime_start": item.get("realtime_start"),
                              "realtime_end": item.get("realtime_end"), "raw_value_type": "null" if value is None else type(value).__name__,
                              "raw_value": value}
                    flattened.append(_checked("INVALID_CONTRACT", "receipts", lambda: CsvObservationV1(scalar).to_source()))
        flattened = _ordered_rows(flattened, request, require_order=False)
        _require(len(rows) == len(flattened) and all(
            _same(_source_json(left), _source_json(right))
            for left, right in zip(rows, flattened, strict=True)), "PAYLOAD_MISMATCH", "receipts")
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/cache_writer.py"] = """\
\"\"\"Offline CSV serialization and cooperative immutable publication on Mac/Linux.

Storage never receives an acquisition/key callback. The explicit caller uses::

    with SnapshotWriter(data_root).lease("model_v1") as lease:
        source = lease.prepare(expectations=expected)
        if isinstance(source, SnapshotAbsent):
            acquired = explicitly_authorized_acquisition()  # caller code only
            source = lease.publish(acquired, expectations=expected,
                                   source_code_sha256=origin_code_hash)

prepare rechecks the complete source under an exclusive flock, then durably
creates an attempt marker BEFORE returning absence. Plain read never starts an
attempt. Exceptions/process death leave an explicit pending acquisition, which
blocks unpinned reads and further acquisition; historical pinned reads still work.
There is no implicit retry, recovery, purge, source refresh or REBUILD behavior.

Stable locks and data-shaped staging roots are alfred/.writer/PURPOSE.lock and
PURPOSE.pending, outside the reader's strict alfred/PURPOSE inventory. Successful
publication removes its own staging/marker; failed publication retains the marker
and only removes known owned temporary files. Never delete/recreate a lock inode.

This requires a local POSIX filesystem with flock, descriptor-relative no-follow
I/O, directory fsync and atomic exclusive directory rename (macOS renameatx_np or
Linux renameat2). Unsupported systems fail explicitly. All writers must cooperate;
this is not protection against hostile mutation of open directories or hardware
that lies about fsync. A power loss can leave an orphan, never a legitimate new
absence. Rollback after a reported selector error is attempted; a second I/O
failure leaves the marker for inspection, not an assertion of successful repair.
\"\"\"
from __future__ import annotations

import ctypes
import errno
import hashlib
import io
import csv
import math
import os
import re
import stat
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import BinaryIO, Literal

from .alfred import normalize_alfred_source, validate_alfred_page
from .alfred_types import AcquisitionResult, ResponseReceipt
from .cache import (
    ReadLimits, Snapshot, SnapshotAbsent, SnapshotError, SnapshotExpectations,
    SnapshotStore, _Reader, _checked, _digest, _ordered_rows, _require,
)
from .contracts import (
    CSV_MANIFEST_COLUMNS_V1, CSV_OBSERVATION_COLUMNS_V1, CSV_RECEIPT_COLUMNS_V1,
    CSV_SELECTION_COLUMNS_V1, CsvObservationV1, CsvReceiptV1, CsvSnapshotManifestV1,
)
from .provenance import (
    AcquisitionArtifactV1, EconomicContentV1, EconomicObservationV1, ReceiptRole,
    SourceIdentityV1, SourceMetadataV1, acquisition_artifact_sha256_v1,
    declaration_sha256_v1, economic_content_sha256_v1, identity_bytes_v1,
)
from .types import JSONValue, SelectionPurpose, decode_json

__all__ = ["serialize_acquisition", "SerializedSnapshot", "SnapshotWriter", "WriterLease",
           "SnapshotWriteError", "WriteIssueCode"]

type WriteIssueCode = Literal["LEASE_BUSY", "LEASE_CLOSED", "IMMUTABLE_CONFLICT",
                              "SELECTION_CONFLICT", "UNSUPPORTED_PLATFORM", "WRITE_FAILED"]


class SnapshotWriteError(ValueError):
    \"\"\"Fixed diagnostics: never include paths, arbitrary inputs or exception chains.\"\"\"

    def __init__(self, code: WriteIssueCode) -> None:
        self.code = code
        super().__init__(f"CSV publication: {code}.")


def _writing[T](action: Callable[[], T]) -> T:
    try:
        return action()
    except SnapshotError as error:
        failure: SnapshotError | SnapshotWriteError = SnapshotError(error.code, error.role)
    except SnapshotWriteError as error:
        failure = SnapshotWriteError(error.code)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
        failure = SnapshotWriteError("WRITE_FAILED")
    raise failure from None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wire(columns: tuple[str, ...], rows: list[list[str]], limits: ReadLimits) -> bytes:
    _require(len(rows) <= limits.rows, "LIMIT_EXCEEDED", "root")
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(row)
        _require(output.tell() <= limits.file_bytes, "LIMIT_EXCEEDED", "root")
    data = output.getvalue().encode("utf-8")
    _require(len(data) <= limits.file_bytes, "LIMIT_EXCEEDED", "root")
    return data


@dataclass(frozen=True, slots=True)
class SerializedSnapshot:
    \"\"\"Deterministic detached bytes, without local paths or replay/write clocks.

    Publication accepts AcquisitionResult, never an unverified serialized carrier.
    Bodies are the supplied originals, even when publication chooses not to retain
    them. This carrier contains no normalized feature frame or executed-run claim.
    \"\"\"

    manifest: CsvSnapshotManifestV1 = field(repr=False)
    files: tuple[tuple[str, bytes], ...] = field(repr=False)
    selection: bytes = field(repr=False)
    bodies: tuple[tuple[str, bytes], ...] = field(repr=False)

    @property
    def snapshot_id(self) -> str:
        return self.manifest.acquisition_artifact_sha256


def _receipt(receipt: ResponseReceipt, series: str, role: ReceiptRole, index: int,
             limits: ReadLimits) -> tuple[CsvReceiptV1, tuple[str, bytes] | None]:
    # The typed legacy carrier also accepts naive/non-UTC datetimes at runtime.
    # Do not relabel them UTC or infer unsupported request parameters.
    _require(receipt.retrieved_at_utc.utcoffset() == timedelta(0), "INVALID_CONTRACT", "receipts")
    body = receipt.entity_bytes
    _require(body is None or type(body) is bytes, "INVALID_CONTRACT", "raw_body")
    _require(body is None or len(body) <= limits.file_bytes, "LIMIT_EXCEEDED", "raw_body")
    digest = None if body is None else _sha(body)
    row = CsvReceiptV1({
        "receipt_id": f"{series}:{role}:{index}", "series": series, "role": role,
        "page_index": index, "endpoint": receipt.scope.endpoint, "request_json": receipt.scope.params,
        "retrieved_at_utc": receipt.retrieved_at_utc.isoformat(), "status_code": receipt.status_code,
        "body_kind": receipt.body_kind, "entity_sha256": digest, "payload_json": receipt.payload,
    })
    _no_local_paths(row.to_dict())
    if body is not None:
        payload = _checked("INVALID_JSON", "raw_body", lambda: decode_json(body))
        _require(isinstance(payload, dict), "PAYLOAD_MISMATCH", "raw_body")
        assert isinstance(payload, dict)
        _require(identity_bytes_v1(payload) == identity_bytes_v1(receipt.payload), "PAYLOAD_MISMATCH", "raw_body")
        assert digest is not None
        return row, (digest, body)
    return row, None


def _no_local_paths(value: JSONValue) -> None:
    \"\"\"Reject local-path-shaped evidence; never redact/re-encode original bodies.

    The frozen envelopes already reject credential/authentication shapes. This
    additional writer boundary prevents local paths in arbitrary metadata notes.
    Neither check can recognize an unknown secret hidden in ordinary prose.
    \"\"\"
    if isinstance(value, str):
        _require(re.search(r"(?:^/|file://|[A-Za-z]:\\\\|/(?:Users|home|private|tmp)/)", value) is None,
                 "INVALID_CONTRACT", "receipts")
    elif isinstance(value, list):
        for item in value:
            _no_local_paths(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _no_local_paths(key)
            _no_local_paths(item)


def serialize_acquisition(acquisition: AcquisitionResult, *, expectations: SnapshotExpectations,
                          source_code_sha256: str, limits: ReadLimits = ReadLimits()) -> SerializedSnapshot:
    \"\"\"Validate raw evidence and serialize native full history, without storage I/O.

    Recompute economic identity from the central raw-source normalizer. Caller
    events, missing-row views, attrs and legacy provenance are not source authority.
    Strict contracts reject unsupported legacy scalar/request/datetime shapes.
    The supplied code hash records origin; it is not a checker compatibility rule.
    \"\"\"
    return _checked("INVALID_CONTRACT", "receipts", lambda: _serialize(
        acquisition, expectations, source_code_sha256, limits))


def _serialize(acquisition: AcquisitionResult, expected: SnapshotExpectations,
               code: str, limits: ReadLimits) -> SerializedSnapshot:
    _digest(code, "resources")
    request = expected.request
    declarations = expected.declarations
    raw = acquisition.raw_observations
    _require(len(raw) <= limits.rows, "LIMIT_EXCEEDED", "observations")
    rows = _ordered_rows([CsvObservationV1({
        "series": item["series"], "date": item["date"], "realtime_start": item["realtime_start"],
        "realtime_end": item["realtime_end"], "raw_value_type": "null" if item["value"] is None else type(item["value"]).__name__,
        "raw_value": item["value"],
    }).to_source() for item in raw], request, require_order=False)
    _require(tuple(item.series_id for item in acquisition.acquisitions) == request.series_ids,
             "INCOMPATIBLE_SCOPE", "receipts")
    receipts: list[CsvReceiptV1] = []
    bodies: dict[str, bytes] = {}
    counts: list[JSONValue] = []
    total_input = 0
    for item in acquisition.acquisitions:
        pages: list[JSONValue] = []
        total: int | None = None
        offset = 0
        for i, receipt in enumerate((item.metadata, *item.observation_pages)):
            _require(len(receipts) < limits.rows, "LIMIT_EXCEEDED", "receipts")
            row, body = _receipt(receipt, item.series_id, "metadata" if i == 0 else "observations", max(0, i - 1), limits)
            total_input += len(row.to_json().encode("utf-8")) + (0 if body is None else len(body[1]))
            _require(total_input <= limits.total_bytes, "LIMIT_EXCEEDED", "receipts")
            receipts.append(row)
            if body is not None:
                bodies[body[0]] = body[1]
            if i:
                total, page = validate_alfred_page(receipt.payload, offset=offset,
                    page_limit=request.options.page_limit, expected_count=total)
                pages.append({"page_index": i - 1, "offset": offset, "row_count": len(page), "total_count": total})
                offset += len(page)
        counts.append({"series": item.series_id, "metadata_receipt_count": 1, "observation_count": offset, "pages": pages})
    economic_rows: list[EconomicObservationV1] = []
    for declaration in declarations:
        _, normalized = normalize_alfred_source(declaration["id"],
            [row.to_raw_observation() for row in rows if row.series == declaration["id"]],
            native_cadence=declaration["native_cadence"], provider_frequency=declaration["provider_frequency"],
            period_policy=declaration["period_policy"])
        economic_rows.extend(normalized)
    content = EconomicContentV1(tuple(SourceMetadataV1.from_declaration(d) for d in declarations), tuple(economic_rows))
    refs = tuple(row.to_reference(local_body_availability=("not_checked" if row.to_dict()["body_kind"] ==
                 "http_entity_bytes" else "not_applicable")) for row in receipts)
    observations = _wire(CSV_OBSERVATION_COLUMNS_V1, [[row.series, row.date, row.realtime_start, row.realtime_end,
        "null" if row.raw_value is None else type(row.raw_value).__name__,
        "" if row.raw_value is None else repr(row.raw_value) if type(row.raw_value) is float else str(row.raw_value)]
        for row in rows], limits)
    receipt_cells: list[list[str]] = []
    for receipt_row in receipts:
        cells: list[str] = []
        payload = receipt_row.to_dict()
        for key in CSV_RECEIPT_COLUMNS_V1:
            value = payload[key]
            if key in ("request_json", "payload_json"):
                assert isinstance(value, dict)
                cells.append(identity_bytes_v1(value).decode("utf-8"))
            else:
                cells.append("" if value is None else str(value))
        receipt_cells.append(cells)
    receipt_bytes = _wire(CSV_RECEIPT_COLUMNS_V1, receipt_cells, limits)
    manifest = CsvSnapshotManifestV1({
        "archive": {"request": request.to_dict(),
                    "retrieved_at_utc": max(r.retrieved_at_utc for r in acquisition.receipts).isoformat(),
                    "raw_observation_count": len(rows)},
        "declarations": [{"series": d["id"], "declaration_sha256": declaration_sha256_v1(d)} for d in declarations],
        "config_sha256": expected.config_sha256, "resource_sha256": expected.resource_sha256, "source_code_sha256": code,
        "date_provenance": acquisition.date_provenance.to_dict(), "series_counts": counts,
        "files": {name: {"sha256": _sha(data), "byte_count": len(data), "row_count": count}
                  for name, data, count in (("observations.csv", observations, len(rows)),
                                             ("receipts.csv", receipt_bytes, len(receipts)))},
        "economic_content_sha256": economic_content_sha256_v1(content),
        "acquisition_artifact_sha256": acquisition_artifact_sha256_v1(AcquisitionArtifactV1(request, SourceIdentityV1(), refs)),
    })
    # The accepted reader remains the complete page/metadata/payload authority.
    SnapshotStore._validate_receipts(manifest, refs, rows, declarations)
    manifest_bytes = _wire(CSV_MANIFEST_COLUMNS_V1, [[manifest.schema_id, manifest.to_json()]], limits)
    selection = _wire(CSV_SELECTION_COLUMNS_V1,
                      [["abacus-csv-selection-v1", manifest.acquisition_artifact_sha256, _sha(manifest_bytes)]], limits)
    files = (("observations.csv", observations), ("receipts.csv", receipt_bytes), ("manifest.csv", manifest_bytes))
    _require(sum(len(data) for _, data in (*files, *bodies.items())) + len(selection) <= limits.total_bytes,
             "LIMIT_EXCEEDED", "root")
    return SerializedSnapshot(manifest, files, selection, tuple(sorted(bodies.items())))


def _sync_directory(descriptor: int) -> None:
    os.fsync(descriptor)


def _flush_file(output: BinaryIO) -> None:
    output.flush()
    os.fsync(output.fileno())


def _write_file(directory: int, name: str, data: bytes, created: Callable[[os.stat_result], None]) -> None:
    descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=directory)
    with os.fdopen(descriptor, "wb") as output:
        created(os.fstat(descriptor))
        output.write(data)
        _flush_file(output)


def _install_directory(source: int, name: str, destination: int, target: str) -> None:
    # POSIX rename alone may overwrite an existing EMPTY directory. Never emulate
    # no-replace by checking existence followed by rename. There is no safe fallback.
    symbol, flag = ("renameatx_np", 4) if sys.platform == "darwin" else ("renameat2", 1)
    library = ctypes.CDLL(None, use_errno=True)
    operation = getattr(library, symbol, None)
    if sys.platform not in ("darwin", "linux") or operation is None:
        raise SnapshotWriteError("UNSUPPORTED_PLATFORM")
    operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    operation.restype = ctypes.c_int
    if operation(source, name.encode("ascii"), destination, target.encode("ascii"), flag):
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise FileExistsError()
        if error in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
            raise SnapshotWriteError("UNSUPPORTED_PLATFORM")
        raise OSError(error, "Directory publication failed.")


class _Disk:
    def __init__(self, store: SnapshotStore) -> None:
        self.store = store
        self.owned: list[tuple[tuple[str, ...], bool, tuple[int, int]]] = []

    @contextmanager
    def directory(self, parts: tuple[str, ...], *, create: bool = False,
                  track: bool = False) -> Iterator[int]:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor = os.open(self.store.root.anchor, flags)
        path: tuple[str, ...] = ()
        try:
            for i, component in enumerate((*self.store.root.parts[1:], *parts)):
                if create:
                    try:
                        os.mkdir(component, 0o700, dir_fd=descriptor)
                    except FileExistsError:
                        pass
                    else:
                        if track and i >= len(self.store.root.parts) - 1:
                            info = os.stat(component, dir_fd=descriptor, follow_symlinks=False)
                            self.owned.append(((*path, component), True, (info.st_dev, info.st_ino)))
                        _sync_directory(descriptor)
                child = os.open(component, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
                if i >= len(self.store.root.parts) - 1:
                    path = (*path, component)
            yield descriptor
        finally:
            os.close(descriptor)

    def write(self, parts: tuple[str, ...], name: str, data: bytes) -> None:
        # Record only after O_EXCL succeeds, including partially written files.
        with self.directory(parts) as directory:
            _write_file(directory, name, data, lambda info: self.owned.append(
                ((*parts, name), False, (info.st_dev, info.st_ino))))
            _sync_directory(directory)

    def cleanup(self) -> None:
        # No recursive deletion: only exact entries created by this attempt.
        for parts, is_directory, identity in reversed(self.owned):
            with _Reader(self.store.root, self.store.limits).directory(parts[:-1], "snapshot") as parent:
                if parent is None:
                    continue
                try:
                    info = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                    _require((info.st_dev, info.st_ino) == identity, "UNSAFE_PATH", "snapshot")
                    if is_directory:
                        os.rmdir(parts[-1], dir_fd=parent)
                    else:
                        os.unlink(parts[-1], dir_fd=parent)
                except FileNotFoundError:
                    pass
                _sync_directory(parent)
        self.owned.clear()


class SnapshotWriter:
    \"\"\"Explicit-root storage; separate from the permanently read-only SnapshotStore.\"\"\"

    def __init__(self, root: str | os.PathLike[str], *, limits: ReadLimits = ReadLimits()) -> None:
        self.store = SnapshotStore(root, limits=limits)
        _require(len(self.store.root.parts) <= 64 and len(str(self.store.root)) <= 4096,
                 "LIMIT_EXCEEDED", "root")

    @contextmanager
    def lease(self, purpose: SelectionPurpose, *, wait_seconds: float = 10.0) -> Iterator[WriterLease]:
        \"\"\"Bounded exclusive flock. Hold through prepare, caller acquisition and publish.

        No callback is accepted here. Exiting after prepare without publication
        retains the pending marker, even when the external acquisition raises.
        \"\"\"
        _require(purpose in ("model_v1", "cadence_probes"), "INCOMPATIBLE_SCOPE", "purpose")
        _require(type(wait_seconds) in (int, float) and math.isfinite(wait_seconds) and 0 <= wait_seconds <= 60,
                 "LIMIT_EXCEEDED", "root")
        if os.name != "posix" or sys.platform not in ("darwin", "linux"):
            raise SnapshotWriteError("UNSUPPORTED_PLATFORM")
        import fcntl

        disk = _Disk(self.store)
        descriptor = _writing(lambda: self._open_lock(disk, purpose))
        lease: WriterLease | None = None
        try:
            deadline = time.monotonic() + wait_seconds
            def try_lock() -> bool:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                return True
            while not _writing(try_lock):
                if time.monotonic() >= deadline:
                    raise SnapshotWriteError("LEASE_BUSY")
                time.sleep(min(0.01, wait_seconds))
            lease = WriterLease(self.store, purpose, disk, descriptor)
            lease._check()
            yield lease
        finally:
            if lease is not None:
                lease._active = False
            os.close(descriptor)

    @staticmethod
    def _open_lock(disk: _Disk, purpose: SelectionPurpose) -> int:
        with disk.directory(("alfred", ".writer"), create=True) as directory:
            descriptor = os.open(f"{purpose}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                                 0o600, dir_fd=directory)
            try:
                info = os.fstat(descriptor)
                _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == 0,
                         "UNSAFE_PATH", "purpose")
                os.fsync(descriptor)
                _sync_directory(directory)
            except BaseException:
                os.close(descriptor)
                raise
            return descriptor


class WriterLease:
    \"\"\"Obtain only from SnapshotWriter.lease; all operations require its live context.\"\"\"

    def __init__(self, store: SnapshotStore, purpose: SelectionPurpose, disk: _Disk, descriptor: int) -> None:
        self._store = store
        self._purpose = purpose
        self._disk = disk
        self._active = True
        self._pending = False
        self._expected: SnapshotExpectations | None = None
        self._descriptor = descriptor

    def _check(self) -> None:
        if not self._active:
            raise SnapshotWriteError("LEASE_CLOSED")
        def same_lock() -> None:
            with self._disk.directory(("alfred", ".writer")) as directory:
                actual = os.stat(f"{self._purpose}.lock", dir_fd=directory, follow_symlinks=False)
                locked = os.fstat(self._descriptor)
                _require((actual.st_dev, actual.st_ino, actual.st_nlink) == (locked.st_dev, locked.st_ino, 1),
                         "UNSAFE_PATH", "purpose")
        _writing(same_lock)

    def read(self, *, expectations: SnapshotExpectations, snapshot_id: str | None = None) -> Snapshot | SnapshotAbsent:
        \"\"\"Recheck source under this lease. This alone never starts an acquisition.\"\"\"
        self._check()
        _require(expectations.request.purpose == self._purpose, "INCOMPATIBLE_SCOPE", "purpose")
        return self._store.read(self._purpose, expectations=expectations, snapshot_id=snapshot_id)

    def prepare(self, *, expectations: SnapshotExpectations, snapshot_id: str | None = None) -> Snapshot | SnapshotAbsent:
        \"\"\"Recheck, then durably mark only legitimate absence before caller acquisition.\"\"\"
        result = self.read(expectations=expectations, snapshot_id=snapshot_id)
        if isinstance(result, SnapshotAbsent):
            _writing(lambda: self._begin(expectations))
        return result

    @property
    def _stage(self) -> tuple[str, ...]:
        return "alfred", ".writer", f"{self._purpose}.pending"

    def _begin(self, expected: SnapshotExpectations) -> None:
        with self._disk.directory(self._stage[:-1]) as directory:
            os.mkdir(self._stage[-1], 0o700, dir_fd=directory)
            _sync_directory(directory)
        with self._disk.directory(self._stage) as directory:
            _sync_directory(directory)
        self._pending = True
        self._expected = expected

    def publish(self, acquisition: AcquisitionResult, *, expectations: SnapshotExpectations,
                source_code_sha256: str, preserve_bodies: bool = True) -> Snapshot:
        \"\"\"Publish initial data or verify equal reuse. A different hit is a conflict.

        Equal hits retain their selector, origin hash, clocks and byte availability;
        this operation never adds optional bodies to an existing compatible hit.
        \"\"\"
        return _writing(lambda: self._publish(acquisition, expectations, source_code_sha256, preserve_bodies, None))

    def publish_new_selection(self, acquisition: AcquisitionResult, *, expectations: SnapshotExpectations,
                              source_code_sha256: str, previous_expectations: SnapshotExpectations,
                              expected_snapshot_id: str, preserve_bodies: bool = True) -> Snapshot:
        \"\"\"Deliberate new selection using supplied evidence, never mismatch-triggered fetch.

        Verify the prior selection with its historical resources and compare the
        caller's captured full ID. Retain every old snapshot. No source is obtained
        here, and this method cannot turn a missing/invalid store into a refresh.
        \"\"\"
        self._check()
        previous = self.read(expectations=previous_expectations)
        if not isinstance(previous, Snapshot) or previous.snapshot_id != expected_snapshot_id:
            raise SnapshotWriteError("SELECTION_CONFLICT")
        return _writing(lambda: self._publish(acquisition, expectations, source_code_sha256, preserve_bodies, previous))

    def _publish(self, acquisition: AcquisitionResult, expected: SnapshotExpectations, code: str,
                 preserve_bodies: bool, previous: Snapshot | None) -> Snapshot:
        self._check()
        _require(type(preserve_bodies) is bool, "INVALID_CONTRACT", "raw_body")
        _require(expected.request.purpose == self._purpose, "INCOMPATIBLE_SCOPE", "purpose")
        candidate = serialize_acquisition(acquisition, expectations=expected, source_code_sha256=code, limits=self._store.limits)
        if self._pending:
            prior = self._expected
            _require(prior is not None and (prior.request.to_json(), prior.config_sha256, prior.resource_sha256) ==
                     (expected.request.to_json(), expected.config_sha256, expected.resource_sha256),
                     "INCOMPATIBLE_SCOPE", "purpose")
            entries = _Reader(self._store.root, self._store.limits).entries(("alfred", self._purpose), "purpose")
            _require(not entries, "ORPHANED_STORE", "purpose")
        elif previous is not None and previous.snapshot_id == candidate.snapshot_id:
            return self._equal(candidate, expected)
        elif previous is None:
            current = self.read(expectations=expected)
            if isinstance(current, Snapshot):
                if current.snapshot_id != candidate.snapshot_id:
                    raise SnapshotWriteError("IMMUTABLE_CONFLICT")
                return self._equal(candidate, expected)
        old_selection = _Reader(self._store.root, self._store.limits).file(
            ("alfred", self._purpose, "selection.csv"), "selection")
        if not self._pending:
            self._begin(expected)
        try:
            return self._publish_staged(candidate, expected, preserve_bodies, old_selection)
        except BaseException:
            # The marker is deliberately NOT owned by cleanup. Published immutable
            # destinations and optional originals are never rolled back/deleted.
            try:
                self._disk.cleanup()
            except (OSError, SnapshotError):
                pass
            raise

    def _equal(self, candidate: SerializedSnapshot, expected: SnapshotExpectations) -> Snapshot:
        result = self._store.read(self._purpose, expectations=expected, snapshot_id=candidate.snapshot_id)
        assert isinstance(result, Snapshot)
        reader = _Reader(self._store.root, self._store.limits)
        for name, data in candidate.files:
            if reader.required_file(("alfred", self._purpose, "snapshots", candidate.snapshot_id, name), "snapshot") != data:
                raise SnapshotWriteError("IMMUTABLE_CONFLICT")
        return result

    def _publish_staged(self, candidate: SerializedSnapshot, expected: SnapshotExpectations,
                        preserve_bodies: bool, old_selection: bytes | None) -> Snapshot:
        stage_path = self._store.root.joinpath(*self._stage)
        relative = ("alfred", self._purpose, "snapshots", candidate.snapshot_id)
        staged = (*self._stage, *relative)
        with self._disk.directory(staged, create=True, track=True):
            pass
        for name, data in candidate.files:
            self._disk.write(staged, name, data)
        if candidate.bodies:
            with self._disk.directory((*self._stage, "_raw", "alfred"), create=True, track=True):
                pass
            for digest, body in candidate.bodies:
                self._disk.write((*self._stage, "_raw", "alfred"), digest + ".body", body)
        verified = SnapshotStore(stage_path, limits=self._store.limits).read(
            self._purpose, expectations=expected, snapshot_id=candidate.snapshot_id)
        assert isinstance(verified, Snapshot)
        destination = _Reader(self._store.root, self._store.limits).entries(relative, "snapshot")
        if destination is not None:
            result = self._equal(candidate, expected)
        else:
            self._bodies(candidate, preserve_bodies)
            with self._disk.directory(relative[:-1], create=True) as target:
                with self._disk.directory(staged[:-1]) as source:
                    try:
                        _install_directory(source, candidate.snapshot_id, target, candidate.snapshot_id)
                    except FileExistsError:
                        self._equal(candidate, expected)
                    else:
                        # These paths were moved. Cleanup must not enter/delete them.
                        self._disk.owned = [(p, d, identity) for p, d, identity in self._disk.owned if p[:len(staged)] != staged]
                    _sync_directory(source)
                _sync_directory(target)
            result = self._equal(candidate, expected)
        self._disk.write(self._stage, "selection.csv", candidate.selection)
        selection_parts = ("alfred", self._purpose, "selection.csv")
        if _Reader(self._store.root, self._store.limits).file(selection_parts, "selection") != old_selection:
            raise SnapshotWriteError("SELECTION_CONFLICT")
        # Roll back a reported replace/fsync/cleanup failure to the old exact bytes.
        try:
            with self._disk.directory(self._stage) as source, self._disk.directory(selection_parts[:-1]) as target:
                os.replace("selection.csv", "selection.csv", src_dir_fd=source, dst_dir_fd=target)
                _sync_directory(target)
            self._disk.cleanup()
            with self._disk.directory(self._stage[:-1]) as parent:
                os.rmdir(self._stage[-1], dir_fd=parent)
                _sync_directory(parent)
        except BaseException:
            self._rollback_selection(old_selection, candidate.selection)
            raise
        self._pending = False
        self._expected = None
        return result

    def _rollback_selection(self, previous: bytes | None, candidate: bytes) -> None:
        def restore() -> None:
            parts = ("alfred", self._purpose)
            current = _Reader(self._store.root, self._store.limits).file((*parts, "selection.csv"), "selection")
            if current == previous:
                return
            if current != candidate:
                raise SnapshotWriteError("SELECTION_CONFLICT")
            with self._disk.directory(self._stage, create=True):
                pass
            with self._disk.directory(parts) as target:
                if previous is None:
                    os.unlink("selection.csv", dir_fd=target)
                else:
                    self._disk.write(self._stage, "rollback.csv", previous)
                    with self._disk.directory(self._stage) as source:
                        os.replace("rollback.csv", "selection.csv", src_dir_fd=source, dst_dir_fd=target)
                _sync_directory(target)
        _writing(restore)

    def _bodies(self, candidate: SerializedSnapshot, preserve: bool) -> None:
        reader = _Reader(self._store.root, self._store.limits)
        for digest, body in candidate.bodies:
            # The stage has already established strict typed payload linkage. An
            # existing digest path must contain those exact original bytes even
            # when this publication elects not to retain missing optional bodies.
            parts = ("_raw", "alfred")
            name = digest + ".body"
            existing = reader.file((*parts, name), "raw_body")
            if existing is not None:
                _require(_sha(existing) == digest, "BODY_DIGEST_MISMATCH", "raw_body")
                if existing != body:
                    raise SnapshotWriteError("IMMUTABLE_CONFLICT")
            elif preserve:
                with self._disk.directory(parts, create=True) as target:
                    with self._disk.directory((*self._stage, *parts)) as source:
                        try:
                            os.link(name, name, src_dir_fd=source, dst_dir_fd=target, follow_symlinks=False)
                        except FileExistsError:
                            _require(reader.file((*parts, name), "raw_body") == body, "BODY_DIGEST_MISMATCH", "raw_body")
                    _sync_directory(target)
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/contracts.py"] = """\
\"\"\"Strict acquisition/archive and additive CSV envelopes; abacus-core[validation].

Public API: construct AcquisitionRequestV1(payload), ArchiveManifestV1(payload),
CsvSnapshotManifestV1(payload), CsvObservationV1(payload) or CsvReceiptV1(payload)
from JSON-shaped Python data, or use from_json(text_or_utf8_bytes). Read typed
properties and export detached data with to_dict()/to_json(). Raw dates remain canonical strings;
retrieved_at_utc is supplied as ISO text with Z/+00:00 and read as aware datetime.

Pydantic models stay private: their unchecked construction/copy APIs and raw
ValidationError.errors() can expose rejected credentials. Every public validation
failure instead raises ContractValidationError (legacy envelopes) or
CsvContractValidationError (CSV envelopes) with a fixed structured diagnostic
and no parser/validator exception context. This deliberately omits input-derived
locations, messages and counts, including arbitrary unknown field names.

CSV row envelopes consume decoded scalar/JSON cells, not CSV text. The column
constants and wire comment below specify the reader/writer contract. The reader
must resolve centrally validated declarations, invoke ALFRED normalization and
validate_events, and check normalized semantic linkage, complete pages,
payload-to-row equality, retrieval maxima, file bytes and present raw-body links.
These envelopes do not perform those checks or certify source qualification,
release truth, storage integrity, target approval or legacy result compatibility.
\"\"\"

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Final, Literal, Self, TypedDict

__all__ = ["AcquisitionRequestV1", "ArchiveManifestV1", "ContractValidationError", "ContractIssue"]

try:
    from pydantic import (
        BaseModel,
        BeforeValidator,
        ConfigDict,
        Field,
        ValidationError,
        model_validator,
    )
except ModuleNotFoundError as error:
    if error.name != "pydantic":
        raise
    _validation_missing = True
else:
    _validation_missing = False

if _validation_missing:
    raise ImportError("Abacus contracts require validation support; install 'abacus-core[validation]'.")

from abacus_core.types import (
    AvailabilityConvention,
    FetchOptions,
    JSONValue,
    JSONValueError,
    SelectionPurpose,
    SeriesId,
    as_json_value,
    as_series_id,
    canonical_date,
    checked_page_limit,
    checked_retries,
    checked_timeout,
    decode_json,
)
from abacus_core.provenance import (
    LocalBodyAvailability, ReceiptBodyKind, ReceiptEndpoint, ReceiptReferenceV1, ReceiptRole,
    SourceIdentityV1, SourceObservationV1, _identity_digest, _identity_text, _identity_utc, _safe_json,
)


class ContractIssue(TypedDict):
    type: Literal["invalid_contract"]
    loc: tuple[()]
    msg: str


class ContractValidationError(ValueError):
    \"\"\"Input-independent public error, including the errors() representation.\"\"\"

    def __init__(self) -> None:
        super().__init__("Invalid acquisition or archive contract.")

    def errors(self) -> list[ContractIssue]:
        return [{"type": "invalid_contract", "loc": (), "msg": str(self)}]


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


class _FetchOptions(_StrictModel):
    timeout: Annotated[float, BeforeValidator(checked_timeout)] = 30.0
    retries: Annotated[int, BeforeValidator(checked_retries)] = 2
    page_limit: Annotated[int, BeforeValidator(checked_page_limit)] = 100000


def _series_ids(value: object) -> tuple[SeriesId, ...]:
    narrowed = as_json_value(value)
    if not isinstance(narrowed, list) or not narrowed:
        raise ValueError("Expected a nonempty list of series identifiers.")
    ids = tuple(as_series_id(item) for item in narrowed)
    if len(set(ids)) != len(ids):
        raise ValueError("Series identifiers must be unique.")
    return ids


def _utc_timestamp(value: object) -> datetime:
    if isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\\.[0-9]{1,6})?(?:Z|\\+00:00)",
        value,
    ):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError("Expected an aware UTC retrieval timestamp.")


class _AcquisitionRequest(_StrictModel):
    schema_id: Literal["abacus-acquisition-request-v1"] = "abacus-acquisition-request-v1"
    provider: Literal["ALFRED"] = "ALFRED"
    purpose: SelectionPurpose = "model_v1"
    series_ids: Annotated[tuple[SeriesId, ...], BeforeValidator(_series_ids)]
    observation_start: Annotated[str, BeforeValidator(canonical_date)]
    observation_end: Annotated[str, BeforeValidator(canonical_date)]
    realtime_start: Annotated[str, BeforeValidator(canonical_date)] = "1776-07-04"
    realtime_end: Annotated[str, BeforeValidator(canonical_date)] = "9999-12-31"
    options: _FetchOptions = Field(default_factory=_FetchOptions)

    @model_validator(mode="after")
    def _ordered_bounds(self) -> Self:
        if self.observation_start > self.observation_end or self.realtime_start > self.realtime_end:
            raise ValueError("Date bounds must be ordered.")
        return self


class _ArchiveManifest(_StrictModel):
    schema_id: Literal["abacus-archive-manifest-v1"] = "abacus-archive-manifest-v1"
    request: _AcquisitionRequest
    retrieved_at_utc: Annotated[datetime, BeforeValidator(_utc_timestamp)]
    raw_observation_count: int = Field(ge=0)
    availability_convention: AvailabilityConvention = "alfred_realtime_start_next_day_utc"


def _validate[ModelT: BaseModel](model: type[ModelT], payload: object) -> ModelT:
    try:
        return model.model_validate(as_json_value(payload))
    except (ValidationError, JSONValueError):
        pass
    raise ContractValidationError() from None


@dataclass(frozen=True, init=False)
class _Envelope[ModelT: BaseModel](ABC):
    _model: ModelT = field(repr=False)

    @classmethod
    def from_json(cls, data: str | bytes) -> Self:
        try:
            payload = decode_json(data)
        except JSONValueError:
            pass
        else:
            return cls(payload)
        raise ContractValidationError() from None

    @abstractmethod
    def __init__(self, payload: object) -> None: ...

    def to_dict(self) -> dict[str, JSONValue]:
        return {key: as_json_value(value) for key, value in self._model.model_dump(mode="json").items()}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, init=False)
class AcquisitionRequestV1(_Envelope[_AcquisitionRequest]):
    \"\"\"Credential-free acquisition scope; series semantics stay in the registry.\"\"\"

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate(_AcquisitionRequest, payload))

    @property
    def schema_id(self) -> Literal["abacus-acquisition-request-v1"]:
        return self._model.schema_id

    @property
    def provider(self) -> Literal["ALFRED"]:
        return self._model.provider

    @property
    def purpose(self) -> SelectionPurpose:
        return self._model.purpose

    @property
    def series_ids(self) -> tuple[SeriesId, ...]:
        return self._model.series_ids

    @property
    def observation_start(self) -> str:
        return self._model.observation_start

    @property
    def observation_end(self) -> str:
        return self._model.observation_end

    @property
    def realtime_start(self) -> str:
        return self._model.realtime_start

    @property
    def realtime_end(self) -> str:
        return self._model.realtime_end

    @property
    def options(self) -> FetchOptions:
        value = self._model.options
        return FetchOptions(timeout=value.timeout, retries=value.retries, page_limit=value.page_limit)


@dataclass(frozen=True, init=False)
class ArchiveManifestV1(_Envelope[_ArchiveManifest]):
    \"\"\"Snapshot description, without a claim of integrity or scientific approval.\"\"\"

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate(_ArchiveManifest, payload))

    @property
    def schema_id(self) -> Literal["abacus-archive-manifest-v1"]:
        return self._model.schema_id

    @property
    def request(self) -> AcquisitionRequestV1:
        return AcquisitionRequestV1(self._model.request.model_dump(mode="json"))

    @property
    def retrieved_at_utc(self) -> datetime:
        return self._model.retrieved_at_utc

    @property
    def raw_observation_count(self) -> int:
        return self._model.raw_observation_count

    @property
    def availability_convention(self) -> AvailabilityConvention:
        return self._model.availability_convention


__all__ += [
    "CsvSnapshotManifestV1", "CsvObservationV1", "CsvReceiptV1", "CsvContractValidationError",
    "CsvContractIssue", "CsvDeclarationReferenceV1", "CsvFileCommitmentV1", "CsvPageCountV1",
    "CsvSeriesCountV1", "CsvDateProvenanceV1", "CsvVersionsV1", "CSV_SELECTION_COLUMNS_V1",
    "CSV_MANIFEST_COLUMNS_V1", "CSV_OBSERVATION_COLUMNS_V1", "CSV_RECEIPT_COLUMNS_V1",
]

# Wire contract, prior to any reader/writer implementation:
# data/alfred/<purpose>/selection.csv -> snapshots/<acquisition_sha256>/manifest.csv
# Each snapshot also contains observations.csv and receipts.csv. Optional originals
# are data/_raw/alfred/<entity_sha256>.body, never serialized as a path in evidence.
# All CSV is UTF-8 (no BOM), LF, comma separated, QUOTE_ALL with doubled quotes and
# exactly these columns. Integers use decimal; floats use finite Python repr;
# null uses an empty cell plus raw_value_type=null. Strings (including '.') retain
# exact bytes. Observation order is requested series, date, realtime_start/end;
# receipts are requested series, metadata:0, then ascending observations page.
# JSON cells use to_json()/identity_bytes_v1; receipt timestamps use six-digit UTC Z
# text. Embedded archive time retains ArchiveManifestV1 serialization. Nullable
# receipt status/digest use empty cells. Counts exclude headers. selection schema_id
# is abacus-csv-selection-v1; snapshot_id is the full acquisition_artifact_sha256.
# Both manifest.csv schema_id and its envelope schema_id are abacus-csv-snapshot-manifest-v1.
# Reader/writer own CSV parsing, bounds, ordering, completeness and byte checks.
# Compute observations/receipts commitments AFTER those CSV bytes; finish/hash
# manifest.csv next; selection.csv binds those finished bytes. No hash cycle.
CSV_SELECTION_COLUMNS_V1: Final = ("schema_id", "snapshot_id", "manifest_sha256")
CSV_MANIFEST_COLUMNS_V1: Final = ("schema_id", "manifest_json")
CSV_OBSERVATION_COLUMNS_V1: Final = ("series", "date", "realtime_start", "realtime_end", "raw_value_type", "raw_value")
CSV_RECEIPT_COLUMNS_V1: Final = (
    "receipt_id", "series", "role", "page_index", "endpoint", "request_json", "retrieved_at_utc",
    "status_code", "body_kind", "entity_sha256", "payload_json",
)


class CsvContractIssue(TypedDict):
    type: Literal["invalid_csv_contract"]
    loc: tuple[()]
    msg: str


class CsvContractValidationError(ValueError):
    \"\"\"A fixed diagnostic with no rejected inputs or underlying error context.\"\"\"

    def __init__(self) -> None:
        super().__init__("Invalid CSV snapshot contract.")

    def errors(self) -> list[CsvContractIssue]:
        return [{"type": "invalid_csv_contract", "loc": (), "msg": str(self)}]


def _validate_csv[ModelT: BaseModel](model: type[ModelT], payload: object) -> ModelT:
    try:
        return model.model_validate(_safe_json(payload))
    except (ValidationError, ValueError):
        pass
    raise CsvContractValidationError() from None


@dataclass(frozen=True, init=False)
class _CsvEnvelope[ModelT: BaseModel](_Envelope[ModelT]):
    @classmethod
    def from_json(cls, data: str | bytes) -> Self:
        try:
            payload = decode_json(data)
        except JSONValueError:
            pass
        else:
            return cls(payload)
        raise CsvContractValidationError() from None


type _Digest = Annotated[str, BeforeValidator(_identity_digest)]
type _Text = Annotated[str, BeforeValidator(_identity_text)]
type _Date = Annotated[str, BeforeValidator(canonical_date)]
type _Utc = Annotated[str, BeforeValidator(_identity_utc)]
type _Id = Annotated[SeriesId, BeforeValidator(as_series_id)]


def _one(value: object) -> Literal[1]:
    if type(value) is not int or value != 1:
        raise ValueError("Expected integer one.")
    return 1


def _raw_scalar(value: object) -> str | int | float | None:
    checked = as_json_value(value)
    if checked is None or (type(checked) in (str, int, float) and isinstance(checked, (str, int, float))):
        return checked
    raise ValueError("Expected a lossless raw scalar.")


class _CsvObservation(_StrictModel):
    series: _Id
    date: _Date
    realtime_start: _Date
    realtime_end: _Date
    raw_value_type: Literal["str", "int", "float", "null"]
    raw_value: Annotated[str | int | float | None, BeforeValidator(_raw_scalar)]

    @model_validator(mode="after")
    def _scalar_tag(self) -> Self:
        expected = "null" if self.raw_value is None else type(self.raw_value).__name__
        if self.raw_value_type != expected or self.realtime_start > self.realtime_end:
            raise ValueError("Invalid raw observation shape.")
        return self


@dataclass(frozen=True, init=False)
class CsvObservationV1(_CsvEnvelope[_CsvObservation]):
    \"\"\"Typed *decoded* CSV row, before central ALFRED semantic normalization.

    The future reader decodes raw_value_type without inference before this call.
    Numeric strings remain strings; this boundary does not parse provider numbers.
    \"\"\"

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate_csv(_CsvObservation, payload))

    def to_source(self) -> SourceObservationV1:
        row = self._model
        return SourceObservationV1(row.series, row.date, row.realtime_start, row.realtime_end, row.raw_value)


class _MetadataParameters(_StrictModel):
    series_id: _Id
    file_type: Literal["json"]


class _ObservationParameters(_MetadataParameters):
    observation_start: _Date
    observation_end: _Date
    realtime_start: Literal["1776-07-04"]
    realtime_end: Literal["9999-12-31"]
    output_type: Annotated[Literal[1], BeforeValidator(_one)]
    limit: int = Field(ge=1, le=100000)
    offset: int = Field(ge=0)
    sort_order: Literal["asc"]

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.observation_start > self.observation_end:
            raise ValueError("Unordered observation bounds.")
        return self


class _CsvReceipt(_StrictModel):
    receipt_id: _Text
    series: _Id
    role: ReceiptRole
    page_index: int = Field(ge=0)
    endpoint: ReceiptEndpoint
    request_json: dict[str, JSONValue]
    retrieved_at_utc: _Utc
    status_code: int | None = Field(ge=200, le=299)
    body_kind: ReceiptBodyKind
    entity_sha256: _Digest | None
    payload_json: dict[str, JSONValue]

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if self.receipt_id != f"{self.series}:{self.role}:{self.page_index}":
            raise ValueError("Invalid receipt identity.")
        if self.role == "metadata":
            if self.page_index != 0 or self.endpoint != "series":
                raise ValueError("Invalid metadata receipt.")
            request = _MetadataParameters.model_validate(self.request_json)
        else:
            if self.endpoint != "series/observations":
                raise ValueError("Invalid observation receipt.")
            request = _ObservationParameters.model_validate(self.request_json)
        if request.series_id != self.series:
            raise ValueError("Receipt scope mismatch.")
        if (self.body_kind == "http_entity_bytes") != (self.entity_sha256 is not None):
            raise ValueError("Receipt body commitment mismatch.")
        return self


@dataclass(frozen=True, init=False)
class CsvReceiptV1(_CsvEnvelope[_CsvReceipt]):
    \"\"\"Decoded receipt columns. Local byte state is deliberately not a CSV field.

    request_json/payload_json are decoded JSON objects here, not encoded strings.
    Scope values are sanitized and never contain api_key, even a redacted one.
    A valid envelope cannot prove its payload matches unavailable provider bytes.
    \"\"\"

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate_csv(_CsvReceipt, payload))

    def to_reference(self, *, local_body_availability: LocalBodyAvailability = "not_checked") -> ReceiptReferenceV1:
        row = self._model
        if row.body_kind == "http_entity_bytes":
            valid = local_body_availability in ("not_checked", "raw_bytes_not_distributed", "available_unverified", "verified")
        else:
            valid = local_body_availability == "not_applicable"
        if not valid:
            raise CsvContractValidationError()
        return ReceiptReferenceV1(
            receipt_id=row.receipt_id, series=row.series, role=row.role, page_index=row.page_index,
            endpoint=row.endpoint, request=row.request_json, retrieved_at_utc=row.retrieved_at_utc,
            status_code=row.status_code, body_kind=row.body_kind, entity_sha256=row.entity_sha256,
            payload=row.payload_json, local_body_availability=local_body_availability,
        )


class _CsvSource(_StrictModel):
    provider: Literal["ALFRED"] = "ALFRED"
    api_origin: Literal["https://api.stlouisfed.org/fred"] = "https://api.stlouisfed.org/fred"
    metadata_endpoint: Literal["series"] = "series"
    observations_endpoint: Literal["series/observations"] = "series/observations"
    output_type: Annotated[Literal[1], BeforeValidator(_one)] = 1
    units: Literal["lin"] = "lin"
    archive_mode: Literal["full_vintage"] = "full_vintage"
    value_semantics: Literal["native_untransformed"] = "native_untransformed"


class _DeclarationReference(_StrictModel):
    series: _Id
    declaration_sha256: _Digest


@dataclass(frozen=True, slots=True)
class CsvDeclarationReferenceV1:
    \"\"\"Digest from declaration_sha256_v1 of the unchanged central declaration.

    The reader resolves this ordered reference against its validated registry and
    verifies the digest. The manifest never revalidates that declaration itself.
    \"\"\"
    series: SeriesId
    declaration_sha256: str


class _FileCommitment(_StrictModel):
    sha256: _Digest
    byte_count: int = Field(ge=1)
    row_count: int = Field(ge=0)


@dataclass(frozen=True, slots=True)
class CsvFileCommitmentV1:
    sha256: str
    byte_count: int
    row_count: int


class _SnapshotFiles(_StrictModel):
    observations: _FileCommitment = Field(alias="observations.csv")
    receipts: _FileCommitment = Field(alias="receipts.csv")


class _PageCount(_StrictModel):
    page_index: int = Field(ge=0)
    offset: int = Field(ge=0)
    row_count: int = Field(ge=0)
    total_count: int = Field(ge=0)


@dataclass(frozen=True, slots=True)
class CsvPageCountV1:
    page_index: int
    offset: int
    row_count: int
    total_count: int


class _SeriesCount(_StrictModel):
    series: _Id
    metadata_receipt_count: Annotated[Literal[1], BeforeValidator(_one)] = 1
    observation_count: int = Field(ge=0)
    pages: list[_PageCount] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class CsvSeriesCountV1:
    series: SeriesId
    metadata_receipt_count: Literal[1]
    observation_count: int
    pages: tuple[CsvPageCountV1, ...]


class _CsvDateProvenance(_StrictModel):
    # This is the existing DateProvenance record, with no stronger release claim.
    raw_realtime_start_source: Literal["ALFRED date-only realtime_start"] = "ALFRED date-only realtime_start"
    precision: Literal["day"] = "day"
    known_at_policy: Literal["realtime_start + 1 calendar day at 00:00 UTC"] = "realtime_start + 1 calendar day at 00:00 UTC"
    verified_source_release_timestamp: None = None
    verified_source_release_timestamp_status: Literal["absent_unverified"] = "absent_unverified"
    scoring_truth_policy: Literal["earliest supplied archive, not certified original release"] = "earliest supplied archive, not certified original release"


class CsvDateProvenanceV1(TypedDict):
    raw_realtime_start_source: Literal["ALFRED date-only realtime_start"]
    precision: Literal["day"]
    known_at_policy: Literal["realtime_start + 1 calendar day at 00:00 UTC"]
    verified_source_release_timestamp: None
    verified_source_release_timestamp_status: Literal["absent_unverified"]
    scoring_truth_policy: Literal["earliest supplied archive, not certified original release"]


class _CsvVersions(_StrictModel):
    serializer: Literal["abacus-csv-utf8-lf-v1"] = "abacus-csv-utf8-lf-v1"
    normalizer: Literal["abacus-alfred-normalizer-v1"] = "abacus-alfred-normalizer-v1"
    observations: Literal["abacus-csv-observations-v1"] = "abacus-csv-observations-v1"
    receipts: Literal["abacus-csv-receipts-v1"] = "abacus-csv-receipts-v1"
    selection: Literal["abacus-csv-selection-v1"] = "abacus-csv-selection-v1"


class CsvVersionsV1(TypedDict):
    serializer: Literal["abacus-csv-utf8-lf-v1"]
    normalizer: Literal["abacus-alfred-normalizer-v1"]
    observations: Literal["abacus-csv-observations-v1"]
    receipts: Literal["abacus-csv-receipts-v1"]
    selection: Literal["abacus-csv-selection-v1"]


class _CsvSnapshotManifest(_StrictModel):
    schema_id: Literal["abacus-csv-snapshot-manifest-v1"] = "abacus-csv-snapshot-manifest-v1"
    archive: _ArchiveManifest
    source: _CsvSource = Field(default_factory=_CsvSource)
    declarations: list[_DeclarationReference] = Field(min_length=1)
    config_sha256: _Digest
    resource_sha256: _Digest
    source_code_sha256: _Digest
    versions: _CsvVersions = Field(default_factory=_CsvVersions)
    date_provenance: _CsvDateProvenance = Field(default_factory=_CsvDateProvenance)
    series_counts: list[_SeriesCount] = Field(min_length=1)
    files: _SnapshotFiles
    economic_content_sha256: _Digest
    acquisition_artifact_sha256: _Digest

    @model_validator(mode="after")
    def _scope(self) -> Self:
        request = self.archive.request
        if (request.realtime_start, request.realtime_end) != ("1776-07-04", "9999-12-31"):
            raise ValueError("CSV requires the native full archive.")
        ids = list(request.series_ids)
        if [row.series for row in self.declarations] != ids or [row.series for row in self.series_counts] != ids:
            raise ValueError("Ordered declaration/count scope mismatch.")
        observations = sum(row.observation_count for row in self.series_counts)
        receipts = sum(row.metadata_receipt_count + len(row.pages) for row in self.series_counts)
        if observations != self.archive.raw_observation_count or observations != self.files.observations.row_count:
            raise ValueError("Observation count mismatch.")
        if receipts != self.files.receipts.row_count:
            raise ValueError("Receipt count mismatch.")
        for series in self.series_counts:
            offset = 0
            for index, page in enumerate(series.pages):
                if (page.page_index, page.offset, page.total_count) != (index, offset, series.observation_count):
                    raise ValueError("Page count mismatch.")
                offset += page.row_count
            if offset != series.observation_count:
                raise ValueError("Page row count mismatch.")
        return self


@dataclass(frozen=True, init=False)
class CsvSnapshotManifestV1(_CsvEnvelope[_CsvSnapshotManifest]):
    \"\"\"Frozen CSV envelope; acceptance is not integrity or provider proof.

    archive embeds the unchanged ArchiveManifestV1 including its request. Retrieval
    must be the maximum successful receipt UTC timestamp; the reader cross-checks
    that value and all declared counts/digests against the actual source files.
    Declaration digests reference validated central declarations; resource/source
    fingerprints bind supplied bytes, without claiming original-source access.
    Economic and acquisition identities exclude file commitments and this envelope.
    \"\"\"

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate_csv(_CsvSnapshotManifest, payload))

    def to_dict(self) -> dict[str, JSONValue]:
        return {key: as_json_value(value) for key, value in self._model.model_dump(mode="json", by_alias=True).items()}

    @property
    def archive(self) -> ArchiveManifestV1:
        return ArchiveManifestV1(self._model.archive.model_dump(mode="json"))

    @property
    def request(self) -> AcquisitionRequestV1:
        return self.archive.request

    @property
    def schema_id(self) -> Literal["abacus-csv-snapshot-manifest-v1"]:
        return self._model.schema_id

    @property
    def source(self) -> SourceIdentityV1:
        return SourceIdentityV1()

    @property
    def declarations(self) -> tuple[CsvDeclarationReferenceV1, ...]:
        return tuple(CsvDeclarationReferenceV1(row.series, row.declaration_sha256) for row in self._model.declarations)

    @property
    def series_counts(self) -> tuple[CsvSeriesCountV1, ...]:
        return tuple(CsvSeriesCountV1(row.series, row.metadata_receipt_count, row.observation_count,
                                     tuple(CsvPageCountV1(p.page_index, p.offset, p.row_count, p.total_count) for p in row.pages))
                     for row in self._model.series_counts)

    @property
    def observations_file(self) -> CsvFileCommitmentV1:
        value = self._model.files.observations
        return CsvFileCommitmentV1(value.sha256, value.byte_count, value.row_count)

    @property
    def receipts_file(self) -> CsvFileCommitmentV1:
        value = self._model.files.receipts
        return CsvFileCommitmentV1(value.sha256, value.byte_count, value.row_count)

    @property
    def versions(self) -> CsvVersionsV1:
        value = self._model.versions
        return {"serializer": value.serializer, "normalizer": value.normalizer, "observations": value.observations,
                "receipts": value.receipts, "selection": value.selection}

    @property
    def date_provenance(self) -> CsvDateProvenanceV1:
        value = self._model.date_provenance
        return {"raw_realtime_start_source": value.raw_realtime_start_source, "precision": value.precision,
                "known_at_policy": value.known_at_policy, "verified_source_release_timestamp": value.verified_source_release_timestamp,
                "verified_source_release_timestamp_status": value.verified_source_release_timestamp_status,
                "scoring_truth_policy": value.scoring_truth_policy}

    @property
    def config_sha256(self) -> str:
        return self._model.config_sha256

    @property
    def resource_sha256(self) -> str:
        return self._model.resource_sha256

    @property
    def source_code_sha256(self) -> str:
        return self._model.source_code_sha256

    @property
    def economic_content_sha256(self) -> str:
        return self._model.economic_content_sha256

    @property
    def acquisition_artifact_sha256(self) -> str:
        return self._model.acquisition_artifact_sha256
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/delivery.py"] = """\
\"\"\"Readable notebook delivery v1; this module bootstraps with stdlib alone.

The v1 inventory below is closed. Files occupy sorted, stable-ID code cells
tagged FILE_TAG and PATH_TAG + path; their sole statement assigns a canonical
multiline UTF-8 literal to _ABACUS_FILES[path]. MANIFEST_TAG identifies one
literal _ABACUS_MANIFEST assignment. CFG_TAG identifies the ordinary cell with
the existing class CFG defaults. Other cells retain their IDs, order and text.

SHA-256 projections are domain-separated, length-framed UTF-8 bytes (8-byte
unsigned big-endian lengths). Source and resource projections frame each sorted
path and its EXACT bytes. Execution frames their full hex identities followed
by each ordinary code cell, in order. Only the tagged class CFG's VERSION value
(V1--V5 -> "VX") and BUILD_ID value (-> "<derived-build-id>") are normalized.
The manifest is wholly derived from the fixed inventory and these projections;
it and payload cells contribute no second code input. IDs, metadata, narrative,
outputs and execution counts are excluded. No notebook/export self-hash enters
any projection. BUILD_ID is the execution digest's first 12 characters, for
display only. Consistency is not authentication of arbitrary notebook code.

Extraction preserves ordinary code order, but does not bind payload positions
relative to ordinary cells. Integration MUST enforce a canonical executable
prefix: file-table initialization, sorted payload block, manifest, then bootstrap
and early helper dispatch, all before scientific definitions. Moving a payload
past bootstrap must fail that integration check even if data identities match.

Resource bytes are explicit, opaque inputs. Excerpt provenance/locator parity
and configuration semantics belong to the promotion worker and central series
validator. No filesystem search, acquisition, optional dependency or exporter
is involved here. The future exporter must use genuine pinned PythonExporter.

DeliverySession is retained across reruns. Declare every required module on its
first import; later unknown imports require restart. Each checked callback
compares the immutable load record, current delivery, disk bytes, module objects,
origins, package paths, and callable/module attributes. It does not attest
arbitrary mutations inside Python objects. Use checked_call at BOTH definition
and child-fit boundaries, with a freshly parsed delivery on every reuse.
\"\"\"

import ast
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from threading import RLock
from types import ModuleType
from typing import Literal, Protocol, cast

__all__ = [
    "SOURCE_PATHS", "RESOURCE_PATHS", "INVENTORY", "HELPER_PATH", "FILE_TAG",
    "PATH_TAG", "MANIFEST_TAG", "CFG_TAG", "DeliveryError", "DeliveryLimits",
    "FilePayload", "FileDigest", "DeliveryManifest", "Delivery", "LoadRecord",
    "DeliverySession", "CheckedOperation", "create_delivery", "verify_delivery",
    "render_file_cell", "parse_file_cell", "file_cell_id", "render_manifest",
    "parse_notebook", "refresh_notebook_identities", "materialize",
    "verify_materialization", "bootstrap_module",
]

SOURCE_PATHS = tuple(sorted((
    "src/abacus_core/__init__.py", "src/abacus_core/alignment.py",
    "src/abacus_core/alfred.py",
    "src/abacus_core/alfred_types.py", "src/abacus_core/cache.py",
    "src/abacus_core/cache_writer.py", "src/abacus_core/contracts.py",
    "src/abacus_core/delivery.py", "src/abacus_core/diagnostics.py",
    "src/abacus_core/provenance.py", "src/abacus_core/scaling.py",
    "src/abacus_core/py.typed", "src/abacus_core/series.py",
    "src/abacus_core/temporal.py", "src/abacus_core/timing.py",
    "src/abacus_core/transformations.py",
    "src/abacus_core/transport.py", "src/abacus_core/types.py",
    "notebook/abacus_alignment.py", "notebook/abacus_alfred.py",
    "notebook/abacus_diagnostics.py", "notebook/abacus_scaling.py",
    "notebook/abacus_temporal.py", "notebook/abacus_series.py",
    "notebook/abacus_timing.py", "notebook/abacus_transformations.py",
    "notebook/abacus_provenance.py", "pyproject.toml", "requirements-ci.txt",
    "requirements-typing.in", "requirements-typing.lock",
)))
RESOURCE_PATHS = (
    "config/alfred_series.json", "config/macro_data_contract.json",
    "resources/evidence/combined.excerpt.md",
    "resources/evidence/companion.excerpt.md", "resources/evidence/snapshot.json",
)
INVENTORY = tuple(sorted(SOURCE_PATHS + RESOURCE_PATHS))
HELPER_PATH = "src/abacus_core/delivery.py"
FILE_TAG = "abacus-delivery-file-v1"
PATH_TAG = "abacus-delivery-path:"
MANIFEST_TAG = "abacus-delivery-manifest-v1"
CFG_TAG = "abacus-delivery-cfg-v1"
_FORMAT = "abacus-readable-delivery-v1"
_LOCK = RLock()
type _JSON = None | bool | int | float | str | list[_JSON] | dict[str, _JSON]
type ErrorCode = Literal[
    "INVALID_NOTEBOOK", "INVALID_DELIVERY", "INVALID_PATH", "LIMIT_EXCEEDED",
    "IDENTITY_MISMATCH", "ROOT_CONFLICT", "RESTART_REQUIRED",
    "CONCURRENT_CHANGE", "IO_ERROR", "REFRESH_DURABILITY_UNCERTAIN",
]


class DeliveryError(ValueError):
    \"\"\"Fixed safe diagnostics; never include payloads, paths or exception text.\"\"\"

    def __init__(self, code: ErrorCode) -> None:
        self.code = code
        super().__init__("Abacus delivery: " + code)


@dataclass(frozen=True, slots=True)
class DeliveryLimits:
    notebook_bytes: int = 8 * 1024 * 1024
    file_bytes: int = 1024 * 1024
    total_file_bytes: int = 4 * 1024 * 1024
    cells: int = 512
    json_depth: int = 64

    def __post_init__(self) -> None:
        for value, ceiling in (
            (self.notebook_bytes, 8 * 1024 * 1024),
            (self.file_bytes, 1024 * 1024),
            (self.total_file_bytes, 4 * 1024 * 1024),
            (self.cells, 512), (self.json_depth, 64),
        ):
            if type(value) is not int or not 0 < value <= ceiling:
                raise DeliveryError("LIMIT_EXCEEDED")


@dataclass(frozen=True, slots=True)
class FilePayload:
    path: str
    content: bytes


@dataclass(frozen=True, slots=True)
class FileDigest:
    path: str
    kind: Literal["source", "resource"]
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class DeliveryManifest:
    format: str
    files: tuple[FileDigest, ...]
    source_sha256: str
    resource_sha256: str
    execution_sha256: str

    @property
    def build_id(self) -> str:
        return self.execution_sha256[:12]


@dataclass(frozen=True, slots=True)
class Delivery:
    manifest: DeliveryManifest
    files: tuple[FilePayload, ...]
    code: tuple[str, ...]
    cfg_index: int

    def file_table(self) -> dict[str, bytes]:
        \"\"\"Return a caller-owned table; no mutable state escapes the delivery.\"\"\"
        return {file.path: file.content for file in self.files}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hex(value: object) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise DeliveryError("INVALID_DELIVERY")
    return value


def _path(value: str) -> None:
    if type(value) is not str or re.fullmatch(r"[a-zA-Z0-9_./-]{1,240}", value) is None:
        raise DeliveryError("INVALID_PATH")
    if value.startswith("/") or any(part in ("", ".", "..") for part in value.split("/")):
        raise DeliveryError("INVALID_PATH")


def _utf8(data: bytes) -> str:
    try:
        return data.decode("utf-8", errors="strict")
    except UnicodeError:
        pass
    raise DeliveryError("INVALID_DELIVERY")


def _encoded(text: str) -> bytes:
    try:
        return text.encode("utf-8", errors="strict")
    except UnicodeError:
        pass
    raise DeliveryError("INVALID_DELIVERY")


def _files(files: Sequence[FilePayload], limits: DeliveryLimits) -> tuple[FilePayload, ...]:
    if len(files) != len(INVENTORY):
        raise DeliveryError("INVALID_DELIVERY")
    result = tuple(files)
    total = 0
    for item in result:
        if type(item) is not FilePayload or type(item.content) is not bytes:
            raise DeliveryError("INVALID_DELIVERY")
        _path(item.path)
        if len(item.content) > limits.file_bytes:
            raise DeliveryError("LIMIT_EXCEEDED")
        _utf8(item.content)
        total += len(item.content)
    if total > limits.total_file_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    if tuple(item.path for item in result) != INVENTORY:
        raise DeliveryError("INVALID_DELIVERY")
    return result


def _framed_hash(domain: str, parts: Sequence[bytes]) -> str:
    digest = hashlib.sha256(("abacus-delivery/" + domain + "/v1\\0").encode("ascii"))
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def _tree(source: str) -> ast.Module:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        pass
    raise DeliveryError("INVALID_NOTEBOOK")


def _cfg_fields(source: str) -> tuple[ast.Constant, ast.Constant]:
    classes = [node for node in _tree(source).body if isinstance(node, ast.ClassDef) and node.name == "CFG"]
    if len(classes) != 1:
        raise DeliveryError("INVALID_NOTEBOOK")
    fields: dict[str, ast.Constant] = {}
    for node in classes[0].body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("VERSION", "BUILD_ID"):
                    if len(node.targets) != 1 or target.id in fields or not isinstance(node.value, ast.Constant):
                        raise DeliveryError("INVALID_NOTEBOOK")
                    fields[target.id] = node.value
    if set(fields) != {"VERSION", "BUILD_ID"}:
        raise DeliveryError("INVALID_NOTEBOOK")
    version, build = fields["VERSION"], fields["BUILD_ID"]
    if version.value not in ("V1", "V2", "V3", "V4", "V5") or type(build.value) is not str:
        raise DeliveryError("INVALID_NOTEBOOK")
    if re.fullmatch(r"[0-9a-f]{12}|__BUILD_ID__", build.value) is None:
        raise DeliveryError("INVALID_NOTEBOOK")
    return version, build


def _replace_nodes(source: str, changes: Sequence[tuple[ast.Constant, str]]) -> str:
    lines = _encoded(source).splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    edits = []
    for node, replacement in changes:
        if node.end_lineno is None or node.end_col_offset is None:
            raise DeliveryError("INVALID_NOTEBOOK")
        edits.append((offsets[node.lineno - 1] + node.col_offset,
                      offsets[node.end_lineno - 1] + node.end_col_offset, _encoded(replacement)))
    data = _encoded(source)
    for start, end, replacement_bytes in sorted(edits, reverse=True):
        data = data[:start] + replacement_bytes + data[end:]
    return _utf8(data)


def _manifest(files: tuple[FilePayload, ...], code: tuple[str, ...], cfg_index: int,
              limits: DeliveryLimits) -> DeliveryManifest:
    _files(files, limits)
    if type(cfg_index) is not int or not 0 <= cfg_index < len(code) or len(code) > limits.cells:
        raise DeliveryError("INVALID_DELIVERY")
    if any(type(cell) is not str for cell in code):
        raise DeliveryError("INVALID_DELIVERY")
    if sum(len(_encoded(cell)) for cell in code) > limits.notebook_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    version, build = _cfg_fields(code[cfg_index])
    normalized = list(code)
    normalized[cfg_index] = _replace_nodes(code[cfg_index], (
        (version, '"VX"'), (build, '"<derived-build-id>"'),
    ))
    identities = []
    for kind, paths in (("source", SOURCE_PATHS), ("resource", RESOURCE_PATHS)):
        parts: list[bytes] = []
        for file in files:
            if file.path in paths:
                parts.extend((_encoded(file.path), file.content))
        identities.append(_framed_hash(kind, parts))
    source, resource = identities
    execution = _framed_hash("execution", [source.encode("ascii"), resource.encode("ascii")]
                             + [_encoded(cell) for cell in normalized])
    return DeliveryManifest(_FORMAT, tuple(FileDigest(
        file.path, "source" if file.path in SOURCE_PATHS else "resource",
        len(file.content), _sha(file.content),
    ) for file in files), source, resource, execution)


def create_delivery(files: Sequence[FilePayload], code: Sequence[str], *, cfg_index: int,
                    limits: DeliveryLimits = DeliveryLimits()) -> Delivery:
    \"\"\"Explicit authoring API. Sort files by INVENTORY; code excludes payload/manifest cells.

    Computes only derived fields. The returned code has CFG.BUILD_ID filled in;
    consumers must render that code, not the stale input CFG cell.
    \"\"\"
    owned_files, owned_code = _files(files, limits), tuple(code)
    manifest = _manifest(owned_files, owned_code, cfg_index, limits)
    updated = list(owned_code)
    _, build = _cfg_fields(updated[cfg_index])
    updated[cfg_index] = _replace_nodes(updated[cfg_index], ((build, json.dumps(manifest.build_id)),))
    return Delivery(manifest, owned_files, tuple(updated), cfg_index)


def verify_delivery(delivery: Delivery, *, limits: DeliveryLimits = DeliveryLimits()) -> None:
    \"\"\"Repeat actual byte/identity checks; a public dataclass is not an attestation.\"\"\"
    if (type(delivery) is not Delivery or type(delivery.files) is not tuple
            or type(delivery.code) is not tuple):
        raise DeliveryError("INVALID_DELIVERY")
    expected = _manifest(delivery.files, delivery.code, delivery.cfg_index, limits)
    if delivery.manifest != expected:
        raise DeliveryError("IDENTITY_MISMATCH")
    if _cfg_fields(delivery.code[delivery.cfg_index])[1].value != expected.build_id:
        raise DeliveryError("IDENTITY_MISMATCH")


def file_cell_id(path: str) -> str:
    _path(path)
    return "abacus-file-" + _sha(_encoded(path))[:32]


def render_file_cell(file: FilePayload, *, limits: DeliveryLimits = DeliveryLimits()) -> str:
    \"\"\"Canonical multiline spelling, including empty/no-final-newline files.

    Backslashes, triple quotes and control bytes escape; ordinary newlines and
    Unicode remain readable. Escaped framing newlines add no payload bytes.
    \"\"\"
    _path(file.path)
    if type(file.content) is not bytes or len(file.content) > limits.file_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    text = _utf8(file.content).replace("\\\\", "\\\\\\\\").replace('\"\"\"', '\\\\"\\\\"\\\\"')
    text = "".join(f"\\\\x{ord(char):02x}" if ord(char) < 32 and char not in "\\n\\t" else char for char in text)
    return "_ABACUS_FILES[" + json.dumps(file.path) + '] = \"\"\"\\\\\\n' + text + '\\\\\\n\"\"\"\\n'


def parse_file_cell(source: str, *, limits: DeliveryLimits = DeliveryLimits()) -> FilePayload:
    if len(_encoded(source)) > 4 * limits.file_bytes + 512:
        raise DeliveryError("LIMIT_EXCEEDED")
    body = _tree(source).body
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or len(body[0].targets) != 1:
        raise DeliveryError("INVALID_NOTEBOOK")
    target = body[0].targets[0]
    if (not isinstance(target, ast.Subscript) or not isinstance(target.value, ast.Name)
            or target.value.id != "_ABACUS_FILES" or not isinstance(target.slice, ast.Constant)
            or type(target.slice.value) is not str or not isinstance(body[0].value, ast.Constant)
            or type(body[0].value.value) is not str):
        raise DeliveryError("INVALID_NOTEBOOK")
    # literal_eval, never eval/exec: the edited helper is also only data here.
    payload: object = ast.literal_eval(body[0].value)
    file = FilePayload(target.slice.value, _encoded(cast(str, payload)))
    if render_file_cell(file, limits=limits) != source:
        raise DeliveryError("INVALID_NOTEBOOK")
    return file


def render_manifest(manifest: DeliveryManifest) -> str:
    value = {
        "format": manifest.format,
        "files": [{"path": file.path, "kind": file.kind, "size": file.size, "sha256": file.sha256}
                  for file in manifest.files],
        "source_sha256": manifest.source_sha256, "resource_sha256": manifest.resource_sha256,
        "execution_sha256": manifest.execution_sha256,
    }
    return "_ABACUS_MANIFEST = " + json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\\n"


def _object(value: object) -> dict[str, _JSON]:
    if type(value) is not dict:
        raise DeliveryError("INVALID_NOTEBOOK")
    return cast(dict[str, _JSON], value)


def _array(value: object) -> list[_JSON]:
    if type(value) is not list:
        raise DeliveryError("INVALID_NOTEBOOK")
    return cast(list[_JSON], value)


def _string(value: object) -> str:
    if type(value) is not str:
        raise DeliveryError("INVALID_NOTEBOOK")
    return value


def _keys(value: dict[str, _JSON], keys: set[str]) -> None:
    if set(value) != keys:
        raise DeliveryError("INVALID_NOTEBOOK")


def _unique(pairs: list[tuple[str, _JSON]]) -> dict[str, _JSON]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise DeliveryError("INVALID_NOTEBOOK")
    return result


def _check_json(value: object, depth: int) -> None:
    if depth < 0:
        raise DeliveryError("LIMIT_EXCEEDED")
    if isinstance(value, dict):
        for key, child in value.items():
            _encoded(_string(key))
            _check_json(child, depth - 1)
    elif isinstance(value, list):
        for child in value:
            _check_json(child, depth - 1)
    elif isinstance(value, str):
        _encoded(value)
    elif isinstance(value, float) and not math.isfinite(value):
        raise DeliveryError("INVALID_NOTEBOOK")


def _parse_manifest(source: str) -> DeliveryManifest:
    # Rendering uses JSON-compatible Python literals only. JSON decoding also
    # rejects duplicate keys which ast.literal_eval would silently collapse.
    prefix = "_ABACUS_MANIFEST = "
    if not source.startswith(prefix):
        raise DeliveryError("INVALID_NOTEBOOK")
    value = None
    try:
        value = _object(json.loads(source[len(prefix):], object_pairs_hook=_unique))
    except (ValueError, RecursionError):
        pass
    if value is None:
        raise DeliveryError("INVALID_NOTEBOOK")
    _keys(value, {"format", "files", "source_sha256", "resource_sha256", "execution_sha256"})
    if value["format"] != _FORMAT:
        raise DeliveryError("INVALID_DELIVERY")
    files = []
    for raw in _array(value["files"]):
        item = _object(raw)
        _keys(item, {"path", "kind", "size", "sha256"})
        path, kind, size = _string(item["path"]), item["kind"], item["size"]
        _path(path)
        if kind not in ("source", "resource") or type(size) is not int or size < 0:
            raise DeliveryError("INVALID_DELIVERY")
        files.append(FileDigest(path, cast(Literal["source", "resource"], kind), size, _hex(item["sha256"])))
    manifest = DeliveryManifest(_FORMAT, tuple(files), _hex(value["source_sha256"]),
                                _hex(value["resource_sha256"]), _hex(value["execution_sha256"]))
    if render_manifest(manifest) != source:
        raise DeliveryError("INVALID_NOTEBOOK")
    return manifest


@dataclass(frozen=True, slots=True)
class _Notebook:
    document: dict[str, _JSON]
    delivery: Delivery
    manifest_index: int
    cfg_cell_index: int


def _source(cell: dict[str, _JSON]) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(_string(part) for part in _array(source))


def _notebook(data: bytes, limits: DeliveryLimits, *, stale: bool) -> _Notebook:
    if type(data) is not bytes or len(data) > limits.notebook_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    doc = None
    try:
        doc = _object(json.loads(_utf8(data), object_pairs_hook=_unique))
    except (ValueError, RecursionError):
        pass
    if doc is None:
        raise DeliveryError("INVALID_NOTEBOOK")
    _check_json(doc, limits.json_depth)
    _keys(doc, {"nbformat", "nbformat_minor", "metadata", "cells"})
    if type(doc["nbformat"]) is not int or doc["nbformat"] != 4 or type(doc["nbformat_minor"]) is not int or doc["nbformat_minor"] != 5:
        raise DeliveryError("INVALID_NOTEBOOK")
    _object(doc["metadata"])
    cells = _array(doc["cells"])
    if len(cells) > limits.cells:
        raise DeliveryError("LIMIT_EXCEEDED")
    ids: set[str] = set()
    files: list[FilePayload] = []
    code: list[str] = []
    manifest: DeliveryManifest | None = None
    manifest_index = cfg_index = cfg_cell_index = -1
    for index, raw_cell in enumerate(cells):
        cell = _object(raw_cell)
        required = {"id", "cell_type", "metadata", "source"}
        if cell.get("cell_type") == "code":
            required |= {"execution_count", "outputs"}
        elif cell.get("cell_type") not in ("markdown", "raw"):
            raise DeliveryError("INVALID_NOTEBOOK")
        if set(cell) not in (required, required | {"attachments"}) or not required <= set(cell):
            raise DeliveryError("INVALID_NOTEBOOK")
        cell_id = _string(cell["id"])
        if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cell_id) is None or cell_id in ids:
            raise DeliveryError("INVALID_NOTEBOOK")
        ids.add(cell_id)
        tags = [_string(tag) for tag in _array(_object(cell["metadata"]).get("tags", []))]
        if len(tags) != len(set(tags)):
            raise DeliveryError("INVALID_NOTEBOOK")
        reserved = [tag for tag in tags if tag.startswith("abacus-delivery-")]
        source = _source(cell)
        if cell["cell_type"] != "code":
            if reserved:
                raise DeliveryError("INVALID_NOTEBOOK")
            continue
        count = cell["execution_count"]
        if count is not None and (type(count) is not int or count < 0):
            raise DeliveryError("INVALID_NOTEBOOK")
        for output in _array(cell["outputs"]):
            if _object(output).get("output_type") not in ("stream", "display_data", "execute_result", "error"):
                raise DeliveryError("INVALID_NOTEBOOK")
        if FILE_TAG in tags:
            file = parse_file_cell(source, limits=limits)
            if set(reserved) != {FILE_TAG, PATH_TAG + file.path} or cell_id != file_cell_id(file.path):
                raise DeliveryError("INVALID_NOTEBOOK")
            files.append(file)
        elif MANIFEST_TAG in tags:
            if reserved != [MANIFEST_TAG] or cell_id != MANIFEST_TAG or manifest is not None:
                raise DeliveryError("INVALID_NOTEBOOK")
            manifest, manifest_index = _parse_manifest(source), index
        else:
            if reserved:
                if reserved != [CFG_TAG] or cfg_index != -1:
                    raise DeliveryError("INVALID_NOTEBOOK")
                cfg_index, cfg_cell_index = len(code), index
            code.append(source)
    if manifest is None or cfg_index < 0:
        raise DeliveryError("INVALID_NOTEBOOK")
    delivery = Delivery(manifest, _files(files, limits), tuple(code), cfg_index)
    if stale:
        # Refresh can replace only known derived fields, never inventory edits.
        expected = _manifest(delivery.files, delivery.code, cfg_index, limits)
        if tuple((file.path, file.kind) for file in manifest.files) != tuple((file.path, file.kind) for file in expected.files):
            raise DeliveryError("INVALID_DELIVERY")
    else:
        verify_delivery(delivery, limits=limits)
    return _Notebook(doc, delivery, manifest_index, cfg_cell_index)


def parse_notebook(data: bytes, *, limits: DeliveryLimits = DeliveryLimits()) -> Delivery:
    \"\"\"Parse bounded nbformat 4.5 JSON as data; stale identities fail closed.\"\"\"
    return _notebook(data, limits, stale=False).delivery


def _source_spans(text: str) -> dict[int, tuple[int, int]]:
    \"\"\"Locate source JSON values without reserializing unrelated notebook bytes.

    Called only after full bounded JSON/schema validation. raw_decode consumes
    strings/scalars; the walk retains JSON offsets rather than editing by regex.
    \"\"\"
    decoder = json.JSONDecoder()
    spans: dict[int, tuple[int, int]] = {}

    def space(index: int) -> int:
        while index < len(text) and text[index] in " \\n\\r\\t":
            index += 1
        return index

    def walk(index: int, path: tuple[str | int, ...]) -> int:
        index = space(index)
        if len(path) == 3 and path[0] == "cells" and path[2] == "source":
            _, end = decoder.raw_decode(text, index)
            spans[cast(int, path[1])] = (index, end)
            return end
        opening = text[index]
        if opening not in "[{":
            return decoder.raw_decode(text, index)[1]
        closing = "]" if opening == "[" else "}"
        index, number = space(index + 1), 0
        while text[index] != closing:
            key: str | int = number
            if opening == "{":
                key_value, index = decoder.raw_decode(text, index)
                key, index = cast(str, key_value), space(index)
                index = space(index + 1)
            index = space(walk(index, path + (key,)))
            number += 1
            if text[index] == ",":
                index = space(index + 1)
        return index + 1

    walk(0, ())
    return spans


def _refreshed_bytes(data: bytes, notebook: _Notebook, limits: DeliveryLimits) -> bytes:
    delivery = create_delivery(notebook.delivery.files, notebook.delivery.code,
                               cfg_index=notebook.delivery.cfg_index, limits=limits)
    text = _utf8(data)
    spans = _source_spans(text)
    cells = _array(notebook.document["cells"])
    edits = []
    for index, source in ((notebook.manifest_index, render_manifest(delivery.manifest)),
                          (notebook.cfg_cell_index, delivery.code[delivery.cfg_index])):
        old = _object(cells[index])["source"]
        if _source(_object(cells[index])) == source:
            continue
        value: str | list[str] = source if isinstance(old, str) else source.splitlines(keepends=True)
        start, end = spans[index]
        edits.append((start, end, json.dumps(value, ensure_ascii=False)))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    result = _encoded(text)
    parse_notebook(result, limits=limits)
    return result


@contextmanager
def _directory(path: Path) -> Iterator[int]:
    \"\"\"Open each explicit absolute component without following symlinks.\"\"\"
    if not path.is_absolute() or ".." in path.parts or str(path) != os.path.normpath(str(path)):
        raise DeliveryError("INVALID_PATH")
    fd = -1
    failed = False
    try:
        fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        for part in path.parts[1:]:
            new_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new_fd
        yield fd
    except OSError:
        failed = True
    finally:
        if fd >= 0:
            os.close(fd)
    if failed:
        raise DeliveryError("IO_ERROR")


def _read_at(fd: int, name: str, limit: int) -> tuple[bytes, os.stat_result]:
    child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        before = os.fstat(child)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise DeliveryError("INVALID_PATH")
        if before.st_size > limit:
            raise DeliveryError("LIMIT_EXCEEDED")
        with os.fdopen(os.dup(child), "rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise DeliveryError("LIMIT_EXCEEDED")
        after = os.fstat(child)
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise DeliveryError("CONCURRENT_CHANGE")
        return data, before
    finally:
        os.close(child)


def refresh_notebook_identities(notebook_path: Path, *, expected_sha256: str,
                                limits: DeliveryLimits = DeliveryLimits()) -> Delivery:
    \"\"\"Explicit stale-identity refresh using this previously verified helper.

    No current export equality or edited-code execution. Only manifest/CFG
    source values are patched; all other raw JSON bytes are retained. Writers
    must coordinate: advisory flock plus an immediate byte/inode recheck guards
    atomic replace, but POSIX has no compare-and-swap against an uncooperative
    editor racing between that final check and rename. An expected digest never
    authorizes mixing in selected local source files; no such inputs exist here.
    REFRESH_DURABILITY_UNCERTAIN means replacement already occurred but directory
    fsync failed: reread the changed notebook; do not assume the original remains.
    \"\"\"
    _hex(expected_sha256)
    with _directory(notebook_path.parent) as parent:
        temporary = ".abacus-delivery-refresh-" + secrets.token_hex(12)
        created = False
        published = False
        failure: ErrorCode = "IO_ERROR"
        lock_fd = -1
        try:
            lock_fd = os.open(notebook_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            data, original = _read_at(parent, notebook_path.name, limits.notebook_bytes)
            if _sha(data) != expected_sha256 or os.fstat(lock_fd).st_ino != original.st_ino:
                raise DeliveryError("CONCURRENT_CHANGE")
            parsed = _notebook(data, limits, stale=True)
            updated = _refreshed_bytes(data, parsed, limits)
            target = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             stat.S_IMODE(original.st_mode), dir_fd=parent)
            created = True
            with os.fdopen(target, "wb") as stream:
                stream.write(updated)
                stream.flush()
                os.fsync(stream.fileno())
            current, current_stat = _read_at(parent, notebook_path.name, limits.notebook_bytes)
            if current != data or (original.st_dev, original.st_ino) != (current_stat.st_dev, current_stat.st_ino):
                raise DeliveryError("CONCURRENT_CHANGE")
            os.replace(temporary, notebook_path.name, src_dir_fd=parent, dst_dir_fd=parent)
            created = False
            published = True
            os.fsync(parent)
            return parse_notebook(updated, limits=limits)
        except OSError:
            failure = "REFRESH_DURABILITY_UNCERTAIN" if published else "IO_ERROR"
        finally:
            if lock_fd >= 0:
                os.close(lock_fd)
            if created:
                os.unlink(temporary, dir_fd=parent)
        raise DeliveryError(failure)


def _directories() -> set[str]:
    return {str(parent) for path in INVENTORY for parent in Path(path).parents if str(parent) != "."}


def _verify_tree(fd: int, files: Mapping[str, bytes], *, prefix: str = "") -> None:
    if stat.S_IMODE(os.fstat(fd).st_mode) & 0o222:
        raise DeliveryError("ROOT_CONFLICT")
    expected = {path[len(prefix):].split("/")[0] for path in files if path.startswith(prefix)}
    names = []
    with os.scandir(fd) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > len(expected):
                raise DeliveryError("ROOT_CONFLICT")
    if set(names) != expected:
        raise DeliveryError("ROOT_CONFLICT")
    for name in sorted(names):
        path = prefix + name
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            try:
                _verify_tree(child, files, prefix=path + "/")
            finally:
                os.close(child)
        elif path in files and stat.S_ISREG(info.st_mode) and not info.st_mode & 0o222:
            if info.st_size != len(files[path]):
                raise DeliveryError("ROOT_CONFLICT")
            data, _ = _read_at(fd, name, len(files[path]))
            if data != files[path]:
                raise DeliveryError("ROOT_CONFLICT")
        else:
            raise DeliveryError("ROOT_CONFLICT")


def verify_materialization(delivery: Delivery, root: Path, *, limits: DeliveryLimits = DeliveryLimits()) -> None:
    \"\"\"Exact inventory, immutable modes, no links, and actual bytes on EVERY call.\"\"\"
    verify_delivery(delivery, limits=limits)
    with _directory(root) as fd:
        _verify_tree(fd, delivery.file_table())


def materialize(delivery: Delivery, root: Path, *, limits: DeliveryLimits = DeliveryLimits()) -> Path:
    \"\"\"Create a new explicit root, or reuse a byte-identical immutable root.

    Parent must exist. Never chmod/overwrite an existing tree. Failed new writes
    leave a conflicting incomplete root, never a valid delivery or silent repair.
    \"\"\"
    verify_delivery(delivery, limits=limits)
    with _directory(root.parent) as parent:
        exists = False
        try:
            os.mkdir(root.name, 0o700, dir_fd=parent)
        except FileExistsError:
            exists = True
        if exists:
            verify_materialization(delivery, root, limits=limits)
            return root
        with _directory(root) as fd:
            for directory in sorted(_directories(), key=lambda item: (item.count("/"), item)):
                os.mkdir(directory, 0o700, dir_fd=fd)
            for file in delivery.files:
                target = os.open(file.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400, dir_fd=fd)
                with os.fdopen(target, "wb") as stream:
                    stream.write(file.content)
                    stream.flush()
                    os.fsync(stream.fileno())
            for directory in sorted(_directories(), reverse=True):
                os.chmod(directory, 0o500, dir_fd=fd, follow_symlinks=False)
            os.fchmod(fd, 0o500)
            _verify_tree(fd, delivery.file_table())
    return root


def bootstrap_module(delivery: Delivery) -> ModuleType:
    \"\"\"Execute ONLY the verified helper in a new private namespace, not sys.modules.

    No authenticity claim: the consumer must trust the notebook's source. This
    helper deliberately avoids postponed dataclass annotations, so its private
    bootstrap needs neither sys.modules registration nor a custom importer.
    \"\"\"
    verify_delivery(delivery)
    namespace = ModuleType("_abacus_delivery_bootstrap")
    source = delivery.file_table()[HELPER_PATH]
    try:
        exec(compile(source, "<abacus-delivery-bootstrap>", "exec"), namespace.__dict__)
        return namespace
    except Exception:
        pass
    raise DeliveryError("INVALID_DELIVERY")


@dataclass(frozen=True, slots=True)
class _ModuleBinding:
    name: str
    module: ModuleType
    origin: str
    package_path: tuple[str, ...] | None
    attributes: tuple[tuple[str, object], ...]


@dataclass(frozen=True, slots=True)
class LoadRecord:
    \"\"\"Immutable observation returned only by a session's verified import.

    Constructing a lookalike cannot install a record into a fresh session.
    Module references intentionally preserve object identity, not deep copies.
    \"\"\"
    source_sha256: str
    resource_sha256: str
    execution_sha256: str
    root: Path
    modules: tuple[_ModuleBinding, ...]


class CheckedOperation[T_co](Protocol):
    def __call__(self) -> T_co:
        pass


def _module_paths(root: Path) -> dict[str, str]:
    result = {}
    for path in SOURCE_PATHS:
        if path.startswith("src/") and path.endswith(".py"):
            name = path[4:-3].replace("/", ".").removesuffix(".__init__")
            result[name] = str(root / path)
        elif path.startswith("notebook/"):
            result[Path(path).stem] = str(root / path)
    return result


def _loaded_names() -> set[str]:
    wrappers = {Path(path).stem for path in SOURCE_PATHS if path.startswith("notebook/")}
    return {name for name in sys.modules if name == "abacus_core" or name.startswith("abacus_core.") or name in wrappers}


def _binding(name: str, expected_origin: str) -> _ModuleBinding:
    module = sys.modules.get(name)
    if not isinstance(module, ModuleType):
        raise DeliveryError("RESTART_REQUIRED")
    origin = module.__dict__.get("__file__")
    spec = module.__dict__.get("__spec__")
    if origin != expected_origin or not isinstance(spec, importlib.machinery.ModuleSpec) or spec.origin != expected_origin:
        raise DeliveryError("RESTART_REQUIRED")
    package_path: tuple[str, ...] | None = None
    if "__path__" in module.__dict__:
        raw_path = module.__dict__["__path__"]
        if type(raw_path) is not list or raw_path != [str(Path(expected_origin).parent)]:
            raise DeliveryError("RESTART_REQUIRED")
        package_path = (str(Path(expected_origin).parent),)
    attributes = tuple(sorted((key, value) for key, value in module.__dict__.items()
                              if callable(value) or isinstance(value, ModuleType)))
    return _ModuleBinding(name, module, expected_origin, package_path, attributes)


class DeliverySession:
    \"\"\"One process/kernel load lifetime. Keep this exact object across reruns.\"\"\"

    def __init__(self) -> None:
        self._record: LoadRecord | None = None

    @property
    def record(self) -> LoadRecord | None:
        return self._record

    def import_verified(self, delivery: Delivery, root: Path, *,
                        modules: Sequence[str] = ("abacus_core.delivery",)) -> LoadRecord:
        \"\"\"Ordinary qualified imports from verified files; never replace modules.\"\"\"
        with _LOCK:
            if self._record is not None:
                self.verify_current(delivery)
                if root != self._record.root or not set(modules) <= {item.name for item in self._record.modules}:
                    raise DeliveryError("RESTART_REQUIRED")
                return self._record
            if _loaded_names():
                raise DeliveryError("RESTART_REQUIRED")
            verify_materialization(delivery, root)
            paths = _module_paths(root)
            if not modules or len(set(modules)) != len(modules) or any(name not in paths for name in modules):
                raise DeliveryError("INVALID_DELIVERY")
            old_path, old_bytecode = list(sys.path), sys.dont_write_bytecode
            failed = False
            try:
                sys.path[:0] = [str(root / "src"), str(root / "notebook")]
                sys.dont_write_bytecode = True
                importlib.invalidate_caches()
                for name in modules:
                    importlib.import_module(name)
                names = _loaded_names()
                if not names <= paths.keys():
                    raise DeliveryError("RESTART_REQUIRED")
                bindings = tuple(_binding(name, paths[name]) for name in sorted(names))
                verify_materialization(delivery, root)
            except Exception:
                # A partial import is unknown loaded state. Never purge/swizzle it.
                failed = True
            finally:
                sys.path[:] = old_path
                sys.dont_write_bytecode = old_bytecode
            if failed:
                raise DeliveryError("RESTART_REQUIRED")
            self._record = LoadRecord(delivery.manifest.source_sha256, delivery.manifest.resource_sha256,
                                      delivery.manifest.execution_sha256, root, bindings)
            return self._record

    def verify_current(self, delivery: Delivery) -> LoadRecord:
        \"\"\"Fail before executable definitions or fit, including loaded-A/current-B.\"\"\"
        record = self._record
        if record is None:
            raise DeliveryError("RESTART_REQUIRED")
        failed = False
        try:
            verify_delivery(delivery)
            if (record.source_sha256, record.resource_sha256, record.execution_sha256) != (
                delivery.manifest.source_sha256, delivery.manifest.resource_sha256, delivery.manifest.execution_sha256,
            ):
                raise DeliveryError("RESTART_REQUIRED")
            verify_materialization(delivery, record.root)
            if _loaded_names() != {binding.name for binding in record.modules}:
                raise DeliveryError("RESTART_REQUIRED")
            for binding in record.modules:
                current = _binding(binding.name, binding.origin)
                if (current.module is not binding.module or current.package_path != binding.package_path
                        or len(current.attributes) != len(binding.attributes)
                        or any(a != b or first is not second for (a, first), (b, second)
                               in zip(current.attributes, binding.attributes, strict=True))):
                    raise DeliveryError("RESTART_REQUIRED")
        except (DeliveryError, OSError):
            failed = True
        if failed:
            raise DeliveryError("RESTART_REQUIRED")
        return record

    def checked_call[T](self, delivery: Delivery, operation: CheckedOperation[T]) -> T:
        with _LOCK:
            self.verify_current(delivery)
            return operation()
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/diagnostics.py"] = """\
\"\"\"Pure, release-agnostic diagnostics for a monthly value frame.

The diagnostic contract consumes the already selected monthly transformation
output.  It does not acquire data, select vintages, fit a model, or choose a
transformation.  A stationarity implementation is deliberately injected by
the caller so importing this module remains data-only.
\"\"\"
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real
import re
from typing import Literal, cast

import pandas as pd

__all__ = ["DiagnosticReport", "StationarityStatus", "diagnose_monthly"]

type StationarityStatus = Literal["passed", "insufficient_sample", "failed", "unavailable"]

_STATUSES: tuple[StationarityStatus, ...] = (
    "passed", "insufficient_sample", "failed", "unavailable",
)
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_DATE_COLUMNS: tuple[str, ...] = ("period_end", "date", "month")
_VALUE_COLUMNS: tuple[str, ...] = ("value", "y")
_METADATA_ID_KEYS: tuple[str, ...] = (
    "transformation_ids", "transformations", "transformation_id", "transformation",
)


def _text(value: object, label: str) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _digest(value: object, label: str) -> str:
    text = _text(value, label)
    if _DIGEST_PATTERN.fullmatch(text) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _column(frame: pd.DataFrame, candidates: tuple[str, ...], label: str) -> str:
    present = tuple(name for name in candidates if name in frame.columns)
    if len(present) != 1:
        if not present:
            raise ValueError(f"Monthly frame requires one {label} column")
        raise ValueError(f"Monthly frame has multiple {label} columns")
    return present[0]


def _timestamp(value: object) -> pd.Timestamp:
    try:
        parsed = pd.Timestamp(cast(str | int | float, value))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Monthly dates must be valid timestamps") from error
    if pd.isna(parsed):
        raise ValueError("Monthly dates must be present")
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    if parsed != parsed.normalize() or parsed.day != parsed.days_in_month:
        raise ValueError("Monthly dates must be midnight month-end timestamps")
    return parsed


def _optional_float(value: object) -> float | None:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Monthly values must be scalar real numbers or missing")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Monthly values must be scalar real numbers or missing") from error
    if math.isnan(result):
        return None
    if not math.isfinite(result):
        raise ValueError("Monthly values must be finite when present")
    return result


def _missing_flag(value: object) -> bool:
    if type(value) is not bool or not isinstance(value, bool):
        raise ValueError("Monthly missing flags must be boolean")
    return value


def _transformation_ids(
    supplied: Sequence[str] | None,
    metadata: Mapping[str, object] | None,
) -> tuple[str, ...]:
    if supplied is not None and metadata is not None:
        raise ValueError("Provide transformation_ids or metadata, not both")
    raw: object
    scalar_allowed = False
    if supplied is not None:
        raw = supplied
    elif metadata is not None:
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        keys = tuple(key for key in _METADATA_ID_KEYS if key in metadata)
        if len(keys) != 1:
            raise ValueError("metadata must declare one transformation id field")
        raw = metadata[keys[0]]
        scalar_allowed = keys[0] in ("transformation_id", "transformation")
    else:
        raise ValueError("Transformation ids or metadata are required")

    if scalar_allowed and type(raw) is str and isinstance(raw, str):
        items: tuple[object, ...] = (raw,)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        items = tuple(cast(Sequence[object], raw))
    else:
        raise ValueError("Transformation ids must be a sequence of strings")
    if not items:
        raise ValueError("At least one transformation id is required")

    result: list[str] = []
    for item in items:
        value = _text(item, "Transformation id")
        if value != value.strip():
            raise ValueError("Transformation ids must not have surrounding whitespace")
        if value in result:
            raise ValueError("Transformation ids must be unique")
        result.append(value)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    \"\"\"Immutable, identity-bound summary of one monthly diagnostic input.\"\"\"

    snapshot_id: str
    config_sha256: str
    transform_sha256: str
    date_start: pd.Timestamp | None
    date_end: pd.Timestamp | None
    total_rows: int
    usable_rows: int
    missing_rows: int
    missing_fraction: float
    transformation_ids: tuple[str, ...]
    stationarity_status: StationarityStatus
    stationarity_pvalue: float | None = None
    stationarity_statistic: float | None = None
    failure: str | None = None

    def __post_init__(self) -> None:
        _digest(self.snapshot_id, "snapshot_id")
        _digest(self.config_sha256, "config_sha256")
        _digest(self.transform_sha256, "transform_sha256")
        if (self.date_start is None) != (self.date_end is None):
            raise ValueError("Diagnostic date bounds must be both present or both absent")
        if self.date_start is not None and self.date_end is not None:
            if not isinstance(self.date_start, pd.Timestamp) or not isinstance(self.date_end, pd.Timestamp):
                raise TypeError("Diagnostic date bounds must be timestamps")
            if self.date_start > self.date_end:
                raise ValueError("Diagnostic date bounds must be ordered")
        for label, value in (
            ("total_rows", self.total_rows),
            ("usable_rows", self.usable_rows),
            ("missing_rows", self.missing_rows),
        ):
            if type(value) is not int or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a nonnegative integer")
        if self.usable_rows + self.missing_rows != self.total_rows:
            raise ValueError("Diagnostic row counts must add up")
        if type(self.missing_fraction) is not float or not math.isfinite(self.missing_fraction):
            raise ValueError("missing_fraction must be a finite float")
        expected_fraction = self.missing_rows / self.total_rows if self.total_rows else 0.0
        if self.missing_fraction != expected_fraction:
            raise ValueError("missing_fraction does not match missing_rows")
        if type(self.transformation_ids) is not tuple:
            raise TypeError("transformation_ids must be an immutable tuple")
        _transformation_ids(self.transformation_ids, None)
        if self.stationarity_status not in _STATUSES:
            raise ValueError("Unknown stationarity status")
        for label, optional_value in (
            ("stationarity_pvalue", self.stationarity_pvalue),
            ("stationarity_statistic", self.stationarity_statistic),
        ):
            if optional_value is not None and (
                type(optional_value) is not float or not math.isfinite(optional_value)
            ):
                raise ValueError(f"{label} must be a finite float when present")
        if self.stationarity_pvalue is not None and not 0.0 <= self.stationarity_pvalue <= 1.0:
            raise ValueError("stationarity_pvalue must be between zero and one")
        if self.failure is not None:
            _text(self.failure, "failure")


def _base_report(
    snapshot_id: str,
    config_sha256: str,
    transform_sha256: str,
    dates: tuple[pd.Timestamp, ...],
    usable_rows: int,
    missing_rows: int,
    transformation_ids: tuple[str, ...],
    status: StationarityStatus,
    pvalue: float | None = None,
    statistic: float | None = None,
    failure: str | None = None,
) -> DiagnosticReport:
    total_rows = usable_rows + missing_rows
    return DiagnosticReport(
        snapshot_id=snapshot_id,
        config_sha256=config_sha256,
        transform_sha256=transform_sha256,
        date_start=dates[0] if dates else None,
        date_end=dates[-1] if dates else None,
        total_rows=total_rows,
        usable_rows=usable_rows,
        missing_rows=missing_rows,
        missing_fraction=missing_rows / total_rows if total_rows else 0.0,
        transformation_ids=transformation_ids,
        stationarity_status=status,
        stationarity_pvalue=pvalue,
        stationarity_statistic=statistic,
        failure=failure,
    )


def diagnose_monthly(
    frame: pd.DataFrame,
    snapshot_id: str,
    config_sha256: str,
    transform_sha256: str,
    transformation_ids: Sequence[str] | None = None,
    *,
    metadata: Mapping[str, object] | None = None,
    checker: Callable[[pd.Series[float]], float] | None = None,
    min_sample: int = 12,
    criterion: Callable[[float], bool] | None = None,
    pvalue_threshold: float | None = None,
) -> DiagnosticReport:
    \"\"\"Summarize a selected monthly transformation and an optional check.

    The frame must contain one of ``period_end``/``date``/``month`` and one
    of ``value``/``y``.  Dates must be unique, midnight month ends.  Missing
    values are represented by null numeric values; an optional ``missing``
    column must agree with those nulls.  ``metadata`` may declare ids under
    ``transformation_ids`` or ``transformations`` (sequences), or under the
    singular ``transformation_id``/``transformation`` keys.

    A checker is called only for at least ``min_sample`` finite values.  Its
    finite p-value is recorded.  ``passed`` requires ``criterion`` or the
    declared inclusive ``pvalue_threshold``; a checker result alone never
    establishes stationarity.  Checker and criterion exceptions are converted
    into fixed failure text so external exception contents cannot enter the
    report.
    \"\"\"
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    snapshot = _digest(snapshot_id, "snapshot_id")
    config = _digest(config_sha256, "config_sha256")
    transform = _digest(transform_sha256, "transform_sha256")
    ids = _transformation_ids(transformation_ids, metadata)
    if type(min_sample) is not int or not isinstance(min_sample, int) or min_sample <= 0:
        raise ValueError("min_sample must be a positive integer")
    if checker is not None and not callable(checker):
        raise TypeError("checker must be callable")
    if criterion is not None and not callable(criterion):
        raise TypeError("criterion must be callable")
    if criterion is not None and pvalue_threshold is not None:
        raise ValueError("Provide criterion or pvalue_threshold, not both")
    threshold: float | None
    if pvalue_threshold is not None:
        if (isinstance(pvalue_threshold, bool) or not isinstance(pvalue_threshold, Real)
                or not math.isfinite(float(pvalue_threshold))
                or not 0.0 <= float(pvalue_threshold) <= 1.0):
            raise ValueError("pvalue_threshold must be a finite number between zero and one")
        threshold = float(pvalue_threshold)
    else:
        threshold = None

    date_column = _column(frame, _DATE_COLUMNS, "date")
    value_column = _column(frame, _VALUE_COLUMNS, "value")
    raw_dates = cast(list[object], frame[date_column].tolist())
    raw_values = cast(list[object], frame[value_column].tolist())
    raw_missing = (
        cast(list[object], frame["missing"].tolist()) if "missing" in frame.columns else None
    )
    rows: list[tuple[pd.Timestamp, float | None]] = []
    for position, (raw_date, raw_value) in enumerate(zip(raw_dates, raw_values, strict=True)):
        date = _timestamp(raw_date)
        value = _optional_float(raw_value)
        if raw_missing is not None:
            declared_missing = _missing_flag(raw_missing[position])
            if declared_missing != (value is None):
                raise ValueError("Monthly missing flags must agree with null values")
        rows.append((date, value))
    rows.sort(key=lambda row: row[0])
    dates = tuple(row[0] for row in rows)
    if len(set(dates)) != len(dates):
        raise ValueError("Monthly dates must be unique")
    usable_values = tuple(value for _, value in rows if value is not None)
    usable_rows = len(usable_values)
    missing_rows = len(rows) - usable_rows

    if checker is None:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "unavailable", failure="stationarity checker unavailable",
        )
    if usable_rows < min_sample:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "insufficient_sample", failure="finite sample is below min_sample",
        )

    sample = pd.Series(usable_values, dtype="float64")
    try:
        raw_pvalue = checker(sample.copy(deep=True))
    except Exception:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "failed", failure="stationarity checker raised an exception",
        )
    if isinstance(raw_pvalue, bool) or not isinstance(raw_pvalue, Real):
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "failed", failure="stationarity checker returned an invalid result",
        )
    pvalue = float(raw_pvalue)
    if not math.isfinite(pvalue) or not 0.0 <= pvalue <= 1.0:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "failed", failure="stationarity checker returned an invalid result",
        )
    if threshold is not None:
        passed = pvalue <= threshold
    elif criterion is None:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "failed", pvalue=pvalue, failure="stationarity criterion was not declared",
        )
    else:
        try:
            decision = criterion(pvalue)
        except Exception:
            return _base_report(
                snapshot, config, transform, dates, usable_rows, missing_rows, ids,
                "failed", pvalue=pvalue, failure="stationarity criterion raised an exception",
            )
        if type(decision) is not bool or not isinstance(decision, bool):
            return _base_report(
                snapshot, config, transform, dates, usable_rows, missing_rows, ids,
                "failed", pvalue=pvalue, failure="stationarity criterion returned an invalid result",
            )
        passed = decision
    return _base_report(
        snapshot, config, transform, dates, usable_rows, missing_rows, ids,
        "passed" if passed else "failed", pvalue=pvalue,
        failure=None if passed else "stationarity criterion was not met",
    )
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/provenance.py"] = """\
\"\"\"Legacy fingerprints plus pure versioned CSV identity projections.

These captures retain the legacy normalization rules, including missing/raw world
records. They neither validate finite events nor certify a provenance policy.

EconomicContentV1, AcquisitionArtifactV1 and DerivationIdentityV1 define distinct
acyclic identities. Their projections consume validated semantic records. Carrier
scalar checks do not independently establish normalized raw/event linkage, page
completeness, payload-to-row equality, raw-body/payload linkage, qualification or
a fit. The reader owns those checks using the existing central validators.
Imports remain stdlib-only; Pydantic and scientific types are type-checking only.
\"\"\"

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, SupportsIndex, SupportsInt, TypedDict, TypeGuard

from .types import AvailabilityConvention, Cadence, JSONValue, SeriesId, as_json_value, as_series_id, canonical_date

if TYPE_CHECKING:
    from .alfred_types import RawObservation
    from .contracts import AcquisitionRequestV1
    from .series import SeriesDeclaration

__all__ = [
    "canonical_hash", "capture_panel", "capture_edges", "PanelData", "PanelCapture",
    "RecordRows", "RecordSource", "ListConvertible", "EdgeIndex", "EdgeCapture", "EdgeInteger",
    "SourceObservationV1", "SourceMetadataV1", "SourceIdentityV1", "ReceiptReferenceV1",
    "ReceiptBodyKind", "LocalBodyAvailability", "ReceiptRole", "ReceiptEndpoint",
    "EconomicObservationV1", "EconomicContentV1", "AcquisitionArtifactV1", "DerivationIdentityV1",
    "IdentityValidationError", "identity_bytes_v1", "economic_content_projection_v1",
    "acquisition_artifact_projection_v1", "derivation_identity_projection_v1",
    "economic_content_sha256_v1", "acquisition_artifact_sha256_v1", "derivation_identity_sha256_v1",
    "declaration_sha256_v1",
]


class RecordRows(Protocol):
    \"\"\"The sortable row collection returned by a dataframe-like record source.\"\"\"

    def sort(self, *, key: Callable[[object], str]) -> None: ...


class RecordSource(Protocol):
    \"\"\"A dataframe-like source retaining its complete, possibly missing records.\"\"\"

    def to_dict(self, orient: Literal["records"], /) -> RecordRows: ...


class PanelData(TypedDict):
    time_index: Iterable[object]
    node_names: Iterable[object]
    node_class: Iterable[object]
    X: object
    feature_policy: NotRequired[object]
    source_events: NotRequired[RecordSource | None]
    world_events: NotRequired[RecordSource | None]


class _PanelMetadata(TypedDict):
    node_names: list[object]
    node_class: list[object]
    feature_policy: object
    origins: list[str]


class PanelCapture(_PanelMetadata):
    input_hash: str
    world_hash: str


class ListConvertible[T](Protocol):
    \"\"\"The shared numpy/tensor duck interface; no tensor engine is imported.\"\"\"

    def tolist(self) -> T: ...


type EdgeInteger = str | bytes | bytearray | SupportsInt | SupportsIndex


class EdgeIndex(Protocol):
    @property
    def T(self) -> ListConvertible[Iterable[Iterable[EdgeInteger]]]: ...


class EdgeCapture[Fold, Mode](TypedDict):
    fold: Fold
    graph_mode: Mode
    edges: list[list[int]]
    relation_counts: dict[str, int]
    topology_hash: str
    topology_scope: str


def _is_dict(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _is_sequence(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return isinstance(value, (list, tuple))


def _tolist(value: object) -> object:
    method: object = getattr(value, "tolist")
    if not callable(method):
        raise TypeError(f"'{type(method).__name__}' object is not callable")
    result: object = method()
    return result


def _normalize(item: object) -> JSONValue:
    if _is_dict(item):
        return {str(key): _normalize(value) for key, value in item.items()}
    if _is_sequence(item):
        return [_normalize(value) for value in item]
    if hasattr(item, "tolist"):
        return _normalize(_tolist(item))
    if isinstance(item, float) and not math.isfinite(item):
        return {"nonfinite": str(item)}
    if item is None or isinstance(item, (str, int, float, bool)):
        return item
    return str(item)


def canonical_hash(value: object) -> str:
    \"\"\"Hash the legacy normalized JSON, preserving its coercions and ordering.\"\"\"
    payload = json.dumps(_normalize(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def capture_panel(data: PanelData) -> PanelCapture:
    \"\"\"Capture model inputs separately from the order-independent native world.\"\"\"
    origins = [str(value) for value in data["time_index"]]
    panel: _PanelMetadata = dict(
        node_names=list(data["node_names"]), node_class=list(data["node_class"]),
        feature_policy=data.get("feature_policy", "unspecified"), origins=origins,
    )
    world = data.get("world_events", data.get("source_events"))
    if world is None:
        raise ValueError("Source events are required for world provenance")
    rows = world.to_dict("records")
    rows.sort(key=canonical_hash)
    return {
        **panel,
        "input_hash": canonical_hash(dict(**panel, X=data["X"])),
        "world_hash": canonical_hash(rows),
    }


def capture_edges[Fold, Mode](
    edges: tuple[EdgeIndex, ListConvertible[Iterable[EdgeInteger]]],
    fold: Fold,
    graph_mode: Mode,
    node_names: object,
) -> EdgeCapture[Fold, Mode]:
    \"\"\"Capture the supplied graph, retaining legacy integer conversion and zip.\"\"\"
    ei, et = edges
    triples = sorted([int(s), int(t), int(r)] for (s, t), r in zip(ei.T.tolist(), et.tolist()))
    counts: dict[str, int] = {}
    for _, _, relation in triples:
        counts[str(relation)] = counts.get(str(relation), 0) + 1
    return dict(
        fold=fold, graph_mode=graph_mode, edges=triples, relation_counts=counts,
        topology_hash=canonical_hash(dict(node_names=node_names, edges=triples)),
        topology_scope="supplied relation graph; learned adjacency varies by forward pass" if graph_mode == "learned"
        else "graph supplied to training; layer self-loops are implicit",
    )


# The v1 projections below are independent of the three legacy algorithms above.
# They consume centrally validated source/event/policy records, not raw provider
# claims. Scalar checks here establish a wire representation, not event semantics,
# release truth, archive completeness, storage integrity or an executed fit.
type ReceiptBodyKind = Literal["http_entity_bytes", "unavailable_legacy_json", "withheld_sensitive_entity"]
type LocalBodyAvailability = Literal[
    "not_checked", "raw_bytes_not_distributed", "available_unverified", "verified", "not_applicable"
]
type ReceiptRole = Literal["metadata", "observations"]
type ReceiptEndpoint = Literal["series", "series/observations"]


class IdentityValidationError(ValueError):
    def __init__(self) -> None:
        super().__init__("Invalid CSV identity input.")


def _identity_text(value: str) -> str:
    if type(value) is not str or not value or any(ord(char) < 32 for char in value):
        raise IdentityValidationError()
    return value


def _identity_date(value: str) -> str:
    try:
        return canonical_date(value)
    except ValueError:
        pass
    raise IdentityValidationError() from None


def _identity_utc(value: str) -> str:
    \"\"\"UTC text at microsecond precision; Z and +00:00 have identical identity.\"\"\"
    if type(value) is str and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\\.[0-9]{1,6})?(?:Z|\\+00:00)", value
    ):
        try:
            return datetime.fromisoformat(value).isoformat(timespec="microseconds").replace("+00:00", "Z")
        except ValueError:
            pass
    raise IdentityValidationError() from None


def _identity_digest(value: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise IdentityValidationError()
    return value


def _identity_integer(value: int) -> int:
    if type(value) is not int or value < 0:
        raise IdentityValidationError()
    return value


def _identity_series(value: str) -> SeriesId:
    try:
        return as_series_id(value)
    except ValueError:
        pass
    raise IdentityValidationError() from None


def _safe_json(value: object) -> JSONValue:
    \"\"\"Reject credential-shaped evidence; never redact/relabel original bytes.

    Inputs must already be the client's sanitized evidence. No credential is read
    here, so this cannot detect an arbitrary unknown secret embedded in prose.
    \"\"\"
    result = as_json_value(value)

    def visit(item: JSONValue) -> None:
        if isinstance(item, str):
            if re.search(r"(?:api[_-]?key|(?:access[_-]?)?token|authorization|password|secret)\\s*[:=]"
                         r"|https?://[^/\\s]*@", item, re.IGNORECASE):
                raise IdentityValidationError()
        elif isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for key, child in item.items():
                if re.sub(r"[^a-z]", "", key.lower()) in {
                    "apikey", "authorization", "proxyauthorization", "token", "accesstoken",
                    "password", "secret", "cookie", "setcookie", "headers", "requestheaders",
                }:
                    raise IdentityValidationError()
                visit(key)
                visit(child)

    visit(result)
    return result


def _safe_object(value: object) -> dict[str, JSONValue]:
    result = _safe_json(value)
    if not isinstance(result, dict):
        raise IdentityValidationError()
    return result


@dataclass(frozen=True, slots=True)
class SourceObservationV1:
    \"\"\"Lossless raw scalar carrier; ALFRED normalization still validates history.\"\"\"

    series: SeriesId
    date: str
    realtime_start: str
    realtime_end: str
    raw_value: str | int | float | None

    def to_raw_observation(self) -> RawObservation:
        return {"series": self.series, "date": self.date, "realtime_start": self.realtime_start,
                "realtime_end": self.realtime_end, "value": self.raw_value}


@dataclass(frozen=True, slots=True)
class SourceMetadataV1:
    \"\"\"Economic subset of a centrally validated declaration/metadata match.

    Excludes qualification/status/notes and configuration policy. The reader must
    validate provider metadata against the declaration before constructing this.
    \"\"\"

    series: SeriesId
    native_cadence: Cadence
    units: str
    seasonal_adjustment: str
    period_policy: str
    availability_convention: AvailabilityConvention

    @classmethod
    def from_declaration(cls, declaration: SeriesDeclaration) -> SourceMetadataV1:
        return cls(as_series_id(declaration["id"]), declaration["native_cadence"], declaration["units"],
                   declaration["seasonal_adjustment"], declaration["period_policy"],
                   declaration["availability_convention"])


@dataclass(frozen=True, slots=True)
class SourceIdentityV1:
    provider: Literal["ALFRED"] = "ALFRED"
    api_origin: Literal["https://api.stlouisfed.org/fred"] = "https://api.stlouisfed.org/fred"
    metadata_endpoint: Literal["series"] = "series"
    observations_endpoint: Literal["series/observations"] = "series/observations"
    output_type: Literal[1] = 1
    units: Literal["lin"] = "lin"
    archive_mode: Literal["full_vintage"] = "full_vintage"
    value_semantics: Literal["native_untransformed"] = "native_untransformed"

    def to_dict(self) -> dict[str, JSONValue]:
        return {"provider": self.provider, "api_origin": self.api_origin,
                "metadata_endpoint": self.metadata_endpoint, "observations_endpoint": self.observations_endpoint,
                "output_type": self.output_type, "units": self.units, "archive_mode": self.archive_mode,
                "value_semantics": self.value_semantics}


@dataclass(frozen=True, slots=True, init=False)
class ReceiptReferenceV1:
    \"\"\"Historical evidence commitment, with separate *local* verification state.

    There are no response bytes or credential fields. ``verified`` is set only by
    a reader after digest AND strict typed decoded-payload equality checks. Missing
    original bytes retain http_entity_bytes plus their recorded digest. Legacy and
    withheld references have no digest and use not_applicable, never an upgrade.
    \"\"\"

    receipt_id: str
    series: SeriesId
    role: ReceiptRole
    page_index: int
    endpoint: ReceiptEndpoint
    retrieved_at_utc: str
    status_code: int | None
    body_kind: ReceiptBodyKind
    entity_sha256: str | None
    local_body_availability: LocalBodyAvailability
    _request: dict[str, JSONValue] = field(repr=False)
    _payload: dict[str, JSONValue] = field(repr=False)

    def __init__(self, *, receipt_id: str, series: SeriesId, role: ReceiptRole, page_index: int,
                 endpoint: ReceiptEndpoint, request: dict[str, JSONValue], retrieved_at_utc: str,
                 status_code: int | None, body_kind: ReceiptBodyKind, entity_sha256: str | None,
                 payload: dict[str, JSONValue], local_body_availability: LocalBodyAvailability = "not_checked") -> None:
        object.__setattr__(self, "receipt_id", receipt_id)
        object.__setattr__(self, "series", series)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "page_index", page_index)
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "retrieved_at_utc", retrieved_at_utc)
        object.__setattr__(self, "status_code", status_code)
        object.__setattr__(self, "body_kind", body_kind)
        object.__setattr__(self, "entity_sha256", entity_sha256)
        object.__setattr__(self, "local_body_availability", local_body_availability)
        object.__setattr__(self, "_request", _safe_object(request))
        object.__setattr__(self, "_payload", _safe_object(payload))

    @property
    def request(self) -> dict[str, JSONValue]:
        return _safe_object(self._request)

    @property
    def payload(self) -> dict[str, JSONValue]:
        return _safe_object(self._payload)


@dataclass(frozen=True, slots=True)
class EconomicObservationV1:
    \"\"\"Projection of validated events, or centrally normalized ordinary missing.

    Inclusive economic dates and UTC effective availability are explicit inputs;
    this class does not calculate intervals or invent a release timestamp.
    native_value is the normalizer's finite binary64 value, or None for missing.
    \"\"\"

    source: SourceObservationV1
    period_start: str
    period_end: str
    version: str
    effective_available_at_utc: str
    native_value: float | None


@dataclass(frozen=True, slots=True)
class EconomicContentV1:
    series: tuple[SourceMetadataV1, ...]
    observations: tuple[EconomicObservationV1, ...]


@dataclass(frozen=True, slots=True)
class AcquisitionArtifactV1:
    request: AcquisitionRequestV1
    source: SourceIdentityV1
    receipts: tuple[ReceiptReferenceV1, ...]


@dataclass(frozen=True, slots=True)
class DerivationIdentityV1:
    \"\"\"References actual validated policy/code/environment content, never a fit.

    Policy digests refer to the caller's existing canonical policy records. There
    are no defaults, approval flags, new transform definitions or policy validator.
    Ordered panel and actual UTC origins remain order-sensitive.
    \"\"\"

    economic_content_sha256: str
    transform_sha256: str
    target_sha256: str
    timing_sha256: str
    source_policy_sha256: str
    ordered_panel: tuple[SeriesId, ...]
    origins_utc: tuple[str, ...]
    config_sha256: str
    resource_sha256: str
    code_sha256: str
    environment_sha256: str


def identity_bytes_v1(projection: dict[str, JSONValue]) -> bytes:
    \"\"\"UTF-8 JSON, sorted keys, ASCII escapes, compact separators, no NaN/Inf.

    JSON scalars retain their exact type (notably bool versus number). Economic
    numbers alone use normalized binary64 hex strings; -0 and +0 coincide. No CSV,
    manifest, selector, path or local-body state is supplied to these projections.
    \"\"\"
    return json.dumps(as_json_value(projection), sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def declaration_sha256_v1(declaration: SeriesDeclaration) -> str:
    \"\"\"Bind one existing validated declaration without duplicating its validator.\"\"\"
    projection: dict[str, JSONValue] = {"schema_id": "abacus-declaration-reference-v1",
                                        "declaration": _safe_object(declaration)}
    return hashlib.sha256(identity_bytes_v1(projection)).hexdigest()


def economic_content_projection_v1(content: EconomicContentV1) -> dict[str, JSONValue]:
    series: list[JSONValue] = []
    for item in sorted(content.series, key=lambda item: item.series):
        if item.native_cadence not in ("M", "D", "W", "Q") or item.availability_convention != "alfred_realtime_start_next_day_utc":
            raise IdentityValidationError()
        series.append({"series": _identity_series(item.series), "native_cadence": item.native_cadence,
                       "units": _identity_text(item.units), "seasonal_adjustment": _identity_text(item.seasonal_adjustment),
                       "period_policy": _identity_text(item.period_policy),
                       "availability_convention": item.availability_convention})
    ids = [item.series for item in content.series]
    if not ids or len(set(ids)) != len(ids):
        raise IdentityValidationError()
    rows: list[JSONValue] = []
    identities: set[tuple[str, str, str]] = set()
    for row in content.observations:
        raw = row.source
        if raw.raw_value is not None and type(raw.raw_value) not in (str, int, float):
            raise IdentityValidationError()
        if type(raw.raw_value) is float and isinstance(raw.raw_value, float) and not math.isfinite(raw.raw_value):
            raise IdentityValidationError()
        key = (raw.series, _identity_date(raw.date), _identity_date(raw.realtime_start))
        if raw.series not in ids or key in identities:
            raise IdentityValidationError()
        identities.add(key)
        missing = raw.raw_value is None or (type(raw.raw_value) is str and raw.raw_value == ".")
        value = row.native_value
        if missing != (value is None):
            raise IdentityValidationError()
        number: str | None = None
        if value is not None:
            if type(value) not in (int, float):
                raise IdentityValidationError()
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise IdentityValidationError()
            number = (float(value) if value else 0.0).hex()
        rows.append({"series": _identity_series(raw.series), "raw_date": raw.date,
                     "realtime_start": raw.realtime_start, "realtime_end": _identity_date(raw.realtime_end),
                     "period_start": _identity_date(row.period_start), "period_end": _identity_date(row.period_end),
                     "version": _identity_text(row.version), "effective_available_at_utc": _identity_utc(row.effective_available_at_utc),
                     "missing": missing, "native_value_binary64": number})
    # Sorting by full canonical row bytes is specified, including missing rows;
    # input/page order and raw value spellings do not participate.
    rows.sort(key=lambda row: json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    return {"schema_id": "abacus-economic-content-v1", "provider": "ALFRED",
            "interval_bounds": "inclusive_dates", "time_scale": "UTC", "series": series, "observations": rows}


def acquisition_artifact_projection_v1(artifact: AcquisitionArtifactV1) -> dict[str, JSONValue]:
    \"\"\"Requested-series order, then metadata, then ascending zero-based page.

    A receipt ID is ``SERIES:ROLE:PAGE``. This binds roles/pages, not CSV row order.
    Exact entity digests survive absence of optional local bytes. File digests,
    manifest/selector identities and replay timestamps never enter this identity.
    \"\"\"
    ids = artifact.request.series_ids
    if artifact.source != SourceIdentityV1() or type(artifact.source.output_type) is not int:
        raise IdentityValidationError()
    receipts: list[JSONValue] = []
    seen: set[str] = set()
    for receipt in artifact.receipts:
        if receipt.series not in ids or receipt.role not in ("metadata", "observations"):
            raise IdentityValidationError()
        page = _identity_integer(receipt.page_index)
        expected = f"{receipt.series}:{receipt.role}:{page}"
        endpoint = "series" if receipt.role == "metadata" else "series/observations"
        if receipt.receipt_id != expected or expected in seen or receipt.endpoint != endpoint:
            raise IdentityValidationError()
        if receipt.role == "metadata" and page != 0:
            raise IdentityValidationError()
        seen.add(expected)
        if receipt.body_kind == "http_entity_bytes":
            if receipt.entity_sha256 is None or receipt.local_body_availability not in (
                "not_checked", "raw_bytes_not_distributed", "available_unverified", "verified"
            ):
                raise IdentityValidationError()
            _identity_digest(receipt.entity_sha256)
        elif receipt.body_kind not in ("unavailable_legacy_json", "withheld_sensitive_entity") or (
            receipt.entity_sha256 is not None or receipt.local_body_availability != "not_applicable"
        ):
            raise IdentityValidationError()
        status = receipt.status_code
        if status is not None and (type(status) is not int or not 200 <= status < 300):
            raise IdentityValidationError()
        receipts.append({"receipt_id": receipt.receipt_id, "series": receipt.series, "role": receipt.role,
                         "page_index": page, "endpoint": receipt.endpoint, "request": receipt.request,
                         "retrieved_at_utc": _identity_utc(receipt.retrieved_at_utc), "status_code": status,
                         "body_kind": receipt.body_kind, "entity_sha256": receipt.entity_sha256, "payload": receipt.payload})
    ordering = {f"{r.series}:{r.role}:{r.page_index}": (ids.index(r.series), r.role != "metadata", r.page_index)
                for r in artifact.receipts}
    def order(row: JSONValue) -> tuple[int, bool, int]:
        if isinstance(row, dict) and isinstance(row["receipt_id"], str):
            return ordering[row["receipt_id"]]
        raise IdentityValidationError()
    receipts.sort(key=order)
    return {"schema_id": "abacus-acquisition-artifact-v1", "request": artifact.request.to_dict(),
            "source": artifact.source.to_dict(), "receipts": receipts}


def derivation_identity_projection_v1(identity: DerivationIdentityV1) -> dict[str, JSONValue]:
    ids = [_identity_series(item) for item in identity.ordered_panel]
    origins = [_identity_utc(item) for item in identity.origins_utc]
    if not ids or len(set(ids)) != len(ids) or len(set(origins)) != len(origins):
        raise IdentityValidationError()
    return {"schema_id": "abacus-derivation-identity-v1", "economic_content_sha256": _identity_digest(identity.economic_content_sha256),
            "transform_sha256": _identity_digest(identity.transform_sha256), "target_sha256": _identity_digest(identity.target_sha256),
            "timing_sha256": _identity_digest(identity.timing_sha256), "source_policy_sha256": _identity_digest(identity.source_policy_sha256),
            "ordered_panel": list(ids), "origins_utc": list(origins), "config_sha256": _identity_digest(identity.config_sha256),
            "resource_sha256": _identity_digest(identity.resource_sha256), "code_sha256": _identity_digest(identity.code_sha256),
            "environment_sha256": _identity_digest(identity.environment_sha256)}


def economic_content_sha256_v1(content: EconomicContentV1) -> str:
    return hashlib.sha256(identity_bytes_v1(economic_content_projection_v1(content))).hexdigest()


def acquisition_artifact_sha256_v1(artifact: AcquisitionArtifactV1) -> str:
    return hashlib.sha256(identity_bytes_v1(acquisition_artifact_projection_v1(artifact))).hexdigest()


def derivation_identity_sha256_v1(identity: DerivationIdentityV1) -> str:
    return hashlib.sha256(identity_bytes_v1(derivation_identity_projection_v1(identity))).hexdigest()
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/py.typed"] = """\

\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/scaling.py"] = """\
\"\"\"Pure, training-membership-aware scaling for numeric feature arrays.

The scaler accepts the causal feature tensor used by Abacus, with shape
``(time, nodes, channels)``, and the simpler ``(time, channels)`` shape.  Fit
membership is always supplied explicitly as a list or tuple of row positions;
there is no prefix or ``train_end`` interpretation.  A fitted scaler may then
transform any requested rows with its immutable parameters.  Row selection for
transformation is positional and relative to the supplied array, and is not a
second fit-membership contract.

This module deliberately contains no label, fold, model, rolling-window, data
acquisition, or global runtime state.  It is a reusable numeric contract for
callers that already own those policies.
\"\"\"
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

__all__: tuple[str, ...] = (
    "ChannelKind",
    "ScalingTreatment",
    "FeatureArray",
    "ScaledArray",
    "TrainingPositions",
    "ChannelPolicy",
    "ScalerFitRecord",
    "FittedScaler",
    "ScalingError",
    "fit_scaler",
    "fit_channel_scaler",
    "transform_features",
    "inverse_transform_features",
)

type ChannelKind = Literal["numeric", "flag", "age", "coverage"]
type ScalingTreatment = Literal["standardize", "passthrough"]
type FeatureArray = NDArray[np.generic]
type ScaledArray = NDArray[np.float64]
type TrainingPositions = list[int] | tuple[int, ...]

_CHANNEL_KINDS: tuple[ChannelKind, ...] = ("numeric", "flag", "age", "coverage")
_TREATMENTS: tuple[ScalingTreatment, ...] = ("standardize", "passthrough")
_SCALER_SCHEMA = "abacus-channel-scaler-v1"


class ScalingError(ValueError):
    \"\"\"Raised when a feature array or scaling contract is invalid.\"\"\"


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text(value: object, label: str) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise ScalingError(f"{label} must be a nonempty string")
    if value != value.strip():
        raise ScalingError(f"{label} must not have surrounding whitespace")
    return value


def _exact_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ScalingError(f"{label} must be an integer")
    return int(value)


def _policy_payload(
    name: str,
    index: int,
    kind: ChannelKind,
    treatment: ScalingTreatment,
    policy_identity: str,
) -> dict[str, str | int]:
    return {
        "name": name,
        "index": index,
        "kind": kind,
        "treatment": treatment,
        "policy_identity": policy_identity,
    }


@dataclass(frozen=True, slots=True, init=False)
class ChannelPolicy:
    \"\"\"Immutable declaration for one feature channel.

    ``flag`` channels default to passthrough and reject standardization.  The
    other channel kinds default to standardization, while callers may declare
    passthrough explicitly.  If no identity is supplied, a stable SHA-256
    identity is derived from the declaration itself.  ``identity`` and
    ``policy_id`` are accepted as keyword aliases for ``policy_identity`` for
    callers using either terminology.
    \"\"\"

    name: str
    index: int
    kind: ChannelKind
    treatment: ScalingTreatment
    policy_identity: str

    def __init__(
        self,
        name: str,
        index: int,
        kind: ChannelKind = "numeric",
        treatment: ScalingTreatment | None = None,
        policy_identity: str | None = None,
        *,
        identity: str | None = None,
        policy_id: str | None = None,
    ) -> None:
        if policy_identity is not None and identity is not None:
            raise TypeError("Provide policy_identity or identity, not both")
        if policy_identity is not None and policy_id is not None:
            raise TypeError("Provide policy_identity or policy_id, not both")
        if identity is not None and policy_id is not None:
            raise TypeError("Provide identity or policy_id, not both")

        clean_name = _text(name, "Channel name")
        clean_index = _exact_int(index, "Channel index")
        if clean_index < 0:
            raise ScalingError("Channel index must be nonnegative")
        if kind not in _CHANNEL_KINDS:
            raise ScalingError(f"Unknown channel kind: {kind}")

        resolved_treatment: ScalingTreatment
        if treatment is None:
            resolved_treatment = "passthrough" if kind == "flag" else "standardize"
        else:
            if treatment not in _TREATMENTS:
                raise ScalingError(f"Unknown scaling treatment: {treatment}")
            resolved_treatment = treatment
        if kind == "flag" and resolved_treatment != "passthrough":
            raise ScalingError("Flag channels require passthrough treatment")

        supplied_identity = policy_identity or identity or policy_id
        if supplied_identity is not None:
            clean_identity = _text(supplied_identity, "Channel policy identity")
        else:
            clean_identity = _digest(
                {
                    "schema": _SCALER_SCHEMA,
                    "channel": _policy_payload(
                        clean_name,
                        clean_index,
                        kind,
                        resolved_treatment,
                        "derived",
                    ),
                }
            )

        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "index", clean_index)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "treatment", resolved_treatment)
        object.__setattr__(self, "policy_identity", clean_identity)
        self.__post_init__()

    def __post_init__(self) -> None:
        _text(self.name, "Channel name")
        if self.index < 0:
            raise ScalingError("Channel index must be nonnegative")
        if self.kind not in _CHANNEL_KINDS:
            raise ScalingError(f"Unknown channel kind: {self.kind}")
        if self.treatment not in _TREATMENTS:
            raise ScalingError(f"Unknown scaling treatment: {self.treatment}")
        if self.kind == "flag" and self.treatment != "passthrough":
            raise ScalingError("Flag channels require passthrough treatment")
        _text(self.policy_identity, "Channel policy identity")

    @property
    def identity(self) -> str:
        \"\"\"Stable identity alias for the channel policy.\"\"\"
        return self.policy_identity

    @property
    def policy_id(self) -> str:
        \"\"\"Stable policy-id alias for the channel policy.\"\"\"
        return self.policy_identity


def _validate_digest(value: str, label: str) -> None:
    if type(value) is not str or not isinstance(value, str) or len(value) != 64:
        raise ScalingError(f"{label} must be a SHA-256 digest")
    if any(character not in "0123456789abcdef" for character in value):
        raise ScalingError(f"{label} must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class ScalerFitRecord:
    \"\"\"Immutable audit record for one explicit scaler fit.\"\"\"

    fit_positions: tuple[int, ...]
    fit_start: int
    fit_end: int
    channel_policies: tuple[ChannelPolicy, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    constant_channels: tuple[bool, ...]
    fit_policy_identity: str
    parameter_identity: str
    input_ndim: Literal[2, 3]
    channel_count: int

    def __post_init__(self) -> None:
        if type(self.fit_positions) is not tuple or not self.fit_positions:
            raise ScalingError("fit_positions must be a nonempty tuple")
        normalized_positions = tuple(_exact_int(value, "Fit position") for value in self.fit_positions)
        if normalized_positions != self.fit_positions:
            raise ScalingError("fit_positions must contain plain integer values")
        if len(set(self.fit_positions)) != len(self.fit_positions):
            raise ScalingError("fit_positions must be unique")
        if any(value < 0 for value in self.fit_positions):
            raise ScalingError("fit_positions must be nonnegative")

        start = _exact_int(self.fit_start, "fit_start")
        end = _exact_int(self.fit_end, "fit_end")
        if (start, end) != (min(self.fit_positions), max(self.fit_positions)):
            raise ScalingError("fit bounds must match fit_positions")
        if start > end:
            raise ScalingError("fit bounds must be ordered")

        if type(self.channel_policies) is not tuple or not self.channel_policies:
            raise ScalingError("channel_policies must be a nonempty tuple")
        if any(not isinstance(policy, ChannelPolicy) for policy in self.channel_policies):
            raise ScalingError("channel_policies must contain ChannelPolicy values")
        indices = tuple(policy.index for policy in self.channel_policies)
        if indices != tuple(range(self.channel_count)):
            raise ScalingError("channel_policies must cover channels in index order")
        names = tuple(policy.name for policy in self.channel_policies)
        if len(set(names)) != len(names):
            raise ScalingError("channel policy names must be unique")

        for label, values in (
            ("means", self.means),
            ("scales", self.scales),
        ):
            if type(values) is not tuple or len(values) != self.channel_count:
                raise ScalingError(f"{label} must match channel count")
            if any(type(value) is not float or not math.isfinite(value) for value in values):
                raise ScalingError(f"{label} must contain finite floats")
        if type(self.constant_channels) is not tuple or len(self.constant_channels) != self.channel_count:
            raise ScalingError("constant_channels must match channel count")
        if any(type(value) is not bool for value in self.constant_channels):
            raise ScalingError("constant_channels must contain booleans")
        if any(value <= 0.0 for value in self.scales):
            raise ScalingError("scales must be positive")

        if self.input_ndim not in (2, 3):
            raise ScalingError("input_ndim must be 2 or 3")
        if type(self.channel_count) is not int or self.channel_count <= 0:
            raise ScalingError("channel_count must be a positive integer")
        _validate_digest(self.fit_policy_identity, "fit_policy_identity")
        _validate_digest(self.parameter_identity, "parameter_identity")

    @property
    def fit_bounds(self) -> tuple[int, int]:
        \"\"\"Inclusive ``(minimum_position, maximum_position)`` bounds.\"\"\"
        return self.fit_start, self.fit_end

    @property
    def fit_position_bounds(self) -> tuple[int, int]:
        \"\"\"Alias for the inclusive fit-position bounds.\"\"\"
        return self.fit_bounds

    @property
    def channel_policy(self) -> tuple[ChannelPolicy, ...]:
        \"\"\"Alias retaining the singular contract terminology.\"\"\"
        return self.channel_policies

    @property
    def policies(self) -> tuple[ChannelPolicy, ...]:
        \"\"\"Short alias for the immutable channel declarations.\"\"\"
        return self.channel_policies

    @property
    def fit_identity(self) -> str:
        \"\"\"Identity combining the fit policy and fitted parameters.\"\"\"
        return _digest(
            {
                "schema": _SCALER_SCHEMA,
                "fit_policy_identity": self.fit_policy_identity,
                "parameter_identity": self.parameter_identity,
            }
        )


@dataclass(frozen=True, slots=True)
class FittedScaler:
    \"\"\"Immutable scaler carrying parameters fitted on explicit rows only.\"\"\"

    fit_record: ScalerFitRecord

    def __post_init__(self) -> None:
        if not isinstance(self.fit_record, ScalerFitRecord):
            raise TypeError("fit_record must be a ScalerFitRecord")

    @classmethod
    def fit(
        cls,
        features: FeatureArray,
        fit_positions: TrainingPositions,
        channel_policies: Sequence[ChannelPolicy],
    ) -> FittedScaler:
        \"\"\"Fit a scaler using the same explicit contract as :func:`fit_scaler`.\"\"\"
        return fit_scaler(features, fit_positions, channel_policies)

    @property
    def record(self) -> ScalerFitRecord:
        \"\"\"Short alias for the immutable fit record.\"\"\"
        return self.fit_record

    @property
    def fit_positions(self) -> tuple[int, ...]:
        return self.fit_record.fit_positions

    @property
    def fit_bounds(self) -> tuple[int, int]:
        return self.fit_record.fit_bounds

    @property
    def channel_policies(self) -> tuple[ChannelPolicy, ...]:
        return self.fit_record.channel_policies

    @property
    def means(self) -> tuple[float, ...]:
        return self.fit_record.means

    @property
    def scales(self) -> tuple[float, ...]:
        return self.fit_record.scales

    @property
    def constant_channels(self) -> tuple[bool, ...]:
        return self.fit_record.constant_channels

    @property
    def fit_policy_identity(self) -> str:
        return self.fit_record.fit_policy_identity

    @property
    def parameter_identity(self) -> str:
        return self.fit_record.parameter_identity

    def transform(
        self,
        features: FeatureArray,
        positions: TrainingPositions | None = None,
    ) -> ScaledArray:
        \"\"\"Transform selected rows with frozen parameters.

        With ``positions=None`` every row is transformed.  Supplied positions
        select rows relative to ``features`` and may include rows outside the
        fit positions; this is intentional so a caller can transform validation
        or future rows without refitting.  The returned array has the same
        rank and channel dimensions as the selected input and the input is
        never mutated.
        \"\"\"
        return self._apply(features, positions, inverse=False)

    def inverse_transform(
        self,
        features: FeatureArray,
        positions: TrainingPositions | None = None,
    ) -> ScaledArray:
        \"\"\"Invert this scaler's finite affine transforms on selected rows.\"\"\"
        return self._apply(features, positions, inverse=True)

    def _apply(
        self,
        features: FeatureArray,
        positions: TrainingPositions | None,
        *,
        inverse: bool,
    ) -> ScaledArray:
        values = _coerce_features(features)
        if values.shape[-1] != self.fit_record.channel_count:
            raise ScalingError(
                "Feature channel count does not match the fitted scaler "
                f"({values.shape[-1]} != {self.fit_record.channel_count})"
            )
        selected = _select_rows(values, positions)
        result = cast(ScaledArray, np.array(selected, dtype=np.float64, copy=True))

        for policy, mean, scale in zip(
            self.fit_record.channel_policies,
            self.fit_record.means,
            self.fit_record.scales,
            strict=True,
        ):
            if policy.treatment == "passthrough":
                continue
            channel = result[..., policy.index]
            if not bool(np.isfinite(channel).all()):
                raise ScalingError(
                    "Standardized channels require finite transform values"
                )
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                try:
                    transformed = channel * scale + mean if inverse else (channel - mean) / scale
                except FloatingPointError as error:
                    operation = "inverse transform" if inverse else "transform"
                    raise ScalingError(f"{operation} produced nonfinite values") from error
            if not bool(np.isfinite(transformed).all()):
                operation = "inverse transform" if inverse else "transform"
                raise ScalingError(f"{operation} produced nonfinite values")
            result[..., policy.index] = transformed
        return result


def _coerce_features(features: FeatureArray) -> NDArray[np.float64]:
    if not isinstance(features, np.ndarray):
        raise TypeError("features must be a numpy ndarray")
    if features.ndim not in (2, 3):
        raise ScalingError("Features must have 2D or 3D shape")
    if any(size == 0 for size in features.shape):
        raise ScalingError("Features must have nonempty dimensions")
    if features.dtype.kind not in "biuf":
        raise TypeError("features must use a real numeric dtype")
    if np.iscomplexobj(features):
        raise TypeError("features must use a real numeric dtype")
    try:
        result = np.array(features, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError("features must use a real numeric dtype") from error
    return result


def _validate_positions(
    positions: TrainingPositions,
    row_count: int,
    *,
    require_nonempty: bool,
) -> tuple[int, ...]:
    if not isinstance(positions, (list, tuple)):
        raise TypeError("positions must be an explicit list or tuple")
    if require_nonempty and not positions:
        raise ScalingError("fit_positions must be nonempty")
    normalized: list[int] = []
    seen: set[int] = set()
    for raw_position in positions:
        position = _exact_int(raw_position, "Position")
        if position < 0 or position >= row_count:
            raise ScalingError(f"Position {position} is outside the feature rows")
        if position in seen:
            raise ScalingError("positions must be unique")
        seen.add(position)
        normalized.append(position)
    return tuple(normalized)


def _select_rows(
    values: NDArray[np.float64],
    positions: TrainingPositions | None,
) -> NDArray[np.float64]:
    if positions is None:
        return cast(NDArray[np.float64], np.array(values, dtype=np.float64, copy=True))
    selected_positions = _validate_positions(
        positions,
        values.shape[0],
        require_nonempty=False,
    )
    indices = np.asarray(selected_positions, dtype=np.intp)
    return cast(
        NDArray[np.float64],
        np.take(values, indices, axis=0),
    )


def _canonical_policies(
    channel_policies: Sequence[ChannelPolicy],
    channel_count: int,
) -> tuple[ChannelPolicy, ...]:
    try:
        policies = tuple(channel_policies)
    except TypeError as error:
        raise TypeError("channel_policies must be a sequence") from error
    if len(policies) != channel_count:
        raise ScalingError("channel_policies must declare every feature channel")
    if any(not isinstance(policy, ChannelPolicy) for policy in policies):
        raise TypeError("channel_policies must contain ChannelPolicy values")
    ordered = tuple(sorted(policies, key=lambda policy: policy.index))
    if tuple(policy.index for policy in ordered) != tuple(range(channel_count)):
        raise ScalingError("channel_policies must cover every channel exactly once")
    if len({policy.name for policy in ordered}) != channel_count:
        raise ScalingError("channel policy names must be unique")
    return ordered


def _fit_channel(
    selected: NDArray[np.float64],
    policy: ChannelPolicy,
) -> tuple[float, float, bool]:
    raw_values = np.ravel(selected[..., policy.index])
    if not bool(np.isfinite(raw_values).all()):
        raise ScalingError(
            f"Fit values for channel {policy.name!r} must be finite"
        )
    if policy.treatment == "passthrough":
        return 0.0, 1.0, False

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            mean = float(np.mean(raw_values, dtype=np.float64))
            scale = float(np.std(raw_values, dtype=np.float64, ddof=0))
        except FloatingPointError as error:
            raise ScalingError(
                f"Fit statistics for channel {policy.name!r} are nonfinite"
            ) from error
    if not math.isfinite(mean) or not math.isfinite(scale):
        raise ScalingError(f"Fit statistics for channel {policy.name!r} are nonfinite")
    if scale == 0.0:
        return mean, 1.0, True
    if scale < 0.0:
        raise ScalingError(f"Fit scale for channel {policy.name!r} is invalid")
    return mean, scale, False


def fit_scaler(
    features: FeatureArray,
    fit_positions: TrainingPositions,
    channel_policies: Sequence[ChannelPolicy],
) -> FittedScaler:
    \"\"\"Fit a pure channel scaler on exactly ``fit_positions``.

    ``fit_positions`` is mandatory and must be an explicit nonempty list or
    tuple of unique row positions in ``features``.  For a 3D tensor, each
    selected time row contributes all nodes to that channel's statistics.  No
    other row can influence the fit.  The returned record stores inclusive
    bounds, declarations, finite means/scales, constant-channel status, and
    two reproducible identities.
    \"\"\"
    values = _coerce_features(features)
    positions = _validate_positions(
        fit_positions,
        values.shape[0],
        require_nonempty=True,
    )
    policies = _canonical_policies(channel_policies, values.shape[-1])
    selected = cast(
        NDArray[np.float64],
        np.take(values, np.asarray(positions, dtype=np.intp), axis=0),
    )

    means: list[float] = []
    scales: list[float] = []
    constants: list[bool] = []
    for policy in policies:
        mean, scale, constant = _fit_channel(selected, policy)
        means.append(mean)
        scales.append(scale)
        constants.append(constant)

    policy_payload = [
        _policy_payload(
            policy.name,
            policy.index,
            policy.kind,
            policy.treatment,
            policy.policy_identity,
        )
        for policy in policies
    ]
    fit_policy_identity = _digest(
        {
            "schema": _SCALER_SCHEMA,
            "fit_positions": list(positions),
            "fit_bounds": [min(positions), max(positions)],
            "input_ndim": values.ndim,
            "channel_count": values.shape[-1],
            "channel_policies": policy_payload,
        }
    )
    mean_tuple = tuple(means)
    scale_tuple = tuple(scales)
    constant_tuple = tuple(constants)
    parameter_identity = _digest(
        {
            "schema": _SCALER_SCHEMA,
            "fit_policy_identity": fit_policy_identity,
            "means": list(mean_tuple),
            "scales": list(scale_tuple),
            "constant_channels": list(constant_tuple),
        }
    )
    record = ScalerFitRecord(
        fit_positions=positions,
        fit_start=min(positions),
        fit_end=max(positions),
        channel_policies=policies,
        means=mean_tuple,
        scales=scale_tuple,
        constant_channels=constant_tuple,
        fit_policy_identity=fit_policy_identity,
        parameter_identity=parameter_identity,
        input_ndim=cast(Literal[2, 3], values.ndim),
        channel_count=values.shape[-1],
    )
    return FittedScaler(record)


def fit_channel_scaler(
    features: FeatureArray,
    fit_positions: TrainingPositions,
    channel_policies: Sequence[ChannelPolicy],
) -> FittedScaler:
    \"\"\"Descriptive alias for :func:`fit_scaler`.\"\"\"
    return fit_scaler(features, fit_positions, channel_policies)


def transform_features(
    features: FeatureArray,
    fitted_scaler: FittedScaler,
    positions: TrainingPositions | None = None,
) -> ScaledArray:
    \"\"\"Transform rows with an existing immutable fitted scaler.\"\"\"
    if not isinstance(fitted_scaler, FittedScaler):
        raise TypeError("fitted_scaler must be a FittedScaler")
    return fitted_scaler.transform(features, positions)


def inverse_transform_features(
    features: FeatureArray,
    fitted_scaler: FittedScaler,
    positions: TrainingPositions | None = None,
) -> ScaledArray:
    \"\"\"Invert rows with an existing immutable fitted scaler.\"\"\"
    if not isinstance(fitted_scaler, FittedScaler):
        raise TypeError("fitted_scaler must be a FittedScaler")
    return fitted_scaler.inverse_transform(features, positions)
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/series.py"] = """\
\"\"\"Canonical offline validation of the explicit ALFRED monthly declaration.

Resource I/O needs an explicit root. Supplied evidence maps the registry document
names (``combined`` and ``companion``) to text and permits filesystem-free
validation. Importing this module reads no resources or environment variables.
\"\"\"
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from datetime import date
from os import PathLike
from os.path import normpath
from pathlib import Path
from typing import Literal, NoReturn, TypeGuard, TypedDict

from .types import AvailabilityConvention, Cadence, JSONValue, SelectionPurpose

__all__ = [
    "SeriesConfigError", "canonical_config_digest", "validate_series_config",
    "load_series_config", "selected_series", "ResourceRoot", "SeriesRegistry",
    "SeriesContract", "SeriesDeclaration", "EvidencePaths", "EvidenceReference",
    "PeriodPolicy", "AggregationPolicy", "SeriesMetadata", "SelectionPolicy",
    "WorkflowPolicy", "MonthlyGridPolicy", "AvailabilityPolicy", "DevelopmentDefault",
    "TargetOutput", "TargetPolicy", "StalenessPolicy", "QualificationPolicy", "ExcludedInput",
]

type ResourceRoot = str | PathLike[str]


class EvidencePaths(TypedDict):
    combined: str
    companion: str


class EvidenceReference(TypedDict):
    document: str
    locator: str


class PeriodPolicy(TypedDict):
    cadence: Cadence
    observation_label: str
    start: str
    end: str
    bounds: Literal["inclusive_dates"]


class AggregationPolicy(TypedDict):
    mode: Literal["passthrough", "last_released", "last", "mean", "sum"]
    partial_month_policy: Literal["completed_months_only"]
    cross_month_week: Literal["not_applicable", "point_date", "exclude", "end_date"]
    coverage: Literal["observed_count_and_span_not_assumed_completeness"]


class SeriesMetadata(TypedDict):
    status: Literal["partial", "pending"]
    checked_on: str | None
    verified_fields: list[str]
    pending_fields: list[str]


class SeriesDeclaration(TypedDict):
    id: str
    provider: Literal["ALFRED"]
    publisher: str
    title: str
    role: Literal["target_history", "history", "activity", "energy", "cost",
                  "financial", "expectations", "demand"]
    native_cadence: Cadence
    provider_frequency: str
    units: str
    seasonal_adjustment: Literal["Seasonally Adjusted", "Not Seasonally Adjusted",
                                 "Seasonally Adjusted Annual Rate"]
    value_kind: Literal["index", "signed_index", "rate", "price", "signed_price",
                        "period_flow", "annualized_flow", "stock"]
    transformation: Literal["identity"]
    period_policy: str
    aggregation: AggregationPolicy
    availability_convention: AvailabilityConvention
    staleness_threshold_days: int
    source_url: str
    evidence: list[EvidenceReference]
    metadata: SeriesMetadata
    qualification_status: Literal["not_acquired", "pending_qualification", "excluded"]
    model_deferral_reason: str | None
    notes: str


class SeriesRegistry(TypedDict):
    schema: Literal["abacus-alfred-series-v1"]
    evidence_documents: EvidencePaths
    period_policies: dict[str, PeriodPolicy]
    series: list[SeriesDeclaration]


class SelectionPolicy(TypedDict):
    model_v1: list[str]
    cadence_probes: list[str]
    purpose: str


class WorkflowPolicy(TypedDict):
    scope: Literal["macro_only"]
    provider: Literal["ALFRED"]
    revenue_source: Literal["none"]
    # The original fixed-policy digest accepts JSON-serializable tuples too.
    corporate_targets: list[str] | tuple[str, ...]
    wrds_enabled: Literal[False]
    latest_vintage_fallback: Literal[False]
    synthetic_fallback: Literal[False]


class MonthlyGridPolicy(TypedDict):
    cadence: Literal["M"]
    interval: Literal["calendar_month_inclusive_dates"]
    partial_month_policy: Literal["completed_months_only"]
    coverage: Literal["observed_count_and_span_not_assumed_completeness"]


class AvailabilityPolicy(TypedDict):
    convention: AvailabilityConvention
    date_only_precision: Literal["day"]
    effective_known_at: str
    timestamp_representation: Literal["UTC_timezone_naive"]
    features: str
    scoring_truth: Literal["first_disclosed_in_supplied_archive"]
    filter_before_aggregation: Literal[True]
    latest_value_order: str
    missing_or_withdrawn: str
    preserve_raw_fields: list[str] | tuple[str, ...]
    separate_clocks: list[str] | tuple[str, ...]
    source_urls: list[str] | tuple[str, ...]


class DevelopmentDefault(TypedDict):
    output_id: Literal["CPIAUCSL_yoy_fraction"]
    legacy_target_key: Literal["cpi"]
    task: Literal["F"]
    horizon: Literal[1]
    horizon_unit: Literal["monthly_origin_steps"]


class TargetOutput(TypedDict):
    id: str
    transformation: Literal["identity", "fractional_change"]
    lag_months: Literal[0, 1, 12]
    units: str
    formula: str


class TargetPolicy(TypedDict):
    source_series: Literal["CPIAUCSL"]
    cadence: Literal["M"]
    seasonal_adjustment: Literal["inherit_source"]
    outputs: list[TargetOutput]
    denominator: Literal["exact_calendar_month_no_fill"]
    missing_or_zero_denominator: Literal["missing"]
    derived_availability: Literal["max_operand_known_at"]
    target_fill: Literal["none"]
    development_default: DevelopmentDefault
    final_primary_target_approved: Literal[False]
    final_horizon_approved: Literal[False]
    proposal_1Q_resolved: Literal[False]
    training_enabled: Literal[False]
    inference_enabled: Literal[False]


class StalenessPolicy(TypedDict):
    basis: Literal["economic_period_end"]
    unit: Literal["calendar_days"]
    threshold_status: Literal["provisional_engineering"]
    action: Literal["flag_only"]
    report_separately: list[str] | tuple[str, ...]


class QualificationPolicy(TypedDict):
    status: Literal["not_acquired"]
    metadata_check_is_source_qualification: Literal[False]
    required_gates: list[str]
    staleness: StalenessPolicy


class ExcludedInput(TypedDict):
    name: str
    reason: str
    evidence: EvidenceReference


class SeriesContract(TypedDict):
    schema: Literal["abacus-macro-data-contract-v1"]
    workflow: WorkflowPolicy
    selection: SelectionPolicy
    monthly_grid: MonthlyGridPolicy
    availability: AvailabilityPolicy
    target_policy: TargetPolicy
    qualification: QualificationPolicy
    excluded_inputs: list[ExcludedInput]


class SeriesConfigError(ValueError):
    \"\"\"The source declaration is malformed or violates its monthly contract.\"\"\"


_ID = re.compile(r"[A-Z][A-Z0-9_]{0,63}\\Z")
_CADENCES = {"Monthly": "M", "Daily": "D", "Weekly": "W", "Quarterly": "Q"}
_METADATA_FIELDS = {"id", "title", "native_cadence", "units", "seasonal_adjustment"}
_GATES = {
    "economic_interval_semantics", "historical_publication_timing",
    "observation_history_range", "earliest_usable_vintage", "accessible_history_range",
    "origin_coverage_and_eligible_labels", "original_and_revised_record_examples",
    "retrieval_timestamp_and_artifact_hashes", "source_rights_and_redistribution",
}
_PERIODS = {
    "calendar_month": ("M", "month_start", "calendar_month_start", "calendar_month_end"),
    "month_end_sample": ("M", "month_start", "calendar_month_end", "calendar_month_end"),
    "calendar_quarter": ("Q", "quarter_start", "calendar_quarter_start", "calendar_quarter_end"),
    "observation_day": ("D", "observation_day", "observation_date", "observation_date"),
    "week_ending_saturday": ("W", "saturday", "observation_date_minus_6_days", "observation_date"),
    "week_ending_friday": ("W", "friday", "observation_date_minus_6_days", "observation_date"),
    "monday_point": ("W", "monday", "observation_date", "observation_date"),
}
_PERIOD_BY_FREQUENCY = {
    "Monthly": "calendar_month", "Monthly, End of Period": "month_end_sample",
    "Quarterly": "calendar_quarter", "Daily": "observation_day",
    "Daily, 7-Day": "observation_day", "Weekly, Ending Saturday": "week_ending_saturday",
    "Weekly, Ending Friday": "week_ending_friday", "Weekly, Ending Monday": "monday_point",
}
_COVERAGE = "observed_count_and_span_not_assumed_completeness"
_AVAILABILITY = "alfred_realtime_start_next_day_utc"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SeriesConfigError(message)


def _dictionary(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def _object(value: object, keys: Iterable[str], where: str) -> dict[str, object]:
    if not _dictionary(value):
        detail = "missing or unknown fields" if isinstance(value, dict) else "expected an object"
        raise SeriesConfigError(f"{where}: {detail}")
    _require(set(value) == set(keys), f"{where}: missing or unknown fields")
    return value


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SeriesConfigError(f"{where}: expected nonempty text")
    return value


def _list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _strings(value: object, where: str, *, nonempty: bool = True) -> list[str]:
    if not _list(value):
        raise SeriesConfigError(f"{where}: expected a list")
    _require(not nonempty or bool(value), f"{where}: empty list")
    strings = [_text(item, where) for item in value]
    _require(len(set(strings)) == len(strings), f"{where}: duplicate entries")
    return strings


def _fixed(value: object, expected: Mapping[str, object], where: str) -> None:
    _object(value, expected, where)
    # bool and int equality must not make 1 an acceptable authorization flag.
    _require(canonical_config_digest(value, {}) == canonical_config_digest(expected, {}),
             f"{where}: unsupported policy")


def _read_json(path: Path) -> JSONValue:
    def pairs(items: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
        result: dict[str, JSONValue] = {}
        for key, value in items:
            _require(key not in result, "JSON: duplicate object key")
            result[key] = value
        return result

    def reject_constant(_value: str) -> NoReturn:
        raise SeriesConfigError("JSON: nonfinite numeric constant")

    try:
        decoded: JSONValue = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                                        parse_constant=reject_constant)
        return decoded
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SeriesConfigError(f"Cannot read configuration file {path.name}") from exc


def canonical_config_digest(registry: object, contract: object) -> str:
    \"\"\"SHA-256 of both JSON objects; key/whitespace order is irrelevant, list order is not.\"\"\"
    try:
        encoded = json.dumps({"registry": registry, "contract": contract}, sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SeriesConfigError("Configuration must be finite JSON data") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _evidence_documents(
    paths: object, root: Path | None, supplied: Mapping[str, str] | None,
) -> dict[str, str]:
    paths = _object(paths, {"combined", "companion"}, "evidence_documents")
    if supplied is not None:
        _require(isinstance(supplied, Mapping) and set(supplied) == set(paths),
                 "Supplied evidence documents must contain exactly combined and companion")
    elif root is None:
        raise SeriesConfigError("An explicit project_root or evidence_documents is required")
    documents: dict[str, str] = {}
    for name, raw_path in paths.items():
        path = _text(raw_path, "evidence path")
        if supplied is not None:
            # Supplied text is authoritative; lexical checks never consult the filesystem.
            relative = Path(normpath(path))
            _require(not relative.is_absolute() and len(relative.parts) > 1
                     and relative.parts[0] == "research",
                     "Evidence must resolve inside project research/")
            text = supplied[name]
            _require(isinstance(text, str), "Supplied evidence document must be text")
            documents[name] = text
        else:
            assert root is not None
            target = (root / path).resolve()
            _require(not Path(path).is_absolute() and (root / "research").resolve() in target.parents,
                     "Evidence must resolve inside project research/")
            try:
                documents[name] = target.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise SeriesConfigError(f"Missing local evidence document: {name}") from exc
    return documents


def _evidence(reference: object, documents: Mapping[str, str]) -> str:
    reference = _object(reference, {"document", "locator"}, "evidence reference")
    document = _text(reference["document"], "evidence document")
    locator = _text(reference["locator"], "evidence locator")
    _require(document in documents, "Unknown evidence document")
    matches = [line for line in documents[document].splitlines() if locator in line]
    _require(bool(matches), "Evidence locator does not resolve locally")
    return "\\n".join(matches)


def _validate_series(row: object, documents: Mapping[str, str]) -> TypeGuard[SeriesDeclaration]:
    row = _object(row, {
        "id", "provider", "publisher", "title", "role", "native_cadence", "provider_frequency",
        "units", "seasonal_adjustment", "value_kind", "transformation", "period_policy",
        "aggregation", "availability_convention", "staleness_threshold_days", "source_url",
        "evidence", "metadata", "qualification_status", "model_deferral_reason", "notes",
    }, "series")
    for key in ("id", "publisher", "title", "units", "provider_frequency", "notes"):
        _text(row[key], f"series.{key}")
    series_id = _text(row["id"], "series.id")
    _require(bool(_ID.fullmatch(series_id)), "Invalid series ID")
    _require(row["provider"] == "ALFRED", "Only ALFRED declarations belong in this registry")
    _require(row["source_url"] == f"https://fred.stlouisfed.org/series/{row['id']}",
             "source_url must be the exact public metadata page without query credentials")
    _require(row["role"] in ("target_history", "history", "activity", "energy", "cost",
                              "financial", "expectations", "demand"), "Invalid macro role")
    _require(row["value_kind"] in ("index", "signed_index", "rate", "price", "signed_price",
                                    "period_flow", "annualized_flow", "stock"), "Invalid value_kind")
    _require(row["seasonal_adjustment"] in ("Seasonally Adjusted", "Not Seasonally Adjusted",
                                             "Seasonally Adjusted Annual Rate"), "Invalid adjustment")
    _require(row["transformation"] == "identity", "Source transformation must preserve native units")
    frequency = _text(row["provider_frequency"], "series.provider_frequency")
    _require(frequency in _PERIOD_BY_FREQUENCY, "Unsupported provider frequency")
    cadence = _CADENCES[frequency.split(",")[0]]
    _require(row["native_cadence"] == cadence, "Native cadence contradicts provider frequency")
    _require(row["period_policy"] == _PERIOD_BY_FREQUENCY[frequency],
             "Period policy contradicts provider frequency/observation label")
    aggregation = row["aggregation"]
    aggregation = _object(aggregation, {"mode", "partial_month_policy", "cross_month_week", "coverage"}, "aggregation")
    allowed = {"M": ("passthrough",), "Q": ("last_released",),
               "D": ("last", "mean", "sum"), "W": ("last", "mean", "sum")}
    _require(aggregation["mode"] in allowed[cadence], "Incompatible cadence/aggregation")
    _require(aggregation["partial_month_policy"] == "completed_months_only", "Partial months are unsupported")
    _require(aggregation["coverage"] == _COVERAGE, "Coverage cannot imply calendar completeness")
    if aggregation["mode"] == "sum":
        _require(row["value_kind"] == "period_flow" and
                 "Annual Rate" not in _text(row["seasonal_adjustment"], "series.seasonal_adjustment"),
                 "Only nonannualized period flows can be summed")
        _require(row["period_policy"] != "monday_point", "Point samples cannot be summed")
    cross = aggregation["cross_month_week"]
    if cadence != "W":
        _require(cross == "not_applicable", "Nonweekly cross-month policy")
    elif row["period_policy"] == "monday_point":
        _require(cross == "point_date", "Weekly point samples require point-date assignment")
    elif aggregation["mode"] == "sum":
        _require(cross == "exclude", "Cross-month weekly totals must be excluded, never prorated")
    else:
        _require(cross in ("exclude", "end_date"), "Unsupported cross-month weekly policy")
    _require(row["availability_convention"] == _AVAILABILITY, "Unsupported availability convention")
    threshold = row["staleness_threshold_days"]
    _require(type(threshold) is int and isinstance(threshold, int) and threshold > 0, "Staleness threshold must be positive integer days")
    references = row["evidence"]
    if not _list(references) or not references:
        raise SeriesConfigError("Missing research evidence")
    resolved = [_evidence(ref, documents) for ref in references]
    identifier = re.compile(rf"(?<![A-Z0-9_]){re.escape(series_id)}(?![A-Z0-9_])")
    _require(any(identifier.search(text) for text in resolved), "Evidence does not name the exact series")
    metadata = row["metadata"]
    metadata = _object(metadata, {"status", "checked_on", "verified_fields", "pending_fields"}, "metadata")
    _require(metadata["status"] in ("partial", "pending"), "Unknown or overstated metadata state")
    verified = _strings(metadata["verified_fields"], "verified_fields", nonempty=False)
    pending = _strings(metadata["pending_fields"], "pending_fields")
    _require(set(verified) <= _METADATA_FIELDS, "Unknown verified metadata field")
    _require(set(pending) <= _GATES, "Unknown pending metadata gate")
    if metadata["status"] == "partial":
        checked_on = _text(metadata["checked_on"], "metadata.checked_on")
        try:
            parsed = date.fromisoformat(checked_on)
        except ValueError as exc:
            raise SeriesConfigError("Invalid metadata check date") from exc
        _require(parsed.isoformat() == metadata["checked_on"] and bool(metadata["verified_fields"]),
                 "Partial metadata needs an ISO date and checked fields")
    else:
        _require(metadata["checked_on"] is None and not metadata["verified_fields"],
                 "Pending metadata cannot claim completed checks")
    _require(row["qualification_status"] in ("not_acquired", "pending_qualification", "excluded"),
             "Registry metadata cannot certify source qualification")
    if row["model_deferral_reason"] is not None:
        _text(row["model_deferral_reason"], "model_deferral_reason")
    return True


def _validate_target(target: object) -> None:
    target = _object(target, {
        "source_series", "cadence", "seasonal_adjustment", "outputs", "denominator",
        "missing_or_zero_denominator", "derived_availability", "target_fill", "development_default",
        "final_primary_target_approved", "final_horizon_approved", "proposal_1Q_resolved",
        "training_enabled", "inference_enabled",
    }, "target_policy")
    for field, expected in {
        "source_series": "CPIAUCSL", "cadence": "M", "seasonal_adjustment": "inherit_source",
        "denominator": "exact_calendar_month_no_fill", "missing_or_zero_denominator": "missing",
        "derived_availability": "max_operand_known_at", "target_fill": "none",
    }.items():
        _require(target[field] == expected, f"target_policy.{field}: unsupported policy")
    for field in ("final_primary_target_approved", "final_horizon_approved", "proposal_1Q_resolved",
                  "training_enabled", "inference_enabled"):
        _require(target[field] is False, f"target_policy.{field}: scientific authorization is absent")
    _fixed(target["development_default"], {
        "output_id": "CPIAUCSL_yoy_fraction", "legacy_target_key": "cpi", "task": "F",
        "horizon": 1, "horizon_unit": "monthly_origin_steps",
    }, "development_default")
    outputs = target["outputs"]
    if not _list(outputs) or len(outputs) != 3:
        raise SeriesConfigError("Three distinct CPI identities are required")
    for actual, (suffix, lag) in zip(outputs, (("level", 0), ("mom_fraction", 1), ("yoy_fraction", 12))):
        _fixed(actual, {
            "id": f"CPIAUCSL_{suffix}", "transformation": "identity" if lag == 0 else "fractional_change",
            "lag_months": lag, "units": "Index 1982-1984=100" if lag == 0 else "fraction",
            "formula": "level[t]" if lag == 0 else "level[t] / level[t-k] - 1",
        }, "CPI output")


def _validate_config(
    config: tuple[object, object], *, project_root: ResourceRoot | None = None,
    evidence_documents: Mapping[str, str] | None = None,
) -> TypeGuard[tuple[SeriesRegistry, SeriesContract]]:
    \"\"\"Narrow the original objects only after complete semantic validation.\"\"\"
    registry, contract = config
    canonical_config_digest(registry, contract)  # Reject non-JSON/nonfinite input before inspection.
    root = (Path(project_root).resolve()
            if project_root is not None and evidence_documents is None else None)
    registry = _object(registry, {"schema", "evidence_documents", "period_policies", "series"}, "registry")
    _require(registry["schema"] == "abacus-alfred-series-v1", "Unsupported registry schema")
    policies = registry["period_policies"]
    policies = _object(policies, _PERIODS, "period_policies")
    for name, (cadence, label, start, end) in _PERIODS.items():
        _fixed(policies[name], {"cadence": cadence, "observation_label": label, "start": start,
                               "end": end, "bounds": "inclusive_dates"}, f"period_policies.{name}")
    documents = _evidence_documents(registry["evidence_documents"], root, evidence_documents)
    rows = registry["series"]
    if not _list(rows) or not 30 <= len(rows) <= 50:
        raise SeriesConfigError("Catalog must contain 30–50 candidates")
    by_id: dict[str, SeriesDeclaration] = {}
    for row in rows:
        if _validate_series(row, documents):
            _require(row["id"] not in by_id, "Duplicate series ID")
            by_id[row["id"]] = row
    contract = _object(contract, {"schema", "workflow", "selection", "monthly_grid", "availability",
                       "target_policy", "qualification", "excluded_inputs"}, "contract")
    _require(contract["schema"] == "abacus-macro-data-contract-v1", "Unsupported contract schema")
    _fixed(contract["workflow"], {
        "scope": "macro_only", "provider": "ALFRED", "revenue_source": "none", "corporate_targets": [],
        "wrds_enabled": False, "latest_vintage_fallback": False, "synthetic_fallback": False,
    }, "workflow")
    _fixed(contract["monthly_grid"], {"cadence": "M", "interval": "calendar_month_inclusive_dates",
                                    "partial_month_policy": "completed_months_only", "coverage": _COVERAGE},
           "monthly_grid")
    selection = contract["selection"]
    selection = _object(selection, {"model_v1", "cadence_probes", "purpose"}, "selection")
    _text(selection["purpose"], "selection.purpose")
    selected: dict[str, list[str]] = {}
    for purpose in ("model_v1", "cadence_probes"):
        selected[purpose] = _strings(selection[purpose], f"selection.{purpose}")
        _require(set(selected[purpose]) <= set(by_id), "Selected ID is absent from the registry")
    model, probes = set(selected["model_v1"]), set(selected["cadence_probes"])
    _require(not model & probes, "Cadence probes must be separate from model membership")
    _require("CPIAUCSL" in model, "Model selection must preserve CPIAUCSL")
    _require({by_id[sid]["native_cadence"] for sid in probes} >= {"D", "W", "Q"},
             "Cadence probes must include actual selected D/W/Q candidates")
    for sid, row in by_id.items():
        if sid in model:
            _require(row["model_deferral_reason"] is None, "Selected model series cannot be marked deferred")
        else:
            _text(row["model_deferral_reason"], "Every nonmodel candidate needs a model deferral reason")
        if sid in model | probes:
            _require(row["metadata"]["status"] == "partial" and
                     _METADATA_FIELDS <= set(row["metadata"]["verified_fields"]),
                     "Selected input lacks the required public metadata checks")
            _require(row["qualification_status"] != "excluded", "Excluded series cannot be selected")
    _fixed(contract["availability"], {
        "convention": _AVAILABILITY, "date_only_precision": "day",
        "effective_known_at": "realtime_start + 1 calendar day at 00:00 UTC",
        "timestamp_representation": "UTC_timezone_naive",
        "features": "latest_eligible_version_per_interval_at_each_origin",
        "scoring_truth": "first_disclosed_in_supplied_archive", "filter_before_aggregation": True,
        "latest_value_order": "economic_period_end_then_period_start",
        "missing_or_withdrawn": "exclude_or_error_never_substitute_stale_version",
        "preserve_raw_fields": ["date", "realtime_start", "realtime_end"],
        "separate_clocks": ["economic_interval", "forecast_origin", "training_cutoff", "source_vintage", "retrieved_at"],
        "source_urls": ["https://fred.stlouisfed.org/docs/api/fred/realtime_period.html",
                        "https://fred.stlouisfed.org/docs/api/fred/series_vintagedates.html"],
    }, "availability")
    _validate_target(contract["target_policy"])
    cpi = by_id["CPIAUCSL"]
    _require(cpi["native_cadence"] == "M" and cpi["period_policy"] == "calendar_month" and
             cpi["units"] == "Index 1982-1984=100" and cpi["value_kind"] == "index" and
             cpi["role"] == "target_history" and cpi["seasonal_adjustment"] == "Seasonally Adjusted",
             "CPI source must preserve its monthly SA index identity")
    qualification = contract["qualification"]
    qualification = _object(qualification, {"status", "metadata_check_is_source_qualification", "required_gates", "staleness"},
            "qualification")
    _require(qualification["status"] == "not_acquired" and
             qualification["metadata_check_is_source_qualification"] is False,
             "Metadata checks do not establish acquisition or qualification")
    gates = _strings(qualification["required_gates"], "required_gates")
    _require(set(gates) == _GATES, "Missing or unknown qualification gates")
    _fixed(qualification["staleness"], {
        "basis": "economic_period_end", "unit": "calendar_days", "threshold_status": "provisional_engineering",
        "action": "flag_only", "report_separately": ["economic_period_age", "release_age", "missingness", "aggregation_coverage"],
    }, "staleness")
    exclusions = contract["excluded_inputs"]
    if not _list(exclusions) or not exclusions:
        raise SeriesConfigError("Missing excluded-input dispositions")
    names: list[str] = []
    for item in exclusions:
        item = _object(item, {"name", "reason", "evidence"}, "excluded input")
        name = _text(item["name"], "excluded input name")
        _text(item["reason"], "excluded input reason")
        _evidence(item["evidence"], documents)
        names.append(name)
    _require(len(set(names)) == len(names), "Duplicate excluded-input disposition")
    return True


def validate_series_config(
    registry: object, contract: object, *, project_root: ResourceRoot | None = None,
    evidence_documents: Mapping[str, str] | None = None,
) -> None:
    \"\"\"Validate declarations using an explicit root or document-name/text mapping.

    Supplied evidence takes precedence over filesystem resources, including when
    a root is also given. Declarations and evidence are never mutated. Passing
    validation cannot certify acquisition or enable fitting/statistical inference.
    \"\"\"
    _validate_config((registry, contract), project_root=project_root,
                     evidence_documents=evidence_documents)


def load_series_config(
    project_root: ResourceRoot | None = None, *,
    evidence_documents: Mapping[str, str] | None = None,
) -> tuple[SeriesRegistry, SeriesContract]:
    \"\"\"Load config/*.json from an explicit root and validate its declarations.

    Evidence may be supplied separately; otherwise it is read under that root's
    research directory. This installed module never discovers a checkout.
    \"\"\"
    if project_root is None:
        raise SeriesConfigError("An explicit project_root is required to load configuration")
    root = Path(project_root).resolve()
    config = (_read_json(root / "config" / "alfred_series.json"),
              _read_json(root / "config" / "macro_data_contract.json"))
    if _validate_config(config, project_root=root, evidence_documents=evidence_documents):
        return config
    raise AssertionError("Configuration validation must return true or raise")


def selected_series(
    registry: SeriesRegistry, contract: SeriesContract, purpose: SelectionPurpose = "model_v1",
) -> list[SeriesDeclaration]:
    \"\"\"Return an ordered list of original declarations from a validated config.\"\"\"
    _require(purpose in ("model_v1", "cadence_probes"), "Unknown selection purpose")
    by_id = {row["id"]: row for row in registry["series"]}
    ids = contract["selection"][purpose]
    _require(set(ids) <= set(by_id), "Selected ID is absent from the registry")
    return [by_id[sid] for sid in ids]
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/temporal.py"] = """\
\"\"\"Shared temporal rules for event frames, sparse targets and causal features.

All timestamps are UTC represented without a timezone. ``known_at`` is availability,
never economic period end. Date-only provider releases become usable the following
day at 00:00 UTC, a conservative daily-data convention, not a claimed release time.
No helper fetches data, imputes releases, interpolates targets, or restores old caches.
\"\"\"
from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from datetime import date, datetime
from operator import itemgetter
from typing import (TYPE_CHECKING, Final, Literal, NotRequired, Protocol,
                    Generic, TypeGuard, TypedDict, TypeVar, runtime_checkable)

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd

__all__ = [
    "TEMPORAL_SCHEMA",
    "EVENT_COLUMNS",
    "TOMBSTONE_COLUMNS",
    "LABEL_COLUMNS",
    "TEMPORAL_SIDECAR_ATTR",
    "validate_events",
    "validate_tombstone_events",
    "events_asof",
    "events_asof_state",
    "events_asof_with_state",
    "events_with_state",
    "TemporalSelector",
    "TemporalSidecar",
    "TemporalStateSidecar",
    "CallableTemporalSidecar",
    "attach_temporal_sidecar",
    "get_temporal_sidecar",
    "first_disclosed",
    "history_asof",
    "fiscal_revenue_events",
    "revenue_targets",
    "shift_target",
    "available_labels",
    "typed_change",
    "validate_temporal_cache",
    "monthly_targets",
    "target_from_history",
    "disclosed_history",
    "target_aux",
    "fit_positions",
    "forecast_ids",
    "fit_mase_history",
    "causal_node_features",
    "FloatArray",
    "FeatureArray",
    "DateArray",
    "VersionArray",
    "PositionArray",
    "Integer",
    "DateLike",
    "Dates",
    "PeriodDates",
    "Positions",
    "Split",
    "ForecastId",
    "ChangeValues",
    "EventState",
    "EventRecord",
    "StatefulEventRecord",
    "TargetSpec",
    "OriginData",
    "TemporalCache",
    "Fold",
    "MaseHistory",
]


# The pinned pandas-stubs protocol accepts typed lists without treating a scalar
# string as a date collection. It has no pandas runtime counterpart; retain an
# ordinary Sequence alias for runtime annotation inspection.
if TYPE_CHECKING:
    from pandas._typing import SequenceNotStr as _ValueSequence
else:
    _ValueSequence = Sequence


type FloatArray = NDArray[np.float64]
type FeatureArray = NDArray[np.float32]
type DateArray = NDArray[np.datetime64]
type VersionArray = NDArray[np.object_]
type PositionArray = NDArray[np.int_]
type Integer = (
    int | np.int8 | np.int16 | np.int32 | np.int64
    | np.uint8 | np.uint16 | np.uint32 | np.uint64
)
type DateLike = str | date | datetime | np.datetime64 | int | float
type Dates = (
    pd.DatetimeIndex | pd.Series[pd.Timestamp] | pd.Series[str]
    | _ValueSequence[DateLike] | NDArray[np.generic]
)
type PeriodDates = Dates | pd.DataFrame | Mapping[str, object]
type Positions = list[int] | tuple[int, ...] | PositionArray
type Split = Literal["train", "val", "test"]
type ForecastId = tuple[str, str, str]
type ChangeValues = (
    pd.Series[float] | pd.Series[str] | NDArray[np.generic] | _ValueSequence[object]
    | Mapping[Hashable, object] | float | str | None
)


SidecarT = TypeVar("SidecarT")
SidecarT_co = TypeVar("SidecarT_co", covariant=True)
type TemporalSelector[SidecarT] = Callable[
    [pd.DataFrame, SidecarT, pd.Timestamp, bool], pd.DataFrame
]
type TemporalHistorySelector[SidecarT] = Callable[[pd.DataFrame, SidecarT], pd.DataFrame]


@runtime_checkable
class TemporalSidecar(Protocol[SidecarT_co]):
    \"\"\"Typed metadata and selector behavior carried with an event frame.\"\"\"

    @property
    def payload(self) -> SidecarT_co: ...

    def select(self, events: pd.DataFrame, origin: pd.Timestamp, *, first: bool = False) -> pd.DataFrame: ...


@runtime_checkable
class TemporalStateSidecar(Protocol[SidecarT_co]):
    \"\"\"Sidecar that can materialize explicit finite and masked states.\"\"\"

    @property
    def payload(self) -> SidecarT_co: ...

    @property
    def state_aware(self) -> bool: ...

    def select_state(self, events: pd.DataFrame, origin: pd.Timestamp, *, first: bool = False) -> pd.DataFrame: ...

    def select_state_history(self, events: pd.DataFrame) -> pd.DataFrame: ...


class CallableTemporalSidecar(dict[str, object], Generic[SidecarT]):
    \"\"\"A JSON-safe metadata carrier with an explicitly supplied selector.\"\"\"

    def __init__(self, payload: SidecarT, selector: TemporalSelector[SidecarT], *,
                 state_selector: TemporalSelector[SidecarT] | None = None,
                 state_history_selector: TemporalHistorySelector[SidecarT] | None = None) -> None:
        dict.__init__(self, {"payload": payload})
        self._payload = payload
        self._selector = selector
        self._state_selector = state_selector
        self._state_history_selector = state_history_selector

    @property
    def payload(self) -> SidecarT:
        return self._payload

    def select(self, events: pd.DataFrame, origin: pd.Timestamp, *, first: bool = False) -> pd.DataFrame:
        return self._selector(events, deepcopy(self.payload), origin, first)

    @property
    def state_aware(self) -> bool:
        return self._state_selector is not None and self._state_history_selector is not None

    def select_state(self, events: pd.DataFrame, origin: pd.Timestamp, *, first: bool = False) -> pd.DataFrame:
        selector = self._state_selector
        if selector is None:
            raise ValueError("Temporal sidecar has no state-aware selector")
        return selector(events, deepcopy(self.payload), origin, first)

    def select_state_history(self, events: pd.DataFrame) -> pd.DataFrame:
        selector = self._state_history_selector
        if selector is None:
            raise ValueError("Temporal sidecar has no state-aware history selector")
        return selector(events, deepcopy(self.payload))


TEMPORAL_SIDECAR_ATTR: Final = "temporal_sidecar"


def _is_temporal_sidecar(value: object) -> TypeGuard[TemporalSidecar[object]]:
    return isinstance(value, TemporalSidecar)


def attach_temporal_sidecar(events: pd.DataFrame, sidecar: TemporalSidecar[SidecarT]) -> pd.DataFrame:
    \"\"\"Return a detached event frame carrying a typed temporal selector.\"\"\"
    if not _is_temporal_sidecar(sidecar):
        raise TypeError("Temporal sidecar must provide payload and select")
    frame = events.copy(deep=True)
    frame.attrs[TEMPORAL_SIDECAR_ATTR] = deepcopy(sidecar)
    return frame


def get_temporal_sidecar(events: pd.DataFrame) -> TemporalSidecar[object] | None:
    \"\"\"Return detached sidecar metadata, rejecting malformed carriers.\"\"\"
    supplied = events.attrs.get(TEMPORAL_SIDECAR_ATTR)
    if supplied is None:
        return None
    if not _is_temporal_sidecar(supplied):
        raise ValueError("Temporal sidecar is malformed")
    return deepcopy(supplied)


class EventRecord(TypedDict):
    \"\"\"Rows constructed by target transforms after central event validation.\"\"\"

    series: str
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    known_at: pd.Timestamp
    value: float | complex
    version: str


type EventState = Literal["finite", "missing", "withdrawn"]


class StatefulEventRecord(EventRecord):
    \"\"\"One event row whose value may be explicitly masked by ``state``.\"\"\"

    state: EventState


class TargetSpec(TypedDict):
    \"\"\"Target arrays indexed by forecast origin; history keeps economic intervals.

    Arrays and the history frame are mutable. Shifting detaches label arrays but
    intentionally retains the original history and any caller metadata.
    \"\"\"

    y: FloatArray
    period_start: DateArray
    period_end: DateArray
    known_at: DateArray
    version: VersionArray
    lead: Integer
    series: str
    target_mode: Literal["forecast"]
    scoring_policy: Literal["first_disclosed"]
    history_events: pd.DataFrame
    frequency: NotRequired[str]
    units: NotRequired[str]
    node_idx: NotRequired[Integer]


class OriginData(TypedDict):
    time_index: Dates


class TemporalCache(OriginData):
    \"\"\"Data fields consumed by the temporal validator; model fields stay external.\"\"\"

    temporal_schema: str
    feature_policy: str
    monthly_index: Dates
    X: FloatArray | FeatureArray
    node_names: Sequence[str]
    node_class: Sequence[str]
    target_specs: Mapping[str, TargetSpec]


class Fold(TypedDict):
    train: Sequence[int]
    val: Sequence[int]
    test: Sequence[int]


class MaseHistory(TypedDict):
    values: FloatArray
    period_start: DateArray
    period_end: DateArray
    frequency: str


TEMPORAL_SCHEMA: Final = "abacus-events-v1"
EVENT_COLUMNS: Final = ("series", "period_start", "period_end", "known_at", "value", "version")
TOMBSTONE_COLUMNS: Final = (*EVENT_COLUMNS, "state")
LABEL_COLUMNS: Final = ("y", "period_start", "period_end", "known_at", "version")
_EVENT_STATES: Final = frozenset(("finite", "missing", "withdrawn"))
_DATE_COLUMNS: Final = ("period_start", "period_end", "known_at")
_LABEL_METADATA: Final[tuple[Literal["period_start", "period_end", "known_at", "version"], ...]] = (
    "period_start", "period_end", "known_at", "version")


def _timestamp(value: object) -> pd.Timestamp:
    \"\"\"Narrow a scalar from a date column normalized by validate_events.\"\"\"
    if not isinstance(value, pd.Timestamp):
        raise TypeError("Expected a normalized event timestamp")
    return value


def _float_series(value: object) -> TypeGuard[pd.Series[float]]:
    \"\"\"Pandas stubs do not account for dtype=float overriding string inputs.\"\"\"
    return isinstance(value, pd.Series) and value.dtype == np.dtype(float)


def _utc_index(values: PeriodDates) -> pd.DatetimeIndex:
    \"\"\"Keep pandas' component-date assembly as well as its scalar-array parser.

    Index supplies the array overload missing from the pinned parser stubs for
    mixed/object date sequences. Component mappings use pandas' own DataFrame
    assembly path; no second date validation or coercion policy is introduced.
    \"\"\"
    if isinstance(values, (pd.DataFrame, Mapping)):
        parsed = pd.to_datetime(pd.DataFrame(values), utc=True)
        return pd.DatetimeIndex(parsed).tz_localize(None)
    return pd.DatetimeIndex(pd.to_datetime(pd.Index(values), utc=True)).tz_localize(None)


def validate_events(events: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Return normalized version records; reject absent timing and ambiguous facts.\"\"\"
    missing = set(EVENT_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"Missing event fields: {sorted(missing)}")
    frame = events.copy()
    for key in ("period_start", "period_end", "known_at"):
        frame[key] = pd.to_datetime(frame[key], utc=True, errors="raise").dt.tz_localize(None)
    if frame[list(EVENT_COLUMNS)].isna().any().any():
        raise ValueError("Event values, dates, series and versions must be present")
    frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    if not np.isfinite(frame["value"]).all():
        raise ValueError("Event values must be finite")
    if (frame.period_start > frame.period_end).any() or (frame.known_at < frame.period_end).any():
        raise ValueError("Observation intervals must precede their availability")
    for key in ("series", "version"):
        if frame[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty {key}")
        frame[key] = frame[key].astype(str)
    identity = ["series", "period_start", "period_end", "known_at"]
    if (frame.groupby(identity).value.nunique() > 1).any():
        raise ValueError("Conflicting values at the same availability time")
    version_key = ["series", "period_start", "period_end", "version"]
    if frame.groupby(version_key)[["value", "known_at"]].nunique().gt(1).any().any():
        raise ValueError("A version cannot change its value or availability")
    return frame.drop_duplicates(list(EVENT_COLUMNS)).sort_values(
        ["series", "period_end", "period_start", "known_at", "version"]
    ).reset_index(drop=True)


def validate_tombstone_events(events: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Validate an explicit state-aware view of finite and masked events.

    ``validate_events`` intentionally remains finite-only.  This additive
    validator requires a state column and permits a missing value only when
    that state is ``missing`` or ``withdrawn``.  It is suitable for views that
    expose an ALFRED withdrawal; ordinary six-column inputs still go through
    the strict validator above.
    \"\"\"
    missing = set(TOMBSTONE_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"Missing tombstone event fields: {sorted(missing)}")
    frame = events.copy()
    for key in ("period_start", "period_end", "known_at"):
        frame[key] = pd.to_datetime(frame[key], utc=True, errors="raise").dt.tz_localize(None)
    identifiers = ["series", "period_start", "period_end", "known_at", "version"]
    if frame[identifiers].isna().any().any():
        raise ValueError("Tombstone event identifiers and dates must be present")
    if any(type(value) is not str or value not in _EVENT_STATES for value in frame["state"].tolist()):
        raise ValueError("Tombstone event state must be finite, missing or withdrawn")
    frame["state"] = frame["state"].astype(str)
    if any(type(value) is str and not value.strip() for value in frame["value"].tolist()):
        raise ValueError("Tombstone event values must be numeric or masked")
    frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    missing_value = frame["value"].isna()
    finite_state = frame["state"].eq("finite")
    if (finite_state & missing_value).any():
        raise ValueError("Finite tombstone events require finite values")
    if ((~finite_state) & ~missing_value).any():
        raise ValueError("Missing or withdrawn events require a masked value")
    if not np.isfinite(frame.loc[finite_state, "value"]).all():
        raise ValueError("Finite tombstone event values must be finite")
    if (frame.period_start > frame.period_end).any() or (frame.known_at < frame.period_end).any():
        raise ValueError("Tombstone observation intervals must precede their availability")
    for key in ("series", "version"):
        if frame[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty {key}")
        frame[key] = frame[key].astype(str)
    identity = ["series", "period_start", "period_end", "known_at"]
    if frame.groupby(identity, dropna=False).state.nunique().gt(1).any():
        raise ValueError("Conflicting tombstone states at the same availability time")
    finite_by_identity = frame.loc[finite_state].groupby(identity, dropna=False).value.nunique()
    if finite_by_identity.gt(1).any():
        raise ValueError("Conflicting finite values at the same availability time")
    version_key = ["series", "period_start", "period_end", "version"]
    grouped = frame.groupby(version_key, dropna=False)
    if grouped.state.nunique().gt(1).any() or grouped.known_at.nunique().gt(1).any():
        raise ValueError("A tombstone version cannot change its state or availability")
    finite_by_version = frame.loc[finite_state].groupby(version_key, dropna=False).value.nunique()
    if finite_by_version.gt(1).any():
        raise ValueError("A tombstone version cannot change its value")
    return frame.drop_duplicates(list(TOMBSTONE_COLUMNS)).sort_values(
        ["series", "period_end", "period_start", "known_at", "version", "state"]
    ).reset_index(drop=True)


def events_asof(events: pd.DataFrame, origin: DateLike, first: bool = False, *,
                sidecar: TemporalSidecar[object] | None = None,
                include_tombstones: bool = False) -> pd.DataFrame:
    \"\"\"One available version per exact observation interval at this origin.

    A sidecar can refine the finite snapshot after the shared availability
    selector has run. Frames without a sidecar retain the legacy finite-only
    behavior. Pass ``include_tombstones=True`` for the additive state-aware
    result; finite consumers should continue using the default view.
    \"\"\"
    if include_tombstones:
        return events_asof_state(events, origin, first, sidecar=sidecar)
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    if selected_sidecar is not None and not _is_temporal_sidecar(selected_sidecar):
        raise ValueError("Temporal sidecar is malformed")
    frame = validate_events(events)
    cutoff = pd.Timestamp(origin)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    frame = frame.loc[frame.known_at <= cutoff]
    snapshot = frame.drop_duplicates(["series", "period_start", "period_end"],
                                     keep="first" if first else "last").reset_index(drop=True)
    if selected_sidecar is None:
        return snapshot
    snapshot.attrs[TEMPORAL_SIDECAR_ATTR] = deepcopy(selected_sidecar)
    if first:
        return snapshot
    selected = selected_sidecar.select(snapshot, cutoff, first=False)
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("Temporal sidecar selector must return a DataFrame")
    selected = validate_events(selected)
    selected.attrs = deepcopy(snapshot.attrs)
    return selected.reset_index(drop=True)


def _state_sidecar(value: object) -> TemporalStateSidecar[object]:
    if not isinstance(value, TemporalStateSidecar) or not value.state_aware:
        raise ValueError("Temporal sidecar has no state-aware selector")
    return value


def events_asof_state(events: pd.DataFrame, origin: DateLike, first: bool = False, *,
                      sidecar: TemporalSidecar[object] | None = None) -> pd.DataFrame:
    \"\"\"Return one explicit finite/missing/withdrawn event per interval.

    A withdrawn row has ``state='withdrawn'`` and a masked ``value``.  The
    cutoff is inclusive at ``known_at``.  ``first=True`` retains the existing
    finite first-disclosure behavior and therefore does not reinterpret a
    withdrawal as scoring truth; use :func:`events_with_state` to inspect the
    complete state history.
    \"\"\"
    if "state" in events.columns:
        frame = validate_tombstone_events(events)
        cutoff = pd.Timestamp(origin)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert("UTC").tz_localize(None)
        available = frame.loc[frame.known_at <= cutoff]
        if first:
            available = available.loc[available["state"].eq("finite")]
        return validate_tombstone_events(
            available.drop_duplicates(["series", "period_start", "period_end"],
                                      keep="first" if first else "last").reset_index(drop=True))
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    frame = validate_events(events)
    cutoff = pd.Timestamp(origin)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    if selected_sidecar is None:
        available = frame.loc[frame.known_at <= cutoff]
        snapshot = available.drop_duplicates(["series", "period_start", "period_end"],
                                              keep="first" if first else "last").reset_index(drop=True)
        snapshot["state"] = "finite"
        return validate_tombstone_events(snapshot)
    state_sidecar = _state_sidecar(selected_sidecar)
    selected = state_sidecar.select_state(frame, cutoff, first=first)
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("Temporal state selector must return a DataFrame")
    result = validate_tombstone_events(selected)
    result.attrs = deepcopy(frame.attrs)
    result.attrs[TEMPORAL_SIDECAR_ATTR] = deepcopy(selected_sidecar)
    return result.reset_index(drop=True)


def events_with_state(events: pd.DataFrame, *,
                      sidecar: TemporalSidecar[object] | None = None) -> pd.DataFrame:
    \"\"\"Return the complete explicit state history for an event frame.

    Finite rows receive ``state='finite'``.  An ALFRED sidecar adds every raw
    missing version as ``missing`` or ``withdrawn`` and retains its version,
    interval, availability and raw evidence columns where available.
    \"\"\"
    if "state" in events.columns:
        return validate_tombstone_events(events)
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    frame = validate_events(events)
    if selected_sidecar is None:
        result = frame.copy()
        result["state"] = "finite"
        return validate_tombstone_events(result)
    state_sidecar = _state_sidecar(selected_sidecar)
    selected = state_sidecar.select_state_history(frame)
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("Temporal state history selector must return a DataFrame")
    result = validate_tombstone_events(selected)
    result.attrs = deepcopy(frame.attrs)
    result.attrs[TEMPORAL_SIDECAR_ATTR] = deepcopy(selected_sidecar)
    return result.reset_index(drop=True)


# Descriptive aliases keep the additive view discoverable without changing the
# established finite ``events_asof``/``validate_events`` entry points.
events_asof_with_state = events_asof_state


def first_disclosed(events: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Fixed scoring truth: earliest supplied disclosure per exact interval.\"\"\"
    return validate_events(events).drop_duplicates(
        ["series", "period_start", "period_end"], keep="first").reset_index(drop=True)


def history_asof(events: pd.DataFrame, origins: Dates, periods: PeriodDates, series: str, *,
                 sidecar: TemporalSidecar[object] | None = None) -> FloatArray:
    \"\"\"[origin, observation-period] values using versions actually available then.

    For target histories pass target_spec['history_events'], whose observation periods
    are economic periods, not forecast origins. Missing periods stay NaN.
    \"\"\"
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    frame = validate_events(events)
    frame = frame.loc[frame.series == series]
    result = np.full((len(origins), len(periods)), np.nan)
    periods = _utc_index(periods)
    for row, origin in enumerate(origins):
        snapshot = events_asof(frame, origin, sidecar=selected_sidecar)
        if snapshot.period_end.duplicated().any():
            raise ValueError("Ambiguous intervals share a period end")
        result[row] = snapshot.set_index("period_end").value.reindex(periods).to_numpy()
    return result


def fiscal_revenue_events(raw: pd.DataFrame, tag_priority: Sequence[str]) -> pd.DataFrame:
    \"\"\"Select direct quarterly SEC facts, retaining accession versions and exact dates.

    Input columns: series,start,end,filed,val,accn,tag,form. Units must already be USD.
    The explicit 70–110 day duration filter accepts 13/14-week fiscal quarters. Annual
    and year-to-date facts are excluded; Q4 without a direct quarterly fact is absent.
    Tag priority applies within an accession/interval, never across release versions.
    \"\"\"
    required = {"series", "start", "end", "filed", "val", "accn", "tag", "form"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing SEC fields: {sorted(required - set(raw.columns))}")
    frame = raw.copy()
    for column in ("start", "end", "filed"):
        frame[column] = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None)
    frame = frame.loc[frame.form.isin(["10-Q", "10-K", "10-Q/A", "10-K/A"])
                      & frame.tag.isin(tag_priority)].copy()
    if frame[["start", "end", "filed", "accn", "val"]].isna().any().any():
        raise ValueError("SEC facts require actual filing dates, intervals and accessions")
    days = (frame.end - frame.start).dt.days
    frame = frame.loc[days.between(70, 110)].copy()
    frame["_tag_rank"] = frame.tag.map({tag: n for n, tag in enumerate(tag_priority)})
    key = ["series", "start", "end", "accn", "filed"]
    chosen_rank = frame.groupby(key)["_tag_rank"].transform("min")
    frame = frame.loc[frame._tag_rank == chosen_rank].copy()
    frame = frame.rename(columns={"start": "period_start", "end": "period_end",
                                  "val": "value", "accn": "version"})
    frame["known_at"] = frame.filed.dt.normalize() + pd.Timedelta(days=1)
    return validate_events(frame.drop(columns="_tag_rank"))


def revenue_targets(events: pd.DataFrame, monthly_index: Dates, series: str, lead: Integer = 3) -> TargetSpec:
    \"\"\"Sparse F task: last monthly origin strictly before each actual fiscal interval.

    Truth is first-disclosed numerator / first-disclosed year-ago denominator - 1;
    known_at is the later disclosure. Match 350–380-day separation for both interval
    endpoints, permitting 52/53-week calendars, and reject ambiguous matches. No
    extrapolation, missing-quarter filling or annual-minus-YTD derivation is performed.
    ``lead`` is nominal display metadata; dates determine safety and label placement.
    \"\"\"
    index = pd.DatetimeIndex(monthly_index)
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Origins must be unique and increasing")
    truth = first_disclosed(events)
    truth = truth.loc[truth.series == series]
    growth: list[EventRecord] = []
    for row in truth.itertuples(index=False):
        end_days = (_timestamp(row.period_end) - truth.period_end).dt.days
        start_days = (_timestamp(row.period_start) - truth.period_start).dt.days
        prior = truth.loc[end_days.between(350, 380) & start_days.between(350, 380)]
        if len(prior) > 1:
            raise ValueError("Ambiguous fiscal year-ago interval")
        if prior.empty or prior.iloc[0].value <= 0:
            continue
        base = prior.iloc[0]
        growth.append({"series": series, "period_start": _timestamp(row.period_start),
                       "period_end": _timestamp(row.period_end),
                       "known_at": max(_timestamp(row.known_at), _timestamp(base.known_at)),
                       "value": row.value / base.value - 1,
                       "version": f"{row.version}|{base.version}"})
    history = validate_events(pd.DataFrame(growth, columns=EVENT_COLUMNS))
    spec: TargetSpec = {"y": np.full(len(index), np.nan), "lead": int(lead),
            "target_mode": "forecast",
            "scoring_policy": "first_disclosed", "history_events": history,
            "series": series, "version": np.full(len(index), None, dtype=object),
            "period_start": np.full(len(index), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"),
            "period_end": np.full(len(index), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"),
            "known_at": np.full(len(index), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")}
    for row in history.itertuples(index=False):
        pos = index.searchsorted(row.period_start, side="left") - 1
        if pos < 0:
            continue
        # Periods beyond the supplied calendar are outside the requested task range.
        if _timestamp(row.period_end) > index[-1]:
            continue
        if np.isfinite(spec["y"][pos]):
            raise ValueError("Multiple fiscal targets map to one origin")
        spec["y"][pos] = row.value
        spec["version"][pos] = row.version
        for key in _DATE_COLUMNS:
            spec[key][pos] = _timestamp(getattr(row, key)).to_datetime64()
    return spec


def shift_target(spec: TargetSpec, horizon: Integer) -> TargetSpec:
    \"\"\"Direct horizon h shifts labels h-1 origins earlier, with all label metadata.\"\"\"
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    out: TargetSpec = {**spec}
    offset = int(horizon) - 1
    for key in LABEL_COLUMNS:
        if key not in spec:
            raise ValueError(f"Missing label metadata: {key}")
        values = np.asarray(spec[key])
        fill = np.datetime64("NaT", "ns") if values.dtype.kind == "M" else (np.nan if key == "y" else None)
        shifted = np.full(values.shape, fill, dtype=values.dtype if key != "version" else object)
        if offset < len(values):
            shifted[:len(values) - offset] = values[offset:]
        out[key] = shifted
    out["lead"] = int(spec["lead"]) + offset
    return out


def available_labels(spec: TargetSpec, indices: ArrayLike, cutoff: DateLike) -> PositionArray:
    \"\"\"Retain only finite labels whose complete scoring truth is available by cutoff.

    Use validation start for fitting labels and test start for validation labels.
    Same cutoff policy applies to baselines and graph/model fitting targets.
    \"\"\"
    positions: PositionArray = np.asarray(indices, dtype=int)
    if "known_at" not in spec:
        raise ValueError("Target availability metadata is required")
    known = pd.to_datetime(np.asarray(spec["known_at"])[positions], utc=True)
    selected: PositionArray = positions[np.isfinite(np.asarray(spec["y"])[positions]) & known.notna()
                   & (known <= pd.to_datetime(cutoff, utc=True))]
    return selected


def typed_change(values: ChangeValues, kind: str, periods: int = 1) -> pd.Series[float]:
    \"\"\"Percentage-point/level differences for rates, spreads and signed oil prices.

    Strictly positive levels use fractional change, without filling missing months.
    Signed prices use native-unit differences; calling code should label units clearly.
    \"\"\"
    series = pd.Series(values, copy=True, dtype=float)
    if not _float_series(series):
        raise TypeError("Expected the requested float64 series")
    if periods < 1:
        raise ValueError("Change periods must be positive")
    if np.isinf(series).any():
        raise ValueError("Transforms require finite or missing input values")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if kind in ("rate", "spread", "signed_price"):
            result = series.diff(periods)
        elif kind == "positive_level":
            if (series.dropna() <= 0).any():
                raise ValueError("Positive-level transform received a nonpositive value")
            result = series / series.shift(periods) - 1
        else:
            raise ValueError(f"Unknown transform kind: {kind}")
    if np.isinf(result).any():
        raise ValueError("Transform overflow produced a nonfinite result")
    return result


def validate_temporal_cache(data: TemporalCache) -> None:
    \"\"\"Reject legacy caches and incomplete timing; validation never upgrades a cache.\"\"\"
    if data.get("temporal_schema") != TEMPORAL_SCHEMA:
        raise ValueError("Incompatible temporal cache schema; rebuild from source events")
    if data.get("feature_policy") != "per_origin_asof":
        raise ValueError("Cache must reconstruct features separately at each origin")
    if "monthly_index" not in data or "time_index" not in data or "X" not in data or not data.get("target_specs"):
        raise ValueError("Cache requires origin index, features and targets")
    index = _utc_index(data["monthly_index"])
    alias = _utc_index(data["time_index"])
    if not index.equals(alias):
        raise ValueError("time_index must equal canonical monthly_index forecast origins")
    if pd.DatetimeIndex(data["time_index"]).tz is not None or pd.DatetimeIndex(data["monthly_index"]).tz is not None:
        raise ValueError("Cache origins must use UTC represented without timezone")
    if not index.is_unique or not index.is_monotonic_increasing or index.hasnans:
        raise ValueError("Invalid origin index")
    features = np.asarray(data["X"])
    if features.ndim != 3 or min(features.shape) < 1 or not np.isfinite(features).all():
        raise ValueError("Features require finite nonempty (time, node, feature) shape")
    if len(features) != len(index):
        raise ValueError("Features and origins have different lengths")
    names, classes = data.get("node_names", []), data.get("node_class", [])
    if len(names) != features.shape[1] or len(set(names)) != len(names) or len(classes) != len(names):
        raise ValueError("Node metadata must match feature tensor")
    if not set(classes).issubset({"macro", "corp"}):
        raise ValueError("Unknown node class")
    for name, spec in data["target_specs"].items():
        node = spec.get("node_idx")
        if not isinstance(node, (int, np.integer)) or not 0 <= node < len(names):
            raise ValueError(f"{name}: explicit valid node_idx required")
        # Preserve native dispatch: Boolean indexing can return an array rather
        # than a name. This boundary must not coerce the index or lookup result.
        node_name: object = itemgetter(node)(names)
        if spec.get("series") != node_name:
            raise ValueError(f"{name}: explicit series must match target node")
        if spec.get("target_mode") != "forecast":
            raise ValueError(f"{name}: explicit forecast target_mode required; nowcast is unsupported")
        if not isinstance(spec.get("lead"), (int, np.integer)) or spec["lead"] < 1:
            raise ValueError(f"{name}: explicit positive nominal lead required")
        if spec.get("scoring_policy") != "first_disclosed" or "history_events" not in spec:
            raise ValueError(f"{name}: explicit scoring policy and version history required")
        validate_events(spec["history_events"])
        for key in LABEL_COLUMNS:
            if key not in spec or len(spec[key]) != len(index):
                raise ValueError(f"{name}: missing or misaligned {key}")
        if np.isinf(spec["y"]).any():
            raise ValueError(f"{name}: labels may be finite or missing, never infinite")
        finite = np.isfinite(spec["y"])
        for key in _LABEL_METADATA:
            if pd.isna(np.asarray(spec[key])[finite]).any():
                raise ValueError(f"{name}: finite labels require {key}")
        starts = pd.to_datetime(np.asarray(spec["period_start"])[finite])
        ends = pd.to_datetime(np.asarray(spec["period_end"])[finite])
        known = pd.to_datetime(np.asarray(spec["known_at"])[finite])
        if (starts > ends).any() or (known < ends).any():
            raise ValueError(f"{name}: invalid label interval or availability")
        if (index[finite] >= starts).any():
            raise ValueError(f"{name}: forecast origins must precede actual observation intervals")
        if pd.MultiIndex.from_arrays([starts, ends]).has_duplicates:
            raise ValueError(f"{name}: a scoring interval may occur only once per horizon")


def monthly_targets(events: pd.DataFrame, origins: Dates, series: str, kind: str = "positive_level") -> TargetSpec:
    \"\"\"First-disclosed year-over-year change; unemployment uses percentage points.\"\"\"
    truth = first_disclosed(events)
    truth = truth.loc[truth.series == series].set_index("period_end")
    rows: list[EventRecord] = []
    for index_end, row in truth.iterrows():
        end = _timestamp(index_end)
        prior_end = end - pd.offsets.MonthEnd(12)
        if prior_end not in truth.index:
            continue
        prior = truth.loc[prior_end]
        operands: list[object] = [prior.value, row.value]
        value = typed_change(operands, kind).iloc[-1]
        rows.append(dict(series=series, period_start=_timestamp(row.period_start), period_end=end,
                         known_at=max(_timestamp(row.known_at), _timestamp(prior.known_at)), value=value,
                         version=f"{row.version}|{prior.version}"))
    history = validate_events(pd.DataFrame(rows, columns=EVENT_COLUMNS))
    return target_from_history(history, origins, series, lead=1, frequency="monthly",
                               units="percentage_points" if kind == "rate" else "fraction")


def target_from_history(history: pd.DataFrame, origins: Dates, series: str, lead: Integer,
                        frequency: str, units: str = "fraction") -> TargetSpec:
    origins = pd.DatetimeIndex(origins)
    spec: TargetSpec = dict(y=np.full(len(origins), np.nan), lead=lead, series=series,
                frequency=frequency, units=units, target_mode="forecast",
                scoring_policy="first_disclosed", history_events=validate_events(history),
                version=np.full(len(origins), None, dtype=object),
                period_start=np.full(len(origins), np.datetime64("NaT", "ns")),
                period_end=np.full(len(origins), np.datetime64("NaT", "ns")),
                known_at=np.full(len(origins), np.datetime64("NaT", "ns")))
    for row in first_disclosed(history).itertuples(index=False):
        pos = origins.searchsorted(row.period_start) - 1
        if pos < 0 or _timestamp(row.period_end) > origins[-1]:
            continue
        if np.isfinite(spec["y"][pos]):
            raise ValueError("Multiple targets at one forecast origin")
        spec["y"][pos] = row.value
        spec["version"][pos] = row.version
        for key in _DATE_COLUMNS:
            spec[key][pos] = _timestamp(getattr(row, key)).to_datetime64()
    return spec


def disclosed_history(spec: TargetSpec, origin: DateLike) -> pd.DataFrame:
    \"\"\"First-disclosed target values usable for conditioning at this origin.\"\"\"
    frame = events_asof(spec["history_events"], origin, first=True)
    return frame.loc[frame.series == spec["series"]].sort_values("period_end")


def target_aux(spec: TargetSpec, origin: DateLike, anchor_k: int, n_lags: int) -> FeatureArray:
    values = disclosed_history(spec, origin).value.to_numpy()
    if not len(values):
        raise ValueError("No disclosed target history at forecast origin")
    if len(values) < n_lags:
        raise ValueError("Insufficient disclosed target lags; target padding is unsupported")
    result: FeatureArray = np.r_[np.mean(values[-anchor_k:]), values[-n_lags:][::-1]].astype(np.float32)
    return result


def fit_positions(data: OriginData, fold: Fold, spec: TargetSpec, split: Split, lookback: int) -> PositionArray:
    positions: PositionArray = np.arange(max(fold[split][0], lookback), fold[split][1])
    cutoff = data["time_index"][fold["val" if split == "train" else "test"][0]]
    if split == "test":
        selected: PositionArray = positions[np.isfinite(spec["y"][positions])]
        return selected
    return available_labels(spec, positions, cutoff)


def forecast_ids(data: OriginData, spec: TargetSpec, positions: Positions) -> list[ForecastId]:
    return [(str(data["time_index"][t]), str(spec["period_start"][t]),
             str(spec["period_end"][t])) for t in positions]


def fit_mase_history(data: OriginData, fold: Fold, spec: TargetSpec, lookback: int,
                     positions: Positions | None = None) -> MaseHistory:
    \"\"\"Finite training labels only, with exact period identities for gap-safe MASE.\"\"\"
    if positions is None:
        positions = fit_positions(data, fold, spec, "train", lookback)
    return dict(values=np.asarray(spec["y"])[positions],
                period_start=np.asarray(spec["period_start"])[positions],
                period_end=np.asarray(spec["period_end"])[positions],
                frequency=spec.get("frequency", "fiscal_quarter"))


def causal_node_features(events: pd.DataFrame, origins: Dates, names: Sequence[str],
                         kinds: Mapping[str, str], frequencies: Mapping[str, str], *,
                         sidecar: TemporalSidecar[object] | None = None) -> FeatureArray:
    \"\"\"Seven features: last level/change/6-month change, age, missing flag, calendar.

    Each historical origin reconstructs its own vintage. Daily predictors use monthly
    means of available daily observations in completed months (not assumed complete
    business-day coverage); monthly observations and fiscal intervals stay unfilled.
    Zero is a feature placeholder accompanied by an explicit missing indicator.
    \"\"\"
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    events = validate_events(events)
    origins = pd.DatetimeIndex(origins)
    result = np.zeros((len(origins), len(names), 7), dtype=np.float32)
    state_aware = selected_sidecar is None or (
        isinstance(selected_sidecar, TemporalStateSidecar) and selected_sidecar.state_aware)
    for j, name in enumerate(names):
        source = events.loc[events.series == name]
        for i, origin in enumerate(origins):
            if state_aware:
                snap = events_asof_state(source, origin, sidecar=selected_sidecar)
                snap = snap.sort_values("period_end")
                if snap.empty or snap.state.iloc[-1] != "finite":
                    result[i, j, 4] = 1.
                    continue
                snap = snap.loc[snap.state == "finite"]
            else:
                snap = events_asof(source, origin, sidecar=selected_sidecar)
                if snap.empty:
                    result[i, j, 4] = 1.
                    continue
                snap = snap.sort_values("period_end")
            cyc = [np.sin(2 * np.pi * origin.month / 12), np.cos(2 * np.pi * origin.month / 12)]
            result[i, j, 5:] = cyc
            last = snap.iloc[-1]
            if frequencies[name] == "fiscal_quarter":
                values = snap.set_index("period_end").value
                # Only exact year-ago fiscal matching supplies a growth feature.
                matches = snap.loc[(last.period_end - snap.period_end).dt.days.between(350, 380)
                                   & (last.period_start - snap.period_start).dt.days.between(350, 380)]
                change = last.value / matches.iloc[0].value - 1 if len(matches) == 1 and matches.iloc[0].value > 0 else np.nan
                change6 = np.nan
            else:
                values = snap.set_index("period_end").value
                if frequencies[name] == "D":
                    values = values.resample("ME").mean()
                    values = values.loc[values.index <= origin]
                elif frequencies[name] != "M":
                    raise ValueError("Unsupported source frequency")
                if values.empty:
                    result[i, j, 4] = 1.
                    continue
                values = values.reindex(pd.date_range(values.index[0], values.index[-1], freq="ME"))
                change = typed_change(values, kinds[name], 1).iloc[-1]
                change6 = typed_change(values, kinds[name], 6).iloc[-1]
                last = snap.loc[snap.period_end <= values.index[-1]].iloc[-1]
            block = [float(values.iloc[-1]), change, change6,
                     (origin - last.period_end).days / 30.4375,
                     float(not np.isfinite(change) or not np.isfinite(change6))]
            result[i, j, :5] = np.nan_to_num(block, nan=0.)
    return result
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/timing.py"] = """\
\"\"\"Pure timing contracts for monthly walk-forward evaluation.

The contracts in this module describe calendar boundaries and explicit row
membership.  They do not acquire data, fit models, or infer a purge from a
nominal forecast horizon.  Expanding folds retain the historical Abacus
position semantics.  Rolling windows are declared, but remain unavailable
until every fitted consumer has been audited for explicit membership.
\"\"\"
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
import hashlib
import json
from numbers import Integral
from typing import Literal, cast

import pandas as pd

__all__: tuple[str, ...] = (
    "TimingMode",
    "RollingStatus",
    "DateLike",
    "TimingError",
    "RollingUnavailableError",
    "TimingPolicy",
    "FoldWindow",
    "build_monthly_folds",
    "eligible_label_positions",
)

type TimingMode = Literal["expanding", "rolling"]
type RollingStatus = Literal["pending", "verified"]
type DateLike = str | date | datetime | pd.Timestamp

_SCHEMA = "abacus-timing-v1"
_MODES: tuple[TimingMode, ...] = ("expanding", "rolling")
_ROLLING_STATUSES: tuple[RollingStatus, ...] = ("pending", "verified")


class TimingError(ValueError):
    \"\"\"Raised when a timing policy, fold, or label boundary is invalid.\"\"\"


class RollingUnavailableError(TimingError):
    \"\"\"Raised when a declared rolling policy is asked to execute prematurely.\"\"\"


def _digest(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text(value: object, label: str) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise TimingError(f"{label} must be a nonempty string")
    if value != value.strip():
        raise TimingError(f"{label} must not have surrounding whitespace")
    return value


def _exact_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TimingError(f"{label} must be an integer")
    return int(value)


def _timestamp(value: object, label: str) -> pd.Timestamp:
    if not isinstance(value, (str, date, datetime, pd.Timestamp)):
        raise TimingError(f"{label} must be a valid timestamp")
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TimingError(f"{label} must be a valid timestamp") from error
    if pd.isna(parsed):
        raise TimingError(f"{label} must be present")
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed


def _digest_text(value: object, label: str) -> str:
    text = _text(value, label)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise TimingError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _position_tuple(value: object, label: str, *, allow_empty: bool) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TimingError(f"{label} must be a sequence of integer positions")
    result = tuple(_exact_int(item, f"{label} position") for item in value)
    if not allow_empty and not result:
        raise TimingError(f"{label} must be nonempty")
    if any(item < 0 for item in result):
        raise TimingError(f"{label} positions must be nonnegative")
    if len(set(result)) != len(result):
        raise TimingError(f"{label} positions must be unique")
    if result != tuple(sorted(result)):
        raise TimingError(f"{label} positions must be strictly increasing")
    return result


def _month_end_tuple(value: object, label: str = "month_ends") -> tuple[pd.Timestamp, ...]:
    if not isinstance(value, pd.DatetimeIndex):
        raise TimingError(f"{label} must be a pandas DatetimeIndex")
    if len(value) == 0:
        raise TimingError(f"{label} must be nonempty")
    if value.tz is not None:
        raise TimingError(f"{label} must be timezone-naive")
    return _validate_month_end_values(tuple(value), label)


def _validate_month_end_values(
    value: Sequence[object], label: str = "month_ends"
) -> tuple[pd.Timestamp, ...]:
    if not value:
        raise TimingError(f"{label} must be nonempty")
    result = tuple(_timestamp(item, label) for item in value)
    if any(item != item.normalize() or item.day != item.days_in_month for item in result):
        raise TimingError(f"{label} must contain midnight month-end timestamps")
    if any(left >= right for left, right in zip(result, result[1:])):
        raise TimingError(f"{label} must be strictly increasing")
    return result


def _timestamp_sequence(value: object, label: str) -> tuple[pd.Timestamp, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TimingError(f"{label} must be a sequence of timestamps")
    return tuple(_timestamp(item, f"{label} value") for item in value)


@dataclass(frozen=True, slots=True, init=False)
class TimingPolicy:
    \"\"\"Immutable monthly timing declaration.

    ``rolling_window_years`` is required to be five or ten only for rolling
    policies.  ``rolling_status`` is carried into identities and metadata;
    rolling execution remains unavailable in this E1 contract even if a
    future caller supplies an externally verified status.

    ``stage`` and ``wave_id`` are accepted as keyword aliases for
    ``stage_id``.  ``rolling_years`` is an alias for
    ``rolling_window_years`` so serialized state has one canonical spelling.
    \"\"\"

    mode: TimingMode
    rolling_window_years: int | None
    validation_months: int
    test_months: int
    embargo_months: int
    lookback: int
    stage_id: str
    rolling_status: RollingStatus

    def __init__(
        self,
        mode: TimingMode = "expanding",
        rolling_window_years: int | None = None,
        validation_months: int = 12,
        test_months: int = 12,
        embargo_months: int = 5,
        lookback: int = 0,
        stage_id: str = "E1",
        rolling_status: RollingStatus = "pending",
        *,
        stage: str | None = None,
        wave_id: str | None = None,
        rolling_years: int | None = None,
    ) -> None:
        if rolling_window_years is not None and rolling_years is not None:
            raise TypeError("Provide rolling_window_years or rolling_years, not both")
        if rolling_years is not None:
            rolling_window_years = rolling_years

        aliases = tuple(value for value in (stage, wave_id) if value is not None)
        if aliases and any(value != aliases[0] for value in aliases):
            raise TypeError("stage and wave_id must agree")
        if aliases and stage_id != "E1" and stage_id != aliases[0]:
            raise TypeError("stage_id, stage, and wave_id must agree")
        if aliases:
            stage_id = aliases[0]

        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "rolling_window_years", rolling_window_years)
        object.__setattr__(self, "validation_months", validation_months)
        object.__setattr__(self, "test_months", test_months)
        object.__setattr__(self, "embargo_months", embargo_months)
        object.__setattr__(self, "lookback", lookback)
        object.__setattr__(self, "stage_id", stage_id)
        object.__setattr__(self, "rolling_status", rolling_status)
        self.__post_init__()

    def __post_init__(self) -> None:
        if type(self.mode) is not str or self.mode not in _MODES:
            raise TimingError("mode must be expanding or rolling")
        for label, value in (
            ("validation_months", self.validation_months),
            ("test_months", self.test_months),
        ):
            normalized = _exact_int(value, label)
            if normalized <= 0:
                raise TimingError(f"{label} must be positive")
        embargo = _exact_int(self.embargo_months, "embargo_months")
        if embargo <= 0:
            raise TimingError("embargo_months must be nonzero and positive")
        lookback = _exact_int(self.lookback, "lookback")
        if lookback < 0:
            raise TimingError("lookback must be nonnegative")
        _text(self.stage_id, "stage_id")
        if type(self.rolling_status) is not str or self.rolling_status not in _ROLLING_STATUSES:
            raise TimingError("rolling_status must be pending or verified")

        window = self.rolling_window_years
        if window is not None:
            window = _exact_int(window, "rolling_window_years")
            if window not in (5, 10):
                raise TimingError("rolling_window_years must be 5 or 10")
        if self.mode == "rolling" and window is None:
            raise TimingError("rolling policies require a 5 or 10 year window")
        if self.mode == "expanding" and window is not None:
            raise TimingError("expanding policies cannot declare a rolling window")

    @property
    def identity(self) -> str:
        \"\"\"Stable SHA-256 identity of the canonical policy declaration.\"\"\"
        return _digest(self._identity_payload())

    @property
    def identity_hash(self) -> str:
        \"\"\"Alias for :attr:`identity`.\"\"\"
        return self.identity

    @property
    def policy_identity(self) -> str:
        \"\"\"Alias used by fold and export contracts.\"\"\"
        return self.identity

    @property
    def policy_id(self) -> str:
        \"\"\"Alias for the stable policy identity.\"\"\"
        return self.identity

    @property
    def stage(self) -> str:
        \"\"\"Alias for the canonical stage identifier.\"\"\"
        return self.stage_id

    @property
    def wave_id(self) -> str:
        \"\"\"Alias for the canonical stage identifier.\"\"\"
        return self.stage_id

    @property
    def rolling_years(self) -> int | None:
        \"\"\"Alias for the canonical rolling window field.\"\"\"
        return self.rolling_window_years

    def _identity_payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "calendar_unit": "calendar_months",
            "mode": self.mode,
            "rolling_window_years": self.rolling_window_years,
            "validation_months": self.validation_months,
            "test_months": self.test_months,
            "embargo_months": self.embargo_months,
            "lookback": self.lookback,
            "stage_id": self.stage_id,
            "rolling_status": self.rolling_status,
        }

    def to_dict(self) -> dict[str, str | int | None]:
        \"\"\"Return a detached JSON-compatible policy record.\"\"\"
        payload = cast(dict[str, str | int | None], self._identity_payload().copy())
        payload["identity"] = self.identity
        return payload

    @property
    def metadata(self) -> dict[str, str | int | None]:
        \"\"\"Detached serializable metadata for this policy.\"\"\"
        return self.to_dict()

    def to_json(self) -> str:
        \"\"\"Return canonical JSON for the policy metadata.\"\"\"
        return json.dumps(self.metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True, slots=True)
class FoldWindow:
    \"\"\"Immutable fold with explicit row membership and calendar boundaries.\"\"\"

    train_positions: tuple[int, ...]
    validation_positions: tuple[int, ...]
    test_positions: tuple[int, ...]
    purge_positions: tuple[int, ...] = ()
    embargo_positions: tuple[int, ...] = ()
    month_ends: tuple[pd.Timestamp, ...] = ()
    policy_identity: str = ""
    fold_id: int = 0
    train_start: pd.Timestamp = field(init=False)
    train_end: pd.Timestamp = field(init=False)
    validation_start: pd.Timestamp = field(init=False)
    validation_end: pd.Timestamp = field(init=False)
    test_start: pd.Timestamp = field(init=False)
    test_end: pd.Timestamp = field(init=False)
    training_cutoff: pd.Timestamp = field(init=False)
    validation_cutoff: pd.Timestamp = field(init=False)
    test_cutoff: pd.Timestamp = field(init=False)

    def __post_init__(self) -> None:
        train = _position_tuple(self.train_positions, "train", allow_empty=False)
        validation = _position_tuple(self.validation_positions, "validation", allow_empty=False)
        test = _position_tuple(self.test_positions, "test", allow_empty=False)
        purge = _position_tuple(self.purge_positions, "purge", allow_empty=True)
        embargo = _position_tuple(self.embargo_positions, "embargo", allow_empty=True)
        if isinstance(self.month_ends, (str, bytes, bytearray)) or not isinstance(self.month_ends, Sequence):
            raise TimingError("month_ends must be a sequence of timestamps")
        month_ends = _validate_month_end_values(self.month_ends)
        identity = _digest_text(self.policy_identity, "policy_identity")
        fold_id = _exact_int(self.fold_id, "fold_id")
        if fold_id < 0:
            raise TimingError("fold_id must be nonnegative")

        object.__setattr__(self, "train_positions", train)
        object.__setattr__(self, "validation_positions", validation)
        object.__setattr__(self, "test_positions", test)
        object.__setattr__(self, "purge_positions", purge)
        object.__setattr__(self, "embargo_positions", embargo)
        object.__setattr__(self, "month_ends", month_ends)
        object.__setattr__(self, "policy_identity", identity)
        object.__setattr__(self, "fold_id", fold_id)

        groups = {
            "train": set(train),
            "validation": set(validation),
            "test": set(test),
            "purge": set(purge),
            "embargo": set(embargo),
        }
        names = tuple(groups)
        for index, left_name in enumerate(names):
            for right_name in names[index + 1 :]:
                if groups[left_name] & groups[right_name]:
                    raise TimingError(f"{left_name} and {right_name} positions overlap")

        maximum = len(month_ends) - 1
        if any(position > maximum for group in groups.values() for position in group):
            raise TimingError("fold positions are outside month_ends")
        if train[-1] >= validation[0]:
            raise TimingError("train and validation positions overlap or have no gap")
        if validation[-1] + 1 != test[0]:
            raise TimingError("validation and test positions must be adjacent")

        expected_gap = tuple(range(train[-1] + 1, validation[0]))
        declared_gap = tuple(sorted(purge + embargo))
        if not expected_gap:
            raise TimingError("a nonzero train-validation gap is required")
        if declared_gap != expected_gap:
            raise TimingError("purge and embargo positions must cover the exact gap")
        if not embargo:
            raise TimingError("embargo positions must be nonempty")

        object.__setattr__(self, "train_start", month_ends[train[0]])
        object.__setattr__(self, "train_end", month_ends[train[-1]])
        object.__setattr__(self, "validation_start", month_ends[validation[0]])
        object.__setattr__(self, "validation_end", month_ends[validation[-1]])
        object.__setattr__(self, "test_start", month_ends[test[0]])
        object.__setattr__(self, "test_end", month_ends[test[-1]])
        # These cutoffs retain the historical train->validation and
        # validation->test release-boundary convention.
        object.__setattr__(self, "training_cutoff", month_ends[validation[0]])
        object.__setattr__(self, "validation_cutoff", month_ends[test[0]])
        object.__setattr__(self, "test_cutoff", month_ends[test[-1]])

    @property
    def test_origins(self) -> tuple[pd.Timestamp, ...]:
        \"\"\"The test origin dates in explicit test-position order.\"\"\"
        return tuple(self.month_ends[position] for position in self.test_positions)

    @property
    def timing_policy_identity(self) -> str:
        \"\"\"Alias for the policy identity carried by the fold.\"\"\"
        return self.policy_identity

    @property
    def boundary_metadata(self) -> dict[str, str | None]:
        \"\"\"Detached date and release-cutoff metadata.\"\"\"
        values: dict[str, pd.Timestamp | None] = {
            "train_start": self.train_start,
            "train_end": self.train_end,
            "validation_start": self.validation_start,
            "validation_end": self.validation_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "training_cutoff": self.training_cutoff,
            "validation_cutoff": self.validation_cutoff,
            "test_cutoff": self.test_cutoff,
            "purge_start": self.month_ends[self.purge_positions[0]] if self.purge_positions else None,
            "purge_end": self.month_ends[self.purge_positions[-1]] if self.purge_positions else None,
            "embargo_start": self.month_ends[self.embargo_positions[0]],
            "embargo_end": self.month_ends[self.embargo_positions[-1]],
        }
        return {key: value.isoformat() if value is not None else None for key, value in values.items()}

    def _identity_payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "fold_id": self.fold_id,
            "policy_identity": self.policy_identity,
            "month_ends": [item.isoformat() for item in self.month_ends],
            "train_positions": list(self.train_positions),
            "validation_positions": list(self.validation_positions),
            "test_positions": list(self.test_positions),
            "purge_positions": list(self.purge_positions),
            "embargo_positions": list(self.embargo_positions),
            "boundaries": self.boundary_metadata,
        }

    @property
    def identity(self) -> str:
        \"\"\"Stable SHA-256 identity of the complete fold window.\"\"\"
        return _digest(self._identity_payload())

    @property
    def identity_hash(self) -> str:
        \"\"\"Alias for :attr:`identity`.\"\"\"
        return self.identity

    def to_dict(self) -> dict[str, object]:
        \"\"\"Return detached JSON-compatible fold metadata.\"\"\"
        payload = self._identity_payload().copy()
        payload["identity"] = self.identity
        return payload

    @property
    def metadata(self) -> dict[str, object]:
        \"\"\"Detached serializable metadata for this fold.\"\"\"
        return self.to_dict()

    def to_json(self) -> str:
        \"\"\"Return canonical JSON for the fold metadata.\"\"\"
        return json.dumps(self.metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _validate_fold_inputs(
    month_ends: pd.DatetimeIndex,
    policy: TimingPolicy,
    n_folds: int,
    min_train_months: int | None,
) -> tuple[tuple[pd.Timestamp, ...], int, int]:
    if not isinstance(policy, TimingPolicy):
        raise TypeError("policy must be a TimingPolicy")
    normalized_months = _month_end_tuple(month_ends)
    folds = _exact_int(n_folds, "n_folds")
    if folds <= 0:
        raise TimingError("n_folds must be positive")
    if min_train_months is None:
        minimum = max(policy.lookback * 3, len(normalized_months) // 3)
    else:
        minimum = _exact_int(min_train_months, "min_train_months")
        if minimum <= 0:
            raise TimingError("min_train_months must be positive")
    return normalized_months, folds, minimum


def build_monthly_folds(
    month_ends: pd.DatetimeIndex,
    policy: TimingPolicy,
    *,
    n_folds: int = 4,
    min_train_months: int | None = None,
) -> tuple[FoldWindow, ...]:
    \"\"\"Build deterministic monthly folds from an increasing month-end index.

    Expanding folds use the historical layout exactly: a train prefix, a
    nonzero embargo gap, validation, and adjacent test positions.  The step
    calculation is the existing ``make_walkforward_folds`` calculation.  A
    rolling policy is rejected explicitly, regardless of its status, because
    no fitted-consumer membership proof is part of this contract.

    If the index cannot contain one complete fold, the result is the explicit
    empty tuple.  No integer horizon is used to infer purge positions.
    \"\"\"
    normalized_months, folds, minimum = _validate_fold_inputs(
        month_ends, policy, n_folds, min_train_months
    )
    if policy.mode == "rolling":
        raise RollingUnavailableError(
            "Rolling fold execution is pending explicit fitted-consumer membership verification"
        )

    n_obs = len(normalized_months)
    validation = policy.validation_months
    test = policy.test_months
    embargo = policy.embargo_months
    first_test_end = minimum + embargo + validation + test
    room = n_obs - first_test_end
    step = max(test, room // max(folds - 1, 1)) if room > 0 else test

    result: list[FoldWindow] = []
    for fold_id in range(folds):
        train_end = minimum + fold_id * step
        validation_start = train_end + embargo
        validation_end = validation_start + validation
        test_start = validation_end
        test_end = test_start + test
        if test_end > n_obs:
            break
        result.append(
            FoldWindow(
                train_positions=tuple(range(0, train_end)),
                validation_positions=tuple(range(validation_start, validation_end)),
                test_positions=tuple(range(test_start, test_end)),
                purge_positions=(),
                embargo_positions=tuple(range(train_end, validation_start)),
                month_ends=normalized_months,
                policy_identity=policy.identity,
                fold_id=fold_id,
            )
        )
    return tuple(result)


def eligible_label_positions(
    candidate_positions: Sequence[int],
    label_period_starts: Sequence[DateLike],
    label_period_ends: Sequence[DateLike],
    known_at: Sequence[DateLike],
    origin: DateLike,
    release_cutoff: DateLike,
) -> tuple[int, ...]:
    \"\"\"Return candidate labels eligible for one origin and release cutoff.

    Candidates must be explicitly supplied.  Every candidate interval must be
    valid, occur strictly after ``origin``, and be separated from the other
    candidate intervals by a positive date gap.  ``known_at`` is inclusive at
    ``release_cutoff``.  A late-known label is excluded, while malformed or
    overlapping candidate intervals are rejected.  The helper never derives a
    purge from an integer horizon.
    \"\"\"
    positions = _position_tuple(candidate_positions, "candidate", allow_empty=True)
    starts = _timestamp_sequence(label_period_starts, "label_period_starts")
    ends = _timestamp_sequence(label_period_ends, "label_period_ends")
    known = _timestamp_sequence(known_at, "known_at")
    if not len(starts) == len(ends) == len(known):
        raise TimingError("label period and known_at sequences must have equal lengths")
    if any(position >= len(starts) for position in positions):
        raise TimingError("candidate positions are outside label metadata")

    origin_timestamp = _timestamp(origin, "origin")
    cutoff_timestamp = _timestamp(release_cutoff, "release_cutoff")
    intervals: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
    for position in positions:
        start = starts[position]
        end = ends[position]
        available = known[position]
        if start > end:
            raise TimingError("label period starts must not follow period ends")
        if start <= origin_timestamp:
            raise TimingError("candidate labels must start strictly after origin")
        if available < end:
            raise TimingError("known_at must be on or after the label period end")
        intervals.append((start, end, position))

    ordered = sorted(intervals, key=lambda item: (item[0], item[1], item[2]))
    for previous, current in zip(ordered, ordered[1:]):
        if current[0] <= previous[1]:
            raise TimingError("candidate label intervals overlap or touch at a boundary")

    return tuple(
        position
        for position in positions
        if known[position] <= cutoff_timestamp
    )
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/transformations.py"] = """\
\"\"\"Release-aware monthly transformations over validated event frames.

The module keeps the economic period and availability clocks visible in every
output row.  It selects a finite event snapshot first, then joins exact
calendar-month operands.  No operation fills, interpolates, prorates, or
replaces an unavailable or nonpositive denominator.
\"\"\"
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, SupportsFloat, TypedDict, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from .temporal import DateLike, events_asof, first_disclosed, validate_events

__all__ = [
    "CPIOutputs",
    "DEFAULT_TRANSFORMATION_POLICY",
    "OutputDefinition",
    "SelectionMode",
    "TransformationError",
    "TransformationPolicy",
    "TransformationRecord",
    "TRANSFORMATION_COLUMNS",
    "cpi_outputs",
    "transform_cpi",
    "transform_monthly",
]

type SelectionMode = Literal["first_disclosed", "latest_asof"]
type OutputKind = Literal["monthly_level", "mom_fraction", "yoy_fraction"]
type LagMonths = Literal[0, 1, 12]
type TransformationKind = Literal["identity", "fractional_change"]
type MissingReason = Literal[
    "missing_denominator", "nonpositive_denominator", "nonpositive_numerator"
]


TRANSFORMATION_COLUMNS: tuple[str, ...] = (
    "selection_mode",
    "origin",
    "series",
    "output_id",
    "transformation",
    "lag_months",
    "period_start",
    "period_end",
    "known_at",
    "value",
    "version",
    "units",
    "seasonal_adjustment",
    "numerator_period_start",
    "numerator_period_end",
    "numerator_known_at",
    "numerator_version",
    "numerator_value",
    "denominator_period_start",
    "denominator_period_end",
    "denominator_known_at",
    "denominator_version",
    "denominator_value",
    "missing",
    "missing_reason",
)


class TransformationRecord(TypedDict):
    \"\"\"One auditable monthly output row.\"\"\"

    selection_mode: SelectionMode
    origin: pd.Timestamp | None
    series: str
    output_id: str
    transformation: TransformationKind
    lag_months: LagMonths
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    known_at: pd.Timestamp | None
    value: float
    version: str
    units: str
    seasonal_adjustment: str
    numerator_period_start: pd.Timestamp
    numerator_period_end: pd.Timestamp
    numerator_known_at: pd.Timestamp
    numerator_version: str
    numerator_value: float
    denominator_period_start: pd.Timestamp | None
    denominator_period_end: pd.Timestamp | None
    denominator_known_at: pd.Timestamp | None
    denominator_version: str
    denominator_value: float
    missing: bool
    missing_reason: MissingReason | None


class TransformationError(ValueError):
    \"\"\"A transformation policy or monthly event contract cannot be satisfied.\"\"\"


@dataclass(frozen=True, slots=True)
class OutputDefinition:
    \"\"\"The stable identity and lag for one monthly output.\"\"\"

    name: str
    lag_months: LagMonths
    units: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise TransformationError("Output name must be a nonempty identifier")
        if type(self.units) is not str or not self.units.strip():
            raise TransformationError("Output units must be a nonempty label")
        if self.lag_months not in (0, 1, 12):
            raise TransformationError("Output lag must be 0, 1, or 12 months")


@dataclass(frozen=True, slots=True)
class TransformationPolicy:
    \"\"\"Immutable CPI identity, metadata, and fixed monthly change horizons.\"\"\"

    series: str = "CPIAUCSL"
    monthly_level: str = "CPIAUCSL_level"
    mom_fraction: str = "CPIAUCSL_mom_fraction"
    yoy_fraction: str = "CPIAUCSL_yoy_fraction"
    native_units: str = "Index 1982-1984=100"
    seasonal_adjustment: str = "Seasonally Adjusted"
    mom_lag: Literal[1] = 1
    yoy_lag: Literal[12] = 12

    def __post_init__(self) -> None:
        for label, value in (
            ("series", self.series),
            ("monthly level output", self.monthly_level),
            ("MoM output", self.mom_fraction),
            ("YoY output", self.yoy_fraction),
            ("native units", self.native_units),
            ("seasonal adjustment", self.seasonal_adjustment),
        ):
            if type(value) is not str or not value.strip():
                raise TransformationError(f"{label} must be a nonempty label")
        if len({self.monthly_level, self.mom_fraction, self.yoy_fraction}) != 3:
            raise TransformationError("Monthly outputs must have distinct identities")
        if self.mom_lag != 1 or self.yoy_lag != 12:
            raise TransformationError("CPI MoM and YoY lags are fixed at 1 and 12 months")

    @property
    def source_series(self) -> str:
        \"\"\"Config-compatible spelling for the source identifier.\"\"\"
        return self.series

    @property
    def units(self) -> str:
        \"\"\"The source level's native units.\"\"\"
        return self.native_units

    @property
    def outputs(self) -> tuple[OutputDefinition, OutputDefinition, OutputDefinition]:
        \"\"\"Return the three output definitions in level/MoM/YoY order.\"\"\"
        return (
            OutputDefinition(self.monthly_level, 0, self.native_units),
            OutputDefinition(self.mom_fraction, self.mom_lag, "fraction"),
            OutputDefinition(self.yoy_fraction, self.yoy_lag, "fraction"),
        )


DEFAULT_TRANSFORMATION_POLICY = TransformationPolicy()


@dataclass(frozen=True, slots=True)
class CPIOutputs:
    \"\"\"The three separately identified monthly CPI result frames.\"\"\"

    monthly_level: pd.DataFrame
    mom_fraction: pd.DataFrame
    yoy_fraction: pd.DataFrame

    @property
    def level(self) -> pd.DataFrame:
        \"\"\"Short alias for the monthly level frame.\"\"\"
        return self.monthly_level

    def __getitem__(self, key: OutputKind) -> pd.DataFrame:
        if key == "monthly_level":
            return self.monthly_level
        if key == "mom_fraction":
            return self.mom_fraction
        if key == "yoy_fraction":
            return self.yoy_fraction
        raise KeyError(key)


@dataclass(frozen=True, slots=True)
class _MonthlyEvent:
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    known_at: pd.Timestamp
    value: float
    version: str


def _timestamp(value: object, label: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(cast(DateLike, value))
    except (TypeError, ValueError) as error:
        raise TransformationError(f"Invalid {label}") from error
    if pd.isna(result):
        raise TransformationError(f"Invalid {label}")
    if result.tzinfo is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


def _real_value(value: object) -> float:
    if isinstance(value, complex) or np.iscomplexobj(cast(ArrayLike, value)):
        raise TransformationError("Monthly transformations require real numeric values")
    try:
        result = float(cast(SupportsFloat, value))
    except (TypeError, ValueError, OverflowError) as error:
        raise TransformationError("Monthly transformations require real numeric values") from error
    if not np.isfinite(result):
        raise TransformationError("Monthly transformations require finite numeric values")
    return result


def _monthly_events(selected: pd.DataFrame, series: str) -> dict[tuple[pd.Timestamp, pd.Timestamp], _MonthlyEvent]:
    source = selected.loc[selected["series"] == series]
    result: dict[tuple[pd.Timestamp, pd.Timestamp], _MonthlyEvent] = {}
    months: set[tuple[int, int]] = set()
    for row in source.itertuples(index=False):
        period_start = _timestamp(getattr(row, "period_start"), "period start")
        period_end = _timestamp(getattr(row, "period_end"), "period end")
        expected_start = period_start.to_period("M").start_time
        expected_end = period_start.to_period("M").end_time.normalize()
        if period_start != expected_start or period_end != expected_end:
            raise TransformationError("Monthly events must use exact calendar-month intervals")
        month = (period_start.year, period_start.month)
        if month in months:
            raise TransformationError("Multiple event intervals match one calendar month")
        months.add(month)
        key = (period_start, period_end)
        if key in result:
            raise TransformationError("Duplicate monthly event identity")
        result[key] = _MonthlyEvent(
            period_start=period_start,
            period_end=period_end,
            known_at=_timestamp(getattr(row, "known_at"), "event availability"),
            value=_real_value(getattr(row, "value")),
            version=str(getattr(row, "version")),
        )
    return result


def _origin(value: DateLike) -> pd.Timestamp:
    return _timestamp(value, "latest-as-of origin")


def _select_events(
    events: pd.DataFrame,
    policy: TransformationPolicy,
    selection: SelectionMode,
    origin: DateLike | None,
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    validated = validate_events(events)
    if selection == "first_disclosed":
        selected = first_disclosed(validated)
        selected_origin: pd.Timestamp | None = None
    elif selection == "latest_asof":
        if origin is None:
            raise TransformationError("latest_asof selection requires an explicit origin")
        selected_origin = _origin(origin)
        selected = events_asof(validated, selected_origin)
    else:
        raise TransformationError(f"Unknown selection mode: {selection}")
    source = selected.loc[selected["series"] == policy.series].copy(deep=True)
    return source, selected_origin


def _denominator_key(numerator: _MonthlyEvent, lag: LagMonths) -> tuple[pd.Timestamp, pd.Timestamp]:
    period = numerator.period_start.to_period("M") - lag
    return period.start_time, period.end_time.normalize()


def _record(
    policy: TransformationPolicy,
    definition: OutputDefinition,
    output_kind: OutputKind,
    selection: SelectionMode,
    origin: pd.Timestamp | None,
    numerator: _MonthlyEvent,
    denominator: _MonthlyEvent | None,
    value: float,
    missing_reason: MissingReason | None,
    denominator_key: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> TransformationRecord:
    if denominator is None:
        denominator_start = denominator_key[0] if denominator_key is not None else None
        denominator_end = denominator_key[1] if denominator_key is not None else None
        denominator_known_at = None
        denominator_version = ""
        denominator_value = np.nan
        derived_known_at = None
        version = ""
    else:
        denominator_start = denominator.period_start
        denominator_end = denominator.period_end
        denominator_known_at = denominator.known_at
        denominator_version = denominator.version
        denominator_value = denominator.value
        derived_known_at = max(numerator.known_at, denominator.known_at)
        version = f"{numerator.version}|{denominator.version}"
    return {
        "selection_mode": selection,
        "origin": origin,
        "series": policy.series,
        "output_id": definition.name,
        "transformation": "identity" if definition.lag_months == 0 else "fractional_change",
        "lag_months": definition.lag_months,
        "period_start": numerator.period_start,
        "period_end": numerator.period_end,
        "known_at": numerator.known_at if definition.lag_months == 0 else derived_known_at,
        "value": value,
        "version": numerator.version if definition.lag_months == 0 else version,
        "units": definition.units,
        "seasonal_adjustment": policy.seasonal_adjustment,
        "numerator_period_start": numerator.period_start,
        "numerator_period_end": numerator.period_end,
        "numerator_known_at": numerator.known_at,
        "numerator_version": numerator.version,
        "numerator_value": numerator.value,
        "denominator_period_start": denominator_start,
        "denominator_period_end": denominator_end,
        "denominator_known_at": denominator_known_at,
        "denominator_version": denominator_version,
        "denominator_value": denominator_value,
        "missing": missing_reason is not None,
        "missing_reason": missing_reason,
    }


def _build_output(
    selected: pd.DataFrame,
    policy: TransformationPolicy,
    definition: OutputDefinition,
    output_kind: OutputKind,
    selection: SelectionMode,
    origin: pd.Timestamp | None,
) -> pd.DataFrame:
    monthly = _monthly_events(selected, policy.series)
    rows: list[TransformationRecord] = []
    for numerator in sorted(monthly.values(), key=lambda item: (item.period_end, item.period_start)):
        if definition.lag_months == 0:
            rows.append(_record(policy, definition, output_kind, selection, origin,
                                numerator, None, numerator.value, None, None))
            continue
        denominator_key = _denominator_key(numerator, definition.lag_months)
        denominator = monthly.get(denominator_key)
        if denominator is None:
            rows.append(_record(policy, definition, output_kind, selection, origin,
                                numerator, None, np.nan, "missing_denominator", denominator_key))
            continue
        if denominator.value <= 0:
            rows.append(_record(policy, definition, output_kind, selection, origin,
                                numerator, denominator, np.nan, "nonpositive_denominator", denominator_key))
            continue
        if numerator.value <= 0:
            rows.append(_record(policy, definition, output_kind, selection, origin,
                                numerator, denominator, np.nan, "nonpositive_numerator", denominator_key))
            continue
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            changed = numerator.value / denominator.value - 1.0
        if not np.isfinite(changed):
            raise TransformationError("Fractional change produced a nonfinite value")
        rows.append(_record(policy, definition, output_kind, selection, origin,
                            numerator, denominator, float(changed), None, denominator_key))
    result = pd.DataFrame.from_records(rows, columns=list(TRANSFORMATION_COLUMNS))
    result.attrs["transformation_policy"] = policy
    result.attrs["selection_mode"] = selection
    if origin is not None:
        result.attrs["origin"] = origin
    return result


def transform_monthly(
    events: pd.DataFrame,
    policy: TransformationPolicy = DEFAULT_TRANSFORMATION_POLICY,
    *,
    output: OutputKind = "monthly_level",
    selection: SelectionMode = "first_disclosed",
    origin: DateLike | None = None,
) -> pd.DataFrame:
    \"\"\"Return one selected monthly CPI output with explicit operand metadata.

    ``first_disclosed`` selects the fixed earliest-disclosure truth.  The
    ``latest_asof`` mode requires ``origin`` and delegates version/tombstone
    selection to :func:`abacus_core.temporal.events_asof`.
    \"\"\"
    selected, selected_origin = _select_events(events, policy, selection, origin)
    definitions: Mapping[OutputKind, OutputDefinition] = {
        "monthly_level": policy.outputs[0],
        "mom_fraction": policy.outputs[1],
        "yoy_fraction": policy.outputs[2],
    }
    if output not in definitions:
        raise TransformationError(f"Unknown monthly output: {output}")
    return _build_output(selected, policy, definitions[output], output,
                         selection, selected_origin)


def cpi_outputs(
    events: pd.DataFrame,
    policy: TransformationPolicy = DEFAULT_TRANSFORMATION_POLICY,
    *,
    selection: SelectionMode = "first_disclosed",
    origin: DateLike | None = None,
) -> CPIOutputs:
    \"\"\"Return monthly level, MoM, and YoY frames from one selected snapshot.\"\"\"
    selected, selected_origin = _select_events(events, policy, selection, origin)
    level, mom, yoy = policy.outputs
    return CPIOutputs(
        monthly_level=_build_output(selected, policy, level, "monthly_level",
                                    selection, selected_origin),
        mom_fraction=_build_output(selected, policy, mom, "mom_fraction",
                                    selection, selected_origin),
        yoy_fraction=_build_output(selected, policy, yoy, "yoy_fraction",
                                    selection, selected_origin),
    )


def transform_cpi(
    events: pd.DataFrame,
    policy: TransformationPolicy = DEFAULT_TRANSFORMATION_POLICY,
    *,
    selection: SelectionMode = "first_disclosed",
    origin: DateLike | None = None,
) -> CPIOutputs:
    \"\"\"Named alias for :func:`cpi_outputs` used by callers describing a transform.\"\"\"
    return cpi_outputs(events, policy, selection=selection, origin=origin)
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/transport.py"] = """\
\"\"\"Injectable HTTP, credential and UTC-clock seams with a lazy Requests adapter.

The adapter performs one request. Retry/paging policy and provider decoding
belong to the ALFRED client. Importing this module reads no keys or environment.
\"\"\"

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from abacus_core.types import checked_timeout

__all__ = [
    "QueryParams", "HTTPResponse", "HTTPTransport", "KeyProvider", "UTCClock",
    "ResponseData", "TransportError", "RequestsTransport",
]

type QueryParams = Mapping[str, str | int]


class HTTPResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def content(self) -> bytes: ...


class HTTPTransport(Protocol):
    def get(self, url: str, *, params: QueryParams, timeout: float) -> HTTPResponse: ...


class KeyProvider(Protocol):
    def __call__(self) -> str: ...


class UTCClock(Protocol):
    \"\"\"Return an aware UTC retrieval instant, never an inferred release time.\"\"\"

    def __call__(self) -> datetime: ...


@dataclass(frozen=True, slots=True)
class ResponseData:
    \"\"\"Detached provider body bytes/status, without authenticated URL state.

    These are the entity bytes returned by Requests after HTTP content decoding;
    no text re-encoding occurs. Call decode_json(content) explicitly for strict
    UTF-8/JSON parsing. HTTP headers and compressed on-the-wire bytes are not kept.
    \"\"\"

    status_code: int
    content: bytes

    def __post_init__(self) -> None:
        if type(self.status_code) is not int or not 100 <= self.status_code <= 599:
            raise ValueError("HTTP response status must be an integer from 100 to 599.")
        if type(self.content) is not bytes:
            raise ValueError("HTTP response content must be bytes.")


class TransportError(RuntimeError):
    \"\"\"Sanitized transport failure; no original request/exception is retained.\"\"\"

    def __init__(self, *, retryable: bool) -> None:
        self.retryable = retryable
        super().__init__("HTTP transport failed.")


class RequestsTransport:
    \"\"\"Use Requests only on get(); inject any HTTPTransport for offline callers.\"\"\"

    def get(self, url: str, *, params: QueryParams, timeout: float) -> HTTPResponse:
        timeout = checked_timeout(timeout)
        try:
            import requests
        except ModuleNotFoundError as error:
            if error.name != "requests":
                raise
        else:
            try:
                response = requests.get(url, params=params, timeout=timeout)
                return ResponseData(response.status_code, response.content)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                retryable = True
            except Exception:
                # Unknown SDK failures can include authenticated URLs too. This
                # boundary translates the failure; it never returns fallback data.
                retryable = False
            raise TransportError(retryable=retryable) from None
        raise ImportError("RequestsTransport requires Requests; install 'requests==2.32.5'.")
\
"""


# In[ ]:


_ABACUS_FILES["src/abacus_core/types.py"] = """\
\"\"\"Stdlib wire types and bounded acquisition options; no provider I/O.

JSON narrowing copies containers and accepts only exact built-in JSON types.
Provider numeric-string parsing and event/config semantics belong to their
respective canonical helpers, not this module.
\"\"\"

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Literal, NewType, NoReturn, TypeGuard

__all__ = [
    "JSONValue", "Cadence", "SelectionPurpose", "AvailabilityConvention", "SeriesId",
    "JSONValueError", "as_json_value", "decode_json", "as_series_id", "canonical_date",
    "checked_timeout", "checked_retries", "checked_page_limit", "FetchOptions",
]

type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
type Cadence = Literal["M", "D", "W", "Q"]
type SelectionPurpose = Literal["model_v1", "cadence_probes"]
type AvailabilityConvention = Literal["alfred_realtime_start_next_day_utc"]
SeriesId = NewType("SeriesId", str)


class JSONValueError(ValueError):
    \"\"\"A fixed diagnostic that never retains invalid JSON or field names.\"\"\"

    def __init__(self) -> None:
        super().__init__("Expected finite JSON data with unique string keys (maximum depth 64).")


def _object_list(value: object) -> TypeGuard[list[object]]:
    return type(value) is list


def _object_dict(value: object) -> TypeGuard[dict[object, object]]:
    return type(value) is dict


def _json_value(value: object, ancestors: set[int], depth: int) -> JSONValue:
    if depth > 64:
        raise JSONValueError() from None
    if value is None:
        return None
    if type(value) in (str, bool, int) and isinstance(value, (str, bool, int)):
        return value
    if type(value) is float and isinstance(value, float) and math.isfinite(value):
        return value
    if id(value) in ancestors:
        raise JSONValueError() from None
    if _object_list(value):
        return [_json_value(item, ancestors | {id(value)}, depth + 1) for item in value]
    if _object_dict(value):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if type(key) is not str or not isinstance(key, str):
                raise JSONValueError() from None
            result[key] = _json_value(item, ancestors | {id(value)}, depth + 1)
        return result
    raise JSONValueError() from None


def as_json_value(value: object) -> JSONValue:
    \"\"\"Validate and detach finite JSON, rejecting cycles and excessive nesting.\"\"\"
    return _json_value(value, set(), 0)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise JSONValueError() from None
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise JSONValueError() from None


def decode_json(data: str | bytes) -> JSONValue:
    \"\"\"Decode text/UTF-8 bytes without duplicate keys, nonfinite values or coercion.

    Failures are raised outside the parser's exception handler so its exception
    (which retains the source document) is not exposed through exception context.
    \"\"\"
    if type(data) not in (str, bytes):
        raise JSONValueError() from None
    try:
        text = data.decode("utf-8", errors="strict") if isinstance(data, bytes) else data
        decoded: object = json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
        return as_json_value(decoded)
    except (ValueError, RecursionError):
        pass
    raise JSONValueError() from None


def as_series_id(value: object) -> SeriesId:
    \"\"\"Check an ALFRED provider identifier without stripping or stringifying it.\"\"\"
    if type(value) is not str or not isinstance(value, str):
        raise ValueError("Expected a provider series identifier string.")
    if re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", value) is None:
        raise ValueError("Expected a provider series identifier string.")
    return SeriesId(value)


def canonical_date(value: object) -> str:
    \"\"\"Preserve exact YYYY-MM-DD text, including open bounds like 9999-12-31.\"\"\"
    if type(value) is str and isinstance(value, str) and len(value) == 10:
        try:
            if date.fromisoformat(value).isoformat() == value:
                return value
        except ValueError:
            pass
    raise ValueError("Expected a canonical calendar date (YYYY-MM-DD).")


def checked_timeout(value: object) -> float:
    \"\"\"Accept exact int/float seconds only, within the existing adapter's bounds.\"\"\"
    if type(value) in (int, float) and isinstance(value, (int, float)) and 0 < value <= 120:
        return float(value)
    raise ValueError("Timeout must be finite and greater than 0 and at most 120 seconds.")


def checked_retries(value: object) -> int:
    if type(value) is int and isinstance(value, int) and 0 <= value <= 5:
        return value
    raise ValueError("Retries must be an integer from 0 to 5.")


def checked_page_limit(value: object) -> int:
    if type(value) is int and isinstance(value, int) and 1 <= value <= 100000:
        return value
    raise ValueError("Page limit must be an integer from 1 to 100000.")


@dataclass(frozen=True, slots=True)
class FetchOptions:
    \"\"\"Immutable operational bounds; does not select series or authorize a fit.\"\"\"

    timeout: float = 30.0
    retries: int = 2
    page_limit: int = 100000

    def __post_init__(self) -> None:
        object.__setattr__(self, "timeout", checked_timeout(self.timeout))
        checked_retries(self.retries)
        checked_page_limit(self.page_limit)
\
"""


# In[ ]:


_ABACUS_MANIFEST = {
  "execution_sha256": "aca9a26b494ea70be269ff76a9d7af4d4210226e6f37a1cac8c7373f99b1c7e8",
  "files": [
    {
      "kind": "resource",
      "path": "config/alfred_series.json",
      "sha256": "fba3b57245545917162f07ed1090f262cc7cf39121c8cf2c650ac207a3d82663",
      "size": 71603
    },
    {
      "kind": "resource",
      "path": "config/macro_data_contract.json",
      "sha256": "dba329048d462ac2ceffd6129ce3be0ad2fbc17033bdffd14974f3869daaabc7",
      "size": 5626
    },
    {
      "kind": "source",
      "path": "notebook/abacus_alfred.py",
      "sha256": "c3ab6a6eb2e8c96f919855141e17f5fe4511bd4e062d19bdf516b70c96997198",
      "size": 6178
    },
    {
      "kind": "source",
      "path": "notebook/abacus_alignment.py",
      "sha256": "041f8af20842f6d76d28094e84f8558d3326949c2508f9f400d05da5b27f591f",
      "size": 389
    },
    {
      "kind": "source",
      "path": "notebook/abacus_diagnostics.py",
      "sha256": "01a1ec616c657f0955c51ebec2d3e5af3d577d3187d12d8802c4c63f06420efb",
      "size": 317
    },
    {
      "kind": "source",
      "path": "notebook/abacus_provenance.py",
      "sha256": "c05d76bcf57fbf5b9e196652c5b5d411f0325ebdb4969f23815c60eaee183052",
      "size": 291
    },
    {
      "kind": "source",
      "path": "notebook/abacus_scaling.py",
      "sha256": "f7c87f1f462137daeeeee1b1cdb0177ab8d69aef0ed0f87c6ce5d96b9bb7da2d",
      "size": 676
    },
    {
      "kind": "source",
      "path": "notebook/abacus_series.py",
      "sha256": "308e44ed75d3660c2199fcbd5acd03c0e661e0158f7ef34a472c29602653bc09",
      "size": 2058
    },
    {
      "kind": "source",
      "path": "notebook/abacus_temporal.py",
      "sha256": "9cba0cdaeaa1f03a11f24dfe386d2abe92601b7143137db62b16c1ef80104a43",
      "size": 1450
    },
    {
      "kind": "source",
      "path": "notebook/abacus_timing.py",
      "sha256": "95c66bdf34cf662162d329192fa8e175c3587d64822f724028d1fc06374db429",
      "size": 698
    },
    {
      "kind": "source",
      "path": "notebook/abacus_transformations.py",
      "sha256": "56c88bd3259e677271071f30755327b32310bd1f3a220031f3df18a7e4bf86d0",
      "size": 904
    },
    {
      "kind": "source",
      "path": "pyproject.toml",
      "sha256": "8c291e37c60eb02a17c932394b2a7ded07045ee1820fe5bdf43be859330b184c",
      "size": 861
    },
    {
      "kind": "source",
      "path": "requirements-ci.txt",
      "sha256": "cb4f4776673f0c371dc43b1bdc265b11ea456e727d6cb72683656cb36f21ec46",
      "size": 469
    },
    {
      "kind": "source",
      "path": "requirements-typing.in",
      "sha256": "31709746a3855a7df12609d8933a5ce83dbe2ae5910e32341ca880f15e074744",
      "size": 1876
    },
    {
      "kind": "source",
      "path": "requirements-typing.lock",
      "sha256": "4275d7f0ba802ac79a7925454af82343da508add4dde89332a11ca6eb6755f77",
      "size": 1482
    },
    {
      "kind": "resource",
      "path": "resources/evidence/combined.excerpt.md",
      "sha256": "0868aedb4d5d3466ba79bdf802a56db2dbd20cc60a98b711c467c0fa45f6ee21",
      "size": 30732
    },
    {
      "kind": "resource",
      "path": "resources/evidence/companion.excerpt.md",
      "sha256": "6c09db917cea84bbff45f771de2136d1155ac73736bcd7f469c10831310e88ff",
      "size": 7824
    },
    {
      "kind": "resource",
      "path": "resources/evidence/snapshot.json",
      "sha256": "92960fd06786aa9be0878c9f0198fbad780331bd30f8fc4036a8be43a52d5e50",
      "size": 63416
    },
    {
      "kind": "source",
      "path": "src/abacus_core/__init__.py",
      "sha256": "d81fb0a5e01165f507ec7e008952a1df5d50ffee68a52bf7dc38445ddf26fad7",
      "size": 70
    },
    {
      "kind": "source",
      "path": "src/abacus_core/alfred.py",
      "sha256": "b30874610e734dff6be4401e82fde3c555b695c143bddf487cd9279074227245",
      "size": 75726
    },
    {
      "kind": "source",
      "path": "src/abacus_core/alfred_types.py",
      "sha256": "9ec8cc15a6f5d2ac55649fe0b38a21c7ef7b1edc8aa6f6bf62e4d86ba4309475",
      "size": 8163
    },
    {
      "kind": "source",
      "path": "src/abacus_core/alignment.py",
      "sha256": "eeb2b3382e52d48f783bde3827fb0ae683fbad71b4ae227affd1fb4f00324ea6",
      "size": 12389
    },
    {
      "kind": "source",
      "path": "src/abacus_core/cache.py",
      "sha256": "c3c2b9740494085112e1979402438ba1b47cfbbbd94537aa6766a24fb3227779",
      "size": 35344
    },
    {
      "kind": "source",
      "path": "src/abacus_core/cache_writer.py",
      "sha256": "8d76d13ad226a72a582a5aa628436ad7d989fcac178f2292f15b86770e8b23db",
      "size": 33560
    },
    {
      "kind": "source",
      "path": "src/abacus_core/contracts.py",
      "sha256": "2368e8fe8ab8666b7feaa0d910429588d99fea9c1e3a676979ebd1ab1118e883",
      "size": 27673
    },
    {
      "kind": "source",
      "path": "src/abacus_core/delivery.py",
      "sha256": "b4491462840b95be11bc8e226185ec274bfb10d4c09b44f03f3f3b22e8d709a6",
      "size": 41481
    },
    {
      "kind": "source",
      "path": "src/abacus_core/diagnostics.py",
      "sha256": "76969b262b7be0267cd5ff7775d5c39b45d2a57d147a1d3a4d3f2d16ec3416b5",
      "size": 15602
    },
    {
      "kind": "source",
      "path": "src/abacus_core/provenance.py",
      "sha256": "b07b12dea4de85f48c4b3d0da9d776a0798b05906175b4f271e98516dcd4e018",
      "size": 24892
    },
    {
      "kind": "source",
      "path": "src/abacus_core/py.typed",
      "sha256": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
      "size": 1
    },
    {
      "kind": "source",
      "path": "src/abacus_core/scaling.py",
      "sha256": "a91f093855fe8f996466cec1406b68130088bf692ebb56b6c575e2bbc852ece7",
      "size": 24359
    },
    {
      "kind": "source",
      "path": "src/abacus_core/series.py",
      "sha256": "6f6607180060b78dcc5c6e2c67acdbb6e037f635675d602098fdf485ad9d85fd",
      "size": 29925
    },
    {
      "kind": "source",
      "path": "src/abacus_core/temporal.py",
      "sha256": "81805faf334956dba6aa13bc12082215b97b6aa761845c1749dd237d19797a55",
      "size": 42887
    },
    {
      "kind": "source",
      "path": "src/abacus_core/timing.py",
      "sha256": "35a67e04ae49756bbed47164aabe1d1d5db71b100f58fdf1caedf4a7ad467e86",
      "size": 24209
    },
    {
      "kind": "source",
      "path": "src/abacus_core/transformations.py",
      "sha256": "2282d06f3e752d0de5b3869fca8df363c887855d5da00c6c48834f6ddce60dc1",
      "size": 16959
    },
    {
      "kind": "source",
      "path": "src/abacus_core/transport.py",
      "sha256": "2d0d389e3a1d9e55e0062bdee13b5a3d5b38c121b4934d6b979a7aa49aacad07",
      "size": 3216
    },
    {
      "kind": "source",
      "path": "src/abacus_core/types.py",
      "sha256": "3aec434ee51466b83d7005b523c7bcdd3ea1213fc0e364ad5197d2af0a84950f",
      "size": 5709
    }
  ],
  "format": "abacus-readable-delivery-v1",
  "resource_sha256": "211973cdd6b9587fe3789bff1272042a939d951c5cc53da985765d6ca48abfef",
  "source_sha256": "70539137c87869a6ca2c6ece33f5affee0d6024240bfe53342df6a7c36aa55af"
}


# In[ ]:


# Readable delivery bootstrap. Keep the private helper and session across reruns.
import ast as _abacus_ast
import hashlib as _abacus_hashlib
import json as _abacus_json
import os as _abacus_os
import stat as _abacus_stat
import sys as _abacus_sys
from pathlib import Path as _AbacusPath
from types import ModuleType as _AbacusModule

_abacus_helper_bytes = _ABACUS_FILES["src/abacus_core/delivery.py"].encode("utf-8")
_abacus_helper_digest = _abacus_hashlib.sha256(_abacus_helper_bytes).hexdigest()
_abacus_helper_entries = [item for item in _ABACUS_MANIFEST["files"]
                          if item["path"] == "src/abacus_core/delivery.py"]
if len(_abacus_helper_entries) != 1 or _abacus_helper_digest != _abacus_helper_entries[0]["sha256"]:
    raise RuntimeError("Abacus delivery: IDENTITY_MISMATCH")
if "_ABACUS_BOOTSTRAP" in globals():
    if (globals().get("_ABACUS_BOOTSTRAP_SHA256") != _abacus_helper_digest
            or "_ABACUS_SESSION" not in globals()):
        raise RuntimeError("Abacus delivery: RESTART_REQUIRED")
    if _ABACUS_SESSION.record is not None:
        # Use the retained parser/check before replacing any helper definitions.
        _ABACUS_SESSION.verify_current(_abacus_read(ABACUS_NOTEBOOK_PATH))
elif "_ABACUS_SESSION" in globals():
    raise RuntimeError("Abacus delivery: RESTART_REQUIRED")
else:
    _ABACUS_BOOTSTRAP = _AbacusModule("_abacus_delivery_bootstrap")
    exec(compile(_abacus_helper_bytes, "<abacus-delivery-bootstrap>", "exec", dont_inherit=True),
         _ABACUS_BOOTSTRAP.__dict__)
    _ABACUS_BOOTSTRAP_SHA256 = _abacus_helper_digest
    _ABACUS_SESSION = _ABACUS_BOOTSTRAP.DeliverySession()


def abacus_validate_order(notebook_bytes):
    """Check executable placement, which the shared data parser does not bind."""
    doc = _abacus_json.loads(notebook_bytes)
    cells = [cell for cell in doc["cells"] if cell["cell_type"] == "code"]
    api = _ABACUS_BOOTSTRAP
    expected = ["abacus-file-table-v1", *(api.file_cell_id(path) for path in api.INVENTORY),
                api.MANIFEST_TAG, "abacus-bootstrap-v1", "abacus-start-v1"]
    if ([cell["id"] for cell in cells[:len(expected)]] != expected
            or "".join(cells[0]["source"]) != "_ABACUS_FILES = {}\n"):
        raise RuntimeError("Abacus delivery: BOOTSTRAP_ORDER")


def _abacus_read(notebook_path, *, raw=None):
    notebook_path = _abacus_absolute(notebook_path)
    raw = _abacus_bounded_read(notebook_path) if raw is None else raw
    delivery = _ABACUS_BOOTSTRAP.parse_notebook(raw)
    abacus_validate_order(raw)
    if delivery.file_table() != {name: text.encode("utf-8") for name, text in _ABACUS_FILES.items()}:
        raise RuntimeError("Abacus delivery: IDENTITY_MISMATCH")
    manifest = _abacus_ast.literal_eval(_abacus_ast.parse(
        _ABACUS_BOOTSTRAP.render_manifest(delivery.manifest)).body[0].value)
    if manifest != _ABACUS_MANIFEST:
        raise RuntimeError("Abacus delivery: IDENTITY_MISMATCH")
    return delivery


def _abacus_absolute(path):
    if path is None:
        raise ValueError("Set explicit notebook, code, data and output roots before starting")
    value = _AbacusPath(path)
    if not value.is_absolute() or value.resolve() != value:
        raise ValueError("Use absolute resolved paths without symlinks")
    return value


def _abacus_bounded_read(path, limit=8 * 1024 * 1024):
    """Bound allocation and reject special files, symlinks and changing inputs."""
    path = _abacus_absolute(path)
    descriptor = _abacus_os.open(path, _abacus_os.O_RDONLY | _abacus_os.O_NOFOLLOW | _abacus_os.O_NONBLOCK)
    with _abacus_os.fdopen(descriptor, "rb") as stream:
        before = _abacus_os.fstat(stream.fileno())
        if not _abacus_stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RuntimeError("Abacus delivery: INVALID_PATH")
        if before.st_size > limit:
            raise RuntimeError("Abacus delivery: LIMIT_EXCEEDED")
        data = stream.read(limit + 1)
        after = _abacus_os.fstat(stream.fileno())
    if len(data) > limit:
        raise RuntimeError("Abacus delivery: LIMIT_EXCEEDED")
    current = path.stat(follow_symlinks=False)
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, field) != getattr(after, field) or
           getattr(before, field) != getattr(current, field) for field in fields):
        raise RuntimeError("Abacus delivery: CONCURRENT_CHANGE")
    return data


def _abacus_identity(delivery, root=None):
    manifest = delivery.manifest
    result = {"source_sha256": manifest.source_sha256, "resource_sha256": manifest.resource_sha256,
              "execution_sha256": manifest.execution_sha256, "build_id": manifest.build_id}
    if root is not None:
        result["root"] = str(root)
    return result


def abacus_materialize(root, *, notebook_path):
    """Stdlib recovery only; reuse requires exact immutable inventory and bytes."""
    delivery = _abacus_read(notebook_path)
    if _ABACUS_SESSION.record is not None:
        _ABACUS_SESSION.verify_current(delivery)
    root = _ABACUS_BOOTSTRAP.materialize(delivery, _abacus_absolute(root))
    return _abacus_identity(delivery, root)


def _abacus_import(notebook_path, code_root):
    global ABACUS_NOTEBOOK_PATH, ABACUS_CODE_ROOT, ABACUS_RESOURCE_ROOT, _ABACUS_LOAD_RECORD
    notebook_path, code_root = _abacus_absolute(notebook_path), _abacus_absolute(code_root)
    delivery = _abacus_read(notebook_path)
    if _ABACUS_SESSION.record is not None:
        _ABACUS_SESSION.verify_current(delivery)
    _ABACUS_BOOTSTRAP.materialize(delivery, code_root)
    modules = tuple(
        path[4:-3].replace("/", ".").removesuffix(".__init__")
        if path.startswith("src/") else _AbacusPath(path).stem
        for path in _ABACUS_BOOTSTRAP.SOURCE_PATHS if path.endswith(".py"))
    record = _ABACUS_SESSION.import_verified(delivery, code_root, modules=modules)
    if "_ABACUS_LOAD_RECORD" in globals() and _ABACUS_LOAD_RECORD is not record:
        raise RuntimeError("Abacus delivery: RESTART_REQUIRED")
    ABACUS_NOTEBOOK_PATH, ABACUS_CODE_ROOT = notebook_path, code_root
    ABACUS_RESOURCE_ROOT, _ABACUS_LOAD_RECORD = code_root, record
    return delivery


def abacus_start(*, notebook_path, code_root, data_root, output_root):
    """Bind explicit roots and real module origins before scientific definitions."""
    global ABACUS_DATA_ROOT, ABACUS_OUTPUT_ROOT
    code, data, output = map(_abacus_absolute, (code_root, data_root, output_root))
    if (code == data or code == output or data == output
            or data.is_relative_to(code) or output.is_relative_to(code)
            or code.is_relative_to(data) or code.is_relative_to(output)
            or data.is_relative_to(output) or output.is_relative_to(data)):
        raise ValueError("Code/resources, data and output roots must be separate")
    delivery = _abacus_import(notebook_path, code)
    ABACUS_DATA_ROOT, ABACUS_OUTPUT_ROOT = data, output
    return _abacus_identity(delivery, code)


def abacus_guard():
    """Call at cell-definition and runner-child fit boundaries; never refresh."""
    record = _ABACUS_SESSION.verify_current(_abacus_read(ABACUS_NOTEBOOK_PATH))
    if record is not _ABACUS_LOAD_RECORD:
        raise RuntimeError("Abacus delivery: RESTART_REQUIRED")
    for name, value in globals().get("_ABACUS_IMPORT_BINDINGS", ()):
        if globals().get(name) is not value:
            raise RuntimeError("Abacus delivery: RESTART_REQUIRED")
    return record


def abacus_self_test(root, *, notebook_path):
    """Small data-only check; this is not the model suite or CSV quality gate."""
    delivery = _abacus_import(notebook_path, root)
    registry, contract = abacus_load_config()
    from abacus_core.alfred import normalize_alfred_observations
    from abacus_core.temporal import events_asof
    events = normalize_alfred_observations(
        "CPIAUCSL", [dict(date="2020-01-01", realtime_start="2020-02-10",
                         realtime_end="9999-12-31", value="100")],
        native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")
    if (len(events) != 1 or not events_asof(events, "2020-02-10").empty
            or events_asof(events, "2020-02-11").value.tolist() != [100.0]):
        raise RuntimeError("Abacus delivery: SELF_TEST_FAILED")
    abacus_guard()
    return dict(_abacus_identity(delivery, root), self_test="passed", data_only=True,
                registry_count=len(registry["series"]), model_v1=contract["selection"]["model_v1"])


def abacus_evidence_documents(resource_root=None):
    """Verify delivered commitments; undistributed original hashes are not rechecked."""
    abacus_guard()
    root = ABACUS_RESOURCE_ROOT if resource_root is None else _abacus_absolute(resource_root)
    if root != ABACUS_RESOURCE_ROOT:
        raise ValueError("Use the verified explicit resource root")
    snapshot = _abacus_json.loads((root / "resources/evidence/snapshot.json").read_bytes())
    if (snapshot["schema"] != "abacus-evidence-snapshot-v1"
            or snapshot["kind"] != "labeled_excerpts_not_full_documents"):
        raise RuntimeError("Abacus delivery: EVIDENCE_MISMATCH")
    documents = snapshot["documents"]
    if [doc["name"] for doc in documents] != ["combined", "companion"]:
        raise RuntimeError("Abacus delivery: EVIDENCE_MISMATCH")
    commitments = snapshot["config_files"] + [doc["excerpt"] for doc in documents]
    if [item["path"] for item in commitments] != [
            "config/alfred_series.json", "config/macro_data_contract.json",
            "resources/evidence/combined.excerpt.md", "resources/evidence/companion.excerpt.md"]:
        raise RuntimeError("Abacus delivery: EVIDENCE_MISMATCH")
    for item in commitments:
        data = (root / item["path"]).read_bytes()
        if len(data) != item["byte_length"] or _abacus_hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise RuntimeError("Abacus delivery: EVIDENCE_MISMATCH")
    return {doc["name"]: (root / doc["excerpt"]["path"]).read_text(encoding="utf-8") for doc in documents}


def abacus_load_config(resource_root=None):
    """Use the central validator with verified excerpts, without resource discovery."""
    from abacus_core.series import load_series_config, canonical_config_digest
    root = ABACUS_RESOURCE_ROOT if resource_root is None else _abacus_absolute(resource_root)
    documents = abacus_evidence_documents(root)
    registry, contract = load_series_config(root, evidence_documents=documents)
    snapshot = _abacus_json.loads((root / "resources/evidence/snapshot.json").read_bytes())
    if canonical_config_digest(registry, contract) != snapshot["canonical_config_sha256"]:
        raise RuntimeError("Abacus delivery: EVIDENCE_MISMATCH")
    return registry, contract


def abacus_export_bytes(notebook_bytes):
    """Pinned genuine PythonExporter, stock templates, no configuration execution."""
    import base64
    import importlib.metadata as metadata
    import nbformat
    from nbconvert.exporters import PythonExporter
    from traitlets.config import Config

    if metadata.version("nbconvert") != "7.17.1" or metadata.version("nbformat") != "5.10.4":
        raise RuntimeError("Abacus delivery: EXPORTER_VERSION")
    distribution = metadata.distribution("nbconvert")
    records = { _AbacusPath(distribution.locate_file(item)).resolve(): item
                for item in distribution.files or [] }
    indexes = [path for path in records if str(path).endswith(
        "/share/jupyter/nbconvert/templates/python/index.py.j2")]
    if len(indexes) != 1:
        raise RuntimeError("Abacus delivery: STOCK_TEMPLATE_REQUIRED")
    stock = indexes[0].parent.parent

    def verified_template(path):
        record = records.get(path)
        if record is None or record.hash is None or record.hash.mode != "sha256":
            raise RuntimeError("Abacus delivery: STOCK_TEMPLATE_REQUIRED")
        digest = base64.urlsafe_b64encode(_abacus_hashlib.sha256(path.read_bytes()).digest()).decode().rstrip("=")
        if digest != record.hash.value:
            raise RuntimeError("Abacus delivery: STOCK_TEMPLATE_REQUIRED")

    for directory in (stock / "python", stock / "base"):
        for path in directory.iterdir():
            if path.is_file():
                verified_template(path.resolve())
    exporter = PythonExporter(config=Config(), template_paths=[str(stock / "python"), str(stock / "base")],
                              extra_template_basedirs=[], extra_template_paths=[])
    if any(type(p).__name__ == "ExecutePreprocessor" and p.enabled for p in exporter._preprocessors):
        raise RuntimeError("Abacus delivery: EXECUTION_FORBIDDEN")
    notebook = nbformat.reads(notebook_bytes.decode("utf-8"), as_version=4)
    nbformat.validate(notebook)
    if any(cell.get("outputs") or cell.get("execution_count") is not None for cell in notebook.cells):
        raise RuntimeError("Abacus delivery: OUTPUT_FREE_REQUIRED")
    body, resources = exporter.from_notebook_node(notebook)
    if resources["output_extension"] != ".py":
        raise RuntimeError("Abacus delivery: PYTHON_EXPORT_REQUIRED")
    for template in exporter.environment.cache.values():
        path = _AbacusPath(template.filename).resolve()
        if not path.is_relative_to(stock):
            raise RuntimeError("Abacus delivery: STOCK_TEMPLATE_REQUIRED")
        verified_template(path)
    compile(body, "<genuine notebook export>", "exec", dont_inherit=True)
    return body.encode("utf-8")


def abacus_check_export(notebook_path, script_path):
    """Compare exact genuine export bytes; importing the script is not a check."""
    notebook_path, script_path = _abacus_absolute(notebook_path), _abacus_absolute(script_path)
    raw = _abacus_bounded_read(notebook_path)
    delivery = _abacus_read(notebook_path, raw=raw)
    expected = abacus_export_bytes(raw)
    if _abacus_bounded_read(script_path) != expected:
        raise RuntimeError("Abacus delivery: EXPORT_MISMATCH")
    if _abacus_bounded_read(notebook_path) != raw:
        raise RuntimeError("Abacus delivery: CONCURRENT_CHANGE")
    return dict(_abacus_identity(delivery), notebook_sha256=_abacus_hashlib.sha256(raw).hexdigest(),
                export_sha256=_abacus_hashlib.sha256(expected).hexdigest())


def abacus_refresh_identities(notebook_path, *, expected_sha256):
    """Use the retained prior helper; edited payloads are data, never executed."""
    notebook_path = _abacus_absolute(notebook_path)
    abacus_validate_order(_abacus_bounded_read(notebook_path))
    delivery = _ABACUS_BOOTSTRAP.refresh_notebook_identities(notebook_path, expected_sha256=expected_sha256)
    return _abacus_identity(delivery)


def _abacus_source_expectations(purpose="model_v1"):
    """Build the explicit current ALFRED request from delivered resources."""
    from abacus_core.cache import SnapshotExpectations
    from abacus_core.contracts import AcquisitionRequestV1
    from abacus_core.series import selected_series

    registry, contract = abacus_load_config()
    declarations = selected_series(registry, contract, purpose)
    request = AcquisitionRequestV1({
        "schema_id": "abacus-acquisition-request-v1",
        "provider": "ALFRED",
        "purpose": purpose,
        "series_ids": [row["id"] for row in declarations],
        "observation_start": "1990-01-01",
        "observation_end": "2024-12-31",
        "realtime_start": "1776-07-04",
        "realtime_end": "9999-12-31",
        "options": {"timeout": 30.0, "retries": 2, "page_limit": 100000},
    })
    return SnapshotExpectations(
        request=request, registry=registry, contract=contract,
        evidence_documents=abacus_evidence_documents(),
        resource_sha256=_ABACUS_MANIFEST["resource_sha256"],
    )


def _abacus_read_csv_source(data_root, purpose="model_v1", snapshot_id=None):
    """Read one explicit source purpose; never acquire, repair or write."""
    from abacus_core.cache import SnapshotStore

    expectations = _abacus_source_expectations(purpose)
    store = SnapshotStore(_abacus_absolute(data_root))
    source = store.read(purpose, expectations=expectations, snapshot_id=snapshot_id)
    return expectations, store, source


def _abacus_source_status(source, expectations):
    """Return safe diagnostics for a typed source result."""
    from abacus_core.cache import Snapshot, SnapshotAbsent

    if isinstance(source, SnapshotAbsent):
        return {
            "workflow": "csv_source_review", "status": "missing",
            "purpose": expectations.request.purpose,
            "series": list(expectations.request.series_ids),
            "requested_observation": [expectations.request.observation_start,
                                      expectations.request.observation_end],
            "message": (
                "No compatible local CSV snapshot is present. Use the explicit "
                "acquisition action after reviewing the declared source."
            ),
            "acquisition_attempted": False, "model_fit": "not_run",
        }
    if not isinstance(source, Snapshot):
        raise RuntimeError("CSV_SOURCE_INVALID: unsupported source result")

    events = source.events
    observed = {"start": None, "end": None}
    earliest_known_at = None
    if not events.empty:
        observed = {"start": str(events["period_start"].min().date()),
                    "end": str(events["period_end"].max().date())}
        earliest_known_at = events["known_at"].min().isoformat()
    manifest = source.manifest
    declarations = [{"series": row["id"],
                    "native_cadence": row["native_cadence"],
                    "provider_frequency": row["provider_frequency"],
                    "units": row["units"],
                    "availability_convention": row["availability_convention"]}
                   for row in expectations.declarations]
    receipts = source.receipts
    receipt_availability = {}
    for receipt in receipts:
        state = receipt.local_body_availability
        receipt_availability[state] = receipt_availability.get(state, 0) + 1
    outputs = []
    if manifest.request.purpose == "model_v1":
        _registry, _contract = abacus_load_config()
        for row, label in zip(_contract["target_policy"]["outputs"],
                              ("monthly level", "MoM", "YoY"), strict=True):
            outputs.append({"output_id": row["id"], "label": label,
                            "transformation": row["transformation"],
                            "lag_months": row["lag_months"],
                            "status": "declared_only; source review does not claim transformed coverage"})
    return {
        "workflow": "csv_source_review", "status": "hit",
        "state": source.state, "purpose": manifest.request.purpose,
        "series": list(manifest.request.series_ids),
        "requested_observation": [manifest.request.observation_start,
                                   manifest.request.observation_end],
        "declarations": declarations,
        "observed_period": observed,
        "earliest_effective_availability": earliest_known_at,
        "retrieved_at_utc": manifest.archive.retrieved_at_utc.isoformat(),
        "raw_observation_count": len(source.raw_observations),
        "raw_missing_count": len(source.raw_missing_observations),
        "finite_event_count": len(events),
        "receipt_count": len(receipts),
        "receipt_local_body_availability": receipt_availability,
        "validation": {"snapshot": "passed", "events": "central validate_events"},
        "transformations": {"level": "native source level", "MoM": "pending Wave D",
                             "YoY": "pending Wave D"},
        "declared_outputs": outputs,
        "provenance": {"economic_content_sha256": manifest.economic_content_sha256,
                       "acquisition_artifact_sha256": manifest.acquisition_artifact_sha256,
                       "config_sha256": manifest.config_sha256,
                       "resource_sha256": manifest.resource_sha256,
                       "source_code_sha256": manifest.source_code_sha256},
        "date_provenance": manifest.date_provenance,
        "qualification": "snapshot present; provider/history qualification pending Wave G/M2",
        "development_default": "monthly YoY CPI, horizon 1 (legacy_experiment only)",
        "acquisition_attempted": False, "model_fit": "not_run",
    }


def abacus_csv_source_review(*, data_root, purpose="model_v1", snapshot_id=None):
    """Review a compatible local CSV snapshot without acquisition or model setup."""
    expectations, _store, source = _abacus_read_csv_source(data_root, purpose, snapshot_id)
    return _abacus_source_status(source, expectations)


def _abacus_source_review_cli(data_root, *, notebook_path, purpose, snapshot_id):
    """Run the data-only script route before the notebook model cells."""
    script = _abacus_absolute(__file__)
    delivery_dir = script.parent
    code_root = delivery_dir / (".abacus-core-" + _ABACUS_MANIFEST["source_sha256"] + "-" +
                                _ABACUS_MANIFEST["resource_sha256"])
    output_root = delivery_dir / ".abacus-csv-source-output"
    abacus_start(notebook_path=_abacus_absolute(notebook_path), code_root=code_root,
                 data_root=_abacus_absolute(data_root), output_root=output_root)
    return abacus_csv_source_review(data_root=data_root, purpose=purpose, snapshot_id=snapshot_id)


def _abacus_cli(argv):
    import argparse
    parser = argparse.ArgumentParser(description="Abacus offline delivery helpers")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--abacus-materialize", type=_AbacusPath, metavar="ROOT")
    modes.add_argument("--abacus-self-test", type=_AbacusPath, metavar="ROOT")
    modes.add_argument("--abacus-check-export", action="store_true")
    modes.add_argument("--abacus-refresh-identities", type=_AbacusPath, metavar="NOTEBOOK")
    modes.add_argument("--abacus-source-review", type=_AbacusPath, metavar="DATA_ROOT")
    parser.add_argument("--abacus-notebook", type=_AbacusPath,
                        default=_AbacusPath(__file__).with_suffix(".ipynb"))
    parser.add_argument("--abacus-expected-sha256")
    parser.add_argument("--abacus-source-purpose", choices=("model_v1", "cadence_probes"),
                        default="model_v1")
    parser.add_argument("--abacus-source-snapshot-id")
    args = parser.parse_args(argv)
    try:
        if args.abacus_source_review is not None:
            result = _abacus_source_review_cli(
                args.abacus_source_review, notebook_path=args.abacus_notebook,
                purpose=args.abacus_source_purpose, snapshot_id=args.abacus_source_snapshot_id)
            if result.get("status") != "hit":
                print(_abacus_json.dumps(result, sort_keys=True), file=_abacus_sys.stderr)
                return 2
        elif args.abacus_refresh_identities is not None:
            if args.abacus_expected_sha256 is None:
                parser.error("Refresh requires --abacus-expected-sha256")
            result = abacus_refresh_identities(args.abacus_refresh_identities,
                                               expected_sha256=args.abacus_expected_sha256)
        elif args.abacus_materialize is not None:
            result = abacus_materialize(args.abacus_materialize, notebook_path=args.abacus_notebook)
        elif args.abacus_self_test is not None:
            result = abacus_self_test(args.abacus_self_test, notebook_path=args.abacus_notebook)
        else:
            result = abacus_check_export(args.abacus_notebook, _AbacusPath(__file__))
        print(_abacus_json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, IndexError) as error:
        code = getattr(error, "code", None)
        if code is None and str(error).startswith("Abacus delivery: "):
            code = str(error).removeprefix("Abacus delivery: ")
        print(_abacus_json.dumps({"error": code or "SETUP_FAILED"}), file=_abacus_sys.stderr)
        return 2


# Jupyter owns its argv. Only a real script invocation reaches this dispatcher.
if __name__ == "__main__" and "__file__" in globals() and len(_abacus_sys.argv) > 1:
    raise SystemExit(_abacus_cli(_abacus_sys.argv[1:]))


# In[ ]:


# Notebook users set these four absolute resolved paths explicitly before this cell.
# Script defaults come only from the known script path, never the working directory.
_abacus_script = (_abacus_absolute(__file__)
                  if __name__ == "__main__" and "__file__" in globals() else None)
_abacus_delivery_dir = _abacus_script.parent.parent if _abacus_script else None
if _abacus_script is not None:
    abacus_check_export(_abacus_script.with_suffix(".ipynb"), _abacus_script)
abacus_start(
    notebook_path=globals().get("ABACUS_NOTEBOOK_PATH",
                               _abacus_script.with_suffix(".ipynb") if _abacus_script else None),
    code_root=globals().get("ABACUS_CODE_ROOT", _abacus_delivery_dir /
                           (".abacus-core-" + _ABACUS_MANIFEST["source_sha256"] + "-" +
                            _ABACUS_MANIFEST["resource_sha256"])
                           if _abacus_delivery_dir else None),
    data_root=globals().get("ABACUS_DATA_ROOT", _abacus_delivery_dir / "data" if _abacus_delivery_dir else None),
    output_root=globals().get("ABACUS_OUTPUT_ROOT", _abacus_delivery_dir / "outputs" if _abacus_delivery_dir else None),
)
abacus_load_config()


# In[ ]:


# S4 source-review entry: keep the accepted Snapshot carrier separate from legacy DATA.
import json as _abacus_csv_json
import os as _abacus_csv_os
from abacus_core.cache import Snapshot, SnapshotAbsent, SnapshotError, SnapshotStore
import abacus_alfred as _abacus_alfred

_ABACUS_CSV_WORKFLOWS = ("csv_source_review", "legacy_experiment")
ABACUS_WORKFLOW = _abacus_csv_os.environ.get("ABACUS_WORKFLOW", "csv_source_review")
if ABACUS_WORKFLOW not in _ABACUS_CSV_WORKFLOWS:
    raise ValueError("ABACUS_WORKFLOW must be csv_source_review or legacy_experiment")
ABACUS_CSV_PURPOSE = _abacus_csv_os.environ.get("ABACUS_SOURCE_PURPOSE", "model_v1")
if ABACUS_CSV_PURPOSE not in ("model_v1", "cadence_probes"):
    raise ValueError("ABACUS_SOURCE_PURPOSE must be model_v1 or cadence_probes")
ABACUS_CSV_SNAPSHOT_ID = _abacus_csv_os.environ.get("ABACUS_SOURCE_SNAPSHOT_ID") or None

CSV_SOURCE = None
CSV_SOURCE_EXPECTATIONS = None
CSV_SOURCE_STORE = None
CSV_SOURCE_STATUS = {"workflow": ABACUS_WORKFLOW, "status": "not_reviewed",
                      "acquisition_attempted": False, "model_fit": "not_run"}
_ABACUS_CSV_ACQUISITION_USED = False


def _abacus_csv_client_factory():
    """Construct the provider client only after the writer's absence recheck."""
    abacus_guard()
    return _abacus_alfred.AlfredClient(key_provider=_abacus_alfred._read_fred_key)


def abacus_acquire_csv_source(*, snapshot_id=None):
    """Explicit one-shot source acquisition; review cells never call this."""
    global CSV_SOURCE, CSV_SOURCE_EXPECTATIONS, CSV_SOURCE_STORE, CSV_SOURCE_STATUS
    global _ABACUS_CSV_ACQUISITION_USED
    if ABACUS_WORKFLOW != "csv_source_review":
        raise RuntimeError("CSV acquisition requires ABACUS_WORKFLOW=csv_source_review")
    if _ABACUS_CSV_ACQUISITION_USED:
        raise RuntimeError("CSV acquisition is one-shot per kernel; restart to authorize another explicit action")
    _ABACUS_CSV_ACQUISITION_USED = True
    CSV_SOURCE = None
    CSV_SOURCE_EXPECTATIONS = None
    CSV_SOURCE_STORE = None
    snapshot_id = ABACUS_CSV_SNAPSHOT_ID if snapshot_id is None else snapshot_id
    expectations = _abacus_source_expectations(ABACUS_CSV_PURPOSE)
    store = SnapshotStore(ABACUS_DATA_ROOT)
    try:
        source = _abacus_alfred.acquire_csv_if_absent(
            store, expectations, client_factory=_abacus_csv_client_factory,
            source_code_sha256=_ABACUS_MANIFEST["source_sha256"], snapshot_id=snapshot_id)
    except Exception as error:
        CSV_SOURCE_STATUS = {"workflow": ABACUS_WORKFLOW, "status": "acquisition_failed",
                             "message": "Explicit CSV acquisition failed; no legacy fallback was attempted.",
                             "error_type": type(error).__name__,
                             "acquisition_attempted": True, "model_fit": "not_run"}
        raise
    CSV_SOURCE_EXPECTATIONS, CSV_SOURCE_STORE, CSV_SOURCE = expectations, store, source
    CSV_SOURCE_STATUS = _abacus_source_status(source, expectations)
    CSV_SOURCE_STATUS["acquisition_attempted"] = True
    return source


# In[ ]:


# Read and display the source on every review request; never reuse an earlier result.
CSV_SOURCE = None
CSV_SOURCE_EXPECTATIONS = None
CSV_SOURCE_STORE = None
CSV_SOURCE_STATUS = {"workflow": ABACUS_WORKFLOW, "status": "not_reviewed",
                      "acquisition_attempted": False, "model_fit": "not_run"}
if ABACUS_WORKFLOW == "legacy_experiment":
    CSV_SOURCE_STATUS = {"workflow": ABACUS_WORKFLOW, "status": "skipped",
                         "message": "Explicit legacy experiment selected; CSV source review was not requested.",
                         "acquisition_attempted": False, "model_fit": "not_run"}
else:
    try:
        CSV_SOURCE_EXPECTATIONS, CSV_SOURCE_STORE, CSV_SOURCE = _abacus_read_csv_source(
            ABACUS_DATA_ROOT, ABACUS_CSV_PURPOSE, ABACUS_CSV_SNAPSHOT_ID)
        CSV_SOURCE_STATUS = _abacus_source_status(CSV_SOURCE, CSV_SOURCE_EXPECTATIONS)
    except SnapshotError as error:
        CSV_SOURCE_STATUS = {"workflow": ABACUS_WORKFLOW, "status": "invalid",
                             "code": error.code, "role": error.role,
                             "message": "The local CSV snapshot failed central validation; correct that source state before review.",
                             "acquisition_attempted": False, "model_fit": "not_run"}
        print(_abacus_csv_json.dumps(CSV_SOURCE_STATUS, sort_keys=True))
        raise
    print(_abacus_csv_json.dumps(CSV_SOURCE_STATUS, sort_keys=True))
    if isinstance(CSV_SOURCE, SnapshotAbsent):
        raise RuntimeError("CSV_SOURCE_MISSING: no compatible local CSV snapshot; invoke abacus_acquire_csv_source explicitly after review")


# In[ ]:


# A source hit is a completed data-only review, not permission to enter the model.
if ABACUS_WORKFLOW == "csv_source_review":
    print("CSV source review complete; model dependencies, legacy caches and fits remain disabled.")
    raise RuntimeError("CSV_SOURCE_REVIEW_BOUNDARY: select ABACUS_WORKFLOW=legacy_experiment for the preserved model workflow")


# ## P0 — Prelude: dependencies, configuration, utilities, caching
# 
# **Goal.** Establish a single, auditable execution context: declared dependencies, one
# configuration object (no magic numbers scattered downstream), deterministic seeding,
# and a build-once/load-thereafter cache so re-runs are fast and any run is reproducible
# from its `manifest.json` (artifact hashes + config hash + environment).
# 
# **Assumptions.** The notebook runs either (a) locally under `QUICK_CHECK=True` on CPU
# with a synthetic cache, or (b) on Colab under `QUICK_CHECK=False` with a `FRED_API_KEY`
# secret and, for SEC corporate revenue, a valid `SEC_USER_AGENT` contact. WRDS/Compustat is not supported by this implementation.
# 
# **Research basis.** Reproducible, config-driven pipelines with point-in-time data
# vintages are prerequisites for credible out-of-sample macro/finance forecasting
# (Croushore & Stark 2001; López de Prado 2018). Deterministic seeding is required
# because small-sample deep models exhibit large run-to-run variance.
# 
# **Tradeoffs / limitations.** A single self-contained notebook trades some modularity
# for readability and gradeability. We recover modularity through a strict DRY
# **Utilities** section: every helper is defined exactly once and reused everywhere.

# ### Dependencies
# 
# The ST-GNN requires torch, torch_geometric, numpy and pandas; graph construction and plots also use scipy, scikit-learn, matplotlib and networkx. FRED and SEC loaders use requests. Colab installs torch_geometric if needed. Optional legacy peer packages do not enable unsupported forecasting modes.

# In[ ]:


if ABACUS_WORKFLOW != "legacy_experiment":
    raise RuntimeError("CSV_SOURCE_REVIEW_BOUNDARY: legacy dependencies are disabled in csv_source_review")
abacus_guard()
import os
import sys

# macOS local-run guard: torch + xgboost/lightgbm each ship an OpenMP runtime; allow them to
# coexist and avoid thread oversubscription during small fits. Harmless on Colab/Linux.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if sys.platform == "darwin":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

# opt-in switch for the heavy neural peer baselines
INSTALL_NEURAL_PEERS = False

IN_COLAB = "google.colab" in sys.modules

# On Colab, install the deps that are NOT pre-bundled (torch, statsmodels, xgboost, lightgbm,
# scipy, sklearn, networkx already ship on Colab). torch_geometric is REQUIRED for the ST-GNN.
if IN_COLAB:
    import subprocess
    _core = ["torch_geometric"]     # required graph model
    print("Installing on Colab:", _core, "...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_core], check=False)
    # Optional heavy neural peers (TFT / N-BEATS / PatchTST). They pull specific torch/lightning
    # pins and can conflict; set INSTALL_NEURAL_PEERS=True above to enable.
    if INSTALL_NEURAL_PEERS:
        raise NotImplementedError("Neural peers do not implement the release-aware protocol")
        print("Installing neural peers (darts, pytorch-forecasting)...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "darts", "pytorch-forecasting"], check=False)
    print("Colab install done. If torch_geometric still fails to import below, "
          "Runtime > Restart session, then run all again.")

# In[ ]:


abacus_guard()
# --- Core (always required) ---
import os
import json
import math
import hashlib
import warnings
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("default")


def _try(module_name: str) -> bool:
    """Return True if `module_name` imports, else False. Used for graceful degradation."""
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


# --- Optional-dependency availability flags (graceful degradation) ---
HAS_PYG = _try("torch_geometric")
HAS_STATSMODELS = _try("statsmodels")
HAS_XGB = _try("xgboost")
HAS_LGBM = _try("lightgbm")
HAS_ARCH = _try("arch")            # Model Confidence Set, stationary bootstrap
HAS_DARTS = _try("darts")          # PatchTST / N-BEATS convenience
HAS_PF = _try("pytorch_forecasting")   # Temporal Fusion Transformer
HAS_OPTUNA = _try("optuna")
HAS_FRED = _try("fredapi")
HAS_WRDS = _try("wrds")
HAS_SCIPY = _try("scipy")
HAS_SKLEARN = _try("sklearn")
HAS_NETWORKX = _try("networkx")

print("Optional deps:",
      {k: v for k, v in dict(pyg=HAS_PYG, statsmodels=HAS_STATSMODELS, xgboost=HAS_XGB,
                             lightgbm=HAS_LGBM, arch=HAS_ARCH, darts=HAS_DARTS,
                             tft=HAS_PF, optuna=HAS_OPTUNA, fred=HAS_FRED,
                             wrds=HAS_WRDS).items()})
assert HAS_PYG, ("torch_geometric is required for the ST-GNN model. Run the P0 install cell above "
                 "(on Colab it installs it), then re-run this cell. If it still fails, "
                 "Runtime > Restart session and run all again.")

# In[ ]:


abacus_guard()
from abacus_core.temporal import (
    TEMPORAL_SCHEMA,
    EVENT_COLUMNS,
    LABEL_COLUMNS,
    validate_events,
    events_asof,
    first_disclosed,
    history_asof,
    fiscal_revenue_events,
    revenue_targets,
    shift_target,
    available_labels,
    typed_change,
    validate_temporal_cache,
    monthly_targets,
    target_from_history,
    disclosed_history,
    target_aux,
    fit_positions,
    forecast_ids,
    fit_mase_history,
    causal_node_features,
)


# In[ ]:


abacus_guard()
from abacus_core.series import (
    SeriesConfigError, canonical_config_digest,
    validate_series_config, selected_series,
)
load_series_config = abacus_load_config


# In[ ]:


abacus_guard()
from abacus_core.provenance import canonical_hash, capture_panel, capture_edges


# In[ ]:


abacus_guard()
"""Fixed development baselines; embedded into the portable notebook.

Monthly first-disclosed YoY CPI fractions only. No tuning or test-score selection.
"""
def baseline_design(dataset):
    """Read the actual model dataset, including its full scaled window and aux."""
    import numpy as np
    rows = []
    for i in range(len(dataset)):
        window, _, _, aux = dataset[i]
        rows.append(np.concatenate((window.numpy().ravel(), aux.numpy().ravel())))
    return np.asarray(rows, dtype=np.float32)


def baseline_settings(seed):
    return dict(sarima=dict(order=[1, 0, 0], seasonal_order=[1, 0, 0, 12], trend="n",
                               minimum_consecutive=24),
                    xgboost=dict(objective="reg:squarederror", n_estimators=50, max_depth=2,
                                 learning_rate=.05, subsample=1., colsample_bytree=1.,
                                 reg_lambda=1., tree_method="hist", n_jobs=1, random_state=int(seed)))


def development_baselines(data, fold, spec, datasets, seed):
    import numpy as np
    import pandas as pd
    import warnings
    train, test = datasets["train"], datasets["test"]
    fit, ts = train.ts, test.ts
    cutoff = pd.Timestamp(data["time_index"][fold["val"][0]])
    fit_ids = forecast_ids(data, spec, fit)
    settings = baseline_settings(seed)
    supported = (spec.get("series") in ("sim_cpi", "macro_0", "CPIAUCSL")
                 and spec.get("frequency") == "monthly" and spec.get("units") == "fraction"
                 and spec.get("lead") == 1)
    common = dict(fit_cutoff=str(cutoff), training_ids=fit_ids,
                  training_identity_hash=canonical_hash(fit_ids), units=spec.get("units"),
                  target_series=spec.get("series"), lead=spec.get("lead"),
                  transformation="monthly first-disclosed year-over-year CPI fraction" if supported else None,
                  validation_cutoff=str(data["time_index"][fold["test"][0]]),
                  tuning_policy="fixed defaults; zero search/early stopping; ST-GNN selects epochs on validation",
                  state_policy="SARIMA filters first-disclosed origin-known history with frozen parameters")
    output = {name: dict(status="unsupported", reason="requires monthly YoY CPI fraction, lead 1",
                         config=config, **common) for name, config in settings.items()}
    predictions = {name: np.full(len(ts), np.nan) for name in settings}
    if not supported:
        return predictions, output
    if not fit or not ts:
        for status in output.values():
            status.update(status="unavailable", reason="empty common train/test sample")
        return predictions, output
    if any(pd.Timestamp(spec["known_at"][t]) > cutoff for t in fit):
        raise ValueError("Baseline training label exceeds common cutoff")
    design, test_design = baseline_design(train), baseline_design(test)
    labels = np.asarray(spec["y"])[fit]
    output["xgboost"].update(training_input_hash=canonical_hash(design),
                             prediction_input_hash=canonical_hash(test_design),
                             design_shape=list(design.shape), training_labels_hash=canonical_hash(labels))
    try:
        from xgboost import XGBRegressor
    except (ImportError, OSError):
        output["xgboost"].update(status="dependency_missing", reason="xgboost cannot be imported")
    else:
        try:
            if not np.isfinite(design).all() or not np.isfinite(test_design).all():
                raise ValueError("nonfinite model inputs")
            model = XGBRegressor(**settings["xgboost"])
            model.fit(design, labels)
            prediction = model.predict(test_design)
            if not np.isfinite(prediction).all():
                raise ValueError("nonfinite XGBoost predictions")
            predictions["xgboost"] = prediction
            output["xgboost"].update(status="completed", reason=None)
        except (ValueError, RuntimeError) as exc:
            output["xgboost"].update(status="fit_failed", reason=str(exc))
    def monthly_history(frame):
        ends = pd.DatetimeIndex(frame.period_end)
        starts = pd.DatetimeIndex(frame.period_start)
        months = ends.to_period("M")
        if (not len(months) or not np.all(ends == months.to_timestamp("M"))
                or not np.all(starts == months.to_timestamp())
                or (len(months) > 1 and not np.all(np.diff(months.asi8) == 1))):
            raise ValueError("requires consecutive exact monthly outcomes; no interpolation")
        return months
    status = output["sarima"]
    status.update(training_input_hash=canonical_hash(labels), training_labels_hash=canonical_hash(labels))
    training = pd.DataFrame(dict(period_start=np.asarray(spec["period_start"])[fit],
                                 period_end=np.asarray(spec["period_end"])[fit], value=labels))
    try:
        monthly_history(training)
        if len(training) < settings["sarima"]["minimum_consecutive"]:
            status.update(status="short_sample", reason="requires 24 consecutive common training outcomes")
            return predictions, output
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = SARIMAX(labels, order=tuple(settings["sarima"]["order"]),
                             seasonal_order=tuple(settings["sarima"]["seasonal_order"]),
                             trend=settings["sarima"]["trend"]).fit(disp=False)
        status["parameter_hash"] = canonical_hash(fitted.params)
        status["parameters"] = fitted.params.tolist()
        if not fitted.mle_retvals.get("converged", False):
            status.update(status="nonconvergence", reason="fixed SARIMA fit did not converge")
            return predictions, output
        origin_status = []
        for i, t in enumerate(ts):
            origin = pd.Timestamp(data["time_index"][t])
            history = disclosed_history(spec, origin)
            try:
                months = monthly_history(history)
                target_end = pd.Timestamp(spec["period_end"][t])
                target_start = pd.Timestamp(spec["period_start"][t])
                target = target_end.to_period("M")
                if target_end != target.to_timestamp("M") or target_start != target.to_timestamp():
                    raise ValueError("target is not an exact monthly interval")
                steps = target.ordinal - months[-1].ordinal
                if steps <= 0:
                    raise ValueError("target must follow last disclosed month")
                state = fitted.apply(history.value.to_numpy(), refit=False)
                prediction = np.asarray(state.forecast(steps=steps))[-1]
                if not np.isfinite(prediction):
                    raise ValueError("nonfinite SARIMA prediction")
                predictions["sarima"][i] = prediction
                origin_status.append(dict(origin=str(origin), status="completed", forecast_steps=steps,
                                          last_disclosed_month=str(months[-1]),
                                          state_input_hash=canonical_hash(history.to_dict("records")),
                                          parameter_hash=canonical_hash(state.params)))
            except ValueError as exc:
                origin_status.append(dict(origin=str(origin), status="unsupported_timing", reason=str(exc)))
        status.update(status="completed" if np.isfinite(predictions["sarima"]).all() else "partial",
                      reason=None, origins=origin_status)
    except (ImportError, OSError):
        status.update(status="dependency_missing", reason="statsmodels cannot be imported")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        status.update(status="fit_failed", reason=str(exc))
    return predictions, output

# In[ ]:


abacus_guard()
import abacus_alfred as _abacus_alfred
from abacus_core import alfred as _abacus_core_alfred
from abacus_alfred import (
    normalize_alfred_observations, alfred_interval,
    build_macro_frame, fred_get_json,
)

def build_macro_frame_from_config(project_root, start, end, purpose="model_v1", *, key_provider=None, **kwargs):
    registry, contract = abacus_load_config(project_root)
    declarations = selected_series(registry, contract, purpose)
    return _abacus_core_alfred.build_macro_frame(
        [row["id"] for row in declarations], start, end, declarations=declarations,
        key_provider=_abacus_alfred._read_fred_key if key_provider is None else key_provider, **kwargs)

_ABACUS_IMPORT_BINDINGS = tuple((name, globals()[name]) for name in ['TEMPORAL_SCHEMA', 'EVENT_COLUMNS', 'LABEL_COLUMNS', 'validate_events', 'events_asof', 'first_disclosed', 'history_asof', 'fiscal_revenue_events', 'revenue_targets', 'shift_target', 'available_labels', 'typed_change', 'validate_temporal_cache', 'monthly_targets', 'target_from_history', 'disclosed_history', 'target_aux', 'fit_positions', 'forecast_ids', 'fit_mase_history', 'causal_node_features', 'np', 'SeriesConfigError', 'canonical_config_digest', 'validate_series_config', 'selected_series', 'load_series_config', 'canonical_hash', 'capture_panel', 'capture_edges', '_abacus_alfred', '_abacus_core_alfred', 'normalize_alfred_observations', 'alfred_interval', 'build_macro_frame', 'fred_get_json'])


# ### Configuration — the single source of truth
# 
# Every tunable lives here. `QUICK_CHECK` governs whether the notebook uses the tiny
# synthetic cache (local validation) or the real data pipeline (Colab). `REBUILD` forces
# a cache rebuild even when a matching cache exists. `DETERMINISTIC` fixes all seeds so a
# headline number is reproducible run-to-run (small-sample ST-GNNs are otherwise noisy).

# In[ ]:


abacus_guard()
class CFG:
    # --- execution mode ---
    QUICK_CHECK = False         # SET FOR COLAB REAL RUN. True: synthetic smoke path (CPU, no keys). False: real data on Colab (needs FRED_API_KEY secret).
    REBUILD = False             # True: rebuild caches even if a matching one exists.
    DETERMINISTIC = True
    SEED = 42

    # --- cache ---
    CACHE_DIR = ABACUS_OUTPUT_ROOT / "abacus_cache"

    # --- temporal windowing ---
    LOOKBACK = 12               # months of history per prediction window (real run)
    HORIZON = 1                 # 1-step-ahead

    # --- model dims (A1: capacity shrunk to match sample size ~ 5-6k params) ---
    D_HIDDEN = 16               # was 32; halved to fight overfitting on ~200 samples
    N_HEADS = 1                 # was 2
    TCN_DILATIONS = (1, 2, 4, 8)  # causal receptive field 1+sum(d) = 16 >= LOOKBACK
    DROPOUT = 0.2

    # --- residual anchor head + seed ensemble ---
    ANCHOR = "rw_ao"            # PRE-REGISTERED anchor (Atkeson-Ohanian trailing mean; fixed a priori to avoid anchor-shopping)
    ANCHOR_K = 12               # trailing window of realised target values behind the anchor
    N_TARGET_LAGS = 4           # last k realised target values fed straight to the head (skip connection)
    N_SEEDS = 5                 # seed-ensemble size on the real run (QUICK_CHECK uses 2)
    ENCODER = "tcn"             # A3: one of {"tcn", "gru", "linear"}
    GRAPH_MODE = "fixed"        # A8: one of {"fixed", "learned", "random", "none"}
    ATTN = "rgat"              # A2: one of {"rgat", "gat"}  (hgt is a Colab-only extension)
    L1_ATTN = 0.0               # A6: L1 penalty on attention (0 disables)

    # --- edge construction (A5) ---
    GRANGER_MAXLAG = 6
    GRANGER_IC = "bic"          # A5: BIC not AIC
    ADF_ALPHA = 0.05            # A5: difference series failing ADF at this level
    FDR_Q = 0.05                # A5: tightened from 0.10
    SPEARMAN_WINDOW = 20        # quarters (~5y) for corp-corp correlation; converted to monthly rows (*3) at the call site
    SPEARMAN_Q = 0.90           # keep top decile |rho|

    # --- targets (D3/D4): in-scope fundamentals; FX/FI demoted to macro nodes (D1/D2) ---
    MACRO_TARGETS = ["CPIAUCSL", "CPILFESL", "PCEPI", "RSAFS", "UNRATE"]  # headline + core CPI, PCE, retail, unemployment
    CORP_TARGETS = ["revtq"]    # quarterly revenue (WRDS field); D4 second target (oiadpq) optional

    # --- corporate revenue source switch ---
    # "sec"  = SEC EDGAR XBRL (the reference-notebook source; DEFAULT; ~2009+, shallow but works now)
    # "wrds" = unsupported until a tested version-aware source adapter exists
    # "none" = skip the revenue head entirely (macro-only run)
    REVENUE_SOURCE = "sec"
    REVENUE_QC = 2              # revenue-loader version knob: bump to invalidate cached revenue data
    REVENUE_UNIVERSE = ["WMT", "TGT", "COST", "HD", "LOW", "TJX", "ROST", "DG", "DLTR",
                        "AZO", "ORLY", "CVS", "KR", "WBA", "BBY"]   # Scope-A retailers (build/08); expand per D6

    # --- macro node universe (predictors + demoted FX/FI as macro nodes) ---
    MACRO_NODES = [
        "CPIAUCSL", "CPILFESL", "PCEPI", "RSAFS", "UNRATE",   # (targets are also nodes)
        "DFF", "INDPRO", "HOUST", "M2SL", "PAYEMS", "UMCSENT",
        "GS10", "DGS2", "T10Y2Y",       # D2: Treasury levels/slope as macro nodes
        "DTWEXBGS", "DEXCHUS",           # D1: broad dollar + USDCNY as macro nodes
        "DCOILWTICO", "BAMLH0A0HYM2",
        # D5 card-spend alt-data node deferred until a real data source is wired
    ]

    # --- real-run date range & folds (walk-forward, embargoed) ---
    DATE_START = "1990-01-01"
    DATE_END = "2024-12-31"

    # --- real-run compute knobs + PIT vintage mode ---
    EPOCHS_REAL = 80            # P6 training epochs on the real run (QUICK_CHECK uses 3)
    OPTUNA_TRIALS = 40          # tree-tuning trials on the real run (QUICK_CHECK uses 10)
    PIT_VINTAGE_MODE = "per_origin_asof"   # actual release versions reconstructed separately at every origin
    MH_HORIZONS = (1, 3, 6, 12)     # B6 multi-horizon grid (real run; QUICK_CHECK uses (1, 2)) — trim to (1, 3) for pilots
    MH_EPOCHS_REAL = 60             # training epochs per multi-horizon fit on the real run
    ABLATION_SEEDS = None           # H3-grid seed-ensemble size; None -> N_SEEDS (set 3 to cut ablation compute ~40%)

    # --- Modular Ablated Build (V1-V5): the class defaults ARE V5 (full experiment) ---
    VERSION = "V5"              # active experiment version; the VERSIONS registry below applies deltas
    BUILD_ID = "aca9a26b494e"   # display of the full verified delivery execution identity
    EDGE_TYPES = ("mm", "mc", "cc")   # active edge relations in P2 (macro<->macro, macro->corp, corp<->corp)
    BASELINE_TIER = "full"      # legacy compatibility flag; active release-aware panel is fixed in P4
    STATS_TIER = "full"         # legacy compatibility flag; formal inference is disabled for every version
    DO_H4 = True                # H4 joint-vs-single-task comparison (trains a single-task ensemble per target)
    DO_ABLATION = True          # H3 graph-mode ablation grid (fixed/none/random)
    DO_MULTIHORIZON = True      # B6 multi-horizon MASE grid
    LEDGER_DIR = ABACUS_OUTPUT_ROOT   # run-ledger dir (run_log.jsonl); the Colab Drive cell below overrides

    @classmethod
    def dims(cls):
        return dict(D_HIDDEN=cls.D_HIDDEN, N_HEADS=cls.N_HEADS,
                    TCN_DILATIONS=cls.TCN_DILATIONS, DROPOUT=cls.DROPOUT,
                    ENCODER=cls.ENCODER, GRAPH_MODE=cls.GRAPH_MODE, ATTN=cls.ATTN)

    @classmethod
    def as_dict(cls):
        return {k: getattr(cls, k) for k in dir(cls)
                if k.isupper() and not k.startswith("_")}


# --- Modular Ablated Build (V1-V5): version registry (slide-10 "Modular Ablated Build") ---
# Each version is a DELTA over the class defaults (which are V5, the full experiment).
# NOTE: the slide table's "TreeSHAP" edge column maps here to the macro->corp Granger
# build/validate edges — the notebook's documented leakage-safe replacement for SHAP
# edges (see P2 narrative). Exact per-level content is a team knob: edit the deltas.
VERSIONS = {
    # V1 — macro nodes and macro<->macro edges, same supported baseline panel.
    #      NOTE: the R-GAT still allocates all 4 relation weight matrices at V1; the 3
    #      inactive relations receive no edges (hence no gradient) and are functionally
    #      inert — reported parameter counts include them.
    "V1": dict(CORP_TARGETS=[], REVENUE_SOURCE="none", REVENUE_UNIVERSE=[],
               EDGE_TYPES=("mm",), BASELINE_TIER="core", STATS_TIER="dm",
               DO_H4=False, DO_ABLATION=False, DO_MULTIHORIZON=False),
    # V2 — + retail nodes & revenue target, + macro->corp Granger build/validate edges.
    "V2": dict(EDGE_TYPES=("mm", "mc"), BASELINE_TIER="core", STATS_TIER="dm",
               DO_H4=False, DO_ABLATION=False, DO_MULTIHORIZON=False),
    # V3 — adds corp<->corp exploratory Spearman graph weights.
    "V3": dict(EDGE_TYPES=("mm", "mc", "cc"), BASELINE_TIER="trees", STATS_TIER="dm",
               DO_H4=False, DO_ABLATION=False, DO_MULTIHORIZON=False),
    # V4 — legacy tier parity with V3; no additional supported baselines or inference.
    "V4": dict(EDGE_TYPES=("mm", "mc", "cc"), BASELINE_TIER="full", STATS_TIER="full",
               DO_H4=False, DO_ABLATION=False, DO_MULTIHORIZON=False),
    # V5 — adds descriptive graph ablation, joint/single comparison and horizon grid.
    #      The class defaults are V5, so the delta is empty.
    "V5": dict(),
}


# snapshot the class defaults for every key ANY delta touches, so switching versions
# mid-session (apply_version("V1") then apply_version("V2")) always restores defaults
# first — a delta must never inherit a PREVIOUS version's overrides.
_VERSION_KEYS = sorted({k for d in VERSIONS.values() for k in d})
_CFG_DEFAULTS = {k: getattr(CFG, k) for k in _VERSION_KEYS}


def apply_version(v: str) -> None:
    """Reset version-controlled CFG keys to the class defaults (V5), then apply the
    version delta, and route the cache to a per-version directory (so concurrent
    version runs never clobber each other's manifest)."""
    assert v in VERSIONS, f"unknown VERSION {v!r}; choose from {list(VERSIONS)}"
    for k, val in _CFG_DEFAULTS.items():
        setattr(CFG, k, val)
    for k, val in VERSIONS[v].items():
        setattr(CFG, k, val)
    CFG.VERSION = v
    CFG.CACHE_DIR = ABACUS_OUTPUT_ROOT / "abacus_cache" / v.lower()


apply_version(CFG.VERSION)

cfg = CFG()
print("QUICK_CHECK =", cfg.QUICK_CHECK, "| DETERMINISTIC =", cfg.DETERMINISTIC)
print(f"VERSION = {CFG.VERSION} | edges={CFG.EDGE_TYPES} | baselines={CFG.BASELINE_TIER} "
      f"| stats={CFG.STATS_TIER} | H4={CFG.DO_H4} | H3-ablation={CFG.DO_ABLATION} "
      f"| multi-horizon={CFG.DO_MULTIHORIZON} | cache={CFG.CACHE_DIR}")

# ### Run ledger location — the shared team record of every version's results
# 
# Every run appends one record to `run_log.jsonl` (the **run ledger**), keyed by
# `(VERSION, config hash)`. The ledger is what lets you compare the version you are
# developing against previous versions' persisted results **without re-running them**
# (see the comparison section after P6). On Colab the ledger lives in a shared Google
# Drive folder so all five team members accumulate into one file; locally it lives in
# `./outputs/`. JSONL appends don't collide, so parallel version runs are safe.

# In[ ]:


abacus_guard()
# --- run ledger: shared Drive folder on Colab (team ledger), local ./outputs otherwise ---
MOUNT_DRIVE = True   # set False to keep the ledger session-local on Colab
if IN_COLAB and MOUNT_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        CFG.LEDGER_DIR = Path("/content/drive/MyDrive/Abacus/outputs")
        print("Ledger -> shared team Drive folder.")
    except Exception as e:
        print(f"Drive mount declined/failed ({type(e).__name__}: {e}); ledger stays session-local.")
CFG.LEDGER_DIR.mkdir(parents=True, exist_ok=True)
LEDGER_PATH = CFG.LEDGER_DIR / "run_log.jsonl"
print("Run ledger:", LEDGER_PATH)

# In[ ]:


abacus_guard()
# --- device + deterministic seeding ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if sys.platform == "darwin":
    torch.set_num_threads(1)   # macOS: avoid OpenMP oversubscription vs xgboost/lightgbm


def set_seed(seed: int = CFG.SEED) -> None:
    """Fix all RNGs so a headline number is reproducible (small-sample ST-GNNs are noisy)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # cudnn determinism
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if CFG.DETERMINISTIC:
    set_seed(CFG.SEED)
print("Device:", DEVICE)

# ### Utilities (DRY) — defined once, reused everywhere
# 
# This section defines the shared helpers: the cache layer (config-hashed, manifest-backed),
# the scale-free metric `compute_mase`, and — populated by later waves — the PIT gate, edge
# builders, the single model class, and the significance tests. Nothing below this section
# redefines a helper; everything imports from here.

# In[ ]:


abacus_guard()
# --- cache layer: build-once, load-thereafter, config-hash staleness detection ---
def config_hash(d: dict) -> str:
    """Deterministic short hash of the config sub-dict that determines cache validity."""
    payload = json.dumps({"temporal_schema": TEMPORAL_SCHEMA, **d}, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


def _git_commit() -> str:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "nogit"


def cache_save(name: str, obj, cache_dir: Optional[Path] = None) -> Path:
    """Persist a picklable object (DataFrame/ndarray/tensor/dict) under the cache dir.
    cache_dir resolves at CALL time (per-version dirs; a stale bound default would
    silently write to the wrong version's cache after a VERSION switch)."""
    cache_dir = cache_dir or CFG.CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}.pt"
    validate_temporal_cache(obj)
    torch.save(obj, path)
    return path


def cache_load(name: str, cache_dir: Optional[Path] = None):
    cache_dir = cache_dir or CFG.CACHE_DIR
    path = cache_dir / f"{name}.pt"
    if not path.exists():
        return None
    cached = torch.load(path, weights_only=False)
    if not isinstance(cached, dict) or cached.get("temporal_schema") != TEMPORAL_SCHEMA:
        print(f"Rejecting incompatible legacy cache: {path}")
        return None
    try:
        validate_temporal_cache(cached)
    except ValueError as error:
        print(f"Rejecting invalid temporal cache {path}: {error}")
        return None
    return cached


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()[:16]


def write_manifest(artifacts: dict, cfg_subset: dict,
                   cache_dir: Optional[Path] = None) -> dict:
    """Write manifest.json: per-artifact sha256+shape, config hash, git commit, timestamp."""
    cache_dir = cache_dir or CFG.CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, meta in artifacts.items():
        path = cache_dir / f"{name}.pt"
        entries[name] = {
            "sha256": _sha256_file(path) if path.exists() else None,
            "shape": meta.get("shape"),
            "note": meta.get("note", ""),
        }
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "config_hash": config_hash(cfg_subset),
        "config_subset": cfg_subset,
        "quick_check": CFG.QUICK_CHECK,
        "artifacts": entries,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def cache_is_fresh(cfg_subset: dict, cache_dir: Optional[Path] = None) -> bool:
    """True iff a manifest exists and its config hash matches the current config."""
    cache_dir = cache_dir or CFG.CACHE_DIR
    mpath = cache_dir / "manifest.json"
    if CFG.REBUILD or not mpath.exists():
        return False
    try:
        m = json.loads(mpath.read_text())
        return m.get("config_hash") == config_hash(cfg_subset)
    except Exception:
        return False

# In[ ]:


abacus_guard()
# --- Modular Ablated Build helpers: baseline tiers + the run ledger ---
_TIER_RANK = {"core": 0, "trees": 1, "full": 2}


def tier_at_least(level: str) -> bool:
    """True if the active CFG.BASELINE_TIER includes `level` (core < trees < full)."""
    return _TIER_RANK[CFG.BASELINE_TIER] >= _TIER_RANK[level]


def _jsonable(x):
    """Best-effort conversion of results structures to JSON-serializable form."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def save_run_record(results: dict, mh_grid=None, ledger_path=None) -> dict:
    """Append one record for this run to the JSONL run ledger.

    The ledger is the cross-version memory: it lets the comparison section show the
    version under development next to previous versions' persisted results without
    re-running them. Records are keyed by (version, config_hash); the comparison
    keeps the latest record per key, so re-running a version supersedes only that
    version's row. Appends never collide, so parallel Colab sessions are safe.
    """
    ledger_path = Path(ledger_path or LEDGER_PATH)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    stg = {t: dict(n=int(len(r["y_true"])), mase=r["mase"], rmse=r["rmse"],
                   mae=r["mae"], dir_acc=r["dir_acc"])
           for t, r in (results.get("stgnn") or {}).items()}
    dec = results.get("decision")
    # hash the FULL experiment config, EXCLUDING environment-shaped fields — the same
    # experiment run by two teammates (different Drive mount / cache path) must produce
    # the same config_hash, or the ledger's (version, config_hash) key loses its meaning
    _cfg_for_hash = {k: v for k, v in CFG.as_dict().items()
                     if k not in ("CACHE_DIR", "LEDGER_DIR", "BUILD_ID")}
    rec = _jsonable({
        "version": CFG.VERSION,
        "config_hash": config_hash(_cfg_for_hash),
        "build_id": CFG.BUILD_ID,                    # code fingerprint (repo may not be git)
        "git_commit": _git_commit(),
        "quick_check": bool(CFG.QUICK_CHECK),
        "seed": CFG.SEED,
        "n_seeds": 2 if CFG.QUICK_CHECK else CFG.N_SEEDS,
        "epochs_real": CFG.EPOCHS_REAL,              # compute tier — lets the comparison flag
        "optuna_trials": CFG.OPTUNA_TRIALS,          # reduced-compute pilot runs
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "primary": results.get("primary"),
        "edge_types": list(CFG.EDGE_TYPES),
        "baseline_tier": CFG.BASELINE_TIER,
        "stats_tier": CFG.STATS_TIER,
        "stgnn": stg,
        "bench_mase": {t: dict(d) for t, d in (results.get("bench_mase") or {}).items()},
        "sig": results.get("sig"),
        "graph_fallback_folds": int(globals().get("_GRAPH_FALLBACK_FOLDS", 0)),
        "ablation": results.get("ablation"),
        "h4": results.get("h4"),
        "ic": results.get("ic"),
        "attn_granger": results.get("attn_granger"),
        "seed_spread": results.get("seed_spread"),
        "decision": dec.to_dict("records") if dec is not None else None,
        "mh": (mh_grid.to_dict("records")
               if mh_grid is not None and hasattr(mh_grid, "empty") and not mh_grid.empty else None),
    })
    with ledger_path.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"Ledger += {CFG.VERSION} @ {rec['config_hash']} -> {ledger_path}")
    return rec


def load_ledger(ledger_path=None) -> pd.DataFrame:
    """Load the JSONL run ledger into a DataFrame (one row per recorded run)."""
    p = Path(ledger_path or LEDGER_PATH)
    if not p.exists():
        return pd.DataFrame()
    recs = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            recs.append(json.loads(line))
        except Exception:
            print("  skip malformed ledger line")
    return pd.DataFrame(recs)

# In[ ]:


abacus_guard()
# --- shared metric: Mean Absolute Scaled Error (scale-free; <1 beats naive random walk) ---
# lifted & tidied from build/10_extended_baselines.py:1348 compute_mase
def compute_mase(y_true, y_pred, y_train, train_end=None):
    """Training-only naive scale; never bridge missing months or fiscal quarters."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if not valid.any():
        return np.nan
    if isinstance(y_train, dict):
        values = np.asarray(y_train["values"], float)
        starts = pd.DatetimeIndex(y_train["period_start"])
        ends = pd.DatetimeIndex(y_train["period_end"])
        order = np.argsort(ends)
        values, starts, ends = values[order], starts[order], ends[order]
        # Adjacent exact intervals; a missing fiscal quarter never becomes a one-step change.
        adjacent = (starts[1:] - ends[:-1]).days == 1
        naive = np.abs(np.diff(values))[adjacent]
    else:
        values = np.asarray(y_train, float)[:train_end]
        naive = np.abs(np.diff(values))
        naive = naive[np.isfinite(naive)]
    denom = np.mean(naive) if len(naive) else np.nan
    return float(np.mean(np.abs(y_true[valid] - y_pred[valid])) / denom) if np.isfinite(denom) and denom > 0 else np.nan

def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error (restores parity with the track notebooks' metric suite). NaN-safe."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_true[m] - y_pred[m]))) if m.sum() else np.nan


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sign hit-rate for the defined year-over-year change (including UNRATE point changes).
    Positive inflation change is not itself acceleration/disinflation. Excludes zero truth ties."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred) & (np.sign(y_true) != 0)
    return float(np.mean(np.sign(y_true[m]) == np.sign(y_pred[m]))) if m.sum() else np.nan

# ### Synthetic cache
# 
# The fixture builds explicitly synthetic monthly release events and quarterly fiscal intervals. It uses the same temporal cache schema, causal feature construction, sparse label metadata, availability masks, and model/baseline conditioning as the real pipeline. It includes one label per fiscal interval, with disjoint test blocks. This is a software check, not a performance experiment.

# In[ ]:


abacus_guard()
def make_synthetic_cache(T=72, n_macro=4, n_corp=3, F=7, seed=0):
    """Synthetic release events only; no claim about real-data performance."""
    if T < 60 or n_macro < 2 or n_corp < 1 or F != 7:
        raise ValueError("Fixture needs T>=60, two macro nodes, one corporate node and seven features")
    rng = np.random.default_rng(seed)
    index = pd.date_range("2000-01-31", periods=T, freq="ME")
    names = [f"macro_{i}" for i in range(n_macro)] + [f"corp_{i}" for i in range(n_corp)]
    classes = ["macro"] * n_macro + ["corp"] * n_corp
    rows = []
    for j, name in enumerate(names):
        positions = range(T) if j < n_macro else range(2, T, 3)
        for t in positions:
            end = index[t]
            start = (end - pd.offsets.MonthBegin(1) if j < n_macro
                     else index[t-2] - pd.offsets.MonthBegin(1))
            value = 100 + t * .4 + 3 * np.sin(t / 4 + j) + rng.normal(0, .4)
            rows.append(dict(series=name, period_start=start, period_end=end,
                             known_at=end + pd.Timedelta(days=10 if j < n_macro else 35),
                             value=value, version=f"synthetic-{name}-{t}"))
    events = validate_events(pd.DataFrame(rows))
    kinds = {name: "positive_level" for name in names}
    freq = {name: "M" if j < n_macro else "fiscal_quarter" for j, name in enumerate(names)}
    X = causal_node_features(events, index, names, kinds, freq)
    specs = {}
    for target, node in [("cpi", 0), ("macro_extra", 1), ("revenue_0", n_macro)]:
        name = names[node]
        if node < n_macro:
            spec = monthly_targets(events, index, name)
        else:
            spec = revenue_targets(events, index, name)
            spec.update(frequency="fiscal_quarter", units="fraction")
        spec["node_idx"] = node
        specs[target] = spec
    folds = [{"train": (0, 32), "val": (32, 44), "test": (44, 56)},
             {"train": (0, 44), "val": (44, 56), "test": (56, T)}]
    data = dict(X=X, time_index=index, monthly_index=index, node_names=names,
                node_class=classes, target_specs=specs, source_events=events,
                source_kinds=kinds, source_frequencies=freq, folds=folds, n_relations=4,
                edge_index=torch.empty((2, 0), dtype=torch.long),
                edge_type=torch.empty(0, dtype=torch.long),
                temporal_schema=TEMPORAL_SCHEMA, feature_policy="per_origin_asof")
    validate_temporal_cache(data)
    return data

# ### Wave-0 gate — build the cache and validate the object contract
# 
# Under `QUICK_CHECK` this builds the synthetic cache; on Colab it will (in P1) build the
# real cache. Either way it writes `manifest.json` and asserts the contract shapes.

# In[ ]:


abacus_guard()
CFG.CACHE_DIR.mkdir(parents=True, exist_ok=True)

_cfg_subset = {k: CFG.as_dict()[k] for k in
               ["VERSION", "QUICK_CHECK", "LOOKBACK", "MACRO_NODES", "MACRO_TARGETS",
                "CORP_TARGETS", "REVENUE_SOURCE", "REVENUE_QC", "REVENUE_UNIVERSE",
                "DATE_START", "DATE_END"]}

if CFG.QUICK_CHECK:
    if cache_is_fresh(_cfg_subset) and cache_load("synth") is not None:
        DATA = cache_load("synth")
        print("Loaded synthetic cache from disk.")
    else:
        DATA = make_synthetic_cache(seed=CFG.SEED)
        cache_save("synth", DATA)
        write_manifest(
            {"synth": {"shape": list(DATA["X"].shape), "note": "synthetic QUICK_CHECK fixture"}},
            _cfg_subset,
        )
        print("Built + cached synthetic fixture.")
else:
    DATA = None   # P1 populates DATA on the real run
    print("QUICK_CHECK is False -> real data pipeline (P1) will populate DATA.")

# --- contract assertions (fail fast if a later wave breaks the shape) ---
if DATA is not None:
    T, N, F = DATA["X"].shape
    assert len(DATA["node_names"]) == N == len(DATA["node_class"])
    assert DATA["edge_index"].shape[0] == 2
    assert DATA["edge_index"].shape[1] == DATA["edge_type"].shape[0]
    for name, spec in DATA["target_specs"].items():
        assert 0 <= spec["node_idx"] < N
        assert len(spec["y"]) == T
    print(f"Contract OK: T={T}, N={N}, F={F}, "
          f"E={DATA['edge_index'].shape[1]}, targets={list(DATA['target_specs'])}, "
          f"folds={len(DATA['folds'])}")

# ## P1 — Data and point-in-time alignment
# 
# FRED raw real-time records preserve observation dates and release versions, with count/offset pagination. Monthly source intervals span the full month. Daily predictor features use the mean of observations actually present and available for each completed month; this does not certify complete business-day coverage. Unsupported source frequencies and withdrawn observations fail closed. No latest-vintage fallback exists.
# 
# SEC USD facts retain exact fiscal start/end dates, filing dates, accession versions and tag priority. Only directly reported 70–110-day quarterly durations are supported, including off-calendar and 53-week calendars. Q4 is absent when no direct quarterly fact exists; annual-minus-YTD derivation is not implemented.
# 
# A provider date becomes usable the following day at 00:00 UTC. This conservative convention does not invent an intraday release timestamp. Macro and revenue scoring truths are first-disclosed year-over-year changes with genuinely disclosed denominators. Forecast origins strictly precede the target interval. No quarterly target interpolation or forward filling is allowed.

# ### Windowing with lookback lead-in
# 
# An origin t uses X[t+1-lookback:t+1]. Each X row was independently reconstructed at its own origin. The scaler and graph use only the fold training positions of this same causal tensor.
# 
# Training labels must be known by validation start; validation labels must be known by test start. The model, direct ridge baseline, loss normalization and MASE denominator use the same eligible fitting labels. Target conditioning uses only disclosed histories at each origin; insufficient target lags exclude that sample instead of padding or filling target values. Model weights and fitted baseline coefficients are frozen through the test block.

# In[ ]:


abacus_guard()
from torch.utils.data import Dataset, DataLoader


def effective_h_lag(spec, h_lag=0):
    """Nominal display lag only. Actual availability is enforced by known_at."""
    if "lead" not in spec:
        raise ValueError("Explicit target lead metadata required")
    return int(spec["lead"]) - 1

class WindowDataset(Dataset):
    """Causal feature windows and disclosed target conditioning; sparse labels stay sparse."""
    def __init__(self, X, spec, origins, positions, lookback):
        self.X = np.asarray(X, dtype=np.float32)
        self.spec, self.origins = spec, pd.DatetimeIndex(origins)
        self.y, self.node_idx = np.asarray(spec["y"], float), int(spec["node_idx"])
        self.lookback = int(lookback)
        self.ts, self.aux_values = [], {}
        for t in positions:
            if not np.isfinite(self.y[t]):
                continue
            history = disclosed_history(spec, self.origins[t])
            if len(history) < CFG.N_TARGET_LAGS:
                continue
            self.ts.append(int(t))
            self.aux_values[int(t)] = target_aux(spec, self.origins[t], CFG.ANCHOR_K, CFG.N_TARGET_LAGS)

    def _aux(self, t):
        return self.aux_values[t].copy()

    def __len__(self):
        return len(self.ts)

    def __getitem__(self, i):
        t = self.ts[i]
        return (torch.from_numpy(self.X[t+1-self.lookback:t+1]),
                torch.tensor(self.y[t], dtype=torch.float32),
                torch.tensor(self.node_idx, dtype=torch.long), torch.from_numpy(self._aux(t)))


def _fit_apply_scaler(X: np.ndarray, train_end: int) -> np.ndarray:
    """Per-(node, feature) z-score using train-position statistics only (no leakage)."""
    Xtr = X[:train_end]
    mu = np.nanmean(Xtr, axis=0, keepdims=True)
    sd = np.nanstd(Xtr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X - mu) / sd
    return np.nan_to_num(Xs, nan=0.0).astype(np.float32)


def make_fold_datasets(data, fold, lookback, targets=None, h_lag=0):
    validate_temporal_cache(data)
    if h_lag:
        raise ValueError("Shift the complete target spec once; integer-lag purging is unsupported")
    X = _fit_apply_scaler(data["X"], fold["train"][1])
    out = {}
    for name in (targets if targets is not None else data["target_specs"]):
        spec = data["target_specs"][name]
        out[name] = {split: WindowDataset(X, spec, data["time_index"],
                                         fit_positions(data, fold, spec, split, lookback), lookback)
                     for split in ("train", "val", "test")}
    return out

def make_walkforward_folds(n_obs: int, n_folds: int = 4, val: int = 12, test: int = 12,
                           embargo: int = 5, lookback: int = CFG.LOOKBACK,
                           min_train: Optional[int] = None) -> list:
    """Expanding-window, embargoed walk-forward folds as integer position ranges into the time axis.

    Used for the real Colab run so no manual fold-date translation is needed. Each fold: train
    [0, tr_end), a 5-obs embargo gap, then val and test blocks; the train window expands each fold.
    """
    min_train = min_train or max(lookback * 3, n_obs // 3)
    folds = []
    first_test_end = min_train + embargo + val + test
    room = n_obs - first_test_end
    step = max(test, room // max(n_folds - 1, 1)) if room > 0 else test
    for k in range(n_folds):
        tr_end = min_train + k * step
        v0, v1 = tr_end + embargo, tr_end + embargo + val
        t0, t1 = v1, v1 + test
        if t1 > n_obs:
            break
        folds.append({"train": (0, tr_end), "val": (v0, v1), "test": (t0, t1)})
    return folds

# ### Real macro loader — FRED/ALFRED release archive
# 
# The observations endpoint is queried with the full real-time range and explicit pagination. Series metadata determines supported monthly/daily frequency; row count never substitutes for frequency metadata. Earlier origin inputs remain unchanged by later revisions, and new releases update later origins. Archive failures are sanitized to avoid exposing API-key URLs and stop execution.

# In[ ]:


abacus_guard()
def _cyclic_month(idx: pd.DatetimeIndex) -> np.ndarray:
    """A7: sin/cos month-of-year encoding, shape (T, 2)."""
    m = idx.month.values.astype(float)
    return np.stack([np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)], axis=1)


def macro_node_features(events, monthly_index=None):
    if monthly_index is None:
        raise ValueError("Explicit forecast origins and event records required")
    names = list(events.series.unique())
    rates = {"UNRATE", "DFF", "GS10", "DGS2", "T10Y2Y", "BAMLH0A0HYM2"}
    kinds = {sid: ("signed_price" if sid == "DCOILWTICO" else
                   "rate" if sid in rates else "positive_level") for sid in names}
    return causal_node_features(events, monthly_index, names, kinds, events.attrs["frequencies"])

# ### Real revenue loader — SEC EDGAR | WRDS unsupported | none
# 
# Set REVENUE_SOURCE to "sec" with a valid research-contact SEC_USER_AGENT, or explicitly use "none" for macro-only work. SEC companyfacts is decoded without discarding original accessions or changing fiscal intervals. Restatements update future feature snapshots but never replace first-disclosed scoring truth. WRDS requires a tested first-disclosure adapter and currently raises NotImplementedError.

# In[ ]:


abacus_guard()
# --- SEC EDGAR (reference-notebook source; default) ---
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "")   # <-- REPLACE with your own contact email before running (SEC fair-access policy)
SEC_RATE_LIMIT = 0.11    # <= 10 requests/sec (SEC requirement)
REVENUE_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax",
                "SalesRevenueNet", "SalesRevenueGoodsNet"]


def fetch_cik_map():
    import requests
    if not SEC_USER_AGENT or "@" not in SEC_USER_AGENT:
        raise ValueError("Set SEC_USER_AGENT to your research contact before fetching")
    response = requests.get("https://www.sec.gov/files/company_tickers.json",
                            headers={"User-Agent": SEC_USER_AGENT}, timeout=30)
    response.raise_for_status()
    return {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in response.json().values()}

def fetch_revenue_sec(tickers, start, end):
    """Preserve SEC USD facts, fiscal durations, accessions and all release versions."""
    import requests
    import time
    ciks = fetch_cik_map()
    rows = []
    for ticker in tickers:
        if ticker.upper() not in ciks:
            raise ValueError(f"SEC ticker mapping unavailable: {ticker}")
        time.sleep(SEC_RATE_LIMIT)
        response = requests.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{ciks[ticker.upper()]}.json",
            headers={"User-Agent": SEC_USER_AGENT}, timeout=60)
        response.raise_for_status()
        facts = response.json()["facts"].get("us-gaap", {})
        for tag in REVENUE_TAGS:
            for fact in facts.get(tag, {}).get("units", {}).get("USD", []):
                if "start" not in fact or "end" not in fact:
                    continue  # Instant facts cannot represent a quarterly duration.
                if pd.Timestamp(start) <= pd.Timestamp(fact["end"]) <= pd.Timestamp(end):
                    rows.append(dict(series=ticker, tag=tag, **{key: fact.get(key)
                                for key in ("start", "end", "filed", "val", "accn", "form")}))
    if not rows:
        raise ValueError("SEC source returned no revenue facts; no synthetic fallback")
    return fiscal_revenue_events(pd.DataFrame(rows), REVENUE_TAGS)



def build_revenue_frame(start, end):
    if CFG.REVENUE_SOURCE == "none":
        return pd.DataFrame(columns=EVENT_COLUMNS)
    if CFG.REVENUE_SOURCE == "wrds":
        raise NotImplementedError("WRDS needs a tested first-disclosure adapter; rdq is not a version archive")
    if CFG.REVENUE_SOURCE != "sec":
        raise ValueError("Unsupported revenue source")
    return fetch_revenue_sec(CFG.REVENUE_UNIVERSE, start, end)


def revenue_node_features(events, monthly_index, filed_q=None):
    if filed_q is not None:
        raise ValueError("Legacy calendarized revenue/filing frames are unsupported")
    names = list(events.series.unique())
    return causal_node_features(events, monthly_index, names,
                                {n: "positive_level" for n in names},
                                {n: "fiscal_quarter" for n in names}), names

def build_real_cache():
    """Build genuine release-event inputs; source access failures stop this run."""
    if ABACUS_WORKFLOW == "csv_source_review":
        abacus_guard()
        _expected, _store, _source = _abacus_read_csv_source(
            ABACUS_DATA_ROOT, ABACUS_CSV_PURPOSE, ABACUS_CSV_SNAPSHOT_ID)
        if isinstance(_source, SnapshotAbsent):
            raise RuntimeError("CSV_SOURCE_MISSING: no compatible local CSV snapshot")
        raise RuntimeError("CSV_DERIVATION_PENDING: validated source is not a legacy tensor cache")
    if CFG.PIT_VINTAGE_MODE != "per_origin_asof":
        raise ValueError("Only per_origin_asof release reconstruction is supported")
    index = pd.date_range(CFG.DATE_START, CFG.DATE_END, freq="ME")
    macro = build_macro_frame(CFG.MACRO_NODES, CFG.DATE_START, CFG.DATE_END)
    names = list(CFG.MACRO_NODES)
    classes = ["macro"] * len(names)
    rates = {"UNRATE", "DFF", "GS10", "DGS2", "T10Y2Y", "BAMLH0A0HYM2"}
    kinds = {sid: ("signed_price" if sid == "DCOILWTICO" else "rate" if sid in rates
                   else "positive_level") for sid in names}
    freq = macro.attrs["frequencies"].copy()
    specs = {}
    for target in CFG.MACRO_TARGETS:
        if freq.get(target) != "M":
            raise ValueError(f"Monthly target required: {target}")
        specs[target] = monthly_targets(macro, index, target, kinds[target])
        specs[target]["node_idx"] = names.index(target)
    revenue = build_revenue_frame(CFG.DATE_START, CFG.DATE_END)
    events = macro
    if not revenue.empty:
        events = validate_events(pd.concat([macro, revenue], ignore_index=True))
        for firm in revenue.series.unique():
            spec = revenue_targets(revenue, index, firm)
            spec.update(node_idx=len(names), frequency="fiscal_quarter", units="fraction")
            specs[firm] = spec
            names.append(firm)
            classes.append("corp")
            freq[firm], kinds[firm] = "fiscal_quarter", "positive_level"
    X = causal_node_features(events, index, names, kinds, freq)
    data = dict(X=X, time_index=index, monthly_index=index, node_names=names,
                node_class=classes, target_specs=specs, source_events=events,
                source_frequencies=freq, source_kinds=kinds, folds=[], n_relations=4,
                edge_index=torch.empty((2, 0), dtype=torch.long),
                edge_type=torch.empty(0, dtype=torch.long),
                temporal_schema=TEMPORAL_SCHEMA, feature_policy="per_origin_asof",
                source_precision="date-only; usable following UTC day",
                daily_aggregation="mean of available observations in completed months")
    validate_temporal_cache(data)
    return data

def attach_fold_vintages(data, folds):
    """One causal origin-by-origin tensor is shared by every fold."""
    validate_temporal_cache(data)
    if CFG.PIT_VINTAGE_MODE != "per_origin_asof" or any("X_vintage" in f for f in folds):
        raise ValueError("Obsolete fold snapshot protocol; rebuild using source event histories")
    return folds

# ### P1 gate — build fold datasets and prove no empty val/test windows
# 
# Under `QUICK_CHECK` this windows the synthetic cache; on Colab it will window the real
# cache built above. The critical invariant — no empty val/test datasets from a dropped
# lead-in — is asserted explicitly for the dense targets.

# In[ ]:


if ABACUS_WORKFLOW == "csv_source_review":
    abacus_guard()
    _expected, _store, _source = _abacus_read_csv_source(
        ABACUS_DATA_ROOT, ABACUS_CSV_PURPOSE, ABACUS_CSV_SNAPSHOT_ID)
    if isinstance(_source, SnapshotAbsent):
        raise RuntimeError("CSV_SOURCE_MISSING: no compatible local CSV snapshot")
    raise RuntimeError("CSV_DERIVATION_PENDING: validated source is not a legacy tensor cache")
abacus_guard()
if not CFG.QUICK_CHECK and DATA is None:
    # build-once / load-thereafter (see Appendix A)
    if cache_is_fresh(_cfg_subset) and cache_load("real") is not None:
        DATA = cache_load("real")
        print("Loaded real cache from disk.")
    else:
        DATA = build_real_cache()
        cache_save("real", DATA)
        write_manifest({"real": {"shape": list(DATA["X"].shape), "note": "real FRED/SEC cache"}},
                       _cfg_subset)
        print("Built + cached real dataset.")
    DATA["folds"] = DATA.get("folds") or []   # real folds are date-derived; set on Colab run

if CFG.QUICK_CHECK:
    fold0 = DATA["folds"][0]
    fds = make_fold_datasets(DATA, fold0, lookback=CFG.LOOKBACK)
    for name, splits in fds.items():
        sizes = {s: len(ds) for s, ds in splits.items()}
        print(f"{name:12s} -> {sizes}")
    # dense macro targets must have non-empty train/val/test (lead-in preserved)
    for name in ("cpi", "macro_extra"):
        for split in ("train", "val", "test"):
            assert len(fds[name][split]) > 0, f"empty {split} for {name} (lead-in dropped!)"
    # shape check on one sample (window, y, node_idx, aux)
    w, y, nidx, aux = fds["cpi"]["train"][0]
    assert w.shape == (CFG.LOOKBACK, DATA["X"].shape[1], DATA["X"].shape[2])
    assert aux.shape == (1 + CFG.N_TARGET_LAGS,) and torch.isfinite(aux).all()
    print("P1 gate OK — window shape", tuple(w.shape), "| aux (anchor+lags)", tuple(aux.shape),
          "| no empty val/test on dense targets")

# ## P2 — Training-only graph estimation
# 
# The graph architecture is unchanged. Edges are estimated from the same causal feature tensor used by the scaler and model, restricted to training positions. Granger screens and fallback correlations are exploratory predictive graph-construction heuristics. Repeated publication-state features do not create independent quarterly observations; their screening p-values do not establish structural causality or validated corporate relationships.

# In[ ]:


abacus_guard()
from scipy import stats as _sps


def adf_stationary(series: np.ndarray, alpha: float = CFG.ADF_ALPHA) -> bool:
    """ADF stationarity test (A5). Uses statsmodels when present; else assume stationary."""
    s = np.asarray(series, dtype=float)
    s = s[np.isfinite(s)]
    if s.size < 12:
        return True
    if HAS_STATSMODELS:
        try:
            from statsmodels.tsa.stattools import adfuller
            return adfuller(s, autolag="AIC")[1] < alpha
        except Exception:
            return True
    return True   # QUICK_CHECK: skip differencing decision (documented)


def _prep_series(x: np.ndarray) -> np.ndarray:
    """Difference a series once if it fails the ADF stationarity screen (A5). Non-finite-safe:
    real FRED levels have leading NaN (staggered series start dates) + occasional inf; drop them
    before ADF/diff so downstream lstsq never sees NaN (else 'SVD did not converge')."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8:
        return x
    return np.diff(x) if not adf_stationary(x) else x


def granger_f_pvalue(cause: np.ndarray, effect: np.ndarray,
                     maxlag: int = CFG.GRANGER_MAXLAG, ic: str = CFG.GRANGER_IC):
    """Pairwise Granger F-test in NumPy/SciPy: does `cause` help predict `effect`?

    Lag order chosen by BIC (A5) on the unrestricted model. Returns (p_value, lag). Equivalent
    to statsmodels grangercausalitytests ssr_ftest but dependency-free for the QUICK_CHECK path.
    """
    # pairwise-complete alignment FIRST: real FRED series start on different dates, so drop any
    # time step where either series is non-finite (keeps the two aligned in calendar time) before
    # the ADF/diff transform. Without this, leading NaN reach np.linalg.lstsq -> "SVD did not converge".
    xa = np.asarray(cause, dtype=float)
    ya = np.asarray(effect, dtype=float)
    n0 = min(len(xa), len(ya))
    xa, ya = xa[-n0:], ya[-n0:]
    xa = np.where(np.isfinite(xa), xa, np.nan)
    ya = np.where(np.isfinite(ya), ya, np.nan)
    m = np.isfinite(xa) & np.isfinite(ya)
    # keep only the contiguous finite span (interior gaps would misalign lags)
    if m.size > 0 and m.any():
        first_finite = np.where(m)[0][0]
        last_finite = np.where(m)[0][-1]
        m_trimmed = m[first_finite:last_finite+1]
        if not m_trimmed.all():  # interior gaps remain
            return 1.0, 1
        xa, ya = xa[first_finite:last_finite+1], ya[first_finite:last_finite+1]
    else:
        xa, ya = xa[m], ya[m]
    x = _prep_series(xa)
    y = _prep_series(ya)
    n0 = min(len(x), len(y))
    if n0 < 3 * 1 + 4:
        return 1.0, 1
    x, y = x[-n0:], y[-n0:]
    best = (1.0, 1, np.inf)   # (pval, lag, bic)
    for L in range(1, maxlag + 1):
        n = n0 - L
        if n < 3 * L + 4:
            continue
        Yv = y[L:]
        # design matrices: const + own lags (restricted) [+ cause lags (unrestricted)]
        own = np.column_stack([y[L - k: L - k + n] for k in range(1, L + 1)])
        cau = np.column_stack([x[L - k: L - k + n] for k in range(1, L + 1)])
        Xr = np.column_stack([np.ones(n), own])
        Xu = np.column_stack([np.ones(n), own, cau])
        try:
            br, *_ = np.linalg.lstsq(Xr, Yv, rcond=None)
            bu, *_ = np.linalg.lstsq(Xu, Yv, rcond=None)
        except np.linalg.LinAlgError:
            continue
        rss_r = float(np.sum((Yv - Xr @ br) ** 2))
        rss_u = float(np.sum((Yv - Xu @ bu) ** 2)) + 1e-12
        df_u = n - Xu.shape[1]
        if df_u <= 0:
            continue
        F = ((rss_r - rss_u) / L) / (rss_u / df_u)
        p = float(1.0 - _sps.f.cdf(F, L, df_u)) if F > 0 else 1.0
        bic = n * math.log(rss_u / n) + Xu.shape[1] * math.log(n)
        if bic < best[2]:
            best = (p, L, bic)
    return best[0], best[1]


def fdr_bh(pvals: np.ndarray, q: float = CFG.FDR_Q) -> np.ndarray:
    """Benjamini–Hochberg FDR: boolean reject mask at level q (A5)."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    thresh = q * (np.arange(1, n + 1) / n)
    passed = p[order] <= thresh
    if not passed.any():
        return np.zeros(n, dtype=bool)
    crit = p[order][np.where(passed)[0].max()]
    return p <= crit

# ### Assemble the per-fold graph
# 
# Macro/macro and macro/corporate screens and corporate correlations use only causal training rows. Relation flags and the documented correlation fallback remain architecture choices. Repeated monthly filing-state inputs are not interpreted as independent fiscal evidence.

# In[ ]:


abacus_guard()
REL = {"mm": 0, "mc": 1, "cc": 2}


def _spearman_corp_edges(series_df: pd.DataFrame, corp_names, q: float = CFG.SPEARMAN_Q):
    """Corp↔corp edges from Spearman co-movement, keep top-(1-q) |rho|. (build/08:731)"""
    if len(corp_names) < 2:
        return []
    corr = series_df[corp_names].corr(method="spearman").abs().values
    iu = np.triu_indices(len(corp_names), k=1)
    vals = corr[iu]
    if vals.size == 0 or not np.isfinite(vals).any():
        return []
    thr = np.nanquantile(vals, q)
    edges = []
    for a, b in zip(*iu):
        if np.isfinite(corr[a, b]) and corr[a, b] >= thr:
            edges += [(corp_names[a], corp_names[b], REL["cc"], corr[a, b]),
                      (corp_names[b], corp_names[a], REL["cc"], corr[a, b])]
    return edges


def build_fold_edges(data: dict, fold: dict) -> tuple:
    """Rebuild the heterogeneous graph on TRAIN positions only (B5). -> (edge_index, edge_type, edge_weight)."""
    tr_end = fold["train"][1]
    node_names = data["node_names"]
    node_class = data["node_class"]
    name2idx = {n: i for i, n in enumerate(node_names)}
    macro = [n for n, c in zip(node_names, node_class) if c == "macro"]
    corp = [n for n, c in zip(node_names, node_class) if c == "corp"]
    # node "level" series (feature 0), train slice only. Scrub inf -> NaN so the Spearman/corr
    # paths are non-finite-safe (Granger handles NaN pairwise-complete internally).
    lvl = pd.DataFrame(data["X"][:tr_end, :, 0], columns=node_names).replace([np.inf, -np.inf], np.nan)
    # early/late train split for macro->corp: earlier half builds (FDR), later half validates
    oos = max(tr_end // 2, CFG.GRANGER_MAXLAG + 4)

    edges = []
    # Each relation family is gated by CFG.EDGE_TYPES (the Modular Ablated Build knob):
    # V1 runs "mm" only, V2 adds "mc", V3+ adds "cc". Same construction code either way.
    # macro<->macro Granger network
    if "mm" in CFG.EDGE_TYPES:
        macro_p = []
        for a in macro:
            for b in macro:
                if a == b:
                    continue
                p, _ = granger_f_pvalue(lvl[a].values, lvl[b].values)
                macro_p.append((a, b, p))
        if macro_p:
            rej = fdr_bh(np.array([p for *_, p in macro_p]))
            for (a, b, p), keep in zip(macro_p, rej):
                if keep:
                    edges.append((a, b, REL["mm"], 1.0 - p))
    # macro->corp Granger build/validate split (A5)
    # the "later half validates" step —
    # build on the early half under FDR, keep an edge only if it also validates on the later half
    if "mc" in CFG.EDGE_TYPES:
        mc_p = []
        for a in macro:
            for b in corp:
                p, _ = granger_f_pvalue(lvl[a].values[:oos], lvl[b].values[:oos])
                mc_p.append((a, b, p))
        if mc_p:
            rej = fdr_bh(np.array([p for *_, p in mc_p]))
            for (a, b, p), keep in zip(mc_p, rej):
                if keep:
                    p2, _ = granger_f_pvalue(lvl[a].values[oos:], lvl[b].values[oos:])
                    if p2 < 0.10:                    # validation gate on the held-out later half
                        edges.append((a, b, REL["mc"], 1.0 - p))
    # corp<->corp Spearman on YoY growth over the trailing window (not trending raw levels).
    # `* 3` is a FREQUENCY CONVERSION: SPEARMAN_WINDOW is in quarters, the grid is monthly
    # with quarterly publication states: 60 monthly rows do not establish 20 independent
    # observations. These correlations are exploratory graph weights, not fiscal inference.
    if "cc" in CFG.EDGE_TYPES:
        chg = pd.DataFrame(data["X"][:tr_end, :, 1], columns=node_names).replace([np.inf, -np.inf], np.nan)
        edges += _spearman_corp_edges(chg.tail(CFG.SPEARMAN_WINDOW * 3), corp)

    # fallback: never ship an empty graph (flagged; counted for the run ledger)
    if len(edges) == 0 and len(node_names) > 1:
        print("  note: conservative screens empty -> top-k correlation fallback graph")
        globals()["_GRAPH_FALLBACK_FOLDS"] = globals().get("_GRAPH_FALLBACK_FOLDS", 0) + 1
        c = lvl.corr().abs().values.copy()   # .copy(): pandas can hand back a read-only buffer
        # NaN (not 0.0) on the diagonal: a finite diagonal defeats the isfinite guard below
        # and lets an all-NaN row select ITSELF (spurious self-loop) via nanargmax
        np.fill_diagonal(c, np.nan)
        for i in range(len(node_names)):
            if not np.isfinite(c[i]).any():        # series absent in this fold -> no partner
                continue
            j = int(np.nanargmax(c[i]))
            # explicit three-class (mm/cc/mc)
            ci, cj = node_class[i], node_class[j]
            if ci == "macro" and cj == "macro":
                rel_name = "mm"
            elif ci == "corp" and cj == "corp":
                rel_name = "cc"
            else:
                rel_name = "mc"
            if rel_name not in CFG.EDGE_TYPES:   # the fallback honours the version's edge scope
                continue
            edges.append((node_names[i], node_names[j], REL[rel_name], float(c[i, j])))

    src = [name2idx[a] for a, b, r, w in edges]
    dst = [name2idx[b] for a, b, r, w in edges]
    etype = [r for a, b, r, w in edges]
    ew = [w for a, b, r, w in edges]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_type = torch.tensor(etype, dtype=torch.long)
    edge_weight = torch.tensor(ew, dtype=torch.float32)
    return edge_index, edge_type, edge_weight

# ### P2 gate — build the fold graph and check format + survivor counts

# In[ ]:


abacus_guard()
if CFG.QUICK_CHECK:
    ei, et, ew = build_fold_edges(DATA, DATA["folds"][0])
    assert ei.shape[0] == 2 and ei.shape[1] == et.shape[0] == ew.shape[0]
    counts = {name: int((et == r).sum().item()) for name, r in REL.items()}
    print(f"P2 gate OK — E={ei.shape[1]} edges | by relation {counts} "
          f"| built on train-only positions (no leakage)")

# ## P3 — The unified heterogeneous multi-task ST-GNN
# 
# **Goal.** One model class: a causal temporal encoder produces a per-node embedding from its
# lookback window; a heterogeneous graph-attention layer mixes information along the P2 edges;
# per-target MLP heads read out a forecast **as a correction to a classical anchor**. Multi-task
# training uses a **masked loss** — each batch trains one target on its node — so the joint model
# and any single-task model are the *same object* with a different mask. This makes H4 (joint vs
# single) and H3 (edge ablations) valid by construction.
# 
# **Residual anchor head.** At h=1 a YoY target is ~90%
# own-persistence, so a from-scratch network spends its entire capacity re-learning what a
# trailing mean already knows. Instead the model predicts `ŷ = anchor + correction`: the anchor is the **pre-registered
# Atkeson–Ohanian trailing mean** (`rw_ao`, fixed a priori to avoid anchor-shopping), the
# correction head is **zero-initialised** so every model starts exactly at the classical floor
# (Smyl 2020 ES-RNN, the M4-winner pattern), and the head also receives the target's last
# `N_TARGET_LAGS` realised values directly (a skip past the graph bottleneck, for magnitude
# calibration). H2 then tests the right question: does the graph carry *incremental*
# information over the anchor?
# 
# **Assumptions & design choices (with sources).**
# - **A1 — capacity matched to sample size.** `D_HIDDEN=16`, `N_HEADS=1` (single-digit-k params
#   on ~200 samples). Small-N heterogeneous graphs need low per-relation capacity (HGT, Hu et
#   al. 2020; R-GAT, Busbridge et al. 2019; M4 small-sample guidance, Makridakis et al. 2018).
#   `TCN_DILATIONS=(1,2,4,8)` with **causal left-padding** gives a receptive field of 16 ≥ the
#   12-month window, and the final readout position sees true history rather than right-side
#   zero padding.
# - **A2 — attention variant switch** `CFG.ATTN ∈ {rgat, gat}`: `rgat` keeps per-relation
#   matrices; `gat` shares one matrix (fewer params) — kept as an ablation because a `gat` win
#   means heterogeneity was not load-bearing.
# - **A3 — temporal encoder switch** `CFG.ENCODER ∈ {tcn, gru, linear}`: is the heavy dilated
#   TCN justified at n≈200, or does a GRU/linear encoder match it (Liu et al. 2023)?
# - **A8 — graph-mode switch** `CFG.GRAPH_MODE ∈ {fixed, learned, random, none}`: the graph must
#   be *proven*, not assumed (learned = MTGNN/GTS-style top-k; random = degree rewire; none =
#   node-MLP). Drives the H3 ablation in P5.
# 
# **Tradeoffs / limitations.** Attention is not automatically importance (validated in P5 via
# permutation and Granger agreement). The `learned` graph selects edges by top-k on a learnable
# score matrix (structure selection is non-differentiable); it runs and trains but is a scaffold
# for the full GTS/MTGNN treatment on Colab. Run-to-run variance is handled by a **seed ensemble**:
# every reported ST-GNN number is the mean prediction of `N_SEEDS` independently seeded trainings
# (per-seed spread reported alongside) — small-sample DL variance is a first-order error term at
# n≈200.

# In[ ]:


abacus_guard()
from torch_geometric.nn import RGATConv, GATConv
import networkx as nx


class TemporalEncoder(nn.Module):
    """Per-node temporal encoder: (num, L, F) -> (num, H). One of {tcn, gru, linear} (A3)."""

    def __init__(self, in_feats: int, hidden: int, lookback: int,
                 kind: str = "tcn", dilations=CFG.TCN_DILATIONS, dropout: float = CFG.DROPOUT):
        super().__init__()
        self.kind = kind
        if kind == "tcn":
            layers, ch = [], in_feats
            for d in dilations:
                # CAUSAL conv — left-pad only, so the last position reads true history
                # (symmetric padding would convolve right-side zeros into the most recent,
                # most informative month). Dilations (1,2,4,8) -> receptive field 16 >= LOOKBACK.
                layers += [nn.ConstantPad1d((d, 0), 0.0),
                           nn.Conv1d(ch, hidden, kernel_size=2, dilation=d, padding=0),
                           nn.ReLU(), nn.Dropout(dropout)]
                ch = hidden
            self.net = nn.Sequential(*layers)
        elif kind == "gru":
            self.net = nn.GRU(in_feats, hidden, batch_first=True)
        elif kind == "linear":
            self.net = nn.Linear(in_feats * lookback, hidden)
        else:
            raise ValueError(kind)
        self.lookback = lookback

    def forward(self, x):                       # x: (num, L, F)
        if self.kind == "tcn":
            h = self.net(x.transpose(1, 2))     # (num, H, L')
            return h[:, :, -1]                  # last step -> (num, H)
        if self.kind == "gru":
            _, h = self.net(x)                  # h: (1, num, H)
            return h.squeeze(0)
        return self.net(x.reshape(x.size(0), -1))   # linear


class LearnedAdjacency(nn.Module):
    """MTGNN/GTS-style learned graph: top-k per node from a learnable score matrix (A8=learned)."""

    def __init__(self, n_nodes: int, dim: int = 8, k: int = 4):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(n_nodes, dim) * 0.1)
        self.k = min(k, n_nodes - 1)

    def forward(self, device):
        scores = self.emb @ self.emb.t()
        scores.fill_diagonal_(-1e9)
        idx = torch.topk(scores, self.k, dim=1).indices          # (N, k)  on scores.device
        src = torch.arange(scores.size(0), device=scores.device).repeat_interleave(self.k)
        dst = idx.reshape(-1)
        ei = torch.stack([src, dst]).to(device)                  # both on scores.device -> device
        et = torch.zeros(ei.size(1), dtype=torch.long, device=device)
        return ei, et


def apply_graph_mode(mode: str, ei: torch.Tensor, et: torch.Tensor, n_nodes: int, seed=CFG.SEED):
    """Resolve fixed/none/random edges (learned is handled inside the model). (A8)"""
    if mode in ("fixed", "learned"):
        return ei, et
    if mode == "none":
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.long)
    if mode == "random":
        E = ei.shape[1]
        if E == 0:
            return ei, et
        g = nx.DiGraph()
        g.add_nodes_from(range(n_nodes))
        g.add_edges_from(zip(ei[0].tolist(), ei[1].tolist()))
        try:
            g = nx.double_edge_swap(g.to_undirected(), nswap=max(E, 2), max_tries=E * 20, seed=seed).to_directed()
        except Exception:
            pass
        es = list(g.edges())[:E] or [(0, min(1, n_nodes - 1))]
        rei = torch.tensor(list(zip(*es)), dtype=torch.long)
        # resample relation types preserving distribution (part of the randomized null)
        g_sample = torch.Generator().manual_seed(seed)
        ret = et[torch.randint(0, et.numel(), (rei.shape[1],), generator=g_sample)] if et.numel() else torch.zeros(rei.shape[1], dtype=torch.long)
        return rei, ret
    raise ValueError(mode)


class UnifiedSTGNN(nn.Module):
    """Temporal encoder -> heterogeneous graph attention -> per-target MLP heads (masked multi-task).

    Lifted & refactored from build/09_unified_backbone.py:623 AbacusSTGNN_UNIFIED, with the A1/A2/
    A3/A8 switches added. Single-task = call forward with one target's node index (a restricted mask).
    """

    def __init__(self, in_feats, n_nodes, target_names, lookback=CFG.LOOKBACK,
                 hidden=CFG.D_HIDDEN, n_heads=CFG.N_HEADS, n_relations=4,
                 dropout=CFG.DROPOUT, encoder=CFG.ENCODER, attn=CFG.ATTN, graph_mode=CFG.GRAPH_MODE):
        super().__init__()
        self.n_nodes, self.graph_mode, self.attn = n_nodes, graph_mode, attn
        self.encoder = TemporalEncoder(in_feats, hidden, lookback, encoder, dropout=dropout)
        if attn == "rgat":
            self.g1 = RGATConv(hidden, hidden, num_relations=n_relations, heads=n_heads, concat=False, dropout=dropout)
            self.g2 = RGATConv(hidden, hidden, num_relations=n_relations, heads=n_heads, concat=False, dropout=dropout)
        elif attn == "gat":
            self.g1 = GATConv(hidden, hidden, heads=n_heads, concat=False, dropout=dropout, add_self_loops=True)
            self.g2 = GATConv(hidden, hidden, heads=n_heads, concat=False, dropout=dropout, add_self_loops=True)
        else:
            raise ValueError(attn)
        self.no_graph = nn.Linear(hidden, hidden)          # used when graph is empty (mode=none)
        self.learned = LearnedAdjacency(n_nodes) if graph_mode == "learned" else None
        # residual anchor head: heads take [node embedding | anchor | target lags] and emit a
        # CORRECTION to the rw_ao anchor (added in model_predict_head). The final layer is
        # zero-initialised so every model starts EXACTLY at the classical anchor floor
        # (Smyl 2020 ES-RNN pattern) — training can only move away from it if the network
        # carries incremental information.
        aux_dim = 1 + CFG.N_TARGET_LAGS
        self.heads = nn.ModuleDict({
            t: nn.Sequential(nn.Linear(hidden + aux_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                             nn.Linear(hidden, 1))
            for t in target_names
        })
        for head in self.heads.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _batch_edges(self, ei, et, B, device):
        if ei.numel() == 0:
            return ei.to(device), et.to(device)
        eis = torch.cat([ei + b * self.n_nodes for b in range(B)], dim=1)
        ets = et.repeat(B)
        return eis.to(device), ets.to(device)

    def _conv(self, layer, h, ei, et):
        if self.attn == "rgat":
            return layer(h, ei, et)
        return layer(h, ei)

# The forward pass reshapes the batched window `(B, L, N, F)` into per-node sequences, encodes,
# runs graph attention (or bypasses it when the graph is empty), and reads out the active
# target's node embedding. `model_predict_head` then forms the prediction as
# **anchor + head(embedding ⊕ aux)** — the residual anchor head. Attention weights are
# optionally returned for the P5 validation.

# In[ ]:


abacus_guard()
def _forward_impl(self, window, ei, et, node_idx, return_attention=False):
    B, L, N, F = window.shape
    device = window.device
    seqs = window.permute(0, 2, 1, 3).reshape(B * N, L, F)      # (B*N, L, F)
    h = self.encoder(seqs)                                       # (B*N, H)

    if self.graph_mode == "learned":
        ei, et = self.learned(device)
    bei, bet = self._batch_edges(ei, et, B, device)

    attn = None
    if bei.numel() == 0:                                        # graph_mode == none (or empty)
        h = torch.relu(self.no_graph(h))
    else:
        h = torch.relu(self._conv(self.g1, h, bei, bet))
        if return_attention and self.attn in ("rgat", "gat"):
            # rgat passes edge_type; gat does not
            if self.attn == "rgat":
                out = self.g2(h, bei, bet, return_attention_weights=True)
            else:  # gat
                out = self.g2(h, bei, return_attention_weights=True)
            h, attn = out[0], out[1]
        else:
            h = self._conv(self.g2, h, bei, bet)
    h = h.reshape(B, N, -1)[:, node_idx, :]                     # (B, H) target node
    # active target key is inferred by node_idx -> head lookup handled by caller
    pred = h
    if return_attention:
        return pred, attn
    return pred


UnifiedSTGNN.forward = _forward_impl


def model_predict_head(model, window, ei, et, node_idx, target_name, aux=None):
    """Encode+graph, then the target's head emits a CORRECTION added to the anchor.

    aux = [anchor, lag_1..lag_k] from WindowDataset; the head sees the embedding plus aux
    (the skip connection) and its zero-initialised output is added to aux[:, 0] (the rw_ao
    anchor), so prediction = anchor + learned correction."""
    h = model(window, ei, et, node_idx)                        # (B, H)
    if aux is None:                                            # defensive: anchorless fallback
        aux = torch.zeros(h.size(0), 1 + CFG.N_TARGET_LAGS, device=h.device)
    correction = model.heads[target_name](torch.cat([h, aux], dim=-1)).squeeze(-1)
    return aux[:, 0] + correction

# ### Training loop — masked multi-task with early stopping (seeded)
# 
# Each step draws a batch for one target and back-propagates its MSE on that target's node (the
# mask). Validation loss is summed across targets; we keep the best-val checkpoint. Each target's loss
# is normalized by its train-set label variance, so revenue-scale targets no
# longer dominate the joint gradient or checkpoint selection; the same normalization applies to
# single-task runs, keeping H4 apples-to-apples. Lifted from
# `build/09_unified_backbone.py:961` `train_unified_one_fold` (grad-clip, empty-window guard),
# now seeded and with the A6 optional L1-attention penalty.

# In[ ]:


abacus_guard()
def train_unified(model, fold_ds, edges, target_names, epochs=40, patience=8,
                  batch_size=16, lr=1e-3, verbose=False, seed=CFG.SEED):
    """Train the (multi-task) model on one fold. Returns (best_state, history)."""
    set_seed(seed)
    ei, et = edges
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.MSELoss()
    # seeded generator for DataLoader shuffle
    gen = torch.Generator().manual_seed(seed)
    loaders = {t: DataLoader(fold_ds[t]["train"], batch_size=batch_size, shuffle=True, generator=gen)
               for t in target_names if len(fold_ds[t]["train"]) > 0}
    if not loaders:
        warnings.warn("no non-empty train sets; skipping fold")
        return None, {}
    # per-target inverse-variance loss normalization — targets live on very different scales
    # (CPI YoY ~0.02 vs revenue growth ~0.2), and raw-MSE summation would let large-scale
    # targets dominate the joint gradient and best-val selection. Normalizing by each target's
    # TRAIN-set label variance (a per-fold constant) puts targets on equal footing; applied
    # identically to single-task runs so H4 stays apples-to-apples.
    tvar = {}
    for t in loaders:
        ds = fold_ds[t]["train"]
        ys = np.asarray(ds.y, dtype=float)[ds.ts]
        v = float(np.nanvar(ys))
        tvar[t] = v if np.isfinite(v) and v > 1e-12 else 1.0
    best_val, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(epochs):
        model.train()
        for t, loader in loaders.items():
            nidx = fold_ds[t]["train"].node_idx
            for w, y, _, aux in loader:
                w, y, aux = w.to(DEVICE), y.to(DEVICE), aux.to(DEVICE)
                opt.zero_grad()
                pred = model_predict_head(model, w, ei, et, nidx, t, aux)
                loss = lossf(pred, y) / tvar[t]      # scale-balanced (inverse-variance)
                if CFG.L1_ATTN > 0:
                    loss = loss + CFG.L1_ATTN * sum(p.abs().mean() for p in model.g1.parameters())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        # validation
        model.eval()
        vtot, vn = 0.0, 0
        with torch.no_grad():
            for t in loaders:
                vds = fold_ds[t]["val"]
                if len(vds) == 0:
                    continue
                nidx = vds.node_idx
                for w, y, _, aux in DataLoader(vds, batch_size=batch_size):
                    w, y, aux = w.to(DEVICE), y.to(DEVICE), aux.to(DEVICE)
                    vtot += (lossf(model_predict_head(model, w, ei, et, nidx, t, aux), y).item()
                             / tvar[t]) * len(y)     # scale-balanced val too
                    vn += len(y)
        # empty validation -> inf (a 0 would freeze best-val selection)
        if vn == 0:
            import warnings
            warnings.warn("no validation samples in this epoch; setting vloss=inf")
            vloss = float("inf")
        else:
            vloss = vtot / vn
        hist.append(vloss)
        if vloss < best_val:
            best_val, bad = vloss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"val": hist, "best_val": best_val}


def predict_target(model, ds, edges, target_name):
    """Test-set predictions for one target -> (y_true, y_pred) numpy arrays."""
    ei, et = edges
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for w, y, _, aux in DataLoader(ds, batch_size=32):
            w, aux = w.to(DEVICE), aux.to(DEVICE)
            ps.append(model_predict_head(model, w, ei, et, ds.node_idx, target_name, aux).cpu().numpy())
            ys.append(y.numpy())
    if not ys:
        return np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(ps)

# ### P3 gate — instantiate at every graph-mode, train the mask on synthetic (the green floor)

# In[ ]:


abacus_guard()
if CFG.QUICK_CHECK:
    set_seed(CFG.SEED)
    fold0 = DATA["folds"][0]
    fds = make_fold_datasets(DATA, fold0, lookback=CFG.LOOKBACK)
    F_in = DATA["X"].shape[2]
    tgts = ["cpi", "macro_extra"]              # dense targets for the smoke train

    # (1) all four graph modes instantiate + forward
    for gm in ("fixed", "learned", "random", "none"):
        ei0, et0, _ = build_fold_edges(DATA, fold0)
        ei0, et0 = apply_graph_mode(gm, ei0, et0, DATA["X"].shape[1])
        m = UnifiedSTGNN(F_in, DATA["X"].shape[1], tgts, n_relations=DATA["n_relations"], graph_mode=gm).to(DEVICE)
        w, y, _, aux = next(iter(DataLoader(fds["cpi"]["train"], batch_size=4)))
        out = model_predict_head(m, w.to(DEVICE), ei0.to(DEVICE), et0.to(DEVICE),
                                 fds["cpi"]["train"].node_idx, "cpi", aux.to(DEVICE))
        assert out.shape == (4,), (gm, out.shape)
    print("P3 gate OK (1/3) — all graph_modes {fixed,learned,random,none} forward -> (B,)")

    # (2) param count is in the shrunk A1 range
    m = UnifiedSTGNN(F_in, DATA["X"].shape[1], tgts, n_relations=DATA["n_relations"])
    n_params = sum(p.numel() for p in m.parameters())
    print(f"P3 gate OK (2/3) — model params = {n_params} (A1 target: a few thousand)")

    # (3) masked multi-task trains 2 epochs; single-task mask (cpi only) trains too (the floor)
    ei0, et0, _ = build_fold_edges(DATA, fold0)
    edges = apply_graph_mode(CFG.GRAPH_MODE, ei0, et0, DATA["X"].shape[1])
    m, hist = train_unified(m, fds, edges, tgts, epochs=2, patience=5, batch_size=8)
    yt, yp = predict_target(m, fds["cpi"]["test"], edges, "cpi")
    assert len(yp) == len(fds["cpi"]["test"]) and np.isfinite(yp).all()
    m_single = UnifiedSTGNN(F_in, DATA["X"].shape[1], ["cpi"], n_relations=DATA["n_relations"])
    m_single, _ = train_unified(m_single, fds, edges, ["cpi"], epochs=2, patience=5, batch_size=8)
    print(f"P3 gate OK (3/3) — multi-task best_val={hist['best_val']:.4f}; "
          f"single-task CPI mask trained ({len(yp)} test preds). GREEN FLOOR.")

# ## P4 — Supported release-aware baselines
# 
# random_walk uses the last disclosed target value. rw_ao uses the last ANCHOR_K disclosed values and exactly matches the ST-GNN residual anchor. seasonal_disclosed requires a genuinely available exact prior-year monthly interval or a unique fiscal match; missing matches produce missing predictions. ridge_direct uses a fixed penalty and the same eligible fitting labels and causal X as the ST-GNN, with historical aux regressors computed at their own origins.
# 
# Monthly YoY CPI fractions at lead 1 additionally use fixed SARIMA (1,0,0)x(1,0,0,12), no trend, minimum 24 consecutive common training outcomes, and XGBoost (50 depth-2 trees, learning rate .05, lambda 1, full sampling, CPU hist, one thread, experiment seed). XGBoost flattens the exact scaled ST-GNN lookback window and target auxiliary vector. No search or early stopping is used; ST-GNN's validation epoch selection is a recorded tuning-budget difference. SARIMA filters first-disclosed histories available at each origin with frozen parameters, then forecasts the exact number of months to the target. Missing/irregular samples and failed fits remain explicitly unavailable. Other targets and leads are unsupported by these two development pilots.
# 
# Legacy AR/Theta/ETS/local-level, VAR/DFM/BVAR/VECM, Lasso/MIDAS, tuned-tree and neural implementations remain unsupported. Version baseline-tier flags do not expand the panel. Fitted parameters remain frozen; origin-known conditioning updates through test.
# 
# Metrics pair forecasts by origin plus exact target interval. Partial seasonal coverage is reported in bench_metrics with the ST-GNN score on the same paired sample; it is excluded from the full-coverage baseline ranking.

# In[ ]:


abacus_guard()
SUPPORTED_BASELINES = ("random_walk", "rw_ao", "seasonal_disclosed", "ridge_direct", "sarima", "xgboost")
UNSUPPORTED_BASELINES = dict.fromkeys(
    ("ar4", "lasso_var", "bvar", "theta", "ets", "local_level",
     "xgb_optuna", "lgbm_optuna", "rf", "var", "dfm", "vecm", "midas",
     "nbeats", "tft", "patchtst"),
    "unsupported: release-aware frozen fitting and irregular forecast timing not implemented")
EXT_RESULTS = []


def run_baselines(data, fold, target_name, fold_idx=0, h_lag=0):
    """Frozen common fitting set; conditioning alone updates at each forecast origin."""
    if h_lag:
        raise ValueError("Shift all label metadata once before baseline dispatch")
    validate_temporal_cache(data)
    spec = data["target_specs"][target_name]
    datasets = make_fold_datasets(data, fold, CFG.LOOKBACK, [target_name])[target_name]
    ts, fit = datasets["test"].ts, datasets["train"].ts
    if not ts:
        return
    values = spec["y"][ts]
    ids = forecast_ids(data, spec, ts)
    history = [disclosed_history(spec, data["time_index"][t]) for t in ts]
    preds = {
        "random_walk": np.array([h.value.iloc[-1] for h in history]),
        "rw_ao": np.array([h.value.tail(CFG.ANCHOR_K).mean() for h in history]),
    }
    seasonal = []
    for t, hist in zip(ts, history):
        start, end = pd.Timestamp(spec["period_start"][t]), pd.Timestamp(spec["period_end"][t])
        if spec.get("frequency") == "monthly":
            match = hist.loc[hist.period_end == end - pd.offsets.MonthEnd(12)]
        else:
            match = hist.loc[(end - hist.period_end).dt.days.between(350, 380)
                             & (start - hist.period_start).dt.days.between(350, 380)]
        if len(match) > 1:
            raise ValueError("Ambiguous fiscal seasonal baseline match")
        seasonal.append(match.value.iloc[0] if len(match) else np.nan)
    preds["seasonal_disclosed"] = np.asarray(seasonal)
    if fit:
        # Standardized causal X is the exact same tensor used by the ST-GNN.
        # Target aux predictors for historical fit rows were computed at THEIR origins.
        X = datasets["train"].X
        def row(t, ds):
            return np.r_[1., X[t].reshape(-1), ds._aux(t)]
        design = np.stack([row(t, datasets["train"]) for t in fit]).astype(float)
        test_design = np.stack([row(t, datasets["test"]) for t in ts]).astype(float)
        mu, sd = design[:, 1:].mean(0), design[:, 1:].std(0)
        sd[sd < 1e-8] = 1.
        design[:, 1:] = (design[:, 1:] - mu) / sd
        test_design[:, 1:] = (test_design[:, 1:] - mu) / sd
        penalty = np.eye(design.shape[1])
        penalty[0, 0] = 0.  # fixed ridge penalty: no temporally unsafe inner CV
        beta = np.linalg.solve(design.T @ design + penalty, design.T @ spec["y"][fit])
        preds["ridge_direct"] = test_design @ beta
    development, statuses = development_baselines(data, fold, spec, datasets, CFG.SEED)
    preds.update(development)
    for name, prediction in preds.items():
        EXT_RESULTS.append(dict(target=target_name, fold=fold_idx, model=name,
                                y_true=values.copy(), y_pred=prediction, ids=ids,
                                fit_positions=list(fit), baseline_status=statuses.get(name, {"status": "completed"}),
                                fit_cutoff=str(data["time_index"][fold["val"][0]]),
                                policy="frozen shared training labels; origin-known conditioning",
                                mase_history=fit_mase_history(data, fold, spec, CFG.LOOKBACK, positions=fit)))

# ### P4 gate — run the dependency-free baselines on the synthetic target

# In[ ]:


abacus_guard()
if CFG.QUICK_CHECK:
    EXT_RESULTS.clear()
    run_baselines(DATA, DATA["folds"][0], "cpi", fold_idx=0)
    ext_df = pd.DataFrame([{**r, "n": len(r["y_true"]),
                            "mase": compute_mase(r["y_true"], r["y_pred"], r["mase_history"])}
                           for r in EXT_RESULTS])
    got = set(ext_df["model"])
    assert {"random_walk", "rw_ao", "ridge_direct"}.issubset(got), got
    print(ext_df[["model", "n", "mase"]].to_string(index=False))
    print(f"P4 gate OK — {len(got)} baselines ran on synthetic: {sorted(got)}")

# ## P5 — Descriptive evaluation and inference limits
# 
# RMSE, MAE, direction-of-change accuracy and training-only MASE are descriptive summaries. MASE uses adjacent exact economic intervals and excludes missing-quarter/month bridges. The denominator uses the model's eligible fitting set. Non-overlapping test blocks and unique forecast identities prevent duplicate fold counts.
# 
# Formal DM, Clark–West, MCS, GW, bootstrap significance, H0–H4 verdicts and cross-firm IC are not executed. Overlapping year-over-year outcomes, sparse fiscal timing and small samples need a separately validated inference design. Retained formula helpers are not evidence that these statistical assumptions hold.

# In[ ]:


abacus_guard()
from scipy.stats import t as _t, norm as _norm, spearmanr


def _hac_var(d, lag):
    """Newey-West HAC variance of the mean of d."""
    n = len(d); dm = d - d.mean()
    g0 = np.dot(dm, dm) / n
    s = g0
    for k in range(1, lag + 1):
        gk = np.dot(dm[k:], dm[:-k]) / n
        s += 2 * (1 - k / (lag + 1)) * gk
    return s / n


def dm_test(e1, e2, h=1, small_sample=True, lag=None):
    """Diebold–Mariano on squared-error loss, with HLN small-sample correction (C1).

    Returns (stat, p_two_sided). e1 = ST-GNN errors, e2 = benchmark errors; negative stat -> e1 better.
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    m = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[m], e2[m]
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    if n < 4:
        return np.nan, np.nan
    # automatic Newey-West lag for overlapping YoY: auto-NW is the
    # primary spec; pass lag=11 for the YoY-overlap sensitivity check.
    if lag is None:
        lag = max(h - 1, int(4 * (n / 100.0) ** (2.0 / 9.0)))
    var_d = _hac_var(d, min(lag, n - 2))
    if var_d <= 0:
        return np.nan, np.nan
    stat = d.mean() / math.sqrt(var_d)
    if small_sample:
        hln = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-9))
        stat *= hln
        p = 2 * (1 - _t.cdf(abs(stat), df=n - 1))
    else:
        p = 2 * (1 - _norm.cdf(abs(stat)))
    return float(stat), float(p)


def clark_west(y, f_small, f_large, lag=None):
    """Clark–West test for nested models (C2). One-sided: is the larger (ST-GNN) better?

    y truth; f_small = nested benchmark forecast; f_large = ST-GNN forecast. Returns (stat, p).
    """
    y, f_small, f_large = map(lambda a: np.asarray(a, float), (y, f_small, f_large))
    m = np.isfinite(y) & np.isfinite(f_small) & np.isfinite(f_large)
    y, f_small, f_large = y[m], f_small[m], f_large[m]
    fhat = (y - f_small) ** 2 - ((y - f_large) ** 2 - (f_small - f_large) ** 2)
    n = len(fhat)
    if n < 4:
        return np.nan, np.nan
    # automatic lag + t-dist for small samples (pass lag=11 for sensitivity)
    if lag is None:
        lag = max(1, int(4 * (n / 100.0) ** (2.0 / 9.0)))
    se = math.sqrt(_hac_var(fhat, min(lag, n - 2)))
    if se <= 0:
        return np.nan, np.nan
    stat = fhat.mean() / se
    return float(stat), float(1 - _t.cdf(stat, df=n - 1))     # one-sided t-dist


def giacomini_white(e1, e2, z):
    """Giacomini–White conditional predictive ability (C6): does skill vary with regime z?"""
    e1, e2, z = map(lambda a: np.asarray(a, float), (e1, e2, z))
    d = e1 ** 2 - e2 ** 2
    X = np.column_stack([np.ones(len(d)), z])
    beta, *_ = np.linalg.lstsq(X, d, rcond=None)
    resid = d - X @ beta
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    cov = xtx_inv @ (X.T @ (X * (resid ** 2)[:, None])) @ xtx_inv    # HC0
    se_z = math.sqrt(max(cov[1, 1], 1e-12))
    stat = beta[1] / se_z
    return float(stat), float(2 * (1 - _norm.cdf(abs(stat))))


def holm_bonferroni(pvals):
    """Holm–Bonferroni step-down adjusted p-values (C3)."""
    p = np.asarray(pvals, float)
    n = p.size
    order = np.argsort(p)
    adj = np.empty(n)
    run = 0.0
    for i, idx in enumerate(order):
        val = (n - i) * p[idx]
        run = max(run, val)
        adj[idx] = min(run, 1.0)
    return adj


def block_bootstrap_rmse_ci(errs, block=4, reps=1000, alpha=0.10, seed=CFG.SEED):
    """Stationary block-bootstrap CI for RMSE (C5)."""
    rng = np.random.default_rng(seed)
    e = np.asarray(errs, float); e = e[np.isfinite(e)]
    n = len(e)
    if n < 3:
        return (np.nan, np.nan)
    stats = []
    for _ in range(reps):
        idx, cur = [], rng.integers(n)
        while len(idx) < n:
            if rng.random() < 1 / block:
                cur = rng.integers(n)
            idx.append(cur); cur = (cur + 1) % n
        stats.append(np.sqrt(np.mean(e[np.array(idx)] ** 2)))
    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))


def information_coefficient(pred_panel, true_panel):
    """Mean cross-sectional rank IC across dates (C7). Inputs shape (dates, firms)."""
    ics = []
    for r_pred, r_true in zip(np.asarray(pred_panel), np.asarray(true_panel)):
        m = np.isfinite(r_pred) & np.isfinite(r_true)
        if m.sum() >= 3:
            ics.append(spearmanr(r_pred[m], r_true[m]).correlation)
    ics = [x for x in ics if np.isfinite(x)]
    if not ics:
        return np.nan, np.nan
    ics = np.array(ics)
    tstat = ics.mean() / (ics.std(ddof=1) / math.sqrt(len(ics)) + 1e-12)
    return float(ics.mean()), float(tstat)


def model_confidence_set(loss_dict, alpha=0.10, reps=1000):
    """Hansen–Lunde–Nason Model Confidence Set (C4): the set of models statistically
    indistinguishable from the best at level alpha. loss_dict: name -> per-observation loss array."""
    from arch.bootstrap import MCS
    # robust frame build: align to common length (baselines may cover different fold counts), scrub
    # inf, drop entirely-NaN models FIRST (real data -> some baselines yield all-NaN preds; without
    # this an all-NaN column nukes every row on dropna), then drop incomplete observations.
    arrs = {n: np.asarray(v, dtype=float) for n, v in loss_dict.items() if np.asarray(v).size}
    if len(arrs) < 2:
        return list(arrs), None
    nmin = min(a.shape[0] for a in arrs.values())
    nmax = max(a.shape[0] for a in arrs.values())
    if nmax > nmin:
        print(f"  note: MCS aligned to shortest loss series ({nmin} obs; longest {nmax})")
    L = (pd.DataFrame({n: a[:nmin] for n, a in arrs.items()})
         .replace([np.inf, -np.inf], np.nan)
         .dropna(axis=1, how="all")        # drop models that are all-NaN (e.g. a baseline that failed)
         .dropna(axis=0, how="any"))       # then drop rows any surviving model is NaN on
    if L.shape[1] < 2 or L.shape[0] < 4:   # guard BEFORE dedup (degenerate frame -> bail out)
        return list(L.columns), None
    # drop duplicate-loss columns (MCS degenerates when models have identical losses).
    # .to_numpy() mask -> positional selection, avoids the "Unalignable boolean Series" index error.
    _ndup = int(L.T.duplicated().sum())
    if _ndup:
        print(f"  note: MCS dropped {_ndup} duplicate-loss column(s)")
    L = L.loc[:, ~L.T.duplicated().to_numpy()]
    if L.shape[1] < 2 or L.shape[0] < 4:
        return list(L.columns), None
    try:
        mcs = MCS(L, size=alpha, reps=reps, seed=CFG.SEED)
        mcs.compute()
        included = [c for c in L.columns if c in set(np.atleast_1d(mcs.included))]
        return (included or list(L.columns)), mcs.pvalues
    except Exception:
        return None, None     # arch MCS is fragile on tiny/degenerate samples (fine on real folds)

# ### Interpretability helpers
# 
# Attention visualizations are descriptive. Agreement with training-derived graph weights is not independent validation, and formal attention/Granger validation is disabled.

# In[ ]:


abacus_guard()
def attention_granger_agreement(model, edges, edge_weight, node_idx, sample_window):
    """C9: Spearman rank agreement between learned attention and the *actual* Granger edge strength.

    edge_weight is the per-edge (1 - Granger p) from build_fold_edges (P2). Returns (rho, n_edges).
    """
    ei, et = edges
    if ei.numel() == 0 or edge_weight is None or len(edge_weight) == 0:
        return np.nan, int(ei.shape[1]) if ei.numel() else 0
    model.eval()
    with torch.no_grad():
        try:
            _, attn = model(sample_window.to(DEVICE), ei.to(DEVICE), et.to(DEVICE), node_idx,
                            return_attention=True)
        except Exception:
            return np.nan, int(ei.shape[1])
    if attn is None:
        return np.nan, int(ei.shape[1])
    _, a_w = attn
    a_w = a_w.detach().cpu().numpy()
    a_w = a_w.mean(axis=1) if a_w.ndim > 1 else a_w
    E = ei.shape[1]                                              # first graph's edges (batch repeats it)
    # NOTE: PyG appends self-loops AFTER the input edges, so a_w[:E] aligns with the input edge
    # order (RGATConv adds no self-loops; GATConv's appended loops land beyond E).
    if a_w.shape[0] < E:
        return np.nan, E                                         # unexpected attention shape
    strength = np.asarray(edge_weight, dtype=float)[:E]          # real Granger strength per edge
    if E < 3:
        return np.nan, E
    r = spearmanr(a_w[:E], strength).correlation
    return (float(r) if np.isfinite(r) else np.nan), E

# ### Hypothesis protocol status
# 
# The historical decision helper below is retained as provenance only and is not called. No H0–H4 statistical verdict is produced. H3 graph ablations and H4 joint/single comparisons remain optional descriptive comparisons with the same architecture and eligible fold data.

# In[ ]:


abacus_guard()
PREREG = [
    dict(H="H1", claim="ST-GNN beats the naive random walk (DM/HLN)",
         test="HLN-DM vs random_walk", rule="two-sided p<0.05 and lower MASE"),
    dict(H="H2", claim="ST-GNN beats the tuned ML/classical bar (Clark-West)",
         test="Clark-West vs best nested benchmark", rule="one-sided p<0.05"),
    dict(H="H3", claim="Graph structure helps (fixed beats none & random)",
         test="edge-ablation RMSE grid", rule="fixed < none and fixed < random"),
    dict(H="H4", claim="Joint multi-task beats single-task (paired)",
         test="paired MASE delta, joint vs single", rule="joint wins on >=2/3 targets"),
]


def decide_protocol(stgnn_err, stgnn_pred, y_true, y_series, bench_errs, bench_preds,
                    ablation_rmse, h4_deltas):
    """Populate the pre-registered table from computed statistics (C10)."""
    rows = []
    for row in PREREG:
        res = "n/a (QUICK_CHECK)" if CFG.QUICK_CHECK else "pending"
        detail = ""
        if row["H"] == "H1" and "random_walk" in bench_errs:
            stat, p = dm_test(stgnn_err, bench_errs["random_walk"])
            detail = f"HLN-DM stat={stat:.2f}, p={p:.3f}"
            # enforce the registered rule's DIRECTION — d = e1^2 - e2^2, so stat<0 means the
            # ST-GNN is better; p<0.05 with stat>0 is a significant LOSS, not a win
            if np.isfinite(p) and p < 0.05:
                res = "reject H0 (ST-GNN better)" if stat < 0 else "reject H0 (ST-GNN worse)"
            else:
                res = "fail to reject"
        elif row["H"] == "H2":
            nested = [b for b in ("lasso_var", "ar4") if b in bench_preds]
            if nested:
                b = nested[0]
                stat, p = clark_west(y_true, bench_preds[b], stgnn_pred)
                # CW's noise adjustment can reject even when the raw errors are WORSE; report
                # the raw MSE ratio and qualify the verdict so this row cannot contradict the
                # MASE table.
                n2 = min(len(y_true), len(bench_preds[b]), len(stgnn_pred))
                e_g, e_b = y_true[:n2] - stgnn_pred[:n2], y_true[:n2] - bench_preds[b][:n2]
                mm = np.isfinite(e_g) & np.isfinite(e_b)
                mse_ratio = (float(np.mean(e_g[mm] ** 2) / np.mean(e_b[mm] ** 2))
                             if mm.any() and np.mean(e_b[mm] ** 2) > 0 else np.nan)
                detail = (f"Clark-West vs {b}: stat={stat:.2f}, p={p:.3f}, "
                          f"raw MSE ratio (stgnn/{b})={mse_ratio:.2f}")
                if np.isfinite(p) and p < 0.05:
                    res = "reject H0" if (np.isfinite(mse_ratio) and mse_ratio < 1) \
                        else "reject H0 (CW-adjusted only; raw MSE worse)"
                else:
                    res = "fail to reject"
        elif row["H"] == "H3":
            if not ablation_rmse:
                # version knob (or no data): the H3 grid never ran — must not read as a verdict
                res, detail = "n/a (H3 grid not run)", f"DO_ABLATION={CFG.DO_ABLATION}"
            else:
                f, n, r = (ablation_rmse.get(k, np.nan) for k in ("fixed", "none", "random"))
                detail = f"RMSE fixed={f:.3f} none={n:.3f} random={r:.3f}"
                res = "supported" if (f < n and f < r) else "not supported"
        elif row["H"] == "H4":
            if not h4_deltas:
                res, detail = "n/a (H4 comparison not run)", f"DO_H4={CFG.DO_H4}"
            else:
                wins = sum(1 for d in h4_deltas.values() if d > 0)
                detail = f"joint wins {wins}/{len(h4_deltas)} targets"
                # the pre-registered ">=2/3 of targets" rule, verbatim
                res = "supported" if wins >= math.ceil(2 * len(h4_deltas) / 3) else "not supported"
        if CFG.QUICK_CHECK and res not in ("n/a (QUICK_CHECK)", "pending"):
            res = f"{res} [synthetic]"     # don't render synthetic verdicts as real
        rows.append({**row, "result": res, "detail": detail})
    return pd.DataFrame(rows)

# ### P5 gate — disclose unsupported inference

# In[ ]:


abacus_guard()
print("P5: formal significance/IC/hypothesis decisions are disabled for this temporal protocol.")
print("Supported descriptive baselines:", SUPPORTED_BASELINES)
print("Unsupported modes:", UNSUPPORTED_BASELINES)

# ## P6 — Run the experiment
# 
# The driver uses the same disjoint folds, eligible labels, per-origin inputs and frozen fitting protocol for the ST-GNN and supported baselines. Aggregation retains exact origin/period identities. Counts report distinct fiscal outcomes, without repeated monthly quarterly labels. Source access and real-data training remain required before any empirical claim.

# In[ ]:


abacus_guard()
from collections import defaultdict


def train_predict_ensemble(model_fn, fds, edges, train_targets, predict_targets,
                           epochs, batch_size, n_seeds=None):
    """Seed ensemble — train n_seeds models from distinct seeds and average their test
    predictions. Small-sample DL variance is a first-order error term at n≈200; averaging is
    often worth 10–20% MASE by itself. Every ST-GNN variant (joint, single, ablation,
    multi-horizon) goes through this helper so H3/H4 comparisons stay apples-to-apples.

    Returns ({target: (y_true, y_pred_mean)}, {target: (n_seeds, n_test) per-seed preds},
    last-seed model — kept for the attention analysis)."""
    n_seeds = n_seeds or (2 if CFG.QUICK_CHECK else CFG.N_SEEDS)
    preds, yts, model = {t: [] for t in predict_targets}, {}, None
    for s in range(n_seeds):
        seed = CFG.SEED + s
        set_seed(seed)                                   # seeds the weight init too
        model = model_fn()
        model, _ = train_unified(model, fds, edges, train_targets,
                                 epochs=epochs, batch_size=batch_size, seed=seed)
        if model is None:
            return {}, {}, None
        for t in predict_targets:
            yt, yp = predict_target(model, fds[t]["test"], edges, t)
            yts[t] = yt
            preds[t].append(yp)
    ens = {t: (yts[t], np.mean(np.stack(preds[t]), axis=0)) for t in predict_targets if preds[t]}
    spread = {t: np.stack(preds[t]) for t in predict_targets if preds[t]}
    return ens, spread, model


def run_experiment(data, folds, targets, graph_mode=CFG.GRAPH_MODE,
                   epochs=None, do_baselines=True, do_ablation=None, do_h4=None):
    """Descriptive forecasts with exact origin/period identity and frozen common fit sets."""
    validate_temporal_cache(data)
    seen = set()
    for fold in folds:
        positions = set(range(*fold["test"]))
        if positions & seen:
            raise ValueError("Test folds overlap; repeated forecasts must not inflate sample counts")
        seen.update(positions)
        if "X_vintage" in fold:
            raise ValueError("Obsolete fixed fold-vintage features are unsupported")
    do_ablation = CFG.DO_ABLATION if do_ablation is None else do_ablation
    do_h4 = CFG.DO_H4 if do_h4 is None else do_h4
    epochs = epochs if epochs is not None else (3 if CFG.QUICK_CHECK else CFG.EPOCHS_REAL)
    bs = 8 if CFG.QUICK_CHECK else 16
    F_in, Nn = data["X"].shape[2], data["X"].shape[1]
    EXT_RESULTS.clear()
    globals()["_GRAPH_FALLBACK_FOLDS"] = 0
    records, h4, ablation = defaultdict(list), defaultdict(list), defaultdict(list)
    unavailable_baselines = []
    prim, last, seeds = targets[0], {}, []
    safe_config = {"QUICK_CHECK", "DETERMINISTIC", "SEED", "LOOKBACK", "D_HIDDEN", "N_HEADS",
                   "TCN_DILATIONS", "DROPOUT", "ANCHOR", "ANCHOR_K", "N_TARGET_LAGS", "N_SEEDS",
                   "ENCODER", "GRAPH_MODE", "ATTN", "L1_ATTN", "GRANGER_MAXLAG", "GRANGER_IC",
                   "ADF_ALPHA", "FDR_Q", "SPEARMAN_WINDOW", "SPEARMAN_Q", "MACRO_TARGETS",
                   "CORP_TARGETS", "REVENUE_SOURCE", "REVENUE_QC", "REVENUE_UNIVERSE", "MACRO_NODES",
                   "DATE_START", "DATE_END", "EPOCHS_REAL", "OPTUNA_TRIALS", "PIT_VINTAGE_MODE",
                   "MH_HORIZONS", "MH_EPOCHS_REAL", "ABLATION_SEEDS", "VERSION", "BUILD_ID", "EDGE_TYPES",
                   "BASELINE_TIER", "STATS_TIER", "DO_H4", "DO_ABLATION", "DO_MULTIHORIZON"}
    fit_config = {k: getattr(CFG, k) for k in safe_config if hasattr(CFG, k)}
    fit_config.update(GRAPH_MODE=graph_mode, epochs=epochs, batch_size=bs, targets=list(targets),
                      baseline_development=baseline_settings(CFG.SEED),
                      target_leads={t: data["target_specs"][t].get("lead") for t in targets},
                      do_baselines=do_baselines, do_ablation=do_ablation, do_h4=do_h4,
                      feature_block=data.get("demo_metadata", {}).get("feature_block"),
                      activity=data.get("demo_metadata", {}).get("activity"))
    captured = dict(panel=capture_panel(data), folds=[], edge_sets=[], config=fit_config,
                    config_hash=canonical_hash(fit_config))
    for fi, fold in enumerate(folds):
        captured["folds"].append(dict(fold=fi, **{k: list(fold[k]) for k in ("train", "val", "test")},
                                      status="unavailable"))
        fds = make_fold_datasets(data, fold, CFG.LOOKBACK, targets)
        active = [t for t in targets if all(len(fds[t][part]) for part in ("train", "val", "test"))]
        if do_baselines:
            unavailable_baselines.extend(dict(target=t, model=model, fold=fi, status="unavailable",
                reason="no common eligible train/validation/test sample")
                for t in targets if t not in active for model in ("sarima", "xgboost"))
        if not active:
            print(f"fold {fi}: no target with eligible train/validation/test observations")
            continue
        ei, et, ew = build_fold_edges(data, fold)
        edges = apply_graph_mode(graph_mode, ei, et, Nn)
        captured["edge_sets"].append(capture_edges(edges, fi, graph_mode, data["node_names"]))
        captured["folds"][-1]["status"] = "fitted"
        captured["folds"][-1]["scaled_input_hash"] = canonical_hash(fds[active[0]]["train"].X)
        ens, spread, joint = train_predict_ensemble(
            lambda: UnifiedSTGNN(F_in, Nn, active, n_relations=data["n_relations"], graph_mode=graph_mode),
            fds, edges, active, active, epochs, bs)
        for target, (yt, yp) in ens.items():
            spec = data["target_specs"][target]
            ids = forecast_ids(data, spec, fds[target]["test"].ts)
            if len(ids) != len(yt) or len(yt) != len(yp):
                raise ValueError("Prediction identity mismatch")
            scale = fit_mase_history(data, fold, spec, CFG.LOOKBACK, positions=fds[target]["train"].ts)
            record = dict(fold=fi, ids=ids, y_true=yt, y_pred=yp, mase_history=scale)
            records[target].append(record)
            if target == prim:
                seeds.append((yt, spread[target], scale))
            if do_h4:
                single, _, _ = train_predict_ensemble(
                    lambda target=target: UnifiedSTGNN(F_in, Nn, [target],
                        n_relations=data["n_relations"], graph_mode=graph_mode),
                    fds, edges, [target], [target], epochs, bs)
                if target in single:
                    h4[target].append(compute_mase(yt, single[target][1], scale) -
                                      compute_mase(yt, yp, scale))
            if do_baselines:
                run_baselines(data, fold, target, fold_idx=fi)
        if do_ablation and prim in ens:
            for mode in ("fixed", "none", "random"):
                variant, _, _ = train_predict_ensemble(
                    lambda mode=mode: UnifiedSTGNN(F_in, Nn, [prim],
                        n_relations=data["n_relations"], graph_mode=mode),
                    fds, apply_graph_mode(mode, ei, et, Nn), [prim], [prim], epochs, bs,
                    n_seeds=CFG.ABLATION_SEEDS)
                if prim in variant:
                    ablation[mode].append(compute_rmse(*variant[prim]))
        last = dict(joint=joint, edges=edges, ew=ew, fds=fds, active=active)

    def finite_mean(values):
        values = np.asarray(values, float)
        return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else np.nan

    agg = {}
    for target, parts in records.items():
        yt, yp = np.concatenate([r["y_true"] for r in parts]), np.concatenate([r["y_pred"] for r in parts])
        ids = [identity for r in parts for identity in r["ids"]]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate forecast identities")
        agg[target] = dict(y_true=yt, y_pred=yp, ids=ids, err=yt-yp,
                           folds=[r["fold"] for r in parts for _ in r["ids"]],
                           n_outcomes=len(set((i[1], i[2]) for i in ids)),
                           mase=finite_mean([compute_mase(r["y_true"], r["y_pred"], r["mase_history"]) for r in parts]),
                           rmse=compute_rmse(yt, yp), mae=compute_mae(yt, yp),
                           dir_acc=directional_accuracy(yt, yp))
    bench_mase, bench_metrics = defaultdict(dict), defaultdict(dict)
    ext = pd.DataFrame(EXT_RESULTS)
    if not ext.empty:
        for (target, model), group in ext.groupby(["target", "model"]):
            model_parts = {r["fold"]: r for r in records[target]}
            scales, stg_scales, n = [], [], 0
            full = set(group["fold"]) == set(model_parts)
            for row in group.to_dict("records"):
                part = model_parts[row["fold"]]
                baseline = {identity: (truth, pred) for identity, truth, pred in
                            zip(row["ids"], row["y_true"], row["y_pred"])}
                if set(baseline) != set(part["ids"]):
                    raise ValueError("Baseline and ST-GNN forecast identities differ")
                yt, yp, sp = [], [], []
                for identity, truth, pred in zip(part["ids"], part["y_true"], part["y_pred"]):
                    bt, bp = baseline[identity]
                    if not np.isclose(truth, bt):
                        raise ValueError("Paired scoring truths differ")
                    if np.isfinite(bp) and np.isfinite(pred):
                        yt.append(truth); yp.append(bp); sp.append(pred)
                    else:
                        full = False
                n += len(yt)
                scales.append(compute_mase(yt, yp, row["mase_history"]))
                stg_scales.append(compute_mase(yt, sp, row["mase_history"]))
            bench_metrics[target][model] = dict(n_paired=n, n_expected=sum(len(p["ids"]) for p in model_parts.values()), mase=finite_mean(scales),
                paired_stgnn_mase=finite_mean(stg_scales), full_coverage=full)
            # Partial seasonal coverage is reported separately, never ranked against full coverage.
            bench_mase[target][model] = finite_mean(scales) if full else np.nan
    status = "disabled: overlapping YoY outcomes, sparse fiscal timing and small-sample inference require a separate validated protocol"
    print("Formal significance, hypothesis verdicts and corporate IC " + status)
    seed_spread = None
    if seeds:
        count = min(matrix.shape[0] for _, matrix, _ in seeds)
        values = [finite_mean([compute_mase(yt, matrix[i], scale) for yt, matrix, scale in seeds])
                  for i in range(count)]
        seed_spread = dict(per_seed_mase=values, std=float(np.std(values)))
    return dict(provenance=captured, stgnn=agg, ext=ext, bench_mase=dict(bench_mase), baseline_status=unavailable_baselines,
                bench_metrics=dict(bench_metrics), sig={}, inference_status=status,
                unsupported_baselines=UNSUPPORTED_BASELINES, attn_granger=(np.nan, 0),
                ic=(np.nan, np.nan), ablation={k: finite_mean(v) for k, v in ablation.items()},
                h4={k: finite_mean(v) for k, v in h4.items()}, decision=None,
                primary=prim, last=last, seed_spread=seed_spread)

# ### Execute and render
# 
# Report descriptive per-target metrics, full-coverage baseline rankings, seed variation and optional graph/joint-single comparisons. Partial baseline coverage is available separately in RESULTS["bench_metrics"]. Formal inference and hypothesis decisions are disabled.

# In[ ]:


if ABACUS_WORKFLOW != "legacy_experiment":
    raise RuntimeError("CSV_SOURCE_REVIEW_BOUNDARY: experiment dispatch requires legacy_experiment")
abacus_guard()
_targets = list(DATA["target_specs"])                     # all macro + corp targets present
_folds = DATA["folds"] if CFG.QUICK_CHECK else make_walkforward_folds(len(DATA["time_index"]))
if not CFG.QUICK_CHECK:
    _folds = attach_fold_vintages(DATA, _folds)   # per-fold ALFRED vintages (cached per fold)
RESULTS = run_experiment(DATA, _folds, _targets)

# per-target ST-GNN metrics (MASE/RMSE/MAE/directional) vs best baseline
def _r(x, n=3):
    return round(x, n) if np.isfinite(x) else None
rows = []
for t, r in RESULTS["stgnn"].items():
    bm = RESULTS["bench_mase"].get(t, {})
    best = min(bm.items(), key=lambda kv: (kv[1] if np.isfinite(kv[1]) else 9e9), default=("-", np.nan))
    # report n — tiny-n targets are not directly comparable
    rows.append(dict(target=t, n=len(r["y_true"]), stgnn_mase=_r(r["mase"]), stgnn_rmse=_r(r["rmse"]),
                     stgnn_mae=_r(r["mae"]), dir_acc=_r(r["dir_acc"], 2),
                     best_baseline=best[0], best_mase=_r(best[1])))
print("=== ST-GNN metrics vs best baseline (MASE/RMSE/MAE lower better; dir_acc higher better) ===")
print(pd.DataFrame(rows).to_string(index=False))

ag_r, ag_E = RESULTS["attn_granger"]
print(f"\nattn-vs-Granger rho={ag_r} over {ag_E} edges | IC={RESULTS['ic'][0]:.3f} "
      f"| MCS={RESULTS['sig'].get('mcs')}")
if RESULTS.get("seed_spread"):
    ss = RESULTS["seed_spread"]
    print(f"seed ensemble — per-seed MASE on '{RESULTS['primary']}': "
          f"{ss['per_seed_mase']} (std {ss['std']}); reported metrics use the seed-mean prediction")
print(f"H3 ablation RMSE (mean over folds): {RESULTS['ablation']}")
print(f"H4 deltas (joint-better>0): {RESULTS['h4']}")
if RESULTS["decision"] is not None:
    print("\n=== pre-registered H0-H4 decision protocol ===")
    print(RESULTS["decision"][["H", "test", "result", "detail"]].to_string(index=False))
print(f"\nP6 OK — experiment ran over {len(_folds)} folds x {len(_targets)} targets "
      f"({'synthetic' if CFG.QUICK_CHECK else 'real'} mode)")

# ### Direct multi-horizon comparison
# 
# Horizon h moves each base target h-1 monthly forecast origins earlier, carrying its value, known_at, version and exact interval together. For a fiscal target these are monthly origin offsets, not h fiscal quarters. Nominal lead metadata is retained and increased; actual release dates determine training/validation eligibility. Target histories themselves remain aligned to economic intervals and are reconstructed at each new origin.
# 
# QUICK_CHECK exercises both macro and sparse fiscal revenue at h=1 and h=2. The real grid follows MH_HORIZONS. Every horizon refits the unchanged ST-GNN architecture and the supported direct baseline panel using the same availability policy. Only descriptive scores are reported.
# 
# A horizon with no eligible train/validation/test fold is explicitly unavailable. In particular,
# the default 12-month validation block cannot support h=12 with a positive release lag.
# Its unavailable row remains in the grid; it is never reported as an executed experiment.

# In[ ]:


abacus_guard()
def run_multihorizon(data, folds, target, horizons=None, graph_mode=CFG.GRAPH_MODE, epochs=None):
    """h adds h-1 MONTHLY origin offsets, including sparse fiscal tasks; dates remain exact."""
    grid = []
    for horizon in (horizons if horizons is not None else CFG.MH_HORIZONS):
        shifted = {**data, "target_specs": {target: shift_target(data["target_specs"][target], horizon)}}
        result = run_experiment(shifted, folds, [target], graph_mode=graph_mode,
                                epochs=epochs, do_ablation=False, do_h4=False)
        if target in result["stgnn"]:
            row = result["stgnn"][target]
            grid.append(dict(horizon=horizon, model="stgnn", mase=row["mase"],
                             n=len(row["y_true"]), n_outcomes=row["n_outcomes"], status="complete", reason=""))
            for model, value in result["bench_mase"].get(target, {}).items():
                grid.append(dict(horizon=horizon, model=model, mase=value,
                                 n=result["bench_metrics"][target][model]["n_paired"],
                                 n_outcomes=row["n_outcomes"], status="complete", reason=""))
        else:
            grid.append(dict(horizon=horizon, model="stgnn", mase=np.nan, n=0, n_outcomes=0,
                             status="unavailable",
                             reason="No fold has eligible disclosed train/validation/test labels and target history"))
    return pd.DataFrame(grid)

# In[ ]:


if ABACUS_WORKFLOW != "legacy_experiment":
    raise RuntimeError("CSV_SOURCE_REVIEW_BOUNDARY: horizon dispatch requires legacy_experiment")
abacus_guard()
_horizons = (1, 2) if CFG.QUICK_CHECK else tuple(CFG.MH_HORIZONS)
if CFG.DO_MULTIHORIZON:
    MH_GRID = run_multihorizon(DATA, _folds, RESULTS["primary"], horizons=_horizons)
    if CFG.QUICK_CHECK:
        REVENUE_MH_GRID = run_multihorizon(DATA, _folds, "revenue_0", horizons=_horizons)
        assert set(REVENUE_MH_GRID.loc[REVENUE_MH_GRID.model == "stgnn", "horizon"]) == set(_horizons)
else:
    MH_GRID = pd.DataFrame()
    print(f"multi-horizon grid skipped (VERSION {CFG.VERSION}: DO_MULTIHORIZON=False)")
if not MH_GRID.empty:
    pivot = MH_GRID.pivot_table(index="model", columns="horizon", values="mase").round(3)
    # order rows with stgnn first, then baselines by mean MASE
    order = ["stgnn"] + [m for m in pivot.mean(axis=1).sort_values().index if m != "stgnn"]
    pivot = pivot.reindex([m for m in order if m in pivot.index])
    print(f"=== Multi-horizon MASE grid for '{RESULTS['primary']}' (rows=model, cols=horizon h) ===")
    print(pivot.to_string())
    wins = [h for h in pivot.columns
            if "stgnn" in pivot.index and pivot.loc["stgnn", h] == pivot[h].min()]
    print(f"\nHorizons where ST-GNN is best: {wins or 'none'}")
if CFG.DO_MULTIHORIZON:
    completed = MH_GRID.loc[(MH_GRID.model == "stgnn") & (MH_GRID.status == "complete"), "horizon"].tolist()
    unavailable = MH_GRID.loc[MH_GRID.status == "unavailable", ["horizon", "reason"]]
    print(f"P6-B6 — completed horizons: {completed}")
    if not unavailable.empty:
        print("Unavailable horizons (no empirical result):")
        print(unavailable.to_string(index=False))

# ## P6c — Run ledger & cross-version comparison (Modular Ablated Build)
# 
# **Goal.** Persist this run's results to the append-only run ledger (`run_log.jsonl`), then
# render the **cross-version comparison**: the version you are developing next to every previous
# version's persisted results — *without re-running them*. This is what makes the V1→V5
# Modular Ablated Build iterable: run V3 today, and V1/V2's numbers are still on the table.
# 
# **Method.** Each record is keyed by `(VERSION, config_hash-of-the-FULL-config, git commit)`.
# The comparison (a) uses only records from the same execution mode (`QUICK_CHECK` matches),
# (b) keeps the **latest** record per version, and (c) flags a version ⚠ **stale-code** when its
# record was produced under a different git commit than the current one — meaning shared code
# changed since that version last ran, so re-run it before citing the delta in the paper.
# Day-to-day, stale rows are still useful direction signals.

# In[ ]:


abacus_guard()
# --- persist this run to the ledger ---
RUN_RECORD = save_run_record(RESULTS, MH_GRID)

# In[ ]:


abacus_guard()
# --- cross-version comparison table + MASE trajectory ---
import matplotlib.pyplot as plt

try:
    LEDGER = load_ledger()
    if LEDGER.empty:
        raise RuntimeError("ledger empty (this run's record should have just been written)")
    same_mode = LEDGER[LEDGER["quick_check"] == bool(CFG.QUICK_CHECK)].copy()
    if same_mode.empty:
        raise RuntimeError("no ledger records in the current QUICK_CHECK mode")
    latest = (same_mode.sort_values("ts_utc").groupby("version", as_index=False).tail(1)
              .sort_values("version"))
    cur_commit = _git_commit()

    def _is_stale(rec) -> bool:
        # primary: code fingerprint injected at build time (works without git);
        # fallback: git commit when both sides have one
        _sentinel = "__" + "BUILD_ID" + "__"   # constructed so the builder's injection never matches here
        if rec.get("build_id") and CFG.BUILD_ID != _sentinel:
            return rec["build_id"] != CFG.BUILD_ID
        return rec.get("git_commit") != cur_commit

    rows = []
    for _, rec in latest.iterrows():
        stale = _is_stale(rec)
        # reduced-compute flag: a pilot run with fewer epochs/seeds must not silently pose
        # as that version's headline number in the comparison
        reduced = (rec.get("epochs_real") not in (None, CFG.EPOCHS_REAL)
                   or rec.get("n_seeds") not in (None, 2 if CFG.QUICK_CHECK else CFG.N_SEEDS))
        for t, m in (rec.get("stgnn") or {}).items():
            bm = {k: v for k, v in ((rec.get("bench_mase") or {}).get(t) or {}).items()
                  if v is not None and np.isfinite(v)}
            best = min(bm.items(), key=lambda kv: kv[1], default=("-", np.nan))
            rows.append(dict(version=rec["version"], stale=bool(stale), reduced=bool(reduced),
                             target=t, stgnn_mase=m.get("mase"), best_baseline=best[0],
                             best_mase=best[1], n_seeds=rec.get("n_seeds"),
                             run=str(rec.get("ts_utc", ""))[:16], commit=rec.get("git_commit")))
    cmp_df = pd.DataFrame(rows)

    pivot = cmp_df.pivot_table(index="target", columns="version", values="stgnn_mase").round(3)
    stale_cols = {v for v in cmp_df.loc[cmp_df["stale"], "version"]}
    reduced_cols = {v for v in cmp_df.loc[cmp_df["reduced"], "version"]}
    pivot.columns = [f"{c} ⚠" if c in stale_cols else (f"{c} ~" if c in reduced_cols else c)
                     for c in pivot.columns]
    print("=== ST-GNN MASE by version (rows=target; ⚠ = older code, ~ = reduced-compute run — "
          "re-run before citing) ===")
    print(pivot.to_string())
    print(f"\ncurrent run: VERSION={CFG.VERSION} build={CFG.BUILD_ID} commit={cur_commit} "
          f"| ledger holds {len(same_mode)} record(s) across {latest['version'].nunique()} version(s)")

    # trajectory: primary-target MASE across versions (the Modular-Ablated-Build story arc)
    prim = RESULTS["primary"]
    traj = cmp_df[cmp_df["target"] == prim].sort_values("version")
    if len(traj) >= 2:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        colors = ["#DD8452" if s else "#4C72B0" for s in traj["stale"]]
        ax.bar(traj["version"], traj["stgnn_mase"], color=colors)
        bb = traj.dropna(subset=["best_mase"])
        ax.plot(bb["version"], bb["best_mase"], "k--o", ms=4, lw=1.2, label="best baseline")
        ax.axhline(1.0, ls=":", c="gray", lw=1, label="naive (MASE=1)")
        ax.set_ylabel("MASE"); ax.set_title(f"'{prim}' MASE across build versions "
                                            f"(orange bar = stale-code record)")
        ax.legend(fontsize=8)
        plt.tight_layout(); plt.show()
    else:
        print(f"(trajectory plot appears once >=2 versions have ledger records for '{prim}')")
    print("P6c OK — cross-version comparison rendered from the ledger")
except Exception as e:
    print(f"  skip cross-version comparison ({type(e).__name__}: {e})")

# ## P7 — Figures & interpretability
# 
# **Goal.** Turn the numeric results into the figures a capstone/paper needs: a performance panel
# (ST-GNN vs baselines, predicted-vs-actual, the multi-horizon grid), and an interpretability suite
# that opens the graph attention (an N×N attention heatmap, a t-SNE of the learned node embeddings,
# attention-vs-Granger agreement, and the heterogeneous graph itself).
# 
# **Method.** Every figure reads structures already produced above — `RESULTS` (per-target metrics,
# the returned last-fold trained model `RESULTS["last"]`), `MH_GRID`, and `DATA`. The interpretability
# panels run a single-graph forward through the last fold's trained joint model with
# `return_attention_weights=True` to recover per-edge attention and per-node embeddings. Each cell is
# wrapped defensively: a missing artifact or an empty graph (`graph_mode="none"`) logs a skip rather
# than crashing the run. Works in both `QUICK_CHECK` (tiny synthetic graph) and the real Colab run.

# In[ ]:


abacus_guard()
# --- Figure 1: performance panel (ST-GNN vs baselines | predicted-vs-actual | multi-horizon) ---
import matplotlib.pyplot as plt


def _best_finite(d):
    vals = [v for v in d.values() if np.isfinite(v)]
    return min(vals) if vals else np.nan


try:
    agg, bench, prim = RESULTS["stgnn"], RESULTS["bench_mase"], RESULTS["primary"]
    tt = list(agg)[:8]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))

    ax = axes[0]
    x = np.arange(len(tt)); w = 0.38
    ax.bar(x - w / 2, [agg[t]["mase"] for t in tt], w, label="ST-GNN")
    ax.bar(x + w / 2, [_best_finite(bench.get(t, {})) for t in tt], w, label="best baseline")
    ax.axhline(1.0, ls="--", c="gray", lw=1, label="naive (MASE=1)")
    ax.set_xticks(x); ax.set_xticklabels(tt, rotation=30, ha="right")
    ax.set_ylabel("MASE"); ax.set_title("ST-GNN vs best baseline (MASE, lower better)"); ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(agg[prim]["y_true"], label="actual", lw=1.6)
    ax.plot(agg[prim]["y_pred"], label="ST-GNN", lw=1.2, alpha=0.85)
    ax.set_title(f"Predicted vs actual — {prim}"); ax.set_xlabel("test step (folds concatenated)"); ax.legend(fontsize=8)

    ax = axes[2]
    if not MH_GRID.empty:
        piv = MH_GRID.pivot_table(index="model", columns="horizon", values="mase")
        order = ["stgnn"] + [m for m in piv.mean(axis=1).sort_values().index if m != "stgnn"]
        piv = piv.reindex([m for m in order if m in piv.index])
        im = ax.imshow(piv.values, aspect="auto", cmap="RdYlGn_r", vmin=0.5, vmax=1.5)
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=8)
        ax.set_title("Multi-horizon MASE (green=better)"); ax.set_xlabel("horizon h")
        fig.colorbar(im, ax=ax, fraction=0.046)
    else:
        ax.set_axis_off(); ax.set_title("multi-horizon grid empty")
    plt.tight_layout(); plt.show()
    print("Fig 1 OK — performance panel")
except Exception as e:
    print(f"  skip performance figures ({type(e).__name__}: {e})")

# In[ ]:


abacus_guard()
# --- Figure 2: attention heatmap + attention-vs-Granger (last-fold trained model) ---
import matplotlib.pyplot as plt

try:
    last = RESULTS.get("last") or {}
    model, edges = last.get("joint"), last.get("edges")
    if model is None or edges is None or edges[0].numel() == 0:
        raise RuntimeError("no trained graph model (empty graph / graph_mode='none')")
    active = last.get("active", []); prim = RESULTS["primary"]
    t_used = prim if prim in active else (active[0] if active else None)
    w0 = last["fds"][t_used]["test"][0][0]                       # (L, N, F)
    L, N, Fdim = w0.shape
    model.eval()
    with torch.no_grad():
        seqs = w0.permute(1, 0, 2).reshape(N, L, Fdim).to(DEVICE)
        h = model.encoder(seqs)
        ei, et = edges[0].to(DEVICE), edges[1].to(DEVICE)
        h1 = torch.relu(model._conv(model.g1, h, ei, et))
        out = (model.g2(h1, ei, et, return_attention_weights=True) if model.attn == "rgat"
               else model.g2(h1, ei, return_attention_weights=True))
        emb = out[0].cpu().numpy()
        att_ei, alpha = out[1]
        att_ei, alpha = att_ei.cpu().numpy(), alpha.cpu().numpy()
    a = alpha.mean(1) if alpha.ndim > 1 else alpha              # average heads
    A = np.zeros((N, N))
    for k in range(att_ei.shape[1]):
        s, d = int(att_ei[0, k]), int(att_ei[1, k])
        if s < N and d < N and k < len(a):
            A[d, s] = a[k]                                       # attention on edge s->d
    RESULTS["_interp"] = dict(emb=emb)                          # stash for the t-SNE cell

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax = axes[0]
    im = ax.imshow(A, cmap="viridis"); fig.colorbar(im, ax=ax, fraction=0.046)
    classes = DATA["node_class"]
    for b in [i for i in range(1, N) if classes[i] != classes[i - 1]]:
        ax.axhline(b - 0.5, c="w", lw=0.8); ax.axvline(b - 0.5, c="w", lw=0.8)
    ax.set_title(f"Learned attention · {N} nodes (class bands)"); ax.set_xlabel("source"); ax.set_ylabel("target")

    ax = axes[1]
    ew = last.get("ew")
    ew = ew.cpu().numpy() if hasattr(ew, "cpu") else (np.asarray(ew) if ew is not None else None)
    ei0 = edges[0].cpu().numpy()
    xs = [float(ew[k]) if (ew is not None and k < len(ew)) else np.nan for k in range(ei0.shape[1])]
    ys = [A[int(ei0[1, k]), int(ei0[0, k])] for k in range(ei0.shape[1])]
    ax.scatter(xs, ys, s=18, alpha=0.6)
    ax.set_xlabel("Granger edge weight"); ax.set_ylabel("learned attention")
    ax.set_title(f"Attention vs Granger (Spearman rho={RESULTS['attn_granger'][0]})")
    plt.tight_layout(); plt.show()
    print("Fig 2 OK — attention heatmap + attention-vs-Granger")
except Exception as e:
    print(f"  skip attention figures ({type(e).__name__}: {e})")

# In[ ]:


abacus_guard()
# --- Figure 3: t-SNE (PCA fallback) of learned node embeddings, colored by node class ---
import matplotlib.pyplot as plt

try:
    emb = (RESULTS.get("_interp") or {}).get("emb")
    if emb is None:
        raise RuntimeError("no embeddings (attention cell skipped)")
    N = emb.shape[0]
    try:
        from sklearn.manifold import TSNE
        if N < 5:
            raise ValueError("too few nodes for t-SNE")
        xy = TSNE(n_components=2, perplexity=min(30, max(2, N // 3)),
                  random_state=CFG.SEED, init="pca").fit_transform(emb)
        method = "t-SNE"
    except Exception:
        from sklearn.decomposition import PCA
        xy = PCA(n_components=2).fit_transform(emb); method = "PCA"
    classes = np.array(DATA["node_class"])
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    for cls in sorted(set(classes)):
        m = classes == cls
        ax.scatter(xy[m, 0], xy[m, 1], s=48, label=cls, alpha=0.85)
    ax.set_title(f"Node embeddings ({method}) by class"); ax.legend()
    plt.tight_layout(); plt.show()
    print(f"Fig 3 OK — node-embedding {method}")
except Exception as e:
    print(f"  skip embedding figure ({type(e).__name__}: {e})")

# In[ ]:


abacus_guard()
# --- Figure 4: heterogeneous graph (nodes by class, edges by relation type) ---
import matplotlib.pyplot as plt

try:
    import networkx as nx
    edges = (RESULTS.get("last") or {}).get("edges")
    if edges is None or edges[0].numel() == 0:
        raise RuntimeError("empty graph")
    ei, et = edges[0].cpu().numpy(), edges[1].cpu().numpy()
    names, classes = DATA["node_names"], DATA["node_class"]; N = len(names)
    G = nx.DiGraph(); G.add_nodes_from(range(N))
    for k in range(ei.shape[1]):
        G.add_edge(int(ei[0, k]), int(ei[1, k]))
    pos = nx.spring_layout(G, seed=CFG.SEED, k=0.6)
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    ncmap = {"macro": "#4C72B0", "corp": "#DD8452"}
    nx.draw_networkx_nodes(G, pos, node_color=[ncmap.get(classes[i], "#999") for i in range(N)],
                           node_size=340, ax=ax)
    relcol = {0: "#8c8c8c", 1: "#2ca02c", 2: "#d62728", 3: "#9467bd"}
    for r in sorted(set(et.tolist())):
        el = [(int(ei[0, k]), int(ei[1, k])) for k in range(ei.shape[1]) if int(et[k]) == r]
        nx.draw_networkx_edges(G, pos, edgelist=el, edge_color=relcol.get(r, "#ccc"),
                               alpha=0.45, width=0.8, arrows=False, ax=ax)
    if N <= 25:
        nx.draw_networkx_labels(G, pos, labels={i: names[i] for i in range(N)}, font_size=7, ax=ax)
    ax.set_title(f"Heterogeneous graph — {N} nodes, {ei.shape[1]} edges "
                 f"(blue=macro, orange=corp; edge color = relation R0/R1/R2)")
    ax.axis("off"); plt.tight_layout(); plt.show()
    print("Fig 4 OK — heterogeneous graph")
except Exception as e:
    print(f"  skip graph viz ({type(e).__name__}: {e})")

# ## Appendix A — Running and verification
# 
# Delivery is output-free and defaults to QUICK_CHECK=False. For real work, set FRED_API_KEY and SEC_USER_AGENT in the environment (or FRED_API_KEY in Colab Secrets), review DATE_START/DATE_END, and run all cells. No credentials means no certified real-data result; source failures do not invoke synthetic or latest-data fallbacks. WRDS is unsupported.
# 
# Set QUICK_CHECK=True only for the synthetic software check. It covers macro and fiscal revenue at multiple horizons. Existing historical caches are rejected by temporal schema validation; source files are preserved. Cache data records per-origin feature policy and first-disclosed label metadata.
# 
# From the repository root, run:
# ```sh
# pre_capstone/notebook/.venv/bin/python -W error -m unittest discover -s pre_capstone/notebook/tests
# pre_capstone/notebook/.venv/bin/python pre_capstone/notebook/tests/smoke_notebook.py
# pre_capstone/notebook/.venv/bin/python pre_capstone/notebook/_build_final.py
# ```
# 
# The smoke runner executes every generated Python cell in an isolated temporary directory and preserves its execution artifact there. It verifies software integration, not live-provider history completeness or forecast gains. The optional local synchronizer reads the canonical cells and renders version copies; the notebook remains the durable source.

# ## Appendix B — Provenance and scope
# 
# The original tracks and historical runs remain provenance. The canonical notebook embeds the verified shared package and legacy adapters as readable payloads; dependencies are provisioned separately. The combined research report governs source/recommendation disposition; the operational run guide records access and empirical gates. Only the release-aware supported paths described above are implemented. Historical result claims must be rerun under this protocol.
