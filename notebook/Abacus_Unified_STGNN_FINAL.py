#!/usr/bin/env python
# coding: utf-8

# # Project Abacus — Unified macroeconomic and fiscal-revenue forecasting
# 
# Read the already-materialized source-preview feature CSV into `master_features_df` and preview its first and last rows. This notebook does not materialize or revalidate the pipeline. The preview has 33 source channels: 29 retained Part C channels, CPIAUCNS history, and three Route A inputs. Run the materialization/verification commands in the README separately. Data is provisional; source qualification is pending and training is not approved.

# In[ ]:


from pathlib import Path
import pandas as pd

FEATURES_CSV = Path('data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv')

def find_project_root(start):
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / FEATURES_CSV).is_file():
            return candidate
    raise FileNotFoundError('Feature CSV not found. Run the source-preview materialization command in the README, then open this notebook from that checkout.')


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd())


# In[ ]:


features_path = PROJECT_ROOT / FEATURES_CSV
master_features_df = pd.read_csv(features_path, float_precision='round_trip')


# In[ ]:


print(f'CSV: {features_path.name}')
print(f'Rows: {len(master_features_df):,}')
print(f'Columns: {len(master_features_df.columns):,}')
level_value_columns = [column for column in master_features_df.columns if column.endswith('__level__value')]
level_missing_columns = [column for column in master_features_df.columns if column.endswith('__level__missing')]
print(f'Source level channels: {len(level_value_columns):,}')
missing_rows_by_channel = (
    master_features_df[level_missing_columns]
    .sum()
    .astype(int)
    .rename(lambda column: column.removesuffix('__level__missing'))
)
print('Missing rows by level channel:')
print(missing_rows_by_channel.to_string())


# In[ ]:


master_features_df.head()


# In[ ]:


master_features_df.tail()


# In[ ]:


from statsmodels.tsa.stattools import adfuller, kpss

# Inspect CPI-related columns first
[c for c in master_features_df.columns if "CPIAUCNS" in c]


# In[ ]:


series = (
    master_features_df["CPIAUCNS__level__value"]
    .dropna()
    .astype(float)
)

adf_stat, adf_pvalue, *_ = adfuller(series, autolag="AIC")
kpss_stat, kpss_pvalue, *_ = kpss(series, regression="c", nlags="auto")

results = pd.Series({
    "observations": len(series),
    "ADF p-value": adf_pvalue,
    "KPSS p-value": kpss_pvalue,
    "ADF rejects unit-root null at 5%": adf_pvalue <= 0.05,
    "KPSS rejects level-stationarity null at 5%": kpss_pvalue <= 0.05,
})

results


# The displayed ADF and KPSS statistics are descriptive diagnostics for the NSA CPI index-level series. The p-values and test-decision fields above show each test's 5% comparison; they do not establish a stationarity conclusion or select a transformation.

# In[ ]:


import matplotlib.pyplot as plt

plot_df = master_features_df[["origin", "CPIAUCNS__level__value"]].copy()
plot_df["origin"] = pd.to_datetime(plot_df["origin"])
plot_df = plot_df.dropna().sort_values("origin")

plt.figure(figsize=(14, 5))
plt.plot(
    plot_df["origin"],
    plot_df["CPIAUCNS__level__value"],
    linewidth=1,
)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("CPIAUCNS NSA Index Level")
plt.xlabel("Month")
plt.ylabel("Index (1982-1984=100)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# In[ ]:





# ## CPIAUCNS MoM stationarity check
# 
# This check derives the month-over-month fractional change from the monthly CPI level and applies ADF and KPSS diagnostics.

# In[ ]:


from statsmodels.tsa.stattools import adfuller, kpss

mom_series = (
    master_features_df["CPIAUCNS__level__value"]
    .astype(float)
    .pct_change(fill_method=None)
    .dropna()
)

adf_stat, adf_pvalue, *_ = adfuller(mom_series, autolag="AIC")
kpss_stat, kpss_pvalue, *_ = kpss(mom_series, regression="c", nlags="auto")

mom_stationarity_results = pd.Series({
    "transformation": "CPIAUCNS month-over-month fractional change",
    "observations": len(mom_series),
    "ADF statistic": adf_stat,
    "ADF p-value": adf_pvalue,
    "ADF rejects unit-root null at 5%": adf_pvalue <= 0.05,
    "KPSS statistic": kpss_stat,
    "KPSS p-value": kpss_pvalue,
    "KPSS rejects level-stationarity null at 5%": kpss_pvalue <= 0.05,
})

mom_stationarity_results


# In[ ]:


import matplotlib.pyplot as plt

mom_plot_df = master_features_df[["origin", "CPIAUCNS__level__value"]].copy()
mom_plot_df["origin"] = pd.to_datetime(mom_plot_df["origin"])
mom_plot_df["CPIAUCNS__mom"] = (
    mom_plot_df["CPIAUCNS__level__value"]
    .astype(float)
    .pct_change(fill_method=None)
)
mom_plot_df = mom_plot_df.dropna(subset=["CPIAUCNS__mom"]).sort_values("origin")

plt.figure(figsize=(14, 5))
plt.plot(
    mom_plot_df["origin"],
    mom_plot_df["CPIAUCNS__mom"] * 100,
    linewidth=1,
)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("CPIAUCNS Month-over-Month Change")
plt.xlabel("Month")
plt.ylabel("MoM change (%)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ## Predictor, target, vintage, and missing-value analysis
# 
# This section summarizes the channels present in the loaded source-preview dataframe. Targets are reported only when target columns are actually included in the CSV.

# In[ ]:


target_series = {
    "Headline CPI (TARGET)": "CPIAUCNS",
    "Core CPI": "CPILFENS",
    "Food CPI": "CPIUFDNS",
    "Energy CPI": "CPIENGNS",
}
target_ids = list(target_series.values())

source_value_columns = [
    column for column in master_features_df.columns
    if column.endswith("__level__value")
]
source_ids = [column.removesuffix("__level__value") for column in source_value_columns]
present_target_ids = [series_id for series_id in target_ids if series_id in source_ids]
absent_target_ids = [series_id for series_id in target_ids if series_id not in source_ids]
predictor_ids = [series_id for series_id in source_ids if series_id not in target_ids]

origin_dates = pd.to_datetime(master_features_df["origin"], errors="coerce")
known_at_columns = [
    column for column in master_features_df.columns
    if column.endswith("__level__known_at")
]
known_at_dates = (
    master_features_df[known_at_columns]
    .apply(pd.to_datetime, errors="coerce")
    .stack()
    if known_at_columns
    else pd.Series(dtype="datetime64[ns]")
)

missing_by_series = pd.DataFrame({
    "series_id": source_ids,
    "role": ["target" if series_id in target_ids else "predictor" for series_id in source_ids],
    "missing_rows": [
        int(master_features_df[f"{series_id}__level__value"].isna().sum())
        for series_id in source_ids
    ],
})
missing_by_series["missing_fraction"] = (
    missing_by_series["missing_rows"] / len(master_features_df)
)

analysis_summary = pd.Series({
    "predictor_count": len(predictor_ids),
    "specified_target_count": len(target_ids),
    "materialized_target_count": len(present_target_ids),
    "absent_target_count": len(absent_target_ids),
    "row_count": len(master_features_df),
    "monthly_origin_start": origin_dates.min(),
    "monthly_origin_end": origin_dates.max(),
    "known_at_start": known_at_dates.min() if not known_at_dates.empty else pd.NaT,
    "known_at_end": known_at_dates.max() if not known_at_dates.empty else pd.NaT,
    "series_with_missing_values": int((missing_by_series["missing_rows"] > 0).sum()),
    "total_missing_values": int(missing_by_series["missing_rows"].sum()),
})

print("Summary:")
print(analysis_summary.to_string())
print("\nSpecified target series:")
print(pd.Series(target_series).to_string())
print("\nMaterialized target IDs:")
print(present_target_ids)
print("\nTarget IDs absent from this CSV:")
print(absent_target_ids if absent_target_ids else "None")
print("\nMissing values by series:")
print(
    missing_by_series.sort_values(
        ["role", "missing_rows", "series_id"], ascending=[True, False, True]
    ).to_string(index=False)
)


# ## Step 2.1 - Temporal slicing and leakage control

# In[ ]:


from abacus_core.timing import TimingPolicy, build_monthly_folds, RollingUnavailableError

month_ends = pd.DatetimeIndex(pd.to_datetime(master_features_df["origin"])).drop_duplicates()
month_ends = month_ends.sort_values()

CPI_HORIZONS = (1, 3, 6, 12)


def required_purge_and_embargo(horizon):
    """PR-3.4 purge = h months; PR-3.5 embargo = max(3, h-1) months."""
    return horizon, max(3, horizon - 1)


# PR-3.1 locks the blueprint's fold geometry to a single 120-month rolling
# window; the 5-year variant is kept for API coverage only, not blueprint
# conformance. rolling_status stays "pending" in both cases: the timing
# module docstring and RollingUnavailableError describe "verified" as the
# outcome of a fitted-consumer membership audit, and nothing in this repo
# performs or records one yet, so the notebook does not self-declare it.
rolling_window_years_options = (5, 10)

rolling_folds_by_horizon = {}
rolling_fold_rows = []
for horizon in CPI_HORIZONS:
    purge, embargo = required_purge_and_embargo(horizon)
    for window_years in rolling_window_years_options:
        label = f"{window_years}-year rolling"
        policy = TimingPolicy(
            mode="rolling",
            rolling_window_years=window_years,
            validation_months=0,
            test_months=12,
            embargo_months=embargo,
            purge_months=purge,
            stage_id="2.1.1",
            rolling_status="pending",
        )
        try:
            window_folds = build_monthly_folds(
                month_ends, policy, n_folds=None, min_train_months=1,
            )
        except RollingUnavailableError as error:
            rolling_fold_rows.append({
                "window": label,
                "horizon": horizon,
                "purge_months": purge,
                "embargo_months": embargo,
                "status": "pending",
                "folds": 0,
                "detail": str(error),
            })
            continue
        rolling_folds_by_horizon[(label, horizon)] = window_folds
        rolling_fold_rows.append({
            "window": label,
            "horizon": horizon,
            "purge_months": purge,
            "embargo_months": embargo,
            "status": "built",
            "folds": len(window_folds),
        })

rolling_summary = pd.DataFrame(rolling_fold_rows)
rolling_summary


# In[ ]:


expanding_folds_by_horizon = {}
expanding_fold_rows = []
for horizon in CPI_HORIZONS:
    purge, embargo = required_purge_and_embargo(horizon)
    expanding_policy = TimingPolicy(
        mode="expanding",
        validation_months=0,
        test_months=12,
        embargo_months=embargo,
        purge_months=purge,
        stage_id="2.1.3",
    )
    window_folds = build_monthly_folds(
        month_ends, expanding_policy, n_folds=4, min_train_months=60,
    )
    expanding_folds_by_horizon[horizon] = window_folds
    for fold in window_folds:
        boundary = fold.boundary_metadata
        expanding_fold_rows.append({
            "horizon": horizon,
            "fold": fold.fold_id,
            "train": f"{boundary['train_start']} to {boundary['train_end']}",
            "purge": f"{boundary['purge_start']} to {boundary['purge_end']}",
            "purge_rows": len(fold.purge_positions),
            "embargo": f"{boundary['embargo_start']} to {boundary['embargo_end']}",
            "test": f"{boundary['test_start']} to {boundary['test_end']}",
            "train_validation_overlap": bool(set(fold.train_positions) & set(fold.validation_positions)),
            "validation_test_overlap": bool(set(fold.validation_positions) & set(fold.test_positions)),
        })

fold_summary = pd.DataFrame(expanding_fold_rows)
fold_summary


# ## CPIAUCNS target structure
# 
# PR-2.1 defines the target as the annualized log-difference inflation rate over horizon `h`:
# 
# $$\pi^h_{t \to t+h} = \frac{1200}{h}\left[\ln P_{t+h} - \ln P_t\right], \quad P = \text{CPIAUCNS (NSA, per PR-2.2)}$$
# 
# `target_from_history` places a label by its interval and copies the supplied `value` unmodified; it does not log, difference, or annualize anything. So the h-month event history is pre-computed here from `first_disclosed` CPI levels, one row per label spanning reference months `t+1` through `t+h` (strictly after the origin), with `value = (1200/h)[ln P_{t+h} - ln P_t]`, then fed to the helper once per horizon. Per PR-2.3/2.5 this is a direct model per horizon, so horizons `{1, 3, 6, 12}` are each built separately; `monthly_targets` in `temporal.py` is the in-repo template this follows.

# In[ ]:


import numpy as np

from abacus_core.temporal import EVENT_COLUMNS, first_disclosed, target_from_history, validate_events

TARGET_EVENTS_CSV = PROJECT_ROOT / "data/derived-v5/master_events.csv"
target_events = pd.read_csv(TARGET_EVENTS_CSV)
target_event_columns = ["series", "period_start", "period_end", "known_at", "value", "version"]
for column in ("period_start", "period_end", "known_at"):
    target_events[column] = pd.to_datetime(target_events[column], utc=True).dt.tz_localize(None)

finite_target_events = target_events.loc[
    target_events["series"].eq("CPIAUCNS")
    & target_events["state"].eq("finite")
    & target_events["value"].notna(),
    target_event_columns,
].copy()
cpi_level_events = validate_events(finite_target_events)


def build_cpi_inflation_history(level_events, series, horizon):
    """pi^h event history: (1200/h)[ln P_(t+h) - ln P_t], spanning months t+1..t+h."""
    truth = first_disclosed(level_events)
    truth = truth.loc[truth["series"].eq(series)].set_index("period_end").sort_index()

    rows = []
    for period_end, row in truth.iterrows():
        prior_end = period_end - pd.offsets.MonthEnd(horizon)
        if prior_end not in truth.index:
            continue
        prior = truth.loc[prior_end]
        if row.value <= 0 or prior.value <= 0:
            continue
        rows.append({
            "series": series,
            "period_start": prior_end + pd.Timedelta(days=1),
            "period_end": period_end,
            "known_at": max(row.known_at, prior.known_at),
            "value": (1200.0 / horizon) * (np.log(row.value) - np.log(prior.value)),
            "version": f"{row.version}|{prior.version}",
        })
    return validate_events(pd.DataFrame(rows, columns=EVENT_COLUMNS))


cpi_pi_targets = {}
cpi_pi_target_frames = {}
for horizon in CPI_HORIZONS:
    history = build_cpi_inflation_history(cpi_level_events, "CPIAUCNS", horizon)
    # Sanity check: every label interval must span exactly `horizon` months.
    months_spanned = (
        (history["period_end"].dt.to_period("M") - history["period_start"].dt.to_period("M")).apply(lambda offset: offset.n) + 1
    )
    assert (months_spanned == horizon).all(), f"horizon {horizon}: interval width does not match lead"

    target_spec = target_from_history(
        history=history,
        origins=month_ends,
        series="CPIAUCNS",
        lead=horizon,
        frequency="monthly",
        units="annualized_log_percent",
    )
    frame = pd.DataFrame({
        "origin": month_ends,
        "target_value": target_spec["y"],
        "target_period_start": target_spec["period_start"],
        "target_period_end": target_spec["period_end"],
        "target_known_at": target_spec["known_at"],
        "target_version": target_spec["version"],
    })
    frame["target_available"] = frame["target_value"].notna()
    cpi_pi_targets[horizon] = target_spec
    cpi_pi_target_frames[horizon] = frame

# h=1 remains the primary target used by the earlier stationarity checks below.
cpi_target = cpi_pi_targets[1]
cpi_target_df = cpi_pi_target_frames[1]

pi_summary = pd.DataFrame([
    {
        "horizon_months": horizon,
        "target_lead": cpi_pi_targets[horizon]["lead"],
        "available_labels": int(cpi_pi_target_frames[horizon]["target_available"].sum()),
        "missing_labels": int((~cpi_pi_target_frames[horizon]["target_available"]).sum()),
    }
    for horizon in CPI_HORIZONS
])
print("pi^h = (1200/h)[ln P_(t+h) - ln P_t], P = CPIAUCNS (NSA)")
print(pi_summary.to_string(index=False))
cpi_target_df.head()


# ## Task 2.1.2 - CPIAUCNS purging audit
# 
# Purging removes training labels whose economic intervals overlap the validation or test target intervals. Target labels that were not yet released by the training cutoff are excluded separately as unavailable; they are not treated as purges. This label-interval check requires pairwise non-overlapping candidates (`eligible_label_positions` rejects overlap as a leakage guard), which only holds for the h=1 CPI target — the h=3/6/12 direct-horizon targets overlap by construction, so they are validated at the fold-position level in Task 2.1.3 instead.

# In[ ]:


from abacus_core.timing import eligible_label_positions


def audit_fold_purge(target_frame, fold):
    target = target_frame.reset_index(drop=True)
    evaluation_positions = list(fold.validation_positions) + list(fold.test_positions)
    evaluation = target.iloc[evaluation_positions].dropna(
        subset=["target_period_start", "target_period_end", "target_known_at"]
    )
    training = target.iloc[list(fold.train_positions)].copy()

    # Shared, tested eligibility semantics instead of a reimplemented boolean mask.
    available_training = training.loc[training["target_available"]]
    eligible_candidates = eligible_label_positions(
        candidate_positions=list(range(len(available_training))),
        label_period_starts=available_training["target_period_start"].tolist(),
        label_period_ends=available_training["target_period_end"].tolist(),
        known_at=available_training["target_known_at"].tolist(),
        origin=fold.train_start,
        release_cutoff=fold.training_cutoff,
    )
    eligible_index = available_training.index[list(eligible_candidates)]

    if evaluation.empty:
        purged_index = pd.Index([], dtype=training.index.dtype)
        evaluation_start = evaluation_end = pd.NaT
    else:
        evaluation_start = evaluation["target_period_start"].min()
        evaluation_end = evaluation["target_period_end"].max()
        overlaps = (
            (training["target_period_start"] <= evaluation_end)
            & (training["target_period_end"] >= evaluation_start)
        )
        purged_index = training.index[overlaps]

    retained_index = eligible_index.difference(purged_index)
    retained = training.loc[retained_index]

    retained_released = bool((
        (retained["target_period_end"] <= fold.training_cutoff)
        & (retained["target_known_at"] <= fold.training_cutoff)
    ).all())
    retained_no_overlap = evaluation.empty or not bool((
        (retained["target_period_start"] <= evaluation_end)
        & (retained["target_period_end"] >= evaluation_start)
    ).any())
    evaluation_not_leaked = evaluation.empty or bool(
        (evaluation["target_known_at"] > evaluation["origin"]).all()
    )
    passed = retained_released and retained_no_overlap and evaluation_not_leaked
    return {
        "training_rows": len(training),
        "unavailable_or_late_labels": len(available_training) - len(eligible_index),
        "purged_training_rows": len(purged_index),
        "purged_training_positions": purged_index.tolist(),
        "eligible_training_rows": len(retained_index),
        "retained_released": retained_released,
        "retained_no_overlap": retained_no_overlap,
        "evaluation_not_leaked": evaluation_not_leaked,
        "status": "passed" if passed else "failed",
    }


# Scoped to h=1: eligible_label_positions requires pairwise non-overlapping
# candidate intervals, which only the h=1 CPI target satisfies (h=3/6/12
# overlap by construction and are covered by the Task 2.1.3 contract check).
purge_rows = []
fold_sets_h1 = {"expanding": expanding_folds_by_horizon[1]}
fold_sets_h1.update({
    window_name: window_folds
    for (window_name, horizon), window_folds in rolling_folds_by_horizon.items()
    if horizon == 1
})
for window_name, window_folds in fold_sets_h1.items():
    for fold in window_folds:
        purge_rows.append({"window": window_name, "fold": fold.fold_id, **audit_fold_purge(cpi_target_df, fold)})

# Deliberate leak: back-date one evaluation label's known_at before its own origin.
# This must show "failed" to prove the verdict is falsifiable, not a constant.
leak_fold = expanding_folds_by_horizon[1][0]
leaked_target = cpi_target_df.copy()
leak_position = (list(leak_fold.validation_positions) + list(leak_fold.test_positions))[0]
leaked_target.loc[leak_position, "target_known_at"] = (
    leaked_target.loc[leak_position, "origin"] - pd.Timedelta(days=1)
)
purge_rows.append({
    "window": "deliberate_leak_demo",
    "fold": leak_fold.fold_id,
    **audit_fold_purge(leaked_target, leak_fold),
})

purge_audit = pd.DataFrame(purge_rows)
assert (purge_audit.loc[purge_audit["window"].eq("deliberate_leak_demo"), "status"] == "failed").all()
purge_audit


# ## Task 2.1.3 - Embargo and purge audit
# 
# `len(embargo_positions) == expanding_policy.embargo_months` only compared a fold to the policy that built it, so it passed by construction, and the fold geometry itself used a flat purge=0/embargo=5 regardless of horizon. Folds are now built per horizon in the two cells above with PR-3.4's purge = h and PR-3.5's embargo = max(3, h-1), so this cell instead calls `assert_embargo_sufficient` and `assert_purge_matches_horizon` from `abacus_core.experiment_contracts` across every horizon in `CPI_HORIZONS`, for every fold set that was actually built — expanding folds, plus any rolling window whose `rolling_status` has been verified (currently none: rolling stays `"pending"` until a real fitted-consumer audit exists, so `RollingUnavailableError` is raised and caught in the rolling-folds cell instead of being silently bypassed). A synthetic fold with a deliberately insufficient embargo is included to prove the check is falsifiable.

# In[ ]:


from abacus_core.experiment_contracts import (
    ContractViolation,
    assert_embargo_sufficient,
    assert_purge_matches_horizon,
    required_embargo_months,
)
from abacus_core.timing import FoldWindow

all_fold_sets = {
    ("expanding", horizon): window_folds
    for horizon, window_folds in expanding_folds_by_horizon.items()
}
all_fold_sets.update(rolling_folds_by_horizon)

embargo_rows = []
for (window_name, horizon), window_folds in all_fold_sets.items():
    for fold in window_folds:
        try:
            assert_embargo_sufficient(fold, horizon)
            embargo_status, embargo_failure = "passed", None
        except ContractViolation as error:
            embargo_status, embargo_failure = "failed", str(error)
        try:
            assert_purge_matches_horizon(fold, horizon)
            purge_status, purge_failure = "passed", None
        except ContractViolation as error:
            purge_status, purge_failure = "failed", str(error)
        embargo_rows.append({
            "window": window_name,
            "fold": fold.fold_id,
            "horizon": horizon,
            "embargo_months": len(fold.embargo_positions),
            "required_embargo_months": required_embargo_months(horizon),
            "embargo_status": embargo_status,
            "embargo_failure": embargo_failure,
            "purge_months": len(fold.purge_positions),
            "purge_status": purge_status,
            "purge_failure": purge_failure,
        })


def make_synthetic_fold(embargo_months, purge_months, fold_id=999):
    """A structurally valid FoldWindow with an explicitly sized embargo/purge, for a falsifiability check."""
    train_months, test_months = 36, 4
    gap = purge_months + embargo_months
    total = train_months + gap + test_months
    months = tuple(pd.date_range("2000-01-31", periods=total, freq="ME"))
    train = tuple(range(train_months))
    purge = tuple(range(train_months, train_months + purge_months))
    embargo = tuple(range(train_months + purge_months, train_months + gap))
    test = tuple(range(train_months + gap, total))
    dummy_policy = TimingPolicy(
        validation_months=0, test_months=test_months,
        embargo_months=embargo_months, purge_months=purge_months,
    )
    return FoldWindow(
        train_positions=train, validation_positions=(), test_positions=test,
        purge_positions=purge, embargo_positions=embargo,
        month_ends=months, policy_identity=dummy_policy.identity, fold_id=fold_id,
    )


# Deliberate violation: a flat 5-month embargo at h=12, where PR-3.5 requires
# 11. This must show "failed" to prove the check is falsifiable.
violation_fold = make_synthetic_fold(embargo_months=5, purge_months=12)
try:
    assert_embargo_sufficient(violation_fold, 12)
    violation_status = "passed"
except ContractViolation:
    violation_status = "failed"
embargo_rows.append({
    "window": "deliberate_violation_demo",
    "fold": violation_fold.fold_id,
    "horizon": 12,
    "embargo_months": len(violation_fold.embargo_positions),
    "required_embargo_months": required_embargo_months(12),
    "embargo_status": violation_status,
    "embargo_failure": None,
    "purge_months": len(violation_fold.purge_positions),
    "purge_status": None,
    "purge_failure": None,
})

embargo_audit = pd.DataFrame(embargo_rows)
assert (embargo_audit.loc[embargo_audit["window"].eq("deliberate_violation_demo"), "embargo_status"] == "failed").all()
print(embargo_audit["embargo_status"].value_counts().to_string())
print(embargo_audit["purge_status"].value_counts().to_string())
embargo_audit


# ## Step 2.1 outcomes
# 
# - **Rolling-origin generator:** both 5-year and 10-year policies now declare PR-3.4/PR-3.5's per-horizon purge (`h`) and embargo (`max(3, h-1)`) with no in-fold validation block (PR-3.8). `rolling_status` stays `"pending"` for both: no grantor in this repo has performed the fitted-consumer membership audit the `timing` module docstring requires, so `build_monthly_folds` raises `RollingUnavailableError` for every rolling policy above rather than the notebook self-declaring `"verified"`. `tests/shared/test_timing.py::test_rolling_folds_reproduce_blueprint_v5_label_counts` is the reference for what a verified 10-year policy produces (116/114/109/97 labels per fold at h=1/3/6/12, 26 folds).
# - **Purging:** `CPIAUCNS` target intervals and release dates are constructed from `master_events.csv`. The label-interval purge audit (Task 2.1.2) is scoped to h=1, the one horizon whose targets don't overlap by construction; all 4 expanding folds pass with zero unavailable/late labels and zero overlapping training labels, and a deliberate leak is included to prove the verdict is falsifiable.
# - **Embargoing:** the fold-position contract audit (Task 2.1.3) now runs `assert_embargo_sufficient` and `assert_purge_matches_horizon` at every horizon in `CPI_HORIZONS`, against every fold set actually built (expanding folds here; rolling folds only once a policy is verified). A synthetic fold with a deliberately short embargo is included and correctly fails.
# 
# **Integration note:** the notebook computes `eligible_training_rows` and `purged_training_positions`. Model, scaler, graph, and diagnostic consumers must use those positions rather than the raw fold training positions.
