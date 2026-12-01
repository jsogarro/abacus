# One-time Arm 2 V-7 freeze. Not pasted into the notebook.
# Run once, after STOP-3b, with ABACUS_WRITE_FROZEN=1.
# Reuses the 1.3.0 defs and abacus_core.tuning.ffd.arm2_determination; pre-2000 history only.
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels

from abacus_core.tuning.ffd import absent_series, arm2_determination
from abacus_core.model.run_specs import test_fold_ids
from abacus_core.timing import FoldWindow, TimingPolicy

HORIZONS = (1, 3, 6, 12)
ROLLING_SPAN_MONTHS = 120
TEST_MONTHS = 3


def repo_root(start: Path) -> Path:
    marker = Path("data/derived-v5/master_events.csv")
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / marker).is_file():
            return candidate
    raise FileNotFoundError("master_events.csv was not found")


HERE = Path(__file__).resolve().parent
ROOT = repo_root(HERE)
CORE_PATH = ROOT / "config" / "frozen_series_config_v1.json"
META_PATH = ROOT / "config" / "series_config_metadata_v1.json"
OUT_PATH = ROOT / "config" / "frozen_arm2_ffd_v1.json"
FEATURES_PATH = ROOT / "data" / "derived-v5" / "master_features_source-preview-v5-monthly-native-level-v1.csv"
ASOF = pd.Timestamp("1999-12-31")
WINDOW_START = pd.Period("1990-01", freq="M")
WINDOW_END = pd.Period("1999-12", freq="M")


def load_defs(path: Path) -> dict:
    cells = re.split(r"^# %%", path.read_text(encoding="utf-8"), flags=re.M)
    ns = {"__name__": "defs", "pd": pd, "np": np}
    for cell in cells:
        if cell.startswith(" [defs]"):
            body = cell.split("\n", 1)[1]
            exec(compile(body, str(path), "exec"), ns)
    return ns


def canonical_config(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def phase3_policy(h: int) -> TimingPolicy:
    return TimingPolicy(
        mode="rolling",
        rolling_window_years=10,
        validation_months=0,
        test_months=TEST_MONTHS,
        embargo_months=max(3, h - 1),
        purge_months=h,
        stage_id="3.1.2",
        rolling_status="pending",
    )


def rolling_folds_for_horizon(month_ends, h: int) -> tuple[FoldWindow, ...]:
    # Mirrors the notebook's rolling_folds_for_horizon line for line. The two
    # assertions in a5_mask are what catch a drift in this copy or the month grid.
    embargo_months = max(3, h - 1)
    gap = h + embargo_months
    window = ROLLING_SPAN_MONTHS - gap
    identity = phase3_policy(h).identity
    stamps = tuple(pd.Timestamp(value) for value in month_ends)
    folds = []
    fold_id = 0
    while True:
        train_end = window + TEST_MONTHS * fold_id
        purge_end = train_end + h
        embargo_end = train_end + gap
        test_end = embargo_end + TEST_MONTHS
        if test_end > len(stamps):
            break
        folds.append(
            FoldWindow(
                train_positions=tuple(range(train_end - window, train_end)),
                validation_positions=(),
                test_positions=tuple(range(embargo_end, test_end)),
                purge_positions=tuple(range(train_end, purge_end)),
                embargo_positions=tuple(range(purge_end, embargo_end)),
                month_ends=stamps,
                policy_identity=identity,
                fold_id=fold_id,
            )
        )
        fold_id += 1
    return tuple(folds)


def a5_mask(document: dict, levels: pd.DataFrame, month_ends) -> dict:
    """D-111's A-5 trigger over the 64 test folds, per horizon (facts only)."""
    observation_starts = {
        name: levels[name].first_valid_index()
        for name in sorted(document["series"])
        if document["series"][name]["eligible"] and document["series"][name]["d"] < 1.0
    }
    per_horizon = {}
    per_series = {name: 0 for name in observation_starts}
    affected = 0
    test_folds = 0
    for h in HORIZONS:
        folds = rolling_folds_for_horizon(month_ends, h)
        assert len(folds) == 104, f"h {h}: {len(folds)} folds, expected 104"
        assert folds[103].test_end == pd.Timestamp("2025-12-31"), (
            f"h {h}: last test_end {folds[103].test_end}, expected 2025-12-31"
        )
        ids = test_fold_ids(folds)
        assert len(ids) == 64, f"h {h}: {len(ids)} test folds, expected 64"
        test_folds = len(ids)
        count = 0
        for fold_id in ids:
            absent = absent_series(
                document, observation_starts, folds[fold_id].train_start.to_period("M")
            )
            if absent:
                count += 1
                affected += 1
                for name in absent:
                    per_series[name] += 1
        # String keys so the canonical text sorts them the same as the parsed file.
        per_horizon[str(h)] = count
    return {
        "test_folds": test_folds,
        "affected_folds": affected,
        "per_horizon": per_horizon,
        "series": per_series,
    }


def main() -> int:
    if os.environ.get("ABACUS_WRITE_FROZEN") != "1":
        print("STOP: set ABACUS_WRITE_FROZEN=1 to write the frozen JSON once")
        return 2
    if statsmodels.__version__ != "0.14.6":
        print(f"STOP-C1 statsmodels {statsmodels.__version__}")
        return 3
    rewrite = os.environ.get("ABACUS_REWRITE_FROZEN") == "1"
    if OUT_PATH.exists() and not rewrite:
        print("STOP: the Arm 2 FFD freeze already exists; it is not rerun")
        return 2
    if OUT_PATH.exists() and rewrite:
        old_text = OUT_PATH.read_text(encoding="utf-8")
        old_digest = hashlib.sha256(
            canonical_config(json.loads(old_text)).encode("utf-8")
        ).hexdigest()
        print(f"REWRITE old sha256 {old_digest}")

    core = json.loads(CORE_PATH.read_text(encoding="utf-8"))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    history_ns = load_defs(HERE / "task_1_3_0_frequency_dispatcher.py")

    nodes = [core["node_set"]["target"], *core["node_set"]["predictors"]]
    registry = json.loads((ROOT / "config" / "alfred_series.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in registry["series"]}
    policies = {}
    for series in nodes:
        row = by_id[series]
        frozen = core["series"][series]
        policies[series] = {
            "series": series,
            "native_cadence": row["native_cadence"],
            "mode": row["aggregation"]["mode"],
            "period_policy": row["period_policy"],
            "cross_month_week": row["aggregation"]["cross_month_week"],
            "L_s": frozen["publication_lag_months"],
            "arm1_class": frozen["arm1_class"],
            "log_or_arcsinh": frozen.get("log_or_arcsinh"),
            "vintage_class": meta["series"][series]["vintage_class"],
        }
    first_vintages = {series: meta["series"][series]["first_vintage"] for series in nodes}

    events = pd.read_csv(
        ROOT / "data" / "derived-v5" / "master_events.csv",
        usecols=["series", "period_start", "period_end", "known_at", "value", "version", "state"],
        dtype={"series": "string", "version": "string", "state": "string", "value": "float64"},
        parse_dates=["period_start", "period_end"],
    )
    events = events.loc[
        events["series"].isin(nodes) & (events["state"] == "finite") & events["value"].notna()
    ]
    events["known_at"] = pd.to_datetime(events["known_at"], utc=True).dt.tz_localize(None)
    events["version"] = events["version"].astype(str)
    events_by_series = {
        series: frame.drop(columns=["state"]).reset_index(drop=True)
        for series, frame in events.groupby("series", observed=True)
    }

    history, flags = history_ns["monthly_history_asof"](
        events_by_series, ASOF, policies, first_vintages, fallback=True,
    )
    history = history.loc[(history.index >= WINDOW_START) & (history.index <= WINDOW_END)]
    flags = flags.loc[(flags["ref_month"] >= WINDOW_START) & (flags["ref_month"] <= WINDOW_END)].copy()
    if len(history.index) and history.index.max() > WINDOW_END:
        print(f"STOP-C1 window max {history.index.max()}")
        return 3
    non_proxy = flags.loc[~flags["vintage_proxy"].astype(bool) & flags["last_known_at"].notna()]
    leaked = non_proxy.loc[non_proxy["last_known_at"] > ASOF]
    if len(leaked):
        print("STOP-C1 non-proxy last_known_at after 1999-12-31")
        print(leaked.head(20).to_string(index=False))
        return 3

    levels = history_ns["represent_levels"](history, policies)
    target = core["node_set"]["target"]
    eligible = {name: True for name in nodes}
    eligible_true = {name for name in nodes if eligible[name]}
    print(f"eligible {len(eligible_true)} {sorted(eligible_true)}")
    assert len(eligible_true) == 30, f"eligible count {len(eligible_true)}, expected 30"
    assert eligible_true == set(nodes), "eligible set is not every node"

    document = arm2_determination(levels, eligible=eligible)

    month_ends = pd.to_datetime(pd.read_csv(FEATURES_PATH, usecols=["origin"])["origin"])
    month_ends = month_ends.drop_duplicates().sort_values()
    mask = a5_mask(document, levels, month_ends)

    headline = document["headline"]
    cpi = document["series"][target]
    assert cpi["reason"] == "inflation_representation", cpi["reason"]
    assert float(cpi["d"]) == 1.0
    searched = sum(1 for entry in document["series"].values() if entry["reason"] == "ok")
    headline_text = (
        f"Arm 2 V-7: {headline['below_one']} of {searched} FFD-searched series land below "
        f"d*=1; {target} held at its Arm 1 log change; L_max=92; cap rejected every d<1 for "
        f"{headline['cap_rejected_every_d']} series; A-5: {mask['affected_folds']} of "
        f"{mask['test_folds']} test folds."
    )
    document.update({
        "asof": "1999-12-31",
        "window": ["1990-01", "1999-12"],
        "statsmodels": statsmodels.__version__,
        "source": "data/derived-v5/master_events.csv",
        "target": target,
        "eligibility_rule": (
            "CPIAUCNS stays at Arm 1's one-month log change and is not searched; "
            "every other node is eligible. A series with fewer than 84 observed months "
            "strictly before 2000 is not searched (d = 1, reason below_floor)"
        ),
        "policies_digest": hashlib.sha256(
            canonical_config({name: policies[name]["arm1_class"] for name in nodes}).encode("utf-8")
        ).hexdigest(),
        "a5_mask": mask,
        "headline_text": headline_text,
    })

    print(headline_text)
    print(
        f"{'series':<26}{'class':<7}{'months':>7}{'nat_d':>7}{'nat_l':>7}"
        f"{'d':>6}{'l':>5}{'cap':>6}{'range':>14}{'infeas':>8}"
    )
    for name in nodes:
        entry = document["series"][name]
        low, high = entry["feasible_range"]
        span = "none" if low is None or high is None else f"{low:.2f}-{high:.2f}"
        print(
            f"{name:<26}{policies[name]['arm1_class']:<7}{entry['history_months']:>7}"
            f"{entry['natural_d']:>7.2f}{entry['natural_l']:>7}{entry['d']:>6.2f}{entry['l']:>5}"
            f"{str(entry['cap_binding']):>6}{span:>14}{len(entry['infeasible']):>8}"
        )
    print(f"eligible {headline['eligible']}")
    print(f"below_one {headline['below_one']}")
    print(f"cpi_reason {cpi['reason']}")
    print(f"l_max {document['l_max']:.1f}")
    assert float(document["l_max"]) == 92.0, f"l_max {document['l_max']} is not DU-020's 92"
    print(f"cap_rejected_every_d {headline['cap_rejected_every_d']}")
    print(f"a5_test_folds {mask['test_folds']} affected {mask['affected_folds']}")
    print(f"a5_per_horizon {mask['per_horizon']}")
    print("a5_series", {name: count for name, count in mask["series"].items() if count})

    text = canonical_config(document)
    assert canonical_config(json.loads(text)) == text, "the freeze text is not its own canonical form"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    OUT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"OUT_PATH {OUT_PATH}")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
