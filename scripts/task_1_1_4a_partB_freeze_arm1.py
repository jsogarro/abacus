# One-time Arm 1 freeze. Not pasted into the notebook.
# Run once, after STOP-C0, with ABACUS_WRITE_FROZEN=1.
# Reuses the 1.3.0 defs and arm1_determination from the notebook-bound cells.
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels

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
ASOF = pd.Timestamp("1999-12-31")
WINDOW_START = pd.Period("1990-01", freq="M")
WINDOW_END = pd.Period("1999-12", freq="M")
ROUTE_A = ("CPILFENS", "CPIUFDNS", "CPIENGNS")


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


def main() -> int:
    if os.environ.get("ABACUS_WRITE_FROZEN") != "1":
        print("STOP: set ABACUS_WRITE_FROZEN=1 to write the frozen JSON once")
        return 2
    if statsmodels.__version__ != "0.14.6":
        print(f"STOP-C1 statsmodels {statsmodels.__version__}")
        return 3

    core_path = CORE_PATH
    meta_path = META_PATH
    core = json.loads(core_path.read_text(encoding="utf-8"))
    if core.get("arm1_stationarity") is not None:
        print("STOP: arm1_stationarity is already set; the freeze is not rerun")
        return 2

    history_ns = load_defs(HERE / "task_1_3_0_frequency_dispatcher.py")
    flag_ns = load_defs(HERE / "task_1_1_4a_config_freeze.py")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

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
    events = events.loc[events["series"].isin(nodes) & (events["state"] == "finite") & events["value"].notna()]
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
    frozen_series = {}
    diagnostics = {}
    for series in nodes:
        column = levels[series].copy()
        column.name = series
        try:
            result = flag_ns["arm1_determination"](column)
        except RuntimeError as error:
            print(error)
            return 3
        frozen_series[series] = {"decision": result["decision"], "reason": result["reason"]}
        series_flags = flags.loc[flags["series"] == series]
        proxy_count = int(series_flags["vintage_proxy"].astype(bool).sum()) if len(series_flags) else 0
        proxy_share = float(series_flags["vintage_proxy"].astype(bool).mean()) if len(series_flags) else 0.0
        diagnostics[series] = {
            "arm1_class": policies[series]["arm1_class"],
            "n_obs": result["n_obs"],
            "adf_stat": result.get("adf_stat"),
            "adf_p": result.get("adf_p"),
            "adf_lag": result.get("adf_lag"),
            "kpss_stat": result.get("kpss_stat"),
            "kpss_p": result.get("kpss_p"),
            "kpss_lags": result.get("kpss_lags"),
            "adf_rej": result.get("adf_rej"),
            "kpss_rej": result.get("kpss_rej"),
            "proxy_count": proxy_count,
            "proxy_share": proxy_share,
            "warnings": result.get("warnings", []),
        }
        adf_p = "" if result.get("adf_p") is None else f"{result['adf_p']:.6g}"
        kpss_p = "" if result.get("kpss_p") is None else f"{result['kpss_p']:.6g}"
        print(
            f"{series} class {policies[series]['arm1_class']} n {result['n_obs']} "
            f"adf_p {adf_p or 'na'} kpss_p {kpss_p or 'na'} {result['decision']} {result['reason']} proxy_share {proxy_share:.4f}"
        )

    for series in nodes:
        count = int((flags["series"] == series).sum() and flags.loc[flags["series"] == series, "vintage_proxy"].astype(bool).sum())
        print(f"proxy_rows {series} {count}")

    core["arm1_stationarity"] = {
        "rule": "A-6.2/PR-5.1 as operationalized by D-09/D-10",
        "asof": "1999-12-31",
        "window": ["1990-01", "1999-12"],
        "statsmodels": statsmodels.__version__,
        "series": frozen_series,
    }
    text = canonical_config(core)
    core_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    core_path.write_text(text + "\n", encoding="utf-8")
    meta["core_sha256"] = core_sha
    meta["decisions_filing"] = "PR #144"
    meta["arm1_route_a"] = {series: "route_a_not_a_node" for series in ROUTE_A}
    meta["arm1_diagnostics"] = diagnostics
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"core_sha256 {core_sha}")
    print("route_a", ",".join(ROUTE_A))
    return 0


if __name__ == "__main__":
    sys.exit(main())
