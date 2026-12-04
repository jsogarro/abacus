"""Rolling folds, Granger HAC-Wald families, BH edge sets, the fallback graph and the edge cache.

Tasks 3.1.2, 3.1.3, 3.4.1 (edge digest and cache helpers) and 3.4.2, moved here from the
notebook without change.  ``tuning/graph.py`` extracts the blocks it needs from this
file by exact marker line, so each constant stays on a line of its own and the
signatures of the extracted functions must not be re-wrapped or annotated.

The bodies are intentionally unannotated: ``tests/shared/test_phase3_modules.py`` pins them
byte for byte to the notebook export while the notebook still defines its own copies.
"""
import hashlib
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from abacus_core.model.wild_bootstrap import wild_hc3_pvalue
from abacus_core.timing import FoldWindow, TimingPolicy
from abacus_core.experiment_contracts import last_label_eligible_origin, EdgeSet


GRANGER_P = 6
FOURIER_K = 2
BH_Q = 0.05
HORIZONS = (1, 3, 6, 12)
MIN_DF_RESID = 30
ROLLING_SPAN_MONTHS = 120
TEST_MONTHS = 3
ORIGIN_STEP_MONTHS = 1
FIXEDB_DRAWS = 200_000
FIXEDB_CHUNK = 10_000
FIXEDB_SEED_BASE = 2026
FIXEDB_PINNED_QUANTILES = {
    (114, 4): (17.592515749366, 25.166326929897, 36.588476576280),
    (109, 5): (19.105011249876, 27.733580507255, 40.625601271717),
    (97, 11): (31.851306166507, 48.862231599097, 76.320121390254),
}
_CAUSE_COLS = (7, 8, 9, 10, 11, 12)


def nw_bandwidth(h):
    return max(h - 1, 4)


def primary_reference(h):
    if h <= ORIGIN_STEP_MONTHS:
        return "wild_hc3"
    return "fixedb"


def fixedb_reference(n, L):
    rng = np.random.default_rng(FIXEDB_SEED_BASE + 1000 * L + n)
    chunks = []
    for _ in range(FIXEDB_DRAWS // FIXEDB_CHUNK):
        draws = rng.standard_normal((FIXEDB_CHUNK, n, GRANGER_P))
        centered = draws - draws.mean(axis=1, keepdims=True)
        meat = np.einsum("rti,rtj->rij", centered, centered)
        for lag in range(1, L + 1):
            gamma = np.einsum("rti,rtj->rij", centered[:, lag:], centered[:, :-lag])
            weight = 1.0 - lag / (L + 1.0)
            meat = meat + weight * (gamma + np.transpose(gamma, (0, 2, 1)))
        omega = meat / n
        z = np.sqrt(n) * draws.mean(axis=1)
        solved = np.linalg.solve(omega, z[..., None])[..., 0]
        chunks.append(np.einsum("ri,ri->r", z, solved))
    return np.sort(np.concatenate(chunks))


def fixedb_pvalue(W, n, L, ref_cache):
    key = (n, L)
    if key not in ref_cache:
        ref_cache[key] = fixedb_reference(n, L)
    ref = ref_cache[key]
    return (len(ref) - np.searchsorted(ref, W, side="left") + 1) / (len(ref) + 1)


def phase3_policy(h):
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


def rolling_folds_for_horizon(month_ends, h):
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


def fourier2(periods):
    index = pd.PeriodIndex(periods, freq="M")
    month = np.asarray(index.month, dtype=float)
    columns = []
    for harmonic in range(1, FOURIER_K + 1):
        angle = 2.0 * np.pi * harmonic * month / 12.0
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))
    return np.column_stack(columns)


def horizon_dependent(d_y, h, scale=1.0):
    leads = [d_y.shift(-step) for step in range(1, h + 1)]
    return pd.concat(leads, axis=1).mean(axis=1, skipna=False) * scale


def candidate_pairs(nodes, overlap_pairs):
    blocked = {frozenset(pair) for pair in overlap_pairs}
    admissible = []
    excluded = []
    for cause in sorted(nodes):
        for effect in sorted(nodes):
            if cause == effect:
                continue
            pair = (cause, effect)
            if frozenset(pair) in blocked:
                excluded.append(pair)
            else:
                admissible.append(pair)
    return admissible, excluded


def pair_design(d_y, z_x, h, rows, scale):
    index = pd.PeriodIndex(rows, freq="M")
    y = horizon_dependent(d_y, h, scale).reindex(index).to_numpy(dtype=float)
    own = [d_y.shift(lag).reindex(index).to_numpy(dtype=float) for lag in range(GRANGER_P)]
    cause = [z_x.shift(lag).reindex(index).to_numpy(dtype=float) for lag in range(GRANGER_P)]
    design = np.column_stack([np.ones(len(index)), *own, *cause, fourier2(index)])
    if design.shape[1] != 1 + 2 * GRANGER_P + 2 * FOURIER_K:
        raise AssertionError("design width is not 17")
    if tuple(range(7, 13)) != _CAUSE_COLS:
        raise AssertionError("cause columns are not 7..12")
    finite = np.isfinite(y) & np.isfinite(design).all(axis=1)
    return y[finite], design[finite], index[finite]


def _restriction(n_cols, cause_cols):
    restriction = np.zeros((len(cause_cols), n_cols))
    for row, col in enumerate(cause_cols):
        restriction[row, col] = 1.0
    return restriction


def hac_wald_statsmodels(y, X, cause_cols, L):
    if len(cause_cols) != GRANGER_P:
        raise AssertionError("cause restriction is not length 6")
    fitted = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": L, "kernel": "bartlett", "use_correction": True},
    )
    contrast = fitted.wald_test(_restriction(X.shape[1], cause_cols), use_f=True, scalar=True)
    stat = float(np.asarray(contrast.statistic).reshape(-1)[0])
    return {
        "stat": stat,
        "wald": GRANGER_P * stat,
        "p_F": float(np.asarray(contrast.pvalue).reshape(-1)[0]),
        "df_resid": int(fitted.df_resid),
        "n_obs": int(fitted.nobs),
    }


def hac_wald_numpy(y, X, cause_cols, L):
    if len(cause_cols) != GRANGER_P:
        raise AssertionError("cause restriction is not length 6")
    n_obs, n_cols = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - X @ beta
    scores = X * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, L + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        weight = 1.0 - lag / (L + 1.0)
        meat = meat + weight * (gamma + gamma.T)
    meat = meat * (n_obs / (n_obs - n_cols))
    inverse = np.linalg.inv(X.T @ X)
    covariance = inverse @ meat @ inverse
    cause = np.asarray(cause_cols)
    middle = covariance[np.ix_(cause, cause)]
    wald = float(beta[cause] @ np.linalg.solve(middle, beta[cause]))
    df_resid = n_obs - n_cols
    stat = wald / GRANGER_P
    return {
        "stat": stat,
        "wald": wald,
        "p_F": float(stats.f.sf(stat, GRANGER_P, df_resid)),
        "df_resid": int(df_resid),
        "n_obs": int(n_obs),
    }


def ols_f_test(y, X, cause_cols):
    if len(cause_cols) != GRANGER_P:
        raise AssertionError("cause restriction is not length 6")
    fitted = sm.OLS(y, X).fit()
    contrast = fitted.f_test(_restriction(X.shape[1], cause_cols))
    return {
        "stat_ols": float(np.asarray(contrast.fvalue).reshape(-1)[0]),
        "p_ols": float(np.asarray(contrast.pvalue).reshape(-1)[0]),
        "df_resid": int(fitted.df_resid),
        "n_obs": int(fitted.nobs),
    }


def granger_rows(fold, h):
    bound = last_label_eligible_origin(fold, h)
    kept = []
    for position in fold.train_positions:
        stamp = pd.Timestamp(fold.month_ends[position])
        if stamp <= bound:
            kept.append(stamp.to_period("M"))
    return pd.PeriodIndex(kept, freq="M")


def _blank_row(fold_id, h, cause, effect, status):
    return {
        "fold_id": fold_id,
        "h": h,
        "cause": cause,
        "effect": effect,
        "status": status,
        "n_obs": np.nan,
        "df_resid": np.nan,
        "reference": primary_reference(h),
        "stat_primary": np.nan,
        "p_raw": np.nan,
        "stat": np.nan,
        "wald": np.nan,
        "p_F": np.nan,
        "stat_ols": np.nan,
        "p_ols": np.nan,
    }


def run_granger_family(d, z, fold, h, nodes, overlap_pairs, ref_cache, cpi_id="CPIAUCNS"):
    rows = granger_rows(fold, h)
    bound = last_label_eligible_origin(fold, h).to_period("M")
    assert rows[-1] <= bound
    admissible, excluded = candidate_pairs(nodes, overlap_pairs)
    records = []
    for cause, effect in excluded:
        records.append(_blank_row(fold.fold_id, h, cause, effect, "overlap"))
    bandwidth = nw_bandwidth(h)
    reference = primary_reference(h)
    for cause, effect in admissible:
        scale = 1200.0 if cpi_id is not None and effect == cpi_id else 1.0
        y, design, _kept = pair_design(d[effect], z[cause], h, rows, scale)
        n_obs, n_cols = design.shape
        df_resid = n_obs - n_cols
        if df_resid < MIN_DF_RESID:
            row = _blank_row(fold.fold_id, h, cause, effect, "insufficient_df")
            row["n_obs"] = n_obs
            row["df_resid"] = df_resid
            records.append(row)
            continue
        if np.linalg.matrix_rank(design) < n_cols:
            row = _blank_row(fold.fold_id, h, cause, effect, "rank_deficient")
            row["n_obs"] = n_obs
            row["df_resid"] = df_resid
            records.append(row)
            continue
        hac = hac_wald_statsmodels(y, design, _CAUSE_COLS, bandwidth)
        ols = ols_f_test(y, design, _CAUSE_COLS)
        if reference == "wild_hc3":
            stat_primary, p_raw = wild_hc3_pvalue(y, design, _CAUSE_COLS, f"{fold.fold_id}|{h}|{cause}|{effect}")
        else:
            stat_primary = hac["stat"]
            p_raw = fixedb_pvalue(hac["wald"], hac["n_obs"], bandwidth, ref_cache)
        records.append({
            "fold_id": fold.fold_id,
            "h": h,
            "cause": cause,
            "effect": effect,
            "status": "tested",
            "n_obs": hac["n_obs"],
            "df_resid": hac["df_resid"],
            "reference": reference,
            "stat_primary": stat_primary,
            "p_raw": p_raw,
            "stat": hac["stat"],
            "wald": hac["wald"],
            "p_F": hac["p_F"],
            "stat_ols": ols["stat_ols"],
            "p_ols": ols["p_ols"],
        })
    table = pd.DataFrame.from_records(records)
    return table.sort_values(["cause", "effect"], kind="mergesort").reset_index(drop=True)


def assert_fixedb_pins(refs):
    for (n, L), pins in FIXEDB_PINNED_QUANTILES.items():
        ref = refs[(n, L)]
        for q, pinned in zip((0.95, 0.99, 0.999), pins):
            got = float(ref[int(np.ceil(q * FIXEDB_DRAWS)) - 1])
            if abs(got - pinned) > 1e-9:
                raise AssertionError(f"STOP-312-FIXEDB {(n, L)} q {q}: {got} != {pinned}")


def bh_select(p, q=BH_Q):
    values = np.asarray(p, dtype=float)
    if values.ndim != 1:
        raise ValueError("p must be one-dimensional")
    if np.isnan(values).any():
        raise ValueError("p contains NaN")
    m = values.size
    reject = np.zeros(m, dtype=bool)
    adjusted = np.ones(m, dtype=float)
    if m == 0:
        return reject, adjusted
    order = np.argsort(values)
    ranked = values[order]
    ranks = np.arange(1, m + 1, dtype=float)
    below = ranked <= (ranks / m) * q
    reject_sorted = np.zeros(m, dtype=bool)
    if below.any():
        reject_sorted[: int(np.max(np.nonzero(below)[0])) + 1] = True
    raw = ranked * m / ranks
    adjusted_sorted = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    reject[order] = reject_sorted
    adjusted[order] = adjusted_sorted
    return reject, adjusted


def by_select(p, q=BH_Q):
    values = np.asarray(p, dtype=float)
    if values.ndim != 1:
        raise ValueError("p must be one-dimensional")
    if np.isnan(values).any():
        raise ValueError("p contains NaN")
    m = values.size
    reject = np.zeros(m, dtype=bool)
    if m == 0:
        return reject
    order = np.argsort(values)
    ranked = values[order]
    ranks = np.arange(1, m + 1, dtype=float)
    penalty = np.sum(1.0 / ranks)
    below = ranked <= (ranks / m) * q / penalty
    if below.any():
        reject_sorted = np.zeros(m, dtype=bool)
        reject_sorted[: int(np.max(np.nonzero(below)[0])) + 1] = True
        reject[order] = reject_sorted
    return reject


def raw_arm1_edgeset(results, fold, h, nodes, overlap_pairs):
    tested = results.loc[results["status"] == "tested"].sort_values(
        ["cause", "effect"], kind="mergesort",
    )
    p_raw = tested["p_raw"].to_numpy(dtype=float)
    reject, adjusted = bh_select(p_raw, BH_Q)
    by_reject = by_select(p_raw, BH_Q)
    f_reject, _f_adjusted = bh_select(tested["p_F"].to_numpy(dtype=float), BH_Q)
    edges = []
    statistic = {}
    p_value = {}
    q_bh = {}
    weight = {}
    binary = {}
    for row, keep, q_value in zip(tested.itertuples(index=False), reject, adjusted):
        if not keep:
            continue
        pair = (row.cause, row.effect)
        edges.append(pair)
        statistic[pair] = float(row.stat_primary)
        p_value[pair] = float(row.p_raw)
        q_bh[pair] = float(q_value)
        weight[pair] = float(-np.log10(q_value))
        binary[pair] = 1
    if len(results):
        reference = str(results["reference"].iloc[0])
    else:
        reference = primary_reference(h)
    record = {
        "node_set": tuple(nodes),
        "N": len(nodes),
        "arm_label": "arm1",
        "reference": reference,
        "m_tested": int(len(tested)),
        "n_bh": int(reject.sum()),
        "n_by": int(by_reject.sum()),
        "n_bh_F": int(f_reject.sum()),
        "q_bh": q_bh,
        "weight": weight,
        "binary": binary,
        "fallback": False,
    }
    edgeset = EdgeSet(
        fold=fold,
        edges=edges,
        estimator="granger",
        arm="arm1",
        lag_order=GRANGER_P,
        estimation_start=fold.train_start,
        estimation_end=last_label_eligible_origin(fold, h),
        horizon=h,
        statistic=statistic,
        p_value=p_value,
        excluded_pairs=frozenset(tuple(pair) for pair in overlap_pairs),
    )
    return edgeset, record


class GrangerArm1Estimator:
    name = "granger-bh-arm1"
    arm = "arm1"

    def __init__(self, horizon, ref_cache=None, overlap_pairs=()):
        self.horizon = horizon
        self.ref_cache = {} if ref_cache is None else ref_cache
        self.overlap_pairs = overlap_pairs

    def estimate(self, fold, series_ids, data):
        ids = sorted(series_ids)
        frame = pd.DataFrame(
            {series_id: data[series_id] for series_id in ids},
            index=pd.DatetimeIndex(fold.month_ends).to_period("M"),
        )
        results = run_granger_family(
            frame, frame, fold, self.horizon, ids, self.overlap_pairs, self.ref_cache, cpi_id=None,
        )
        return raw_arm1_edgeset(results, fold, self.horizon, ids, self.overlap_pairs)[0]


SPEARMAN_LAG = 1
MIN_CORR_OBS = 30
SA_EXCEPTION_SERIES = ("MEDCPIM158SFRBCLE", "TRMMEANCPIM158SFRBCLE", "CORESTICKM159SFRBATL")


def _period_series(values):
    series = pd.Series(values, dtype=float)
    if isinstance(series.index, pd.DatetimeIndex):
        series = series.copy()
        series.index = series.index.to_period("M")
    return series


def _lexical_pair(left, right):
    return (left, right) if left <= right else (right, left)


def _pair_set(edges):
    values = edges.edges if isinstance(edges, EdgeSet) else edges
    return {tuple(edge) for edge in values}


def lead_lag_spearman(z_x, z_y, rows, lag=SPEARMAN_LAG):
    origins = pd.PeriodIndex(rows, freq="M")
    cause = _period_series(z_x).reindex(origins - lag)
    effect = _period_series(z_y).reindex(origins)
    paired = pd.DataFrame({"cause": cause.to_numpy(dtype=float), "effect": effect.to_numpy(dtype=float)}).dropna()
    n_obs = int(len(paired))
    if n_obs < MIN_CORR_OBS or paired["cause"].nunique() < 2 or paired["effect"].nunique() < 2:
        return float("nan"), float("nan"), n_obs
    rho, p_value = stats.spearmanr(paired["cause"], paired["effect"])
    return float(rho), float(p_value), n_obs


def fallback_edgeset(z, fold, h, nodes, overlap_pairs):
    rows = granger_rows(fold, h)
    blocked = {_lexical_pair(left, right) for left, right in overlap_pairs}
    edges = []
    statistic = {}
    p_value = {}
    weight = {}
    for effect in nodes:
        best = None
        for cause in sorted(nodes):
            if cause == effect or _lexical_pair(cause, effect) in blocked:
                continue
            rho, p_raw, _n_obs = lead_lag_spearman(z[cause], z[effect], rows)
            if not np.isfinite(rho):
                continue
            magnitude = abs(rho)
            if best is None or magnitude > best[0]:
                best = (magnitude, cause, rho, p_raw)
        if best is None:
            continue
        pair = (best[1], effect)
        edges.append(pair)
        statistic[pair] = float(best[2])
        p_value[pair] = float(best[3])
        weight[pair] = float(best[0])
    record = {
        "node_set": tuple(nodes),
        "N": len(tuple(nodes)),
        "arm_label": "arm1",
        "reference": "spearman",
        "m_tested": 0,
        "n_bh": 0,
        "n_by": 0,
        "n_bh_F": 0,
        "q_bh": {},
        "weight": weight,
        "binary": {pair: 1 for pair in edges},
        "fallback": True,
    }
    edgeset = EdgeSet(
        fold=fold,
        edges=edges,
        estimator="correlation",
        arm="arm1",
        lag_order=SPEARMAN_LAG,
        estimation_start=fold.train_start,
        estimation_end=last_label_eligible_origin(fold, h),
        horizon=h,
        statistic=statistic,
        p_value=p_value,
        excluded_pairs=frozenset(tuple(pair) for pair in overlap_pairs),
    )
    return edgeset, record


def final_arm1_graph(raw, raw_record, z, fold, h, nodes, overlap_pairs):
    if len(raw.edges) >= 1:
        return raw, raw_record
    edgeset, record = fallback_edgeset(z, fold, h, nodes, overlap_pairs)
    record["n_bh"] = int(raw_record["n_bh"])
    record["n_by"] = int(raw_record["n_by"])
    record["n_bh_F"] = int(raw_record["n_bh_F"])
    record["m_tested"] = int(raw_record["m_tested"])
    record["reference"] = raw_record["reference"]
    record["node_set"] = tuple(raw_record["node_set"])
    record["N"] = int(raw_record["N"])
    return edgeset, record


def edge_jaccard(a, b):
    left = _pair_set(a)
    right = _pair_set(b)
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def fold_diagnostics(results, final_es, final_record, prev_final_es, nodes, proxy_series):
    tested = results.loc[results["status"] == "tested"]
    present = set(tested["cause"]).union(set(tested["effect"]))
    incoming = {node: 0 for node in nodes}
    outgoing = {node: 0 for node in nodes}
    for cause, effect in final_es.edges:
        outgoing[cause] = outgoing.get(cause, 0) + 1
        incoming[effect] = incoming.get(effect, 0) + 1
    n_nodes = len(tuple(nodes))
    n_isolate = sum(1 for node in nodes if incoming[node] == 0 and outgoing[node] == 0)
    sa_nodes = set(SA_EXCEPTION_SERIES)
    n_sa = sum(1 for cause, effect in final_es.edges if cause in sa_nodes or effect in sa_nodes)
    if prev_final_es is None:
        jaccard = float("nan")
    else:
        jaccard = edge_jaccard(final_es, prev_final_es)
    return {
        "fold_id": int(final_es.fold.fold_id),
        "h": int(final_es.horizon),
        "candidate_tests": int((results["status"] == "tested").sum()),
        "n_bh": int(final_record["n_bh"]),
        "n_by": int(final_record["n_by"]),
        "in_degree": tuple(incoming[node] for node in nodes),
        "out_degree": tuple(outgoing[node] for node in nodes),
        "n_isolate": int(n_isolate),
        "isolate_fraction": float(n_isolate / n_nodes) if n_nodes else float("nan"),
        "jaccard": float(jaccard),
        "fallback": bool(final_record["fallback"]),
        "n_present": int(len(present)),
        "n_sa_exception": int(n_sa),
        "n_proxy": int(len(proxy_series)),
        "n_bh_F": int(final_record["n_bh_F"]),
    }


def diagnostics_table(rows):
    columns = (
        "fold_id", "h", "candidate_tests", "n_bh", "n_by",
        "in_degree", "out_degree", "n_isolate", "isolate_fraction",
        "jaccard", "fallback", "n_present", "n_sa_exception", "n_proxy", "n_bh_F",
    )
    return pd.DataFrame(list(rows), columns=columns)


def expectation_findings(table):
    columns = ("h", "n_folds", "fallback_rate", "fallback_finding", "folds_outside_isolate_band", "isolate_finding")
    if table.empty:
        return pd.DataFrame(columns=columns)
    found = []
    for horizon, group in table.groupby("h", sort=True):
        rate = float(group["fallback"].mean())
        outside = int(((group["isolate_fraction"] < 0.30) | (group["isolate_fraction"] > 0.60)).sum())
        if rate < 0.10:
            fallback_text = "fallback rate is below 10% of folds"
        else:
            fallback_text = "fallback rate is 10% of folds or higher"
        isolate_text = f"{outside} of {len(group)} folds have an isolate fraction outside 30–60%"
        found.append({
            "h": int(horizon),
            "n_folds": int(len(group)),
            "fallback_rate": rate,
            "fallback_finding": fallback_text,
            "folds_outside_isolate_band": outside,
            "isolate_finding": isolate_text,
        })
    return pd.DataFrame(found, columns=columns)


def edges_canonical(final_edges):
    rows = []
    for fold_id, h in sorted(final_edges):
        edgeset, record = final_edges[(fold_id, h)]
        edges = sorted((str(cause), str(effect)) for cause, effect in edgeset.edges)
        rows.append({
            "edges": edges,
            "fallback": bool(record["fallback"]),
            "fold_id": int(fold_id),
            "h": int(h),
        })
    return json.dumps(rows, sort_keys=True, separators=(",", ":"))


def edges_digest(final_edges):
    return hashlib.sha256(edges_canonical(final_edges).encode("utf-8")).hexdigest()


def build_edge_cache(folds_by_h, final_edges, granger_results, overlap_pairs, nodes):
    cache = {}
    for fold_id, h in final_edges:
        edgeset, record = final_edges[(fold_id, h)]
        family, _excluded = candidate_pairs(nodes, overlap_pairs)
        cache[(fold_id, h)] = {
            "fold": folds_by_h[h][fold_id],
            "edgeset": edgeset,
            "record": record,
            "family": family,
            "results": granger_results[(fold_id, h)],
        }
    return cache


def edge_cache_get(cache, fold_id, h):
    return cache[(fold_id, h)]


def edge_cache_family(cache, fold_id, h):
    return edge_cache_get(cache, fold_id, h)["family"]


def edge_cache_coverage(cache):
    rows = []
    for fold_id, h in sorted(cache):
        record = cache[(fold_id, h)]["record"]
        rows.append({
            "fold_id": int(fold_id),
            "h": int(h),
            "N": int(record["N"]),
            "arm": "arm1",
        })
    return pd.DataFrame(rows)
