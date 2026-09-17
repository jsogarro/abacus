"""Tests for the Task 1.1.5 data contracts.

Every test asserts the FAILURE case raises. A contract that only passes on good input
is decoration; the value is entirely in what it refuses to construct.

Run: pytest test_contracts.py -v
"""

import datetime as dt

import pytest

from contracts import ContractViolation, EdgeSet, Fold, Forecast, RunRecord

D = dt.date


def make_fold(horizon=6, embargo=None, purge=6,
              train_start=D(2000, 1, 1), train_end=D(2009, 12, 1), origin=None):
    """A valid fold at the requested horizon, with the embargo PR-3.5 requires."""
    embargo = max(3, horizon - 1) if embargo is None else embargo
    if origin is None:
        months = purge + embargo
        origin = D(train_end.year + (train_end.month - 1 + months) // 12,
                   (train_end.month - 1 + months) % 12 + 1, 1)
    target = D(origin.year + (origin.month - 1 + horizon) // 12,
               (origin.month - 1 + horizon) % 12 + 1, 1)
    return Fold("F01", train_start, train_end, purge, embargo, origin, horizon, target)


# ------------------------------------------------------------------ Fold · Invariant 3
@pytest.mark.parametrize("horizon,expected_embargo", [(1, 3), (3, 3), (6, 5), (12, 11)])
def test_embargo_follows_pr_3_5(horizon, expected_embargo):
    """E = max(3, h-1). The target is MA(h-1) overlapping, so a fixed 3 leaks at h > 4."""
    assert make_fold(horizon=horizon).embargo_months == expected_embargo


@pytest.mark.parametrize("horizon,wrong_embargo", [(6, 3), (12, 3), (12, 5), (6, 4)])
def test_fixed_embargo_rejected(horizon, wrong_embargo):
    """The failure this whole class exists to prevent: a hardcoded 3-month embargo."""
    with pytest.raises(ContractViolation, match="PR-3.5"):
        make_fold(horizon=horizon, embargo=wrong_embargo)


def test_purge_and_embargo_must_fit_before_origin():
    with pytest.raises(ContractViolation, match="requires"):
        Fold("F", D(2000, 1, 1), D(2009, 12, 1), 6, 5, D(2010, 4, 1), 6, D(2010, 10, 1))


def test_target_date_must_equal_origin_plus_horizon():
    f = make_fold(horizon=6)
    with pytest.raises(ContractViolation, match="not origin"):
        Fold(f.fold_id, f.train_start, f.train_end, f.purge_months, f.embargo_months,
             f.origin, 6, D(2012, 1, 1))


def test_last_valid_training_origin_stops_h_months_short():
    """Origins past train_end - h would peek at a label inside the training window."""
    assert make_fold(horizon=6).last_valid_training_origin == D(2009, 6, 1)
    assert make_fold(horizon=12).last_valid_training_origin == D(2008, 12, 1)


# --------------------------------------------------------------- EdgeSet · Invariant 11
def test_edges_estimated_outside_training_window_rejected():
    """THE leakage tripwire: a graph built from data the fold could not have seen."""
    f = make_fold()
    with pytest.raises(ContractViolation, match="leakage"):
        EdgeSet("F01", f, [("WTI", "CPIAUCNS")], "granger", "arm1", 6,
                D(2000, 1, 1), D(2010, 6, 1))


def test_edges_inside_training_window_accepted():
    f = make_fold()
    e = EdgeSet("F01", f, [("WTI", "CPIAUCNS")], "granger", "arm1", 6,
                f.train_start, f.train_end)
    assert len(e.edges) == 1


def test_construction_overlap_pair_rejected():
    """TCU is industrial production over capacity. That edge is arithmetic, not economics."""
    f = make_fold()
    with pytest.raises(ContractViolation, match="construction-overlap"):
        EdgeSet("F01", f, [("TCU", "IPB50001N")], "granger", "arm1", 6,
                f.train_start, f.train_end,
                excluded_pairs=frozenset({("TCU", "IPB50001N")}))


def test_edgeset_must_carry_its_own_fold():
    f = make_fold()
    with pytest.raises(ContractViolation, match="does not match"):
        EdgeSet("F99", f, [], "granger", "arm1", 6, f.train_start, f.train_end)


def test_unknown_estimator_rejected():
    f = make_fold()
    with pytest.raises(ContractViolation, match="Unknown estimator"):
        EdgeSet("F01", f, [], "pearson", "arm1", 6, f.train_start, f.train_end)


def test_self_edge_rejected():
    f = make_fold()
    with pytest.raises(ContractViolation, match="self-edge"):
        EdgeSet("F01", f, [("WTI", "WTI")], "granger", "arm1", 6, f.train_start, f.train_end)


# ------------------------------------------------------------------------- Forecast
FROZEN = Forecast.FROZEN_TARGET_OBJECT


def test_superseded_target_object_rejected():
    """Stops a YoY figure being scored against a cumulative log-change forecast."""
    with pytest.raises(ContractViolation, match="pre-registered"):
        Forecast("F01", D(2010, 11, 1), 6, D(2011, 5, 1), "stgnn", "arm1", 42, 2.3,
                 "CPIAUCSL_yoy_fraction")


def test_forecast_target_date_must_match_horizon():
    with pytest.raises(ContractViolation, match="not origin"):
        Forecast("F01", D(2010, 11, 1), 6, D(2011, 11, 1), "stgnn", "arm1", 42, 2.3, FROZEN)


def test_valid_forecast_constructs():
    f = Forecast("F01", D(2010, 11, 1), 6, D(2011, 5, 1), "stgnn", "arm1", 42, 2.3, FROZEN)
    assert f.seed == 42


# --------------------------------------------------------------- RunRecord · Invariant 7
def base_run(**kw):
    args = dict(run_id="R1", code_commit="ea5335f", config_hash="c0", prereg_hash="p0",
                seed=1, hyperparameters={"lr": 0.001, "hidden": 16}, arm="arm1",
                timestamp=dt.datetime(2026, 9, 19, 12, 0))
    args.update(kw)
    return RunRecord(**args)


def test_manifest_hash_changes_when_an_input_changes():
    baseline = base_run().manifest_hash
    assert base_run(seed=2).manifest_hash != baseline
    assert base_run(config_hash="c1").manifest_hash != baseline
    assert base_run(code_commit="deadbeef").manifest_hash != baseline
    assert base_run(arm="arm2").manifest_hash != baseline
    assert base_run(hyperparameters={"lr": 0.01, "hidden": 16}).manifest_hash != baseline


def test_manifest_hash_stable_when_nothing_changes():
    """'iff' cuts both ways — a rerun of the same config must reproduce the hash."""
    assert base_run().manifest_hash == base_run().manifest_hash
    assert base_run(timestamp=dt.datetime(2027, 1, 1)).manifest_hash == base_run().manifest_hash


def test_hyperparameter_order_does_not_change_the_hash():
    a = base_run(hyperparameters={"lr": 0.001, "hidden": 16}).manifest_hash
    b = base_run(hyperparameters={"hidden": 16, "lr": 0.001}).manifest_hash
    assert a == b


def test_short_commit_rejected():
    with pytest.raises(ContractViolation, match="git hash"):
        base_run(code_commit="abc")
