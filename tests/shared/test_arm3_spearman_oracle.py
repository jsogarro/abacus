"""Independent acceptance oracle for the Arm 3 lag-1 Spearman graph estimator.

Issue #112, task 2.2.4c.  This file is written before the Arm 3 module exists:
every expectation below is computed here, from ``scipy.stats.spearmanr`` and
this file's own alignment, ranking and top-k code.  No project code feeds the
reference path, so a bug shared with the estimator cannot hide behind it.

The rule under test (DU-016; top-k remains as a test helper):

    1. Score: the Spearman correlation of ``cause`` at t-1 with ``effect`` at t
   over the fold's training months, pairwise complete.  Fewer than 30 complete
   observations, or a constant side, gives a non-finite score, which is skipped.
2. Family: ordered pairs with distinct ends, minus an undirected
   construction-overlap blocklist; this test supplies its own.
3. Selection: Benjamini-Hochberg at q = 0.05 on finite Spearman p-values, in
   family order.  Empty after BH is Arm 3's own fallback, not a density match.
4. Ranking / top-k: sort by ``(-abs(rho), cause, effect)``.  Unused by
   ``arm3_graph``; kept so a regression of the helper is still visible.
5. Threshold: ``abs(rho)`` of the k-th ranked pair, reported only, never a cut.
6. Ties at threshold: how many scored pairs sit exactly at the threshold,
   counting the k-th itself; 0 when k = 0.
7. Short: a k past the number of scored pairs keeps every scored pair and sets
   ``short``.
8. k = 0: the shared-fallback marker -- no edges, NaN threshold, no ties,
   ``short`` false and ``fallback_shared`` true.  Unused by ``arm3_graph``.
"""
from __future__ import annotations

import math
import unittest
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Guarded only for the cross-check in Arm3AgreementTests.  Every expectation in
# the other four classes is computed without this import, so the file is green
# while the module is missing and exercises the real code once it lands.
try:
    from abacus_core.tuning.arm3 import spearman_scores, top_k_edges
except ImportError:                          # STOP-1: the module does not exist yet
    spearman_scores = top_k_edges = None

_BH_Q = 0.05

_SEED = 20221126
_MONTHS = 120
_SHORT_MONTHS = 20
_MIN_OBSERVATIONS = 30
_NODES = ("ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA", "ETA", "IOTA")
_PLANTED = (("ALPHA", "BETA"), ("BETA", "GAMMA"))
_TIE_PAIR = ("BETA", "DELTA")                # byte-identical to GAMMA: an exact |rho| tie
_TOP_EDGES = (_TIE_PAIR, ("BETA", "GAMMA"), ("ALPHA", "BETA"))
_OVERLAP_BLOCKLIST = (frozenset({"GAMMA", "DELTA"}),)


class _Ranked(NamedTuple):
    """The result shape the Arm 3 estimator has to reproduce."""

    edges: tuple[tuple[str, str], ...]
    threshold: float
    ties_at_threshold: int
    short: bool
    fallback_shared: bool


def _aligned(cause: pd.Series, effect: pd.Series, rows: pd.PeriodIndex) -> pd.DataFrame:
    """Pair ``cause[t-1]`` with ``effect[t]`` for each t in ``rows``, then drop gaps."""
    # reindex(rows - 1) labels each value with t-1; relabelling to t is what makes
    # the concat below line up the lag with the current month instead of itself.
    lagged = cause.reindex(rows - 1).set_axis(rows)
    frame = pd.concat([lagged.rename("cause"), effect.reindex(rows).rename("effect")], axis=1)
    return frame.dropna()


def _corr(cause: pd.Series, effect: pd.Series, rows: pd.PeriodIndex) -> float:
    """Reference lag-1 Spearman score for one ordered pair; NaN when unusable."""
    frame = _aligned(cause, effect, rows)
    if len(frame) < _MIN_OBSERVATIONS:
        return float("nan")
    if frame["cause"].nunique() < 2 or frame["effect"].nunique() < 2:
        return float("nan")
    return float(spearmanr(frame["cause"], frame["effect"]).statistic)


def _corr_full(cause: pd.Series, effect: pd.Series, rows: pd.PeriodIndex) -> tuple[float, float, int]:
    """Reference lag-1 Spearman ``(rho, p, n)``; NaNs when unusable."""
    frame = _aligned(cause, effect, rows)
    n_obs = len(frame)
    if n_obs < _MIN_OBSERVATIONS:
        return float("nan"), float("nan"), n_obs
    if frame["cause"].nunique() < 2 or frame["effect"].nunique() < 2:
        return float("nan"), float("nan"), n_obs
    result = spearmanr(frame["cause"], frame["effect"])
    return float(result.statistic), float(result.pvalue), n_obs


def _bh(p_values: Sequence[float], q: float = _BH_Q) -> tuple[bool, ...]:
    """Independent BH, matching the notebook's ``bh_select`` step for step."""
    values = np.asarray(p_values, dtype=float)
    m = values.size
    reject = np.zeros(m, dtype=bool)
    if m == 0:
        return tuple(reject.tolist())
    order = np.argsort(values)
    ranked = values[order]
    ranks = np.arange(1, m + 1, dtype=float)
    below = ranked <= (ranks / m) * q
    reject_sorted = np.zeros(m, dtype=bool)
    if below.any():
        reject_sorted[: int(np.max(np.nonzero(below)[0])) + 1] = True
    reject[order] = reject_sorted
    return tuple(bool(flag) for flag in reject)


def _rank(scores: Mapping[tuple[str, str], float], k: int) -> _Ranked:
    """Rules 3-8: rank the finite scores, keep the first k, report the threshold."""
    if k < 0:
        raise ValueError("k must be a non-negative integer")
    if k == 0:
        return _Ranked((), float("nan"), 0, False, True)
    scored = [(pair, rho) for pair, rho in scores.items() if math.isfinite(rho)]
    ordered = sorted(scored, key=lambda item: (-abs(item[1]), item[0][0], item[0][1]))
    selected = ordered[:k]
    if not selected:
        return _Ranked((), float("nan"), 0, True, False)
    # Rule 7: a k past the end keeps everything scored, so the threshold is the
    # last pair actually returned rather than an absent k-th.
    threshold = abs(selected[-1][1])
    ties = sum(1 for _, rho in ordered if abs(rho) == threshold)
    return _Ranked(tuple(pair for pair, _ in selected), threshold, ties, len(ordered) < k, False)


def _tail(values: np.ndarray, count: int, rows: pd.PeriodIndex) -> pd.Series:
    """A series present only on the last ``count`` months of ``rows``."""
    data = np.full(len(rows), np.nan)
    data[-count:] = values[-count:]
    return pd.Series(data, index=rows)


def _panel(seed: int = _SEED, months: int = _MONTHS) -> tuple[dict[str, pd.Series], pd.PeriodIndex]:
    """A small monthly panel: planted lags, one constant series, one short series."""
    rows = pd.period_range("1990-01", periods=months, freq="M")
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0.0, 1.0, size=months)
    beta = np.full(months, np.nan)
    beta[1:] = alpha[:-1] + rng.normal(0.0, 0.10, size=months - 1)
    gamma = np.full(months, np.nan)
    gamma[1:] = beta[:-1] + rng.normal(0.0, 0.10, size=months - 1)
    short = np.full(months, np.nan)
    short[-_SHORT_MONTHS:] = rng.normal(0.0, 1.0, size=_SHORT_MONTHS)
    data = {
        "ALPHA": alpha,
        "BETA": beta,
        "GAMMA": gamma,
        "DELTA": gamma.copy(),           # identical to GAMMA: the exact-tie partner
        "EPSILON": np.full(months, 5.0),  # constant: no rank variation at all
        "ZETA": short,                    # fewer than 30 usable months
        "ETA": rng.normal(0.0, 1.0, size=months),
        "IOTA": rng.normal(0.0, 1.0, size=months),
    }
    return {name: pd.Series(values, index=rows) for name, values in data.items()}, rows


def _family(nodes: Iterable[str] = _NODES) -> list[tuple[str, str]]:
    """Every ordered pair with distinct ends, minus the undirected overlap blocklist."""
    names = tuple(nodes)
    return [(cause, effect) for cause in names for effect in names
            if cause != effect and frozenset({cause, effect}) not in _OVERLAP_BLOCKLIST]


def _score_family(family: Sequence[tuple[str, str]], panel: Mapping[str, pd.Series],
                  rows: pd.PeriodIndex) -> dict[tuple[str, str], float]:
    """Score every pair in the family order given, gaps and all."""
    return {pair: _corr(panel[pair[0]], panel[pair[1]], rows) for pair in family}


_RANKING_SCORES = {
    ("C", "A"): 0.90,
    ("B", "C"): -0.90,
    ("A", "B"): -0.90,     # cause tie at |0.90|: A before B before C
    ("A", "Z"): 0.40,
    ("A", "C"): 0.40,      # effect tie at |0.40|: C before Z
    ("D", "A"): 0.40,      # cause tie at |0.40|: A before D
    ("B", "A"): 0.10,
    ("C", "B"): float("nan"),
}


class PlantedStructureTests(unittest.TestCase):
    """The planted lags come out on top and no spurious pair outranks them."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.panel, cls.rows = _panel()
        cls.family = _family()
        cls.scores = _score_family(cls.family, cls.panel, cls.rows)

    def test_the_planted_pairs_are_the_top_edges(self) -> None:
        result = _rank(self.scores, len(_TOP_EDGES))
        self.assertEqual(result.edges, _TOP_EDGES)
        self.assertFalse(result.short)
        self.assertFalse(result.fallback_shared)

    def test_each_planted_pair_clears_a_high_absolute_rho(self) -> None:
        for pair in _PLANTED:
            self.assertGreater(abs(self.scores[pair]), 0.99, pair)

    def test_a_non_planted_pair_does_not_outrank_a_planted_one(self) -> None:
        planted = set(_PLANTED) | {_TIE_PAIR}
        best_other = max(abs(rho) for pair, rho in self.scores.items()
                         if pair not in planted and math.isfinite(rho))
        self.assertLess(best_other, 0.5)
        for pair in planted:
            self.assertGreater(abs(self.scores[pair]), best_other, pair)

    def test_the_family_drops_construction_overlap_partners_both_ways(self) -> None:
        self.assertEqual(len(self.family), len(_NODES) * (len(_NODES) - 1) - 2)
        self.assertNotIn(("GAMMA", "DELTA"), self.family)
        self.assertNotIn(("DELTA", "GAMMA"), self.family)
        self.assertIn(("DELTA", "ALPHA"), self.family)


class ScoreTests(unittest.TestCase):
    """Rule 1: the lag-1 alignment, the 30-observation floor and the constant guard."""

    def test_the_planted_score_equals_a_hand_computed_spearmanr(self) -> None:
        panel, rows = _panel()
        cause = panel["ALPHA"].reindex(rows - 1).to_numpy()
        effect = panel["BETA"].reindex(rows).to_numpy()
        usable = ~(np.isnan(cause) | np.isnan(effect))
        self.assertEqual(int(usable.sum()), _MONTHS - 1)
        expected = float(spearmanr(cause[usable], effect[usable]).statistic)
        self.assertEqual(_corr(panel["ALPHA"], panel["BETA"], rows), expected)

    def test_the_constant_series_scores_non_finite_for_every_pair_it_joins(self) -> None:
        panel, rows = _panel()
        for other in _NODES:
            if other == "EPSILON":
                continue
            self.assertFalse(math.isfinite(_corr(panel["EPSILON"], panel[other], rows)), other)
            self.assertFalse(math.isfinite(_corr(panel[other], panel["EPSILON"], rows)), other)

    def test_the_short_series_scores_non_finite(self) -> None:
        panel, rows = _panel()
        self.assertEqual(int(panel["ZETA"].notna().sum()), _SHORT_MONTHS)
        for other in ("ALPHA", "ETA"):
            self.assertFalse(math.isfinite(_corr(panel["ZETA"], panel[other], rows)), other)
            self.assertFalse(math.isfinite(_corr(panel[other], panel["ZETA"], rows)), other)

    def test_the_skipped_pairs_never_reach_the_ranking(self) -> None:
        panel, rows = _panel()
        family = _family()
        scores = _score_family(family, panel, rows)
        edges = _rank(scores, len(family)).edges
        for pair in edges:
            self.assertNotIn("EPSILON", pair)
            self.assertNotIn("ZETA", pair)
        self.assertEqual(len(edges), sum(1 for rho in scores.values() if math.isfinite(rho)))

    def test_thirty_complete_observations_score_and_twenty_nine_do_not(self) -> None:
        rows = pd.period_range("2000-01", periods=60, freq="M")
        rng = np.random.default_rng(_SEED)
        cause = pd.Series(rng.normal(0.0, 1.0, size=60), index=rows)
        values = rng.normal(0.0, 1.0, size=60)
        thirty = _tail(values, 30, rows)
        twenty_nine = _tail(values, 29, rows)
        self.assertEqual(len(_aligned(cause, thirty, rows)), 30)
        self.assertEqual(len(_aligned(cause, twenty_nine, rows)), 29)
        aligned = _aligned(cause, thirty, rows)
        expected = float(spearmanr(aligned["cause"], aligned["effect"]).statistic)
        self.assertEqual(_corr(cause, thirty, rows), expected)
        self.assertFalse(math.isfinite(_corr(cause, twenty_nine, rows)))


class RankingTests(unittest.TestCase):
    """Rules 3-6: the sort key, the alphabetical tie-break and the threshold report."""

    def test_ordering_is_absolute_rho_then_cause_then_effect(self) -> None:
        self.assertEqual(_rank(_RANKING_SCORES, 7).edges,
                         (("A", "B"), ("B", "C"), ("C", "A"),
                          ("A", "C"), ("A", "Z"), ("D", "A"), ("B", "A")))

    def test_the_panel_tie_is_broken_alphabetically(self) -> None:
        panel, rows = _panel()
        scores = _score_family(_family(), panel, rows)
        self.assertEqual(scores[_TIE_PAIR], scores[("BETA", "GAMMA")])
        self.assertLess(_TIE_PAIR[1], "GAMMA")
        self.assertEqual(_rank(scores, len(_TOP_EDGES)).edges, _TOP_EDGES)

    def test_top_k_is_invariant_to_the_family_order(self) -> None:
        panel, rows = _panel()
        family = _family()
        baseline = _rank(_score_family(family, panel, rows), 3)
        rng = np.random.default_rng(_SEED + 1)
        shuffled = [family[index] for index in rng.permutation(len(family))]
        self.assertNotEqual(shuffled, family)
        self.assertEqual(_rank(_score_family(shuffled, panel, rows), 3), baseline)

    def test_the_threshold_is_the_kth_absolute_rho(self) -> None:
        for k in (1, 2, 3):
            self.assertEqual(_rank(_RANKING_SCORES, k).threshold, 0.90, k)
        for k in (4, 5, 6):
            self.assertEqual(_rank(_RANKING_SCORES, k).threshold, 0.40, k)
        self.assertEqual(_rank(_RANKING_SCORES, 7).threshold, 0.10)

    def test_ties_at_the_threshold_count_every_pair_at_that_rho(self) -> None:
        self.assertEqual(_rank(_RANKING_SCORES, 2).ties_at_threshold, 3)
        self.assertEqual(_rank(_RANKING_SCORES, 3).ties_at_threshold, 3)
        self.assertEqual(_rank(_RANKING_SCORES, 4).ties_at_threshold, 3)
        self.assertEqual(_rank(_RANKING_SCORES, 7).ties_at_threshold, 1)


class EdgeCaseTests(unittest.TestCase):
    """Rules 7-8: k = 0 is the fallback marker, k past the end is ``short``."""

    @classmethod
    def setUpClass(cls) -> None:
        panel, rows = _panel()
        cls.family_size = len(_family())
        cls.scores = _score_family(_family(), panel, rows)
        cls.scored = sum(1 for rho in cls.scores.values() if math.isfinite(rho))

    def test_k_zero_returns_the_shared_fallback_marker(self) -> None:
        result = _rank(self.scores, 0)
        self.assertEqual(result.edges, ())
        self.assertTrue(math.isnan(result.threshold))
        self.assertEqual(result.ties_at_threshold, 0)
        self.assertFalse(result.short)
        self.assertTrue(result.fallback_shared)

    def test_k_one_is_already_not_the_shared_fallback(self) -> None:
        self.assertFalse(_rank(self.scores, 1).fallback_shared)

    def test_k_past_the_scored_count_keeps_everything_and_sets_short(self) -> None:
        self.assertLess(self.scored, self.family_size)
        result = _rank(self.scores, self.scored + 1)
        self.assertEqual(len(result.edges), self.scored)
        self.assertTrue(result.short)
        self.assertFalse(result.fallback_shared)

    def test_k_equal_to_the_scored_count_is_not_short(self) -> None:
        result = _rank(self.scores, self.scored)
        self.assertEqual(len(result.edges), self.scored)
        self.assertFalse(result.short)


class BhTests(unittest.TestCase):
    """DU-016: BH on Spearman p-values, not a density match to Arm 1."""

    def test_bh_keeps_the_planted_small_p_values(self) -> None:
        p_values = (0.001, 0.90, 0.002, 0.80)
        self.assertEqual(_bh(p_values), (True, False, True, False))

    def test_bh_keeps_nothing_when_every_p_is_large(self) -> None:
        self.assertEqual(_bh((0.9, 0.8, 0.7)), (False, False, False))

    def test_bh_on_an_empty_family_is_empty(self) -> None:
        self.assertEqual(_bh(()), ())

    def test_a_lone_p_at_q_is_kept_and_just_above_is_dropped(self) -> None:
        self.assertEqual(_bh((0.05,)), (True,))
        self.assertEqual(_bh((0.0500001,)), (False,))


@unittest.skipUnless(spearman_scores is not None, "Arm 3 module not present yet")
class Arm3AgreementTests(unittest.TestCase):
    """Cross-check the real module against this file's reference on one panel.

    The guarded import at module scope is what makes this class skippable; the
    expectations it compares against are computed by ``_corr`` and ``_rank``
    above, without any project code.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.panel, cls.rows = _panel()
        cls.family = _family()
        cls.scores = _score_family(cls.family, cls.panel, cls.rows)

    def test_scores_agree_with_the_reference(self) -> None:
        actual = spearman_scores(self.family, self.panel, self.rows, corr=_corr)
        self.assertEqual(set(actual), set(self.family))
        for pair in self.family:
            expected = self.scores[pair]
            rho = actual[pair][0] if isinstance(actual[pair], tuple) else actual[pair]
            if math.isfinite(expected):
                self.assertAlmostEqual(rho, expected, places=12, msg=str(pair))
            else:
                self.assertFalse(math.isfinite(rho), pair)

    def test_full_scores_keep_the_reference_p_value(self) -> None:
        actual = spearman_scores(self.family, self.panel, self.rows, corr=_corr_full)
        for pair in self.family:
            expected = _corr_full(self.panel[pair[0]], self.panel[pair[1]], self.rows)
            self.assertEqual(len(actual[pair]), 3, pair)
            for index in range(3):
                left, right = actual[pair][index], expected[index]
                if isinstance(left, float) and not math.isfinite(left):
                    self.assertFalse(math.isfinite(float(right)), pair)
                else:
                    self.assertAlmostEqual(float(left), float(right), places=12, msg=str(pair))

    def test_top_k_agrees_for_several_k_including_the_tie(self) -> None:
        actual_scores = spearman_scores(self.family, self.panel, self.rows, corr=_corr)
        scored = sum(1 for rho in self.scores.values() if math.isfinite(rho))
        for k in (0, 1, 2, len(_TOP_EDGES), 5, scored):
            expected = _rank(self.scores, k)
            actual = top_k_edges(actual_scores, k)
            self.assertEqual(tuple(actual.edges), expected.edges, k)
            self.assertEqual(actual.short, expected.short, k)
            self.assertEqual(actual.fallback_shared, expected.fallback_shared, k)
            if expected.edges:
                self.assertAlmostEqual(actual.threshold, expected.threshold, places=12, msg=k)
                self.assertEqual(actual.ties_at_threshold, expected.ties_at_threshold, k)

    def test_top_k_agrees_when_k_past_the_scored_count_is_short(self) -> None:
        actual_scores = spearman_scores(self.family, self.panel, self.rows, corr=_corr)
        expected = _rank(self.scores, len(self.family))
        actual = top_k_edges(actual_scores, len(self.family))
        self.assertEqual(tuple(actual.edges), expected.edges)
        self.assertTrue(actual.short)
        self.assertFalse(actual.fallback_shared)

    def test_bh_on_the_module_scores_keeps_the_planted_lags(self) -> None:
        actual = spearman_scores(self.family, self.panel, self.rows, corr=_corr_full)
        finite = [pair for pair in self.family if math.isfinite(actual[pair][1])]
        reject = _bh([actual[pair][1] for pair in finite])
        survivors = {pair for pair, keep in zip(finite, reject) if keep}
        for pair in _PLANTED:
            self.assertIn(pair, finite, pair)
            self.assertIn(pair, survivors, pair)


if __name__ == "__main__":
    unittest.main(verbosity=2)
