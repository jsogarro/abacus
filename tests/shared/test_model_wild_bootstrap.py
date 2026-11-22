"""N2: the h = 1 Granger primary p-value, a restricted wild bootstrap of the HC3 Wald statistic.

The statistic is checked against statsmodels' HC3 Wald test, the p-value against its
definition (the share of bootstrap statistics at least as large, with the +1 correction),
and the per-key seeding against D-082 (a pair's p-value must not depend on worker order).
"""
import hashlib
import unittest

import numpy as np
import statsmodels.api as sm

from abacus_core.model import wild_bootstrap as wb

CAUSE = tuple(range(7, 13))


def pair(seed: int, beta: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(116), rng.normal(size=(116, 16))])
    y = beta * X[:, 7] + rng.normal(size=116) * np.exp(rng.normal(0, 0.5, 116))
    return y, X


def reference_pvalue(y: np.ndarray, X: np.ndarray, key: str) -> float:
    """The bootstrap written out one draw at a time: refit, re-estimate the HC3 covariance, compare."""
    cause = list(CAUSE)
    inverse = np.linalg.inv(X.T @ X)
    leverage = np.einsum("ij,jk,ik->i", X, inverse, X)

    def wald(target: np.ndarray) -> float:
        beta = inverse @ X.T @ target
        resid = target - X @ beta
        cov = inverse @ (X.T * (resid / (1 - leverage)) ** 2) @ X @ inverse
        b = beta[cause]
        return float(b @ np.linalg.solve(cov[np.ix_(cause, cause)], b))

    observed = wald(y)
    kept = np.delete(X, cause, axis=1)
    restricted = y - kept @ np.linalg.lstsq(kept, y, rcond=None)[0]
    signs = np.random.default_rng(wb.wild_seed(key)).choice([-1.0, 1.0], size=(wb.WILD_B_EXTENDED, len(y)))
    exceeds = np.array([wald(restricted * row) >= observed for row in signs])
    if (1 + exceeds[: wb.WILD_B].sum()) / (wb.WILD_B + 1) >= wb.WILD_EXTEND_BELOW:
        return float((1 + exceeds[: wb.WILD_B].sum()) / (wb.WILD_B + 1))
    return float((1 + exceeds.sum()) / (wb.WILD_B_EXTENDED + 1))


class WildBootstrapTests(unittest.TestCase):
    def test_p_value_matches_the_draw_by_draw_reference(self):
        # One pair that stops at B = 1,999 and one that is extended with hits on both stages,
        # so restricted residuals, per-draw HC3, the >= count and the shared stream are all checked.
        for seed, beta in ((1, 0.0), (21, 0.25)):
            y, X = pair(seed, beta)
            _stat, p = wb.wild_hc3_pvalue(y, X, CAUSE, "ref")
            self.assertEqual(p, reference_pvalue(y, X, "ref"), seed)
        self.assertLess(p, wb.WILD_EXTEND_BELOW)
        self.assertGreater(p, 10 / (wb.WILD_B_EXTENDED + 1))

    def test_statistic_is_the_hc3_wald_over_the_restriction_count(self):
        y, X = pair(0, 0.0)
        stat, _p = wb.wild_hc3_pvalue(y, X, CAUSE, "k")
        R = np.zeros((len(CAUSE), X.shape[1]))
        R[np.arange(len(CAUSE)), list(CAUSE)] = 1.0
        wald = sm.OLS(y, X).fit(cov_type="HC3").wald_test(R, scalar=True, use_f=False).statistic
        self.assertAlmostEqual(stat, float(wald) / len(CAUSE), places=8)

    def test_null_p_value_uses_the_base_draw_count(self):
        y, X = pair(1, 0.0)
        _stat, p = wb.wild_hc3_pvalue(y, X, CAUSE, "k")
        self.assertGreaterEqual(p, wb.WILD_EXTEND_BELOW)
        self.assertAlmostEqual(p * (wb.WILD_B + 1), round(p * (wb.WILD_B + 1)), places=6)

    def test_small_p_value_is_extended(self):
        y, X = pair(2, 1.0)
        _stat, p = wb.wild_hc3_pvalue(y, X, CAUSE, "k")
        self.assertLess(p, wb.WILD_EXTEND_BELOW)
        self.assertAlmostEqual(p, 1 / (wb.WILD_B_EXTENDED + 1))

    def test_same_key_same_p_and_other_key_other_draws(self):
        y, X = pair(3, 0.0)
        first = wb.wild_hc3_pvalue(y, X, CAUSE, "0|1|a|b")
        self.assertEqual(first, wb.wild_hc3_pvalue(y, X, CAUSE, "0|1|a|b"))
        self.assertNotEqual(first[1], wb.wild_hc3_pvalue(y, X, CAUSE, "0|1|b|a")[1])

    def test_seed_is_the_gated_candidate_seed(self):
        # The D-035 and D-029 gates on #224 ran with this seed derivation; changing it
        # changes every h = 1 p-value they reported.
        expected = int.from_bytes(hashlib.sha256(b"20261120|0|1|a|b").digest()[:8], "little")
        self.assertEqual(wb.wild_seed("0|1|a|b"), expected)

    def test_draw_counts_and_extension_threshold_are_the_gated_ones(self):
        # The D-035 and D-029 gates ran with these; changing one changes every h = 1 p-value.
        self.assertEqual((wb.WILD_B, wb.WILD_B_EXTENDED, wb.WILD_EXTEND_BELOW), (1999, 19_999, 0.05))

    def test_by_is_floor_limited_once_its_first_step_drops_below_the_p_value_floor(self):
        # BY's first step is alpha / (m * H_m); the floor is 1 / 20,000.
        self.assertTrue(wb.by_floor_limited(860, 0.05))       # 7.93e-6
        self.assertTrue(wb.by_floor_limited(175, 0.05))       # the first m whose step is below the floor
        self.assertFalse(wb.by_floor_limited(174, 0.05))
        self.assertFalse(wb.by_floor_limited(0, 0.05))        # nothing tested


if __name__ == "__main__":
    unittest.main()
