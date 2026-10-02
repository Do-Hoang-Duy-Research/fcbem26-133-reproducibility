import unittest
import numpy as np

from wild_cluster_bootstrap_t import (
    make_rademacher_weights,
    expand_cluster_weights,
    restricted_ols,
    reference_bootstrap_t,
    optimized_bootstrap_t,
)


class WildClusterBootstrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        g = 12
        per = 10
        n = g * per
        cls.clusters = np.repeat(np.arange(g), per)
        z = rng.normal(size=(n, 5))
        cls.X = np.column_stack([np.ones(n), z])
        beta = np.array([0.2, 0.05, 0.08, -0.03, 0.02, 0.01])
        cluster_shock = rng.normal(scale=0.12, size=g)
        cls.y = cls.X @ beta + cluster_shock[cls.clusters] + rng.normal(scale=0.1, size=n)
        cls.c_current = np.array([0,1,0,0,0,0.], dtype=float)
        cls.c_lags = np.array([0,0,1,1,1,0.], dtype=float)

    def test_cluster_weight_consistency(self):
        uw, labels, codes = make_rademacher_weights(self.clusters, 199, 20260909)
        rw = expand_cluster_weights(uw, codes)
        for code in range(len(labels)):
            block = rw[codes == code]
            self.assertTrue(np.all(block == block[0]))

    def test_restricted_null_both_contrasts(self):
        for c in (self.c_current, self.c_lags):
            beta_r, resid, meta = restricted_ols(self.X, self.y, c, 0.0)
            self.assertLessEqual(abs(float(c @ beta_r)), 1e-10)
            self.assertLessEqual(meta['restriction_abs_error'], 1e-10)

    def test_deterministic_seed(self):
        w1, _, _ = make_rademacher_weights(self.clusters, 199, 20260909)
        w2, _, _ = make_rademacher_weights(self.clusters, 199, 20260909)
        self.assertTrue(np.array_equal(w1, w2))

    def test_reference_vs_optimized_both_contrasts(self):
        weights, _, _ = make_rademacher_weights(self.clusters, 199, 20260909)
        for c in (self.c_current, self.c_lags):
            ref = reference_bootstrap_t(self.X, self.y, self.clusters, c, weights)
            opt = optimized_bootstrap_t(self.X, self.y, self.clusters, c, weights, batch_size=64)
            diff = np.max(np.abs(ref['t_boot'] - opt['t_boot']))
            self.assertLessEqual(diff, 1e-10)
            self.assertEqual(ref['exceedance_count'], opt['exceedance_count'])
            self.assertEqual(ref['p_value'], opt['p_value'])


if __name__ == '__main__':
    unittest.main()
