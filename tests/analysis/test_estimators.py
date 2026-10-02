from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fcbem_analysis.estimators import fit_ols_clustered, fit_ols_hac


class EstimatorTests(unittest.TestCase):
    def test_clustered_ols_recovers_linear_coefficients(self) -> None:
        x = np.arange(1, 13, dtype=float)
        design = pd.DataFrame({"intercept": 1.0, "x": x})
        y = pd.Series(2.0 + 3.0 * x + np.tile([-0.1, 0.1], 6))
        clusters = pd.Series(np.repeat(np.arange(6), 2))
        result = fit_ols_clustered(y, design, clusters)
        self.assertAlmostEqual(result["coef"]["x"], 3.0, places=2)
        self.assertEqual(result["clusters"], 6)
        self.assertGreaterEqual(result["se"]["x"], 0)

    def test_hac_ols_is_finite(self) -> None:
        x = np.arange(20, dtype=float)
        design = pd.DataFrame({"intercept": 1.0, "x": x})
        y = pd.Series(1 + 0.5 * x + np.sin(x))
        result = fit_ols_hac(y, design, max_lag=3)
        self.assertTrue(np.isfinite(result["coef"]["x"]))
        self.assertTrue(np.isfinite(result["se"]["x"]))
        self.assertEqual(result["max_lag"], 3)

    def test_rank_deficient_design_is_rejected(self) -> None:
        design = pd.DataFrame(
            {"intercept": np.ones(8), "x": np.arange(8), "twice_x": 2 * np.arange(8)}
        )
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            fit_ols_clustered(pd.Series(np.arange(8)), design, pd.Series(np.repeat([0, 1], 4)))


if __name__ == "__main__":
    unittest.main()

