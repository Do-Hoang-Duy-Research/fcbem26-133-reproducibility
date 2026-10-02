from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fcbem_analysis.estimators import fit_ols_clustered
from fcbem_analysis.inference import (
    joint_wald_test,
    linear_combination,
    moving_block_bootstrap_mean,
)


class InferenceTests(unittest.TestCase):
    def test_linear_combination_matches_coefficients(self) -> None:
        x1 = np.arange(1, 21, dtype=float)
        x2 = np.tile([0.0, 1.0], 10)
        design = pd.DataFrame({"intercept": 1.0, "x1": x1, "x2": x2})
        y = pd.Series(1 + 2 * x1 - 0.5 * x2 + np.sin(x1) * 0.01)
        clusters = pd.Series(np.repeat(np.arange(10), 2))
        model = fit_ols_clustered(y, design, clusters)
        combo = linear_combination(model, {"x1": 1.0, "x2": 1.0})
        self.assertAlmostEqual(
            combo["estimate"], model["coef"]["x1"] + model["coef"]["x2"], places=10
        )
        joint = joint_wald_test(model, ["x1", "x2"])
        self.assertEqual(joint["df_num"], 2)
        self.assertGreaterEqual(joint["p_value"], 0)

    def test_moving_block_bootstrap_is_deterministic(self) -> None:
        values = pd.Series(np.linspace(-0.02, 0.03, 30))
        first = moving_block_bootstrap_mean(values, block_length=5, repetitions=199, seed=7)
        second = moving_block_bootstrap_mean(values, block_length=5, repetitions=199, seed=7)
        self.assertEqual(first, second)
        self.assertLess(first["ci_low"], first["ci_high"])


if __name__ == "__main__":
    unittest.main()
