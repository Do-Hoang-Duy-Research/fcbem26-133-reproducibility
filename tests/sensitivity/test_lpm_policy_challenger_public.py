import os
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from fcbem_analysis.policies import evaluate_buffer_policies

from lpm_policy_challenger import (
    translate_nonnegative,
    allocate_exact_mean,
    top10_overlap,
    run_policy_challenger,
)


class LPMPolicyUnitTests(unittest.TestCase):
    def test_rank_preservation_after_translation(self):
        raw = np.array([-0.5, 0.2, -0.1, 1.3, 0.7])
        shifted, shift, degenerate = translate_nonnegative(raw)
        self.assertFalse(degenerate)
        self.assertGreaterEqual(shifted.min(), 0.0)
        self.assertTrue(np.array_equal(np.argsort(raw, kind='stable'), np.argsort(shifted, kind='stable')))

    def test_exact_budget_equality(self):
        scores = np.array([0.1,0.2,0.3,0.4])
        alloc, deg = allocate_exact_mean(scores, 22.2821)
        self.assertFalse(deg)
        self.assertLessEqual(abs(float(alloc.mean()) - 22.2821), 1e-12)

    def test_degenerate_score_fallback(self):
        scores = np.zeros(7)
        alloc, deg = allocate_exact_mean(scores, 12.5)
        self.assertTrue(deg)
        self.assertTrue(np.allclose(alloc, 12.5))

    def test_top10_overlap(self):
        a=np.arange(100,dtype=float)
        b=np.arange(100,dtype=float)
        self.assertEqual(top10_overlap(a,b),1.0)




if __name__ == '__main__':
    unittest.main()
