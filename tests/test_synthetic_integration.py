import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from generate_fixture import make_fixture
from run_synthetic_demo import main_example, logit_example, challenger_example


class SyntheticIntegrationTests(unittest.TestCase):
    def test_generator_reproduces_fixture_and_all_identifier_prefixes(self):
        saved = pd.read_csv(Path(__file__).resolve().parents[1] / "synthetic_data/synthetic_trip_fixture.csv")
        generated = make_fixture()
        pd.testing.assert_frame_equal(saved, generated, check_exact=False, rtol=1e-14, atol=1e-14)
        for column in ["trip_id", "route_id", "route_direction", "vehicle_id", "business_flow_type", "container_size"]:
            self.assertTrue(saved[column].str.startswith("SYN_").all())
        self.assertTrue(saved.local_day.str.startswith("2035-").all())
        self.assertEqual(len(saved), 512)

    def test_main_model_and_policies_execute(self):
        result = main_example()
        self.assertTrue(result["finite_coefficients"])
        self.assertEqual(result["folds"], 4)

    def test_actual_vehicle_fixed_effects_logit_fit(self):
        result = logit_example()
        self.assertTrue(result["converged"])
        self.assertEqual(result["day_clusters"], 98)
        self.assertEqual(result["vehicles"], 8)
        self.assertFalse(result["perfect_separation"])
        self.assertTrue(result["all_covariance_finite"])

    def test_full_policy_challenger_preserves_sample_and_budgets(self):
        result = challenger_example()
        self.assertEqual(result["folds"], 14)
        self.assertEqual(result["evaluation_trips"], 20799)
        self.assertEqual(result["evaluation_days"], 98)
        self.assertEqual(result["policies"], 7)
        self.assertTrue(result["budget_tolerance_pass"])
        self.assertTrue(result["no_future_leakage_check"])
        self.assertTrue(result["moving_block_bootstrap_deterministic"])
