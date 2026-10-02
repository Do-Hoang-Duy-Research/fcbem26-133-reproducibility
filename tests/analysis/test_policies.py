from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fcbem_analysis.policies import (
    allocate_equal_mean_buffer,
    evaluate_buffer_policies,
)


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        generator = np.random.default_rng(11)
        days = pd.date_range("2025-01-01", periods=20, freq="D")
        weather = np.array([0, 2, 7, 1, 9, 4, 3, 8, 2, 10, 5, 1, 6, 3, 9, 4, 2, 8, 5, 1], dtype=float)
        rows = []
        trip_number = 0
        for day_index, day in enumerate(days):
            for route in ["R1", "R2"]:
                for direction in ["A", "B"]:
                    for repetition in range(8):
                        trip_number += 1
                        lag1 = weather[max(day_index - 1, 0)]
                        lag2 = weather[max(day_index - 2, 0)]
                        lag3 = weather[max(day_index - 3, 0)]
                        duration = (
                            2.0
                            + 0.15 * (route == "R2")
                            + 0.03 * repetition
                            + 0.02 * lag1
                            + 0.01 * lag2
                            + generator.normal(0, 0.05)
                        )
                        rows.append(
                            {
                                "trip_id": f"T{trip_number:06d}",
                                "local_day": day,
                                "route_id": route,
                                "route_direction": direction,
                                "trip_drive_h": duration,
                                "W_t": weather[day_index],
                                "W_t_minus_1": lag1,
                                "W_t_minus_2": lag2,
                                "W_t_minus_3": lag3,
                            }
                        )
        self.frame = pd.DataFrame(rows)

    def test_equal_mean_allocation(self) -> None:
        buffers = allocate_equal_mean_buffer(np.array([0.1, 0.2, 0.4]), 45.0)
        self.assertAlmostEqual(float(buffers.mean()), 45.0, places=12)
        self.assertTrue((buffers >= 0).all())

    def test_policy_evaluation_is_chronological_and_budget_balanced(self) -> None:
        fold_results, trip_results, summary, frontier = evaluate_buffer_policies(
            self.frame,
            initial_train_days=6,
            test_days=2,
            step_days=2,
            minimum_cell_n=20,
            bootstrap_repetitions=99,
        )
        self.assertTrue((fold_results["train_end"] < fold_results["test_start"]).all())
        main = fold_results.loc[fold_results["budget_multiplier"].eq(1.0)]
        budgets = main.pivot(index="fold_id", columns="policy", values="mean_buffer_minutes")
        self.assertTrue((budgets.max(axis=1) - budgets.min(axis=1) < 1e-9).all())
        self.assertEqual(
            set(main["policy"]),
            {"fixed", "current_weather_oracle", "recovery_aware_oracle", "lag_history_only"},
        )
        self.assertEqual(trip_results["trip_id"].nunique(), len(self.frame[self.frame.local_day >= pd.Timestamp("2025-01-07")]))
        self.assertIn("difference_vs_fixed", summary.columns)
        self.assertIn("excess_difference_vs_fixed", summary.columns)
        self.assertIn("excess_difference_ci_high", summary.columns)
        self.assertGreater(frontier["budget_multiplier"].nunique(), 3)

    def test_future_mutation_does_not_change_first_fold_buffers(self) -> None:
        _, original, _, _ = evaluate_buffer_policies(
            self.frame,
            initial_train_days=6,
            test_days=2,
            step_days=2,
            minimum_cell_n=20,
            bootstrap_repetitions=39,
        )
        changed = self.frame.copy()
        changed.loc[
            changed["local_day"] >= pd.Timestamp("2025-01-12"), "trip_drive_h"
        ] += 10
        _, mutated, _, _ = evaluate_buffer_policies(
            changed,
            initial_train_days=6,
            test_days=2,
            step_days=2,
            minimum_cell_n=20,
            bootstrap_repetitions=39,
        )
        first_original = original.loc[original["fold_id"].eq(1)].sort_values(["trip_id", "policy"])
        first_mutated = mutated.loc[mutated["fold_id"].eq(1)].sort_values(["trip_id", "policy"])
        np.testing.assert_allclose(
            first_original["buffer_minutes"], first_mutated["buffer_minutes"]
        )


if __name__ == "__main__":
    unittest.main()
