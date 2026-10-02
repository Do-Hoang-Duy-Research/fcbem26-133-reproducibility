from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fcbem_analysis.design import (
    build_trip_design,
    make_rolling_tail_labels,
    prune_design_for_subset,
)


class DesignTests(unittest.TestCase):
    def setUp(self) -> None:
        days = pd.date_range("2025-01-01", periods=12, freq="D")
        weather = [0.0, 1.0, 4.0, 2.0, 7.0, 3.0, 8.0, 5.0, 1.0, 6.0, 9.0, 2.0]
        rows = []
        trip_counter = 0
        for day_index, day in enumerate(days):
            for route in ["R1", "R2"]:
                for direction in ["A", "B"]:
                    for repetition in range(4):
                        trip_counter += 1
                        rows.append(
                            {
                                "trip_id": f"T{trip_counter:05d}",
                                "local_day": day,
                                "route_id": route,
                                "route_direction": direction,
                                "trip_drive_h": 2.0
                                + 0.1 * day_index
                                + 0.02 * repetition
                                + (0.2 if route == "R2" else 0),
                                "vehicle_id": f"V{repetition}",
                                "business_flow_type": "EXPORT" if repetition % 2 else "IMPORT",
                                "container_size": "40FT" if repetition % 2 else "20FT",
                                "MASS_BURDEN_T": 15.0 + repetition,
                                "W_t": weather[day_index],
                                "W_t_minus_1": weather[max(day_index - 1, 0)],
                                "W_t_minus_2": weather[max(day_index - 2, 0)],
                                "W_t_minus_3": weather[max(day_index - 3, 0)],
                            }
                        )
        self.frame = pd.DataFrame(rows)

    def test_rolling_labels_use_only_past_days(self) -> None:
        labelled, fold_table, threshold_table = make_rolling_tail_labels(
            self.frame,
            initial_train_days=5,
            test_days=2,
            step_days=2,
            minimum_cell_n=10,
        )
        self.assertGreater(len(labelled), 0)
        self.assertTrue((fold_table["train_end"] < fold_table["test_start"]).all())
        self.assertEqual(set(labelled["fold_id"].unique()), set(fold_table["fold_id"]))
        self.assertTrue(
            threshold_table["threshold_source"].eq(
                "training_fold_route_x_direction"
            ).all()
        )

    def test_future_mutation_does_not_change_first_fold_thresholds(self) -> None:
        _, _, original = make_rolling_tail_labels(
            self.frame,
            initial_train_days=5,
            test_days=2,
            step_days=2,
            minimum_cell_n=10,
        )
        changed = self.frame.copy()
        changed.loc[changed["local_day"] >= pd.Timestamp("2025-01-08"), "trip_drive_h"] = 99
        _, _, mutated = make_rolling_tail_labels(
            changed,
            initial_train_days=5,
            test_days=2,
            step_days=2,
            minimum_cell_n=10,
        )
        left = original.loc[original["fold_id"].eq(1), "tail_threshold_h"].to_numpy()
        right = mutated.loc[mutated["fold_id"].eq(1), "tail_threshold_h"].to_numpy()
        np.testing.assert_allclose(left, right)

    def test_trip_design_has_named_exposures_and_full_rank(self) -> None:
        labelled, _, _ = make_rolling_tail_labels(
            self.frame,
            initial_train_days=5,
            test_days=2,
            step_days=2,
            minimum_cell_n=10,
        )
        design, metadata = build_trip_design(labelled)
        self.assertIn("rain_current_10mm", design.columns)
        self.assertIn("rain_lag_3_10mm", design.columns)
        self.assertIn("gross_combination_mass_10t", design.columns)
        self.assertEqual(np.linalg.matrix_rank(design.to_numpy()), design.shape[1])
        self.assertEqual(metadata["rank"], design.shape[1])

    def test_subset_pruning_removes_empty_fixed_effect_column(self) -> None:
        design = pd.DataFrame(
            {
                "intercept": np.ones(6),
                "rain_current_10mm": [0, 1, 0, 2, 1, 3],
                "control": [1, 2, 1, 3, 2, 4],
                "vehicle_absent": np.zeros(6),
            }
        )
        pruned, metadata = prune_design_for_subset(
            design,
            required_terms=["intercept", "rain_current_10mm"],
        )
        self.assertNotIn("vehicle_absent", pruned.columns)
        self.assertIn("vehicle_absent", metadata["dropped_collinear_optional_columns"])
        self.assertEqual(np.linalg.matrix_rank(pruned.to_numpy()), pruned.shape[1])


if __name__ == "__main__":
    unittest.main()
