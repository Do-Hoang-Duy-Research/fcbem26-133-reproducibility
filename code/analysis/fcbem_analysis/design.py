from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy import linalg

from fcbem_pipeline.features import (
    apply_tail_thresholds,
    fit_tail_thresholds,
    make_rolling_origin_folds,
)


EXPOSURE_RENAME = {
    "W_t": "rain_current_10mm",
    "W_t_minus_1": "rain_lag_1_10mm",
    "W_t_minus_2": "rain_lag_2_10mm",
    "W_t_minus_3": "rain_lag_3_10mm",
}


def make_rolling_tail_labels(
    frame: pd.DataFrame,
    *,
    initial_train_days: int = 30,
    test_days: int = 7,
    step_days: int = 7,
    quantile: float = 0.90,
    minimum_cell_n: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create out-of-time tail labels using expanding historical folds."""
    data = frame.copy()
    data["local_day"] = pd.to_datetime(data["local_day"], errors="raise").dt.normalize()
    folds = make_rolling_origin_folds(
        data,
        initial_train_days=initial_train_days,
        test_days=test_days,
        step_days=step_days,
        day_column="local_day",
    )
    labelled_parts: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []
    threshold_parts: list[pd.DataFrame] = []
    for fold in folds:
        train = data.loc[data["local_day"].isin(fold.train_days)].copy()
        test = data.loc[data["local_day"].isin(fold.test_days)].copy()
        thresholds = fit_tail_thresholds(
            train,
            quantile=quantile,
            minimum_cell_n=minimum_cell_n,
        )
        labelled = apply_tail_thresholds(test, thresholds)
        labelled["fold_id"] = fold.fold_id
        labelled["threshold_train_end"] = max(fold.train_days)
        labelled_parts.append(labelled)
        thresholds = thresholds.copy()
        thresholds["fold_id"] = fold.fold_id
        thresholds["train_start"] = min(fold.train_days)
        thresholds["train_end"] = max(fold.train_days)
        thresholds["test_start"] = min(fold.test_days)
        thresholds["test_end"] = max(fold.test_days)
        threshold_parts.append(thresholds)
        fold_rows.append(
            {
                **asdict(fold),
                "train_start": min(fold.train_days),
                "train_end": max(fold.train_days),
                "test_start": min(fold.test_days),
                "test_end": max(fold.test_days),
                "train_n": len(train),
                "test_n": len(test),
            }
        )
    if not labelled_parts:
        raise ValueError("rolling-origin settings produced no evaluation folds")
    labelled_all = pd.concat(labelled_parts, ignore_index=True)
    if labelled_all["trip_id"].duplicated().any():
        raise ValueError("rolling-origin evaluation labels contain duplicated trips")
    fold_table = pd.DataFrame(fold_rows).drop(columns=["train_days", "test_days"])
    threshold_table = pd.concat(threshold_parts, ignore_index=True)
    return labelled_all, fold_table, threshold_table


def _retain_full_rank(
    essential: pd.DataFrame,
    optional: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    essential_array = essential.to_numpy(dtype=float)
    essential_rank = np.linalg.matrix_rank(essential_array)
    if essential_rank != essential.shape[1]:
        raise ValueError("essential design columns are rank deficient")
    if optional.empty:
        return essential, []
    q_essential, _ = np.linalg.qr(essential_array, mode="reduced")
    optional_array = optional.to_numpy(dtype=float)
    residual = optional_array - q_essential @ (q_essential.T @ optional_array)
    _, r, pivots = linalg.qr(residual, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    scale = max(float(np.linalg.norm(optional_array, ord=2)), 1.0)
    tolerance = max(residual.shape) * np.finfo(float).eps * scale
    optional_rank = int(np.sum(diagonal > tolerance))
    selected_indices = sorted(int(index) for index in pivots[:optional_rank])
    selected = optional.iloc[:, selected_indices]
    dropped = [
        column for index, column in enumerate(optional.columns) if index not in selected_indices
    ]
    design = pd.concat([essential, selected], axis=1)
    if np.linalg.matrix_rank(design.to_numpy(dtype=float)) != design.shape[1]:
        raise ValueError("rank selection failed to create a full-rank design")
    return design, dropped


def prune_design_for_subset(
    design: pd.DataFrame,
    *,
    required_terms: list[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Drop fixed-effect or control columns that lose support after subsetting."""
    missing = [term for term in required_terms if term not in design.columns]
    if missing:
        raise ValueError(f"required subset-design terms are missing: {missing}")
    essential = design[required_terms].copy()
    optional = design[[column for column in design.columns if column not in required_terms]].copy()
    pruned, dropped = _retain_full_rank(essential, optional)
    return pruned, {
        "n": int(len(pruned)),
        "k": int(pruned.shape[1]),
        "rank": int(np.linalg.matrix_rank(pruned.to_numpy(dtype=float))),
        "dropped_collinear_optional_columns": dropped,
    }


def build_trip_design(
    frame: pd.DataFrame,
    *,
    exposure_source: str = "mean",
    include_vehicle_fixed_effects: bool = True,
    include_controls: bool = True,
    include_future_leads: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build a named, full-rank trip-level distributed-lag design."""
    data = frame.copy()
    data["local_day"] = pd.to_datetime(data["local_day"], errors="raise").dt.normalize()
    data["route_direction_cell"] = (
        data["route_id"].astype(str) + " × " + data["route_direction"].astype(str)
    )
    data["day_of_week"] = data["local_day"].dt.day_name()
    data["linear_time_trend_10d"] = (
        data["local_day"] - data["local_day"].min()
    ).dt.days / 10.0

    if exposure_source == "mean":
        sources = ["W_t", "W_t_minus_1", "W_t_minus_2", "W_t_minus_3"]
    elif exposure_source == "max":
        required = ["corridor_rain_max_mm"]
        if any(column not in data for column in required):
            raise ValueError("corridor_rain_max_mm is required for max exposure")
        daily = data[["local_day", "corridor_rain_max_mm"]].drop_duplicates("local_day").sort_values("local_day")
        for lag in range(4):
            daily[f"max_lag_{lag}"] = daily["corridor_rain_max_mm"].shift(lag)
        data = data.merge(daily[["local_day"] + [f"max_lag_{lag}" for lag in range(4)]], on="local_day", validate="many_to_one")
        sources = [f"max_lag_{lag}" for lag in range(4)]
    else:
        raise ValueError(f"unknown exposure_source: {exposure_source}")

    essential = pd.DataFrame(index=data.index)
    essential["intercept"] = 1.0
    for lag, source in enumerate(sources):
        name = "rain_current_10mm" if lag == 0 else f"rain_lag_{lag}_10mm"
        essential[name] = pd.to_numeric(data[source], errors="raise") / 10.0
    if include_future_leads:
        daily = data[["local_day", "W_t"]].drop_duplicates("local_day").sort_values("local_day")
        for lead in range(1, 4):
            daily[f"rain_lead_{lead}_10mm"] = daily["W_t"].shift(-lead) / 10.0
        data = data.merge(daily.drop(columns="W_t"), on="local_day", validate="many_to_one")
        for lead in range(1, 4):
            essential[f"rain_lead_{lead}_10mm"] = data[f"rain_lead_{lead}_10mm"]
    if include_controls:
        essential["gross_combination_mass_10t"] = (
            pd.to_numeric(data["MASS_BURDEN_T"], errors="raise") / 10.0
        )
    essential["linear_time_trend_10d"] = data["linear_time_trend_10d"]

    categorical = ["route_direction_cell", "day_of_week"]
    if include_controls:
        categorical.extend(["business_flow_type", "container_size"])
    if include_vehicle_fixed_effects:
        categorical.append("vehicle_id")
    optional = pd.get_dummies(
        data[categorical].astype(str),
        columns=categorical,
        drop_first=True,
        dtype=float,
        prefix=[
            "route_direction",
            "day_of_week",
            *( ["business_flow", "container_size"] if include_controls else [] ),
            *( ["vehicle"] if include_vehicle_fixed_effects else [] ),
        ],
    )
    if essential.isna().any().any() or optional.isna().any().any():
        raise ValueError("design contains missing values")
    design, dropped = _retain_full_rank(essential, optional)
    metadata = {
        "n": int(len(design)),
        "k": int(design.shape[1]),
        "rank": int(np.linalg.matrix_rank(design.to_numpy(dtype=float))),
        "dropped_collinear_optional_columns": dropped,
        "exposure_source": exposure_source,
        "vehicle_fixed_effects": include_vehicle_fixed_effects,
        "controls": include_controls,
        "future_leads": include_future_leads,
    }
    return design, metadata
