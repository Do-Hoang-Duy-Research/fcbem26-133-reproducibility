from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fcbem_pipeline.features import make_rolling_origin_folds

from .inference import moving_block_bootstrap_mean


POLICY_ORDER = [
    "fixed",
    "current_weather_oracle",
    "recovery_aware_oracle",
    "lag_history_only",
]


def allocate_equal_mean_buffer(
    risk_scores: np.ndarray | pd.Series,
    mean_budget_minutes: float,
) -> np.ndarray:
    """Allocate a nonnegative buffer with the requested arithmetic mean."""
    scores = np.asarray(risk_scores, dtype=float).reshape(-1)
    if len(scores) == 0 or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("risk scores must be a nonempty finite nonnegative vector")
    if not np.isfinite(mean_budget_minutes) or mean_budget_minutes < 0:
        raise ValueError("mean buffer budget must be finite and nonnegative")
    if scores.mean() <= 0:
        return np.full(len(scores), mean_budget_minutes, dtype=float)
    allocation = scores * (mean_budget_minutes / scores.mean())
    # Correct accumulated floating-point drift without changing ranking.
    allocation *= mean_budget_minutes / allocation.mean() if allocation.mean() else 1.0
    return allocation


def _route_direction_stats(
    training: pd.DataFrame,
    *,
    minimum_cell_n: int,
) -> pd.DataFrame:
    grouped = training.groupby(["route_id", "route_direction"], observed=True)["trip_drive_h"]
    stats = grouped.agg(
        training_n="size",
        baseline_median_h="median",
        tail_threshold_h=lambda series: series.quantile(0.90, interpolation="linear"),
    ).reset_index()
    under = stats.loc[stats["training_n"].lt(minimum_cell_n)]
    if not under.empty:
        raise ValueError(f"under-supported policy training cells: {under.to_dict(orient='records')}")
    stats["fixed_buffer_minutes"] = (
        stats["tail_threshold_h"] - stats["baseline_median_h"]
    ).clip(lower=0) * 60.0
    return stats


def _attach_stats(frame: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    result = frame.merge(
        stats,
        on=["route_id", "route_direction"],
        how="left",
        validate="many_to_one",
    )
    if result[["baseline_median_h", "tail_threshold_h", "fixed_buffer_minutes"]].isna().any().any():
        raise ValueError("policy evaluation contains an unseen route-direction cell")
    return result


def _policy_matrix(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    weather_columns: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    train_cells = training["route_id"].astype(str) + " × " + training["route_direction"].astype(str)
    test_cells = evaluation["route_id"].astype(str) + " × " + evaluation["route_direction"].astype(str)
    categories = sorted(train_cells.unique())
    unseen = sorted(set(test_cells.unique()).difference(categories))
    if unseen:
        raise ValueError(f"unseen policy route-direction cells: {unseen}")
    train_matrix = pd.DataFrame(index=training.index)
    test_matrix = pd.DataFrame(index=evaluation.index)
    for category in categories[1:]:
        name = f"route_direction_{category}"
        train_matrix[name] = train_cells.eq(category).astype(float).to_numpy()
        test_matrix[name] = test_cells.eq(category).astype(float).to_numpy()
    for column in weather_columns:
        train_matrix[column] = pd.to_numeric(training[column], errors="raise").to_numpy() / 10.0
        test_matrix[column] = pd.to_numeric(evaluation[column], errors="raise").to_numpy() / 10.0
    return train_matrix.to_numpy(dtype=float), test_matrix.to_numpy(dtype=float)


def _risk_scores(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    weather_columns: list[str],
) -> np.ndarray:
    train_x, test_x = _policy_matrix(training, evaluation, weather_columns)
    train_y = training["policy_tail_label"].to_numpy(dtype=int)
    if np.unique(train_y).size != 2:
        raise ValueError("policy training outcome must contain both classes")
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=20260909,
    )
    model.fit(train_x, train_y)
    return model.predict_proba(test_x)[:, 1]


def evaluate_buffer_policies(
    frame: pd.DataFrame,
    *,
    initial_train_days: int,
    test_days: int,
    step_days: int,
    minimum_cell_n: int = 30,
    budget_multipliers: tuple[float, ...] = (0.50, 0.75, 1.00, 1.25, 1.50),
    bootstrap_repetitions: int = 1999,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate equal-budget buffer policies with expanding historical folds."""
    data = frame.copy()
    data["local_day"] = pd.to_datetime(data["local_day"], errors="raise").dt.normalize()
    required = {
        "trip_id",
        "local_day",
        "route_id",
        "route_direction",
        "trip_drive_h",
        "W_t",
        "W_t_minus_1",
        "W_t_minus_2",
        "W_t_minus_3",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"policy input columns are missing: {missing}")
    if data[list(required)].isna().any().any() or data["trip_id"].duplicated().any():
        raise ValueError("policy input must be complete with unique trip IDs")
    folds = make_rolling_origin_folds(
        data,
        initial_train_days=initial_train_days,
        test_days=test_days,
        step_days=step_days,
        day_column="local_day",
    )
    if not folds:
        raise ValueError("policy settings produced no rolling folds")
    fold_rows: list[dict[str, object]] = []
    trip_rows: list[pd.DataFrame] = []
    for fold in folds:
        training = data.loc[data["local_day"].isin(fold.train_days)].copy()
        evaluation = data.loc[data["local_day"].isin(fold.test_days)].copy()
        stats = _route_direction_stats(training, minimum_cell_n=minimum_cell_n)
        training = _attach_stats(training, stats)
        evaluation = _attach_stats(evaluation, stats)
        training["policy_tail_label"] = training["trip_drive_h"].gt(
            training["tail_threshold_h"]
        ).astype(int)
        fixed_raw = evaluation["fixed_buffer_minutes"].to_numpy(dtype=float)
        reference_budget = float(fixed_raw.mean())
        scores = {
            "current_weather_oracle": _risk_scores(training, evaluation, ["W_t"]),
            "recovery_aware_oracle": _risk_scores(
                training,
                evaluation,
                ["W_t", "W_t_minus_1", "W_t_minus_2", "W_t_minus_3"],
            ),
            "lag_history_only": _risk_scores(
                training,
                evaluation,
                ["W_t_minus_1", "W_t_minus_2", "W_t_minus_3"],
            ),
        }
        for multiplier in budget_multipliers:
            target_budget = reference_budget * float(multiplier)
            allocations = {
                "fixed": fixed_raw * float(multiplier),
                **{
                    policy: allocate_equal_mean_buffer(score, target_budget)
                    for policy, score in scores.items()
                },
            }
            for policy in POLICY_ORDER:
                buffer_minutes = allocations[policy]
                service_limit_minutes = evaluation["baseline_median_h"].to_numpy() * 60.0 + buffer_minutes
                actual_minutes = evaluation["trip_drive_h"].to_numpy() * 60.0
                excess_minutes = np.maximum(actual_minutes - service_limit_minutes, 0.0)
                exceed = excess_minutes > 0
                fold_rows.append(
                    {
                        "fold_id": fold.fold_id,
                        "train_start": min(fold.train_days),
                        "train_end": max(fold.train_days),
                        "test_start": min(fold.test_days),
                        "test_end": max(fold.test_days),
                        "policy": policy,
                        "budget_multiplier": float(multiplier),
                        "n": int(len(evaluation)),
                        "mean_buffer_minutes": float(buffer_minutes.mean()),
                        "buffer_sd_minutes": float(buffer_minutes.std(ddof=1)),
                        "exceedance_rate": float(exceed.mean()),
                        "mean_excess_minutes": float(excess_minutes.mean()),
                    }
                )
                if float(multiplier) == 1.0:
                    trip_rows.append(
                        pd.DataFrame(
                            {
                                "fold_id": fold.fold_id,
                                "trip_id": evaluation["trip_id"].to_numpy(),
                                "local_day": evaluation["local_day"].to_numpy(),
                                "policy": policy,
                                "baseline_minutes": evaluation["baseline_median_h"].to_numpy() * 60.0,
                                "buffer_minutes": buffer_minutes,
                                "service_limit_minutes": service_limit_minutes,
                                "actual_minutes": actual_minutes,
                                "exceedance": exceed.astype(int),
                                "excess_minutes": excess_minutes,
                            }
                        )
                    )
    fold_results = pd.DataFrame(fold_rows)
    trip_results = pd.concat(trip_rows, ignore_index=True)
    if trip_results.duplicated(["trip_id", "policy"]).any():
        raise ValueError("policy evaluation duplicated a trip-policy pair")

    daily = (
        trip_results.groupby(["local_day", "policy"], as_index=False)
        .agg(exceedance_rate=("exceedance", "mean"), mean_excess_minutes=("excess_minutes", "mean"))
    )
    exceedance_wide = daily.pivot(index="local_day", columns="policy", values="exceedance_rate").sort_index()
    excess_wide = daily.pivot(index="local_day", columns="policy", values="mean_excess_minutes").sort_index()
    summary_rows: list[dict[str, object]] = []
    for policy in POLICY_ORDER:
        part = trip_results.loc[trip_results["policy"].eq(policy)]
        if policy == "fixed":
            interval = {
                "estimate": 0.0,
                "bootstrap_standard_error": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "block_length": 7.0,
                "repetitions": float(bootstrap_repetitions),
                "seed": 20260909.0,
            }
        else:
            interval = moving_block_bootstrap_mean(
                exceedance_wide[policy] - exceedance_wide["fixed"],
                block_length=min(7, len(exceedance_wide)),
                repetitions=bootstrap_repetitions,
                seed=20260909,
            )
        if policy == "fixed":
            excess_interval = {
                "estimate": 0.0,
                "bootstrap_standard_error": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
            }
        else:
            excess_interval = moving_block_bootstrap_mean(
                excess_wide[policy] - excess_wide["fixed"],
                block_length=min(7, len(excess_wide)),
                repetitions=bootstrap_repetitions,
                seed=20260910,
            )
        summary_rows.append(
            {
                "policy": policy,
                "trips": int(len(part)),
                "days": int(part["local_day"].nunique()),
                "mean_buffer_minutes": float(part["buffer_minutes"].mean()),
                "exceedance_rate": float(part["exceedance"].mean()),
                "mean_excess_minutes": float(part["excess_minutes"].mean()),
                "difference_vs_fixed": interval["estimate"],
                "difference_bootstrap_se": interval["bootstrap_standard_error"],
                "difference_ci_low": interval["ci_low"],
                "difference_ci_high": interval["ci_high"],
                "excess_difference_vs_fixed": excess_interval["estimate"],
                "excess_difference_bootstrap_se": excess_interval["bootstrap_standard_error"],
                "excess_difference_ci_low": excess_interval["ci_low"],
                "excess_difference_ci_high": excess_interval["ci_high"],
                "bootstrap_block_days": int(interval["block_length"]),
                "bootstrap_repetitions": int(interval["repetitions"]),
                "operational_status": (
                    "retrospective oracle without pre-dispatch same-day forecast"
                    if policy in {"current_weather_oracle", "recovery_aware_oracle"}
                    else "uses historically available information"
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    frontier = (
        fold_results.groupby(["policy", "budget_multiplier"], as_index=False)
        .apply(
            lambda group: pd.Series(
                {
                    "mean_buffer_minutes": np.average(group["mean_buffer_minutes"], weights=group["n"]),
                    "exceedance_rate": np.average(group["exceedance_rate"], weights=group["n"]),
                    "mean_excess_minutes": np.average(group["mean_excess_minutes"], weights=group["n"]),
                    "trips": int(group["n"].sum()),
                }
            ),
            include_groups=False,
        )
        .reset_index(drop=True)
    )
    return fold_results, trip_results, summary, frontier
