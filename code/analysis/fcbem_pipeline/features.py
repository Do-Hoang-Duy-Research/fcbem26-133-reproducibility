from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class TailThresholdError(ValueError):
    """Raised when fold-safe outcome engineering cannot be completed."""


@dataclass(frozen=True)
class RollingFold:
    fold_id: int
    train_days: tuple[pd.Timestamp, ...]
    test_days: tuple[pd.Timestamp, ...]


KEY_COLUMNS = ["route_id", "route_direction"]


def fit_tail_thresholds(
    training: pd.DataFrame,
    quantile: float = 0.90,
    minimum_cell_n: int = 30,
) -> pd.DataFrame:
    required = set(KEY_COLUMNS + ["trip_drive_h"])
    missing = sorted(required.difference(training.columns))
    if missing:
        raise TailThresholdError(f"missing threshold columns: {missing}")
    if not 0 < quantile < 1:
        raise TailThresholdError("quantile must lie strictly between zero and one")
    if training["trip_drive_h"].isna().any() or training["trip_drive_h"].le(0).any():
        raise TailThresholdError("trip_drive_h must be complete and strictly positive")

    grouped = training.groupby(KEY_COLUMNS, observed=True)["trip_drive_h"]
    counts = grouped.size().rename("training_n").reset_index()
    under = counts.loc[counts["training_n"].lt(minimum_cell_n)]
    if not under.empty:
        raise TailThresholdError(
            "under-supported route-direction training cells: "
            f"{under.to_dict(orient='records')}"
        )
    thresholds = (
        grouped.quantile(quantile, interpolation="linear")
        .rename("tail_threshold_h")
        .reset_index()
        .merge(counts, on=KEY_COLUMNS, validate="one_to_one")
    )
    thresholds["threshold_quantile"] = float(quantile)
    thresholds["threshold_source"] = "training_fold_route_x_direction"
    return thresholds.sort_values(KEY_COLUMNS, ignore_index=True)


def apply_tail_thresholds(
    evaluation: pd.DataFrame,
    thresholds: pd.DataFrame,
) -> pd.DataFrame:
    required_eval = set(KEY_COLUMNS + ["trip_drive_h"])
    missing_eval = sorted(required_eval.difference(evaluation.columns))
    if missing_eval:
        raise TailThresholdError(f"missing evaluation columns: {missing_eval}")
    required_threshold = set(KEY_COLUMNS + ["tail_threshold_h"])
    missing_threshold = sorted(required_threshold.difference(thresholds.columns))
    if missing_threshold:
        raise TailThresholdError(f"missing threshold table columns: {missing_threshold}")
    if thresholds.duplicated(KEY_COLUMNS).any():
        raise TailThresholdError("threshold table has duplicate route-direction cells")

    result = evaluation.merge(
        thresholds,
        on=KEY_COLUMNS,
        how="left",
        validate="many_to_one",
    )
    if result["tail_threshold_h"].isna().any():
        cells = result.loc[
            result["tail_threshold_h"].isna(), KEY_COLUMNS
        ].drop_duplicates()
        raise TailThresholdError(
            f"missing training threshold for evaluation cells: {cells.to_dict(orient='records')}"
        )
    result["Y_LONG_DRIVE_TAIL"] = result["trip_drive_h"].gt(
        result["tail_threshold_h"]
    ).astype("int8")
    return result


def add_continuous_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    if "trip_drive_h" not in frame.columns:
        raise TailThresholdError("missing trip_drive_h")
    if frame["trip_drive_h"].isna().any() or frame["trip_drive_h"].le(0).any():
        raise TailThresholdError("trip_drive_h must be complete and strictly positive")
    result = frame.copy()
    result["LOG_TRIP_DRIVE_H"] = np.log(result["trip_drive_h"])
    return result


def make_rolling_origin_folds(
    frame: pd.DataFrame,
    initial_train_days: int,
    test_days: int,
    step_days: int,
    day_column: str = "local_day",
) -> list[RollingFold]:
    if day_column not in frame.columns:
        raise TailThresholdError(f"missing rolling-origin day column: {day_column}")
    if min(initial_train_days, test_days, step_days) < 1:
        raise TailThresholdError("rolling-origin window sizes must be positive")
    days = tuple(
        sorted(pd.to_datetime(frame[day_column], errors="raise").dt.normalize().unique())
    )
    folds: list[RollingFold] = []
    train_end = initial_train_days
    fold_id = 1
    while train_end + test_days <= len(days):
        train = tuple(pd.Timestamp(day) for day in days[:train_end])
        test = tuple(pd.Timestamp(day) for day in days[train_end : train_end + test_days])
        if not train or not test or max(train) >= min(test):
            raise TailThresholdError("rolling-origin chronology is invalid")
        folds.append(RollingFold(fold_id=fold_id, train_days=train, test_days=test))
        train_end += step_days
        fold_id += 1
    return folds
