from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _validated_arrays(
    y: pd.Series | np.ndarray,
    design: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    y_array = np.asarray(y, dtype=float).reshape(-1)
    x_array = design.to_numpy(dtype=float)
    if len(y_array) != len(x_array):
        raise ValueError("outcome and design lengths differ")
    if not np.isfinite(y_array).all() or not np.isfinite(x_array).all():
        raise ValueError("outcome or design contains non-finite values")
    rank = np.linalg.matrix_rank(x_array)
    if rank != x_array.shape[1]:
        raise ValueError(f"design is rank deficient: rank={rank}, columns={x_array.shape[1]}")
    return y_array, x_array


def _base_fit(y_array: np.ndarray, x_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    beta, _, _, _ = np.linalg.lstsq(x_array, y_array, rcond=None)
    residuals = y_array - x_array @ beta
    xtx_inverse = np.linalg.inv(x_array.T @ x_array)
    total = float(np.sum((y_array - y_array.mean()) ** 2))
    r_squared = float(1.0 - residuals @ residuals / total) if total > 0 else float("nan")
    return beta, residuals, xtx_inverse, r_squared


def _pack_result(
    *,
    design: pd.DataFrame,
    beta: np.ndarray,
    covariance: np.ndarray,
    residuals: np.ndarray,
    r_squared: float,
    degrees_of_freedom: int,
    extra: dict[str, object],
) -> dict[str, object]:
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    statistic = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p_values = 2.0 * stats.t.sf(np.abs(statistic), df=max(degrees_of_freedom, 1))
    columns = list(design.columns)
    return {
        "n": int(len(residuals)),
        "k": int(len(columns)),
        "rank": int(np.linalg.matrix_rank(design.to_numpy(dtype=float))),
        "columns": columns,
        "coef": dict(zip(columns, beta.astype(float))),
        "se": dict(zip(columns, se.astype(float))),
        "statistic": dict(zip(columns, statistic.astype(float))),
        "p_value": dict(zip(columns, p_values.astype(float))),
        "beta_array": beta,
        "cov_array": covariance,
        "residual_array": residuals,
        "r_squared": r_squared,
        "df_inference": int(max(degrees_of_freedom, 1)),
        **extra,
    }


def fit_ols_clustered(
    y: pd.Series | np.ndarray,
    design: pd.DataFrame,
    clusters: pd.Series | np.ndarray,
) -> dict[str, object]:
    """OLS with CR1 covariance clustered by the supplied group."""
    y_array, x_array = _validated_arrays(y, design)
    cluster_array = np.asarray(clusters)
    if len(cluster_array) != len(y_array):
        raise ValueError("cluster and outcome lengths differ")
    beta, residuals, xtx_inverse, r_squared = _base_fit(y_array, x_array)
    unique_clusters = pd.unique(cluster_array)
    group_count = len(unique_clusters)
    n, k = x_array.shape
    if group_count < 2 or n <= k:
        raise ValueError("clustered covariance requires at least two clusters and n > k")
    meat = np.zeros((k, k), dtype=float)
    for group in unique_clusters:
        mask = cluster_array == group
        score = x_array[mask].T @ residuals[mask]
        meat += np.outer(score, score)
    correction = (group_count / (group_count - 1.0)) * ((n - 1.0) / (n - k))
    covariance = correction * (xtx_inverse @ meat @ xtx_inverse)
    covariance = (covariance + covariance.T) / 2.0
    return _pack_result(
        design=design,
        beta=beta,
        covariance=covariance,
        residuals=residuals,
        r_squared=r_squared,
        degrees_of_freedom=group_count - 1,
        extra={
            "covariance_type": "CR1_clustered",
            "clusters": int(group_count),
            "small_sample_correction": float(correction),
        },
    )


def fit_ols_hac(
    y: pd.Series | np.ndarray,
    design: pd.DataFrame,
    *,
    max_lag: int = 3,
) -> dict[str, object]:
    """OLS with Bartlett-kernel Newey–West covariance."""
    y_array, x_array = _validated_arrays(y, design)
    if max_lag < 0:
        raise ValueError("max_lag must be nonnegative")
    beta, residuals, xtx_inverse, r_squared = _base_fit(y_array, x_array)
    n, k = x_array.shape
    if n <= k:
        raise ValueError("HAC covariance requires n > k")
    scores = x_array * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(max_lag, n - 1) + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cross = scores[lag:].T @ scores[:-lag]
        meat += weight * (cross + cross.T)
    correction = n / (n - k)
    covariance = correction * (xtx_inverse @ meat @ xtx_inverse)
    covariance = (covariance + covariance.T) / 2.0
    return _pack_result(
        design=design,
        beta=beta,
        covariance=covariance,
        residuals=residuals,
        r_squared=r_squared,
        degrees_of_freedom=n - k,
        extra={
            "covariance_type": "Newey_West_Bartlett",
            "max_lag": int(max_lag),
            "small_sample_correction": float(correction),
        },
    )

