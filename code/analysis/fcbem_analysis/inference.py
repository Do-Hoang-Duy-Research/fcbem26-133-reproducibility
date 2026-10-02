from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def linear_combination(
    model: dict[str, object],
    weights: dict[str, float],
) -> dict[str, float]:
    columns = list(model["columns"])
    beta = np.asarray(model["beta_array"], dtype=float)
    covariance = np.asarray(model["cov_array"], dtype=float)
    contrast = np.zeros(len(columns), dtype=float)
    for name, weight in weights.items():
        if name not in columns:
            raise ValueError(f"contrast column not found: {name}")
        contrast[columns.index(name)] = float(weight)
    estimate = float(contrast @ beta)
    variance = float(contrast @ covariance @ contrast)
    standard_error = math.sqrt(max(variance, 0.0))
    statistic = estimate / standard_error if standard_error > 0 else float("nan")
    df = int(model["df_inference"])
    p_value = float(2.0 * stats.t.sf(abs(statistic), df=df)) if np.isfinite(statistic) else float("nan")
    critical = float(stats.t.ppf(0.975, df=df))
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "statistic": statistic,
        "p_value": p_value,
        "ci_low": estimate - critical * standard_error,
        "ci_high": estimate + critical * standard_error,
        "df": float(df),
    }


def joint_wald_test(
    model: dict[str, object],
    names: list[str],
) -> dict[str, float]:
    columns = list(model["columns"])
    missing = [name for name in names if name not in columns]
    if missing:
        raise ValueError(f"joint-test columns not found: {missing}")
    indices = [columns.index(name) for name in names]
    beta = np.asarray(model["beta_array"], dtype=float)[indices]
    covariance = np.asarray(model["cov_array"], dtype=float)[np.ix_(indices, indices)]
    q = len(indices)
    wald = float(beta.T @ np.linalg.pinv(covariance) @ beta)
    f_statistic = wald / q
    df_den = int(model["df_inference"])
    return {
        "wald_chi_square": wald,
        "f_statistic": f_statistic,
        "df_num": int(q),
        "df_den": int(df_den),
        "p_value": float(stats.f.sf(f_statistic, q, df_den)),
    }


def moving_block_bootstrap_mean(
    values: pd.Series | np.ndarray,
    *,
    block_length: int,
    repetitions: int = 1999,
    seed: int = 20260909,
) -> dict[str, float]:
    series = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(series).all() or len(series) < 2:
        raise ValueError("bootstrap values must be finite with length at least two")
    if not 1 <= block_length <= len(series):
        raise ValueError("block_length must be between one and the series length")
    if repetitions < 19:
        raise ValueError("repetitions must be at least 19")
    generator = np.random.default_rng(seed)
    n = len(series)
    starts = np.arange(n)
    estimates = np.empty(repetitions, dtype=float)
    blocks_needed = int(math.ceil(n / block_length))
    for repetition in range(repetitions):
        sampled_starts = generator.choice(starts, size=blocks_needed, replace=True)
        sampled = np.concatenate(
            [series[(start + np.arange(block_length)) % n] for start in sampled_starts]
        )[:n]
        estimates[repetition] = sampled.mean()
    return {
        "estimate": float(series.mean()),
        "bootstrap_standard_error": float(estimates.std(ddof=1)),
        "ci_low": float(np.quantile(estimates, 0.025)),
        "ci_high": float(np.quantile(estimates, 0.975)),
        "block_length": float(block_length),
        "repetitions": float(repetitions),
        "seed": float(seed),
    }

