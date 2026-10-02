from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WCBObserved:
    estimate: float
    standard_error: float
    t_statistic: float
    clusters: int
    n: int
    k: int
    correction: float


def _as_arrays(X, y, clusters):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    clusters = np.asarray(clusters)
    if X.ndim != 2 or len(y) != X.shape[0] or len(clusters) != len(y):
        raise ValueError('dimension mismatch')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('non-finite X/y')
    rank = np.linalg.matrix_rank(X)
    if rank != X.shape[1]:
        raise ValueError(f'rank deficient X: rank={rank}, k={X.shape[1]}')
    labels, codes = np.unique(clusters, return_inverse=True)
    if len(labels) < 2:
        raise ValueError('at least two clusters required')
    if X.shape[0] <= X.shape[1]:
        raise ValueError('n must exceed k')
    return X, y, labels, codes


def make_rademacher_weights(clusters, repetitions: int, seed: int):
    if repetitions < 1:
        raise ValueError('repetitions must be positive')
    cluster_array = np.asarray(clusters)
    labels, codes = np.unique(cluster_array, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = rng.integers(0, 2, size=(len(labels), repetitions), dtype=np.int8)
    weights = weights.astype(float) * 2.0 - 1.0
    return weights, labels, codes


def expand_cluster_weights(unique_weights: np.ndarray, row_codes: np.ndarray) -> np.ndarray:
    unique_weights = np.asarray(unique_weights, dtype=float)
    row_codes = np.asarray(row_codes, dtype=int)
    return unique_weights[row_codes, :]


def restricted_ols(X, y, contrast, rhs: float = 0.0):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    c = np.asarray(contrast, dtype=float).reshape(-1)
    if X.shape[1] != len(c):
        raise ValueError('contrast length mismatch')
    xtx_inv = np.linalg.inv(X.T @ X)
    beta_u = xtx_inv @ (X.T @ y)
    denom = float(c @ xtx_inv @ c)
    if denom <= 0 or not np.isfinite(denom):
        raise ValueError('invalid restriction denominator')
    adjustment = (float(c @ beta_u) - float(rhs)) / denom
    beta_r = beta_u - (xtx_inv @ c) * adjustment
    resid_r = y - X @ beta_r
    err = abs(float(c @ beta_r) - float(rhs))
    return beta_r, resid_r, {
        'restriction_rhs': float(rhs),
        'restriction_abs_error': float(err),
        'beta_unrestricted': beta_u,
        'xtx_inverse': xtx_inv,
    }


def _observed_contrast(X, y, codes, contrast):
    n, k = X.shape
    G = int(codes.max()) + 1
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    a = xtx_inv @ contrast
    h = X @ a
    q = np.zeros(G, dtype=float)
    for g in range(G):
        m = codes == g
        q[g] = float(h[m] @ resid[m])
    correction = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    variance = correction * float(q @ q)
    se = math.sqrt(max(variance, 0.0))
    est = float(contrast @ beta)
    t = est / se if se > 0 else float('nan')
    return WCBObserved(est, se, t, G, n, k, float(correction))


def reference_bootstrap_t(X, y, clusters, contrast, unique_weights, rhs: float = 0.0):
    """Simple reference implementation using row-level bootstrap outcomes.

    It intentionally loops over repetitions and clusters. It shares only the
    fixed-X OLS algebra, not the optimized cluster sufficient-statistics path.
    """
    X, y, labels, codes = _as_arrays(X, y, clusters)
    c = np.asarray(contrast, dtype=float).reshape(-1)
    weights = np.asarray(unique_weights, dtype=float)
    if weights.shape[0] != len(labels):
        raise ValueError('weight cluster dimension mismatch')
    beta_r, u_r, meta = restricted_ols(X, y, c, rhs)
    if meta['restriction_abs_error'] > 1e-10:
        raise RuntimeError('restricted fit fails null tolerance')
    xtx_inv = np.asarray(meta['xtx_inverse'])
    fitted_r = X @ beta_r
    a = xtx_inv @ c
    h = X @ a
    G = len(labels)
    n, k = X.shape
    correction = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    observed = _observed_contrast(X, y, codes, c)
    t_boot = np.empty(weights.shape[1], dtype=float)
    for b in range(weights.shape[1]):
        row_w = weights[codes, b]
        y_star = fitted_r + u_r * row_w
        beta_star = xtx_inv @ (X.T @ y_star)
        e_star = y_star - X @ beta_star
        q = np.zeros(G, dtype=float)
        for g in range(G):
            m = codes == g
            q[g] = float(h[m] @ e_star[m])
        se_star = math.sqrt(max(correction * float(q @ q), 0.0))
        num = float(c @ beta_star) - float(rhs)
        t_boot[b] = num / se_star if se_star > 0 else float('nan')
    exceed = int(np.sum(np.abs(t_boot) >= abs(observed.t_statistic)))
    p = (1.0 + exceed) / (len(t_boot) + 1.0)
    return {
        'observed': observed,
        't_boot': t_boot,
        'exceedance_count': exceed,
        'p_value': float(p),
        'restriction_abs_error': float(meta['restriction_abs_error']),
    }


def optimized_bootstrap_t(X, y, clusters, contrast, unique_weights, rhs: float = 0.0, batch_size: int = 1024):
    """Optimized restricted WCB-t using cluster sufficient statistics.

    The CR1 contrast variance is evaluated without building a k×k covariance
    matrix for each bootstrap repetition.
    """
    X, y, labels, codes = _as_arrays(X, y, clusters)
    c = np.asarray(contrast, dtype=float).reshape(-1)
    weights = np.asarray(unique_weights, dtype=float)
    if weights.shape[0] != len(labels):
        raise ValueError('weight cluster dimension mismatch')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    beta_r, u_r, meta = restricted_ols(X, y, c, rhs)
    if meta['restriction_abs_error'] > 1e-10:
        raise RuntimeError('restricted fit fails null tolerance')
    xtx_inv = np.asarray(meta['xtx_inverse'])
    G = len(labels)
    n, k = X.shape
    correction = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    observed = _observed_contrast(X, y, codes, c)

    # S[:,g] = X_g' u_R,g
    S = np.zeros((k, G), dtype=float)
    for g in range(G):
        m = codes == g
        S[:, g] = X[m].T @ u_r[m]
    A = xtx_inv @ S
    d = c @ A

    # For cluster-robust contrast variance, h_i = x_i'(X'X)^-1 c.
    a = xtx_inv @ c
    h = X @ a
    bvec = np.zeros(G, dtype=float)
    XA = X @ A
    M = np.zeros((G, G), dtype=float)
    for g in range(G):
        m = codes == g
        bvec[g] = float(h[m] @ u_r[m])
        M[g, :] = (h[m, None] * XA[m, :]).sum(axis=0)

    B = weights.shape[1]
    t_boot = np.empty(B, dtype=float)
    restriction_center = float(c @ beta_r) - float(rhs)
    for start in range(0, B, batch_size):
        stop = min(start + batch_size, B)
        W = weights[:, start:stop]
        num = restriction_center + d @ W
        q = bvec[:, None] * W - M @ W
        se = np.sqrt(np.maximum(correction * np.sum(q * q, axis=0), 0.0))
        t_boot[start:stop] = np.divide(num, se, out=np.full_like(num, np.nan), where=se > 0)
    exceed = int(np.sum(np.abs(t_boot) >= abs(observed.t_statistic)))
    p = (1.0 + exceed) / (B + 1.0)
    return {
        'observed': observed,
        't_boot': t_boot,
        'exceedance_count': exceed,
        'p_value': float(p),
        'restriction_abs_error': float(meta['restriction_abs_error']),
    }


def run_wcb_contrast(X, y, clusters, contrast, *, repetitions: int, seed: int, rhs: float = 0.0, batch_size: int = 1024):
    start = time.perf_counter()
    W, labels, codes = make_rademacher_weights(clusters, repetitions, seed)
    result = optimized_bootstrap_t(X, y, clusters, contrast, W, rhs=rhs, batch_size=batch_size)
    elapsed = time.perf_counter() - start
    sizes = np.bincount(codes)
    obs: WCBObserved = result['observed']
    return {
        'estimate': obs.estimate,
        'standard_error': obs.standard_error,
        't_statistic': obs.t_statistic,
        'wcb_repetitions': int(repetitions),
        'wcb_p_value': float(result['p_value']),
        'exceedance_count': int(result['exceedance_count']),
        'clusters': int(len(labels)),
        'seed': int(seed),
        'cluster_size_min': int(sizes.min()),
        'cluster_size_median': float(np.median(sizes)),
        'cluster_size_max': int(sizes.max()),
        'runtime_seconds': float(elapsed),
        'restriction_abs_error': float(result['restriction_abs_error']),
        't_boot': result['t_boot'],
    }
