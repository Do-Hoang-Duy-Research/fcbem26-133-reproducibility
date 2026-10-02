from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit


class LogitGateError(RuntimeError):
    pass


def audit_varying_vehicle_sample(frame: pd.DataFrame, outcome: str = 'Y_LONG_DRIVE_TAIL'):
    required = {'vehicle_id', outcome, 'local_day'}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f'missing required columns: {sorted(missing)}')
    g = frame.groupby('vehicle_id', observed=True)[outcome]
    summary = g.agg(['size','sum','nunique']).reset_index()
    novar = summary.loc[summary['nunique'].lt(2), 'vehicle_id']
    all_zero = summary.loc[(summary['nunique'].eq(1)) & (summary['sum'].eq(0)), 'vehicle_id']
    all_one = summary.loc[(summary['nunique'].eq(1)) & (summary['sum'].eq(summary['size'])), 'vehicle_id']
    mask = ~frame['vehicle_id'].isin(set(novar))
    retained = frame.loc[mask].copy()
    audit = {
        'full_rows': int(len(frame)),
        'full_vehicles': int(frame['vehicle_id'].nunique()),
        'full_day_clusters': int(pd.to_datetime(frame['local_day']).nunique()),
        'no_variation_vehicles': int(len(novar)),
        'all_zero_vehicles': int(len(all_zero)),
        'all_one_vehicles': int(len(all_one)),
        'no_variation_rows': int((~mask).sum()),
        'retained_rows': int(mask.sum()),
        'retained_vehicles': int(retained['vehicle_id'].nunique()),
        'retained_day_clusters': int(pd.to_datetime(retained['local_day']).nunique()),
    }
    return audit, retained


def ensure_full_rank(X) -> int:
    arr = np.asarray(X, dtype=float)
    rank = int(np.linalg.matrix_rank(arr))
    if rank != arr.shape[1]:
        raise ValueError(f'design is rank deficient: rank={rank}, columns={arr.shape[1]}')
    return rank


def validate_logit_gate(diagnostics: dict, expected_clusters: int = 98, gradient_tol: float = 1e-6):
    failures = []
    if not bool(diagnostics.get('converged')):
        failures.append('converged=False')
    for key in ('all_coefficients_finite','all_covariance_finite','all_predictions_finite','full_rank'):
        if not bool(diagnostics.get(key)):
            failures.append(f'{key}=False')
    if bool(diagnostics.get('perfect_separation')):
        failures.append('perfect_separation=True')
    grad = float(diagnostics.get('max_abs_gradient', float('inf')))
    if not np.isfinite(grad) or grad > gradient_tol:
        failures.append(f'max_abs_gradient={grad} > {gradient_tol}')
    clusters = int(diagnostics.get('day_clusters', -1))
    if clusters != expected_clusters:
        failures.append(f'day_clusters={clusters} != {expected_clusters}')
    if failures:
        raise LogitGateError('; '.join(failures))
    return True


def exact_average_discrete_contrast(beta, covariance, X, increment, *, compute_se: bool = True):
    beta = np.asarray(beta, dtype=float).reshape(-1)
    X = np.asarray(X, dtype=float)
    inc = np.asarray(increment, dtype=float).reshape(-1)
    if X.shape[1] != len(beta) or len(inc) != len(beta):
        raise ValueError('dimension mismatch')
    eta0 = X @ beta
    X1 = X + inc[None, :]
    eta1 = X1 @ beta
    p0 = expit(eta0)
    p1 = expit(eta1)
    estimate = float(np.mean(p1 - p0))
    s0 = p0 * (1.0 - p0)
    s1 = p1 * (1.0 - p1)
    gradient = np.mean(s1[:,None] * X1 - s0[:,None] * X, axis=0)
    result = {'estimate': estimate, 'gradient': gradient}
    if compute_se:
        cov = np.asarray(covariance, dtype=float)
        var = float(gradient @ cov @ gradient)
        se = math.sqrt(max(var, 0.0))
        result.update({'standard_error': se, 'variance': var})
    return result


def numerical_gradient(func, beta, eps: float = 1e-6):
    beta = np.asarray(beta, dtype=float).reshape(-1)
    grad = np.empty_like(beta)
    for j in range(len(beta)):
        step = eps * max(1.0, abs(beta[j]))
        bp = beta.copy(); bm = beta.copy()
        bp[j] += step; bm[j] -= step
        grad[j] = (func(bp) - func(bm)) / (2.0 * step)
    return grad


def continuous_ame(beta, covariance, X, index: int):
    beta = np.asarray(beta, dtype=float).reshape(-1)
    X = np.asarray(X, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    p = expit(X @ beta)
    s = p * (1.0 - p)
    mean_s = float(np.mean(s))
    estimate = float(beta[index] * mean_s)
    # d[beta_j * mean(s)]/d beta
    # = e_j*mean(s) + beta_j * mean((1-2p)*s*x)
    grad = beta[index] * np.mean(((1.0 - 2.0*p) * s)[:,None] * X, axis=0)
    grad[index] += mean_s
    var = float(grad @ cov @ grad)
    return {
        'estimate': estimate,
        'standard_error': math.sqrt(max(var, 0.0)),
        'gradient': grad,
    }


def fit_unpenalized_logit(design: pd.DataFrame, y, clusters, *, maxiter: int = 200):
    """Fit one unpenalized statsmodels Logit. No fallback is implemented."""
    import statsmodels.api as sm
    try:
        from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning
    except Exception:
        from statsmodels.tools.sm_exceptions import PerfectSeparationError
        PerfectSeparationWarning = Warning

    X = design.to_numpy(dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    cluster_arr = np.asarray(clusters)
    rank = ensure_full_rank(X)
    perfect_warning = False
    caught_messages = []
    model = sm.Logit(y, X)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            # Single estimator/optimizer path; no fallback.
            result = model.fit(
                method='newton',
                maxiter=maxiter,
                disp=False,
                cov_type='cluster',
                cov_kwds={'groups': cluster_arr, 'use_correction': True, 'df_correction': True},
            )
        except PerfectSeparationError:
            raise LogitGateError('perfect separation error')
        for w in caught:
            caught_messages.append(f'{w.category.__name__}: {w.message}')
            if issubclass(w.category, PerfectSeparationWarning) or 'perfect separation' in str(w.message).lower():
                perfect_warning = True
    params = np.asarray(result.params, dtype=float)
    cov = np.asarray(result.cov_params(), dtype=float)
    pred = np.asarray(result.predict(), dtype=float)
    gradient = np.asarray(model.score(params), dtype=float)
    diagnostics = {
        'converged': bool(result.mle_retvals.get('converged', False)),
        'iterations': int(result.mle_retvals.get('iterations', -1)),
        'all_coefficients_finite': bool(np.isfinite(params).all()),
        'all_covariance_finite': bool(np.isfinite(cov).all()),
        'all_predictions_finite': bool(np.isfinite(pred).all()),
        'perfect_separation': bool(perfect_warning),
        'full_rank': bool(rank == X.shape[1]),
        'rank': int(rank),
        'design_columns': int(X.shape[1]),
        'max_abs_gradient': float(np.max(np.abs(gradient))),
        'day_clusters': int(pd.unique(cluster_arr).size),
        'warnings': caught_messages,
        'optimizer': 'newton',
        'estimator': 'statsmodels.Logit_unpenalized',
        'maxiter': int(maxiter),
    }
    validate_logit_gate(diagnostics)
    return {
        'result': result,
        'params': params,
        'covariance': cov,
        'predicted': pred,
        'diagnostics': diagnostics,
        'columns': list(design.columns),
    }
