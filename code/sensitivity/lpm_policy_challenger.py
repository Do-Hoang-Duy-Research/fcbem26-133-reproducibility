from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from fcbem_analysis.policies import (
    _route_direction_stats,
    _attach_stats,
    _policy_matrix,
    _risk_scores,
)
from fcbem_analysis.inference import moving_block_bootstrap_mean
from fcbem_pipeline.features import make_rolling_origin_folds


INFO_SETS = {
    'current_weather_oracle': ['W_t'],
    'recovery_aware_oracle': ['W_t','W_t_minus_1','W_t_minus_2','W_t_minus_3'],
    'lag_history_only': ['W_t_minus_1','W_t_minus_2','W_t_minus_3'],
}


def translate_nonnegative(raw_scores):
    raw = np.asarray(raw_scores, dtype=float).reshape(-1)
    if len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError('raw score must be nonempty and finite')
    shift = max(0.0, -float(raw.min()))
    shifted = raw + shift
    degenerate = bool(float(shifted.mean()) <= 0.0)
    return shifted, float(shift), degenerate


def allocate_exact_mean(scores, mean_budget_minutes: float):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) == 0 or not np.isfinite(scores).all() or (scores < -1e-14).any():
        raise ValueError('scores must be finite and nonnegative')
    scores = np.maximum(scores, 0.0)
    if not np.isfinite(mean_budget_minutes) or mean_budget_minutes < 0:
        raise ValueError('mean budget must be finite and nonnegative')
    if float(scores.mean()) <= 0.0:
        return np.full(len(scores), float(mean_budget_minutes)), True
    alloc = scores * (float(mean_budget_minutes) / float(scores.mean()))
    if float(alloc.mean()) != 0.0:
        alloc *= float(mean_budget_minutes) / float(alloc.mean())
    return alloc, False


def _rank_order(values):
    values = np.asarray(values, dtype=float)
    return np.argsort(values, kind='stable')


def top10_overlap(a, b):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError('score length mismatch')
    k = int(math.ceil(0.10 * len(a)))
    ia = np.argsort(-a, kind='stable')[:k]
    ib = np.argsort(-b, kind='stable')[:k]
    return float(len(set(ia.tolist()).intersection(ib.tolist())) / k)


def _lpm_scores(training, evaluation, weather_columns):
    train_x, test_x = _policy_matrix(training, evaluation, weather_columns)
    train_xi = np.column_stack([np.ones(len(train_x)), train_x])
    test_xi = np.column_stack([np.ones(len(test_x)), test_x])
    y = training['policy_tail_label'].to_numpy(dtype=float)
    beta, _, rank, _ = np.linalg.lstsq(train_xi, y, rcond=None)
    if int(rank) != train_xi.shape[1]:
        raise ValueError('LPM policy matrix is rank deficient')
    return test_xi @ beta


def _daily_metric(trips, metric):
    return trips.groupby(['local_day','policy'], as_index=False)[metric].mean().pivot(index='local_day', columns='policy', values=metric).sort_index()


def _bootstrap_pair(wide, policy_a, policy_b, seed, repetitions=1999):
    d = wide[policy_a] - wide[policy_b]
    return moving_block_bootstrap_mean(
        d,
        block_length=min(7, len(d)),
        repetitions=repetitions,
        seed=seed,
    )


def run_policy_challenger(frame: pd.DataFrame, *, bootstrap_repetitions: int = 1999, return_internal: bool = False) -> dict[str, Any]:
    data = frame.copy()
    data['local_day'] = pd.to_datetime(data['local_day'], errors='raise').dt.normalize()
    required = {'trip_id','local_day','route_id','route_direction','trip_drive_h','W_t','W_t_minus_1','W_t_minus_2','W_t_minus_3'}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f'missing policy columns: {missing}')
    if data[list(required)].isna().any().any() or data['trip_id'].duplicated().any():
        raise ValueError('policy input must be complete and trip IDs unique')

    folds = make_rolling_origin_folds(data, initial_train_days=9, test_days=7, step_days=7, day_column='local_day')
    if len(folds) != 14:
        raise RuntimeError(f'expected 14 folds, got {len(folds)}')
    chronology_ok = all(max(f.train_days) < min(f.test_days) for f in folds)

    fold_diag = []
    rank_diag = []
    trip_parts = []
    all_rank_rows = []
    max_budget_gap = 0.0
    all_eval_ids = []

    for fold in folds:
        training = data.loc[data['local_day'].isin(fold.train_days)].copy()
        evaluation = data.loc[data['local_day'].isin(fold.test_days)].copy()
        all_eval_ids.extend(evaluation['trip_id'].tolist())
        stats_table = _route_direction_stats(training, minimum_cell_n=30)
        training = _attach_stats(training, stats_table)
        evaluation = _attach_stats(evaluation, stats_table)
        training['policy_tail_label'] = training['trip_drive_h'].gt(training['tail_threshold_h']).astype(int)
        if training['policy_tail_label'].nunique() != 2:
            raise RuntimeError(f'fold {fold.fold_id}: training outcome lacks both classes')
        fixed_raw = evaluation['fixed_buffer_minutes'].to_numpy(dtype=float)
        reference_budget = float(fixed_raw.mean())
        baseline_minutes = evaluation['baseline_median_h'].to_numpy(dtype=float) * 60.0
        actual_minutes = evaluation['trip_drive_h'].to_numpy(dtype=float) * 60.0

        allocations = {'fixed': fixed_raw}
        fold_policy_scores = {}
        for info_name, cols in INFO_SETS.items():
            logit_score = _risk_scores(training, evaluation, cols)
            raw_lpm = _lpm_scores(training, evaluation, cols)
            shifted, shift, degenerate_shift = translate_nonnegative(raw_lpm)
            lpm_alloc, degenerate_alloc = allocate_exact_mean(shifted, reference_budget)
            # Logistic scores are probabilities and nonnegative; preserve the equal-budget rule.
            logit_alloc, logit_deg = allocate_exact_mean(logit_score, reference_budget)
            allocations[f'logit_{info_name}'] = logit_alloc
            allocations[f'lpm_{info_name}'] = lpm_alloc
            fold_policy_scores[info_name] = (logit_score, raw_lpm)

            rank_preserved = bool(np.array_equal(_rank_order(raw_lpm), _rank_order(shifted)))
            rho = float(stats.spearmanr(logit_score, raw_lpm).statistic)
            ov = top10_overlap(logit_score, raw_lpm)
            rank_diag.append({
                'scope':'fold','fold_id':int(fold.fold_id),'information_set':info_name,'n':int(len(evaluation)),
                'spearman_logit_vs_lpm':rho,'top10_overlap':ov,
            })
            all_rank_rows.append(pd.DataFrame({
                'fold_id':int(fold.fold_id),'information_set':info_name,
                'logit_score':logit_score,'lpm_raw_score':raw_lpm,
            }))
            fold_diag.append({
                'fold_id':int(fold.fold_id),'train_start':str(min(fold.train_days).date()),'train_end':str(max(fold.train_days).date()),
                'test_start':str(min(fold.test_days).date()),'test_end':str(max(fold.test_days).date()),
                'information_set':info_name,'train_n':int(len(training)),'test_n':int(len(evaluation)),
                'fixed_mean_budget_minutes':reference_budget,
                'lpm_raw_min':float(raw_lpm.min()),'lpm_raw_max':float(raw_lpm.max()),
                'lpm_share_outside_0_1':float(np.mean((raw_lpm < 0) | (raw_lpm > 1))),
                'lpm_shift':float(shift),'rank_preserved':rank_preserved,
                'lpm_degeneracy_flag':bool(degenerate_shift or degenerate_alloc),
                'logit_degeneracy_flag':bool(logit_deg),
                'lpm_mean_budget_minutes':float(lpm_alloc.mean()),
                'logit_mean_budget_minutes':float(logit_alloc.mean()),
            })

        budgets = np.array([float(v.mean()) for v in allocations.values()])
        max_budget_gap = max(max_budget_gap, float(budgets.max() - budgets.min()))

        for policy, buffer_minutes in allocations.items():
            service = baseline_minutes + buffer_minutes
            excess = np.maximum(actual_minutes - service, 0.0)
            exceed = (excess > 0).astype(int)
            if policy == 'fixed':
                info_set = 'baseline'
                score_model = 'fixed'
            else:
                score_model, info_set = policy.split('_',1)
            trip_parts.append(pd.DataFrame({
                'fold_id':int(fold.fold_id),
                'trip_id':evaluation['trip_id'].to_numpy(),
                'local_day':evaluation['local_day'].to_numpy(),
                'policy':policy,
                'score_model':score_model,
                'information_set':info_set,
                'buffer_minutes':buffer_minutes,
                'exceedance':exceed,
                'excess_minutes':excess,
            }))

    if len(set(all_eval_ids)) != len(all_eval_ids):
        raise RuntimeError('evaluation trip IDs repeat across folds')
    if len(all_eval_ids) != 20799:
        raise RuntimeError(f'expected 20,799 evaluation trips, got {len(all_eval_ids)}')

    trips = pd.concat(trip_parts, ignore_index=True)
    fold_diag_df = pd.DataFrame(fold_diag)
    rank_diag_df = pd.DataFrame(rank_diag)

    # Pooled rank diagnostics by information set.
    all_rank = pd.concat(all_rank_rows, ignore_index=True)
    for info_name in INFO_SETS:
        part = all_rank.loc[all_rank['information_set'].eq(info_name)]
        rho = float(stats.spearmanr(part['logit_score'], part['lpm_raw_score']).statistic)
        ov_global = top10_overlap(part['logit_score'].to_numpy(), part['lpm_raw_score'].to_numpy())
        fold_overlap = rank_diag_df.loc[rank_diag_df['information_set'].eq(info_name)]
        ov_weighted = float(np.average(fold_overlap['top10_overlap'], weights=fold_overlap['n']))
        rank_diag_df = pd.concat([rank_diag_df, pd.DataFrame([{
            'scope':'pooled','fold_id':'POOLED','information_set':info_name,'n':int(len(part)),
            'spearman_logit_vs_lpm':rho,'top10_overlap':ov_global,
            'top10_overlap_weighted_fold_mean':ov_weighted,
        }])], ignore_index=True)

    # Daily paired comparisons.
    exceed_wide = _daily_metric(trips, 'exceedance')
    excess_wide = _daily_metric(trips, 'excess_minutes')
    summary_rows = []
    policies = ['fixed'] + [f'logit_{k}' for k in INFO_SETS] + [f'lpm_{k}' for k in INFO_SETS]
    for policy in policies:
        part = trips.loc[trips['policy'].eq(policy)]
        row = {
            'policy':policy,
            'trips':int(part['trip_id'].nunique()),
            'days':int(part['local_day'].nunique()),
            'mean_buffer_minutes':float(part['buffer_minutes'].mean()),
            'exceedance_rate':float(part['exceedance'].mean()),
            'mean_excess_minutes':float(part['excess_minutes'].mean()),
        }
        if policy == 'fixed':
            row.update({
                'exceed_diff_vs_fixed':0.0,'exceed_ci_low_vs_fixed':0.0,'exceed_ci_high_vs_fixed':0.0,
                'mean_excess_diff_vs_fixed':0.0,'mean_excess_ci_low_vs_fixed':0.0,'mean_excess_ci_high_vs_fixed':0.0,
                'exceed_diff_vs_matching_logit':np.nan,'exceed_ci_low_vs_matching_logit':np.nan,'exceed_ci_high_vs_matching_logit':np.nan,
                'mean_excess_diff_vs_matching_logit':np.nan,'mean_excess_ci_low_vs_matching_logit':np.nan,'mean_excess_ci_high_vs_matching_logit':np.nan,
            })
        else:
            exb = _bootstrap_pair(exceed_wide, policy, 'fixed', 20260909, bootstrap_repetitions)
            mxb = _bootstrap_pair(excess_wide, policy, 'fixed', 20260910, bootstrap_repetitions)
            row.update({
                'exceed_diff_vs_fixed':float(exb['estimate']),'exceed_ci_low_vs_fixed':float(exb['ci_low']),'exceed_ci_high_vs_fixed':float(exb['ci_high']),
                'mean_excess_diff_vs_fixed':float(mxb['estimate']),'mean_excess_ci_low_vs_fixed':float(mxb['ci_low']),'mean_excess_ci_high_vs_fixed':float(mxb['ci_high']),
            })
            if policy.startswith('lpm_'):
                matching = 'logit_' + policy[len('lpm_'):]
                exl = _bootstrap_pair(exceed_wide, policy, matching, 20260909, bootstrap_repetitions)
                mxl = _bootstrap_pair(excess_wide, policy, matching, 20260910, bootstrap_repetitions)
                row.update({
                    'exceed_diff_vs_matching_logit':float(exl['estimate']),'exceed_ci_low_vs_matching_logit':float(exl['ci_low']),'exceed_ci_high_vs_matching_logit':float(exl['ci_high']),
                    'mean_excess_diff_vs_matching_logit':float(mxl['estimate']),'mean_excess_ci_low_vs_matching_logit':float(mxl['ci_low']),'mean_excess_ci_high_vs_matching_logit':float(mxl['ci_high']),
                })
            else:
                row.update({
                    'exceed_diff_vs_matching_logit':np.nan,'exceed_ci_low_vs_matching_logit':np.nan,'exceed_ci_high_vs_matching_logit':np.nan,
                    'mean_excess_diff_vs_matching_logit':np.nan,'mean_excess_ci_low_vs_matching_logit':np.nan,'mean_excess_ci_high_vs_matching_logit':np.nan,
                })
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    # Pooled raw-score diagnostics for LPM only.
    pooled_raw = []
    for info_name in INFO_SETS:
        part = all_rank.loc[all_rank['information_set'].eq(info_name)]
        raw = part['lpm_raw_score'].to_numpy(dtype=float)
        pooled_raw.append({
            'fold_id':'POOLED','information_set':info_name,'train_n':np.nan,'test_n':int(len(raw)),
            'fixed_mean_budget_minutes':np.nan,
            'lpm_raw_min':float(raw.min()),'lpm_raw_max':float(raw.max()),
            'lpm_share_outside_0_1':float(np.mean((raw<0)|(raw>1))),
            'lpm_shift':np.nan,'rank_preserved':True,'lpm_degeneracy_flag':bool(fold_diag_df.loc[fold_diag_df['information_set'].eq(info_name),'lpm_degeneracy_flag'].any()),
            'logit_degeneracy_flag':bool(fold_diag_df.loc[fold_diag_df['information_set'].eq(info_name),'logit_degeneracy_flag'].any()),
            'lpm_mean_budget_minutes':np.nan,'logit_mean_budget_minutes':np.nan,
        })
    fold_diag_df = pd.concat([fold_diag_df, pd.DataFrame(pooled_raw)], ignore_index=True)

    # Determinism of MBB on one nontrivial daily comparison.
    probe = exceed_wide['lpm_recovery_aware_oracle'] - exceed_wide['fixed']
    mb1 = moving_block_bootstrap_mean(probe, block_length=7, repetitions=bootstrap_repetitions, seed=20260909)
    mb2 = moving_block_bootstrap_mean(probe, block_length=7, repetitions=bootstrap_repetitions, seed=20260909)
    mb_deterministic = all(float(mb1[k]) == float(mb2[k]) for k in ['estimate','bootstrap_standard_error','ci_low','ci_high'])

    evaluation = {
        'folds':14,
        'evaluation_trips':int(len(set(all_eval_ids))),
        'evaluation_days':int(data.loc[data['trip_id'].isin(set(all_eval_ids)), 'local_day'].nunique()),
        'same_fold_ids_by_construction':True,
        'same_evaluation_trip_ids_by_construction':True,
        'no_future_leakage_check':bool(chronology_ok),
        'maximum_within_fold_budget_discrepancy_minutes':float(max_budget_gap),
        'budget_tolerance_minutes':1e-9,
        'budget_tolerance_pass':bool(max_budget_gap <= 1e-9),
        'moving_block_bootstrap_repetitions':int(bootstrap_repetitions),
        'moving_block_bootstrap_block_days':7,
        'moving_block_bootstrap_seed_exceedance':20260909,
        'moving_block_bootstrap_seed_mean_excess':20260910,
        'moving_block_bootstrap_deterministic':bool(mb_deterministic),
        'degenerate_lpm_folds':int(fold_diag_df.loc[fold_diag_df['fold_id'].ne('POOLED'),'lpm_degeneracy_flag'].sum()),
    }
    if not evaluation['budget_tolerance_pass']:
        raise RuntimeError(f'budget discrepancy exceeds tolerance: {max_budget_gap}')

    result = {
        'summary':summary,
        'fold_diagnostics':fold_diag_df,
        'rank_diagnostics':rank_diag_df,
        'evaluation':evaluation,
    }
    if return_internal:
        result['internal_trip_results']=trips
    return result
