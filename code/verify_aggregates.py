"""Check relationships within published aggregate tables; never read trip data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def close(a, b, label, atol=1e-10):
    require(np.allclose(a, b, rtol=1e-10, atol=atol), label)


def verify():
    main = ROOT / "results/main"
    sensitivity = ROOT / "results/sensitivity"
    core = pd.read_csv(main / "core_coefficients.csv").set_index("term")
    close(core.loc[[f"rain_lag_{i}_10mm" for i in (1, 2, 3)], "estimate"].sum(), core.loc["lag_sum_1_to_3_10mm", "estimate"], "lag-sum arithmetic")
    close(core.estimate / core.standard_error, core.statistic, "core t statistics")
    close(2 * stats.t.sf(abs(core.statistic), 97), core.p_value, "core t-reference p-values", atol=1e-14)
    half = stats.t.ppf(.975, 97) * core.standard_error
    close(core.estimate - half, core.ci_low, "core lower intervals")
    close(core.estimate + half, core.ci_high, "core upper intervals")

    funnel = pd.read_csv(main / "sample_funnel.csv")
    require((funnel.trips.diff().dropna() <= 0).all(), "sample funnel is not decreasing")
    event = pd.read_csv(main / "event_time_summary.csv")
    require(event.trips.sum() == 20799 and event.days.sum() == 98, "event-time totals")
    robust = pd.read_csv(main / "robustness_results.csv").set_index("model")
    require(robust.loc[["outbound direction", "return direction"], "n"].sum() == 20799, "direction totals")

    policy = pd.read_csv(main / "policy_summary.csv").set_index("policy")
    frontier = pd.read_csv(main / "policy_frontier.csv")
    require(len(frontier) == 20 and not frontier.duplicated(["policy", "budget_multiplier"]).any(), "frontier point count")
    require(set(frontier.budget_multiplier) == {.5, .75, 1., 1.25, 1.5}, "frontier budget grid")
    require(set(frontier.policy) == set(policy.index), "frontier policy coverage")
    require((frontier.trips == 20799).all(), "frontier sample")
    for multiplier, group in frontier.groupby("budget_multiplier"):
        close(group.mean_buffer_minutes, policy.loc["fixed", "mean_buffer_minutes"] * multiplier, "equal-budget frontier")
    reference = frontier[frontier.budget_multiplier.eq(1)].set_index("policy").reindex(policy.index)
    for column in ["mean_buffer_minutes", "exceedance_rate", "mean_excess_minutes"]:
        close(reference[column], policy[column], f"reference-budget {column}")
    require(((policy.daily_mean_exceedance_ci_low <= 0) & (policy.daily_mean_exceedance_ci_high >= 0)).all(), "reference exceedance intervals")
    lpm = pd.read_csv(sensitivity / "lpm_policy_summary.csv").set_index("policy")
    for name in policy.index:
        other = name if name == "fixed" else "logit_" + name
        for column in ["trips", "days", "mean_buffer_minutes", "exceedance_rate", "mean_excess_minutes"]:
            close(lpm.loc[other, column], policy.loc[name, column], "shared policy level")

    audit = pd.read_csv(sensitivity / "fe_logit_sample_audit.csv").set_index("audit_item")["count"]
    require(audit.full_rows - audit.no_variation_rows == audit.retained_rows == 15855, "vehicle sample rows")
    require(audit.full_vehicles - audit.no_variation_vehicles == audit.retained_vehicles == 281, "vehicle sample counts")
    require(audit.design_rank == audit.design_columns, "vehicle design rank")
    for filename in ["fe_logit_model_comparison.csv", "fe_logit_probability_contrasts.csv"]:
        comparison = pd.read_csv(sensitivity / filename)
        close(comparison["coefficient" if "coefficient" in comparison else "estimate"] / comparison.standard_error, comparison.statistic, "sensitivity statistics")
        for _, row in comparison.iterrows():
            p = 2 * (stats.t.sf(abs(row.statistic), row.reference_df) if row.reference_distribution == "student_t" else stats.norm.sf(abs(row.statistic)))
            close(p, row.p_value, "sensitivity reference p-value", atol=1e-14)

    wcb = pd.read_csv(sensitivity / "wcb_results.csv")
    for _, row in wcb.iterrows():
        term = "rain_current_10mm" if row.contrast == "current_rain_equals_zero" else "lag_sum_1_to_3_10mm"
        close([row.main_estimate, row.main_cr1_standard_error, row.main_cr1_t_statistic], core.loc[term, ["estimate", "standard_error", "statistic"]].astype(float), "bootstrap main-model agreement")
        count = row.wcb_p_value * (row.wcb_repetitions + 1)
        close(count, round(count), "bootstrap plus-one grid")
        require(1 <= count <= row.wcb_repetitions + 1, "bootstrap p-value bounds")
    falsification = pd.read_csv(main / "falsification_results_public.csv")
    shift = falsification[falsification.check.eq("circular shift randomization")].iloc[0]
    require(shift.n == 85 and shift.n_unit == "admissible_offsets", "circular-shift units")
    require(shift.interval_type == "null_reference_quantile_range", "circular-shift range interpretation")
    require(shift.standard_error_type == "shift_distribution_sample_sd", "circular-shift dispersion interpretation")
    close(shift.estimate, robust.loc["daily aggregate HAC", "estimate"], "circular-shift observed coefficient")
    close(shift.p_value * 86, 1, "circular-shift plus-one p-value")
    evaluation = json.loads((sensitivity / "lpm_policy_evaluation.json").read_text())
    require(evaluation["evaluation_trips"] == 20799 and evaluation["evaluation_days"] == 98 and evaluation["folds"] == 14, "policy evaluation totals")
    require(evaluation["maximum_within_fold_budget_discrepancy_minutes"] <= evaluation["budget_tolerance_minutes"], "policy budget tolerance")
    return ["rainfall contrasts and inference", "sample and event-time totals", "20 frontier points and equal budgets", "shared policy outputs", "vehicle sensitivity sample and inference", "bootstrap and circular-shift definitions"]


if __name__ == "__main__":
    for item in verify():
        print("PASS: " + item)
    print("These checks assess cross-table consistency. They do not reproduce empirical analyses from confidential source records.")
