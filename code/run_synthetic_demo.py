"""Exercise numerical interfaces using wholly synthetic inputs only."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "code/analysis", ROOT / "code/sensitivity", ROOT / "synthetic_data"):
    sys.path.insert(0, str(directory))

from generate_fixture import make_fixture
from fcbem_analysis.design import make_rolling_tail_labels, build_trip_design
from fcbem_analysis.estimators import fit_ols_clustered
from fcbem_analysis.policies import evaluate_buffer_policies
from fe_logit_sensitivity import fit_unpenalized_logit, audit_varying_vehicle_sample
from lpm_policy_challenger import run_policy_challenger
from wild_cluster_bootstrap_t import make_rademacher_weights, optimized_bootstrap_t


def main_example():
    small = make_fixture()
    labelled, folds, _ = make_rolling_tail_labels(small, initial_train_days=4, test_days=3, step_days=3, minimum_cell_n=20)
    design, _ = build_trip_design(labelled)
    fit = fit_ols_clustered(labelled["Y_LONG_DRIVE_TAIL"], design, labelled["local_day"])
    _, _, policy, _ = evaluate_buffer_policies(small, initial_train_days=4, test_days=3, step_days=3, minimum_cell_n=20, bootstrap_repetitions=39)
    return {"example": "synthetic_main", "rows": fit["n"], "folds": len(folds), "finite_coefficients": bool(np.isfinite(fit["beta_array"]).all()), "policy_outputs": len(policy)}


def logit_example():
    rng = np.random.default_rng(20351002)
    n = 98 * 8
    vehicle = np.tile(np.arange(8), 98)
    z = rng.normal(size=(n, 4))
    eta = -0.2 + 0.3 * z[:, 0] - 0.15 * z[:, 1] + 0.03 * vehicle
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    frame = pd.DataFrame({"vehicle_id": [f"SYN_VEH_{v:02d}" for v in vehicle], "Y_LONG_DRIVE_TAIL": y, "local_day": np.repeat(pd.date_range("2035-01-01", periods=98), 8)})
    audit, retained = audit_varying_vehicle_sample(frame)
    if len(retained) != n:
        raise RuntimeError("synthetic vehicle support unexpectedly lost")
    design = pd.DataFrame(z, columns=["rain_current_10mm", "rain_lag_1_10mm", "rain_lag_2_10mm", "rain_lag_3_10mm"])
    design.insert(0, "intercept", 1.0)
    for v in range(1, 8):
        design[f"SYN_VEH_FE_{v}"] = (vehicle == v).astype(float)
    result = fit_unpenalized_logit(design, y, frame["local_day"])
    return {"example": "synthetic_vehicle_FE_logit", "rows": n, "vehicles": audit["full_vehicles"], **result["diagnostics"]}


def challenger_example():
    result = run_policy_challenger(make_fixture("policy"), bootstrap_repetitions=39)
    return {"example": "synthetic_policy_challenger", **result["evaluation"], "policies": len(result["summary"])}


def bootstrap_example():
    rng = np.random.default_rng(20351003)
    clusters = np.repeat(np.arange(12), 10)
    X = np.column_stack([np.ones(120), rng.normal(size=(120, 3))])
    y = X @ np.array([0.2, 0.1, -0.1, 0.05]) + rng.normal(size=120)
    weights, _, _ = make_rademacher_weights(clusters, 39, 20351004)
    result = optimized_bootstrap_t(X, y, clusters, np.array([0., 1., 0., 0.]), weights)
    return {"example": "synthetic_wild_bootstrap", "draws": len(result["t_boot"]), "p_value": result["p_value"]}


if __name__ == "__main__":
    print(json.dumps([main_example(), logit_example(), challenger_example(), bootstrap_example()], indent=2))
