import unittest
import inspect
import numpy as np
import pandas as pd

from fe_logit_sensitivity import (
    audit_varying_vehicle_sample,
    validate_logit_gate,
    LogitGateError,
    exact_average_discrete_contrast,
    numerical_gradient,
    ensure_full_rank,
    fit_unpenalized_logit,
)


class FELogitTests(unittest.TestCase):
    def test_no_variation_vehicle_audit_and_exact_exclusion(self):
        df = pd.DataFrame({
            'vehicle_id':['A','A','B','B','C','C','C'],
            'Y_LONG_DRIVE_TAIL':[0,0,0,1,0,1,1],
            'local_day':pd.date_range('2025-01-01', periods=7),
        })
        audit, retained = audit_varying_vehicle_sample(df)
        self.assertEqual(audit['no_variation_vehicles'], 1)
        self.assertEqual(audit['no_variation_rows'], 2)
        self.assertEqual(set(retained['vehicle_id']), {'B','C'})
        self.assertEqual(len(retained), 5)

    def test_convergence_failure_stops(self):
        diagnostics = {
            'converged': False,
            'all_coefficients_finite': True,
            'all_covariance_finite': True,
            'all_predictions_finite': True,
            'perfect_separation': False,
            'full_rank': True,
            'max_abs_gradient': 1e-9,
            'day_clusters': 98,
        }
        with self.assertRaises(LogitGateError):
            validate_logit_gate(diagnostics)


    def test_no_regularized_or_firth_fallback_in_fit_path(self):
        src = inspect.getsource(fit_unpenalized_logit)
        self.assertNotIn('fit_regularized', src)
        self.assertNotIn('Firth', src)
        self.assertNotIn('LogisticRegression', src)
        self.assertIn("method='newton'", src)

    def test_full_rank_gate(self):
        x = np.array([[1.,0.],[1.,1.],[1.,2.]])
        self.assertEqual(ensure_full_rank(x), 2)
        with self.assertRaises(ValueError):
            ensure_full_rank(np.column_stack([x, x[:,1]]))

    def test_analytic_delta_gradient_matches_numerical(self):
        rng = np.random.default_rng(1)
        X = np.column_stack([np.ones(60), rng.normal(size=(60,4))])
        beta = np.array([-0.2,0.4,-0.1,0.2,0.05])
        cov = np.eye(5) * 0.01
        inc = np.array([0.,1.,0.,0.,0.])
        result = exact_average_discrete_contrast(beta, cov, X, inc)
        ng = numerical_gradient(lambda b: exact_average_discrete_contrast(b, cov, X, inc, compute_se=False)['estimate'], beta)
        self.assertLessEqual(float(np.max(np.abs(result['gradient'] - ng))), 1e-6)


if __name__ == '__main__':
    unittest.main()
