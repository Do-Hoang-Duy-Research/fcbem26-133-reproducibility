# Methods and reproducibility

The empirical unit is a completed freight trip. The main binary outcome indicates driving time exceeding the route-by-direction 90th percentile learned only from historical training data within each rolling fold. Weather exposure is corridor rainfall on the completion day and three daily lags.

The main explanatory specification is a linear-probability distributed-lag model with vehicle and route-by-direction fixed effects; business-flow, container-size and gross-combination-mass controls; day-of-week terms; and a linear time trend. Inference uses day-clustered CR1 covariance. Rolling policy evaluation uses 14 sequential test folds without a random trip split.

## Post hoc sensitivity analyses

Three supplementary checks are provided without replacing the main results: restricted wild-cluster bootstrap-t inference; unpenalized unconditional dummy-variable logit with vehicle and route-direction indicators on the matching varying-outcome vehicle sample, with probability-scale contrasts; and an LPM policy-score challenger using the same folds, information sets, fixed-buffer reference, mean buffer-minute budget, service-limit rule and moving-block bootstrap as the main policy evaluation.

Same-day rainfall policies are retrospective oracles unless a pre-dispatch same-day forecast is available. They must not be described as deployable forecasts. The lag-history-only policy uses historically available information. The conceptual figure shows hypothesized links, not identified causal mechanisms.

## Scope of reproducibility

The functions are callable numerical interfaces, not a loader for the confidential data. The public examples execute main analysis, an actual unpenalized logit fit, the full LPM policy challenger and wild-cluster bootstrap using wholly synthetic inputs. The 512-row CSV is a small example; the larger policy example is generated in memory to satisfy the existing 14-fold and 20,799-evaluation-trip gates. These gates and the 98-cluster logit gate remain unchanged.

Frozen aggregate outputs permit inspection and cross-table consistency checks. They do not allow independent reconstruction of the empirical observations. Scientific convergence diagnostics and sample counts are reported as aggregate estimation information; they are not independently verified against source observations by the public checker.

Published policy comparisons distinguish trip-weighted levels from equally weighted daily paired differences. The policy frontier is descriptive. At the reference budget, the released 95% intervals for exceedance differences against fixed buffering contain zero; ranking visible curves is not evidence of statistical superiority.
