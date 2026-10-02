# Result definitions

All empirical numerical values are frozen aggregate outputs. Added definitions and column names clarify interpretation; they do not change the estimates.

## Policy tables

`exceedance_rate`, `mean_excess_minutes` and `mean_buffer_minutes` are trip-weighted levels. Columns beginning `daily_mean_` are unweighted means of paired daily differences; a daily group with fewer trips receives the same weight as a larger daily group. They therefore need not equal the subtraction of displayed trip-weighted levels. Probability differences are fractions; multiply by 100 for percentage points. Excess differences are minutes. The intervals and standard errors refer to the daily paired estimand, using a moving-block bootstrap with seven-day blocks and 1,999 repetitions for empirical results.

`policy_frontier.csv` supplies all 20 points: four policies at budget multipliers 0.50, 0.75, 1.00, 1.25 and 1.50. No intervals are available for the full frontier in these aggregates. Do not reuse the reference-budget intervals at other budgets. Figure 4 separates descriptive trip-weighted frontier rates from daily paired 95% intervals at the reference budget.

## Rainfall contrasts and outcome units

In `core_coefficients.csv`, the historical `scale` string “probability points” denotes changes on the 0–1 probability scale, not percentage points; multiply estimates and confidence limits by 100 when reporting percentage points.

Single rainfall coefficients represent a +10 mm change at that day/lag. A three-lag sum represents a joint +10 mm increase at each of lags 1–3. Probability coefficients are probability fractions, converted to percentage points by multiplication by 100. The log-driving-time row is a log-outcome coefficient; 100 times that coefficient is an approximate percentage change, not percentage points. Figure 5 displays it on a separate labelled panel.

## Falsification table

`lower_bound` and `upper_bound` must be read with `interval_type`. Regression rows report 95% coefficient confidence intervals and `n_unit=trips`. The circular-shift row reports the 2.5th and 97.5th percentiles of coefficients under the admissible shift reference distribution. Those bounds are a null-reference range, not a confidence interval for the observed coefficient. Its `standard_error` is the sample standard deviation of shift estimates and `n_unit=admissible_offsets`. Its two-sided p-value uses `(1 + exceedances)/(1 + offsets)`, with 85 offsets.

## Sensitivity inference

Any retained `FE_LOGIT` machine label in filenames or output identifiers denotes the unpenalized unconditional dummy-variable implementation with vehicle and route-direction indicators; it does not denote a conditional FE estimator.

The coefficient comparison table uses Student t with 97 degrees of freedom for LPM rows and a standard-normal reference for logit coefficients. Probability contrasts use Student t with 97 degrees of freedom. The metadata identify these reference distributions without changing p-values. Derivative average marginal effects differ from exact discrete +10 mm contrasts. Logit and LPM coefficient scales must not be directly compared; compare their probability-scale contrasts.

## Other tables

In robustness results `n` is trips except the daily HAC specification, where it is days; `time_units` is the number of day clusters/days. Selection diagnostics use day-level observations. Event-time shares provide both trip-weighted and daily-mean summaries. Figure 3 uses daily means and is descriptive, not an estimated causal event study. Wild-bootstrap p-values use the plus-one correction with 9,999 draws.
