# Decision / Assumptions / Technical Basis Log

Living record of material decisions, assumptions, and their technical basis. New rows are added only when a material decision is made. Every entry states the downside if wrong.

| ID | Item | Decision / Assumption | Technical basis | Downside if wrong |
|----|------|-----------------------|-----------------|-------------------|
| D1 | Test set | Chronological final 10 % | Time-series forecasting; random split leaks future | Invalid performance estimate |
| D2 | Peak definition | Top-10 % historical volume (≥ ~143) **or** \|residual\| > 50 | Histograms + extremes dominate; path risk on peaks | Under-weight large positive errors |
| D3 | Primary metric | RMSE ≤ 48 (contractual) | Project requirement | Ignores asymmetry |
| D4 | Secondary metrics | Peak-hour MAD + max positive residual | Fat tails + driver skin-in-the-game | Ensemble average hides ruin path |
| D5 | Feature set (first pass) | lags 1/2/3/24, rolling-mean-24, hour, dow, month | Decomposition shows strong daily seasonality + rising trend | Missing longer cycles or interactions |
| D6 | Dummy floor | median, lag-1, lag-24, seasonal-naive | No-training baselines required before claiming skill | Over-credit models that lose to naive |
| D7 | Linear rejection | curvature/fan **or** heavy residual skew **or** peak-hour MAD worse than best dummy | Linearity must be diagnosed, not assumed | Force linear on non-linear data |
| D8 | Model path | dummies → residual-checked linear → constrained trees | Barbell: Lindy core, limited convexity | Over-complex model hides tail error |
| D9 | Decomposition | Additive seasonal_decompose, periods 24 and 168 | Visual confirmation of daily cycle and trend | Multiplicative structure missed (not material at this scale) |
| D10 | Fat tails | Histograms sufficient; no EVT or κ | Exercise scope; right skew already clear | Under-estimate extreme-hour risk |
| A1 | Assumption | Over-forecast cost to drivers is material and path-dependent | Multi-homing; loss of driver pool is absorbing | Platform optimizes only passenger wait |
| A2 | Assumption | No external covariates required for the contractual gate | Short series; calendar + lags capture main structure | Unexplained residual spikes remain |
| A3 | Assumption | Constrained trees are the outer limit of complexity | Lindy + interpretability for core path | Better peak performance left on table |

**Status**: Open. Append only on material decisions.

<!-- pipeline-run:start -->
## Pipeline run

| Item | Value |
|---|---|
| Core model | GradientBoosting |
| Test hours | 441 starting 2018-08-13 15:00:00 |
| Peak threshold (hourly 90th percentile) | 143.0 |
| Test RMSE | 44.15 |
| RMSE gate (<= 48) | passed |
| Peak-hour MAD | 49.13 |
| Peak absolute error p50 / p90 / p95 | 44.1 / 86.4 / 102.9 |
| Max positive residual (under-forecast) | 257.4 |
| Test hours where the point forecast should be ignored | 276 of 441 |

Linear check (training residuals): Discarded for the core path. fan: upper/lower fitted-quartile residual std = 1.90 >= 1.50 peak-hour MAD 53.15 worse than best dummy 46.86

Spread ratio 1.90, |residual| correlation 0.286, curvature correlation -0.080, skewness 0.826. Training peak-hour MAD 53.15 versus best dummy (DummySeasonal) 46.86.

### Dummy scores on the test set

| Model | RMSE | Peak-hour MAD | Max positive residual |
|---|---:|---:|---:|
| DummyMedian | 86.50 | 103.19 | 386.0 |
| DummyLag1 | 58.92 | 58.00 | 190.0 |
| DummyLag24 | 57.25 | 53.27 | 328.0 |
| DummySeasonal | 39.59 | 42.23 | 175.0 |

### Tree selection on the last 10 percent of train

| Model | RMSE | Peak-hour MAD | Max positive residual |
|---|---:|---:|---:|
| RandomForest | 36.20 | 57.03 | 304.6 |
| GradientBoosting | 30.69 | 43.35 | 269.0 |

Winner `gradient_boosting` was refit on the full train. The test set was not used to choose it.

### When to override or ignore

Ignore the point forecast as a staffing order when lag_24 or lag_1 is at least the peak threshold (143), or when the absolute residual on the hour that just finished exceeds 50. The test set still under-forecasts a single hour by 257 orders, so an RMSE inside the gate does not bound a peak hour. On ordinary hours do not add a standing buffer: extra drivers are a cost pushed onto drivers.

### Decisions made by this run

| ID | Item | Decision / Assumption | Technical basis | Downside if wrong |
|----|------|-----------------------|-----------------|-------------------|
| D11 | Feature alignment | Target is num_orders at hour t. lag_k is t-k. Rolling mean is the prior 24 hours, excluding t. Calendar fields are hour t. | The hour being staffed is known; its orders are not. | A one-hour shift in the calendar columns would staff the wrong clock hour. |
| D12 | Seasonal naive | Same hour one week ago: y[t-168] on the hourly grid (lag_168). Distinct from lag-24 (yesterday). | Weekly seasonality from decomposition; avoids a duplicate of lag-24. | A weak weekly signal would make this baseline uninformative. |
| D13 | Clear fan | Reject linear when the upper-quartile residual std is at least 1.5 times the lower quartile. Curvature cutoff is absolute correlation 0.30. Heavy skew is skewness above 1. | The fan is a change in scale, not a p-value. | A real fan below 1.5 would keep a linear core path. |
| D14 | Tree constraints | RandomForest max_depth 6, min_samples_leaf 20, max_features sqrt, 200 trees. GradientBoosting max_depth 3, learning_rate 0.08, min_samples_leaf 20, subsample 0.8, 150 trees. Choose by validation peak-hour MAD, refit on train, score the test set once. | Constrained trees are the outer limit of the core path. | A looser tree might lower peak error and is not allowed to replace this choice after seeing the test set. |
| D15 | Peak cutoff | 90th percentile of the full hourly series, the locked ~143 figure. | Decision D2. | The cutoff uses the whole sample's level, including test set months. |
<!-- pipeline-run:end -->
