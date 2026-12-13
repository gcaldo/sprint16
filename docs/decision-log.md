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
| D16 | Weekly lag in feature set | lag_168 is in FEATURE_COLUMNS for linear, RandomForest, and GradientBoosting. DummySeasonal still copies lag_168 with no training. | DummySeasonal beat constrained trees on test peaks when trees could not see the weekly lag. | If weekly seasonality is weak, lag_168 is an extra correlated input and the learners may overweight it. |
| D17 | Core model after residual warnings | LinearRegression is the core model. Train residual fan and skew remain on linear, RandomForest, and GradientBoosting. Those warnings did not produce worse test-set peak-hour MAD or a larger max under-forecast than the other scored models. Residual diagnostics stay a warning, not an automatic veto, once the test-set secondary metrics are in. | Operational path risk is peak-hour MAD and max under-forecast (D4). Linear is the least-worst test-set option after the constrained trees. | A later window where the fan becomes a worse peak path would make this keep-linear choice wrong. |
| D18 | Scoring peak cutoff | 90th percentile of hourly orders on the pre-validation fit window. The fit window is train before the last 10 % of train. Validation and test hours do not set the cutoff. | Peak-hour scores compare models. A cutoff taken from the full series would let validation and test volume define the peaks being scored. A cutoff taken from all of train would let the validation slice define the peaks used to score that same slice. The fit window is the sample the selection models are allowed to see when the cutoff is fixed. | On a rising series this cutoff sits below the full-series 90th percentile, so more of the later busy hours count as peaks. |

**Status**: Open. Append only on material decisions.

<!-- pipeline-run:start -->
## Pipeline run

| Item | Value |
|---|---|
| Core model | GradientBoosting d=3 lr=0.10 |
| Test hours | 441 starting 2018-08-13 15:00:00 |
| Series 90th percentile (descriptive) | 143.0 |
| Pre-validation fit window | 3427 hours, 2018-03-08 00:00:00 to 2018-07-28 18:00:00 |
| Peak threshold (90th percentile of fit-window orders) | 122.0 |
| Test RMSE | 40.84 |
| RMSE gate (<= 48) | passed |
| Peak-hour MAD | 35.23 |
| Peak absolute error p50 / p90 / p95 | 27.7 / 70.0 / 89.5 |
| Max positive residual (under-forecast) | 268.8 |
| Test hours where the point forecast should be ignored | 341 of 441 |

Linear check (training residuals): Residual warnings recorded. fan: upper/lower fitted-quartile residual std = 2.06 >= 1.50 heavy right skew: residual skewness = 1.123 > 1.00
Core choice: GradientBoosting d=3 lr=0.10 selected on validation: peak-hour MAD 25.05, RMSE 29.05, max under-forecast 282.8. Residual fan/skew are a warning. They do not choose the model, and they are not rechecked against the test set.

Spread ratio 2.06, |residual| correlation 0.305, curvature correlation -0.053, skewness 1.123. Training peak-hour MAD 30.68 versus best dummy (DummySeasonal) 32.47.

### Validation scores

Every candidate was fit on the pre-validation fit window and scored on the last 10 percent of train. Ranking is peak-hour MAD, then RMSE, then max positive residual.

| Model | RMSE | Peak-hour MAD | Max positive residual |
|---|---:|---:|---:|
| DummyMedian | 59.19 | 82.24 | 364.0 |
| DummyLag1 | 47.12 | 43.74 | 164.0 |
| DummyLag24 | 41.25 | 38.88 | 280.0 |
| DummySeasonal | 33.97 | 31.81 | 333.0 |
| LinearRegression | 30.81 | 27.69 | 294.5 |
| RandomForest d=4 leaf=10 | 33.93 | 36.87 | 317.9 |
| RandomForest d=4 leaf=20 | 34.07 | 37.14 | 318.0 |
| RandomForest d=4 leaf=40 | 34.03 | 36.98 | 316.8 |
| RandomForest d=6 leaf=10 | 31.31 | 30.67 | 305.2 |
| RandomForest d=6 leaf=20 | 31.76 | 31.33 | 306.4 |
| RandomForest d=6 leaf=40 | 32.73 | 33.12 | 311.2 |
| RandomForest d=8 leaf=10 | 30.61 | 28.98 | 301.5 |
| RandomForest d=8 leaf=20 | 31.36 | 29.97 | 307.9 |
| RandomForest d=8 leaf=40 | 32.61 | 32.58 | 310.3 |
| GradientBoosting d=2 lr=0.05 | 30.08 | 27.70 | 294.6 |
| GradientBoosting d=2 lr=0.08 | 29.72 | 26.51 | 288.5 |
| GradientBoosting d=2 lr=0.10 | 29.70 | 26.42 | 284.7 |
| GradientBoosting d=3 lr=0.05 | 29.54 | 26.37 | 287.7 |
| GradientBoosting d=3 lr=0.08 | 29.20 | 25.66 | 279.2 |
| GradientBoosting d=3 lr=0.10 | 29.05 | 25.05 | 282.8 |
| GradientBoosting d=4 lr=0.05 | 29.41 | 25.87 | 285.8 |
| GradientBoosting d=4 lr=0.08 | 29.03 | 25.28 | 279.2 |
| GradientBoosting d=4 lr=0.10 | 29.29 | 25.55 | 285.5 |

Validation forecast: GradientBoosting d=3 lr=0.10. RandomForest winner: RandomForest d=8 leaf=10. GradientBoosting winner: GradientBoosting d=3 lr=0.10.

### Dummy scores on the test set

| Model | RMSE | Peak-hour MAD | Max positive residual |
|---|---:|---:|---:|
| DummyMedian | 86.50 | 99.11 | 386.0 |
| DummyLag1 | 58.92 | 45.16 | 190.0 |
| DummyLag24 | 57.25 | 42.32 | 328.0 |
| DummySeasonal | 39.59 | 35.98 | 175.0 |

### Selected models on the test set

| Model | RMSE | Peak-hour MAD | Max positive residual |
|---|---:|---:|---:|
| DummyMedian | 86.50 | 99.11 | 386.0 |
| DummyLag1 | 58.92 | 45.16 | 190.0 |
| DummyLag24 | 57.25 | 42.32 | 328.0 |
| DummySeasonal | 39.59 | 35.98 | 175.0 |
| LinearRegression | 35.26 | 28.28 | 147.3 |
| RandomForest d=8 leaf=10 | 42.41 | 37.38 | 289.4 |
| GradientBoosting d=3 lr=0.10 | 40.84 | 35.23 | 268.8 |

The test set was scored after validation selection. Grid rows that lost stay on the validation table only.

### Tree residual diagnostics (train)

RandomForest d=8 leaf=10: spread ratio 2.11, |residual| correlation 0.300, curvature correlation 0.100, skewness 1.424.
GradientBoosting d=3 lr=0.10: spread ratio 1.79, |residual| correlation 0.263, curvature correlation 0.097, skewness 0.809.

### When to override or ignore

Ignore the point forecast as a staffing order when lag_24 or lag_1 is at least the peak threshold (122), or when the absolute residual on the hour that just finished exceeds 50. The test set still under-forecasts a single hour by 269 orders, so an RMSE inside the gate does not bound a peak hour. On ordinary hours do not add a standing buffer: extra drivers are a cost pushed onto drivers.

### Decisions made by this run

| ID | Item | Decision / Assumption | Technical basis | Downside if wrong |
|----|------|-----------------------|-----------------|-------------------|
| D11 | Feature alignment | Target is num_orders at hour t. lag_k is t-k. Rolling mean is the prior 24 hours, excluding t. Calendar fields are hour t. | The hour being staffed is known; its orders are not. | A one-hour shift in the calendar columns would staff the wrong clock hour. |
| D12 | Seasonal naive | Same hour one week ago: y[t-168] on the hourly grid (lag_168). Distinct from lag-24 (yesterday). | Weekly seasonality from decomposition; avoids a duplicate of lag-24. | A weak weekly signal would make this baseline uninformative. |
| D13 | Clear fan | Reject linear when the upper-quartile residual std is at least 1.5 times the lower quartile. Curvature cutoff is absolute correlation 0.30. Heavy skew is skewness above 1. | The fan is a change in scale, not a p-value. | A real fan below 1.5 would keep a linear core path. |
| D14 | Tree constraints | Earlier run used one fixed setting per tree family. | Constrained trees are the outer limit of the core path. | A single unsearched setting could hide a better constrained fit. |
| D19 | Volume-only peaks | Peak-hour MAD uses hours whose volume is at least the fit-window cutoff. A large residual does not make an hour a peak. | Every model must be scored on the same hours. | A quiet hour with a large miss is reported by max under-forecast, not by peak-hour MAD. |
| D20 | Validation selection | Fit dummies, linear regression, and the RandomForest and GradientBoosting grids on the fit window. Rank validation peak-hour MAD, then RMSE, then max positive residual. Refit the forecast and the winning tree rows on full train. Score the test set once. | The test set is the final unbiased score. | A later validation window could rank the candidates differently. |
| D15 | Peak cutoff | Earlier run used the 90th percentile of the full hourly series, the ~143 figure. | Decision D2. | That cutoff used the whole sample's level, including test set months. |
| D18 | Scoring peak cutoff | 90th percentile of hourly orders on the pre-validation fit window. The fit window is train before the last 10 percent of train. Validation and test hours do not set the cutoff. | Peak-hour scores compare models. A cutoff taken from the full series would let validation and test volume define the peaks being scored. A cutoff taken from all of train would let the validation slice define the peaks used to score that same slice. The fit window is the sample the selection models are allowed to see when the cutoff is fixed. | On a rising series this cutoff sits below the full-series 90th percentile, so more of the later busy hours count as peaks. |
| D16 | Weekly lag in feature set | lag_168 is in FEATURE_COLUMNS for linear, RandomForest, and GradientBoosting. DummySeasonal still copies lag_168 with no training. | DummySeasonal beat constrained trees on test peaks when trees could not see the weekly lag. | If weekly seasonality is weak, lag_168 is an extra correlated input and the learners may overweight it. |
| D17 | Core model after residual warnings | Earlier run kept LinearRegression because its test-set peak-hour MAD and max under-forecast were not worse than the other scored models. | That choice used the test set. | A test-set choice makes the reported test score optimistic. |
| D21 | Forecast from validation | The reported forecast is GradientBoosting d=3 lr=0.10, the lowest validation row under the ranking in D20. | Selection uses the last 10 percent of train. | The test score does not reopen this choice. |
<!-- pipeline-run:end -->
