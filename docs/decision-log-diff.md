# Decision log

<!-- pipeline-run:start -->
## Differenced pipeline run

| Item | Value |
|---|---|
| Target | First difference of hourly num_orders, inverted to level with lag_1 |
| Core model | GradientBoosting d=4 lr=0.10 |
| Test hours | 441 starting 2018-08-13 15:00:00 |
| Series 90th percentile (descriptive) | 143.0 |
| Pre-validation fit window | 3427 hours, 2018-03-08 00:00:00 to 2018-07-28 18:00:00 |
| Peak threshold (90th percentile of fit-window orders) | 122.0 |
| Test RMSE | 46.43 |
| RMSE gate (<= 48) | passed |
| Peak-hour MAD | 41.39 |
| Peak absolute error p50 / p90 / p95 | 33.8 / 80.3 / 100.0 |
| Max positive residual (under-forecast) | 283.7 |
| Test hours where the point forecast should be ignored | 339 of 441 |

Linear check (training residuals): Residual warnings recorded. fan: upper/lower fitted-quartile residual std = 2.06 >= 1.50 heavy right skew: residual skewness = 1.123 > 1.00
Core choice: GradientBoosting d=4 lr=0.10 selected on validation: peak-hour MAD 26.59, RMSE 30.06, max under-forecast 214.5. Residual fan/skew are a warning. They do not choose the model, and they are not rechecked against the test set.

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
| RandomForest d=4 leaf=10 | 36.19 | 36.17 | 201.0 |
| RandomForest d=4 leaf=20 | 36.43 | 36.49 | 198.4 |
| RandomForest d=4 leaf=40 | 37.06 | 37.28 | 195.9 |
| RandomForest d=6 leaf=10 | 33.52 | 32.99 | 202.8 |
| RandomForest d=6 leaf=20 | 34.09 | 34.18 | 202.0 |
| RandomForest d=6 leaf=40 | 34.93 | 35.20 | 202.5 |
| RandomForest d=8 leaf=10 | 32.34 | 31.27 | 209.4 |
| RandomForest d=8 leaf=20 | 33.34 | 32.59 | 205.8 |
| RandomForest d=8 leaf=40 | 34.57 | 34.57 | 199.1 |
| GradientBoosting d=2 lr=0.05 | 31.57 | 30.68 | 221.9 |
| GradientBoosting d=2 lr=0.08 | 30.81 | 28.74 | 222.4 |
| GradientBoosting d=2 lr=0.10 | 30.49 | 28.29 | 217.9 |
| GradientBoosting d=3 lr=0.05 | 30.78 | 28.63 | 221.9 |
| GradientBoosting d=3 lr=0.08 | 30.48 | 27.41 | 219.6 |
| GradientBoosting d=3 lr=0.10 | 30.14 | 27.06 | 221.5 |
| GradientBoosting d=4 lr=0.05 | 30.33 | 27.35 | 213.8 |
| GradientBoosting d=4 lr=0.08 | 30.26 | 27.09 | 221.2 |
| GradientBoosting d=4 lr=0.10 | 30.06 | 26.59 | 214.5 |

Validation forecast: GradientBoosting d=4 lr=0.10. RandomForest winner: RandomForest d=8 leaf=10. GradientBoosting winner: GradientBoosting d=4 lr=0.10.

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
| RandomForest d=8 leaf=10 | 46.53 | 39.40 | 229.9 |
| GradientBoosting d=4 lr=0.10 | 46.43 | 41.39 | 283.7 |

The test set was scored after validation selection. Grid rows that lost stay on the validation table only.

### Tree residual diagnostics (train)

RandomForest d=8 leaf=10: spread ratio 1.91, |residual| correlation 0.313, curvature correlation -0.054, skewness 0.501.
GradientBoosting d=4 lr=0.10: spread ratio 1.74, |residual| correlation 0.256, curvature correlation 0.073, skewness 0.573.

### When to override or ignore

Ignore the point forecast as a staffing order when lag_24 or lag_1 is at least the peak threshold (122), or when the absolute residual on the hour that just finished exceeds 50. The test set still under-forecasts a single hour by 284 orders, so an RMSE inside the gate does not bound a peak hour. On ordinary hours do not add a standing buffer: extra drivers are a cost pushed onto drivers.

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
| D21 | Forecast from validation | The reported forecast is GradientBoosting d=4 lr=0.10, the lowest validation row under the ranking in D20. | Selection uses the last 10 percent of train. | The test score does not reopen this choice. |
<!-- pipeline-run:end -->
