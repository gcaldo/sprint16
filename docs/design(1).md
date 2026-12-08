# Program Design — Sweet Lift Taxi Next-Hour Forecast

Design follows the HtDP recipe adapted to forecasting: data definitions first, then contracts, examples, templates. No code until shapes and contracts are explicit. Implementation is delegated to Cursor/Grok Build; this document is the specification.

## Step 1 — Data Definitions

- **RawSeries**: sequence of 10-minute records `(datetime, num_orders: int)`.
- **HourlySeries**: sequence of hourly records `(datetime, num_orders: int)` obtained by summing the raw series inside each hour.
- **FeatureRow**: compound
  - `lag_1`, `lag_2`, `lag_3`, `lag_24`: int
  - `rolling_mean_24`: float
  - `hour_of_day`: int (0–23)
  - `day_of_week`: int (0–6)
  - `month`: int (3–8)
  - `target`: int (next-hour `num_orders`)
- **TrainTestSplit**: pair of chronological slices `(train_features, test_features)` where test is the final 10 % of the hourly series.
- **ResidualDiagnostics**: structure containing
  - residual-vs-fitted plot data
  - residual-vs-time plot data
  - residual histogram
  - MAD
  - boolean `linear_adequate`
- **ModelCandidate**: one of `DummyMedian | DummyLag1 | DummyLag24 | DummySeasonal | LinearRegression | RandomForest | GradientBoosting`.
- **EvaluationResult**: structure
  - `rmse`: float
  - `peak_mad`: float
  - `max_positive_residual`: float
  - `meets_rmse_gate`: bool

## Step 2 — Contracts (Signatures and Purpose)

- `resample_hourly(raw: RawSeries) → HourlySeries`  
  Purpose: sum 10-minute orders into hourly totals.

- `build_features(hourly: HourlySeries) → List[FeatureRow]`  
  Purpose: create lag, rolling, and calendar features aligned to the next-hour target.

- `chronological_split(features: List[FeatureRow], test_fraction: 0.1) → TrainTestSplit`  
  Purpose: preserve time order; last 10 % is test.

- `fit_dummy(train: List[FeatureRow], kind: DummyKind) → ModelCandidate`  
  Purpose: produce a no-training baseline.  
  Dummy set (locked): median, lag-1, lag-24, seasonal-naive (same hour previous day).

- `fit_linear(train: List[FeatureRow]) → (ModelCandidate, ResidualDiagnostics)`  
  Purpose: fit linear model and return residual diagnostics that decide adequacy.

- `fit_tree(train: List[FeatureRow], kind: TreeKind, constraints: TreeConstraints) → ModelCandidate`  
  Purpose: fit constrained tree ensemble.

- `evaluate(model: ModelCandidate, test: List[FeatureRow]) → EvaluationResult`  
  Purpose: compute RMSE, peak-hour MAD, and maximum positive residual on the holdout.

## Linear Rejection Rule (locked)
Linear model is discarded for the core path if **any** of the following holds:
- residual-vs-fitted shows clear curvature or fan shape, **or**
- residual histogram is heavily right-skewed, **or**
- peak-hour MAD is worse than the best dummy.

## Model Path
1. Dummy baselines (no training).
2. Residual-diagnosed linear regression.
3. If rejected → constrained tree ensembles.
4. Anything more complex is a limited convex experiment that must beat the best simple model on peak-hour absolute error.

## UML Artifacts
- Pipeline component diagram: `uml/pipeline.puml`
- Linear-rejection sequence diagram: `uml/sequence_linear.puml`
- End-to-end activity diagram: `uml/activity.puml`

**Status**: Data definitions and contracts locked. Templates and implementation owned by Cursor/Grok Build.
