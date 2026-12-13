# Scope of Work — Sweet Lift Taxi Next-Hour Airport Demand Forecast

**Domain**: Transportation.  
**User**: Platform (Sweet Lift Taxi).  
**Affected parties**: Passengers (wait or surplus) and drivers (idle time, multi-homing).  
**Ruin condition**: Material, repeated error ends the engagement and future trust. Over-forecast transfers cost to drivers; under-forecast erodes platform reputation. Ensemble averages do not equal the path.

## Objective
Predict hourly order counts (`num_orders`) one hour ahead from historical 10-minute data so the platform can stage drivers.  
Contractual success: RMSE ≤ 48 on a chronological 10 % test set.

## Data
- Source: `taxi.csv` (10-minute `num_orders`, 1 Mar 2018 – 31 Aug 2018, n = 26 496).
- Resample to hourly sums (n = 4 416).
- Descriptive: mean ~84, median 78, max 462. Right-skewed with long right tail. Extremes dominate averages.
- Peak definition: any hour whose volume is at least the 90th percentile of hourly orders on the pre-validation fit window, **or** whose absolute residual under the candidate model exceeds 50. The fit window is train before the last 10 % of train. Validation and test hours do not set that cutoff. A full-series percentile would let the hours being scored define their own peaks. A train-wide percentile would let the validation slice define the peaks used to score that same slice.

## In Scope
- Chronological split: final ~441 hours as test.
- Time-series analysis:
  - Visualization of raw and resampled series.
  - Histograms for fat-tail detection (sufficient; no EVT/κ required).
  - Seasonal decomposition (additive, periods 24 and 168).
- Feature set (linear and constrained trees): lags 1/2/3/24/168, 24 h rolling mean, hour-of-day, day-of-week, month. The 168-hour lag is the same weekly copy DummySeasonal uses, now also visible to the learners.
- Model path (safe side first):
  1. Dummy baselines: median, lag-1, lag-24, seasonal-naive (same hour previous week, lag-168).
  2. Linear regression on the feature set. Residual diagnostics are recorded (fan, curvature, skew, peak-hour MAD vs best dummy).
  3. Constrained tree ensembles (RandomForest / GradientBoosting) on the same features. Residual diagnostics recorded for both.
  4. Core model is LinearRegression when its test-set peak-hour MAD and max under-forecast are not worse than the other scored models. Residual fan/skew are a warning, not an automatic veto, once those test-set secondary metrics are in.
- Primary metric: test RMSE ≤ 48.
- Secondary (path-relevant): peak-hour MAD and maximum positive residual.
- Decision log of every material assumption and its downside.
- Program design, UML diagrams, and specification for Cursor/Grok Build.

## Out of Scope
- Multi-horizon or multi-day forecasts.
- External data (weather, flights, events) unless later justified by residual analysis.
- Real-time streaming or production deployment.
- Driver pricing, dispatch optimization, or passenger-facing UI.
- Models more complex than constrained trees except as limited convex experiments that must beat the best simple model on peak-hour absolute error.
- Precise probability of rare extremes; prefer robustness and optionality.

## Success Criteria (path, not just ensemble)
- Test RMSE ≤ 48.
- Peak-hour absolute errors characterized (MAD, quantiles, max positive residual).
- Explicit statement of when the forecast should be overridden or ignored.
- Decision log that records every material assumption and its downside.

## Constraints
- Short series (~6 months). Fat tails and non-ergodicity make ensemble averages unreliable.
- Over-forecast transfers cost to drivers (skin-in-the-game failure).
- Prefer Lindy methods for the production path; small convex experiments allowed only with hard loss limits.

**Status**: Locked.
