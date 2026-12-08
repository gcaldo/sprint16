# Decision / Assumptions / Technical Basis Log

Living record of material decisions, assumptions, and their technical basis. New rows are added only when a material decision is made. Every entry states the downside if wrong.

| ID | Item | Decision / Assumption | Technical basis | Downside if wrong |
|----|------|-----------------------|-----------------|-------------------|
| D1 | Holdout | Chronological final 10 % | Time-series forecasting; random split leaks future | Invalid performance estimate |
| D2 | Peak definition | Top-10 % historical volume (≥ ~143) **or** \|residual\| > 50 | Histograms + extremes dominate; path risk on peaks | Under-weight large positive errors |
| D3 | Primary metric | RMSE ≤ 48 (contractual) | Project requirement | Ignores asymmetry |
| D4 | Secondary metrics | Peak-hour MAD + max positive residual | Fat tails + driver skin-in-the-game | Ensemble average hides ruin path |
| D5 | Feature set (first pass) | lags 1/2/3/24, rolling-mean-24, hour, dow, month | Decomposition shows strong daily seasonality + rising trend | Missing longer cycles or interactions |
| D6 | Dummy floor | median, lag-1, lag-24, seasonal-naive | No-training baselines required before claiming skill | Over-credit models that lose to naive |
| D7 | Linear rejection | curvature/fan **or** heavy residual skew **or** peak MAD worse than best dummy | Linearity must be diagnosed, not assumed | Force linear on non-linear data |
| D8 | Model path | dummies → residual-checked linear → constrained trees | Barbell: Lindy core, limited convexity | Over-complex model hides tail error |
| D9 | Decomposition | Additive seasonal_decompose, periods 24 and 168 | Visual confirmation of daily cycle and trend | Multiplicative structure missed (not material at this scale) |
| D10 | Fat tails | Histograms sufficient; no EVT or κ | Exercise scope; right skew already clear | Under-estimate extreme-hour risk |
| A1 | Assumption | Over-forecast cost to drivers is material and path-dependent | Multi-homing; loss of driver pool is absorbing | Platform optimizes only passenger wait |
| A2 | Assumption | No external covariates required for the contractual gate | Short series; calendar + lags capture main structure | Unexplained residual spikes remain |
| A3 | Assumption | Constrained trees are the outer limit of complexity | Lindy + interpretability for core path | Better peak performance left on table |

**Status**: Open. Append only on material decisions.
