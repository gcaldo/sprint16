"""Sweet Lift Taxi next-hour forecast on the first difference of hourly orders.

The learned models fit the first difference of num_orders. Each difference
forecast is inverted to a level forecast with the known previous hour:
level_hat = lag_1 + difference_hat. Dummy baselines stay on the level series.
RMSE, peak-hour MAD, and the gate are scored on the recovered level.

Run with the sprint16ML environment from the project root:

    conda activate sprint16ML
    python forecast_diff.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.seasonal import seasonal_decompose

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "datasets" / "taxi.csv"
PLOT_DIR = ROOT / "plots" / "diff"
DECISION_LOG = ROOT / "docs" / "decision-log-diff.md"

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_24",
    "lag_168",
    "rolling_mean_24",
    "hour_of_day",
    "day_of_week",
    "month",
]

TEST_FRACTION = 0.1
VALIDATION_FRACTION = 0.1
RMSE_GATE = 48.0
PEAK_QUANTILE = 0.9
PEAK_ABS_RESIDUAL = 50.0
# A clear fan: residual scale in the top fitted quartile is at least 1.5x
# the bottom quartile. p-values are not used; n is large enough to bless noise.
FAN_SPREAD_MIN = 1.5
CURVATURE_CORR_MIN = 0.30
SKEW_MIN = 1.0

TREE_CONSTRAINTS = {
    "random_forest": {
        "name": "RandomForest",
        "estimator": RandomForestRegressor,
        "params": {
            "n_estimators": 200,
            "max_depth": 6,
            "min_samples_leaf": 20,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": 1,
        },
    },
    "gradient_boosting": {
        "name": "GradientBoosting",
        "estimator": GradientBoostingRegressor,
        "params": {
            "n_estimators": 150,
            "max_depth": 3,
            "learning_rate": 0.08,
            "min_samples_leaf": 20,
            "subsample": 0.8,
            "random_state": 42,
        },
    },
}

# Short chronological grid. Current locked settings stay inside the grid.
RF_MAX_DEPTHS = (4, 6, 8)
RF_MIN_SAMPLES_LEAF = (10, 20, 40)
GB_MAX_DEPTHS = (2, 3, 4)
GB_LEARNING_RATES = (0.05, 0.08, 0.10)

RUN_START = "<!-- pipeline-run:start -->"
RUN_END = "<!-- pipeline-run:end -->"


class ConstantModel:
    """One stored number, predicted for every row."""

    def __init__(self, name, value):
        self.name = name
        self.value = float(value)

    def predict(self, frame):
        return np.full(len(frame), self.value, dtype=float)


class ColumnModel:
    """A baseline that copies one already-built column."""

    def __init__(self, name, column):
        self.name = name
        self.column = column

    def predict(self, frame):
        return frame[self.column].to_numpy(dtype=float)


class SklearnModel:
    """A fitted sklearn estimator bound to the locked feature columns."""

    def __init__(self, name, estimator):
        self.name = name
        self.estimator = estimator

    def predict(self, frame):
        return np.asarray(self.estimator.predict(frame[FEATURE_COLUMNS]), dtype=float)


class DifferencedModel:
    """Fit the first difference, then recover the level with the known previous hour."""

    def __init__(self, name, inner):
        self.name = name
        self.inner = inner

    def predict(self, frame):
        previous = frame["lag_1"].to_numpy(dtype=float)
        return previous + np.asarray(self.inner.predict(frame), dtype=float)


def load_raw(path):
    """Read taxi.csv and refuse anything that is not a complete 10-minute grid."""
    frame = pd.read_csv(path)
    expected_columns = ["datetime", "num_orders"]
    if list(frame.columns) != expected_columns:
        raise ValueError("taxi.csv columns must be datetime, num_orders")
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    if frame["datetime"].duplicated().any():
        raise ValueError("duplicate timestamps in taxi.csv")
    if frame["num_orders"].isna().any():
        raise ValueError("missing num_orders")
    if (frame["num_orders"] < 0).any():
        raise ValueError("negative num_orders")
    frame = frame.sort_values("datetime").set_index("datetime")
    expected_index = pd.date_range(frame.index[0], frame.index[-1], freq="10min")
    if len(frame) != len(expected_index) or not frame.index.equals(expected_index):
        raise ValueError("raw series is not a complete 10-minute grid")
    frame["num_orders"] = frame["num_orders"].astype(int)
    return frame


def resample_hourly(raw):
    """Sum 10-minute orders into hourly totals."""
    hourly = raw.resample("1H").sum()
    hourly["num_orders"] = hourly["num_orders"].astype(int)
    return hourly


def build_features(hourly):
    """Lag, rolling, and calendar features for the hour being forecast.

    At hour t the level is num_orders[t]. lag_k is num_orders[t-k].
    The modeling target is the first difference: level[t] - lag_1[t].
    rolling_mean_24 is the mean of the previous 24 hours, excluding t.
    Calendar fields are the clock time of hour t, which is known before it starts.
    """
    orders = hourly["num_orders"]
    frame = pd.DataFrame(index=hourly.index)
    frame["level"] = orders.astype(float)
    frame["lag_1"] = orders.shift(1)
    frame["lag_2"] = orders.shift(2)
    frame["lag_3"] = orders.shift(3)
    frame["lag_24"] = orders.shift(24)
    frame["lag_168"] = orders.shift(168)
    frame["rolling_mean_24"] = orders.shift(1).rolling(24).mean()
    frame["hour_of_day"] = frame.index.hour.astype(int)
    frame["day_of_week"] = frame.index.dayofweek.astype(int)
    frame["month"] = frame.index.month.astype(int)
    frame["target"] = frame["level"] - frame["lag_1"]
    return frame.dropna()


def chronological_split(features, hourly, test_fraction):
    """Hold out the last test_fraction of the hourly series, in time order.

    The cut is on the hourly index, not on the feature table, so the test set
    stays the final 10 percent of hours (~441) after incomplete early rows are dropped.
    """
    n_test = int(len(hourly) * test_fraction)
    if n_test < 1:
        raise ValueError("test window is empty")
    test_start = hourly.index[-n_test]
    train = features.loc[features.index < test_start]
    test = features.loc[features.index >= test_start]
    if train.empty or test.empty:
        raise ValueError("split produced an empty slice")
    if train.index.max() >= test.index.min():
        raise ValueError("split is not chronological")
    return train, test, test_start, n_test


def prevalidation_split(train):
    """Split train into the fit window and the last chronological validation slice.

    The validation slice is the last VALIDATION_FRACTION of train. The fit window
    is every earlier train hour. Peak cutoffs and model selection use only this
    fit window; the validation slice is scored, not used to set the cutoff.
    """
    n_valid = int(len(train) * VALIDATION_FRACTION)
    if n_valid < 1:
        raise ValueError("validation window is empty")
    valid_start = train.index[-n_valid]
    fit = train.loc[train.index < valid_start]
    valid = train.loc[train.index >= valid_start]
    if fit.empty or valid.empty:
        raise ValueError("validation split produced an empty slice")
    if fit.index.max() >= valid.index.min():
        raise ValueError("validation split is not chronological")
    return fit, valid, valid_start


def peak_threshold_from_fit(fit):
    """90th percentile of hourly order levels on the pre-validation fit window."""
    return float(fit["level"].quantile(PEAK_QUANTILE))


def fit_dummy(train, kind):
    """No-training level baselines. Seasonal naive is lag 168 (same hour a week ago).

    DummyLag1 is the inverted forecast of a zero difference.
    """
    if kind == "median":
        return ConstantModel("DummyMedian", train["level"].median())
    if kind == "lag1":
        return ColumnModel("DummyLag1", "lag_1")
    if kind == "lag24":
        return ColumnModel("DummyLag24", "lag_24")
    if kind == "seasonal":
        return ColumnModel("DummySeasonal", "lag_168")
    raise ValueError("unknown dummy kind: %s" % kind)


def fit_linear_model(train):
    """Fit linear regression on the first difference, then invert to the level."""
    estimator = LinearRegression()
    estimator.fit(train[FEATURE_COLUMNS], train["target"])
    return DifferencedModel("LinearRegression", SklearnModel("LinearRegression", estimator))


def fit_linear(train):
    """Fit the differenced linear model and diagnose level residuals on train."""
    model = fit_linear_model(train)
    diagnostics = residual_diagnostics(train["level"].to_numpy(dtype=float), model.predict(train))
    return model, diagnostics


def fit_tree(train, kind, overrides=None, name=None):
    """Fit one tree ensemble on the first difference, then invert to the level."""
    spec = TREE_CONSTRAINTS[kind]
    params = dict(spec["params"])
    if overrides:
        params.update(overrides)
    estimator = spec["estimator"](**params)
    estimator.fit(train[FEATURE_COLUMNS], train["target"])
    model_name = name or spec["name"]
    return DifferencedModel(model_name, SklearnModel(model_name, estimator))


def residual_diagnostics(y, yhat):
    """Numbers behind the linear rejection rule. Residual = actual - predicted."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    resid = y - yhat
    curvature = _corr(resid, (yhat - yhat.mean()) ** 2)
    fan_corr = _corr(np.abs(resid), yhat)
    q1, q3 = np.quantile(yhat, [0.25, 0.75])
    std_low = float(resid[yhat <= q1].std(ddof=1))
    std_high = float(resid[yhat >= q3].std(ddof=1))
    if std_low == 0:
        spread_ratio = float("inf") if std_high > 0 else 1.0
    else:
        spread_ratio = std_high / std_low
    return {
        "curvature_corr": curvature,
        "fan_corr": fan_corr,
        "spread_ratio": float(spread_ratio),
        "skewness": float(skew(resid, bias=False)),
        "resid": resid,
        "fitted": yhat,
    }


def rejection_reasons(diagnostics, linear_peak_mad, best_dummy_peak_mad):
    """Locked rule: fan, or curvature, or heavy right skew, or worse peak-hour MAD than the best dummy."""
    reasons = []
    if abs(diagnostics["curvature_corr"]) >= CURVATURE_CORR_MIN:
        reasons.append(
            "curvature: |corr(residual, fitted^2)| = %.3f >= %.2f"
            % (abs(diagnostics["curvature_corr"]), CURVATURE_CORR_MIN)
        )
    if diagnostics["spread_ratio"] >= FAN_SPREAD_MIN:
        reasons.append(
            "fan: upper/lower fitted-quartile residual std = %.2f >= %.2f"
            % (diagnostics["spread_ratio"], FAN_SPREAD_MIN)
        )
    if diagnostics["skewness"] > SKEW_MIN:
        reasons.append(
            "heavy right skew: residual skewness = %.3f > %.2f"
            % (diagnostics["skewness"], SKEW_MIN)
        )
    if linear_peak_mad > best_dummy_peak_mad:
        reasons.append(
            "peak-hour MAD %.2f worse than best dummy %.2f" % (linear_peak_mad, best_dummy_peak_mad)
        )
    return reasons


def rank_key(result):
    """Validation ranking, written before the scores are read. Lower is better."""
    return (result["peak_mad"], result["rmse"], result["max_positive_residual"])


def score_validation(fit, valid, peak_threshold):
    """Fit every candidate on the fit window and score the validation slice.

    The test set is not used. Grid rows keep the settings that produced them.
    """
    rows = []
    for kind in ("median", "lag1", "lag24", "seasonal"):
        model = fit_dummy(fit, kind)
        result = evaluate(model, valid, peak_threshold)
        result["family"] = "dummy"
        result["kind"] = kind
        result["params"] = {}
        rows.append(result)

    linear = fit_linear_model(fit)
    result = evaluate(linear, valid, peak_threshold)
    result["family"] = "linear"
    result["kind"] = "linear"
    result["params"] = {}
    rows.append(result)

    for depth in RF_MAX_DEPTHS:
        for leaf in RF_MIN_SAMPLES_LEAF:
            params = {"max_depth": depth, "min_samples_leaf": leaf}
            name = "RandomForest d=%d leaf=%d" % (depth, leaf)
            model = fit_tree(fit, "random_forest", params, name=name)
            result = evaluate(model, valid, peak_threshold)
            result["family"] = "random_forest"
            result["kind"] = "random_forest"
            result["params"] = params
            rows.append(result)

    for depth in GB_MAX_DEPTHS:
        for rate in GB_LEARNING_RATES:
            params = {"max_depth": depth, "learning_rate": rate}
            name = "GradientBoosting d=%d lr=%.2f" % (depth, rate)
            model = fit_tree(fit, "gradient_boosting", params, name=name)
            result = evaluate(model, valid, peak_threshold)
            result["family"] = "gradient_boosting"
            result["kind"] = "gradient_boosting"
            result["params"] = params
            rows.append(result)
    return rows


def choose_validation_winners(rows):
    """Pick the forecast, the RandomForest row, and the GradientBoosting row."""
    forecast = min(rows, key=rank_key)
    rf_row = min((row for row in rows if row["family"] == "random_forest"), key=rank_key)
    gb_row = min((row for row in rows if row["family"] == "gradient_boosting"), key=rank_key)
    return forecast, rf_row, gb_row


def refit_candidate(train, row):
    """Refit one validation winner on the full train set."""
    if row["family"] == "dummy":
        return fit_dummy(train, row["kind"])
    if row["family"] == "linear":
        return fit_linear_model(train)
    return fit_tree(train, row["kind"], row["params"], name=row["name"])


def evaluate(model, frame, peak_threshold):
    """RMSE, peak-hour MAD, and the worst under-forecast on the order level.

    Residual = actual level - predicted level. A peak hour is volume only:
    level at least the fit-window cutoff.
    """
    y = frame["level"].to_numpy(dtype=float)
    yhat = np.asarray(model.predict(frame), dtype=float)
    resid = y - yhat
    abs_error = np.abs(resid)
    peak = y >= peak_threshold
    if not peak.any():
        raise ValueError("peak set is empty")
    peak_abs = abs_error[peak]
    quantiles = np.quantile(peak_abs, [0.5, 0.9, 0.95])
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return {
        "name": model.name,
        "rmse": rmse,
        "peak_mad": float(peak_abs.mean()),
        "peak_abs_p50": float(quantiles[0]),
        "peak_abs_p90": float(quantiles[1]),
        "peak_abs_p95": float(quantiles[2]),
        "max_positive_residual": float(resid.max()),
        "meets_rmse_gate": rmse <= RMSE_GATE,
        "n": int(len(frame)),
        "n_peak": int(peak.sum()),
    }


def staffing_override_mask(model, train, test, peak_threshold):
    """Hours where the point forecast should not be staffed to on its own.

    Known before the hour starts: yesterday's same hour was a peak, the hour
    that just finished was a peak, or that hour's absolute residual exceeded 50.
    """
    window = pd.concat([train.tail(1), test])
    y = window["level"].to_numpy(dtype=float)
    resid = y - np.asarray(model.predict(window), dtype=float)
    previous_abs = np.abs(resid[:-1])
    body = window.iloc[1:]
    return (
        (body["lag_24"].to_numpy(dtype=float) >= peak_threshold)
        | (body["lag_1"].to_numpy(dtype=float) >= peak_threshold)
        | (previous_abs > PEAK_ABS_RESIDUAL)
    )


def save_time_series(raw, hourly, path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    axes[0].plot(raw.index, raw["num_orders"], linewidth=0.3)
    axes[0].set_title("Raw 10-minute orders")
    axes[0].set_ylabel("num_orders")
    axes[1].plot(hourly.index, hourly["num_orders"], linewidth=0.6)
    axes[1].set_title("Hourly orders")
    axes[1].set_ylabel("num_orders")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_histogram(hourly, peak_threshold, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(hourly["num_orders"], bins=40)
    ax.axvline(peak_threshold, color="C1", label="series 90th percentile %.0f" % peak_threshold)
    ax.set_title("Hourly num_orders")
    ax.set_xlabel("num_orders")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_decompose(series, period, path, title=None):
    result = seasonal_decompose(
        series,
        model="additive",
        period=period,
        extrapolate_trend="freq",
    )
    fig = result.plot()
    fig.set_size_inches(10, 8)
    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_difference_series(diff, path):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(diff.index, diff.to_numpy(), linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("First difference of hourly num_orders")
    ax.set_xlabel("hour")
    ax.set_ylabel("delta num_orders")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_residual_plots(index, diagnostics, path):
    resid = diagnostics["resid"]
    fitted = diagnostics["fitted"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].scatter(fitted, resid, s=4, alpha=0.3)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Residual vs fitted")
    axes[0].set_xlabel("fitted")
    axes[0].set_ylabel("residual")
    axes[1].plot(index, resid, linewidth=0.4)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Residual vs time")
    axes[2].hist(resid, bins=40)
    axes[2].set_title("Residual histogram")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)



def _binned_residual_std(fitted, resid, n_bins=20):
    """Return (bin-mean fitted, residual std, sort order, edges) after sorting by fitted."""
    fitted = np.asarray(fitted, dtype=float)
    resid = np.asarray(resid, dtype=float)
    order = np.argsort(fitted)
    fitted_s = fitted[order]
    resid_s = resid[order]
    edges = np.linspace(0, len(fitted_s), n_bins + 1, dtype=int)
    centers, stds = [], []
    for i in range(n_bins):
        start, end = edges[i], edges[i + 1]
        if end - start < 5:
            continue
        centers.append(float(fitted_s[start:end].mean()))
        stds.append(float(resid_s[start:end].std(ddof=1)))
    return np.asarray(centers), np.asarray(stds), order, edges


def save_residual_spread_vs_fitted(
    diagnostics,
    path,
    n_bins=20,
    compare_diagnostics=None,
    label="model",
    compare_label="compare",
):
    """Complementary fan view: residual std in fitted bins vs bin-mean fitted.

    If compare_diagnostics is given (same rows), both residual spreads use the
    same hour bins defined by the primary fitted values.
    """
    fitted = np.asarray(diagnostics["fitted"], dtype=float)
    resid = np.asarray(diagnostics["resid"], dtype=float)
    centers, stds, order, edges = _binned_residual_std(fitted, resid, n_bins=n_bins)
    q1, q3 = np.quantile(fitted, [0.25, 0.75])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(centers, stds, marker="o", color="C0", label=label)

    if compare_diagnostics is not None:
        compare_resid = np.asarray(compare_diagnostics["resid"], dtype=float)
        if len(compare_resid) != len(resid):
            raise ValueError("compare diagnostics must cover the same rows")
        compare_resid_s = compare_resid[order]
        compare_stds = []
        compare_centers = []
        for i in range(n_bins):
            start, end = edges[i], edges[i + 1]
            if end - start < 5:
                continue
            compare_centers.append(float(fitted[order][start:end].mean()))
            compare_stds.append(float(compare_resid_s[start:end].std(ddof=1)))
        ax.plot(
            compare_centers,
            compare_stds,
            marker="s",
            color="C3",
            linestyle="--",
            label=compare_label,
        )
        c = np.asarray(compare_centers)
        s0 = np.asarray(stds[: len(c)])
        s1 = np.asarray(compare_stds)
        ax.fill_between(c, s0, s1, where=(s1 > s0), color="C3", alpha=0.15, label="linear worse (higher spread)")
        ax.fill_between(c, s0, s1, where=(s0 > s1), color="C0", alpha=0.15, label="winner worse (higher spread)")

    ax.axvline(q1, color="0.5", linestyle="--", linewidth=0.9, label="primary fitted Q1/Q3")
    ax.axvline(q3, color="0.5", linestyle="--", linewidth=0.9)
    ax.set_xlabel("fitted (bin mean of primary model)")
    ax.set_ylabel("residual std in bin")
    title = "Binned residual spread vs fitted (fan check)"
    if compare_diagnostics is not None:
        title = "Binned residual spread vs fitted — %s vs %s" % (label, compare_label)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)

def write_decision_log(path, body):
    """Replace the pipeline section so a second run ends in the same text."""
    block = "%s\n%s\n%s\n" % (RUN_START, body.rstrip(), RUN_END)
    existing = path.read_text() if path.exists() else "# Decision log\n"
    if RUN_START in existing and RUN_END in existing:
        pre = existing.split(RUN_START)[0]
        post = existing.split(RUN_END, 1)[1]
        if post.startswith("\n"):
            post = post[1:]
        updated = pre + block + post
    else:
        if existing and not existing.endswith("\n"):
            existing += "\n"
        updated = existing + "\n" + block
    path.write_text(updated)


def run_contract_checks():
    """Small examples for the contracts. They do not touch the taxi file."""
    idx = pd.date_range("2018-03-01", periods=12, freq="10min")
    raw = pd.DataFrame({"num_orders": [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]}, index=idx)
    hourly = resample_hourly(raw)
    if list(hourly["num_orders"]) != [6, 12]:
        raise AssertionError("resample_hourly did not sum the two hours")

    # Need >168 hours so lag_168 exists after dropping incomplete early rows.
    hours = pd.date_range("2018-03-01", periods=200, freq="1H")
    series = pd.DataFrame({"num_orders": np.arange(200)}, index=hours)
    features = build_features(series)
    row = features.iloc[0]
    # First complete row is hour 168: level=168, difference=1, lag_1=167, lag_24=144, lag_168=0.
    if (
        row["level"] != 168
        or row["target"] != 1
        or row["lag_1"] != 167
        or row["lag_24"] != 144
        or row["lag_168"] != 0
    ):
        raise AssertionError("lags are not aligned to the target hour")
    if row["rolling_mean_24"] != np.arange(144, 168).mean():
        raise AssertionError("rolling mean includes the target hour or the wrong window")

    long_hours = pd.date_range("2018-03-01", periods=300, freq="1H")
    long_series = pd.DataFrame({"num_orders": np.arange(300)}, index=long_hours)
    long_features = build_features(long_series)
    train, test, test_start, n_test = chronological_split(long_features, long_series, 0.1)
    if n_test != 30 or len(test) != 30 or test_start != long_hours[-30]:
        raise AssertionError("test set is not the last 10 percent of hours")
    if train.index.max() >= test.index.min():
        raise AssertionError("train overlaps test")

    dummy_train = pd.DataFrame(
        {
            "level": [1.0, 2.0, 3.0],
            "target": [1.0, 1.0, 1.0],
            "lag_1": [0.0, 1.0, 2.0],
            "lag_24": [5.0, 6.0, 7.0],
            "lag_168": [8.0, 9.0, 10.0],
        }
    )
    seasonal = fit_dummy(dummy_train, "seasonal")
    lag24 = fit_dummy(dummy_train, "lag24")
    if not np.array_equal(seasonal.predict(dummy_train), dummy_train["lag_168"].to_numpy(dtype=float)):
        raise AssertionError("seasonal naive is not lag-168")
    if np.array_equal(seasonal.predict(dummy_train), lag24.predict(dummy_train)):
        raise AssertionError("seasonal naive should differ from lag-24")
    if "lag_168" not in FEATURE_COLUMNS:
        raise AssertionError("lag_168 must be in the linear/tree feature set")

    scored = pd.DataFrame(
        {
            "level": [0.0, 100.0],
            "target": [0.0, 100.0],
            "lag_1": [0.0, 0.0],
            "lag_24": [0.0, 0.0],
            "lag_168": [0.0, 0.0],
        }
    )
    result = evaluate(ConstantModel("DummyMedian", 0.0), scored, peak_threshold=50)
    if result["n_peak"] != 1 or result["peak_mad"] != 100 or result["max_positive_residual"] != 100:
        raise AssertionError("evaluate mis-counted the peak error")
    quiet = pd.DataFrame(
        {
            "level": [10.0, 80.0],
            "target": [10.0, 70.0],
            "lag_1": [0.0, 10.0],
            "lag_24": [0.0, 0.0],
            "lag_168": [0.0, 0.0],
        }
    )
    inverted = DifferencedModel("ZeroDiff", ConstantModel("ZeroDiff", 0.0))
    if not np.array_equal(inverted.predict(quiet), quiet["lag_1"].to_numpy(dtype=float)):
        raise AssertionError("zero difference must invert to lag_1")
    quiet_result = evaluate(ConstantModel("DummyMedian", 80.0), quiet, peak_threshold=50)
    if quiet_result["n_peak"] != 1:
        raise AssertionError("peak hours must be volume only")

    fan = rejection_reasons(
        {"curvature_corr": 0.0, "spread_ratio": 2.0, "skewness": 0.2}, 10, 12
    )
    clean = rejection_reasons(
        {"curvature_corr": 0.0, "spread_ratio": 1.1, "skewness": 0.2}, 10, 12
    )
    worse = rejection_reasons(
        {"curvature_corr": 0.0, "spread_ratio": 1.1, "skewness": 0.2}, 20, 12
    )
    if not any(reason.startswith("fan:") for reason in fan):
        raise AssertionError("fan was not rejected")
    if clean:
        raise AssertionError("clean diagnostics were rejected")
    if not any(reason.startswith("peak-hour MAD") for reason in worse):
        raise AssertionError("worse peak-hour MAD was not rejected")


def _corr(left, right):
    if np.std(left) == 0 or np.std(right) == 0:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _fmt(result):
    return "%-18s RMSE %6.2f   peak-hour MAD %6.2f   max under-forecast %7.1f" % (
        result["name"],
        result["rmse"],
        result["peak_mad"],
        result["max_positive_residual"],
    )


def _metric_table(results):
    lines = ["| Model | RMSE | Peak-hour MAD | Max positive residual |", "|---|---:|---:|---:|"]
    for result in results:
        lines.append(
            "| %s | %.2f | %.2f | %.1f |"
            % (
                result["name"],
                result["rmse"],
                result["peak_mad"],
                result["max_positive_residual"],
            )
        )
    return "\n".join(lines)


def _run_body(context):
    core = context["core"]
    gate = "passed" if core["meets_rmse_gate"] else "failed"
    if context["rejected"]:
        linear_line = "Residual warnings recorded. " + " ".join(context["reasons"])
    else:
        linear_line = "No residual warning fired."
    dummy_rows = _metric_table([item[1] for item in context["dummy_test"]])
    all_test_rows = _metric_table(context["all_test"])
    lines = [
        "## Differenced pipeline run",
        "",
        "| Item | Value |",
        "|---|---|",
        "| Target | First difference of hourly num_orders, inverted to level with lag_1 |",
        "| Core model | %s |" % core["name"],
        "| Test hours | %d starting %s |" % (context["n_test"], context["test_start"]),
        "| Series 90th percentile (descriptive) | %.1f |" % context["series_p90"],
        "| Pre-validation fit window | %d hours, %s to %s |"
        % (context["n_fit"], context["fit_window_start"], context["fit_window_end"]),
        "| Peak threshold (90th percentile of fit-window orders) | %.1f |"
        % context["peak_threshold"],
        "| Test RMSE | %.2f |" % core["rmse"],
        "| RMSE gate (<= %.0f) | %s |" % (RMSE_GATE, gate),
        "| Peak-hour MAD | %.2f |" % core["peak_mad"],
        "| Peak absolute error p50 / p90 / p95 | %.1f / %.1f / %.1f |"
        % (core["peak_abs_p50"], core["peak_abs_p90"], core["peak_abs_p95"]),
        "| Max positive residual (under-forecast) | %.1f |" % core["max_positive_residual"],
        "| Test hours where the point forecast should be ignored | %d of %d |"
        % (context["n_override"], core["n"]),
        "",
        "Linear check (training residuals): %s" % linear_line,
        "Core choice: %s. Residual fan/skew are a warning. They do not choose the model, and they are not rechecked against the test set."
        % context["core_choice"],
        "",
        "Spread ratio %.2f, |residual| correlation %.3f, curvature correlation %.3f, skewness %.3f. Training peak-hour MAD %.2f versus best dummy (%s) %.2f."
        % (
            context["diagnostics"]["spread_ratio"],
            context["diagnostics"]["fan_corr"],
            context["diagnostics"]["curvature_corr"],
            context["diagnostics"]["skewness"],
            context["linear_train"]["peak_mad"],
            context["best_dummy_name"],
            context["best_dummy_peak_mad"],
        ),
        "",
        "### Validation scores",
        "",
        "Every candidate was fit on the pre-validation fit window and scored on the last 10 percent of train. Ranking is peak-hour MAD, then RMSE, then max positive residual.",
        "",
        _metric_table(context["validation_rows"]),
        "",
        "Validation forecast: %s. RandomForest winner: %s. GradientBoosting winner: %s."
        % (context["forecast_name"], context["rf_name"], context["gb_name"]),
        "",
        "### Dummy scores on the test set",
        "",
        dummy_rows,
        "",
        "### Selected models on the test set",
        "",
        all_test_rows,
        "",
        "The test set was scored after validation selection. Grid rows that lost stay on the validation table only.",
        "",
    ]
    if context.get("tree_diagnostics"):
        lines.extend(["### Tree residual diagnostics (train)", ""])
        for name, diag in context["tree_diagnostics"].items():
            lines.append(
                "%s: spread ratio %.2f, |residual| correlation %.3f, curvature correlation %.3f, skewness %.3f."
                % (
                    name,
                    diag["spread_ratio"],
                    diag["fan_corr"],
                    diag["curvature_corr"],
                    diag["skewness"],
                )
            )
        lines.append("")
    lines.extend(
        [
            "### When to override or ignore",
            "",
            context["override_text"],
            "",
            "### Decisions made by this run",
            "",
            "| ID | Item | Decision / Assumption | Technical basis | Downside if wrong |",
            "|----|------|-----------------------|-----------------|-------------------|",
            "| D11 | Feature alignment | Target is num_orders at hour t. lag_k is t-k. Rolling mean is the prior 24 hours, excluding t. Calendar fields are hour t. | The hour being staffed is known; its orders are not. | A one-hour shift in the calendar columns would staff the wrong clock hour. |",
            "| D12 | Seasonal naive | Same hour one week ago: y[t-168] on the hourly grid (lag_168). Distinct from lag-24 (yesterday). | Weekly seasonality from decomposition; avoids a duplicate of lag-24. | A weak weekly signal would make this baseline uninformative. |",
            "| D13 | Clear fan | Reject linear when the upper-quartile residual std is at least 1.5 times the lower quartile. Curvature cutoff is absolute correlation 0.30. Heavy skew is skewness above 1. | The fan is a change in scale, not a p-value. | A real fan below 1.5 would keep a linear core path. |",
            "| D14 | Tree constraints | Earlier run used one fixed setting per tree family. | Constrained trees are the outer limit of the core path. | A single unsearched setting could hide a better constrained fit. |",
            "| D19 | Volume-only peaks | Peak-hour MAD uses hours whose volume is at least the fit-window cutoff. A large residual does not make an hour a peak. | Every model must be scored on the same hours. | A quiet hour with a large miss is reported by max under-forecast, not by peak-hour MAD. |",
            "| D20 | Validation selection | Fit dummies, linear regression, and the RandomForest and GradientBoosting grids on the fit window. Rank validation peak-hour MAD, then RMSE, then max positive residual. Refit the forecast and the winning tree rows on full train. Score the test set once. | The test set is the final unbiased score. | A later validation window could rank the candidates differently. |",
            "| D15 | Peak cutoff | Earlier run used the 90th percentile of the full hourly series, the ~143 figure. | Decision D2. | That cutoff used the whole sample's level, including test set months. |",
            "| D18 | Scoring peak cutoff | 90th percentile of hourly orders on the pre-validation fit window. The fit window is train before the last 10 percent of train. Validation and test hours do not set the cutoff. | Peak-hour scores compare models. A cutoff taken from the full series would let validation and test volume define the peaks being scored. A cutoff taken from all of train would let the validation slice define the peaks used to score that same slice. The fit window is the sample the selection models are allowed to see when the cutoff is fixed. | On a rising series this cutoff sits below the full-series 90th percentile, so more of the later busy hours count as peaks. |",
            "| D16 | Weekly lag in feature set | lag_168 is in FEATURE_COLUMNS for linear, RandomForest, and GradientBoosting. DummySeasonal still copies lag_168 with no training. | DummySeasonal beat constrained trees on test peaks when trees could not see the weekly lag. | If weekly seasonality is weak, lag_168 is an extra correlated input and the learners may overweight it. |",
            "| D17 | Core model after residual warnings | Earlier run kept LinearRegression because its test-set peak-hour MAD and max under-forecast were not worse than the other scored models. | That choice used the test set. | A test-set choice makes the reported test score optimistic. |",
            "| D21 | Forecast from validation | The reported forecast is %s, the lowest validation row under the ranking in D20. | Selection uses the last 10 percent of train. | The test score does not reopen this choice. |"
            % context["forecast_name"],
            "",
        ]
    )
    return "\n".join(lines)


def main():
    run_contract_checks()
    raw = load_raw(DATA_PATH)
    hourly = resample_hourly(raw)
    months = set(int(m) for m in hourly.index.month.unique())
    if not months <= set(range(3, 9)):
        raise ValueError("hourly months fall outside March-August")

    PLOT_DIR.mkdir(exist_ok=True)
    series_p90 = float(hourly["num_orders"].quantile(PEAK_QUANTILE))
    save_time_series(raw, hourly, PLOT_DIR / "time_series_raw_hourly.png")
    save_histogram(hourly, series_p90, PLOT_DIR / "histograms.png")
    save_decompose(hourly["num_orders"], 24, PLOT_DIR / "seasonal_decompose_24h.png")
    save_decompose(hourly["num_orders"], 168, PLOT_DIR / "seasonal_decompose_168h.png")
    diff = hourly["num_orders"].diff().dropna()
    save_difference_series(diff, PLOT_DIR / "hourly_num_orders_diff.png")
    save_decompose(
        diff,
        24,
        PLOT_DIR / "hourly_diff_seasonal_decompose_24h.png",
        title="First difference of hourly num_orders — period 24",
    )
    save_decompose(
        diff,
        168,
        PLOT_DIR / "hourly_diff_seasonal_decompose_168h.png",
        title="First difference of hourly num_orders — period 168",
    )

    features = build_features(hourly)
    train, test, test_start, n_test = chronological_split(features, hourly, TEST_FRACTION)
    fit_window, valid, valid_start = prevalidation_split(train)
    peak_threshold = peak_threshold_from_fit(fit_window)

    validation_rows = score_validation(fit_window, valid, peak_threshold)
    forecast_row, rf_row, gb_row = choose_validation_winners(validation_rows)

    dummies = [fit_dummy(train, kind) for kind in ("median", "lag1", "lag24", "seasonal")]
    dummy_train = [(model, evaluate(model, train, peak_threshold)) for model in dummies]
    best_dummy_model, best_dummy_eval = min(dummy_train, key=lambda pair: pair[1]["peak_mad"])

    linear, diagnostics = fit_linear(train)
    linear_train = evaluate(linear, train, peak_threshold)
    reasons = rejection_reasons(
        diagnostics, linear_train["peak_mad"], best_dummy_eval["peak_mad"]
    )
    save_residual_plots(train.index, diagnostics, PLOT_DIR / "residual_diagnostics_linear.png")
    save_residual_spread_vs_fitted(
        diagnostics, PLOT_DIR / "residual_spread_vs_fitted_binned.png"
    )

    rf = refit_candidate(train, rf_row)
    gb = refit_candidate(train, gb_row)
    core_model = refit_candidate(train, forecast_row)
    tree_diagnostics = {}
    for model, plot_name in ((rf, "RandomForest"), (gb, "GradientBoosting")):
        diag = residual_diagnostics(
            train["level"].to_numpy(dtype=float),
            model.predict(train),
        )
        tree_diagnostics[model.name] = diag
        save_residual_plots(
            train.index,
            diag,
            PLOT_DIR / ("residual_diagnostics_%s.png" % plot_name),
        )
        save_residual_spread_vs_fitted(
            diag,
            PLOT_DIR / ("residual_spread_compare_%s_vs_linear.png" % plot_name),
            compare_diagnostics=diagnostics,
            label=model.name,
            compare_label="LinearRegression",
        )

    dummy_test = [(model, evaluate(model, test, peak_threshold)) for model in dummies]
    linear_test = evaluate(linear, test, peak_threshold)
    rf_test = evaluate(rf, test, peak_threshold)
    gb_test = evaluate(gb, test, peak_threshold)
    all_test = [item[1] for item in dummy_test] + [linear_test, rf_test, gb_test]
    core = evaluate(core_model, test, peak_threshold)
    core_choice = (
        "%s selected on validation: peak-hour MAD %.2f, RMSE %.2f, max under-forecast %.1f"
        % (
            forecast_row["name"],
            forecast_row["peak_mad"],
            forecast_row["rmse"],
            forecast_row["max_positive_residual"],
        )
    )
    override = staffing_override_mask(core_model, train, test, peak_threshold)
    override_text = (
        "Ignore the point forecast as a staffing order when lag_24 or lag_1 is at least "
        "the peak threshold (%.0f), or when the absolute residual on the hour that just "
        "finished exceeds %.0f. The test set still under-forecasts a single hour by %.0f "
        "orders, so an RMSE inside the gate does not bound a peak hour. On ordinary hours "
        "do not add a standing buffer: extra drivers are a cost pushed onto drivers."
        % (peak_threshold, PEAK_ABS_RESIDUAL, core["max_positive_residual"])
    )

    context = {
        "core": core,
        "n_test": n_test,
        "test_start": test_start,
        "peak_threshold": peak_threshold,
        "fit_window_start": fit_window.index[0],
        "fit_window_end": fit_window.index[-1],
        "n_fit": int(len(fit_window)),
        "valid_start": valid_start,
        "n_valid": int(len(valid)),
        "series_p90": series_p90,
        "n_override": int(override.sum()),
        "rejected": bool(reasons),
        "reasons": reasons,
        "diagnostics": diagnostics,
        "linear_train": linear_train,
        "best_dummy_name": best_dummy_model.name,
        "best_dummy_peak_mad": best_dummy_eval["peak_mad"],
        "dummy_test": dummy_test,
        "all_test": all_test,
        "validation_rows": validation_rows,
        "forecast_name": forecast_row["name"],
        "rf_name": rf_row["name"],
        "gb_name": gb_row["name"],
        "tree_diagnostics": tree_diagnostics,
        "core_choice": core_choice,
        "override_text": override_text,
    }
    write_decision_log(DECISION_LOG, _run_body(context))

    print("Differenced pipeline. Learned models fit the first difference and invert to level.")
    print("Raw rows: %d. Hourly rows: %d." % (len(raw), len(hourly)))
    print("Test: %d hours starting %s." % (n_test, test_start))
    print(
        "Pre-validation fit window: %d hours from %s to %s."
        % (len(fit_window), fit_window.index[0], fit_window.index[-1])
    )
    print("Validation: %d hours starting %s." % (len(valid), valid_start))
    print("Series 90th percentile (descriptive only): %.1f" % series_p90)
    print(
        "Peak threshold (90th percentile of fit-window orders): %.1f"
        % peak_threshold
    )
    seasonal_train = next(result for model, result in dummy_train if model.name == "DummySeasonal")
    print("DummySeasonal train RMSE %.2f. Train peak-hour MAD %.2f." % (seasonal_train["rmse"], seasonal_train["peak_mad"]))
    print("Validation scores:")
    for result in validation_rows:
        print("  " + _fmt(result))
    print(
        "Validation forecast: %s. RandomForest winner: %s. GradientBoosting winner: %s."
        % (forecast_row["name"], rf_row["name"], gb_row["name"])
    )
    print("Linear training RMSE %.2f." % linear_train["rmse"])
    print(
        "Linear training peak-hour MAD %.2f vs best dummy %s %.2f."
        % (linear_train["peak_mad"], best_dummy_model.name, best_dummy_eval["peak_mad"])
    )
    print(
        "Linear diagnostics: spread ratio %.2f, fan corr %.3f, curvature corr %.3f, skew %.3f."
        % (
            diagnostics["spread_ratio"],
            diagnostics["fan_corr"],
            diagnostics["curvature_corr"],
            diagnostics["skewness"],
        )
    )
    if reasons:
        print("Linear residual warnings:")
        for reason in reasons:
            print("  - " + reason)
    else:
        print("No linear residual warning fired.")
    for name, diag in tree_diagnostics.items():
        print(
            "%s diagnostics: spread ratio %.2f, fan corr %.3f, curvature corr %.3f, skew %.3f."
            % (name, diag["spread_ratio"], diag["fan_corr"], diag["curvature_corr"], diag["skewness"])
        )
    print("Dummy test-set scores:")
    for _, result in dummy_test:
        print("  " + _fmt(result))
    print("Selected models on the test set:")
    for result in all_test:
        print("  " + _fmt(result))
    print(core_choice)
    print("Core model on the test set: " + _fmt(core))
    print("RMSE gate (<= %.0f): %s" % (RMSE_GATE, "passed" if core["meets_rmse_gate"] else "FAILED"))
    print(
        "Peak absolute error p50 / p90 / p95: %.1f / %.1f / %.1f"
        % (core["peak_abs_p50"], core["peak_abs_p90"], core["peak_abs_p95"])
    )
    print("Hours to ignore the point forecast: %d of %d." % (int(override.sum()), core["n"]))
    print(override_text)
    print("Decision log updated: %s" % DECISION_LOG)
    return 0 if core["meets_rmse_gate"] else 1


if __name__ == "__main__":
    sys.exit(main())
