"""Re-run the fixed challenger comparison locally with aggregate-only outputs."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from freight_rate import config, data, evaluation, selection
from freight_rate.features import TREE_CATEGORICAL, structural_features, tree_features
from freight_rate.models import flag_training_outliers, locked_model

REFERENCE = "locked_hybrid"
MODELS = (
    REFERENCE, "joint_smooth_huber", "forward_residual_tree", "all_labels_l1_tree",
    "row_market_hybrid", "oof_mape_scale", "oof_rmse_scale",
)
COORDINATES = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")


@dataclass
class TrainingWindow:
    frame: pd.DataFrame
    state: data.PrepState
    tail: pd.Series

    @classmethod
    def from_raw(cls, raw):
        state = data.fit_prep(raw)
        frame = data.transform(raw, state)
        return cls(frame, state, flag_training_outliers(frame))

    @property
    def ordinary(self):
        return self.frame.loc[~self.tail]

    def transform(self, raw):
        return data.transform(raw.drop(columns=config.TARGET, errors="ignore"), self.state)


class SmoothHuber:
    """Joint log-rate regression with smooth additive endpoint surfaces."""

    def __init__(self, frame):
        self.location = StandardScaler().fit(frame[list(COORDINATES)])
        grid = np.linspace(-1.8, 1.8, 4)
        self.centers = np.array([(latitude, longitude) for latitude in grid for longitude in grid])
        self.splines = SplineTransformer(
            n_knots=5, degree=2, include_bias=False, extrapolation="linear"
        ).fit(self._continuous(frame))
        self.model = make_pipeline(
            StandardScaler(), HuberRegressor(epsilon=1.35, alpha=0.1, max_iter=5000)
        ).fit(self._design(frame), np.log(frame[config.TARGET]))

    @staticmethod
    def _continuous(frame):
        return np.column_stack((
            np.log(frame["distance"]), frame["weight"] / 10000, np.log(frame["market_index_day"]),
        ))

    def _design(self, frame):
        coordinates = self.location.transform(frame[list(COORDINATES)])
        surfaces = []
        for start in (0, 2):
            offsets = coordinates[:, None, start:start + 2] - self.centers
            surfaces.append(np.exp(-0.5 * np.square(offsets).sum(axis=2)))
        phase = frame["date"].dt.dayofweek.to_numpy() * (2 * np.pi / 7)
        structural = structural_features(frame, 0, use_quote_signal=False)
        flags = frame[["weight_was_missing", "distance_at_floor"]]
        # The spline basis spans affine functions. Avoid duplicating those columns.
        structural = structural.drop(columns=["log_distance", "weight_10k", "log_market_index_day"])
        return np.column_stack((
            structural, self.splines.transform(self._continuous(frame)),
            coordinates, *surfaces, np.sin(phase), np.cos(phase), flags,
        ))

    def predict(self, frame):
        return np.exp(self.model.predict(self._design(frame)))


def use_row_market(frame, state):
    values = frame["market_index"].where(
        ~frame["market_index_was_missing"].astype(bool), state.market_index_fallback
    )
    return frame.assign(market_index=values, market_index_day=values)


def tree_design(frame):
    return tree_features(frame, use_quote_signal=False)


def train_residual(frame, residual, params, objective):
    model = lgb.LGBMRegressor(**{**params, "objective": objective})
    return model.fit(tree_design(frame), residual, categorical_feature=TREE_CATEGORICAL)


def forward_predictions(raw, choice):
    """Inner monthly predictions are available only after a two-month warm-up."""
    months = raw["date"].dt.to_period("M")
    pieces, log_structural, predictions, actuals = [], [], [], []
    for month in sorted(months.unique())[2:]:
        window = TrainingWindow.from_raw(raw.loc[months < month])
        held = raw.loc[months == month]
        model = locked_model(choice).fit(window.ordinary)
        x = window.transform(held)
        structural = model.structural_.predict_log(x)
        actual = held[config.TARGET].to_numpy()
        residual = np.log(actual) - structural
        ordinary = np.abs(residual) <= config.LABEL_GAP_LOG_THRESHOLD
        pieces.append(x.iloc[ordinary])
        log_structural.append(residual[ordinary])
        predictions.append(model.predict(x))
        actuals.append(actual)
    return (
        pd.concat(pieces), np.concatenate(log_structural),
        np.concatenate(predictions), np.concatenate(actuals),
    )


def calibration_scales(predicted, actual):
    ratio = actual / predicted
    weights = predicted / actual
    order = np.argsort(ratio)
    cumsum = weights[order].cumsum()
    median = ratio[order[np.searchsorted(cumsum, cumsum[-1] / 2)]]
    return float(median), float(np.dot(actual, predicted) / np.dot(predicted, predicted))


def fit_candidates(raw_train, choice):
    window = TrainingWindow.from_raw(raw_train)
    reference = locked_model(choice).fit(window.ordinary)
    smooth = SmoothHuber(window.ordinary)
    inner_frame, inner_residual, inner_pred, inner_actual = forward_predictions(raw_train, choice)
    forward = train_residual(inner_frame, inner_residual, reference.params, "regression")
    structural = reference.structural_
    residual = np.log(window.frame[config.TARGET]) - structural.predict_log(window.frame)
    l1 = train_residual(window.frame, residual, reference.params, "regression_l1")
    row_train = use_row_market(window.frame, window.state)
    row_reference = locked_model(choice).fit(row_train.loc[~flag_training_outliers(row_train)])
    mape_scale, rmse_scale = calibration_scales(inner_pred, inner_actual)

    def predict(held):
        log_structural = structural.predict_log(held)
        design = tree_design(held)
        base = reference.predict(held)
        return {
            REFERENCE: base,
            "joint_smooth_huber": smooth.predict(held),
            "forward_residual_tree": np.exp(log_structural + forward.predict(design)),
            "all_labels_l1_tree": np.exp(log_structural + l1.predict(design)),
            "row_market_hybrid": row_reference.predict(use_row_market(held, window.state)),
            "oof_mape_scale": mape_scale * base,
            "oof_rmse_scale": rmse_scale * base,
        }

    return window, reference, predict, (mape_scale, rmse_scale, len(inner_frame))


def score_run(train, test, choice, name, rows, stress=False):
    window, reference, predict, calibration = fit_candidates(train, choice)
    held = window.transform(test)
    actual = test[config.TARGET].to_numpy()
    prediction = predict(held)
    for model, values in prediction.items():
        if values.shape != actual.shape or not np.isfinite(values).all() or (values <= 0).any():
            raise RuntimeError(f"Invalid predictions for {model} in {name}")
        rows.append({"split": name, "model": model, **evaluation.regression_metrics(actual, values)})
    if stress:
        return
    fixed = held.assign(
        market_index=window.state.recent_market_level,
        market_index_day=window.state.recent_market_level,
    )
    # The no-index sensitivity models replacing the complete future market
    # series with the fixed level. For row-only, the constant is an observation.
    fixed["market_index_was_missing"] = 0
    fixed_metrics = {
        model: evaluation.regression_metrics(actual, values)
        for model, values in predict(fixed).items()
    }
    ratios = np.log(actual) - reference.structural_.predict_log(held)
    tail = np.abs(ratios) > config.LABEL_GAP_LOG_THRESHOLD
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    classifier.fit(tree_design(window.frame), window.tail)
    probability = classifier.predict_proba(tree_design(held))[:, 1]
    errors = (prediction[REFERENCE] - actual) ** 2
    diagnostics = {
        "split": name, "tail_n": int(tail.sum()), "tail_prevalence": float(tail.mean()),
        "tail_above": int((ratios > config.LABEL_GAP_LOG_THRESHOLD).sum()),
        "tail_below": int((ratios < -config.LABEL_GAP_LOG_THRESHOLD).sum()),
        "tail_ratio_quantiles": np.quantile(np.exp(ratios[tail]), [0.1, 0.5, 0.9]).tolist(),
        "tail_squared_error_share": float(errors[tail].sum() / errors.sum()),
        "tail_average_precision": float(average_precision_score(tail, probability)),
        "tail_roc_auc": float(roc_auc_score(tail, probability)),
        "mape_scale": calibration[0], "rmse_scale": calibration[1],
        "inner_ordinary_rows": calibration[2],
        "structural_coefficients": reference.structural_.coefficients().to_dict(),
        "fixed_market_metrics": fixed_metrics,
    }
    return actual, prediction, test["date"], diagnostics


def bootstrap_difference(folds, candidate):
    """Paired circular blocks of calendar days within each outer fold."""
    rng = np.random.default_rng(42)
    sampling_errors = []
    for actual, preds, dates, _ in folds:
        row_delta = 100 * (np.abs(preds[candidate] - actual) - np.abs(preds[REFERENCE] - actual)) / actual
        by_day = pd.DataFrame({"date": dates.to_numpy(), "delta": row_delta}).groupby("date").delta
        sums, counts = by_day.sum().to_numpy(), by_day.size().to_numpy()
        days = len(sums)
        starts = rng.integers(days, size=(2000, (days + 6) // 7, 1))
        indices = ((starts + np.arange(7)) % days).reshape(2000, -1)[:, :days]
        sampling_errors.append(sums[indices].sum(axis=1) / counts[indices].sum(axis=1))
    return np.percentile(np.mean(sampling_errors, axis=0), [2.5, 97.5]).tolist()


def compare(folds, fold_table, cold_table):
    means = fold_table.groupby("model")[["MAPE_%", "WAPE_%", "RMSE"]].mean()
    cold_means = cold_table.groupby("model")["MAPE_%"].mean()
    baseline_by_fold = fold_table.loc[fold_table.model == REFERENCE, "MAPE_%"].to_numpy()
    actual = np.concatenate([fold[0] for fold in folds])
    rows = []
    for model in MODELS:
        pred = np.concatenate([fold[1][model] for fold in folds])
        pooled = evaluation.regression_metrics(actual, pred)
        delta = means.loc[model] - means.loc[REFERENCE]
        cold_delta = cold_means.loc[model] - cold_means.loc[REFERENCE]
        worst_fold_delta = (fold_table.loc[fold_table.model == model, "MAPE_%"].to_numpy() - baseline_by_fold).max()
        lo, hi = bootstrap_difference(folds, model)
        qualifies = (
            delta["MAPE_%"] <= -0.15 and hi < 0 and worst_fold_delta <= 0.10
            and delta["WAPE_%"] <= 0.10 and delta["RMSE"] <= 0.01 * means.loc[REFERENCE, "RMSE"]
            and cold_delta <= 0.20
        )
        rows.append({
            "model": model, "mean_MAPE_%": means.loc[model, "MAPE_%"],
            "delta_MAPE_pp": delta["MAPE_%"], "ci_low_pp": lo, "ci_high_pp": hi,
            "worst_fold_delta_pp": worst_fold_delta, "cold_delta_pp": cold_delta,
            "mean_WAPE_%": means.loc[model, "WAPE_%"], "mean_RMSE": means.loc[model, "RMSE"],
            "qualifies": bool(qualifies), **{f"pooled_{k}": v for k, v in pooled.items()},
        })
    return pd.DataFrame(rows).sort_values("mean_MAPE_%")


def describe(raw):
    lane = raw.groupby(["pickup", "delivery"])["distance"]
    observed = raw.dropna(subset=["market_index"])
    within_market = observed["market_index"] - observed.groupby("date")["market_index"].transform("mean")
    return {
        "labeled_rows": len(raw), "directed_lanes": lane.ngroups,
        "lanes_with_at_least_two_rows": int(lane.size().ge(2).sum()),
        "multirow_lanes_with_constant_distance": int((lane.size().ge(2) & lane.nunique().eq(1)).sum()),
        "market_within_day_sd": float(within_market.std()),
        "market_daily_mean_sd": float(observed.groupby("date")["market_index"].mean().std()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("research/results"))
    args = parser.parse_args()
    started = monotonic()
    raw = data.load_train()
    choice = selection.load_choice()
    expected_choice = ("quarterly", False, {"num_leaves": 15, "n_estimators": 400})
    if (choice["trend"], choice["use_quote_signal"], choice["params"]) != expected_choice:
        raise ValueError("The comparison requires the protocol's locked baseline configuration")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, cold, folds = [], [], []
    for fold in evaluation.FORWARD_FOLDS:
        train, test = fold.split(raw)
        print(fold.name, flush=True)
        folds.append(score_run(train, test, choice, fold.name, rows))
    cities = sorted(set(train["pickup"]) | set(train["delivery"]))
    for seed in (42, 43, 44):
        held_cities = np.random.default_rng(seed).choice(cities, size=8, replace=False)
        train_touches = train["pickup"].isin(held_cities) | train["delivery"].isin(held_cities)
        test_touches = test["pickup"].isin(held_cities) | test["delivery"].isin(held_cities)
        print(f"Cold cities seed {seed} ({test_touches.sum()} loads)", flush=True)
        score_run(train.loc[~train_touches], test.loc[test_touches], choice, str(seed), cold, stress=True)
    fold_table, cold_table = pd.DataFrame(rows), pd.DataFrame(cold)
    fold_table.to_csv(args.output / "folds.csv", index=False)
    cold_table.to_csv(args.output / "cold_cities.csv", index=False)
    summary = compare(folds, fold_table, cold_table)
    summary.to_csv(args.output / "summary.csv", index=False)
    provenance = {
        "protocol_sha256": sha256(Path(__file__).with_name("protocol.md").read_bytes()).hexdigest(),
        "train_sha256": sha256(config.TRAIN_PATH.read_bytes()).hexdigest(),
        "library_versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")},
        "python": platform.python_version(), "machine": platform.machine(),
        "runtime_seconds": round(monotonic() - started),
        "descriptive": describe(raw), "fold_diagnostics": [fold[3] for fold in folds],
    }
    (args.output / "diagnostics.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary[["model", "mean_MAPE_%", "delta_MAPE_pp", "cold_delta_pp", "qualifies"]].to_string(index=False))


if __name__ == "__main__":
    main()
