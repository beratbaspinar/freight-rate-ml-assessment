"""Recreate baseline audit tables and summarize exploratory price mechanisms."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare import TrainingWindow
from freight_rate import config, data, evaluation, selection
from freight_rate.features import haversine_miles, structural_features
from freight_rate.models import locked_model, StructuralModel


def temporal_pattern(frame):
    """Descriptive fit to all labeled months, with no date or period features."""
    x = structural_features(frame, 0, use_quote_signal=False).drop(
        columns=["trend", "quarter_end_ramp"]
    )
    for name in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        x[name] = frame[name]
    actual = np.log(frame[config.TARGET])
    fit = make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000)).fit(x, actual)
    daily = (actual - fit.predict(x)).groupby(frame["date"]).median()
    monthly = {}
    for period, values in daily.groupby(daily.index.to_period("M")):
        monthly[str(period)] = float(100 * np.expm1(values.tail(7).mean() - values.head(7).mean()))
    return monthly


def inner_bias(raw):
    months = raw["date"].dt.to_period("M")
    result = {}
    for month in sorted(months.unique())[2:]:
        window = TrainingWindow.from_raw(raw.loc[months < month])
        held = raw.loc[months == month]
        model = StructuralModel().fit(window.ordinary)
        residual = np.log(held[config.TARGET]) - model.predict_log(window.transform(held))
        result[str(month)] = float(100 * np.expm1(residual.median()))
    return result


def baseline_audit(raw, choice):
    filtered, unfiltered, city_rows = [], [], []
    for fold in evaluation.FORWARD_FOLDS:
        train, test = fold.split(raw)
        window = TrainingWindow.from_raw(train)
        held = window.transform(test)
        actual = test[config.TARGET].to_numpy()
        reference = locked_model(choice).fit(window.ordinary).predict(held)
        all_labels = locked_model(choice).fit(window.frame).predict(held)
        filtered.append({
            **evaluation.regression_metrics(actual, reference),
            "fold": fold.name, "scenario": "train_without_far_labels",
        })
        unfiltered.append({
            **evaluation.regression_metrics(actual, all_labels),
            "fold": fold.name, "scenario": "train_with_far_labels",
            "n_far_training_labels": int(window.tail.sum()), "n_train": len(train),
        })
        known = set(train["pickup"]) | set(train["delivery"])
        seen = (test["pickup"].isin(known) & test["delivery"].isin(known)).to_numpy()
        for label, mask in (("seen", seen), ("unseen", ~seen)):
            metrics = evaluation.regression_metrics(actual[mask], reference[mask]) if mask.any() else {"n": 0}
            city_rows.append({**metrics, "fold": fold.name, "slice": label})
    return pd.DataFrame(filtered + unfiltered), pd.DataFrame(city_rows)


def main():
    output = Path("research/results")
    output.mkdir(parents=True, exist_ok=True)
    raw = data.load_train()
    screen, cities = baseline_audit(raw, selection.load_choice())
    screen.to_csv(output / "training_label_screen.csv", index=False)
    cities.to_csv(output / "city_slice_metrics.csv", index=False)
    window = TrainingWindow.from_raw(raw)
    frame = window.ordinary
    air = haversine_miles(frame.pickup_lat, frame.pickup_lon, frame.delivery_lat, frame.delivery_lon)
    valid = (air > 0) & (frame["distance"] > config.DISTANCE_FLOOR)
    model = StructuralModel().fit(frame)
    ratio = np.exp(np.log(window.frame[config.TARGET]) - model.predict_log(window.frame))
    mechanism = {
        "scope": "Exploratory and descriptive. The whole development file was previously inspected.",
        "within_month_price_change_last_7_vs_first_7_pct": temporal_pattern(frame),
        "forward_structural_median_actual_over_prediction_pct": inner_bias(raw),
        "log_air_vs_log_road_r2_floor_and_zero_excluded": float(
            np.corrcoef(np.log(air[valid]), np.log(frame.loc[valid, "distance"]))[0, 1] ** 2
        ),
        "low_tail_median_multiple": float(ratio[window.tail & ratio.lt(1)].median()),
        "high_tail_median_multiple": float(ratio[window.tail & ratio.gt(1)].median()),
    }
    (output / "mechanism.json").write_text(json.dumps(mechanism, indent=2) + "\n")
    print(json.dumps(mechanism, indent=2))


if __name__ == "__main__":
    main()
