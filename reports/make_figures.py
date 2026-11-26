"""Generate every figure used in the report from the data and the pipeline artifacts.

Run after `python -m freight_rate all`:  python reports/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freight_rate import config, data, features  # noqa: E402
from freight_rate.models import HybridModel, flag_training_outliers  # noqa: E402

INK = "#1F2D33"
TEAL = "#064A56"
ACCENT = "#D1495B"
MUTED = "#9DAFB3"
EQUIPMENT_COLORS = {"Dry Van": "#2E86AB", "Reefer": "#3BB273", "Flatbed": "#E8A33D"}
def locked_model_name() -> str:
    choice = json.loads(config.SELECTION_PATH.read_text())
    return HybridModel(
        trend=choice["trend"], use_quote_signal=choice["use_quote_signal"]
    ).name

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.grid": True,
        "grid.color": "#E3EAEC",
        "grid.linewidth": 0.7,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def save(fig: plt.Figure, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name)
    plt.close(fig)
    print(f"  wrote reports/figures/{name}")


def shade_quarter_end_months(axis, start="2025-01-01", end="2025-12-31") -> None:
    for month_start in pd.date_range(start, end, freq="MS"):
        if month_start.month % 3 == 0:
            axis.axvspan(month_start, month_start + pd.offsets.MonthEnd(1), color=ACCENT, alpha=0.07, lw=0)


def load_inputs():
    train_raw, validation_raw = data.load_train(), data.load_validation()
    state = data.fit_prep(train_raw)
    train = data.transform(train_raw, state)
    validation = data.transform(validation_raw, state)
    train["label_outlier"] = flag_training_outliers(train)
    return train_raw, train, validation


def expected_log_rate_without_time(train: pd.DataFrame) -> pd.Series:
    """Robust fit with no trend or calendar terms, used to expose the time structure."""
    clean = train[~train["label_outlier"]]
    center = clean["quote_signal"].median()
    X = features.structural_features(train, center).drop(columns=["trend", "quarter_end_ramp"])
    model = HuberRegressor(max_iter=5000).fit(X[~train["label_outlier"]], np.log(clean[config.TARGET]))
    return pd.Series(model.predict(X), index=train.index)


def fig_rate_structure(train: pd.DataFrame, expected: pd.Series) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1]}, layout="constrained"
    )
    sample = train.sample(9000, random_state=config.SEED)
    for equipment, color in EQUIPMENT_COLORS.items():
        part = sample[(sample["equipment"] == equipment) & ~sample["label_outlier"]]
        left.scatter(part["distance"], part[config.TARGET], s=4, alpha=0.35, color=color, label=equipment)
    bad = train[train["label_outlier"]]
    left.scatter(bad["distance"], bad[config.TARGET], s=10, marker="x", color=ACCENT, lw=0.8, label="Far from the fit")
    left.set(xscale="log", yscale="log", xlabel="Distance (miles, log)", ylabel="Posted rate ($, log)")
    left.set_title("Rate scales with distance, shifted by equipment")
    left.legend(frameon=False, markerscale=2.5, fontsize=8.5, loc="upper left")

    far = train["label_outlier"]
    ratio = np.exp(np.log(train[config.TARGET]) - expected)
    bins = np.logspace(np.log10(0.12), np.log10(7), 90)
    right.hist(ratio[~far], bins=bins, color=TEAL, alpha=0.85, label=f"Ordinary ({(~far).sum():,})")
    right.hist(ratio[far], bins=bins, color=ACCENT, alpha=0.9, label=f"Far from the fit ({far.sum():,})")
    right.set(xscale="log", yscale="log", xlabel="Actual / structural fit (log)", ylabel="Loads (log)")
    right.set_xticks([0.2, 0.5, 1, 2, 5], ["0.2x", "0.5x", "1x", "2x", "5x"])
    right.set_title("A separate cluster of labels, held out of the fit only")
    right.legend(frameon=False, fontsize=8.5)
    save(fig, "fig1_rate_structure_and_outliers.png")


def fig_data_quality(train_raw: pd.DataFrame, train: pd.DataFrame, validation: pd.DataFrame) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1, 1.1]}, layout="constrained"
    )
    weight = train_raw["weight"].dropna()
    left.hist(weight, bins=120, color=TEAL)
    left.hist(weight[weight < 0], bins=40, color=ACCENT, label=f"Negative ({(weight < 0).sum()} rows)")
    left.axvline(config.WEIGHT_CAP, color=INK, ls="--", lw=1, label="Cap at 47,500 lb (1,191 rows)")
    left.set(xlabel="Weight as delivered (lb)", ylabel="Loads")
    left.set_title("Weight as recorded, including negatives and a cap")
    left.legend(frameon=False, fontsize=8.5, loc="upper left")

    issues = pd.DataFrame(
        {
            "Training": [
                train["weight_was_negative"].sum(), train["weight_was_missing"].sum(),
                train["market_index_was_missing"].sum(), train["distance_at_floor"].sum(),
                train["label_outlier"].sum(),
            ],
            "Validation": [
                validation["weight_was_negative"].sum(), validation["weight_was_missing"].sum(),
                validation["market_index_was_missing"].sum(), validation["distance_at_floor"].sum(), 0,
            ],
        },
        index=["Negative weight", "Missing weight", "Missing market_index", "Distance at 70-mi floor", "Far label, held out of the fit"],
    )
    y = np.arange(len(issues))
    right.barh(y + 0.2, issues["Training"], height=0.38, color=TEAL, label="Training (48,000)")
    right.barh(y - 0.2, issues["Validation"], height=0.38, color=MUTED, label="Validation (12,000)")
    for i, (a, b) in enumerate(zip(issues["Training"], issues["Validation"])):
        right.text(a + 8, i + 0.2, f"{a}", va="center", fontsize=8.5)
        right.text(b + 8, i - 0.2, f"{b}" if i < 4 else "n/a", va="center", fontsize=8.5)
    right.set_yticks(y, issues.index)
    right.invert_yaxis()
    right.grid(axis="y", visible=False)
    right.set_xlabel("Rows affected")
    right.set_xlim(0, issues.to_numpy().max() * 1.15)
    right.set_title("Issues found and repaired")
    right.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "fig2_data_quality.png")


def fig_time_structure(train: pd.DataFrame, validation: pd.DataFrame, expected: pd.Series) -> None:
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(11.2, 5.6), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [1, 1.05]},
    )
    daily_train = train.groupby("date")["market_index_day"].first()
    daily_val = validation.groupby("date")["market_index_day"].first()
    top.plot(daily_train.index, daily_train, color=TEAL, lw=1.1, label="Training period")
    top.plot(daily_val.index, daily_val, color=ACCENT, lw=1.1, label="Validation period (Nov-Dec)")
    top.set_ylabel("Daily market_index")
    top.set_title("Daily market index")
    top.legend(frameon=False, fontsize=8.5, loc="upper right")

    clean = ~train["label_outlier"]
    residual = (np.log(train.loc[clean, config.TARGET]) - expected[clean]) * 100
    weekly = residual.groupby(train.loc[clean, "date"]).mean().resample("W").mean()
    bottom.plot(weekly.index, weekly, color=INK, lw=1.8, marker="o", ms=3)
    shade_quarter_end_months(bottom)
    bottom.axhline(0, color=MUTED, lw=0.8)
    bottom.set_ylabel("Residual with no time terms (%)")
    bottom.set_title("Residual after distance, equipment, weight and market")
    bottom.xaxis.set_major_locator(mdates.MonthLocator())
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    shade_quarter_end_months(top)
    save(fig, "fig3_time_structure.png")


def fig_geography(train: pd.DataFrame, expected: pd.Series) -> None:
    clean = ~train["label_outlier"]
    residual = (np.log(train.loc[clean, config.TARGET]) - expected[clean]) * 100
    frame = train.loc[clean].assign(residual=residual)
    effect = frame.groupby("pickup").agg(lat=("pickup_lat", "first"), lon=("pickup_lon", "first"), premium=("residual", "mean"))
    fig, axis = plt.subplots(figsize=(8.6, 4.3), layout="constrained")
    points = axis.scatter(effect["lon"], effect["lat"], c=effect["premium"], cmap="RdBu_r", vmin=-4, vmax=4, s=70, edgecolor=INK, lw=0.4)
    placed = []
    ranked = effect.reindex(effect["premium"].abs().sort_values(ascending=False).index)
    for city, row in ranked.iterrows():
        if any(abs(row["lon"] - lon) < 8 and abs(row["lat"] - lat) < 2.4 for lon, lat in placed):
            continue
        placed.append((row["lon"], row["lat"]))
        axis.annotate(city, (row["lon"], row["lat"]), fontsize=7.5, xytext=(5, 4), textcoords="offset points")
        if len(placed) == 5:
            break
    fig.colorbar(points, ax=axis, label="Average rate premium for loads picked up here (%)")
    axis.set(xlabel="Longitude (as given)", ylabel="Latitude (as given)")
    axis.set_title("Pickup residual by origin")
    save(fig, "fig4_geography.png")


def fig_backtest_design() -> None:
    folds = [
        ("Fold 1", "2025-01-01", "2025-05-01", "2025-07-01"),
        ("Fold 2", "2025-01-01", "2025-07-01", "2025-09-01"),
        ("Fold 3", "2025-01-01", "2025-09-01", "2025-11-01"),
        ("Final", "2025-01-01", "2025-11-01", "2026-01-01"),
    ]
    fig, axis = plt.subplots(figsize=(11.2, 2.4), layout="constrained")
    for i, (name, start, cut, end) in enumerate(folds):
        start, cut, end = map(pd.Timestamp, (start, cut, end))
        axis.barh(i, (cut - start).days, left=start, color=TEAL, height=0.55)
        test_color = ACCENT if name == "Final" else "#E8A33D"
        axis.barh(i, (end - cut).days, left=cut, color=test_color, height=0.55)
        label = {"Fold 1": "selection", "Fold 2": "selection", "Fold 3": "reported only", "Final": "predict Nov-Dec"}[name]
        axis.text(cut + pd.Timedelta(3, unit="D"), i, label, va="center", fontsize=8, color="white", fontweight="bold")
    axis.set_yticks(range(len(folds)), [f[0] for f in folds])
    axis.invert_yaxis()
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.grid(axis="y", visible=False)
    axis.set_title("Folds 1–2 select the model. Fold 3 is reported only.")
    save(fig, "fig5_backtest_design.png")


def fig_model_comparison() -> None:
    results = pd.read_csv(config.ARTIFACTS_DIR / "backtest_results.csv")
    pivot = results.pivot(index="model", columns="fold", values="MAPE_%")
    order = pivot.mean(axis=1).sort_values(ascending=False).index
    pivot = pivot.loc[order]
    fig, axis = plt.subplots(figsize=(11.2, 4.6))
    y = np.arange(len(pivot))
    means = pivot.mean(axis=1)
    chosen = locked_model_name()
    colors = [ACCENT if m == chosen else MUTED for m in pivot.index]
    axis.barh(y, means, color=colors, height=0.6)
    for j, (fold, marker) in enumerate(zip(pivot.columns, ["o", "s", "D"])):
        axis.scatter(pivot[fold], y, marker=marker, color=INK, s=18, zorder=3, label=fold.split(":")[0])
    for i, value in enumerate(means):
        axis.text(value + 0.05, i + 0.27, f"{value:.2f}%", fontsize=8.5)
    axis.set_yticks(y, pivot.index, fontsize=8.5)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("MAPE on every test row (%). Bar = mean of 3 folds")
    axis.set_title("All-rows MAPE")
    axis.legend(
        frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.62, -0.18)
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    save(fig, "fig6_model_comparison.png")


def fig_fold3_diagnostics() -> None:
    predictions = pd.read_csv(config.ARTIFACTS_DIR / "backtest_predictions.csv.gz", parse_dates=["date"])
    equipment = pd.read_csv(config.TRAIN_PATH, usecols=["load_id", "equipment"])
    fold3 = predictions[
        (predictions["model"] == locked_model_name()) & predictions["fold"].str.startswith("Fold 3")
    ].merge(equipment, on="load_id")
    ordinary = fold3[~fold3["tail"]]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.3]}, layout="constrained"
    )
    left.scatter(ordinary[config.TARGET], ordinary["predicted_rate"], s=3, alpha=0.25, color=TEAL, label="Ordinary")
    tail = fold3[fold3["tail"]]
    left.scatter(tail[config.TARGET], tail["predicted_rate"], s=12, marker="x", color=ACCENT, label="Far label")
    limit = [80, ordinary[config.TARGET].max() * 1.05]
    left.plot(limit, limit, color=INK, lw=1)
    left.set(xlabel="Actual rate ($)", ylabel="Predicted rate ($)", xscale="log", yscale="log", xlim=limit, ylim=limit)
    left.legend(frameon=False, markerscale=2, fontsize=8.5)
    left.set_title("All rows")

    ape = (ordinary["predicted_rate"] / ordinary[config.TARGET] - 1) * 100
    by_eq = [ape[ordinary["equipment"] == e] for e in EQUIPMENT_COLORS]
    parts = right.boxplot(by_eq, tick_labels=list(EQUIPMENT_COLORS), showfliers=False, patch_artist=True, widths=0.5)
    for patch, color in zip(parts["boxes"], EQUIPMENT_COLORS.values()):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    right.axhline(0, color=INK, lw=0.8)
    right.set_ylabel("Prediction error on ordinary labels (%)")
    right.set_title("By equipment")
    save(fig, "fig7_fold3_diagnostics.png")


def fig_december_explained() -> None:
    detail = pd.read_csv(config.ARTIFACTS_DIR / "december_detail.csv", parse_dates=["date"])
    fig, axis = plt.subplots(figsize=(11.5, 4.2))
    axis.plot(
        detail["date"], detail["predicted_rate"], color=TEAL, lw=2.4, marker="o", ms=3.5,
        label="Submitted: market level held at the last 28 training days",
    )
    axis.plot(
        detail["date"], detail["sensitivity_predicted_rate"], color=ACCENT, lw=1.4, ls="--",
        label="Not submitted: that day's market_index from validation.csv",
    )
    axis.set_ylabel("Predicted rate ($)")
    axis.legend(frameon=False, fontsize=8.5, loc="upper left")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axis.set_title("Submitted path and the validation-market sensitivity")
    save(fig, "fig8_december_explained.png")


def main() -> None:
    print("Generating report figures...")
    train_raw, train, validation = load_inputs()
    expected = expected_log_rate_without_time(train)
    fig_rate_structure(train, expected)
    fig_data_quality(train_raw, train, validation)
    fig_time_structure(train, validation, expected)
    fig_geography(train, expected)
    fig_backtest_design()
    fig_model_comparison()
    fig_fold3_diagnostics()
    fig_december_explained()


if __name__ == "__main__":
    main()
