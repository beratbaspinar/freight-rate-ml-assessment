"""Backtest, final training, and the two submission files."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config, data, evaluation, selection
from .evaluation import fit_training_window
from .models import comparison_models, locked_model


def run_selection() -> dict:
    choice = selection.run_selection(data.load_train())
    print(
        f"\nLocked: trend={choice['trend']}, quote_signal={choice['use_quote_signal']}, "
        f"leaves={choice['params']['num_leaves']}, trees={choice['params']['n_estimators']}"
    )
    print(f"Selection MAPE {choice['selection_MAPE_%']:.3f}%  (best in grid {choice['best_selection_MAPE_%']:.3f}%)")
    print(choice["rule"])
    return choice


def run_backtests() -> dict:
    choice = selection.load_choice()
    raw = data.load_train()
    results, details = evaluation.run_backtest(comparison_models(choice), raw)
    summary = evaluation.summarize(results)

    config.ARTIFACTS_DIR.mkdir(exist_ok=True)
    results.to_csv(config.ARTIFACTS_DIR / "backtest_results.csv", index=False)
    summary.to_csv(config.ARTIFACTS_DIR / "backtest_summary.csv")
    details.to_csv(config.ARTIFACTS_DIR / "backtest_predictions.csv.gz", index=False)
    return {"summary": summary, "results": results, "choice": choice}


def train_final_model():
    choice = selection.load_choice()
    raw = data.load_train()
    model, state, n_dropped = fit_training_window(raw, locked_model(choice))
    info = {
        "choice": choice,
        "training_rows_fit": int(len(raw) - n_dropped),
        "training_rows_not_fit": n_dropped,
        "recent_market_level": state.recent_market_level,
        "quote_signal_fallback": state.quote_signal_fallback,
        "structural_coefficients": model.structural_.coefficients().round(5).to_dict(),
        "huber": {k: round(v, 6) for k, v in model.structural_.huber_diagnostic().items()},
        "tree_feature_importance_gain": model.feature_importance().round(4).to_dict(),
        "residual_note": (
            "The tree is fit to in-sample structural residuals, not out-of-fold residuals."
        ),
    }
    config.ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "state": state}, config.ARTIFACTS_DIR / "model.joblib")
    with open(config.ARTIFACTS_DIR / "model_info.json", "w") as handle:
        json.dump(info, handle, indent=2)
    return model, state, info


def _require_matching_ids(validation: pd.DataFrame, template: pd.DataFrame) -> None:
    """Validation rows and the submission template must be the same set of loads."""
    if "load_id" not in validation.columns or "load_id" not in template.columns:
        raise ValueError("validation and template must both have a load_id column")
    if validation["load_id"].duplicated().any():
        raise ValueError("validation.csv contains duplicate load_ids")
    if template["load_id"].duplicated().any():
        raise ValueError("template contains duplicate load_ids")
    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("validation and template load_id sets do not match")
    if len(validation) != len(template):
        raise ValueError("validation and template row counts do not match")


def predict_validation(model, state) -> pd.DataFrame:
    template_path = config.TEMPLATE_PATH
    if not template_path.is_file():
        raise FileNotFoundError(f"prediction template not found: {template_path}")
    raw = data.load_validation()
    template = pd.read_csv(template_path)
    _require_matching_ids(raw, template)
    validation = data.transform(raw, state)
    predicted = np.asarray(model.predict(validation), dtype=float)
    if predicted.shape != (len(validation),) or not np.isfinite(predicted).all():
        raise ValueError("predictions must be finite for every validation row")
    by_id = pd.Series(predicted, index=validation["load_id"])
    template = template.copy()
    template["predicted_rate"] = by_id.reindex(template["load_id"]).round(2).to_numpy()
    if not np.isfinite(template["predicted_rate"].to_numpy()).all() or (template["predicted_rate"] <= 0).any():
        raise ValueError("predictions must be present and positive for every load")
    template.to_csv(config.PREDICTIONS_PATH, index=False)
    return template


def predict_december(model, state) -> pd.DataFrame:
    """Main chart: market level held at the last 28 training days. Date is the only input that changes."""
    train_raw = data.load_train()
    cities = data.city_coordinates(train_raw)
    chart = pd.read_csv(config.DECEMBER_PATH)
    rows = data.transform(
        data.chart_frame(chart, cities, state.recent_market_level, state.quote_signal_fallback),
        state,
    )
    filled = chart.copy()
    filled["predicted_rate"] = np.round(model.predict(rows), 2)
    filled.to_csv(config.DECEMBER_PATH, index=False)

    sensitivity = _december_using_validation_market(model, state, cities, chart)
    detail = filled.assign(
        market_index_held=state.recent_market_level,
        sensitivity_predicted_rate=sensitivity["predicted_rate"].to_numpy(),
        sensitivity_market_index=sensitivity["market_index"].to_numpy(),
    )
    detail.to_csv(config.ARTIFACTS_DIR / "december_detail.csv", index=False)
    return detail


def _december_using_validation_market(model, state, cities, chart) -> pd.DataFrame:
    """Not submitted. Shows the chart if each day's validation market_index were used."""
    validation = data.load_validation()
    daily = validation.groupby("date")["market_index"].mean()
    out = chart.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["market_index"] = out["date"].map(daily)
    if out["market_index"].isna().any():
        raise ValueError("validation.csv has no market_index for a December chart date")
    rows = data.transform(
        data.chart_frame(chart, cities, state.recent_market_level, state.quote_signal_fallback),
        state,
    )
    # Override the held level with that day's validation mean, then predict.
    rows["market_index"] = out["market_index"].to_numpy()
    rows["market_index_day"] = out["market_index"].to_numpy()
    out["predicted_rate"] = np.round(model.predict(rows), 2)
    return out
