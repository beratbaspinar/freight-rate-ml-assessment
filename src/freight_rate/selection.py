"""Lock the hybrid configuration on the selection folds.

The search scores May-June and July-August only, on every test row. September-
October is not read. Among configurations within 0.15 MAPE points of the best,
the simpler one is kept: quote_signal off, then a linear trend, then a smaller
tree.
"""

from __future__ import annotations

import json

import pandas as pd

from . import config
from .evaluation import SELECTION_FOLDS, evaluate_fold
from .models import DEFAULT_LGBM_PARAMS, HybridModel

# Fixed before looking at the refit. Do not widen this after seeing the table.
SIMPLICITY_MARGIN = 0.15

GRID = tuple(
    {"num_leaves": leaves, "n_estimators": trees}
    for leaves in (15, 31)
    for trees in (400, 800)
)


def _mean_mape(raw: pd.DataFrame, model: HybridModel) -> float:
    scores = [
        evaluate_fold(model, fold, raw, diagnostic=False)[0]["MAPE_%"] for fold in SELECTION_FOLDS
    ]
    return float(sum(scores) / len(scores))


def search(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for trend in ("linear", "quarterly"):
        for use_quote in (False, True):
            for grid in GRID:
                params = {**DEFAULT_LGBM_PARAMS, **grid}
                model = HybridModel(trend=trend, use_quote_signal=use_quote, params=params)
                mape = _mean_mape(raw, model)
                rows.append(
                    {
                        "trend": trend,
                        "use_quote_signal": use_quote,
                        "num_leaves": grid["num_leaves"],
                        "n_estimators": grid["n_estimators"],
                        "selection_MAPE_%": mape,
                    }
                )
                print(
                    f"  {trend:10} quote={str(use_quote):5} "
                    f"leaves={grid['num_leaves']:2} trees={grid['n_estimators']:4}  "
                    f"selection MAPE {mape:.3f}%"
                )
    return pd.DataFrame(rows)


def lock_choice(table: pd.DataFrame) -> dict:
    best = float(table["selection_MAPE_%"].min())
    band = table[table["selection_MAPE_%"] <= best + SIMPLICITY_MARGIN].copy()
    band["_quote"] = band["use_quote_signal"].astype(int)
    band["_trend"] = band["trend"].map({"linear": 0, "quarterly": 1})
    chosen = band.sort_values(
        ["_quote", "_trend", "num_leaves", "n_estimators", "selection_MAPE_%"]
    ).iloc[0]
    return {
        "trend": str(chosen["trend"]),
        "use_quote_signal": bool(chosen["use_quote_signal"]),
        "params": {
            "num_leaves": int(chosen["num_leaves"]),
            "n_estimators": int(chosen["n_estimators"]),
        },
        "selection_MAPE_%": float(chosen["selection_MAPE_%"]),
        "best_selection_MAPE_%": best,
        "simplicity_margin": SIMPLICITY_MARGIN,
        "selection_folds": [fold.name for fold in SELECTION_FOLDS],
        "rule": (
            "Lowest mean all-rows MAPE on the selection folds. "
            f"Within {SIMPLICITY_MARGIN} points of that best score, prefer "
            "quote_signal off, then a linear trend, then fewer leaves, then fewer trees."
        ),
    }


def run_selection(raw: pd.DataFrame) -> dict:
    config.ARTIFACTS_DIR.mkdir(exist_ok=True)
    table = search(raw)
    table.to_csv(config.ARTIFACTS_DIR / "model_selection.csv", index=False)
    choice = lock_choice(table)
    with open(config.SELECTION_PATH, "w") as handle:
        json.dump(choice, handle, indent=2)
    return choice


def load_choice() -> dict:
    if not config.SELECTION_PATH.is_file():
        raise FileNotFoundError(
            "No locked configuration. Run `python -m freight_rate select` first."
        )
    with open(config.SELECTION_PATH) as handle:
        return json.load(handle)
