"""Forward backtests. Every test row is scored. Nothing here is fit on test labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, data
from .models import HybridModel, RateModel, StructuralModel, flag_training_outliers


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    ape = np.abs(error) / actual
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE_%": float(100 * np.mean(ape)),
        "MedAPE_%": float(100 * np.median(ape)),
        "WAPE_%": float(100 * np.sum(np.abs(error)) / np.sum(np.abs(actual))),
        "within_5%": float(100 * np.mean(ape <= 0.05)),
        "n": int(len(actual)),
    }


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: pd.Timestamp  # exclusive
    test_end: pd.Timestamp  # exclusive
    role: str

    def split(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        train = frame[frame["date"] < self.train_end]
        test = frame[(frame["date"] >= self.train_end) & (frame["date"] < self.test_end)]
        return train, test


# Folds 1 and 2 are the selection window. Fold 3 is reported and is not an
# input to model choice. It is also not a pristine holdout: the candidate
# time terms were drawn from plots of the whole January-October file.
FORWARD_FOLDS = (
    Fold("Fold 1: train Jan-Apr, test May-Jun", pd.Timestamp("2025-05-01"), pd.Timestamp("2025-07-01"), "selection"),
    Fold("Fold 2: train Jan-Jun, test Jul-Aug", pd.Timestamp("2025-07-01"), pd.Timestamp("2025-09-01"), "selection"),
    Fold("Fold 3: train Jan-Aug, test Sep-Oct", pd.Timestamp("2025-09-01"), pd.Timestamp("2025-11-01"), "report_only"),
)
SELECTION_FOLDS = tuple(fold for fold in FORWARD_FOLDS if fold.role == "selection")


def _prepare_fold(raw: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    train_raw, test_raw = fold.split(raw)
    state = data.fit_prep(train_raw)
    train = data.transform(train_raw, state)
    test = data.transform(test_raw, state)
    # One screen for every candidate, fit on this window only. The quote_signal
    # flag of the candidate does not change which training rows are kept.
    dropped = flag_training_outliers(train, use_quote_signal=False)
    return train.loc[~dropped], test, dropped


def _tail_mask(train: pd.DataFrame, test: pd.DataFrame, use_quote_signal: bool) -> pd.Series:
    """Post-hoc slice for the diagnostic columns. Not used to choose a model.

    The structural model is fit on the training window. A test row is in the
    tail when its own label is far from that model's prediction. Building the
    slice looks at test labels; the primary metrics do not use the slice.
    """
    model = StructuralModel(use_quote_signal=use_quote_signal).fit(train)
    log_ratio = np.log(test[config.TARGET].to_numpy()) - model.predict_log(test)
    return pd.Series(np.abs(log_ratio) > config.LABEL_GAP_LOG_THRESHOLD, index=test.index)


def evaluate_fold(
    model: RateModel, fold: Fold, raw: pd.DataFrame, diagnostic: bool = True
) -> tuple[dict, pd.DataFrame]:
    train, test, _dropped = _prepare_fold(raw, fold)
    model.fit(train)
    predicted = model.predict(test)
    if len(predicted) != len(test):
        raise RuntimeError("prediction count does not match the test window")

    primary = regression_metrics(test[config.TARGET], predicted)
    row = {"model": model.name, "fold": fold.name, "role": fold.role}
    row.update(primary)
    if diagnostic:
        tail = _tail_mask(train, test, use_quote_signal=False)
        held = regression_metrics(test.loc[~tail, config.TARGET], predicted[~tail.to_numpy()])
        row["diag_n"] = held["n"]
        row["diag_MAPE_%"] = held["MAPE_%"]
        row["diag_MAE"] = held["MAE"]
        row["diag_RMSE"] = held["RMSE"]
        row["diag_MedAPE_%"] = held["MedAPE_%"]
        row["diag_WAPE_%"] = held["WAPE_%"]
        row["diag_within_5%"] = held["within_5%"]
    else:
        tail = pd.Series(False, index=test.index)
    detail = test[["load_id", "date", config.TARGET]].copy()
    detail["predicted_rate"] = predicted
    detail["tail"] = tail.to_numpy()
    detail["model"] = model.name
    detail["fold"] = fold.name
    return row, detail


def run_backtest(
    models: list[RateModel], raw: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, details = [], []
    for model in models:
        for fold in FORWARD_FOLDS:
            row, detail = evaluate_fold(model, fold, raw)
            rows.append(row)
            details.append(detail)
    return pd.DataFrame(rows), pd.concat(details, ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    metrics = ["MAE", "RMSE", "MAPE_%", "MedAPE_%", "WAPE_%", "within_5%", "diag_MAPE_%"]
    return results.groupby("model", sort=False)[metrics].mean().sort_values("MAPE_%")


def fit_training_window(raw: pd.DataFrame, model: HybridModel) -> tuple[HybridModel, data.PrepState, int]:
    """Final fit. Statistics and the label screen use the labelled file only."""
    state = data.fit_prep(raw)
    train = data.transform(raw, state)
    dropped = flag_training_outliers(train, use_quote_signal=False)
    model.fit(train.loc[~dropped])
    return model, state, int(dropped.sum())
