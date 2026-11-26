"""The evaluation window cannot change a fit, and every test row is scored."""

import numpy as np
import pandas as pd

from freight_rate import data
from freight_rate.evaluation import SELECTION_FOLDS, Fold, evaluate_fold
from freight_rate.models import DEFAULT_LGBM_PARAMS, HybridModel


def _model():
    params = {**DEFAULT_LGBM_PARAMS, "n_estimators": 40, "num_leaves": 8}
    return HybridModel(trend="linear", use_quote_signal=False, params=params)


def _fold(loads: pd.DataFrame) -> Fold:
    cut = loads["date"].quantile(0.7)
    end = pd.Timestamp(loads["date"].max()) + pd.Timedelta(1, unit="D")
    return Fold("synthetic", pd.Timestamp(cut), pd.Timestamp(end), "selection")


def test_weight_imputation_is_fit_on_the_training_window_only(loads):
    cut = loads["date"].quantile(0.4)
    train = loads[loads["date"] < cut]
    test = loads[loads["date"] >= cut].copy()
    test["weight"] = 1.0
    test.loc[test.index[0], "weight"] = np.nan

    state = data.fit_prep(train)
    imputed = data.transform(test, state).loc[test.index[0], "weight"]
    equipment = test.loc[test.index[0], "equipment"]
    expected = train.loc[train["equipment"] == equipment, "weight"].abs().median()
    assert imputed == expected
    assert imputed > 1000

    # Most rows are now weight 1, so a statistic fit on the combined frame moves.
    leaked = data.fit_prep(pd.concat([train, test]))
    assert state.weight_median > 1000
    assert leaked.weight_median == 1.0


def test_changing_test_labels_does_not_change_predictions(loads):
    fold = _fold(loads)
    first = evaluate_fold(_model(), fold, loads, diagnostic=False)[1]

    corrupted = loads.copy()
    corrupted.loc[corrupted["date"] >= fold.train_end, "posted_rate"] = 1.0
    second = evaluate_fold(_model(), fold, corrupted, diagnostic=False)[1]

    assert np.allclose(first["predicted_rate"], second["predicted_rate"])


def test_every_test_row_is_scored_even_when_labels_are_extreme(loads):
    fold = _fold(loads)
    corrupted = loads.copy()
    test_rows = corrupted["date"] >= fold.train_end
    corrupted.loc[test_rows, "posted_rate"] *= 30
    _row, detail = evaluate_fold(_model(), fold, corrupted, diagnostic=False)
    assert len(detail) == int(test_rows.sum())
    assert detail["predicted_rate"].notna().all()


def test_predictions_can_be_made_without_a_target_column(loads):
    state = data.fit_prep(loads)
    train = data.transform(loads, state)
    model = _model().fit(train)
    features_only = data.transform(loads.drop(columns=["posted_rate"]), state)
    predicted = model.predict(features_only)
    assert len(predicted) == len(loads)
    assert np.all(predicted > 0)


def test_selection_folds_end_before_september():
    assert len(SELECTION_FOLDS) == 2
    assert all(fold.test_end <= pd.Timestamp("2025-09-01") for fold in SELECTION_FOLDS)
