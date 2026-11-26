import numpy as np
import pytest

from freight_rate import data
from freight_rate.evaluation import regression_metrics
from freight_rate.models import DEFAULT_LGBM_PARAMS, HybridModel, StructuralModel, flag_training_outliers


def _prepare(frame):
    return data.transform(frame, data.fit_prep(frame))


def test_far_training_labels_are_flagged(loads):
    loads.loc[:9, "posted_rate"] *= 4.0
    loads.loc[10:19, "posted_rate"] *= 0.25
    flags = flag_training_outliers(_prepare(loads))
    assert flags.iloc[:20].all()
    assert flags.iloc[20:].mean() < 0.01


def test_hybrid_recovers_a_known_rate_structure(loads):
    clean = _prepare(loads)
    train, test = clean.iloc[:2500], clean.iloc[2500:]
    params = {**DEFAULT_LGBM_PARAMS, "n_estimators": 200}
    model = HybridModel(use_quote_signal=False, params=params).fit(train)
    predicted = model.predict(test)
    assert np.all(predicted > 0)
    assert regression_metrics(test["posted_rate"], predicted)["MAPE_%"] < 3.0


def test_structural_model_finds_distance_elasticity(loads):
    model = StructuralModel(use_quote_signal=False).fit(_prepare(loads))
    assert abs(model.coefficients()["log_distance"] - 0.88) < 0.02


def test_huber_diagnostic_reports_scale_and_a_count(loads):
    model = StructuralModel(use_quote_signal=False).fit(_prepare(loads))
    report = model.huber_diagnostic()
    assert report["epsilon"] == 1.35
    assert report["scale"] > 0
    assert report["linear_region_threshold"] == pytest.approx(report["epsilon"] * report["scale"])
    assert 0 <= report["n_in_linear_region"] <= report["n_training_rows"]


def test_regression_metrics_match_a_hand_computed_case():
    metrics = regression_metrics(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert metrics["MAE"] == 15.0
    assert metrics["MAPE_%"] == 10.0
    assert metrics["MedAPE_%"] == 10.0
    assert metrics["WAPE_%"] == 10.0
    assert metrics["RMSE"] == np.sqrt((10.0**2 + 20.0**2) / 2)
    assert metrics["n"] == 2
