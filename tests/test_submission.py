"""Check tracked predictions and optional comparisons with the supplied files."""

import numpy as np
import pandas as pd
import pytest

from freight_rate import config


@pytest.mark.skipif(not config.PREDICTIONS_PATH.is_file(), reason="generate the submission CSV first")
def test_validation_predictions_have_expected_format():
    predictions = pd.read_csv(config.PREDICTIONS_PATH)
    assert list(predictions.columns) == ["load_id", "predicted_rate"]
    assert len(predictions) == 12_000
    assert predictions["load_id"].notna().all()
    assert predictions["load_id"].is_unique
    assert np.isfinite(predictions["predicted_rate"]).all()
    assert (predictions["predicted_rate"] > 0).all()


@pytest.mark.skipif(
    not all(path.is_file() for path in (config.PREDICTIONS_PATH, config.TEMPLATE_PATH)),
    reason="requires the generated submission and the company template",
)
def test_validation_predictions_match_the_template():
    predictions = pd.read_csv(config.PREDICTIONS_PATH)
    template = pd.read_csv(config.TEMPLATE_PATH)
    assert predictions["load_id"].tolist() == template["load_id"].tolist()


@pytest.mark.skipif(not config.DECEMBER_PATH.is_file(), reason="requires the company December file")
def test_december_file_keeps_its_shape_and_is_filled():
    december = pd.read_csv(config.DECEMBER_PATH)
    assert list(december.columns) == [
        "pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"
    ]
    expected_days = pd.date_range("2025-12-01", "2025-12-31").strftime("%Y-%m-%d").tolist()
    assert sorted(december["date"]) == expected_days
    assert np.isfinite(december["predicted_rate"]).all()
    assert (december["predicted_rate"] > 0).all()
