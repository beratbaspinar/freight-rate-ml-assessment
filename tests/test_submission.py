"""Checks on the generated submission files; skipped until `python -m freight_rate predict` has run."""

import pandas as pd
import pytest

from freight_rate import config

pytestmark = pytest.mark.skipif(
    not config.PREDICTIONS_PATH.exists(), reason="run `python -m freight_rate predict` first"
)


def test_validation_predictions_match_the_template():
    predictions = pd.read_csv(config.PREDICTIONS_PATH)
    template = pd.read_csv(config.TEMPLATE_PATH)
    assert list(predictions.columns) == ["load_id", "predicted_rate"]
    assert predictions["load_id"].tolist() == template["load_id"].tolist()
    assert predictions["predicted_rate"].notna().all()
    assert (predictions["predicted_rate"] > 0).all()


def test_december_file_keeps_its_shape_and_is_filled():
    december = pd.read_csv(config.DECEMBER_PATH)
    assert list(december.columns) == [
        "pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"
    ]
    assert len(december) == 31
    assert (december["predicted_rate"] > 0).all()
