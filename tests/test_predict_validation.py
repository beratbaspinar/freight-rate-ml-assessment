"""Submission-id checks. These do not read the company files."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_rate import config, data
from freight_rate.pipeline import predict_validation


class _Rates:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value)


def _validation_frame(ids: list[str]) -> pd.DataFrame:
    n = len(ids)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(np.arange(n), unit="D")
    return pd.DataFrame(
        {
            "load_id": ids,
            "pickup": ["Alpha"] * n,
            "delivery": ["Bravo"] * n,
            "pickup_lat": 35.0,
            "pickup_lon": -90.0,
            "delivery_lat": 40.0,
            "delivery_lon": -80.0,
            "distance": 500.0,
            "equipment": "Dry Van",
            "weight": 20_000.0,
            "date": dates,
            "market_index": 1.0,
            "quote_signal": 2.0,
        }
    )


def _use(tmp_path, monkeypatch, frame: pd.DataFrame, template_ids: list[str] | None):
    monkeypatch.setattr(data, "load_validation", lambda: frame)
    monkeypatch.setattr(config, "PREDICTIONS_PATH", tmp_path / "validation_predictions.csv")
    if template_ids is None:
        monkeypatch.setattr(config, "TEMPLATE_PATH", tmp_path / "missing_template.csv")
        return
    path = tmp_path / "template.csv"
    pd.DataFrame({"load_id": template_ids, "predicted_rate": [np.nan] * len(template_ids)}).to_csv(path, index=False)
    monkeypatch.setattr(config, "TEMPLATE_PATH", path)


def test_missing_template_is_rejected(tmp_path, monkeypatch):
    frame = _validation_frame(["TE-000001", "TE-000002"])
    _use(tmp_path, monkeypatch, frame, None)
    with pytest.raises(FileNotFoundError, match="template"):
        predict_validation(_Rates(100.0), data.fit_prep(frame))
    assert not config.PREDICTIONS_PATH.exists()


def test_duplicate_load_ids_are_rejected(tmp_path, monkeypatch):
    frame = _validation_frame(["TE-000001", "TE-000002"])
    _use(tmp_path, monkeypatch, frame, ["TE-000001", "TE-000001"])
    with pytest.raises(ValueError, match="duplicate"):
        predict_validation(_Rates(100.0), data.fit_prep(frame))

    duplicated = frame.copy()
    duplicated.loc[duplicated.index[1], "load_id"] = "TE-000001"
    _use(tmp_path, monkeypatch, duplicated, ["TE-000001"])
    with pytest.raises(ValueError, match="duplicate"):
        predict_validation(_Rates(100.0), data.fit_prep(duplicated))
    assert not (tmp_path / "validation_predictions.csv").exists()


def test_non_finite_predictions_are_rejected(tmp_path, monkeypatch):
    frame = _validation_frame(["TE-000001", "TE-000002"])
    _use(tmp_path, monkeypatch, frame, ["TE-000002", "TE-000001"])
    with pytest.raises(ValueError, match="finite"):
        predict_validation(_Rates(np.inf), data.fit_prep(frame))
    assert not config.PREDICTIONS_PATH.exists()
