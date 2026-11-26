import numpy as np
import pandas as pd
import pytest

from freight_rate import data


def test_negative_weight_becomes_absolute_and_is_flagged(loads):
    loads.loc[0, "weight"] = -30_000
    clean = data.transform(loads, data.fit_prep(loads))
    assert clean.loc[0, "weight"] == 30_000
    assert clean.loc[0, "weight_was_negative"] == 1


def test_missing_weight_is_filled_with_equipment_median(loads):
    loads.loc[0, "weight"] = np.nan
    clean = data.transform(loads, data.fit_prep(loads))
    same_equipment = loads.loc[1:][loads.loc[1:, "equipment"] == loads.loc[0, "equipment"]]
    assert clean.loc[0, "weight"] == pytest.approx(same_equipment["weight"].abs().median())
    assert clean.loc[0, "weight_was_missing"] == 1


def test_missing_market_index_uses_same_day_mean(loads):
    day = loads.loc[0, "date"]
    loads.loc[0, "market_index"] = np.nan
    clean = data.transform(loads, data.fit_prep(loads))
    expected = loads.loc[loads["date"] == day, "market_index"].mean()
    assert clean.loc[0, "market_index"] == pytest.approx(expected)
    assert clean.loc[0, "market_index_was_missing"] == 1


def test_unseen_date_uses_the_training_market_level(loads):
    state = data.fit_prep(loads)
    future = loads.iloc[[0]].copy()
    future["date"] = pd.Timestamp("2030-01-01")
    future["market_index"] = np.nan
    out = data.transform(future, state)
    assert out.loc[future.index[0], "market_index"] == pytest.approx(state.market_index_fallback)


def test_city_table_rejects_conflicting_coordinates(loads):
    loads.loc[0, "pickup_lat"] += 1.0
    with pytest.raises(ValueError, match="more than one coordinate"):
        data.city_coordinates(loads)


def test_chart_frame_uses_the_scalar_market_level_it_is_given(loads):
    cities = data.city_coordinates(loads)
    chart = pd.DataFrame(
        {
            "pickup": ["Alpha"],
            "delivery": ["Bravo"],
            "distance": [500.0],
            "equipment": ["Dry Van"],
            "weight": [32_000.0],
            "date": ["2025-12-01"],
            "predicted_rate": [np.nan],
        }
    )
    rows = data.transform(data.chart_frame(chart, cities, 0.91, 2.0), data.fit_prep(loads))
    assert rows.loc[0, "pickup_lat"] == 35.0
    assert rows.loc[0, "market_index"] == pytest.approx(0.91)
    assert rows.loc[0, "quote_signal"] == pytest.approx(2.0)
