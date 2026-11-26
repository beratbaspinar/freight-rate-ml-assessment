import pandas as pd
import pytest

from freight_rate import data, features


def test_quarter_end_ramp_only_rises_in_the_last_month_of_a_quarter():
    dates = pd.Series(pd.to_datetime(["2025-02-15", "2025-03-31", "2025-12-01", "2025-12-31", "2025-10-31"]))
    ramp = features.quarter_end_ramp(dates)
    assert ramp.tolist() == pytest.approx([0.0, 1.0, 1 / 31, 1.0, 0.0])


def test_quarters_since_origin_steps_at_quarter_start():
    dates = pd.Series(pd.to_datetime(["2025-01-01", "2025-03-31", "2025-04-01", "2025-12-31"]))
    assert features.quarters_since_origin(dates).tolist() == [0.0, 0.0, 1.0, 3.0]


def test_tree_features_carry_no_absolute_time(loads):
    clean = data.transform(loads, data.fit_prep(loads))
    columns = set(features.tree_features(clean).columns)
    assert not columns & {"month", "day_of_year", "trend", "date"}
    assert {"days_to_quarter_end", "month_in_quarter"} <= columns


def test_haversine_matches_known_distance():
    # New York (40.7128, -74.0060) to Los Angeles (34.0522, -118.2437) is ~2,445 miles.
    miles = features.haversine_miles(40.7128, -74.0060, 34.0522, -118.2437)
    assert miles == pytest.approx(2445, rel=0.01)
