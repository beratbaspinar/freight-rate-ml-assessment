"""Feature construction.

`structural_features` is a small set of log and calendar terms, including an
explicit time trend, so the linear stage can be evaluated past the last
training date.

`tree_features` has no absolute time column (no month, day of year, or days
since the origin). A tree can only split on values it has seen, so an absolute
time column would leave November and December in the October leaves. Calendar
position enters through fields that repeat, such as day of week and the
position inside a quarter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

EARTH_RADIUS_MILES = 3958.8


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(h))


def months_since_origin(dates: pd.Series) -> pd.Series:
    return (dates - pd.Timestamp(config.TREND_ORIGIN)).dt.days / config.DAYS_PER_MONTH


def quarters_since_origin(dates: pd.Series) -> pd.Series:
    origin = pd.Timestamp(config.TREND_ORIGIN)
    return ((dates.dt.year - origin.year) * 4 + (dates.dt.quarter - origin.quarter)).astype(float)


TREND_FUNCTIONS = {"linear": months_since_origin, "quarterly": quarters_since_origin}


def quarter_end_ramp(dates: pd.Series) -> pd.Series:
    """0 in the first two months of a quarter, rising linearly to 1 across the final month."""
    in_last_month = (dates.dt.month - 1) % 3 == 2
    return (in_last_month * dates.dt.day / dates.dt.days_in_month).astype(float)


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    quarter_end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    return pd.DataFrame(
        {
            "day_of_week": dates.dt.dayofweek,
            "day_of_month": dates.dt.day,
            "month_in_quarter": (dates.dt.month - 1) % 3,
            "days_to_quarter_end": (quarter_end - dates).dt.days,
            "quarter_end_ramp": quarter_end_ramp(dates),
        },
        index=dates.index,
    )


def structural_features(
    frame: pd.DataFrame,
    quote_signal_center: float,
    trend: str = "quarterly",
    use_quote_signal: bool = True,
) -> pd.DataFrame:
    columns = {
        "log_distance": np.log(frame["distance"]),
        "is_reefer": (frame["equipment"] == "Reefer").astype(float),
        "is_flatbed": (frame["equipment"] == "Flatbed").astype(float),
        "log_market_index_day": np.log(frame["market_index_day"]),
        "weight_10k": frame["weight"] / 10_000,
        "trend": TREND_FUNCTIONS[trend](frame["date"]),
        "quarter_end_ramp": quarter_end_ramp(frame["date"]),
    }
    if use_quote_signal:
        columns["quote_signal_sq"] = (frame["quote_signal"] - quote_signal_center) ** 2
    return pd.DataFrame(columns, index=frame.index)


EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}


def tree_features(frame: pd.DataFrame, use_quote_signal: bool = True) -> pd.DataFrame:
    great_circle = haversine_miles(
        frame["pickup_lat"], frame["pickup_lon"], frame["delivery_lat"], frame["delivery_lon"]
    )
    features = pd.DataFrame(
        {
            "distance": frame["distance"],
            "great_circle_miles": great_circle,
            "road_to_air_ratio": frame["distance"] / np.maximum(great_circle, 1.0),
            "distance_at_floor": frame["distance_at_floor"],
            # Coordinates rather than city names: 12% of validation loads touch a city that
            # never appears in training, and price differences follow geography.
            "pickup_lat": frame["pickup_lat"],
            "pickup_lon": frame["pickup_lon"],
            "delivery_lat": frame["delivery_lat"],
            "delivery_lon": frame["delivery_lon"],
            "delta_lat": frame["delivery_lat"] - frame["pickup_lat"],
            "delta_lon": frame["delivery_lon"] - frame["pickup_lon"],
            "equipment": frame["equipment"].map(EQUIPMENT_CODES).astype(int),
            "weight": frame["weight"],
            "weight_was_missing": frame["weight_was_missing"],
            "weight_at_cap": frame["weight_at_cap"],
            "market_index_day": frame["market_index_day"],
            "market_index_row": frame["market_index"],
        },
        index=frame.index,
    )
    if use_quote_signal:
        features["quote_signal"] = frame["quote_signal"]
    return features.join(calendar_features(frame["date"]))


TREE_CATEGORICAL = ["equipment"]
