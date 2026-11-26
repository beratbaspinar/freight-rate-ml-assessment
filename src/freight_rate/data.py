"""Load files and prepare features without learning from the rows being scored.

`fit_prep` is the only place statistics are estimated. Fit it on the training
window of a fold, or on the full labelled file for the final model. `transform`
applies those statistics. Daily market means come from the frame being
transformed (its own feature column), never from a later period and never from
the target.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config

EQUIPMENT_TYPES = ("Dry Van", "Reefer", "Flatbed")


def read_loads(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    unknown = set(frame["equipment"].dropna()) - set(EQUIPMENT_TYPES)
    if unknown:
        raise ValueError(f"unexpected equipment types in {path.name}: {sorted(unknown)}")
    return frame


def load_train() -> pd.DataFrame:
    return read_loads(config.TRAIN_PATH)


def load_validation() -> pd.DataFrame:
    return read_loads(config.VALIDATION_PATH)


@dataclass(frozen=True)
class PrepState:
    weight_median_by_equipment: dict[str, float]
    weight_median: float
    market_index_fallback: float
    quote_signal_fallback: float
    # Mean of daily market_index over the last 28 days of the fit window.
    # Used only where a row has no market_index of its own (the December chart).
    recent_market_level: float


def fit_prep(frame: pd.DataFrame) -> PrepState:
    weight = frame["weight"].abs()
    by_equipment = weight.groupby(frame["equipment"]).median()
    daily = frame.groupby("date")["market_index"].mean().sort_index()
    window_start = pd.Timestamp(daily.index.max()) - pd.Timedelta(27, unit="D")
    return PrepState(
        weight_median_by_equipment={k: float(v) for k, v in by_equipment.items()},
        weight_median=float(weight.median()),
        market_index_fallback=float(daily.median()),
        quote_signal_fallback=float(frame["quote_signal"].median()),
        recent_market_level=float(daily.loc[daily.index >= window_start].mean()),
    )


def transform(frame: pd.DataFrame, state: PrepState) -> pd.DataFrame:
    """Copy `frame` and fill missing inputs. Does not read the target."""
    out = frame.copy()
    observed_weight = out["weight"]
    out["weight_was_negative"] = (observed_weight < 0).astype(int)
    out["weight_was_missing"] = observed_weight.isna().astype(int)
    weight = observed_weight.abs()
    equipment_median = out["equipment"].map(state.weight_median_by_equipment)
    out["weight"] = weight.fillna(equipment_median).fillna(state.weight_median)
    out["weight_at_cap"] = (out["weight"] >= config.WEIGHT_CAP).astype(int)

    # Same-calendar-day mean of this frame only. This is a batch-inference
    # feature: every market_index on that date in the frame is treated as
    # known together. A one-row-at-a-time forecast would not have it.
    # Dates with no observed market_index fall back to the fit window.
    daily = out.groupby("date")["market_index"].mean()
    out["market_index_was_missing"] = out["market_index"].isna().astype(int)
    out["market_index_day"] = out["date"].map(daily).fillna(state.market_index_fallback)
    out["market_index"] = out["market_index"].fillna(out["market_index_day"])
    out["quote_signal"] = out["quote_signal"].fillna(state.quote_signal_fallback)
    out["distance_at_floor"] = (out["distance"] <= config.DISTANCE_FLOOR).astype(int)
    return out


def city_coordinates(frame: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for side in ("pickup", "delivery"):
        part = frame[[side, f"{side}_lat", f"{side}_lon"]]
        parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    cities = pd.concat(parts, ignore_index=True).drop_duplicates()
    if cities["city"].duplicated().any():
        raise ValueError("a city name maps to more than one coordinate pair")
    return cities.set_index("city")


def attach_coordinates(frame: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for side in ("pickup", "delivery"):
        coords = cities.reindex(out[side])
        missing = coords["lat"].isna()
        if missing.any():
            unknown = sorted(out.loc[missing.to_numpy(), side].unique())
            raise ValueError(f"unknown {side} cities: {unknown}")
        out[f"{side}_lat"] = coords["lat"].to_numpy()
        out[f"{side}_lon"] = coords["lon"].to_numpy()
    return out


def chart_frame(
    chart: pd.DataFrame, cities: pd.DataFrame, market_index: float, quote_signal: float
) -> pd.DataFrame:
    """December rows with coordinates and a constant market level.

    `market_index` and `quote_signal` are scalars. Nothing in this function
    reads the validation file.
    """
    out = attach_coordinates(chart.drop(columns=["predicted_rate"], errors="ignore"), cities)
    out["date"] = pd.to_datetime(out["date"])
    out["market_index"] = float(market_index)
    out["quote_signal"] = float(quote_signal)
    return out
