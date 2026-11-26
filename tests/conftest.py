from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CITIES = {
    "Alpha": (35.0, -90.0),
    "Bravo": (40.0, -80.0),
    "Charlie": (30.0, -100.0),
    "Delta": (42.0, -75.0),
    "Echo": (33.0, -110.0),
}


def make_loads(n: int = 3000, seed: int = 0, with_target: bool = True) -> pd.DataFrame:
    """Synthetic loads with a known multiplicative rate structure."""
    rng = np.random.default_rng(seed)
    names = list(CITIES)
    pickup = rng.choice(names, n)
    delivery = np.array([rng.choice([c for c in names if c != p]) for p in pickup])
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    day_level = pd.Series(1 + 0.2 * np.sin(np.arange(400) / 20), index=pd.date_range("2025-01-01", periods=400))
    frame = pd.DataFrame(
        {
            "load_id": [f"TR-{i:06d}" for i in range(1, n + 1)],
            "pickup": pickup,
            "delivery": delivery,
            "pickup_lat": [CITIES[c][0] for c in pickup],
            "pickup_lon": [CITIES[c][1] for c in pickup],
            "delivery_lat": [CITIES[c][0] for c in delivery],
            "delivery_lon": [CITIES[c][1] for c in delivery],
            "distance": rng.uniform(100, 2500, n).round(1),
            "equipment": rng.choice(["Dry Van", "Reefer", "Flatbed"], n, p=[0.6, 0.25, 0.15]),
            "weight": rng.uniform(10_000, 45_000, n).round(),
            "date": dates,
            "market_index": day_level.reindex(dates).to_numpy() + rng.normal(0, 0.02, n),
            "quote_signal": rng.normal(2.05, 0.25, n),
        }
    )
    if with_target:
        premium = frame["equipment"].map({"Dry Van": 1.0, "Reefer": 1.12, "Flatbed": 1.08})
        rate = 4.5 * frame["distance"] ** 0.88 * premium * frame["market_index"] ** 0.15
        frame["posted_rate"] = (rate * np.exp(rng.normal(0, 0.02, n))).round(2)
    return frame


@pytest.fixture
def loads() -> pd.DataFrame:
    return make_loads()
