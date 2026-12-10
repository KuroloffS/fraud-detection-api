"""Feature engineering shared by training and serving.

`build_features` runs *inside* the saved scikit-learn Pipeline, so the API computes
features with exactly the same code that training used. That removes a whole class of
production bugs called training/serving skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The 14 merchant categories in the Sparkov dataset.
CATEGORIES = [
    "entertainment",
    "food_dining",
    "gas_transport",
    "grocery_net",
    "grocery_pos",
    "health_fitness",
    "home",
    "kids_pets",
    "misc_net",
    "misc_pos",
    "personal_care",
    "shopping_net",
    "shopping_pos",
    "travel",
]
GENDERS = ["F", "M"]

# Raw fields the model needs. The API asks for exactly these.
RAW_INPUT_COLUMNS = [
    "trans_date_trans_time",
    "category",
    "amt",
    "gender",
    "lat",
    "long",
    "city_pop",
    "dob",
    "merch_lat",
    "merch_long",
]

CATEGORICAL_FEATURES = ["category", "gender"]
NUMERIC_FEATURES = [
    "log_amt",
    "hour",
    "day_of_week",
    "is_night",
    "age",
    "log_city_pop",
    "distance_km",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in kilometres between two points (vectorised)."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2)
    )
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _naive_timestamps(values: pd.Series) -> pd.Series:
    """Parse timestamps; timezone-aware values are converted to UTC and made naive."""
    ts = pd.to_datetime(values, utc=True)
    return ts.dt.tz_localize(None)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transaction fields into model features.

    Only *stateless* features are used, so a single request can be scored on its own.
    Per-card "velocity" features (e.g. number of transactions in the last hour) are
    stronger but need a feature store; see the README's next steps.
    """
    missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    ts = _naive_timestamps(df["trans_date_trans_time"])
    dob = pd.to_datetime(df["dob"])
    hour = ts.dt.hour

    out = pd.DataFrame(index=df.index)
    out["category"] = df["category"].astype(str).to_numpy()
    out["gender"] = df["gender"].astype(str).to_numpy()
    out["log_amt"] = np.log1p(df["amt"].astype(float).to_numpy())
    out["hour"] = hour.to_numpy()
    out["day_of_week"] = ts.dt.dayofweek.to_numpy()
    out["is_night"] = ((hour >= 22) | (hour <= 3)).astype(int).to_numpy()
    out["age"] = ((ts - dob).dt.days / 365.25).to_numpy()
    out["log_city_pop"] = np.log1p(df["city_pop"].astype(float).to_numpy())
    out["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    return out[FEATURE_COLUMNS]
