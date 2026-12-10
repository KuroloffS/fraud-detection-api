import numpy as np
import pandas as pd
import pytest

from fraud.data import time_split
from fraud.features import FEATURE_COLUMNS, build_features, haversine_km


def test_haversine_known_distance():
    # New York -> London is about 5,570 km
    assert haversine_km(40.7128, -74.0060, 51.5074, -0.1278) == pytest.approx(5570, rel=0.01)
    assert haversine_km(10, 10, 10, 10) == pytest.approx(0)


def raw_row(**overrides):
    row = {
        "trans_date_trans_time": "2020-06-21 23:15:00",
        "category": "shopping_net",
        "amt": 99.0,
        "gender": "F",
        "lat": 40.0,
        "long": -74.0,
        "city_pop": 1000,
        "dob": "1990-06-21",
        "merch_lat": 40.0,
        "merch_long": -74.0,
    }
    return pd.DataFrame([row | overrides])


def test_build_features_values():
    features = build_features(raw_row())
    assert list(features.columns) == FEATURE_COLUMNS
    row = features.iloc[0]
    assert row["hour"] == 23
    assert row["is_night"] == 1
    assert row["age"] == pytest.approx(30, abs=0.01)
    assert row["log_amt"] == pytest.approx(np.log1p(99.0))
    assert row["distance_km"] == pytest.approx(0)


def test_timezone_aware_timestamps_are_accepted():
    features = build_features(raw_row(trans_date_trans_time="2020-06-21T23:15:00+00:00"))
    assert features.iloc[0]["hour"] == 23


def test_missing_column_raises():
    with pytest.raises(ValueError, match="Missing input columns"):
        build_features(raw_row().drop(columns=["amt"]))


def test_time_split_keeps_order():
    df = pd.DataFrame({"t": range(100)})
    train, valid, test = time_split(df, valid_frac=0.2, test_frac=0.1)
    assert (len(train), len(valid), len(test)) == (70, 20, 10)
    assert train["t"].max() < valid["t"].min() < test["t"].min()
