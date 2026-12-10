"""Generate a synthetic, Sparkov-shaped dataset for tests, CI and quick demos.

The real dataset (~1.85M rows) comes from Kaggle and is too big for CI, so CI trains on
this generated sample instead. The patterns loosely copy the real data: fraud is rare,
happens more at night, clusters in a few categories and has unusual amounts.

Usage:
    python -m fraud.synthetic --rows 30000 --out data/sample/transactions.csv
    python -m fraud.synthetic --rows 5000 --drift --seed 7 --out data/sample/drifted.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.features import CATEGORIES

LEGIT_CATEGORY_WEIGHTS = {
    "entertainment": 0.07,
    "food_dining": 0.07,
    "gas_transport": 0.10,
    "grocery_net": 0.04,
    "grocery_pos": 0.09,
    "health_fitness": 0.07,
    "home": 0.09,
    "kids_pets": 0.09,
    "misc_net": 0.05,
    "misc_pos": 0.06,
    "personal_care": 0.07,
    "shopping_net": 0.07,
    "shopping_pos": 0.09,
    "travel": 0.04,
}
FRAUD_CATEGORY_WEIGHTS = {
    "entertainment": 0.03,
    "food_dining": 0.02,
    "gas_transport": 0.07,
    "grocery_net": 0.01,
    "grocery_pos": 0.24,
    "health_fitness": 0.01,
    "home": 0.03,
    "kids_pets": 0.03,
    "misc_net": 0.13,
    "misc_pos": 0.04,
    "personal_care": 0.03,
    "shopping_net": 0.25,
    "shopping_pos": 0.10,
    "travel": 0.01,
}
LEGIT_MEDIAN_AMOUNT = {
    "entertainment": 45,
    "food_dining": 40,
    "gas_transport": 60,
    "grocery_net": 50,
    "grocery_pos": 95,
    "health_fitness": 45,
    "home": 50,
    "kids_pets": 45,
    "misc_net": 40,
    "misc_pos": 35,
    "personal_care": 30,
    "shopping_net": 55,
    "shopping_pos": 50,
    "travel": 90,
}
CITIES = [  # (city, state, lat, long, population)
    ("Houston", "TX", 29.76, -95.37, 2_300_000),
    ("Columbus", "OH", 39.96, -83.00, 900_000),
    ("Boise", "ID", 43.62, -116.20, 230_000),
    ("Fargo", "ND", 46.88, -96.79, 125_000),
    ("Tulsa", "OK", 36.15, -95.99, 410_000),
    ("Albany", "NY", 42.65, -73.76, 99_000),
    ("Reno", "NV", 39.53, -119.81, 260_000),
    ("Macon", "GA", 32.84, -83.63, 155_000),
    ("Dover", "DE", 39.16, -75.52, 39_000),
    ("Butte", "MT", 46.00, -112.53, 34_000),
]
FIRST_NAMES = ["Anna", "James", "Maria", "John", "Linda", "David", "Sara", "Mike", "Emma", "Omar"]
LAST_NAMES = ["Smith", "Johnson", "Lee", "Garcia", "Brown", "Davis", "Miller", "Wilson", "Khan"]
JOBS = ["Teacher", "Engineer", "Nurse", "Designer", "Accountant", "Chef", "Driver", "Lawyer"]


def _hour_probabilities(fraud: bool) -> np.ndarray:
    hours = np.arange(24)
    if fraud:
        weights = np.where((hours >= 22) | (hours <= 3), 6.0, 1.0)
    else:
        weights = np.select([hours <= 5, hours <= 11], [0.5, 1.0], default=1.6)
    return weights / weights.sum()


def _weights(mapping: dict[str, float]) -> np.ndarray:
    w = np.array([mapping[c] for c in CATEGORIES], dtype=float)
    return w / w.sum()


def generate(
    rows: int = 30_000,
    fraud_rate: float = 0.02,
    start: str = "2019-01-01",
    days: int = 540,
    seed: int = 42,
    drift: bool = False,
) -> pd.DataFrame:
    """Return a DataFrame with the same columns as the Sparkov CSVs."""
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)

    # Card holders
    n_cards = max(100, rows // 80)
    holder_city = rng.integers(0, len(CITIES), n_cards)
    holder_age = rng.uniform(18, 90, n_cards)
    holder_gender = rng.choice(["F", "M"], n_cards)
    holder_cc = rng.integers(10**15, 10**16 - 1, n_cards, dtype=np.int64)
    holder_first = rng.choice(FIRST_NAMES, n_cards)
    holder_last = rng.choice(LAST_NAMES, n_cards)
    holder_job = rng.choice(JOBS, n_cards)

    # Transactions
    card = rng.integers(0, n_cards, rows)
    is_fraud = rng.random(rows) < fraud_rate

    legit_hours = rng.choice(24, rows, p=_hour_probabilities(False))
    if drift:  # e.g. holiday season: customers shop later in the day...
        legit_hours = np.where(rng.random(rows) < 0.6, (legit_hours + 4) % 24, legit_hours)
    hours = np.where(is_fraud, rng.choice(24, rows, p=_hour_probabilities(True)), legit_hours)
    timestamps = (
        start_ts
        + pd.to_timedelta(rng.integers(0, days, rows), unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(rng.integers(0, 3600, rows), unit="s")
    )

    legit_weights = _weights(LEGIT_CATEGORY_WEIGHTS)
    if drift:  # ...buy more online...
        shifted = dict(LEGIT_CATEGORY_WEIGHTS, shopping_net=0.25, grocery_net=0.12, misc_net=0.12)
        legit_weights = _weights(shifted)
    category = np.where(
        is_fraud,
        rng.choice(CATEGORIES, rows, p=_weights(FRAUD_CATEGORY_WEIGHTS)),
        rng.choice(CATEGORIES, rows, p=legit_weights),
    )

    median = np.array([LEGIT_MEDIAN_AMOUNT[c] for c in category], dtype=float)
    legit_amount = median * rng.lognormal(0.0, 0.8, rows)
    if drift:  # ...and spend more per purchase
        legit_amount *= 1.8
    fraud_amount = np.select(
        [category == "gas_transport", category == "grocery_pos"],
        [rng.uniform(5, 25, rows), rng.normal(300, 40, rows)],  # card testing / big grocery runs
        default=rng.uniform(200, 1200, rows),
    )
    amount = np.round(np.clip(np.where(is_fraud, fraud_amount, legit_amount), 1.0, None), 2)

    city = np.array(CITIES, dtype=object)[holder_city[card]]
    lat = city[:, 2].astype(float)
    lon = city[:, 3].astype(float)
    dob = start_ts - pd.to_timedelta((holder_age[card] * 365.25).astype(int), unit="D")

    df = pd.DataFrame(
        {
            "trans_date_trans_time": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "cc_num": holder_cc[card],
            "merchant": [f"merchant_{i}" for i in rng.integers(0, 700, rows)],
            "category": category,
            "amt": amount,
            "first": holder_first[card],
            "last": holder_last[card],
            "gender": holder_gender[card],
            "street": [f"{n} Main St" for n in rng.integers(1, 9999, rows)],
            "city": city[:, 0],
            "state": city[:, 1],
            "zip": rng.integers(10000, 99999, rows),
            "lat": lat,
            "long": lon,
            "city_pop": city[:, 4].astype(int),
            "job": holder_job[card],
            "dob": dob.strftime("%Y-%m-%d"),
            "trans_num": [f"{v:032x}" for v in rng.integers(0, 2**62, rows)],
            "unix_time": (timestamps - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s"),
            "merch_lat": np.round(lat + rng.uniform(-1, 1, rows), 6),
            "merch_long": np.round(lon + rng.uniform(-1, 1, rows), 6),
            "is_fraud": is_fraud.astype(int),
        }
    )
    return df.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--rows", type=int, default=30_000)
    parser.add_argument("--fraud-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift", action="store_true", help="shift amounts, hours and categories")
    parser.add_argument("--out", type=Path, default=Path("data/sample/transactions.csv"))
    args = parser.parse_args()

    df = generate(rows=args.rows, fraud_rate=args.fraud_rate, seed=args.seed, drift=args.drift)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows ({df['is_fraud'].mean():.2%} fraud) to {args.out}")


if __name__ == "__main__":
    main()
