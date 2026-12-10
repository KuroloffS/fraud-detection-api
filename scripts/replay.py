"""Replay the newest transactions through a running API, like production traffic.

The API logs every request to logs/predictions.jsonl; then run
`python -m fraud.monitor --data data/raw --current-logs logs/predictions.jsonl`.

Usage:
    python scripts/replay.py --data data/raw --url http://localhost:8000 --n 2000
"""

from __future__ import annotations

import argparse
import time

import httpx
import numpy as np

from fraud import TARGET
from fraud.data import load_transactions, time_split
from fraud.features import RAW_INPUT_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=200)
    args = parser.parse_args()

    _, _, test_df = time_split(load_transactions(args.data))
    sample = test_df.sample(min(args.n, len(test_df)), random_state=1)
    records = sample[RAW_INPUT_COLUMNS].copy()
    records["trans_date_trans_time"] = records["trans_date_trans_time"].astype(str)
    payload_rows = records.to_dict(orient="records")

    flagged, started = [], time.perf_counter()
    with httpx.Client(base_url=args.url, timeout=60) as client:
        for i in range(0, len(payload_rows), args.batch_size):
            chunk = payload_rows[i : i + args.batch_size]
            response = client.post("/predict/batch", json={"transactions": chunk})
            response.raise_for_status()
            flagged += [p["is_fraud"] for p in response.json()["predictions"]]
    seconds = time.perf_counter() - started

    flagged = np.array(flagged)
    truth = sample[TARGET].to_numpy().astype(bool)
    caught = (flagged & truth).sum()
    print(f"Sent {len(flagged):,} transactions in {seconds:.1f}s")
    print(f"Flagged {flagged.mean():.2%}; caught {caught} of {truth.sum()} real frauds")


if __name__ == "__main__":
    main()
