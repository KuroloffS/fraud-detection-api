"""Data drift monitoring: is the live traffic still like the training data?

Two outputs:
  * reports/drift_summary.json - Population Stability Index (PSI) per feature, easy to alert on
  * reports/drift_report.html  - Evidently's interactive report, for humans

PSI rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.

Usage:
    # compare the oldest data (training period) with the newest (what production sees now)
    python -m fraud.monitor --data data/raw
    # compare training data with the requests the API actually logged
    python -m fraud.monitor --data data/raw --current-logs logs/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.data import load_transactions, time_split
from fraud.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS, build_features

PSI_DRIFT_THRESHOLD = 0.2


def psi_numeric(reference, current, bins: int = 10) -> float:
    """PSI with bin edges taken from reference quantiles."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant feature
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    return _psi(ref_share, cur_share)


def psi_categorical(reference, current) -> float:
    ref = pd.Series(reference).value_counts(normalize=True)
    cur = pd.Series(current).value_counts(normalize=True)
    categories = ref.index.union(cur.index)
    return _psi(
        ref.reindex(categories, fill_value=0).to_numpy(),
        cur.reindex(categories, fill_value=0).to_numpy(),
    )


def _psi(ref_share: np.ndarray, cur_share: np.ndarray, eps: float = 1e-4) -> float:
    ref_share = np.clip(ref_share, eps, None)
    cur_share = np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_summary(
    reference: pd.DataFrame, current: pd.DataFrame, threshold: float = PSI_DRIFT_THRESHOLD
) -> dict:
    """PSI per feature (inputs are *engineered* features, see build_features)."""
    features = {}
    for name in NUMERIC_FEATURES:
        if reference[name].nunique() <= 10:  # flags and small integer codes behave like categories
            features[name] = psi_categorical(reference[name], current[name])
        else:
            features[name] = psi_numeric(reference[name], current[name])
    for name in CATEGORICAL_FEATURES:
        features[name] = psi_categorical(reference[name], current[name])
    drifted = [name for name, value in features.items() if value > threshold]
    return {
        "psi": {name: round(value, 4) for name, value in features.items()},
        "drifted_features": drifted,
        "share_drifted": round(len(drifted) / len(features), 3),
        "threshold": threshold,
        "reference_rows": len(reference),
        "current_rows": len(current),
    }


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, out_html: str | Path) -> Path:
    """Save Evidently's data drift report as a standalone HTML page."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_html))
    return out_html


def load_logged_requests(log_path: str | Path) -> pd.DataFrame:
    """Read the API's prediction log (one JSON object per line) back into raw inputs."""
    rows = [
        json.loads(line)["input"]
        for line in Path(log_path).read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"{log_path} has no logged predictions yet")
    return pd.DataFrame(rows)[RAW_INPUT_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check data drift")
    parser.add_argument("--data", required=True, help="training data (CSV or folder)")
    parser.add_argument("--current-logs", default=None, help="API prediction log (JSONL)")
    parser.add_argument("--max-rows", type=int, default=20_000, help="sample size per side")
    parser.add_argument("--out", default="reports/drift_report.html")
    parser.add_argument("--summary", default="reports/drift_summary.json")
    args = parser.parse_args()

    df = load_transactions(args.data)
    train_df, _, test_df = time_split(df)
    current_raw = (
        load_logged_requests(args.current_logs) if args.current_logs else test_df[RAW_INPUT_COLUMNS]
    )

    def sample(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.sample(min(len(frame), args.max_rows), random_state=0)

    reference = build_features(sample(train_df[RAW_INPUT_COLUMNS])).reset_index(drop=True)
    current = build_features(sample(current_raw)).reset_index(drop=True)

    summary = drift_summary(reference, current)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    evidently_report(reference, current, args.out)

    print("PSI per feature (> 0.2 = significant drift):")
    for name, value in sorted(summary["psi"].items(), key=lambda kv: -kv[1]):
        flag = "  DRIFT" if name in summary["drifted_features"] else ""
        print(f"  {name:<14} {value:.3f}{flag}")
    print(f"\nWrote {args.summary} and {args.out}")


if __name__ == "__main__":
    main()
