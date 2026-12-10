"""Quality gate: fail the build if a newly trained model is not good enough.

CI runs this after training. A non-zero exit code stops the pipeline, so a weaker model
can never be deployed by accident.

Usage:
    python -m fraud.evaluate --metadata models/model.json --min-pr-auc 0.70
    python -m fraud.evaluate --metadata models/model.json --baseline models/baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def load_metadata(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def check_quality_gate(
    metadata: dict,
    min_pr_auc: float,
    min_recall: float | None = None,
    baseline: dict | None = None,
    max_drop: float = 0.02,
) -> list[str]:
    """Return a list of failure messages (empty list = the model passes)."""
    metrics = metadata["metrics"]
    failures = []
    if not metrics["pr_auc"] >= min_pr_auc:  # also catches NaN
        failures.append(f"PR-AUC {metrics['pr_auc']:.4f} is below the minimum {min_pr_auc:.4f}")
    if min_recall is not None and not metrics["recall"] >= min_recall:
        failures.append(f"Recall {metrics['recall']:.4f} is below the minimum {min_recall:.4f}")
    if baseline is not None:
        floor = baseline["metrics"]["pr_auc"] - max_drop
        if not metrics["pr_auc"] >= floor:
            failures.append(
                f"PR-AUC {metrics['pr_auc']:.4f} dropped more than {max_drop} below the "
                f"baseline {baseline['metrics']['pr_auc']:.4f}"
            )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Model quality gate")
    parser.add_argument("--metadata", default="models/model.json")
    parser.add_argument(
        "--min-pr-auc", type=float, default=float(os.getenv("QUALITY_GATE_PR_AUC", "0.70"))
    )
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--baseline", default=None, help="metadata JSON of the model in production")
    parser.add_argument("--max-drop", type=float, default=0.02)
    args = parser.parse_args()

    metadata = load_metadata(args.metadata)
    baseline = load_metadata(args.baseline) if args.baseline else None
    failures = check_quality_gate(
        metadata, args.min_pr_auc, args.min_recall, baseline, args.max_drop
    )

    metrics = metadata["metrics"]
    print(
        f"Model {metadata['model_version']}: PR-AUC {metrics['pr_auc']:.4f}, "
        f"precision {metrics['precision']:.4f}, recall {metrics['recall']:.4f}"
    )
    if failures:
        print("QUALITY GATE FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)
    print("Quality gate passed.")


if __name__ == "__main__":
    main()
