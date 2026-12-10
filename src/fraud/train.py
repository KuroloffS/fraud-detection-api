"""Train the fraud model, pick a decision threshold, save it, and log the run to MLflow.

Usage:
    python -m fraud.train --data data/raw --model-path models/model.joblib
    python -m fraud.train --data data/sample/transactions.csv --no-mlflow
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

from fraud import TARGET
from fraud.data import load_transactions, time_split
from fraud.features import FEATURE_COLUMNS, RAW_INPUT_COLUMNS
from fraud.metrics import evaluate_scores, threshold_for_precision
from fraud.model import build_pipeline

EXPERIMENT_NAME = "fraud-detection"


def metadata_path_for(model_path: Path) -> Path:
    """models/model.joblib -> models/model.json"""
    return Path(model_path).with_suffix(".json")


def train(
    data_path: str | Path,
    model_path: str | Path = "models/model.joblib",
    target_precision: float = 0.90,
    n_estimators: int = 400,
    seed: int = 42,
    use_mlflow: bool = True,
) -> dict:
    """Train, evaluate on the most recent data, save model + metadata. Returns the metadata."""
    model_path = Path(model_path)
    df = load_transactions(data_path)
    train_df, valid_df, test_df = time_split(df)

    y_train = train_df[TARGET].to_numpy()
    positives = int(y_train.sum())
    if positives == 0:
        raise ValueError("The training split has no fraud cases; use more data.")
    scale_pos_weight = (len(y_train) - positives) / positives

    pipeline = build_pipeline(
        scale_pos_weight=scale_pos_weight, n_estimators=n_estimators, seed=seed
    )
    started = time.perf_counter()
    pipeline.fit(train_df[RAW_INPUT_COLUMNS], y_train)
    train_seconds = time.perf_counter() - started

    # 1) choose the threshold on validation data, 2) report honest numbers on later test data
    valid_scores = pipeline.predict_proba(valid_df[RAW_INPUT_COLUMNS])[:, 1]
    threshold = threshold_for_precision(valid_df[TARGET], valid_scores, target_precision)
    test_scores = pipeline.predict_proba(test_df[RAW_INPUT_COLUMNS])[:, 1]
    metrics = evaluate_scores(test_df[TARGET], test_scores, threshold)
    metrics["valid_pr_auc"] = float(average_precision_score(valid_df[TARGET], valid_scores))
    metrics["train_seconds"] = round(train_seconds, 2)

    # Single-row latency, the way the API calls the model
    one_row = test_df[RAW_INPUT_COLUMNS].iloc[[0]]
    timings = []
    for _ in range(50):
        t0 = time.perf_counter()
        pipeline.predict_proba(one_row)
        timings.append((time.perf_counter() - t0) * 1000)
    metrics["p50_latency_ms"] = round(float(np.percentile(timings, 50)), 2)
    metrics["p95_latency_ms"] = round(float(np.percentile(timings, 95)), 2)

    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    metadata = {
        "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "threshold": threshold,
        "target_precision": target_precision,
        "metrics": metrics,
        "features": FEATURE_COLUMNS,
        "rows": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df)},
        "time_range": {
            "train_start": str(train_df["trans_date_trans_time"].min()),
            "train_end": str(train_df["trans_date_trans_time"].max()),
            "test_start": str(test_df["trans_date_trans_time"].min()),
            "test_end": str(test_df["trans_date_trans_time"].max()),
        },
        "params": {
            "n_estimators": n_estimators,
            "seed": seed,
            "scale_pos_weight": round(scale_pos_weight, 2),
        },
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    metadata_path_for(model_path).write_text(json.dumps(metadata, indent=2))

    if use_mlflow:
        _log_to_mlflow(pipeline, metadata, one_row)
    return metadata


def _log_to_mlflow(pipeline, metadata: dict, input_example) -> None:
    """Log params, metrics and the model. Tracking URI comes from MLFLOW_TRACKING_URI."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=metadata["model_version"]):
        mlflow.log_params(metadata["params"] | {"target_precision": metadata["target_precision"]})
        numeric = {
            k: v
            for k, v in metadata["metrics"].items()
            if isinstance(v, (int, float)) and not np.isnan(v)
        }
        mlflow.log_metrics(numeric)
        mlflow.log_dict(metadata, "metadata.json")
        # cloudpickle: the pipeline contains our own feature function, which MLflow's
        # default "skops" format refuses unless every custom type is listed as trusted.
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="cloudpickle",
            input_example=input_example,
            registered_model_name=os.getenv("MLFLOW_REGISTERED_MODEL") or None,
        )


def _print_summary(metadata: dict) -> None:
    m = metadata["metrics"]
    print(f"\nModel {metadata['model_version']}  (threshold {metadata['threshold']:.4f})")
    for key in ("pr_auc", "roc_auc", "precision", "recall", "f1", "p95_latency_ms"):
        print(f"  {key:<15} {m[key]:.4f}")
    print(f"  test rows       {m['rows']:,}  (fraud rate {m['fraud_rate']:.2%})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud detection model")
    parser.add_argument(
        "--data", required=True, help="CSV file or folder with fraudTrain/fraudTest CSVs"
    )
    parser.add_argument("--model-path", default="models/model.joblib")
    parser.add_argument("--target-precision", type=float, default=0.90)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow logging")
    args = parser.parse_args()

    metadata = train(
        data_path=args.data,
        model_path=args.model_path,
        target_precision=args.target_precision,
        n_estimators=args.n_estimators,
        seed=args.seed,
        use_mlflow=not args.no_mlflow,
    )
    _print_summary(metadata)
    print(f"\nSaved {args.model_path} and {metadata_path_for(Path(args.model_path))}")


if __name__ == "__main__":
    main()
