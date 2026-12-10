import json

import joblib

from fraud.evaluate import check_quality_gate
from fraud.metrics import evaluate_scores, threshold_for_precision


def test_training_produces_model_and_metadata(trained_model):
    model_path, metadata = trained_model
    assert model_path.exists()
    saved = json.loads(model_path.with_suffix(".json").read_text())
    assert saved["model_version"] == metadata["model_version"]
    assert 0 < saved["threshold"] < 1
    assert joblib.load(model_path) is not None


def test_model_learns_the_fraud_pattern(trained_model):
    _, metadata = trained_model
    assert metadata["metrics"]["pr_auc"] > 0.7, metadata["metrics"]


def test_quality_gate(trained_model):
    _, metadata = trained_model
    assert check_quality_gate(metadata, min_pr_auc=0.5) == []
    assert check_quality_gate(metadata, min_pr_auc=1.01)  # impossible bar -> failure
    baseline = {"metrics": {"pr_auc": metadata["metrics"]["pr_auc"] + 0.1}}
    assert check_quality_gate(metadata, min_pr_auc=0.0, baseline=baseline, max_drop=0.02)


def test_threshold_for_precision():
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.6, 0.55, 0.7, 0.8, 0.9]
    threshold = threshold_for_precision(y, scores, target_precision=1.0)
    metrics = evaluate_scores(y, scores, threshold)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.75
