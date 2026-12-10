"""Shared fixtures: a small synthetic dataset and a model trained on it (once per test run)."""

from __future__ import annotations

import pytest

from fraud.synthetic import generate
from fraud.train import train


@pytest.fixture(scope="session")
def sample_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "transactions.csv"
    generate(rows=12_000, fraud_rate=0.03, seed=0).to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained_model(sample_csv, tmp_path_factory):
    model_path = tmp_path_factory.mktemp("models") / "model.joblib"
    metadata = train(sample_csv, model_path, n_estimators=80, use_mlflow=False)
    return model_path, metadata
