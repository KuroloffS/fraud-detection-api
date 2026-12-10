import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import EXAMPLE


@pytest.fixture()
def client(trained_model, tmp_path, monkeypatch):
    model_path, _ = trained_model
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.jsonl"))
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_transaction(client, tmp_path):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])
    logged = (tmp_path / "predictions.jsonl").read_text().splitlines()
    assert json.loads(logged[-1])["input"]["category"] == "shopping_net"


@pytest.mark.parametrize(
    "change",
    [{"category": "crypto"}, {"amt": -5}, {"gender": "X"}, {"lat": 123}, {"dob": "2019-01-01"}],
)
def test_invalid_input_is_rejected(client, change):
    assert client.post("/predict", json=EXAMPLE | change).status_code == 422


def test_batch(client):
    response = client.post(
        "/predict/batch", json={"transactions": [EXAMPLE, EXAMPLE | {"amt": 12}]}
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_latency_budget(client):
    timings = []
    for _ in range(30):
        started = time.perf_counter()
        client.post("/predict", json=EXAMPLE)
        timings.append(time.perf_counter() - started)
    assert np.percentile(timings, 95) < 0.25  # generous budget so CI machines pass


def test_metrics_endpoint(client):
    client.post("/predict", json=EXAMPLE)
    assert "fraud_predictions_total" in client.get("/metrics").text


def test_no_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as test_client:
        assert test_client.get("/health").json()["model_loaded"] is False
        assert test_client.post("/predict", json=EXAMPLE).status_code == 503
