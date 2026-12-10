"""FastAPI service that scores card transactions for fraud.

Run locally:  uvicorn app.main:app --reload
Docs:         http://localhost:8000/docs
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from app.schemas import BatchRequest, BatchResponse, Health, Prediction, Transaction

PREDICTIONS = Counter("fraud_predictions_total", "Transactions scored", ["outcome"])
LATENCY = Histogram(
    "fraud_model_latency_seconds",
    "Time spent inside the model per request",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)


@dataclass
class ModelBundle:
    pipeline: object
    metadata: dict

    @property
    def version(self) -> str:
        return self.metadata.get("model_version", "unknown")

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))


def load_bundle(model_path: Path) -> ModelBundle | None:
    """Load model + metadata. Returns None (API still starts) if no model is there yet."""
    if not model_path.exists():
        return None
    metadata_path = model_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    return ModelBundle(pipeline=joblib.load(model_path), metadata=metadata)


_log_lock = threading.Lock()


def log_predictions(
    path: Path, transactions: list[Transaction], predictions: list[Prediction]
) -> None:
    """Append one JSON line per prediction. The drift monitor reads this file later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    lines = [
        json.dumps({"ts": now, "input": t.model_dump(mode="json"), "output": p.model_dump()})
        for t, p in zip(transactions, predictions, strict=True)
    ]
    with _log_lock, path.open("a") as f:
        f.write("\n".join(lines) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle(Path(os.getenv("MODEL_PATH", "models/model.joblib")))
    app.state.log_path = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
    app.state.log_enabled = os.getenv("LOG_PREDICTIONS", "1") == "1"
    yield


app = FastAPI(
    title="Fraud Detection API",
    description="Scores card transactions with an XGBoost model. Try POST /predict below.",
    version="1.0.0",
    lifespan=lifespan,
)


def score(request: Request, transactions: list[Transaction]) -> list[Prediction]:
    bundle: ModelBundle | None = request.app.state.bundle
    if bundle is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Train one first (see README)."
        )

    started = time.perf_counter()
    frame = pd.DataFrame([t.model_dump() for t in transactions])
    probabilities = bundle.pipeline.predict_proba(frame)[:, 1]
    elapsed = time.perf_counter() - started
    LATENCY.observe(elapsed)

    latency_ms = round(elapsed * 1000, 3)
    predictions = []
    for probability in probabilities:
        is_fraud = bool(probability >= bundle.threshold)
        PREDICTIONS.labels(outcome="fraud" if is_fraud else "legit").inc()
        predictions.append(
            Prediction(
                fraud_probability=round(float(probability), 6),
                is_fraud=is_fraud,
                threshold=round(bundle.threshold, 6),
                model_version=bundle.version,
                latency_ms=latency_ms,
            )
        )
    if request.app.state.log_enabled:
        log_predictions(request.app.state.log_path, transactions, predictions)
    return predictions


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=Health)
def health(request: Request) -> Health:
    bundle = request.app.state.bundle
    return Health(
        status="ok",
        model_loaded=bundle is not None,
        model_version=bundle.version if bundle else None,
    )


@app.get("/model")
def model_info(request: Request) -> dict:
    """Version, threshold and evaluation metrics of the loaded model."""
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return bundle.metadata


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction, request: Request) -> Prediction:
    return score(request, [transaction])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    return BatchResponse(predictions=score(request, batch.transactions))


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Prometheus metrics: request counts by outcome and model latency histogram."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
