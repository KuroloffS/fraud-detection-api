# Real-time Fraud Detection API

![CI](https://github.com/KuroloffS/fraud-detection-api/actions/workflows/ci.yml/badge.svg)

A production-style ML service: an XGBoost model scores card transactions behind a FastAPI
endpoint. Every run is tracked in MLflow, CI blocks weaker models with a quality gate,
and a drift monitor checks whether live traffic still looks like the training data.

<!-- Live demo: add the Render URL here after deploying, as **Live demo:** <url>/docs -->

**Stack:** Python, scikit-learn, XGBoost, MLflow, FastAPI, Pydantic, pytest, Docker, GitHub Actions, Evidently, Prometheus, Render

## Results

_In progress:_ metrics from the full-dataset run (PR-AUC, precision and recall at the chosen threshold, p95 latency) will be added here.

<!--
Fill this table with **your own numbers** after `make train` on the real data (they are printed at the end of training and saved in `models/model.json`).

| Metric (test = newest 15% of transactions) | Value |
| --- | --- |
| PR-AUC (average precision) | _run `make train`_ |
| Precision at the chosen threshold | _…_ |
| Recall at the chosen threshold | _…_ |
| p95 model latency, single transaction | _… ms_ |
| Test rows / fraud rate | _…_ |
-->

## Architecture

```mermaid
flowchart LR
    A[Sparkov CSVs<br/>Kaggle] --> B[train.py<br/>time split, XGBoost]
    B --> C[(MLflow<br/>runs + registry)]
    B --> D[models/model.joblib<br/>+ model.json]
    D --> E[FastAPI<br/>/predict]
    E --> F[logs/predictions.jsonl]
    F --> G[monitor.py<br/>PSI + Evidently]
    H[GitHub Actions<br/>lint, tests, quality gate, Docker build] --> I[Render deploy hook]
    I --> E
```

## Quickstart (5 minutes, no downloads)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
make sample          # 30k synthetic transactions -> data/sample/
make train-sample    # trains, prints metrics, logs the run to MLflow
make gate            # quality gate
make serve           # open http://localhost:8000/docs and try POST /predict
make test            # 23 tests
```

No `make` (Windows)? Each Makefile target is a single command; for example
`set PYTHONPATH=src;.` then `python -m fraud.train --data data/sample/transactions.csv`.

## Train on the real data

1. Create a Kaggle API token (Kaggle → Settings → API → Create New Token) and `pip install kaggle`.
2. `make data` downloads [Sparkov credit card transactions](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (CC0, about 1.85M rows) into `data/raw/`.
3. `make train`, then `make gate`.
4. `make mlflow-ui` and open http://localhost:5000 to compare runs.
5. Commit `models/model.joblib` and `models/model.json` (about 1 MB) so the deployed API can load them.

## Deploy to Render (free)

1. Push the repo to GitHub with the trained model committed.
2. Render → New → Blueprint → select the repo (it reads `render.yaml`).
3. In the Render service settings, copy the **Deploy Hook** URL.
4. In GitHub → Settings → Secrets → Actions, add `RENDER_DEPLOY_HOOK_URL` with that URL.
5. Now every push to `main` runs CI, and deploys only if every check passes.

The free instance sleeps after 15 minutes without traffic, so the first request takes about a minute.

## Drift demo

```bash
make serve                                  # terminal 1
python -m fraud.synthetic --rows 6000 --drift --seed 7 --out data/sample/drifted.csv
python scripts/replay.py --data data/sample/drifted.csv --url http://localhost:8000 --n 900
python -m fraud.monitor --data data/sample/transactions.csv --current-logs logs/predictions.jsonl
```

`reports/drift_summary.json` lists PSI per feature; open `reports/drift_report.html` for the
Evidently report.

<!-- Add a screenshot of the Evidently drift report here. -->

## Project structure

```
src/fraud/
  features.py    feature engineering, shared by training and serving
  model.py       Pipeline = features -> one-hot encoding -> XGBoost
  data.py        loading CSVs, time-based split
  train.py       training, threshold choice, metrics, MLflow logging
  metrics.py     PR-AUC, precision/recall, threshold search
  evaluate.py    CI quality gate
  monitor.py     PSI drift summary + Evidently HTML report
  synthetic.py   Sparkov-shaped synthetic data for tests and CI
app/
  main.py        FastAPI app: /health, /model, /predict, /predict/batch, /metrics
  schemas.py     Pydantic request/response models (input validation)
scripts/         Kaggle download, traffic replay
tests/           unit, training, API and monitoring tests
```

## How it works

Read the files in this order: `features.py` → `model.py` → `train.py` → `app/main.py` → `evaluate.py` → `monitor.py`.

1. **Time-based split** (`data.py`). Transactions are sorted by time: oldest 70% train, next 15% validation, newest 15% test. A random split would let the model "see the future" and inflate scores.
2. **Features** (`features.py`). Amount (log), hour, day of week, night flag, age, city population, distance to merchant, category and gender. All are *stateless*: one request carries everything needed.
3. **One pipeline for training and serving** (`model.py`). Feature engineering lives inside the saved scikit-learn `Pipeline`. The API sends raw fields; the pipeline computes features the same way training did, so there is no training/serving skew.
4. **Class imbalance.** Fraud is well under 1% of real transactions. `scale_pos_weight = negatives / positives` makes XGBoost weigh fraud cases more.
5. **Metrics.** Accuracy is meaningless here (always saying "legit" is over 99% accurate). We use PR-AUC, plus precision and recall at the decision threshold.
6. **Threshold.** We don't use 0.5. `train.py` picks the lowest threshold that keeps precision at or above 90% on the validation set (fewer false alarms for the fraud team), then reports test metrics at that threshold.
7. **Serving** (`app/main.py`). Pydantic validates input (unknown category, negative amount or impossible age returns 422). The model loads once at startup. Each prediction is logged as one JSON line, and Prometheus metrics are exposed at `/metrics`.
8. **Quality gate** (`evaluate.py` + CI). After training, CI fails if PR-AUC is under the minimum, or drops too far below a baseline model. A bad model can't reach production.
9. **Monitoring** (`monitor.py`). The Population Stability Index (PSI) compares each feature's distribution in live traffic with training data. Under 0.1 is stable, over 0.2 is significant drift: a signal to investigate and retrain.

## Limitations and next steps

- Add per-card velocity features (transactions in the last hour, amount vs card average). These need a feature store such as Feast or Redis at serving time.
- Calibrate probabilities (isotonic regression) so scores read as real probabilities.
- Add SHAP explanations to the response for the fraud team.
- Deploy to AWS (App Runner or ECS) and add a Kubernetes manifest.
- Schedule `monitor.py` daily and alert when PSI goes above 0.2.

## Data

[Sparkov simulated credit card transactions](https://www.kaggle.com/datasets/kartik2112/fraud-detection), CC0 1.0. The data is simulated; no real card holders are included.

## More projects

[Document Q&A Assistant (RAG)](https://github.com/KuroloffS/rag-doc-assistant) · [AI Data-Analyst Agent (LangGraph + MCP)](https://github.com/KuroloffS/data-analyst-agent) · [Fine-tuned LLM for Ticket Extraction (QLoRA)](https://github.com/KuroloffS/ticket-extraction-llm) · [Visual Defect Detection on CPU (ONNX INT8)](https://github.com/KuroloffS/defect-detection-onnx)
