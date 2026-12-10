# Shortcuts. On Windows without `make`, copy the command after the target name.
PY ?= python
export PYTHONPATH := src:.
export MLFLOW_DISABLE_AGENT_HINT := 1

.PHONY: help install data sample train train-sample gate serve test lint format replay drift mlflow-ui docker-build docker-run

help:            ## list commands
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

install:         ## install all dependencies (training + dev)
	pip install -r requirements-dev.txt

data:            ## download the real Sparkov dataset from Kaggle into data/raw
	bash scripts/download_data.sh

sample:          ## generate a synthetic sample (no Kaggle needed)
	$(PY) -m fraud.synthetic --rows 30000 --out data/sample/transactions.csv

train:           ## train on the real data, log to MLflow
	$(PY) -m fraud.train --data data/raw --model-path models/model.joblib

train-sample:    ## train on the synthetic sample
	$(PY) -m fraud.train --data data/sample/transactions.csv --model-path models/model.joblib

gate:            ## quality gate on the trained model
	$(PY) -m fraud.evaluate --metadata models/model.json

serve:           ## run the API at http://localhost:8000/docs
	uvicorn app.main:app --reload --port 8000

test:            ## run the test suite
	pytest -q

lint:            ## static checks
	ruff check . && ruff format --check .

format:          ## auto-format the code
	ruff format . && ruff check --fix .

replay:          ## send the newest transactions to the running API
	$(PY) scripts/replay.py --data data/raw --url http://localhost:8000 --n 2000

drift:           ## drift report: training data vs requests the API logged
	$(PY) -m fraud.monitor --data data/raw --current-logs logs/predictions.jsonl

mlflow-ui:       ## browse experiments at http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker-build:    ## build the API image
	docker build -t fraud-detection-api .

docker-run:      ## run the API image
	docker run --rm -p 8000:8000 fraud-detection-api
