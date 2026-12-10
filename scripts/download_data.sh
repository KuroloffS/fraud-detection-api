#!/usr/bin/env bash
# Download the Sparkov credit card transactions dataset (CC0) from Kaggle.
# Needs the Kaggle CLI (`pip install kaggle`) and an API token in ~/.kaggle/kaggle.json
# (Kaggle -> Settings -> API -> Create New Token).
set -euo pipefail

mkdir -p data/raw
kaggle datasets download -d kartik2112/fraud-detection -p data/raw --unzip
ls -lh data/raw
