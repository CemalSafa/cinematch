#!/usr/bin/env bash
# Full pipeline: download data -> ETL into PostgreSQL -> train + write back -> benchmark.
# Rebuilds the database from scratch, so it also resets anything changed in the app.
# On Windows, run it with Git Bash: bash scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python.exe; fi

echo "== 1/4 Download data"
bash scripts/download_data.sh
echo "== 2/4 Load data into PostgreSQL"
"$PY" -m src.load_data
echo "== 3/4 Train models and write results back"
"$PY" -m src.train
echo "== 4/4 Relational vs JSONB benchmark"
"$PY" -m src.benchmark
