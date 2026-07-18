#!/usr/bin/env bash
# Phase S only (skip multivariate Phase M)
set -u
cd "$(dirname "$0")/.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate timediff
export PYTHONUNBUFFERED=1

WORKERS="${WORKERS:-3}"
mkdir -p logs/grid/S results

echo "=== mr-Diff Phase S only (no Phase M) ==="
echo "Workers: ${WORKERS}"
echo "Started: $(date)"

python -u scripts/run_grid_search.py --phase S --workers "${WORKERS}" "$@"

echo "=== Summarizing ==="
python -u scripts/summarize_grid.py

echo "=== Phase S finished: $(date) ==="
