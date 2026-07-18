#!/usr/bin/env bash
# Paper-protocol grid search with parallel workers (L -> S -> multivariate)
#
# Usage (from mrDiff/):
#   WORKERS=3 nohup bash scripts/run_grid_search.sh > logs/grid_master.log 2>&1 &
#   tail -f logs/grid_master.log
#
# Resume after pause: same command (skips completed checkpoints / CSV rows)

set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate timediff
export PYTHONUNBUFFERED=1

WORKERS="${WORKERS:-3}"
PIPELINE="${PIPELINE:-1}"

mkdir -p logs/grid/L logs/grid/S logs/grid/M results

echo "=== mr-Diff grid search (parallel) ==="
echo "Root: ${ROOT}"
echo "Workers: ${WORKERS}"
echo "Pipeline: ${PIPELINE}"
echo "Started: $(date)"

ARGS=(--phase all --workers "${WORKERS}")
if [ "${PIPELINE}" = "1" ]; then
  ARGS+=(--pipeline)
fi

python -u scripts/run_grid_search.py "${ARGS[@]}" "$@"

echo "=== Summarizing ==="
python -u scripts/summarize_grid.py

echo "=== Finished: $(date) ==="
