#!/usr/bin/env bash
# Sequential full training for remaining 8 mr-Diff paper datasets.
# Run from mrDiff/: nohup bash scripts/train_remaining_8.sh > logs/queue_master.log 2>&1 &

set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate timediff
export PYTHONUNBUFFERED=1

mkdir -p logs
ERROR_LOG="logs/queue_errors.log"
: > "$ERROR_LOG"

COMMON=(
  --features S
  --seq_len 336
  --label_len 336
  --smoothed_factors 5 25 51
  --train_epochs 200
  --learning_rate 0.001
  --patience 10
  --gpu 0
)

run_train() {
  local name="$1"
  shift
  local log="logs/${name}_train.log"
  echo "========================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] START ${name}"
  echo "Log: ${log}"
  echo "========================================"

  if python -u iclr24_main_default.py "${COMMON[@]}" "$@" > "$log" 2>&1; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE ${name}"
  else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED ${name} (exit $?)" | tee -a "$ERROR_LOG"
    echo "  log: ${log}" >> "$ERROR_LOG"
  fi
}

echo "=== mr-Diff remaining 8 datasets ==="
echo "Root: ${ROOT}"
echo "Started: $(date)"

# Phase B: full training (short pred_len first)
run_train paper_exchange \
  --dataset autoformer_exchange \
  --pred_len 14 \
  --batch_size 64 \
  --tag paper_exchange

run_train paper_ettm1 \
  --dataset ETTm1 \
  --pred_len 192 \
  --batch_size 64 \
  --tag paper_ettm1

run_train paper_traffic \
  --dataset autoformer_traffic \
  --pred_len 168 \
  --batch_size 64 \
  --tag paper_traffic

run_train paper_ecl \
  --dataset autoformer_ECL \
  --pred_len 168 \
  --batch_size 64 \
  --tag paper_ecl

run_train paper_wind \
  --dataset autoformer_wind \
  --pred_len 192 \
  --batch_size 64 \
  --tag paper_wind

run_train paper_weather \
  --dataset autoformer_weather \
  --pred_len 672 \
  --batch_size 64 \
  --tag paper_weather

run_train paper_caiso \
  --dataset caiso \
  --pred_len 720 \
  --batch_size 32 \
  --tag paper_caiso

run_train paper_nordpool \
  --dataset production \
  --pred_len 720 \
  --batch_size 32 \
  --tag paper_nordpool

echo "=== All jobs finished: $(date) ==="
if [ -s "$ERROR_LOG" ]; then
  echo "Errors recorded in ${ERROR_LOG}"
  cat "$ERROR_LOG"
  exit 1
fi
echo "No errors."
