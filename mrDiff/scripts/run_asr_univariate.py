#!/usr/bin/env python3
"""Run ASR-Diff univariate K=1/2/3 experiments on multiple GPUs."""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Queue
from threading import Lock


ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = ROOT / "results" / "asr_univariate.csv"
LOG_DIR = ROOT / "logs" / "asr"

CSV_FIELDS = [
    "timestamp",
    "dataset_name",
    "dataset_arg",
    "k",
    "seq_len",
    "label_len",
    "pred_len",
    "batch_size",
    "tag",
    "setting",
    "best_vali_mse",
    "test_mae",
    "test_mse",
    "status",
    "gpu",
    "log_path",
]

VALI_RE = re.compile(r"Vali Loss:\s*([\d.eE+-]+)")
METRIC_RE = re.compile(r"mae:\s*([\d.eE+-]+),\s*mse:\s*([\d.eE+-]+)")
SETTING_RE = re.compile(r">>>>>>>start training : (.+?)>")


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    dataset: str
    seq_len: int
    pred_len: int
    batch_size: int


DATASETS = [
    DatasetConfig("Exchange", "autoformer_exchange", 96, 14, 64),
    DatasetConfig("ETTh1", "ETTh1", 720, 168, 64),
    DatasetConfig("ETTm1", "ETTm1", 1440, 192, 64),
    DatasetConfig("Electricity", "autoformer_ECL", 720, 168, 64),
    DatasetConfig("Traffic", "autoformer_traffic", 1440, 168, 64),
    DatasetConfig("Wind", "autoformer_wind", 720, 192, 64),
    DatasetConfig("Weather", "autoformer_weather", 720, 672, 32),
    DatasetConfig("Caiso", "caiso", 720, 720, 32),
    DatasetConfig("NorPool", "production", 1440, 720, 32),
]


def parse_log(log_path: Path) -> tuple[float | None, float | None, float | None, str | None]:
    if not log_path.exists():
        return None, None, None, None
    text = log_path.read_text(errors="ignore")
    vali = [float(x) for x in VALI_RE.findall(text)]
    metrics = [(float(a), float(b)) for a, b in METRIC_RE.findall(text)]
    setting_match = SETTING_RE.search(text)
    return (
        min(vali) if vali else None,
        metrics[-1][0] if metrics else None,
        metrics[-1][1] if metrics else None,
        setting_match.group(1) if setting_match else None,
    )


def append_row(row: dict, lock: Lock) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        write_header = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
        with RESULTS_CSV.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def already_recorded(name: str, k: int) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with RESULTS_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset_name"] == name and int(row["k"]) == k and row["status"] in {"success", "skipped"}:
                return True
    return False


def run_job(ds: DatasetConfig, k: int, gpu_queue: Queue, args, lock: Lock) -> str:
    gpu = gpu_queue.get()
    try:
        return _run_job_on_gpu(ds, k, gpu, args, lock)
    finally:
        gpu_queue.put(gpu)


def _run_job_on_gpu(ds: DatasetConfig, k: int, gpu: int, args, lock: Lock) -> str:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"asr_{ds.name}_K{k}"
    log_path = LOG_DIR / f"{ds.name}_K{k}.log"

    best_vali, test_mae, test_mse, setting = parse_log(log_path)
    if test_mae is not None:
        status = "skipped"
        append_row(make_row(ds, k, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path), lock)
        return f"[skip] {ds.name} K={k}"

    current_bs = ds.batch_size
    status = "failed"
    while current_bs >= args.min_batch_size:
        cmd = [
            sys.executable,
            "-u",
            "iclr24_main_default.py",
            "--dataset", ds.dataset,
            "--features", "S",
            "--seq_len", str(ds.seq_len),
            "--label_len", str(ds.seq_len),
            "--pred_len", str(ds.pred_len),
            "--smoothed_factors", "5", "25", "51",
            "--use_asr", "True",
            "--num_stages", str(k),
            "--train_epochs", str(args.epochs),
            "--batch_size", str(current_bs),
            "--test_batch_size", str(args.test_batch_size),
            "--learning_rate", str(args.learning_rate),
            "--patience", str(args.patience),
            "--gpu", "0",
            "--tag", tag,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("w") as log_f:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)

        best_vali, test_mae, test_mse, setting = parse_log(log_path)
        if proc.returncode == 0 and test_mae is not None:
            status = "success"
            break

        text = log_path.read_text(errors="ignore") if log_path.exists() else ""
        if "CUDA out of memory" in text and current_bs > args.min_batch_size:
            current_bs = max(args.min_batch_size, current_bs // 2)
            with log_path.open("a") as log_f:
                log_f.write(f"\n[ASR runner] OOM retry with batch_size={current_bs}\n")
            continue
        status = "failed"
        break

    append_row(make_row(ds, k, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path, current_bs), lock)
    return f"[{status}] {ds.name} K={k} gpu={gpu} mae={test_mae}"


def make_row(ds, k, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path, batch_size=None):
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "k": k,
        "seq_len": ds.seq_len,
        "label_len": ds.seq_len,
        "pred_len": ds.pred_len,
        "batch_size": batch_size or ds.batch_size,
        "tag": tag,
        "setting": setting or "",
        "best_vali_mse": f"{best_vali:.6f}" if best_vali is not None else "",
        "test_mae": f"{test_mae:.6f}" if test_mae is not None else "",
        "test_mse": f"{test_mse:.6f}" if test_mse is not None else "",
        "status": status,
        "gpu": gpu,
        "log_path": str(log_path.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="3,4,5")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--test_batch_size", type=int, default=32)
    parser.add_argument("--min_batch_size", type=int, default=4)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--k", type=int, choices=[1, 2, 3], default=None)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    datasets = [d for d in DATASETS if args.dataset is None or d.name == args.dataset]
    ks = [args.k] if args.k is not None else [1, 2, 3]
    jobs = [(d, k) for d in datasets for k in ks]
    if not args.rerun:
        jobs = [(d, k) for d, k in jobs if not already_recorded(d.name, k)]

    print(f"ASR jobs: {len(jobs)} | workers={args.workers} | gpus={gpus}")
    print(f"Results: {RESULTS_CSV}")
    print(f"Logs: {LOG_DIR}")

    lock = Lock()
    gpu_queue = Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)

    max_workers = min(args.workers, len(gpus), len(jobs) or 1)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = []
        for ds, k in jobs:
            futures.append(pool.submit(run_job, ds, k, gpu_queue, args, lock))
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
