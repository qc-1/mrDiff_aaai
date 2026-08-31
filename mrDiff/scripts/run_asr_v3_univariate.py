#!/usr/bin/env python3
"""Run ASR-Diff v3 frequency-aware residual-refinement experiments."""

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
RESULTS_CSV = ROOT / "results" / "asr_v3_univariate.csv"
LOG_DIR = ROOT / "logs" / "asr_v3"

CSV_FIELDS = [
    "timestamp",
    "dataset_name",
    "dataset_arg",
    "num_refine",
    "residual_energy_ratio",
    "seq_len",
    "label_len",
    "pred_len",
    "smoothed_factors",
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
    factors: tuple[int, ...]


DATASETS = [
    DatasetConfig("Exchange", "autoformer_exchange", 96, 14, 64, (51, 201)),
    DatasetConfig("ETTh1", "ETTh1", 720, 168, 64, (5, 25, 51, 201)),
    DatasetConfig("ETTm1", "ETTm1", 1440, 192, 64, (25, 51, 201)),
    DatasetConfig("Electricity", "autoformer_ECL", 720, 168, 64, (25, 51)),
    DatasetConfig("Traffic", "autoformer_traffic", 1440, 168, 64, (51, 201)),
    DatasetConfig("Wind", "autoformer_wind", 720, 192, 64, (5, 25, 51, 201)),
    DatasetConfig("Weather", "autoformer_weather", 720, 672, 32, (25, 51, 201)),
    DatasetConfig("Caiso", "caiso", 720, 720, 32, (25, 51, 201)),
    DatasetConfig("NorPool", "production", 1440, 720, 32, (25, 51, 201)),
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


def already_recorded(name: str, num_refine: int, residual_energy_ratio: float) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with RESULTS_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["dataset_name"] == name
                and int(row["num_refine"]) == num_refine
                and float(row["residual_energy_ratio"]) == residual_energy_ratio
                and row["status"] in {"success", "skipped"}
            ):
                return True
    return False


def run_job(ds: DatasetConfig, num_refine: int, residual_energy_ratio: float, gpu_queue: Queue, args, lock: Lock) -> str:
    gpu = gpu_queue.get()
    try:
        return _run_job_on_gpu(ds, num_refine, residual_energy_ratio, gpu, args, lock)
    finally:
        gpu_queue.put(gpu)


def _run_job_on_gpu(ds: DatasetConfig, num_refine: int, residual_energy_ratio: float, gpu: int, args, lock: Lock) -> str:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ratio_tag = str(residual_energy_ratio).replace(".", "p")
    tag = f"asr_v3_{ds.name}_R{num_refine}_E{ratio_tag}"
    log_path = LOG_DIR / f"{ds.name}_R{num_refine}_E{ratio_tag}.log"

    best_vali, test_mae, test_mse, setting = parse_log(log_path)
    if test_mae is not None:
        append_row(make_row(ds, num_refine, residual_energy_ratio, tag, setting, best_vali, test_mae, test_mse, "skipped", gpu, log_path), lock)
        return f"[skip] {ds.name} R={num_refine} E={residual_energy_ratio}"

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
            "--smoothed_factors", *[str(x) for x in ds.factors],
            "--use_asr", "True",
            "--num_refine", str(num_refine),
            "--use_asr_v3", "True",
            "--residual_energy_ratio", str(residual_energy_ratio),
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
                log_f.write(f"\n[ASR v3 runner] OOM retry with batch_size={current_bs}\n")
            continue
        status = "failed"
        break

    append_row(make_row(ds, num_refine, residual_energy_ratio, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path, current_bs), lock)
    return f"[{status}] {ds.name} R={num_refine} E={residual_energy_ratio} gpu={gpu} mae={test_mae}"


def make_row(ds, num_refine, residual_energy_ratio, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path, batch_size=None):
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "num_refine": num_refine,
        "residual_energy_ratio": residual_energy_ratio,
        "seq_len": ds.seq_len,
        "label_len": ds.seq_len,
        "pred_len": ds.pred_len,
        "smoothed_factors": " ".join(str(x) for x in ds.factors),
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
    parser.add_argument("--gpus", default="2,3,4,5")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--test_batch_size", type=int, default=32)
    parser.add_argument("--min_batch_size", type=int, default=4)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--num_refine", type=int, choices=[0, 1, 2], default=None)
    parser.add_argument("--residual_energy_ratio", type=float, choices=[0.5, 0.8, 0.9], default=None)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    datasets = [d for d in DATASETS if args.dataset is None or d.name == args.dataset]
    refines = [args.num_refine] if args.num_refine is not None else [0, 1, 2]
    ratios = [args.residual_energy_ratio] if args.residual_energy_ratio is not None else [0.5, 0.8, 0.9]
    jobs = [(d, r, e) for d in datasets for r in refines for e in ratios]
    if not args.rerun:
        jobs = [(d, r, e) for d, r, e in jobs if not already_recorded(d.name, r, e)]

    print(f"ASR v3 jobs: {len(jobs)} | workers={args.workers} | gpus={gpus}")
    print(f"Results: {RESULTS_CSV}")
    print(f"Logs: {LOG_DIR}")

    lock = Lock()
    gpu_queue = Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)

    max_workers = min(args.workers, len(gpus), len(jobs) or 1)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_job, ds, r, e, gpu_queue, args, lock) for ds, r, e in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
