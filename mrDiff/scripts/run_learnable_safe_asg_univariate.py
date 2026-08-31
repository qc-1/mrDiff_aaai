#!/usr/bin/env python3
"""Run first-stage Learnable Safe-ASG sanity experiments."""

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
RESULTS_CSV = ROOT / "results" / "learnable_safe_asg_univariate.csv"
LOG_DIR = ROOT / "logs" / "learnable_safe_asg"

CSV_FIELDS = [
    "timestamp",
    "dataset_name",
    "dataset_arg",
    "mode",
    "use_asg",
    "asg_mode",
    "spectral_alpha",
    "rho_init",
    "num_refine",
    "lambda_gate",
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
    "gate_weights_path",
    "rho_values_path",
    "rho_mean",
    "rho_std",
    "rho_min",
    "rho_max",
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
    DatasetConfig("ETTh1", "ETTh1", 720, 168, 64, (5, 25, 51, 201)),
    DatasetConfig("ETTm1", "ETTm1", 1440, 192, 64, (25, 51, 201)),
    DatasetConfig("Weather", "autoformer_weather", 720, 672, 32, (25, 51, 201)),
    DatasetConfig("Caiso", "caiso", 720, 720, 32, (25, 51, 201)),
]

V2_BEST_REFINE = {
    "ETTh1": 2,
    "ETTm1": 0,
    "Weather": 1,
    "Caiso": 0,
}


def value_tag(value: float) -> str:
    return str(value).replace(".", "p")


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


def rho_stats(path: Path) -> tuple[str, str, str, str]:
    if not path.exists():
        return "", "", "", ""
    with path.open(newline="") as f:
        values = [float(row["rho_value"]) for row in csv.DictReader(f) if row.get("rho_value")]
    if not values:
        return "", "", "", ""
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return f"{mean:.6f}", f"{var ** 0.5:.6f}", f"{min(values):.6f}", f"{max(values):.6f}"


def append_row(row: dict, lock: Lock) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        write_header = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
        with RESULTS_CSV.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def already_recorded(name: str, num_refine: int, spectral_alpha: float, rho_init: float) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with RESULTS_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["dataset_name"] == name
                and int(row["num_refine"]) == num_refine
                and float(row.get("spectral_alpha") or 0.0) == spectral_alpha
                and float(row.get("rho_init") or 0.0) == rho_init
                and row["status"] in {"success", "skipped"}
            ):
                return True
    return False


def run_job(ds: DatasetConfig, num_refine: int, spectral_alpha: float, rho_init: float, gpu_queue: Queue, args, lock: Lock) -> str:
    gpu = gpu_queue.get()
    try:
        return _run_job_on_gpu(ds, num_refine, spectral_alpha, rho_init, gpu, args, lock)
    finally:
        gpu_queue.put(gpu)


def _run_job_on_gpu(ds: DatasetConfig, num_refine: int, spectral_alpha: float, rho_init: float, gpu: int, args, lock: Lock) -> str:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"learnable_safe_asg_{ds.name}_R{num_refine}_a{value_tag(spectral_alpha)}_rhoinit{value_tag(rho_init)}"
    log_path = LOG_DIR / f"{ds.name}_learnable_safe_R{num_refine}_a{value_tag(spectral_alpha)}_rhoinit{value_tag(rho_init)}.log"

    cmd = build_command(ds, num_refine, spectral_alpha, rho_init, args, ds.batch_size, tag)
    if args.dry_run:
        return f"[dry-run] gpu={gpu} log={log_path.relative_to(ROOT)} cmd={' '.join(cmd)}"

    best_vali, test_mae, test_mse, setting = parse_log(log_path)
    if test_mae is not None:
        append_row(make_row(ds, spectral_alpha, rho_init, num_refine, tag, setting, best_vali, test_mae, test_mse, "skipped", gpu, log_path), lock)
        return f"[skip] {ds.name} learnable_safe R={num_refine} alpha={spectral_alpha} rho_init={rho_init}"

    current_bs = ds.batch_size
    status = "failed"
    while current_bs >= args.min_batch_size:
        cmd = build_command(ds, num_refine, spectral_alpha, rho_init, args, current_bs, tag)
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
                log_f.write(f"\n[Learnable Safe-ASG runner] OOM retry with batch_size={current_bs}\n")
            continue
        status = "failed"
        break

    append_row(make_row(ds, spectral_alpha, rho_init, num_refine, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path, current_bs), lock)
    return f"[{status}] {ds.name} learnable_safe R={num_refine} alpha={spectral_alpha} rho_init={rho_init} gpu={gpu} mae={test_mae}"


def build_command(ds, num_refine, spectral_alpha, rho_init, args, batch_size, tag):
    return [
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
        "--use_asr_v3", "False",
        "--use_asg", "True",
        "--asg_mode", "learnable_safe",
        "--spectral_alpha", str(spectral_alpha),
        "--rho_init", str(rho_init),
        "--lambda_gate", str(args.lambda_gate),
        "--train_epochs", str(args.epochs),
        "--batch_size", str(batch_size),
        "--test_batch_size", str(args.test_batch_size),
        "--learning_rate", str(args.learning_rate),
        "--patience", str(args.patience),
        "--gpu", "0",
        "--save_test_artifacts", "False",
        "--tag", tag,
    ]


def make_row(ds, spectral_alpha, rho_init, num_refine, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path, batch_size=None):
    gate_path = ""
    rho_path = ""
    rho_mean = rho_std = rho_min = rho_max = ""
    if setting:
        checkpoint_dir = ROOT / "checkpoints" / setting
        gate_file = checkpoint_dir / "spectral_gate_weights.csv"
        rho_file = checkpoint_dir / "rho_values.csv"
        if gate_file.exists():
            gate_path = str(gate_file.relative_to(ROOT))
        if rho_file.exists():
            rho_path = str(rho_file.relative_to(ROOT))
            rho_mean, rho_std, rho_min, rho_max = rho_stats(rho_file)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "mode": "learnable_safe",
        "use_asg": True,
        "asg_mode": "learnable_safe",
        "spectral_alpha": spectral_alpha,
        "rho_init": rho_init,
        "num_refine": num_refine,
        "lambda_gate": 0.0,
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
        "gate_weights_path": gate_path,
        "rho_values_path": rho_path,
        "rho_mean": rho_mean,
        "rho_std": rho_std,
        "rho_min": rho_min,
        "rho_max": rho_max,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,4")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--test_batch_size", type=int, default=32)
    parser.add_argument("--min_batch_size", type=int, default=4)
    parser.add_argument("--dataset", choices=[d.name for d in DATASETS], default=None)
    parser.add_argument("--num_refine", type=int, choices=[0, 1, 2], default=None)
    parser.add_argument("--spectral_alpha", type=float, default=0.25)
    parser.add_argument("--rho_init", type=float, default=0.25)
    parser.add_argument("--lambda_gate", type=float, default=0.001)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    datasets = [d for d in DATASETS if args.dataset is None or d.name == args.dataset]

    jobs = []
    for d in datasets:
        refines = [args.num_refine] if args.num_refine is not None else [V2_BEST_REFINE[d.name]]
        for num_refine in refines:
            jobs.append((d, num_refine, args.spectral_alpha, args.rho_init))
    if not args.rerun:
        jobs = [(d, r, a, ri) for d, r, a, ri in jobs if not already_recorded(d.name, r, a, ri)]

    print(f"Learnable Safe-ASG jobs: {len(jobs)} | workers={args.workers} | gpus={gpus}")
    print(f"Results: {RESULTS_CSV}")
    print(f"Logs: {LOG_DIR}")

    lock = Lock()
    gpu_queue = Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)

    max_workers = min(args.workers, len(gpus), len(jobs) or 1)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_job, ds, r, a, ri, gpu_queue, args, lock) for ds, r, a, ri in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
