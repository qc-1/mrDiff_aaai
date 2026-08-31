#!/usr/bin/env python3
"""Run anchored Residual Safe-ASG sanity experiments."""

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
RESULTS_CSV = ROOT / "results" / "residual_safe_asg_univariate.csv"
LOG_DIR = ROOT / "logs" / "residual_safe_asg"

ALPHA = 0.25
RHOS = (0.25, 0.5, 1.0)
RESIDUAL_LAMBDAS = (0.1, 0.25, 0.5)

CSV_FIELDS = [
    "timestamp", "dataset_name", "dataset_arg", "mode", "use_asg", "asg_mode",
    "spectral_alpha", "spectral_rho", "residual_lambda", "num_refine", "lambda_gate",
    "seq_len", "label_len", "pred_len", "smoothed_factors", "batch_size",
    "tag", "setting", "status",
    "best_vali_mse", "vali_mae_at_best_mse", "test_mae_mse_selected", "test_mse_mse_selected",
    "best_vali_mae", "vali_mse_at_best_mae", "test_mae_mae_selected", "test_mse_mae_selected",
    "oracle_test_mae", "oracle_test_mse", "gpu", "log_path", "mae_eval_log_path", "gate_weights_path",
]

VALI_PAIR_RE = re.compile(
    r"Vali Loss:\s*([\d.eE+-]+)(?:\s+Vali MSE:\s*[\d.eE+-]+)?\s+Vali MAE:\s*([\d.eE+-]+)"
)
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

V2_BEST_REFINE = {"ETTh1": 2, "ETTm1": 0, "Weather": 1, "Caiso": 0}


def value_tag(value: float) -> str:
    return str(value).replace(".", "p")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def row_key(row: dict[str, str]) -> tuple[str, float, float, float]:
    return (
        row["dataset_name"],
        float(row["spectral_rho"]),
        float(row["residual_lambda"]),
        float(row["spectral_alpha"]),
    )


def existing_keys() -> set[tuple[str, float, float, float]]:
    return {row_key(r) for r in read_rows(RESULTS_CSV) if r.get("status") == "success"}


def parse_train_log(log_path: Path) -> tuple[dict[str, float | None], str | None]:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    pairs = [(float(m), float(a)) for m, a in VALI_PAIR_RE.findall(text)]
    metrics = [(float(a), float(b)) for a, b in METRIC_RE.findall(text)]
    setting_match = SETTING_RE.search(text)
    if pairs:
        mse_idx = min(range(len(pairs)), key=lambda i: pairs[i][0])
        mae_idx = min(range(len(pairs)), key=lambda i: pairs[i][1])
        stats = {
            "best_vali_mse": pairs[mse_idx][0],
            "vali_mae_at_best_mse": pairs[mse_idx][1],
            "best_vali_mae": pairs[mae_idx][1],
            "vali_mse_at_best_mae": pairs[mae_idx][0],
            "test_mae_mse_selected": metrics[-1][0] if metrics else None,
            "test_mse_mse_selected": metrics[-1][1] if metrics else None,
        }
    else:
        vali = [float(x) for x in VALI_RE.findall(text)]
        stats = {
            "best_vali_mse": min(vali) if vali else None,
            "vali_mae_at_best_mse": None,
            "best_vali_mae": None,
            "vali_mse_at_best_mae": None,
            "test_mae_mse_selected": metrics[-1][0] if metrics else None,
            "test_mse_mse_selected": metrics[-1][1] if metrics else None,
        }
    return stats, setting_match.group(1) if setting_match else None


def parse_metrics(log_path: Path) -> tuple[float | None, float | None]:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    metrics = [(float(a), float(b)) for a, b in METRIC_RE.findall(text)]
    if not metrics:
        return None, None
    return metrics[-1]


def append_row(row: dict, lock: Lock) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        write_header = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
        with RESULTS_CSV.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def build_command(ds, num_refine, rho, residual_lambda, args, batch_size, tag, evaluate=False, checkpoint="checkpoint.pth"):
    cmd = [
        sys.executable, "-u", "iclr24_main_default.py",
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
        "--asg_mode", "residual_safe",
        "--spectral_alpha", str(ALPHA),
        "--spectral_rho", str(rho),
        "--residual_lambda", str(residual_lambda),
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
    if evaluate:
        cmd.extend(["--evaluate", "True", "--test_checkpoint", checkpoint])
    return cmd


def run_job(ds: DatasetConfig, rho: float, residual_lambda: float, gpu_queue: Queue, args, lock: Lock) -> str:
    gpu = gpu_queue.get()
    try:
        return _run_job_on_gpu(ds, rho, residual_lambda, gpu, args, lock)
    finally:
        gpu_queue.put(gpu)


def _run_job_on_gpu(ds: DatasetConfig, rho: float, residual_lambda: float, gpu: int, args, lock: Lock) -> str:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    num_refine = V2_BEST_REFINE[ds.name]
    tag = f"residual_safe_asg_{ds.name}_R{num_refine}_a{value_tag(ALPHA)}_r{value_tag(rho)}_rl{value_tag(residual_lambda)}"
    log_path = LOG_DIR / f"{ds.name}_residual_safe_R{num_refine}_a{value_tag(ALPHA)}_r{value_tag(rho)}_rl{value_tag(residual_lambda)}.log"
    mae_eval_log = LOG_DIR / f"{ds.name}_residual_safe_R{num_refine}_a{value_tag(ALPHA)}_r{value_tag(rho)}_rl{value_tag(residual_lambda)}_mae_selected_eval.log"

    if args.dry_run:
        cmd = build_command(ds, num_refine, rho, residual_lambda, args, ds.batch_size, tag)
        return f"[dry-run] gpu={gpu} log={log_path.relative_to(ROOT)} cmd={' '.join(cmd)}"

    stats, setting = parse_train_log(log_path)
    mae_test_mae, mae_test_mse = parse_metrics(mae_eval_log)
    if stats.get("test_mae_mse_selected") is not None and mae_test_mae is not None:
        append_row(make_row(ds, rho, residual_lambda, num_refine, tag, setting, stats, mae_test_mae, mae_test_mse, "success", gpu, log_path, mae_eval_log), lock)
        return f"[skip] {ds.name} residual_safe rho={rho} lambda={residual_lambda}"

    current_bs = ds.batch_size
    status = "failed"
    while current_bs >= args.min_batch_size:
        cmd = build_command(ds, num_refine, rho, residual_lambda, args, current_bs, tag)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("w") as log_f:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)

        stats, setting = parse_train_log(log_path)
        if proc.returncode == 0 and stats.get("test_mae_mse_selected") is not None:
            status = "success"
            break

        text = log_path.read_text(errors="ignore") if log_path.exists() else ""
        if "CUDA out of memory" in text and current_bs > args.min_batch_size:
            current_bs = max(args.min_batch_size, current_bs // 2)
            with log_path.open("a") as log_f:
                log_f.write(f"\n[Residual Safe-ASG runner] OOM retry with batch_size={current_bs}\n")
            continue
        status = "failed"
        break

    mae_test_mae = mae_test_mse = None
    if status == "success" and setting:
        eval_cmd = build_command(ds, num_refine, rho, residual_lambda, args, current_bs, tag, evaluate=True, checkpoint="checkpoint_vali_mae.pth")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        with mae_eval_log.open("w") as log_f:
            proc = subprocess.run(eval_cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        mae_test_mae, mae_test_mse = parse_metrics(mae_eval_log)
        if proc.returncode != 0 or mae_test_mae is None:
            status = "failed"

    append_row(make_row(ds, rho, residual_lambda, num_refine, tag, setting, stats, mae_test_mae, mae_test_mse, status, gpu, log_path, mae_eval_log, current_bs), lock)
    return f"[{status}] {ds.name} residual_safe rho={rho} lambda={residual_lambda} gpu={gpu} mse_sel_mae={stats.get('test_mae_mse_selected')} mae_sel_mae={mae_test_mae}"


def make_row(ds, rho, residual_lambda, num_refine, tag, setting, stats, mae_test_mae, mae_test_mse, status, gpu, log_path, mae_eval_log, batch_size=None):
    gate_path = ""
    if setting:
        path = ROOT / "checkpoints" / setting / "spectral_gate_weights.csv"
        if path.exists():
            gate_path = str(path.relative_to(ROOT))
    mse_mae = stats.get("test_mae_mse_selected")
    mse_mse = stats.get("test_mse_mse_selected")
    candidates = [(mse_mae, mse_mse), (mae_test_mae, mae_test_mse)]
    valid = [(mae, mse) for mae, mse in candidates if mae is not None]
    oracle_mae, oracle_mse = min(valid, key=lambda x: x[0]) if valid else (None, None)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "mode": "residual_safe",
        "use_asg": True,
        "asg_mode": "residual_safe",
        "spectral_alpha": ALPHA,
        "spectral_rho": rho,
        "residual_lambda": residual_lambda,
        "num_refine": num_refine,
        "lambda_gate": 0.0,
        "seq_len": ds.seq_len,
        "label_len": ds.seq_len,
        "pred_len": ds.pred_len,
        "smoothed_factors": " ".join(str(x) for x in ds.factors),
        "batch_size": batch_size or ds.batch_size,
        "tag": tag,
        "setting": setting or "",
        "status": status,
        "best_vali_mse": stats.get("best_vali_mse"),
        "vali_mae_at_best_mse": stats.get("vali_mae_at_best_mse"),
        "test_mae_mse_selected": mse_mae,
        "test_mse_mse_selected": mse_mse,
        "best_vali_mae": stats.get("best_vali_mae"),
        "vali_mse_at_best_mae": stats.get("vali_mse_at_best_mae"),
        "test_mae_mae_selected": mae_test_mae,
        "test_mse_mae_selected": mae_test_mse,
        "oracle_test_mae": oracle_mae,
        "oracle_test_mse": oracle_mse,
        "gpu": gpu,
        "log_path": str(log_path.relative_to(ROOT)),
        "mae_eval_log_path": str(mae_eval_log.relative_to(ROOT)),
        "gate_weights_path": gate_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=[d.name for d in DATASETS])
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--lambda_gate", type=float, default=0.001)
    parser.add_argument("--test_batch_size", type=int, default=32)
    parser.add_argument("--min_batch_size", type=int, default=8)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    selected = [d for d in DATASETS if d.name in set(args.datasets)]
    keys = set() if args.rerun else existing_keys()
    jobs = []
    for ds in selected:
        for rho in RHOS:
            for residual_lambda in RESIDUAL_LAMBDAS:
                key = (ds.name, rho, residual_lambda, ALPHA)
                if key not in keys:
                    jobs.append((ds, rho, residual_lambda))

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    gpu_queue = Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)
    workers = min(args.workers, len(gpus), len(jobs)) if jobs else 0
    print(f"Residual Safe-ASG jobs: {len(jobs)} | workers={workers} | gpus={gpus}")
    print(f"Results: {RESULTS_CSV}")
    print(f"Logs: {LOG_DIR}")
    if not jobs:
        return 0
    if args.dry_run:
        for ds, rho, residual_lambda in jobs:
            print(_run_job_on_gpu(ds, rho, residual_lambda, gpus[0], args, Lock()))
        return 0

    lock = Lock()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_job, ds, rho, residual_lambda, gpu_queue, args, lock) for ds, rho, residual_lambda in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
