#!/usr/bin/env python3
"""Run missing fixed Safe-ASG grid rows and reuse existing v6/Safe-ASG rows."""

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
RESULTS_CSV = ROOT / "results" / "fixed_safe_asg_grid.csv"
SAFE_CSV = ROOT / "results" / "safe_asg_univariate.csv"
V6_CSV = ROOT / "results" / "asg_v6_univariate.csv"
LOG_DIR = ROOT / "logs" / "fixed_safe_asg_grid"

ALPHAS = (0.1, 0.25, 0.5)
RHOS = (0.1, 0.25, 0.5, 1.0)

CSV_FIELDS = [
    "timestamp", "dataset_name", "dataset_arg", "mode", "use_asg", "asg_mode",
    "spectral_alpha", "spectral_rho", "num_refine", "lambda_gate",
    "seq_len", "label_len", "pred_len", "smoothed_factors", "batch_size",
    "tag", "setting", "status", "source", "source_csv",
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


def ok(row: dict[str, str]) -> bool:
    return row.get("status") in {"success", "skipped", "reused"} and bool(row.get("test_mae") or row.get("test_mae_mse_selected"))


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


def row_key(row: dict[str, str]) -> tuple[str, float, float]:
    return (row["dataset_name"], float(row["spectral_alpha"]), float(row["spectral_rho"]))


def append_row(row: dict, lock: Lock) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        write_header = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
        with RESULTS_CSV.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def existing_keys() -> set[tuple[str, float, float]]:
    return {row_key(r) for r in read_rows(RESULTS_CSV) if r.get("status") in {"success", "reused"}}


def find_reuse(ds: DatasetConfig, alpha: float, rho: float) -> tuple[dict[str, str] | None, str, Path | None]:
    if abs(alpha - 0.25) < 1e-12 and rho in {0.1, 0.25, 0.5}:
        for row in read_rows(SAFE_CSV):
            if row.get("dataset_name") == ds.name and row.get("mode") == "safe":
                if abs(float(row.get("spectral_alpha") or 0.0) - alpha) < 1e-12 and abs(float(row.get("spectral_rho") or 0.0) - rho) < 1e-12:
                    return row, "safe_asg", SAFE_CSV
    if abs(rho - 1.0) < 1e-12 and alpha in {0.25, 0.5}:
        for row in read_rows(V6_CSV):
            if row.get("dataset_name") == ds.name and row.get("mode") == "normalized_reweight":
                if abs(float(row.get("spectral_alpha") or 0.0) - alpha) < 1e-12:
                    return row, "asg_v6_normalized_reweight", V6_CSV
    return None, "", None


def make_reuse_row(ds: DatasetConfig, alpha: float, rho: float, source_row: dict[str, str], source: str, source_csv: Path) -> dict:
    checkpoint = ROOT / "checkpoints" / source_row.get("setting", "") / "checkpoint.pth"
    status = "reused" if checkpoint.exists() else "missing_checkpoint"
    test_mae = source_row.get("test_mae", "")
    test_mse = source_row.get("test_mse", "")
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "mode": "fixed_safe_grid",
        "use_asg": True,
        "asg_mode": "safe",
        "spectral_alpha": alpha,
        "spectral_rho": rho,
        "num_refine": V2_BEST_REFINE[ds.name],
        "lambda_gate": 0.0,
        "seq_len": ds.seq_len,
        "label_len": ds.seq_len,
        "pred_len": ds.pred_len,
        "smoothed_factors": " ".join(str(x) for x in ds.factors),
        "batch_size": source_row.get("batch_size") or ds.batch_size,
        "tag": source_row.get("tag", ""),
        "setting": source_row.get("setting", ""),
        "status": status,
        "source": source,
        "source_csv": str(source_csv.relative_to(ROOT)),
        "best_vali_mse": source_row.get("best_vali_mse", ""),
        "test_mae_mse_selected": test_mae,
        "test_mse_mse_selected": test_mse,
        "oracle_test_mae": test_mae,
        "oracle_test_mse": test_mse,
        "log_path": source_row.get("log_path", ""),
        "gate_weights_path": source_row.get("gate_weights_path", ""),
    }


def seed_reused_rows(lock: Lock, rerun_reuse: bool = False) -> None:
    keys = existing_keys()
    for ds in DATASETS:
        for alpha in ALPHAS:
            for rho in RHOS:
                key = (ds.name, alpha, rho)
                if key in keys and not rerun_reuse:
                    continue
                source_row, source, source_csv = find_reuse(ds, alpha, rho)
                if source_row and source_csv:
                    append_row(make_reuse_row(ds, alpha, rho, source_row, source, source_csv), lock)


def build_command(ds, num_refine, alpha, rho, args, batch_size, tag, evaluate=False, checkpoint="checkpoint.pth"):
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
        "--asg_mode", "safe",
        "--spectral_alpha", str(alpha),
        "--spectral_rho", str(rho),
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


def run_job(ds: DatasetConfig, alpha: float, rho: float, gpu_queue: Queue, args, lock: Lock) -> str:
    gpu = gpu_queue.get()
    try:
        return _run_job_on_gpu(ds, alpha, rho, gpu, args, lock)
    finally:
        gpu_queue.put(gpu)


def _run_job_on_gpu(ds: DatasetConfig, alpha: float, rho: float, gpu: int, args, lock: Lock) -> str:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    num_refine = V2_BEST_REFINE[ds.name]
    tag = f"fixed_safe_grid_{ds.name}_R{num_refine}_a{value_tag(alpha)}_r{value_tag(rho)}"
    log_path = LOG_DIR / f"{ds.name}_safe_R{num_refine}_a{value_tag(alpha)}_r{value_tag(rho)}.log"
    mae_eval_log = LOG_DIR / f"{ds.name}_safe_R{num_refine}_a{value_tag(alpha)}_r{value_tag(rho)}_mae_selected_eval.log"

    if args.dry_run:
        cmd = build_command(ds, num_refine, alpha, rho, args, ds.batch_size, tag)
        return f"[dry-run] gpu={gpu} log={log_path.relative_to(ROOT)} cmd={' '.join(cmd)}"

    current_bs = ds.batch_size
    status = "failed"
    while current_bs >= args.min_batch_size:
        cmd = build_command(ds, num_refine, alpha, rho, args, current_bs, tag)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("w") as log_f:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        stats, setting = parse_train_log(log_path)
        if proc.returncode == 0 and stats["test_mae_mse_selected"] is not None:
            status = "success"
            break
        text = log_path.read_text(errors="ignore") if log_path.exists() else ""
        if "CUDA out of memory" in text and current_bs > args.min_batch_size:
            current_bs = max(args.min_batch_size, current_bs // 2)
            with log_path.open("a") as log_f:
                log_f.write(f"\n[Fixed Safe-ASG grid runner] OOM retry with batch_size={current_bs}\n")
            continue
        status = "failed"
        break

    stats, setting = parse_train_log(log_path)
    mae_test_mae = mae_test_mse = None
    if status == "success" and setting:
        checkpoint = ROOT / "checkpoints" / setting / "checkpoint_vali_mae.pth"
        if checkpoint.exists():
            eval_cmd = build_command(ds, num_refine, alpha, rho, args, current_bs, tag, evaluate=True, checkpoint="checkpoint_vali_mae.pth")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONUNBUFFERED"] = "1"
            with mae_eval_log.open("w") as log_f:
                subprocess.run(eval_cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            mae_test_mae, mae_test_mse = parse_metrics(mae_eval_log)

    append_row(make_run_row(ds, alpha, rho, num_refine, tag, setting, stats, status, gpu, log_path, mae_eval_log, current_bs, mae_test_mae, mae_test_mse), lock)
    return f"[{status}] {ds.name} safe alpha={alpha} rho={rho} gpu={gpu} mse_sel_mae={stats.get('test_mae_mse_selected')} mae_sel_mae={mae_test_mae}"


def make_run_row(ds, alpha, rho, num_refine, tag, setting, stats, status, gpu, log_path, mae_eval_log, batch_size, mae_test_mae, mae_test_mse):
    gate_path = ""
    if setting:
        path = ROOT / "checkpoints" / setting / "spectral_gate_weights.csv"
        if path.exists():
            gate_path = str(path.relative_to(ROOT))
    oracle_pairs = [
        (stats.get("test_mae_mse_selected"), stats.get("test_mse_mse_selected")),
        (mae_test_mae, mae_test_mse),
    ]
    oracle_pairs = [(a, b) for a, b in oracle_pairs if a is not None]
    oracle_mae, oracle_mse = min(oracle_pairs, key=lambda x: x[0]) if oracle_pairs else (None, None)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "mode": "fixed_safe_grid",
        "use_asg": True,
        "asg_mode": "safe",
        "spectral_alpha": alpha,
        "spectral_rho": rho,
        "num_refine": num_refine,
        "lambda_gate": 0.0,
        "seq_len": ds.seq_len,
        "label_len": ds.seq_len,
        "pred_len": ds.pred_len,
        "smoothed_factors": " ".join(str(x) for x in ds.factors),
        "batch_size": batch_size,
        "tag": tag,
        "setting": setting or "",
        "status": status,
        "source": "new_grid",
        "source_csv": "",
        "best_vali_mse": fmt(stats.get("best_vali_mse"), 6),
        "vali_mae_at_best_mse": fmt(stats.get("vali_mae_at_best_mse"), 6),
        "test_mae_mse_selected": fmt(stats.get("test_mae_mse_selected"), 6),
        "test_mse_mse_selected": fmt(stats.get("test_mse_mse_selected"), 6),
        "best_vali_mae": fmt(stats.get("best_vali_mae"), 6),
        "vali_mse_at_best_mae": fmt(stats.get("vali_mse_at_best_mae"), 6),
        "test_mae_mae_selected": fmt(mae_test_mae, 6),
        "test_mse_mae_selected": fmt(mae_test_mse, 6),
        "oracle_test_mae": fmt(oracle_mae, 6),
        "oracle_test_mse": fmt(oracle_mse, 6),
        "gpu": gpu,
        "log_path": str(log_path.relative_to(ROOT)),
        "mae_eval_log_path": str(mae_eval_log.relative_to(ROOT)) if mae_eval_log.exists() else "",
        "gate_weights_path": gate_path,
    }


def fmt(value, digits: int = 6) -> str:
    if value is None or value == "":
        return ""
    return f"{float(value):.{digits}f}"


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
    parser.add_argument("--lambda_gate", type=float, default=0.001)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--rerun_reuse", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    lock = Lock()
    if not args.dry_run:
        seed_reused_rows(lock, rerun_reuse=args.rerun_reuse)

    keys = set() if args.rerun else existing_keys()
    datasets = [d for d in DATASETS if args.dataset is None or d.name == args.dataset]
    jobs = []
    for ds in datasets:
        for alpha in ALPHAS:
            for rho in RHOS:
                source_row, _, _ = find_reuse(ds, alpha, rho)
                if source_row and not args.rerun:
                    continue
                if (ds.name, alpha, rho) not in keys:
                    jobs.append((ds, alpha, rho))

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    print(f"Fixed Safe-ASG grid jobs: {len(jobs)} | workers={args.workers} | gpus={gpus}")
    print(f"Results: {RESULTS_CSV}")
    print(f"Logs: {LOG_DIR}")

    gpu_queue = Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)
    max_workers = min(args.workers, len(gpus), len(jobs) or 1)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_job, ds, alpha, rho, gpu_queue, args, lock) for ds, alpha, rho in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
