#!/usr/bin/env python3
"""Run and aggregate the final 9-dataset Residual Safe-ASG experiments."""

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
ASG_V4_CSV = ROOT / "results" / "asg_v4_univariate.csv"
RESIDUAL_CSV = ROOT / "results" / "residual_safe_asg_univariate.csv"
FINAL_CSV = ROOT / "results" / "final_9datasets_main.csv"
LOG_DIR = ROOT / "logs" / "final_9datasets"

ALPHA = 0.25
RHO = 0.25
RESIDUAL_LAMBDA = 0.10

FINAL_FIELDS = [
    "timestamp",
    "dataset",
    "method",
    "mae",
    "mse",
    "status",
    "source",
    "config",
    "dataset_arg",
    "num_refine",
    "seq_len",
    "label_len",
    "pred_len",
    "smoothed_factors",
    "batch_size",
    "setting",
    "log_path",
    "gate_weights_path",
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
    num_refine: int


DATASETS = [
    DatasetConfig("Exchange", "autoformer_exchange", 96, 14, 64, (51, 201), 1),
    DatasetConfig("ETTh1", "ETTh1", 720, 168, 64, (5, 25, 51, 201), 2),
    DatasetConfig("ETTm1", "ETTm1", 1440, 192, 64, (25, 51, 201), 0),
    DatasetConfig("Electricity", "autoformer_ECL", 720, 168, 64, (25, 51), 0),
    DatasetConfig("Traffic", "autoformer_traffic", 1440, 168, 64, (51, 201), 0),
    DatasetConfig("Wind", "autoformer_wind", 720, 192, 64, (5, 25, 51, 201), 0),
    DatasetConfig("Weather", "autoformer_weather", 720, 672, 32, (25, 51, 201), 1),
    DatasetConfig("Caiso", "caiso", 720, 720, 32, (25, 51, 201), 0),
    DatasetConfig("NorPool", "production", 1440, 720, 32, (25, 51, 201), 0),
]


def value_tag(value: float) -> str:
    return str(value).replace(".", "p")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ok(row: dict[str, str]) -> bool:
    return row.get("status") in {"success", "skipped", "reused"}


def as_float(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key)
    if raw in {None, ""}:
        return None
    return float(raw)


def parse_train_log(log_path: Path) -> tuple[dict[str, float | None], str | None]:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    pairs = [(float(m), float(a)) for m, a in VALI_PAIR_RE.findall(text)]
    vali = [float(x) for x in VALI_RE.findall(text)]
    metrics = [(float(a), float(b)) for a, b in METRIC_RE.findall(text)]
    setting_match = SETTING_RE.search(text)
    if pairs:
        mse_idx = min(range(len(pairs)), key=lambda i: pairs[i][0])
        best_vali_mse = pairs[mse_idx][0]
        vali_mae_at_best_mse = pairs[mse_idx][1]
    else:
        best_vali_mse = min(vali) if vali else None
        vali_mae_at_best_mse = None
    return (
        {
            "best_vali_mse": best_vali_mse,
            "vali_mae_at_best_mse": vali_mae_at_best_mse,
            "test_mae": metrics[-1][0] if metrics else None,
            "test_mse": metrics[-1][1] if metrics else None,
        },
        setting_match.group(1) if setting_match else None,
    )


def residual_config() -> str:
    return f"alpha={ALPHA}, rho={RHO}, residual_lambda={RESIDUAL_LAMBDA}"


def row_matches_final_residual(row: dict[str, str], ds: DatasetConfig) -> bool:
    if not ok(row) or row.get("dataset_name") != ds.name:
        return False
    if row.get("asg_mode") != "residual_safe":
        return False
    return (
        float(row.get("spectral_alpha") or -1) == ALPHA
        and float(row.get("spectral_rho") or -1) == RHO
        and float(row.get("residual_lambda") or -1) == RESIDUAL_LAMBDA
        and int(row.get("num_refine") or -1) == ds.num_refine
    )


def existing_residual_row(ds: DatasetConfig) -> dict[str, str] | None:
    rows = [r for r in read_rows(RESIDUAL_CSV) if row_matches_final_residual(r, ds)]
    if rows:
        return rows[-1]
    log_path = final_log_path(ds)
    stats, setting = parse_train_log(log_path)
    if stats["test_mae"] is None:
        return None
    return make_residual_source_row(ds, stats, setting, "success", log_path, ds.batch_size)


def final_log_path(ds: DatasetConfig) -> Path:
    tag = final_tag(ds)
    return LOG_DIR / f"{tag}.log"


def final_tag(ds: DatasetConfig) -> str:
    return f"final_residual_safe_asg_{ds.name}_R{ds.num_refine}_a{value_tag(ALPHA)}_r{value_tag(RHO)}_rl{value_tag(RESIDUAL_LAMBDA)}"


def build_command(ds: DatasetConfig, args, batch_size: int) -> list[str]:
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
        "--num_refine", str(ds.num_refine),
        "--use_asr_v3", "False",
        "--use_asg", "True",
        "--asg_mode", "residual_safe",
        "--spectral_alpha", str(ALPHA),
        "--spectral_rho", str(RHO),
        "--residual_lambda", str(RESIDUAL_LAMBDA),
        "--lambda_gate", str(args.lambda_gate),
        "--train_epochs", str(args.epochs),
        "--batch_size", str(batch_size),
        "--test_batch_size", str(args.test_batch_size),
        "--learning_rate", str(args.learning_rate),
        "--patience", str(args.patience),
        "--gpu", "0",
        "--save_test_artifacts", "False",
        "--tag", final_tag(ds),
    ]


def make_residual_source_row(ds: DatasetConfig, stats: dict, setting: str | None, status: str, log_path: Path, batch_size: int) -> dict[str, str]:
    gate_path = ""
    if setting:
        path = ROOT / "checkpoints" / setting / "spectral_gate_weights.csv"
        if path.exists():
            gate_path = str(path.relative_to(ROOT))
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "mode": "residual_safe",
        "asg_mode": "residual_safe",
        "spectral_alpha": str(ALPHA),
        "spectral_rho": str(RHO),
        "residual_lambda": str(RESIDUAL_LAMBDA),
        "num_refine": str(ds.num_refine),
        "seq_len": str(ds.seq_len),
        "label_len": str(ds.seq_len),
        "pred_len": str(ds.pred_len),
        "smoothed_factors": " ".join(str(x) for x in ds.factors),
        "batch_size": str(batch_size),
        "tag": final_tag(ds),
        "setting": setting or "",
        "status": status,
        "test_mae_mse_selected": stats.get("test_mae"),
        "test_mse_mse_selected": stats.get("test_mse"),
        "log_path": str(log_path.relative_to(ROOT)),
        "gate_weights_path": gate_path,
    }


def run_job(ds: DatasetConfig, gpu_queue: Queue, args, lock: Lock) -> str:
    gpu = gpu_queue.get()
    try:
        return _run_job_on_gpu(ds, gpu, args, lock)
    finally:
        gpu_queue.put(gpu)


def _run_job_on_gpu(ds: DatasetConfig, gpu: int, args, lock: Lock) -> str:
    if not args.rerun and existing_residual_row(ds):
        with lock:
            write_final_csv()
        return f"[reuse] {ds.name} fixed Residual Safe-ASG"

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = final_log_path(ds)
    current_bs = ds.batch_size
    status = "failed"
    stats: dict[str, float | None] = {"test_mae": None, "test_mse": None}
    setting = None
    while current_bs >= args.min_batch_size:
        cmd = build_command(ds, args, current_bs)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("w") as log_f:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        stats, setting = parse_train_log(log_path)
        if proc.returncode == 0 and stats["test_mae"] is not None:
            status = "success"
            break
        text = log_path.read_text(errors="ignore") if log_path.exists() else ""
        if "CUDA out of memory" in text and current_bs > args.min_batch_size:
            current_bs = max(args.min_batch_size, current_bs // 2)
            with log_path.open("a") as log_f:
                log_f.write(f"\n[final runner] OOM retry with batch_size={current_bs}\n")
            continue
        break

    with lock:
        write_final_csv(extra_residual_rows=[make_residual_source_row(ds, stats, setting, status, log_path, current_bs)])
    return f"[{status}] {ds.name} gpu={gpu} mae={stats.get('test_mae')} mse={stats.get('test_mse')}"


def baseline_row(ds: DatasetConfig, mode: str) -> dict[str, str] | None:
    rows = [
        r for r in read_rows(ASG_V4_CSV)
        if ok(r) and r.get("dataset_name") == ds.name and r.get("mode") == mode
    ]
    if not rows:
        return None
    return rows[-1]


def final_method_row(ds: DatasetConfig, method: str, row: dict[str, str] | None, source: str) -> dict[str, str]:
    if method == "Residual Safe-ASG":
        mae = row.get("test_mae_mse_selected") if row else ""
        mse = row.get("test_mse_mse_selected") if row else ""
        config = residual_config()
    else:
        mae = row.get("test_mae") if row else ""
        mse = row.get("test_mse") if row else ""
        config = f"num_refine={row.get('num_refine', '')}" if row else ""
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": ds.name,
        "method": method,
        "mae": mae,
        "mse": mse,
        "status": row.get("status", "missing") if row else "missing",
        "source": source,
        "config": config,
        "dataset_arg": ds.dataset,
        "num_refine": row.get("num_refine", ds.num_refine if method == "Residual Safe-ASG" else "") if row else "",
        "seq_len": row.get("seq_len", ds.seq_len) if row else "",
        "label_len": row.get("label_len", ds.seq_len) if row else "",
        "pred_len": row.get("pred_len", ds.pred_len) if row else "",
        "smoothed_factors": row.get("smoothed_factors", " ".join(str(x) for x in ds.factors)) if row else "",
        "batch_size": row.get("batch_size", ds.batch_size) if row else "",
        "setting": row.get("setting", "") if row else "",
        "log_path": row.get("log_path", "") if row else "",
        "gate_weights_path": row.get("gate_weights_path", "") if row else "",
    }


def write_final_csv(extra_residual_rows: list[dict[str, str]] | None = None) -> None:
    extra_by_dataset = {r["dataset_name"]: r for r in (extra_residual_rows or []) if r.get("dataset_name")}
    rows = []
    for ds in DATASETS:
        rows.append(final_method_row(ds, "mr-Diff", baseline_row(ds, "mrdiff"), str(ASG_V4_CSV.relative_to(ROOT))))
        rows.append(final_method_row(ds, "FFT guidance", baseline_row(ds, "fft"), str(ASG_V4_CSV.relative_to(ROOT))))
        residual = extra_by_dataset.get(ds.name) or existing_residual_row(ds)
        source = residual.get("log_path", str(RESIDUAL_CSV.relative_to(ROOT))) if residual else str(RESIDUAL_CSV.relative_to(ROOT))
        rows.append(final_method_row(ds, "Residual Safe-ASG", residual, source))

    FINAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    with FINAL_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FINAL_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FINAL_FIELDS})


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
    parser.add_argument("--min_batch_size", type=int, default=4)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    selected = [d for d in DATASETS if d.name in set(args.datasets)]
    jobs = [d for d in selected if args.rerun or not existing_residual_row(d)]
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    workers = min(args.workers, len(gpus), len(jobs)) if jobs else 0

    write_final_csv()
    print(f"Final Residual Safe-ASG jobs: {len(jobs)} | workers={workers} | gpus={gpus}")
    print(f"Results: {FINAL_CSV}")
    print(f"Logs: {LOG_DIR}")
    if not jobs:
        return 0
    if args.dry_run:
        for ds in jobs:
            print(f"[dry-run] {' '.join(build_command(ds, args, ds.batch_size))} > {final_log_path(ds).relative_to(ROOT)}")
        return 0

    lock = Lock()
    gpu_queue = Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_job, ds, gpu_queue, args, lock) for ds in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    write_final_csv()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
