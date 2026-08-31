#!/usr/bin/env python3
"""Run ASG-Diff v5 sanity experiments."""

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
RESULTS_CSV = ROOT / "results" / "asg_v5_univariate.csv"
LOG_DIR = ROOT / "logs" / "asg_v5"

CSV_FIELDS = [
    "timestamp",
    "dataset_name",
    "dataset_arg",
    "mode",
    "use_asg",
    "asg_mode",
    "spectral_alpha",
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

ALPHAS = (0.1, 0.25, 0.5)


def alpha_tag(alpha: float) -> str:
    return str(alpha).replace(".", "p")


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


def already_recorded(name: str, mode: str, num_refine: int, spectral_alpha: float) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with RESULTS_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["dataset_name"] == name
                and row["mode"] == mode
                and int(row["num_refine"]) == num_refine
                and float(row.get("spectral_alpha") or 0.0) == spectral_alpha
                and row["status"] in {"success", "skipped"}
            ):
                return True
    return False


def run_job(ds: DatasetConfig, mode: str, num_refine: int, spectral_alpha: float, gpu_queue: Queue, args, lock: Lock) -> str:
    gpu = gpu_queue.get()
    try:
        return _run_job_on_gpu(ds, mode, num_refine, spectral_alpha, gpu, args, lock)
    finally:
        gpu_queue.put(gpu)


def _run_job_on_gpu(ds: DatasetConfig, mode: str, num_refine: int, spectral_alpha: float, gpu: int, args, lock: Lock) -> str:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    asg_mode = "reweight" if mode == "reweight" else "gate"
    use_asg = mode in {"gate", "reweight"}
    tag = f"asg_v5_{ds.name}_{mode}_R{num_refine}"
    if mode == "reweight":
        tag += f"_a{alpha_tag(spectral_alpha)}"
    log_path = LOG_DIR / f"{ds.name}_{mode}_R{num_refine}"
    if mode == "reweight":
        log_path = LOG_DIR / f"{ds.name}_{mode}_R{num_refine}_a{alpha_tag(spectral_alpha)}.log"
    else:
        log_path = LOG_DIR / f"{ds.name}_{mode}_R{num_refine}.log"

    cmd = build_command(ds, mode, use_asg, asg_mode, spectral_alpha, num_refine, args, ds.batch_size, tag)
    if args.dry_run:
        return f"[dry-run] gpu={gpu} log={log_path.relative_to(ROOT)} cmd={' '.join(cmd)}"

    best_vali, test_mae, test_mse, setting = parse_log(log_path)
    if test_mae is not None:
        append_row(make_row(ds, mode, use_asg, asg_mode, spectral_alpha, num_refine, args.lambda_gate, tag, setting, best_vali, test_mae, test_mse, "skipped", gpu, log_path), lock)
        return f"[skip] {ds.name} {mode} R={num_refine} alpha={spectral_alpha}"

    current_bs = ds.batch_size
    status = "failed"
    while current_bs >= args.min_batch_size:
        cmd = build_command(ds, mode, use_asg, asg_mode, spectral_alpha, num_refine, args, current_bs, tag)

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
                log_f.write(f"\n[ASG v5 runner] OOM retry with batch_size={current_bs}\n")
            continue
        status = "failed"
        break

    append_row(make_row(ds, mode, use_asg, asg_mode, spectral_alpha, num_refine, args.lambda_gate, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path, current_bs), lock)
    return f"[{status}] {ds.name} {mode} R={num_refine} alpha={spectral_alpha} gpu={gpu} mae={test_mae}"


def build_command(ds, mode, use_asg, asg_mode, spectral_alpha, num_refine, args, batch_size, tag):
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
        "--use_asr_v3", "False",
        "--use_asg", str(use_asg),
        "--train_epochs", str(args.epochs),
        "--batch_size", str(batch_size),
        "--test_batch_size", str(args.test_batch_size),
        "--learning_rate", str(args.learning_rate),
        "--patience", str(args.patience),
        "--gpu", "0",
        "--save_test_artifacts", "False",
        "--tag", tag,
    ]
    if use_asg:
        cmd.extend([
            "--asg_mode", asg_mode,
            "--lambda_gate", str(args.lambda_gate),
        ])
        if asg_mode == "reweight":
            cmd.extend(["--spectral_alpha", str(spectral_alpha)])
    return cmd


def make_row(ds, mode, use_asg, asg_mode, spectral_alpha, num_refine, lambda_gate, tag, setting, best_vali, test_mae, test_mse, status, gpu, log_path, batch_size=None):
    gate_path = ""
    if setting:
        path = ROOT / "checkpoints" / setting / "spectral_gate_weights.csv"
        if path.exists():
            gate_path = str(path.relative_to(ROOT))
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "mode": mode,
        "use_asg": use_asg,
        "asg_mode": asg_mode if use_asg else "",
        "spectral_alpha": spectral_alpha if mode == "reweight" else 0.0,
        "num_refine": num_refine,
        "lambda_gate": lambda_gate if mode == "gate" else 0.0,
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
    parser.add_argument("--dataset", choices=[d.name for d in DATASETS], default=None)
    parser.add_argument("--mode", choices=["fft", "gate", "reweight", "all"], default="all")
    parser.add_argument("--num_refine", type=int, choices=[0, 1, 2], default=None)
    parser.add_argument("--alphas", default="0.1,0.25,0.5")
    parser.add_argument("--lambda_gate", type=float, default=0.001)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    datasets = [d for d in DATASETS if args.dataset is None or d.name == args.dataset]
    modes = ["fft", "gate", "reweight"] if args.mode == "all" else [args.mode]

    jobs = []
    for d in datasets:
        refines = [args.num_refine] if args.num_refine is not None else [V2_BEST_REFINE[d.name]]
        for num_refine in refines:
            for mode in modes:
                mode_alphas = alphas if mode == "reweight" else [0.0]
                jobs.extend((d, mode, num_refine, alpha) for alpha in mode_alphas)
    if not args.rerun:
        jobs = [
            (d, m, r, a)
            for d, m, r, a in jobs
            if not already_recorded(d.name, m, r, a if m == "reweight" else 0.0)
        ]

    print(f"ASG v5 jobs: {len(jobs)} | workers={args.workers} | gpus={gpus}")
    print(f"Results: {RESULTS_CSV}")
    print(f"Logs: {LOG_DIR}")

    lock = Lock()
    gpu_queue = Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)

    max_workers = min(args.workers, len(gpus), len(jobs) or 1)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_job, ds, mode, r, a, gpu_queue, args, lock) for ds, mode, r, a in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
