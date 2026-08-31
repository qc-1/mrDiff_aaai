#!/usr/bin/env python3
"""Run extra paper experiments for seed stability and lambda=1 ablation."""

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
RESULTS_CSV = ROOT / "results" / "paper_extra_experiments.csv"
LOG_DIR = ROOT / "logs" / "paper_extra"
OLD_RESIDUAL_LOG_DIR = ROOT / "logs" / "residual_safe_asg"

ALPHA = 0.25
RHO = 0.25
MAIN_LAMBDA = 0.10
SEEDS = (2023, 2024, 2025)

METRIC_RE = re.compile(r"mae:\s*([\d.eE+-]+),\s*mse:\s*([\d.eE+-]+)")
SETTING_RE = re.compile(r">>>>>>>start training : (.+?)>")

CSV_FIELDS = [
    "timestamp",
    "experiment",
    "dataset_name",
    "dataset_arg",
    "seed",
    "spectral_alpha",
    "spectral_rho",
    "residual_lambda",
    "num_refine",
    "seq_len",
    "label_len",
    "pred_len",
    "smoothed_factors",
    "batch_size",
    "status",
    "mae",
    "mse",
    "setting",
    "log_path",
]


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    dataset: str
    seq_len: int
    pred_len: int
    batch_size: int
    factors: tuple[int, ...]
    num_refine: int


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    dataset: DatasetConfig
    seed: int
    residual_lambda: float


DATASETS = [
    DatasetConfig("ETTh1", "ETTh1", 720, 168, 64, (5, 25, 51, 201), 2),
    DatasetConfig("ETTm1", "ETTm1", 1440, 192, 64, (25, 51, 201), 0),
    DatasetConfig("Weather", "autoformer_weather", 720, 672, 32, (25, 51, 201), 1),
    DatasetConfig("Caiso", "caiso", 720, 720, 32, (25, 51, 201), 0),
]


def value_tag(value: float) -> str:
    return str(value).replace(".", "p")


def spec_key(spec: RunSpec) -> tuple[str, str, int, float]:
    return (spec.experiment, spec.dataset.name, spec.seed, spec.residual_lambda)


def parse_log(log_path: Path) -> tuple[float | None, float | None, str | None]:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    metrics = [(float(a), float(b)) for a, b in METRIC_RE.findall(text)]
    setting = SETTING_RE.search(text)
    if not metrics:
        return None, None, setting.group(1) if setting else None
    mae, mse = metrics[-1]
    return mae, mse, setting.group(1) if setting else None


def old_main_log_path(ds: DatasetConfig) -> Path:
    return OLD_RESIDUAL_LOG_DIR / (
        f"{ds.name}_residual_safe_R{ds.num_refine}_a{value_tag(ALPHA)}_"
        f"r{value_tag(RHO)}_rl{value_tag(MAIN_LAMBDA)}.log"
    )


def run_log_path(spec: RunSpec) -> Path:
    ds = spec.dataset
    if spec.experiment == "main_3run" and spec.seed == 2023 and spec.residual_lambda == MAIN_LAMBDA:
        return old_main_log_path(ds)
    suffix = (
        f"{spec.experiment}_{ds.name}_R{ds.num_refine}_seed{spec.seed}_"
        f"a{value_tag(ALPHA)}_r{value_tag(RHO)}_rl{value_tag(spec.residual_lambda)}"
    )
    return LOG_DIR / f"{suffix}.log"


def run_tag(spec: RunSpec) -> str:
    ds = spec.dataset
    return (
        f"{spec.experiment}_{ds.name}_R{ds.num_refine}_seed{spec.seed}_"
        f"a{value_tag(ALPHA)}_r{value_tag(RHO)}_rl{value_tag(spec.residual_lambda)}"
    )


def build_command(spec: RunSpec, args, batch_size: int) -> list[str]:
    ds = spec.dataset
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
        "--residual_lambda", str(spec.residual_lambda),
        "--lambda_gate", str(args.lambda_gate),
        "--train_epochs", str(args.epochs),
        "--batch_size", str(batch_size),
        "--test_batch_size", str(args.test_batch_size),
        "--learning_rate", str(args.learning_rate),
        "--patience", str(args.patience),
        "--random_seed", str(spec.seed),
        "--gpu", "0",
        "--save_test_artifacts", "False",
        "--tag", run_tag(spec),
    ]


def make_row(spec: RunSpec, status: str, mae, mse, setting, log_path: Path, batch_size: int) -> dict:
    ds = spec.dataset
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment": spec.experiment,
        "dataset_name": ds.name,
        "dataset_arg": ds.dataset,
        "seed": spec.seed,
        "spectral_alpha": ALPHA,
        "spectral_rho": RHO,
        "residual_lambda": spec.residual_lambda,
        "num_refine": ds.num_refine,
        "seq_len": ds.seq_len,
        "label_len": ds.seq_len,
        "pred_len": ds.pred_len,
        "smoothed_factors": " ".join(str(x) for x in ds.factors),
        "batch_size": batch_size,
        "status": status,
        "mae": mae,
        "mse": mse,
        "setting": setting or "",
        "log_path": str(log_path.relative_to(ROOT)),
    }


def write_rows(rows: list[dict]) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["experiment"], r["dataset_name"], int(r["seed"]), float(r["residual_lambda"])))
    with RESULTS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def existing_rows_by_key() -> dict[tuple[str, str, int, float], dict]:
    if not RESULTS_CSV.exists():
        return {}
    with RESULTS_CSV.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for row in rows:
        key = (
            row.get("experiment", ""),
            row.get("dataset_name", ""),
            int(row.get("seed") or 0),
            float(row.get("residual_lambda") or -1),
        )
        out[key] = row
    return out


def should_skip(spec: RunSpec, args) -> bool:
    if args.rerun:
        return False
    mae, _, _ = parse_log(run_log_path(spec))
    return mae is not None


def run_one(spec: RunSpec, gpu_queue: Queue, args, lock: Lock) -> str:
    gpu = gpu_queue.get()
    try:
        return _run_one_on_gpu(spec, gpu, args, lock)
    finally:
        gpu_queue.put(gpu)


def _run_one_on_gpu(spec: RunSpec, gpu: int, args, lock: Lock) -> str:
    log_path = run_log_path(spec)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    current_bs = spec.dataset.batch_size
    status = "failed"
    setting = None
    mae = mse = None

    while current_bs >= args.min_batch_size:
        cmd = build_command(spec, args, current_bs)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("w") as log_f:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        mae, mse, setting = parse_log(log_path)
        if proc.returncode == 0 and mae is not None:
            status = "success"
            break
        text = log_path.read_text(errors="ignore") if log_path.exists() else ""
        if "CUDA out of memory" in text and current_bs > args.min_batch_size:
            current_bs = max(args.min_batch_size, current_bs // 2)
            with log_path.open("a") as log_f:
                log_f.write(f"\n[paper extra runner] OOM retry with batch_size={current_bs}\n")
            continue
        break

    with lock:
        rows = list(existing_rows_by_key().values())
        rows = [r for r in rows if spec_key(spec) != (r.get("experiment"), r.get("dataset_name"), int(r.get("seed") or 0), float(r.get("residual_lambda") or -1))]
        rows.append(make_row(spec, status, mae, mse, setting, log_path, current_bs))
        write_rows(rows)
    return f"[{status}] {spec.experiment} {spec.dataset.name} seed={spec.seed} lambda={spec.residual_lambda} gpu={gpu} mae={mae} mse={mse}"


def all_specs(selected: set[str], include_stability: bool, include_lambda1: bool) -> list[RunSpec]:
    datasets = [d for d in DATASETS if d.name in selected]
    specs: list[RunSpec] = []
    if include_stability:
        for ds in datasets:
            for seed in SEEDS:
                specs.append(RunSpec("main_3run", ds, seed, MAIN_LAMBDA))
    if include_lambda1:
        for ds in datasets:
            specs.append(RunSpec("lambda_ablation", ds, 2023, 1.0))
    return specs


def refresh_csv(specs: list[RunSpec]) -> None:
    existing = existing_rows_by_key()
    rows = []
    for spec in specs:
        log_path = run_log_path(spec)
        mae, mse, setting = parse_log(log_path)
        key = spec_key(spec)
        old = existing.get(key)
        if mae is not None:
            rows.append(make_row(spec, "success", mae, mse, setting, log_path, spec.dataset.batch_size))
        elif old is not None:
            rows.append(old)
        else:
            rows.append(make_row(spec, "missing", "", "", setting, log_path, spec.dataset.batch_size))
    write_rows(rows)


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
    parser.add_argument("--only", choices=["all", "stability", "lambda1"], default="all")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    selected = set(args.datasets)
    specs = all_specs(selected, args.only in {"all", "stability"}, args.only in {"all", "lambda1"})
    refresh_csv(specs)
    jobs = [s for s in specs if not should_skip(s, args)]
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    workers = min(args.workers, len(gpus), len(jobs)) if jobs else 0

    print(f"Paper extra jobs: {len(jobs)} | workers={workers} | gpus={gpus}")
    print(f"Results: {RESULTS_CSV}")
    print(f"Logs: {LOG_DIR}")
    if args.dry_run:
        for spec in jobs:
            print(f"[dry-run] {' '.join(build_command(spec, args, spec.dataset.batch_size))} > {run_log_path(spec).relative_to(ROOT)}")
        return 0
    if not jobs:
        return 0

    lock = Lock()
    gpu_queue = Queue()
    for gpu in gpus:
        gpu_queue.put(gpu)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, spec, gpu_queue, args, lock) for spec in jobs]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    refresh_csv(specs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
