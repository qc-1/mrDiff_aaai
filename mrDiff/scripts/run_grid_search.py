#!/usr/bin/env python3
"""Paper-protocol grid search orchestrator for mr-Diff (supports parallel workers)."""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    print("PyYAML required: pip install pyyaml", file=sys.stderr)
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "scripts" / "experiment_grid.yaml"
RESULTS_CSV = ROOT / "results" / "grid_search.csv"
CHECKPOINTS_DIR = ROOT / "checkpoints"

CSV_FIELDS = [
    "timestamp",
    "phase",
    "dataset_name",
    "dataset_arg",
    "features",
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
    "log_path",
]

VALI_RE = re.compile(r"Vali Loss:\s*([\d.]+)")
MAE_RE = re.compile(r"^mae:\s*([\d.]+)", re.MULTILINE)
MSE_RE = re.compile(r"^mse:\s*([\d.]+)", re.MULTILINE)
OOM_RE = re.compile(r"CUDA out of memory|OutOfMemoryError", re.IGNORECASE)

_csv_lock = threading.Lock()
_print_lock = threading.Lock()


@dataclass
class GridJob:
    phase: str
    ds: dict[str, Any]
    dataset_arg: str
    features: str
    seq_len: int
    factors: list[int]
    batch_size: int
    tag: str
    log_path: Path

    @property
    def label(self) -> str:
        return f"{self.phase}/{self.ds['name']} L={self.seq_len} tag={self.tag}"


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def factors_tag(factors: list[int]) -> str:
    return "_".join(str(x) for x in factors)


def build_tag(name: str, seq_len: int, factors: list[int], features: str, phase: str) -> str:
    ft = "M" if features == "M" else "S"
    s_part = f"S{factors_tag(factors)}"
    return f"grid_{name}_L{seq_len}_{s_part}_ft{ft}_{phase}"


def data_name_from_dataset(dataset_arg: str) -> str:
    return dataset_arg


def build_setting(
    data_name: str,
    features: str,
    seq_len: int,
    pred_len: int,
    batch_size: int,
    tag: str,
    lr: float = 0.001,
) -> str:
    return (
        f"DDPM_{data_name}_ft{features}_sl{seq_len}_ll{seq_len}_pl{pred_len}"
        f"_lr{lr}_bs{batch_size}_invFalse_itr0_{tag}"
    )


def checkpoint_path(setting: str) -> Path:
    return CHECKPOINTS_DIR / setting / "checkpoint.pth"


def parse_log_metrics(log_path: Path) -> tuple[float | None, float | None, float | None]:
    if not log_path.exists():
        return None, None, None
    text = log_path.read_text(errors="replace")
    vali_losses = [float(x) for x in VALI_RE.findall(text)]
    best_vali = min(vali_losses) if vali_losses else None
    mae_match = MAE_RE.search(text)
    mse_match = MSE_RE.search(text)
    test_mae = float(mae_match.group(1)) if mae_match else None
    test_mse = float(mse_match.group(1)) if mse_match else None
    return best_vali, test_mae, test_mse


def read_csv_rows() -> list[dict[str, str]]:
    if not RESULTS_CSV.exists():
        return []
    with open(RESULTS_CSV, newline="") as f:
        return list(csv.DictReader(f))


def append_csv_row(row: dict[str, Any]) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with _csv_lock:
        write_header = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
        with open(RESULTS_CSV, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def run_training(
    dataset_arg: str,
    features: str,
    seq_len: int,
    pred_len: int,
    factors: list[int],
    batch_size: int,
    tag: str,
    log_path: Path,
    cfg: dict[str, Any],
    gpu: int,
) -> tuple[str, float | None, float | None, float | None, int]:
    train_cfg = cfg["training"]
    data_name = data_name_from_dataset(dataset_arg)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    setting = build_setting(data_name, features, seq_len, pred_len, batch_size, tag)
    if checkpoint_path(setting).exists():
        best_vali, test_mae, test_mse = parse_log_metrics(log_path)
        if test_mae is not None:
            log(f"  [skip] checkpoint exists with metrics: {setting}")
            return "skipped", best_vali, test_mae, test_mse, batch_size
        log(f"  [rerun] checkpoint exists without test metrics: {setting}")

    min_bs = train_cfg.get("min_batch_size", 4)
    current_bs = batch_size
    last_status = "failed"
    best_vali = test_mae = test_mse = None

    while current_bs >= min_bs:
        cmd = [
            sys.executable,
            "-u",
            "iclr24_main_default.py",
            "--dataset",
            dataset_arg,
            "--features",
            features,
            "--seq_len",
            str(seq_len),
            "--label_len",
            str(seq_len),
            "--pred_len",
            str(pred_len),
            "--smoothed_factors",
            *[str(x) for x in factors],
            "--train_epochs",
            str(train_cfg["train_epochs"]),
            "--learning_rate",
            str(train_cfg["learning_rate"]),
            "--patience",
            str(train_cfg["patience"]),
            "--batch_size",
            str(current_bs),
            "--gpu",
            "0",
            "--tag",
            tag,
        ]

        log(f"  [run] {tag} bs={current_bs} physical_gpu={gpu} visible_gpu=0")

        with open(log_path, "w") as log_f:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
            )

        log_text = log_path.read_text(errors="replace")
        best_vali, test_mae, test_mse = parse_log_metrics(log_path)

        if proc.returncode == 0 and test_mae is not None:
            return "success", best_vali, test_mae, test_mse, current_bs

        if OOM_RE.search(log_text):
            log(f"  [oom] {tag} batch_size {current_bs} -> {current_bs // 2}")
            last_status = "oom_retry"
            current_bs = current_bs // 2
            continue

        last_status = "failed"
        break

    if last_status == "oom_retry":
        return "oom", best_vali, test_mae, test_mse, current_bs
    return last_status, best_vali, test_mae, test_mse, current_bs


def record_run(
    job: GridJob,
    status: str,
    best_vali: float | None,
    test_mae: float | None,
    test_mse: float | None,
    final_bs: int,
) -> None:
    data_name = data_name_from_dataset(job.dataset_arg)
    setting = build_setting(
        data_name, job.features, job.seq_len, job.ds["pred_len"], final_bs, job.tag
    )
    append_csv_row(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "phase": job.phase,
            "dataset_name": job.ds["name"],
            "dataset_arg": job.dataset_arg,
            "features": job.features,
            "seq_len": job.seq_len,
            "label_len": job.seq_len,
            "pred_len": job.ds["pred_len"],
            "smoothed_factors": " ".join(str(x) for x in job.factors),
            "batch_size": final_bs,
            "tag": job.tag,
            "setting": setting,
            "best_vali_mse": f"{best_vali:.6f}" if best_vali is not None else "",
            "test_mae": f"{test_mae:.6f}" if test_mae is not None else "",
            "test_mse": f"{test_mse:.6f}" if test_mse is not None else "",
            "status": status,
            "log_path": str(job.log_path.relative_to(ROOT)),
        }
    )


def get_best_for_phase(phase: str, dataset_name: str) -> dict[str, str] | None:
    rows = [
        r
        for r in read_csv_rows()
        if r.get("phase") == phase
        and r.get("dataset_name") == dataset_name
        and r.get("status") in ("success", "skipped")
        and r.get("best_vali_mse")
    ]
    if not rows:
        return None
    return min(rows, key=lambda r: float(r["best_vali_mse"]))


def already_recorded(phase: str, tag: str) -> bool:
    return any(
        r.get("phase") == phase
        and r.get("tag") == tag
        and r.get("status") in ("success", "skipped", "oom")
        for r in read_csv_rows()
    )


def l_grid_complete(cfg: dict[str, Any], dataset_name: str) -> bool:
    return all(
        already_recorded("L", build_tag(dataset_name, L, cfg["default_smoothed_factors"], "S", "L"))
        for L in cfg["L_candidates"]
    )


def s_grid_complete(cfg: dict[str, Any], dataset_name: str) -> bool:
    if not l_grid_complete(cfg, dataset_name):
        return False
    best_l_row = get_best_for_phase("L", dataset_name)
    if not best_l_row:
        return False
    L = int(best_l_row["seq_len"])
    return all(
        already_recorded("S", build_tag(dataset_name, L, factors, "S", "S"))
        for factors in cfg["S_candidates"]
    )


def execute_job(job: GridJob, cfg: dict[str, Any], gpu: int) -> None:
    log(f"\n>>> START {job.label}")
    status, best_vali, test_mae, test_mse, final_bs = run_training(
        job.dataset_arg,
        job.features,
        job.seq_len,
        job.ds["pred_len"],
        job.factors,
        job.batch_size,
        job.tag,
        job.log_path,
        cfg,
        gpu,
    )
    record_run(job, status, best_vali, test_mae, test_mse, final_bs)
    log(f"<<< DONE  {job.label} status={status} vali={best_vali} mae={test_mae}")


def parse_gpus(gpus_arg: str | None, fallback_gpu: int) -> list[int]:
    if not gpus_arg:
        return [fallback_gpu]
    gpus = [int(x.strip()) for x in gpus_arg.split(",") if x.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU id")
    return gpus


def run_jobs_parallel(jobs: list[GridJob], cfg: dict[str, Any], workers: int, gpus: list[int]) -> None:
    if not jobs:
        log("  (no pending jobs)")
        return
    log(f"\n=== Running {len(jobs)} jobs with {workers} parallel workers (gpus={gpus}) ===")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(execute_job, job, cfg, gpus[i % len(gpus)])
            for i, job in enumerate(jobs)
        ]
        for future in as_completed(futures):
            exc = future.exception()
            if exc:
                log(f"  [error] job failed: {exc}")


def collect_l_jobs(cfg: dict[str, Any], dataset_filter: str | None) -> list[GridJob]:
    default_factors = cfg["default_smoothed_factors"]
    jobs: list[GridJob] = []
    for ds in cfg["datasets"]:
        if dataset_filter and ds["name"] != dataset_filter:
            continue
        for L in cfg["L_candidates"]:
            tag = build_tag(ds["name"], L, default_factors, "S", "L")
            if already_recorded("L", tag):
                continue
            jobs.append(
                GridJob(
                    phase="L",
                    ds=ds,
                    dataset_arg=ds["dataset"],
                    features="S",
                    seq_len=L,
                    factors=list(default_factors),
                    batch_size=ds["batch_size"],
                    tag=tag,
                    log_path=ROOT / "logs" / "grid" / "L" / f"{ds['name']}_L{L}.log",
                )
            )
    return jobs


def collect_s_jobs(cfg: dict[str, Any], dataset_filter: str | None) -> list[GridJob]:
    jobs: list[GridJob] = []
    for ds in cfg["datasets"]:
        if dataset_filter and ds["name"] != dataset_filter:
            continue
        if not l_grid_complete(cfg, ds["name"]):
            continue
        best_l_row = get_best_for_phase("L", ds["name"])
        if not best_l_row:
            continue
        L = int(best_l_row["seq_len"])
        for factors in cfg["S_candidates"]:
            tag = build_tag(ds["name"], L, factors, "S", "S")
            if already_recorded("S", tag):
                continue
            s_label = factors_tag(factors)
            jobs.append(
                GridJob(
                    phase="S",
                    ds=ds,
                    dataset_arg=ds["dataset"],
                    features="S",
                    seq_len=L,
                    factors=list(factors),
                    batch_size=ds["batch_size"],
                    tag=tag,
                    log_path=ROOT / "logs" / "grid" / "S" / f"{ds['name']}_L{L}_S{s_label}.log",
                )
            )
    return jobs


def collect_m_jobs(cfg: dict[str, Any], dataset_filter: str | None) -> list[GridJob]:
    jobs: list[GridJob] = []
    for ds in cfg["datasets"]:
        if dataset_filter and ds["name"] != dataset_filter:
            continue
        if not s_grid_complete(cfg, ds["name"]):
            continue
        best_s_row = get_best_for_phase("S", ds["name"])
        if not best_s_row:
            continue
        L = int(best_s_row["seq_len"])
        factors = [int(x) for x in best_s_row["smoothed_factors"].split()]
        tag = build_tag(ds["name"], L, factors, "M", "M")
        if already_recorded("M", tag):
            continue
        jobs.append(
            GridJob(
                phase="M",
                ds=ds,
                dataset_arg=ds["dataset_m"],
                features="M",
                seq_len=L,
                factors=factors,
                batch_size=ds.get("batch_size_m", ds["batch_size"]),
                tag=tag,
                log_path=ROOT / "logs" / "grid" / "M" / f"{ds['name']}_L{L}_ftM.log",
            )
        )
    return jobs


def run_pipeline(cfg: dict[str, Any], dataset_filter: str | None, workers: int, gpus: list[int]) -> None:
    """Pipeline: enqueue L/S/M jobs as prerequisites complete; run batches in parallel."""
    while True:
        jobs: list[GridJob] = []
        jobs.extend(collect_l_jobs(cfg, dataset_filter))
        jobs.extend(collect_s_jobs(cfg, dataset_filter))
        jobs.extend(collect_m_jobs(cfg, dataset_filter))
        if not jobs:
            log("\n=== Pipeline complete (no pending jobs) ===")
            break
        run_jobs_parallel(jobs, cfg, workers, gpus)


def main() -> None:
    parser = argparse.ArgumentParser(description="mr-Diff paper-protocol grid search")
    parser.add_argument(
        "--phase",
        choices=["L", "S", "M", "all"],
        default="all",
        help="Which phase to run",
    )
    parser.add_argument("--dataset", type=str, default=None, help="Run only this dataset name")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel training jobs (default: from experiment_grid.yaml, usually 3)",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="For --phase all: pipeline S/M per dataset as L completes (recommended with --workers>1)",
    )
    parser.add_argument("--gpu", type=int, default=None, help="GPU id (default: from yaml)")
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU ids for round-robin scheduling, e.g. 4,5,6,7",
    )
    args = parser.parse_args()

    cfg = load_config()
    train_cfg = cfg["training"]
    workers = args.workers if args.workers is not None else train_cfg.get("workers", 3)
    gpu = args.gpu if args.gpu is not None else train_cfg.get("gpu", 0)
    gpus = parse_gpus(args.gpus, gpu)

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    for sub in ("L", "S", "M"):
        (ROOT / "logs" / "grid" / sub).mkdir(parents=True, exist_ok=True)

    log(f"Grid search root: {ROOT}")
    log(f"Results CSV: {RESULTS_CSV}")
    log(f"Phase: {args.phase} | workers: {workers} | gpus: {gpus} | pipeline: {args.pipeline}")

    if args.phase == "all" and args.pipeline:
        run_pipeline(cfg, args.dataset, workers, gpus)
    elif args.phase == "all":
        for phase, collector in [
            ("L", collect_l_jobs),
            ("S", collect_s_jobs),
            ("M", collect_m_jobs),
        ]:
            log(f"\n######## Phase {phase} ########")
            jobs = collector(cfg, args.dataset)
            run_jobs_parallel(jobs, cfg, workers, gpus)
    else:
        collectors = {"L": collect_l_jobs, "S": collect_s_jobs, "M": collect_m_jobs}
        jobs = collectors[args.phase](cfg, args.dataset)
        run_jobs_parallel(jobs, cfg, workers, gpus)

    log(f"\nDone. Results in {RESULTS_CSV}")


if __name__ == "__main__":
    main()
