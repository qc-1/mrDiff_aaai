#!/usr/bin/env python3
"""Recompute validation MSE/MAE for reused fixed Safe-ASG grid rows."""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
GRID_CSV = ROOT / "results" / "fixed_safe_asg_grid.csv"
OUT_CSV = ROOT / "results" / "fixed_safe_asg_grid_revalidated.csv"
LOG_DIR = ROOT / "logs" / "fixed_safe_asg_grid" / "revalidation"

VALID_RE = re.compile(r"Validation metrics:\s*mse:([\d.eE+-]+),\s*mae:([\d.eE+-]+)")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def value_tag(value: str) -> str:
    return str(value).replace(".", "p")


def build_command(row: dict[str, str]) -> list[str]:
    source = row.get("source", "")
    asg_mode = "normalized_reweight" if source == "asg_v6_normalized_reweight" else "safe"
    cmd = [
        sys.executable, "-u", "iclr24_main_default.py",
        "--dataset", row["dataset_arg"],
        "--features", "S",
        "--seq_len", row["seq_len"],
        "--label_len", row["label_len"],
        "--pred_len", row["pred_len"],
        "--smoothed_factors", *row["smoothed_factors"].split(),
        "--use_asr", "True",
        "--num_refine", row["num_refine"],
        "--use_asr_v3", "False",
        "--use_asg", "True",
        "--asg_mode", asg_mode,
        "--spectral_alpha", row["spectral_alpha"],
        "--lambda_gate", "0.001",
        "--batch_size", row.get("batch_size") or "32",
        "--test_batch_size", "32",
        "--learning_rate", "0.001",
        "--gpu", "0",
        "--save_test_artifacts", "False",
        "--evaluate", "True",
        "--evaluate_vali", "True",
        "--test_checkpoint", "checkpoint.pth",
        "--tag", row["tag"],
    ]
    if asg_mode == "safe":
        cmd.extend(["--spectral_rho", row["spectral_rho"]])
    return cmd


def parse_validation(log_path: Path) -> tuple[str, str]:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    match = VALID_RE.search(text)
    if not match:
        return "", ""
    return f"{float(match.group(1)):.6f}", f"{float(match.group(2)):.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    rows = read_rows(GRID_CSV)
    if not rows:
        raise SystemExit(f"No grid rows found at {GRID_CSV}")
    fieldnames = list(rows[0].keys())
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]
    gpu = gpus[0] if gpus else "0"

    for row in rows:
        checkpoint = ROOT / "checkpoints" / row.get("setting", "") / "checkpoint.pth"
        if not checkpoint.exists():
            row["status"] = "missing_checkpoint"
            continue
        if row.get("source") == "new_grid":
            continue
        if row.get("vali_mae_at_best_mse") and not args.rerun:
            continue

        log_name = f"{row['dataset_name']}_a{value_tag(row['spectral_alpha'])}_r{value_tag(row['spectral_rho'])}_{row.get('source','reused')}.log"
        log_path = LOG_DIR / log_name
        cmd = build_command(row)
        if args.dry_run:
            print(f"[dry-run] {' '.join(cmd)} > {log_path.relative_to(ROOT)}")
            continue
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("w") as log_f:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        vali_mse, vali_mae = parse_validation(log_path)
        if proc.returncode != 0 or not vali_mse:
            row["status"] = "failed"
            row["log_path"] = str(log_path.relative_to(ROOT))
            continue
        row["best_vali_mse"] = vali_mse
        row["vali_mae_at_best_mse"] = vali_mae
        row["best_vali_mae"] = vali_mae
        row["vali_mse_at_best_mae"] = vali_mse
        row["test_mae_mae_selected"] = row.get("test_mae_mse_selected", "")
        row["test_mse_mae_selected"] = row.get("test_mse_mse_selected", "")
        row["oracle_test_mae"] = row.get("test_mae_mse_selected", "")
        row["oracle_test_mse"] = row.get("test_mse_mse_selected", "")
        row["mae_eval_log_path"] = str(log_path.relative_to(ROOT))
        if row["status"] == "reused":
            row["source"] = row.get("source", "") + "_vali_mae_at_saved_checkpoint"

    write_rows(OUT_CSV, rows, fieldnames)
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
