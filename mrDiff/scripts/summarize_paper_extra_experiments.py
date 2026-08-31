#!/usr/bin/env python3
"""Summarize paper extra experiments for direct insertion into the AAAI draft."""

from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EXTRA_CSV = ROOT / "results" / "paper_extra_experiments.csv"
SUMMARY_MD = ROOT / "results" / "paper_extra_experiments_summary.md"
V5_CSV = ROOT / "results" / "asg_v5_univariate.csv"
RESIDUAL_CSV = ROOT / "results" / "residual_safe_asg_univariate.csv"

DATASETS = ["ETTh1", "ETTm1", "Weather", "Caiso"]
LAMBDAS = [0.0, 0.10, 0.25, 0.50, 1.00]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ok(row: dict[str, str]) -> bool:
    return row.get("status") in {"success", "skipped", "reused"}


def val(row: dict[str, str] | None, key: str) -> float | None:
    if not row:
        return None
    raw = row.get(key)
    if raw in {None, ""}:
        return None
    return float(raw)


def fmt(x: float | None, ndigits: int = 4) -> str:
    if x is None:
        return "-"
    return f"{x:.{ndigits}f}"


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def sample_std(xs: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))


def mean_std(xs: list[float]) -> str:
    mu = mean(xs)
    sd = sample_std(xs)
    if mu is None:
        return "-"
    if sd is None:
        return f"{mu:.4f}"
    return f"{mu:.4f}$\\pm${sd:.4f}"


def main_3run_rows(rows: list[dict[str, str]], dataset: str) -> list[dict[str, str]]:
    return [
        r for r in rows
        if ok(r)
        and r.get("experiment") == "main_3run"
        and r.get("dataset_name") == dataset
        and float(r.get("residual_lambda") or -1) == 0.10
    ]


def lambda1_row(rows: list[dict[str, str]], dataset: str) -> dict[str, str] | None:
    matches = [
        r for r in rows
        if ok(r)
        and r.get("experiment") == "lambda_ablation"
        and r.get("dataset_name") == dataset
        and float(r.get("residual_lambda") or -1) == 1.0
    ]
    return matches[-1] if matches else None


def residual_lambda_row(rows: list[dict[str, str]], dataset: str, lam: float) -> dict[str, str] | None:
    matches = [
        r for r in rows
        if ok(r)
        and r.get("dataset_name") == dataset
        and r.get("asg_mode") == "residual_safe"
        and float(r.get("spectral_alpha") or -1) == 0.25
        and float(r.get("spectral_rho") or -1) == 0.25
        and float(r.get("residual_lambda") or -1) == lam
    ]
    return matches[-1] if matches else None


def fft_row(rows: list[dict[str, str]], dataset: str) -> dict[str, str] | None:
    matches = [
        r for r in rows
        if ok(r)
        and r.get("dataset_name") == dataset
        and r.get("mode") == "fft"
    ]
    return matches[-1] if matches else None


def main() -> int:
    extra_rows = read_rows(EXTRA_CSV)
    residual_rows = read_rows(RESIDUAL_CSV)
    v5_rows = read_rows(V5_CSV)

    lines = [
        "# Paper Extra Experiments Summary",
        "",
        f"Generated from `{EXTRA_CSV.relative_to(ROOT)}`.",
        "",
        "## Three-Seed Stability",
        "",
        "| Dataset | MAE mean$\\pm$std | MSE mean$\\pm$std | Seeds |",
        "|---------|-------------------|-------------------|-------|",
    ]
    for dataset in DATASETS:
        rows = main_3run_rows(extra_rows, dataset)
        maes = [val(r, "mae") for r in rows if val(r, "mae") is not None]
        mses = [val(r, "mse") for r in rows if val(r, "mse") is not None]
        seeds = ",".join(str(int(float(r["seed"]))) for r in sorted(rows, key=lambda r: int(float(r["seed"]))))
        lines.append(f"| {dataset} | {mean_std(maes)} | {mean_std(mses)} | {seeds or '-'} |")

    lines.extend([
        "",
        "## Residual Lambda Ablation",
        "",
        "| $\\lambda$ | ETTh1 | ETTm1 | Weather | Caiso |",
        "|-----------|-------|-------|---------|-------|",
    ])
    for lam in LAMBDAS:
        values = []
        for dataset in DATASETS:
            if lam == 0.0:
                row = fft_row(v5_rows, dataset)
                mae = val(row, "test_mae")
            elif lam == 1.0:
                row = lambda1_row(extra_rows, dataset)
                mae = val(row, "mae")
            else:
                row = residual_lambda_row(residual_rows, dataset, lam)
                mae = val(row, "test_mae_mse_selected")
            values.append(fmt(mae))
        lines.append(f"| {lam:.2f} | " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Residual Lambda Ablation MSE",
        "",
        "| $\\lambda$ | ETTh1 | ETTm1 | Weather | Caiso |",
        "|-----------|-------|-------|---------|-------|",
    ])
    for lam in LAMBDAS:
        values = []
        for dataset in DATASETS:
            if lam == 0.0:
                row = fft_row(v5_rows, dataset)
                mse = val(row, "test_mse")
            elif lam == 1.0:
                row = lambda1_row(extra_rows, dataset)
                mse = val(row, "mse")
            else:
                row = residual_lambda_row(residual_rows, dataset, lam)
                mse = val(row, "test_mse_mse_selected")
            values.append(fmt(mse))
        lines.append(f"| {lam:.2f} | " + " | ".join(values) + " |")

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
