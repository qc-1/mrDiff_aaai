#!/usr/bin/env python3
"""Summarize Safe-ASG sanity results."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
V5_CSV = ROOT / "results" / "asg_v5_univariate.csv"
V6_CSV = ROOT / "results" / "asg_v6_univariate.csv"
SAFE_CSV = ROOT / "results" / "safe_asg_univariate.csv"
SUMMARY_MD = ROOT / "results" / "safe_asg_summary.md"

DATASETS = ["ETTh1", "ETTm1", "Weather", "Caiso"]
PAPER_MAE = {
    "ETTh1": 0.196,
    "ETTm1": 0.149,
    "Weather": 0.032,
    "Caiso": 0.212,
}


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ok_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        r for r in rows
        if r.get("status") in {"success", "skipped"}
        and r.get("test_mae")
        and r.get("test_mse")
    ]


def rows_for(rows: list[dict[str, str]], dataset: str, mode: str) -> list[dict[str, str]]:
    return [r for r in rows if r.get("dataset_name") == dataset and r.get("mode") == mode]


def best_by_mae(rows: list[dict[str, str]]) -> dict[str, str] | None:
    if not rows:
        return None
    return min(rows, key=lambda r: float(r["test_mae"]))


def v6_alpha025(rows: list[dict[str, str]], dataset: str) -> dict[str, str] | None:
    candidates = [
        r for r in rows_for(rows, dataset, "normalized_reweight")
        if abs(float(r.get("spectral_alpha") or 0.0) - 0.25) < 1e-12
    ]
    return best_by_mae(candidates)


def fmt(v: str | None, digits: int = 4) -> str:
    if not v:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except ValueError:
        return v


def pct_delta(new: str | None, base: str | None) -> str:
    if not new or not base:
        return "-"
    n = float(new)
    b = float(base)
    if b == 0:
        return "-"
    delta = (n - b) / b * 100
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f}%"


def main() -> None:
    v5_rows = ok_rows(read_rows(V5_CSV))
    v6_rows = ok_rows(read_rows(V6_CSV))
    safe_rows = ok_rows(read_rows(SAFE_CSV))

    lines = [
        "# Safe-ASG Univariate Summary",
        "",
        f"Generated from `{SAFE_CSV.relative_to(ROOT)}` with references from `{V5_CSV.relative_to(ROOT)}` and `{V6_CSV.relative_to(ROOT)}`.",
        "",
        "Safe-ASG uses `A * (1 + rho*(s_norm - 1))`, where `s_norm = (1 + alpha*w) / mean_F(1 + alpha*w)`. New runs use `alpha=0.25`; v6 `alpha=0.25` is the `rho=1.0` reference.",
        "",
        "## Main Comparison",
        "",
        "| Dataset | K | FFT MAE | Best v5 MAE | v6/rho=1 MAE | Best Safe Rho | Best Safe MAE | Best Safe MSE | Safe vs FFT | Safe vs v5 | Safe vs v6 | Paper MAE |",
        "|---------|---|---------|-------------|--------------|---------------|---------------|---------------|-------------|------------|------------|-----------|",
    ]

    for dataset in DATASETS:
        fft = best_by_mae(rows_for(v5_rows, dataset, "fft"))
        v5 = best_by_mae(rows_for(v5_rows, dataset, "reweight"))
        v6 = v6_alpha025(v6_rows, dataset)
        safe = best_by_mae(rows_for(safe_rows, dataset, "safe"))
        k = "-"
        for row in (safe, v6, v5, fft):
            if row:
                k = str(int(row["num_refine"]) + 1)
                break
        lines.append(
            f"| {dataset} | {k} | {fmt(fft['test_mae'] if fft else None)} | "
            f"{fmt(v5['test_mae'] if v5 else None)} | "
            f"{fmt(v6['test_mae'] if v6 else None)} | "
            f"{fmt(safe['spectral_rho'] if safe else None, 2)} | "
            f"{fmt(safe['test_mae'] if safe else None)} | "
            f"{fmt(safe['test_mse'] if safe else None)} | "
            f"{pct_delta(safe['test_mae'] if safe else None, fft['test_mae'] if fft else None)} | "
            f"{pct_delta(safe['test_mae'] if safe else None, v5['test_mae'] if v5 else None)} | "
            f"{pct_delta(safe['test_mae'] if safe else None, v6['test_mae'] if v6 else None)} | "
            f"{PAPER_MAE[dataset]:.3f} |"
        )

    lines += [
        "",
        "## Safe Rho Ablation",
        "",
        "| Dataset | Rho | Test MAE | Test MSE | Vali MSE | Log | Gate Weights |",
        "|---------|-----|----------|----------|----------|-----|--------------|",
    ]

    for dataset in DATASETS:
        rows = sorted(rows_for(safe_rows, dataset, "safe"), key=lambda r: float(r["spectral_rho"]))
        for row in rows:
            lines.append(
                f"| {dataset} | {fmt(row['spectral_rho'], 2)} | "
                f"{fmt(row['test_mae'])} | {fmt(row['test_mse'])} | "
                f"{fmt(row['best_vali_mse'], 6)} | `{row['log_path']}` | "
                f"`{row['gate_weights_path']}` |"
            )
        v6 = v6_alpha025(v6_rows, dataset)
        if v6:
            lines.append(
                f"| {dataset} | 1.00 | {fmt(v6['test_mae'])} | {fmt(v6['test_mse'])} | "
                f"{fmt(v6['best_vali_mse'], 6)} | `{v6['log_path']}` | `{v6['gate_weights_path']}` |"
            )

    all_safe = read_rows(SAFE_CSV)
    ok = sum(1 for r in all_safe if r.get("status") in {"success", "skipped"})
    failed = sum(1 for r in all_safe if r.get("status") == "failed")
    lines += [
        "",
        "## Run Counts",
        "",
        f"- safe: {len(all_safe)} recorded ({ok} ok, {failed} failed)",
    ]

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
