#!/usr/bin/env python3
"""Summarize ASG-Diff v5 sanity experiment results."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = ROOT / "results" / "asg_v5_univariate.csv"
SUMMARY_MD = ROOT / "results" / "asg_v5_summary.md"

PAPER_MAE = {
    "ETTh1": 0.196,
    "ETTm1": 0.149,
    "Weather": 0.032,
    "Caiso": 0.212,
}


def read_rows() -> list[dict[str, str]]:
    if not RESULTS_CSV.exists():
        return []
    with RESULTS_CSV.open(newline="") as f:
        return list(csv.DictReader(f))


def ok_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        r for r in rows
        if r.get("status") in {"success", "skipped"}
        and r.get("test_mae")
        and r.get("test_mse")
    ]


def by_dataset_mode(rows: list[dict[str, str]], dataset: str, mode: str) -> list[dict[str, str]]:
    return [r for r in rows if r.get("dataset_name") == dataset and r.get("mode") == mode]


def best_by_mae(rows: list[dict[str, str]]) -> dict[str, str] | None:
    if not rows:
        return None
    return min(rows, key=lambda r: float(r["test_mae"]))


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
    rows = ok_rows(read_rows())
    datasets = ["ETTh1", "ETTm1", "Weather", "Caiso"]

    lines = [
        "# ASG-Diff v5 Univariate Summary",
        "",
        f"Generated from `{RESULTS_CSV.relative_to(ROOT)}`.",
        "",
        "The sanity run compares FFT guidance, ASG v4 gate mode, and ASG v5 reweight mode.",
        "",
        "## Main Comparison",
        "",
        "| Dataset | K | FFT MAE | Gate/v4 MAE | Best v5 Alpha | Best v5 MAE | Best v5 MSE | v5 vs FFT | v5 vs Gate | Paper MAE |",
        "|---------|---|---------|-------------|----------------|-------------|-------------|-----------|------------|-----------|",
    ]

    for dataset in datasets:
        fft = best_by_mae(by_dataset_mode(rows, dataset, "fft"))
        gate = best_by_mae(by_dataset_mode(rows, dataset, "gate"))
        reweight = best_by_mae(by_dataset_mode(rows, dataset, "reweight"))
        k = "-"
        for row in (reweight, gate, fft):
            if row:
                k = str(int(row["num_refine"]) + 1)
                break
        paper = PAPER_MAE[dataset]
        lines.append(
            f"| {dataset} | {k} | {fmt(fft['test_mae'] if fft else None)} | "
            f"{fmt(gate['test_mae'] if gate else None)} | "
            f"{fmt(reweight['spectral_alpha'] if reweight else None, 2)} | "
            f"{fmt(reweight['test_mae'] if reweight else None)} | "
            f"{fmt(reweight['test_mse'] if reweight else None)} | "
            f"{pct_delta(reweight['test_mae'] if reweight else None, fft['test_mae'] if fft else None)} | "
            f"{pct_delta(reweight['test_mae'] if reweight else None, gate['test_mae'] if gate else None)} | "
            f"{paper:.3f} |"
        )

    lines += [
        "",
        "## Alpha Ablation",
        "",
        "| Dataset | Alpha | Test MAE | Test MSE | Vali MSE | Log | Gate Weights |",
        "|---------|-------|----------|----------|----------|-----|--------------|",
    ]

    for dataset in datasets:
        for row in sorted(by_dataset_mode(rows, dataset, "reweight"), key=lambda r: float(r["spectral_alpha"])):
            lines.append(
                f"| {dataset} | {fmt(row['spectral_alpha'], 2)} | "
                f"{fmt(row['test_mae'])} | {fmt(row['test_mse'])} | "
                f"{fmt(row['best_vali_mse'], 6)} | `{row['log_path']}` | "
                f"`{row['gate_weights_path']}` |"
            )

    lines += [
        "",
        "## Run Counts",
        "",
    ]
    for mode in ("fft", "gate", "reweight"):
        mode_rows = [r for r in read_rows() if r.get("mode") == mode]
        ok = sum(1 for r in mode_rows if r.get("status") in {"success", "skipped"})
        failed = sum(1 for r in mode_rows if r.get("status") == "failed")
        lines.append(f"- {mode}: {len(mode_rows)} recorded ({ok} ok, {failed} failed)")

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
