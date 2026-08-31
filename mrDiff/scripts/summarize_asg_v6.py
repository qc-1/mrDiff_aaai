#!/usr/bin/env python3
"""Summarize ASG-Diff v6 sanity results against v5 references."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
V5_CSV = ROOT / "results" / "asg_v5_univariate.csv"
V6_CSV = ROOT / "results" / "asg_v6_univariate.csv"
SUMMARY_MD = ROOT / "results" / "asg_v6_summary.md"

PAPER_MAE = {
    "ETTh1": 0.196,
    "ETTm1": 0.149,
    "Weather": 0.032,
    "Caiso": 0.212,
}

DATASETS = ["ETTh1", "ETTm1", "Weather", "Caiso"]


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

    lines = [
        "# ASG-Diff v6 Univariate Summary",
        "",
        f"Generated from `{V6_CSV.relative_to(ROOT)}` with FFT/v5 references from `{V5_CSV.relative_to(ROOT)}`.",
        "",
        "v6 uses normalized spectral reweighting: `A * (1 + alpha*w) / mean(1 + alpha*w)` with the mean taken over frequency bins per sample and channel.",
        "",
        "## Main Comparison",
        "",
        "| Dataset | K | FFT MAE | Best v5 Alpha | Best v5 MAE | Best v6 Alpha | Best v6 MAE | Best v6 MSE | v6 vs FFT | v6 vs v5 | Paper MAE |",
        "|---------|---|---------|---------------|-------------|---------------|-------------|-------------|-----------|----------|-----------|",
    ]

    for dataset in DATASETS:
        fft = best_by_mae(rows_for(v5_rows, dataset, "fft"))
        v5 = best_by_mae(rows_for(v5_rows, dataset, "reweight"))
        v6 = best_by_mae(rows_for(v6_rows, dataset, "normalized_reweight"))
        k = "-"
        for row in (v6, v5, fft):
            if row:
                k = str(int(row["num_refine"]) + 1)
                break
        lines.append(
            f"| {dataset} | {k} | {fmt(fft['test_mae'] if fft else None)} | "
            f"{fmt(v5['spectral_alpha'] if v5 else None, 2)} | "
            f"{fmt(v5['test_mae'] if v5 else None)} | "
            f"{fmt(v6['spectral_alpha'] if v6 else None, 2)} | "
            f"{fmt(v6['test_mae'] if v6 else None)} | "
            f"{fmt(v6['test_mse'] if v6 else None)} | "
            f"{pct_delta(v6['test_mae'] if v6 else None, fft['test_mae'] if fft else None)} | "
            f"{pct_delta(v6['test_mae'] if v6 else None, v5['test_mae'] if v5 else None)} | "
            f"{PAPER_MAE[dataset]:.3f} |"
        )

    lines += [
        "",
        "## v6 Alpha Ablation",
        "",
        "| Dataset | Alpha | Test MAE | Test MSE | Vali MSE | Log | Gate Weights |",
        "|---------|-------|----------|----------|----------|-----|--------------|",
    ]
    for dataset in DATASETS:
        rows = sorted(rows_for(v6_rows, dataset, "normalized_reweight"), key=lambda r: float(r["spectral_alpha"]))
        for row in rows:
            lines.append(
                f"| {dataset} | {fmt(row['spectral_alpha'], 2)} | "
                f"{fmt(row['test_mae'])} | {fmt(row['test_mse'])} | "
                f"{fmt(row['best_vali_mse'], 6)} | `{row['log_path']}` | "
                f"`{row['gate_weights_path']}` |"
            )

    all_v6 = read_rows(V6_CSV)
    ok = sum(1 for r in all_v6 if r.get("status") in {"success", "skipped"})
    failed = sum(1 for r in all_v6 if r.get("status") == "failed")
    lines += [
        "",
        "## Run Counts",
        "",
        f"- normalized_reweight: {len(all_v6)} recorded ({ok} ok, {failed} failed)",
    ]

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
