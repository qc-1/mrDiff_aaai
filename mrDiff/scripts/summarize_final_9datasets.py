#!/usr/bin/env python3
"""Summarize final 9-dataset main results and existing ablations."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
FINAL_CSV = ROOT / "results" / "final_9datasets_main.csv"
SUMMARY_MD = ROOT / "results" / "final_9datasets_summary.md"

V5_CSV = ROOT / "results" / "asg_v5_univariate.csv"
V6_CSV = ROOT / "results" / "asg_v6_univariate.csv"
FIXED_SAFE_CSV = ROOT / "results" / "fixed_safe_asg_grid_revalidated.csv"
SAFE_CSV = ROOT / "results" / "safe_asg_univariate.csv"
LEARNABLE_CSV = ROOT / "results" / "learnable_safe_asg_univariate.csv"
RESIDUAL_CSV = ROOT / "results" / "residual_safe_asg_univariate.csv"

DATASETS = ["Exchange", "ETTh1", "ETTm1", "Electricity", "Traffic", "Wind", "Weather", "Caiso", "NorPool"]
ABLATION_DATASETS = ["ETTh1", "ETTm1", "Weather", "Caiso"]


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


def fmt(x: float | str | None, ndigits: int = 4) -> str:
    if x in {None, ""}:
        return "-"
    return f"{float(x):.{ndigits}f}"


def pct(new: float | None, base: float | None) -> str:
    if new is None or base is None or base == 0:
        return "-"
    return f"{(new - base) / base * 100:+.1f}%"


def final_row(rows: list[dict[str, str]], dataset: str, method: str) -> dict[str, str] | None:
    matches = [r for r in rows if r.get("dataset") == dataset and r.get("method") == method and ok(r)]
    return matches[-1] if matches else None


def source_status(rows: list[dict[str, str]], dataset: str, method: str) -> str:
    row = final_row(rows, dataset, method)
    return row.get("status", "missing") if row else "missing"


def rows_for(rows: list[dict[str, str]], dataset: str, mode: str | None = None) -> list[dict[str, str]]:
    out = [r for r in rows if ok(r) and r.get("dataset_name") == dataset]
    if mode is not None:
        out = [r for r in out if r.get("mode") == mode or r.get("asg_mode") == mode]
    return out


def best(rows: list[dict[str, str]], key: str) -> dict[str, str] | None:
    valid = [r for r in rows if val(r, key) is not None]
    return min(valid, key=lambda r: val(r, key)) if valid else None


def fixed_residual(rows: list[dict[str, str]], dataset: str) -> dict[str, str] | None:
    matches = [
        r for r in rows_for(rows, dataset, "residual_safe")
        if float(r.get("spectral_alpha") or -1) == 0.25
        and float(r.get("spectral_rho") or -1) == 0.25
        and float(r.get("residual_lambda") or -1) == 0.10
    ]
    return matches[-1] if matches else None


def old_best(rows: list[dict[str, str]], dataset: str, mode: str) -> dict[str, str] | None:
    return best(rows_for(rows, dataset, mode), "test_mae")


def fixed_safe_best(rows: list[dict[str, str]], dataset: str) -> dict[str, str] | None:
    return best(rows_for(rows, dataset), "best_vali_mse")


def fixed_safe_mae(row: dict[str, str] | None) -> float | None:
    if not row:
        return None
    if "test_mae_mse_selected" in row:
        return val(row, "test_mae_mse_selected")
    return val(row, "test_mae")


def fixed_safe_mse(row: dict[str, str] | None) -> float | None:
    if not row:
        return None
    if "test_mse_mse_selected" in row:
        return val(row, "test_mse_mse_selected")
    return val(row, "test_mse")


def main() -> int:
    final_rows = read_rows(FINAL_CSV)
    v5_rows = read_rows(V5_CSV)
    v6_rows = read_rows(V6_CSV)
    fixed_rows = read_rows(FIXED_SAFE_CSV)
    safe_rows = read_rows(SAFE_CSV)
    learn_rows = read_rows(LEARNABLE_CSV)
    residual_rows = read_rows(RESIDUAL_CSV)

    lines = [
        "# Final 9-Dataset Results",
        "",
        f"Generated from `{FINAL_CSV.relative_to(ROOT)}`.",
        "",
        "Main Residual Safe-ASG config: `alpha=0.25, rho=0.25, residual_lambda=0.10`.",
        "",
        "The main table uses fixed Residual Safe-ASG results only. Existing sanity rows use validation-MSE-selected test metrics, not oracle test-best configs.",
        "",
        "## Main MAE Table",
        "",
        "| Dataset | mr-Diff MAE | FFT MAE | Residual Safe-ASG MAE | Residual vs mr-Diff | Residual vs FFT | Status |",
        "|---------|-------------|---------|------------------------|---------------------|-----------------|--------|",
    ]

    wins_mrdiff = wins_fft = complete = 0
    for dataset in DATASETS:
        mrdiff = final_row(final_rows, dataset, "mr-Diff")
        fft = final_row(final_rows, dataset, "FFT guidance")
        residual = final_row(final_rows, dataset, "Residual Safe-ASG")
        mrdiff_mae = val(mrdiff, "mae")
        fft_mae = val(fft, "mae")
        residual_mae = val(residual, "mae")
        if residual_mae is not None:
            complete += 1
        if residual_mae is not None and mrdiff_mae is not None and residual_mae < mrdiff_mae:
            wins_mrdiff += 1
        if residual_mae is not None and fft_mae is not None and residual_mae < fft_mae:
            wins_fft += 1
        status = "/".join([
            source_status(final_rows, dataset, "mr-Diff"),
            source_status(final_rows, dataset, "FFT guidance"),
            source_status(final_rows, dataset, "Residual Safe-ASG"),
        ])
        lines.append(
            f"| {dataset} | {fmt(mrdiff_mae)} | {fmt(fft_mae)} | {fmt(residual_mae)} | "
            f"{pct(residual_mae, mrdiff_mae)} | {pct(residual_mae, fft_mae)} | {status} |"
        )

    lines.extend([
        "",
        "## Main MSE Table",
        "",
        "| Dataset | mr-Diff MSE | FFT MSE | Residual Safe-ASG MSE | Residual vs mr-Diff | Residual vs FFT |",
        "|---------|-------------|---------|------------------------|---------------------|-----------------|",
    ])
    for dataset in DATASETS:
        mrdiff = final_row(final_rows, dataset, "mr-Diff")
        fft = final_row(final_rows, dataset, "FFT guidance")
        residual = final_row(final_rows, dataset, "Residual Safe-ASG")
        mrdiff_mse = val(mrdiff, "mse")
        fft_mse = val(fft, "mse")
        residual_mse = val(residual, "mse")
        lines.append(
            f"| {dataset} | {fmt(mrdiff_mse)} | {fmt(fft_mse)} | {fmt(residual_mse)} | "
            f"{pct(residual_mse, mrdiff_mse)} | {pct(residual_mse, fft_mse)} |"
        )

    lines.extend([
        "",
        "## Main Counts",
        "",
        f"- complete Residual Safe-ASG datasets: {complete}/9",
        f"- Residual Safe-ASG MAE wins vs mr-Diff: {wins_mrdiff}/9",
        f"- Residual Safe-ASG MAE wins vs FFT guidance: {wins_fft}/9",
        "",
        "## Existing Ablation MAE Table",
        "",
        "This table uses existing rows only and does not trigger reruns.",
        "",
        "| Dataset | FFT guidance | v5 reweight | v6 normalized_reweight | Fixed Safe-ASG | Learnable Safe-ASG | Fixed Residual Safe-ASG |",
        "|---------|--------------|-------------|------------------------|----------------|--------------------|-------------------------|",
    ])

    for dataset in ABLATION_DATASETS:
        fft = old_best(v5_rows, dataset, "fft")
        v5 = old_best(v5_rows, dataset, "reweight")
        v6 = old_best(v6_rows, dataset, "normalized_reweight")
        fixed = fixed_safe_best(fixed_rows, dataset) or old_best(safe_rows, dataset, "safe")
        learn = old_best(learn_rows, dataset, "learnable_safe")
        residual = fixed_residual(residual_rows, dataset)
        lines.append(
            f"| {dataset} | {fmt(val(fft, 'test_mae'))} | {fmt(val(v5, 'test_mae'))} | "
            f"{fmt(val(v6, 'test_mae'))} | {fmt(fixed_safe_mae(fixed))} | "
            f"{fmt(val(learn, 'test_mae'))} | {fmt(val(residual, 'test_mae_mse_selected'))} |"
        )

    lines.extend([
        "",
        "## Existing Ablation MSE Table",
        "",
        "| Dataset | FFT guidance | v5 reweight | v6 normalized_reweight | Fixed Safe-ASG | Learnable Safe-ASG | Fixed Residual Safe-ASG |",
        "|---------|--------------|-------------|------------------------|----------------|--------------------|-------------------------|",
    ])
    for dataset in ABLATION_DATASETS:
        fft = old_best(v5_rows, dataset, "fft")
        v5 = old_best(v5_rows, dataset, "reweight")
        v6 = old_best(v6_rows, dataset, "normalized_reweight")
        fixed = fixed_safe_best(fixed_rows, dataset) or old_best(safe_rows, dataset, "safe")
        learn = old_best(learn_rows, dataset, "learnable_safe")
        residual = fixed_residual(residual_rows, dataset)
        lines.append(
            f"| {dataset} | {fmt(val(fft, 'test_mse'))} | {fmt(val(v5, 'test_mse'))} | "
            f"{fmt(val(v6, 'test_mse'))} | {fmt(fixed_safe_mse(fixed))} | "
            f"{fmt(val(learn, 'test_mse'))} | {fmt(val(residual, 'test_mse_mse_selected'))} |"
        )

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
