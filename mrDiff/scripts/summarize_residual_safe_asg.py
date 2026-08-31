#!/usr/bin/env python3
"""Summarize anchored Residual Safe-ASG results."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESIDUAL_CSV = ROOT / "results" / "residual_safe_asg_univariate.csv"
V5_CSV = ROOT / "results" / "asg_v5_univariate.csv"
V6_CSV = ROOT / "results" / "asg_v6_univariate.csv"
FIXED_SAFE_CSV = ROOT / "results" / "fixed_safe_asg_grid_revalidated.csv"
SAFE_CSV = ROOT / "results" / "safe_asg_univariate.csv"
LEARNABLE_CSV = ROOT / "results" / "learnable_safe_asg_univariate.csv"
SUMMARY_MD = ROOT / "results" / "residual_safe_asg_summary.md"

DATASETS = ["ETTh1", "ETTm1", "Weather", "Caiso"]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def value(row: dict[str, str] | None, key: str) -> float | None:
    if not row:
        return None
    raw = row.get(key)
    if raw in {None, ""}:
        return None
    return float(raw)


def ok(row: dict[str, str]) -> bool:
    return row.get("status") in {"success", "skipped", "reused"}


def fmt(x, ndigits=4) -> str:
    if x in {None, ""}:
        return "-"
    return f"{float(x):.{ndigits}f}"


def pct(new, base) -> str:
    if new in {None, ""} or base in {None, ""}:
        return "-"
    base = float(base)
    if base == 0:
        return "-"
    return f"{(float(new) - base) / base * 100:+.1f}%"


def rows_for(rows: list[dict[str, str]], dataset: str, mode: str | None = None) -> list[dict[str, str]]:
    out = [r for r in rows if ok(r) and r.get("dataset_name") == dataset]
    if mode is not None:
        out = [r for r in out if r.get("mode") == mode or r.get("asg_mode") == mode]
    return out


def best(rows: list[dict[str, str]], key: str) -> dict[str, str] | None:
    valid = [r for r in rows if value(r, key) is not None]
    if not valid:
        return None
    return min(valid, key=lambda r: value(r, key))


def selected_test(row: dict[str, str] | None, selector: str) -> tuple[float | None, float | None]:
    if not row:
        return None, None
    if selector == "mse":
        return value(row, "test_mae_mse_selected"), value(row, "test_mse_mse_selected")
    if selector == "mae":
        return value(row, "test_mae_mae_selected"), value(row, "test_mse_mae_selected")
    if selector == "oracle":
        return value(row, "oracle_test_mae"), value(row, "oracle_test_mse")
    return None, None


def best_old(rows: list[dict[str, str]], dataset: str, mode: str) -> dict[str, str] | None:
    return best(rows_for(rows, dataset, mode), "test_mae")


def best_fixed_safe(rows: list[dict[str, str]], dataset: str, selector: str) -> dict[str, str] | None:
    key = {
        "mse": "best_vali_mse",
        "mae": "best_vali_mae",
        "oracle": "oracle_test_mae",
    }[selector]
    return best(rows_for(rows, dataset), key)


def cfg(row: dict[str, str] | None) -> str:
    if not row:
        return "-"
    return f"rho={fmt(row.get('spectral_rho'), 2)}, lambda={fmt(row.get('residual_lambda'), 2)}"


def fixed_cfg(row: dict[str, str] | None) -> str:
    if not row:
        return "-"
    return f"a={fmt(row.get('spectral_alpha'), 2)}, rho={fmt(row.get('spectral_rho'), 2)}"


def append_selection_table(lines: list[str], title: str, residual_rows, v5_rows, v6_rows, fixed_rows, safe_rows, learn_rows, selector: str) -> None:
    sel_key = {
        "mse": "best_vali_mse",
        "mae": "best_vali_mae",
        "oracle": "oracle_test_mae",
    }[selector]
    lines.append(f"## {title}")
    lines.append("")
    lines.append("| Dataset | Residual Config | Residual MAE | Residual MSE | FFT MAE | v5 MAE | v6 MAE | Fixed Safe MAE | Learnable MAE | vs FFT | vs Fixed Safe | vs Learnable | Status |")
    lines.append("|---------|-----------------|--------------|--------------|---------|--------|--------|----------------|---------------|--------|---------------|--------------|--------|")
    for dataset in DATASETS:
        residual = best(rows_for(residual_rows, dataset, "residual_safe"), sel_key)
        residual_mae, residual_mse = selected_test(residual, selector)
        fft = best_old(v5_rows, dataset, "fft")
        v5 = best_old(v5_rows, dataset, "reweight")
        v6 = best_old(v6_rows, dataset, "normalized_reweight")
        fixed_safe = best_fixed_safe(fixed_rows, dataset, selector) or best_old(safe_rows, dataset, "safe")
        learn = best_old(learn_rows, dataset, "learnable_safe")
        fixed_safe_mae = (
            selected_test(fixed_safe, selector)[0]
            if fixed_safe and "oracle_test_mae" in fixed_safe
            else value(fixed_safe, "test_mae")
        )
        lines.append(
            f"| {dataset} | {cfg(residual)} | {fmt(residual_mae)} | {fmt(residual_mse)} | "
            f"{fmt(value(fft, 'test_mae'))} | {fmt(value(v5, 'test_mae'))} | {fmt(value(v6, 'test_mae'))} | "
            f"{fmt(fixed_safe_mae)} | "
            f"{fmt(value(learn, 'test_mae'))} | {pct(residual_mae, value(fft, 'test_mae'))} | "
            f"{pct(residual_mae, fixed_safe_mae)} | "
            f"{pct(residual_mae, value(learn, 'test_mae'))} | {residual.get('status') if residual else '-'} |"
        )
    lines.append("")


def main() -> int:
    residual_rows = read_rows(RESIDUAL_CSV)
    v5_rows = read_rows(V5_CSV)
    v6_rows = read_rows(V6_CSV)
    fixed_rows = read_rows(FIXED_SAFE_CSV)
    safe_rows = read_rows(SAFE_CSV)
    learn_rows = read_rows(LEARNABLE_CSV)

    lines = [
        "# Residual Safe-ASG Summary",
        "",
        f"Generated from `{RESIDUAL_CSV.relative_to(ROOT)}`.",
        "",
        "Residual Safe-ASG uses the existing FFT guidance path as the anchor and injects a Safe-ASG correction.",
        "",
        "Formula: `c = c_base + residual_lambda * (c_safe - c_base)`.",
        "",
        "`c_base` is the existing `AdaptiveSpectralDecomposer -> SpectralGuidanceEncoder` path. `c_safe` is the Safe-ASG amplitude path.",
        "",
        "Selection tables use validation MSE, validation MAE, and oracle test MAE. Oracle is for debugging only.",
        "",
    ]
    append_selection_table(lines, "Validation-MSE Selected", residual_rows, v5_rows, v6_rows, fixed_rows, safe_rows, learn_rows, "mse")
    append_selection_table(lines, "Validation-MAE Selected", residual_rows, v5_rows, v6_rows, fixed_rows, safe_rows, learn_rows, "mae")
    append_selection_table(lines, "Oracle Test-MAE Selected", residual_rows, v5_rows, v6_rows, fixed_rows, safe_rows, learn_rows, "oracle")

    lines.append("## Residual Grid Rows")
    lines.append("")
    lines.append("| Dataset | Rho | Lambda | Status | Vali MSE | Vali MAE | MSE-Selected MAE | MAE-Selected MAE | Oracle MAE | Log |")
    lines.append("|---------|-----|--------|--------|----------|----------|------------------|------------------|------------|-----|")
    for row in sorted(residual_rows, key=lambda r: (r.get("dataset_name", ""), float(r.get("spectral_rho") or 0), float(r.get("residual_lambda") or 0))):
        lines.append(
            f"| {row.get('dataset_name')} | {fmt(row.get('spectral_rho'), 2)} | {fmt(row.get('residual_lambda'), 2)} | "
            f"{row.get('status')} | {fmt(row.get('best_vali_mse'), 6)} | {fmt(row.get('best_vali_mae'), 6)} | "
            f"{fmt(row.get('test_mae_mse_selected'))} | {fmt(row.get('test_mae_mae_selected'))} | "
            f"{fmt(row.get('oracle_test_mae'))} | `{row.get('log_path')}` |"
        )
    lines.append("")

    total = len(residual_rows)
    statuses = {}
    for row in residual_rows:
        statuses[row.get("status", "")] = statuses.get(row.get("status", ""), 0) + 1
    lines.append("## Run Counts")
    lines.append("")
    lines.append(f"- total rows: {total}")
    lines.append("- statuses: " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items())))

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
