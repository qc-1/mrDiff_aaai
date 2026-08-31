#!/usr/bin/env python3
"""Summarize fixed Safe-ASG grid with validation-selection tables."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
GRID_CSV = ROOT / "results" / "fixed_safe_asg_grid.csv"
REVALIDATED_CSV = ROOT / "results" / "fixed_safe_asg_grid_revalidated.csv"
V5_CSV = ROOT / "results" / "asg_v5_univariate.csv"
V6_CSV = ROOT / "results" / "asg_v6_univariate.csv"
SAFE_CSV = ROOT / "results" / "safe_asg_univariate.csv"
LEARNABLE_CSV = ROOT / "results" / "learnable_safe_asg_univariate.csv"
SUMMARY_MD = ROOT / "results" / "fixed_safe_asg_grid_summary.md"

DATASETS = ["ETTh1", "ETTm1", "Weather", "Caiso"]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ok(row: dict[str, str]) -> bool:
    return row.get("status") in {"success", "reused"} or "vali_mae_at_saved_checkpoint" in row.get("source", "")


def rows_for(rows: list[dict[str, str]], dataset: str, mode: str | None = None) -> list[dict[str, str]]:
    out = [r for r in rows if r.get("dataset_name") == dataset]
    if mode is not None:
        out = [r for r in out if r.get("mode") == mode]
    return out


def best(rows: list[dict[str, str]], key: str) -> dict[str, str] | None:
    candidates = [r for r in rows if ok(r) and r.get(key)]
    if not candidates:
        return None
    return min(candidates, key=lambda r: float(r[key]))


def best_old(rows: list[dict[str, str]], dataset: str, mode: str, key: str = "test_mae") -> dict[str, str] | None:
    candidates = [
        r for r in rows
        if r.get("dataset_name") == dataset
        and r.get("mode") == mode
        and r.get("status") in {"success", "skipped"}
        and r.get(key)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda r: float(r[key]))


def fmt(value: str | None, digits: int = 4) -> str:
    if not value:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except ValueError:
        return value


def pct(new: str | None, base: str | None) -> str:
    if not new or not base:
        return "-"
    n = float(new)
    b = float(base)
    if b == 0:
        return "-"
    d = (n - b) / b * 100
    return f"{'+' if d > 0 else ''}{d:.1f}%"


def cfg(row: dict[str, str] | None) -> str:
    if not row:
        return "-"
    return f"a={fmt(row.get('spectral_alpha'), 2)}, rho={fmt(row.get('spectral_rho'), 2)}"


def selected_test(row: dict[str, str] | None, selector: str) -> tuple[str | None, str | None]:
    if not row:
        return None, None
    if selector == "mse":
        return row.get("test_mae_mse_selected"), row.get("test_mse_mse_selected")
    if selector == "mae":
        return row.get("test_mae_mae_selected") or row.get("test_mae_mse_selected"), row.get("test_mse_mae_selected") or row.get("test_mse_mse_selected")
    return row.get("oracle_test_mae"), row.get("oracle_test_mse")


def append_table(lines: list[str], title: str, grid_rows: list[dict[str, str]], selector: str, v5_rows, v6_rows, safe_rows, learn_rows) -> None:
    sel_key = {"mse": "best_vali_mse", "mae": "best_vali_mae", "oracle": "oracle_test_mae"}[selector]
    lines += [
        "",
        f"## {title}",
        "",
        "| Dataset | Selected Safe Config | Safe MAE | Safe MSE | FFT MAE | v5 MAE | v6 MAE | Prev Safe Best MAE | Learnable MAE | Safe vs FFT | Status |",
        "|---------|----------------------|----------|----------|---------|--------|--------|--------------------|---------------|-------------|--------|",
    ]
    for dataset in DATASETS:
        safe_grid = best(rows_for(grid_rows, dataset), sel_key)
        safe_mae, safe_mse = selected_test(safe_grid, selector)
        fft = best_old(v5_rows, dataset, "fft")
        v5 = best_old(v5_rows, dataset, "reweight")
        v6 = best_old(v6_rows, dataset, "normalized_reweight")
        prev_safe = best_old(safe_rows, dataset, "safe")
        learn = best_old(learn_rows, dataset, "learnable_safe")
        lines.append(
            f"| {dataset} | {cfg(safe_grid)} | {fmt(safe_mae)} | {fmt(safe_mse)} | "
            f"{fmt(fft.get('test_mae') if fft else None)} | {fmt(v5.get('test_mae') if v5 else None)} | "
            f"{fmt(v6.get('test_mae') if v6 else None)} | {fmt(prev_safe.get('test_mae') if prev_safe else None)} | "
            f"{fmt(learn.get('test_mae') if learn else None)} | {pct(safe_mae, fft.get('test_mae') if fft else None)} | "
            f"{safe_grid.get('status') if safe_grid else '-'} |"
        )


def main() -> None:
    grid_path = REVALIDATED_CSV if REVALIDATED_CSV.exists() else GRID_CSV
    grid_rows = read_rows(grid_path)
    v5_rows = read_rows(V5_CSV)
    v6_rows = read_rows(V6_CSV)
    safe_rows = read_rows(SAFE_CSV)
    learn_rows = read_rows(LEARNABLE_CSV)

    lines = [
        "# Fixed Safe-ASG Grid Summary",
        "",
        f"Generated from `{grid_path.relative_to(ROOT) if grid_path.exists() else grid_path}`.",
        "",
        "Selection tables use: validation MSE, validation MAE, and oracle test MAE. Oracle is for debugging only.",
    ]
    append_table(lines, "Validation-MSE Selected", grid_rows, "mse", v5_rows, v6_rows, safe_rows, learn_rows)
    append_table(lines, "Validation-MAE Selected", grid_rows, "mae", v5_rows, v6_rows, safe_rows, learn_rows)
    append_table(lines, "Oracle Test-MAE Selected", grid_rows, "oracle", v5_rows, v6_rows, safe_rows, learn_rows)

    lines += [
        "",
        "## Grid Rows",
        "",
        "| Dataset | Alpha | Rho | Status | Source | Vali MSE | Vali MAE | MSE-Selected MAE | MAE-Selected MAE | Oracle MAE | Log |",
        "|---------|-------|-----|--------|--------|----------|----------|------------------|------------------|------------|-----|",
    ]
    for row in sorted(grid_rows, key=lambda r: (r.get("dataset_name", ""), float(r.get("spectral_alpha") or 0), float(r.get("spectral_rho") or 0))):
        lines.append(
            f"| {row.get('dataset_name')} | {fmt(row.get('spectral_alpha'), 2)} | {fmt(row.get('spectral_rho'), 2)} | "
            f"{row.get('status', '')} | {row.get('source', '')} | {fmt(row.get('best_vali_mse'), 6)} | "
            f"{fmt(row.get('best_vali_mae'), 6)} | {fmt(row.get('test_mae_mse_selected'))} | "
            f"{fmt(row.get('test_mae_mae_selected'))} | {fmt(row.get('oracle_test_mae'))} | `{row.get('log_path', '')}` |"
        )

    total = len(grid_rows)
    statuses = {}
    for row in grid_rows:
        statuses[row.get("status", "")] = statuses.get(row.get("status", ""), 0) + 1
    lines += [
        "",
        "## Run Counts",
        "",
        f"- total rows: {total}",
        "- statuses: " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items())),
    ]

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
