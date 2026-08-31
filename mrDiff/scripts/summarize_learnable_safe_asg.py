#!/usr/bin/env python3
"""Summarize Learnable Safe-ASG sanity results."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
V5_CSV = ROOT / "results" / "asg_v5_univariate.csv"
V6_CSV = ROOT / "results" / "asg_v6_univariate.csv"
SAFE_CSV = ROOT / "results" / "safe_asg_univariate.csv"
LEARNABLE_CSV = ROOT / "results" / "learnable_safe_asg_univariate.csv"
SUMMARY_MD = ROOT / "results" / "learnable_safe_asg_summary.md"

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


def best_by_vali(rows: list[dict[str, str]]) -> dict[str, str] | None:
    candidates = [r for r in rows if r.get("best_vali_mse")]
    if not candidates:
        return None
    return min(candidates, key=lambda r: float(r["best_vali_mse"]))


def best_by_mae(rows: list[dict[str, str]]) -> dict[str, str] | None:
    candidates = [r for r in rows if r.get("test_mae")]
    if not candidates:
        return None
    return min(candidates, key=lambda r: float(r["test_mae"]))


def select(rows: list[dict[str, str]], dataset: str, mode: str, by: str) -> dict[str, str] | None:
    candidates = rows_for(rows, dataset, mode)
    return best_by_vali(candidates) if by == "vali" else best_by_mae(candidates)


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


def row_label(row: dict[str, str] | None) -> str:
    if not row:
        return "-"
    mode = row.get("mode", "")
    if mode == "safe":
        return f"rho={fmt(row.get('spectral_rho'), 2)}"
    if mode == "learnable_safe":
        return f"a={fmt(row.get('spectral_alpha'), 2)}, init={fmt(row.get('rho_init'), 2)}"
    if row.get("spectral_alpha"):
        return f"a={fmt(row.get('spectral_alpha'), 2)}"
    return mode or "-"


def append_comparison_table(lines: list[str], title: str, selector: str, v5_rows, v6_rows, safe_rows, learn_rows) -> None:
    lines += [
        "",
        f"## {title}",
        "",
        "| Dataset | K | FFT MAE | v5 Reweight MAE | v6 Normalized MAE | Fixed Safe MAE | Learnable Safe MAE | Learnable MSE | Learnable vs FFT | Learnable vs Fixed Safe | Learnable Config | Fixed Safe Config | Paper MAE |",
        "|---------|---|---------|-----------------|-------------------|----------------|--------------------|---------------|------------------|-------------------------|------------------|-------------------|-----------|",
    ]
    for dataset in DATASETS:
        fft = select(v5_rows, dataset, "fft", selector)
        v5 = select(v5_rows, dataset, "reweight", selector)
        v6 = select(v6_rows, dataset, "normalized_reweight", selector)
        safe = select(safe_rows, dataset, "safe", selector)
        learn = select(learn_rows, dataset, "learnable_safe", selector)
        k = "-"
        for row in (learn, safe, v6, v5, fft):
            if row and row.get("num_refine"):
                k = str(int(row["num_refine"]) + 1)
                break
        lines.append(
            f"| {dataset} | {k} | {fmt(fft.get('test_mae') if fft else None)} | "
            f"{fmt(v5.get('test_mae') if v5 else None)} | "
            f"{fmt(v6.get('test_mae') if v6 else None)} | "
            f"{fmt(safe.get('test_mae') if safe else None)} | "
            f"{fmt(learn.get('test_mae') if learn else None)} | "
            f"{fmt(learn.get('test_mse') if learn else None)} | "
            f"{pct_delta(learn.get('test_mae') if learn else None, fft.get('test_mae') if fft else None)} | "
            f"{pct_delta(learn.get('test_mae') if learn else None, safe.get('test_mae') if safe else None)} | "
            f"{row_label(learn)} | {row_label(safe)} | {PAPER_MAE[dataset]:.3f} |"
        )


def main() -> None:
    v5_rows = ok_rows(read_rows(V5_CSV))
    v6_rows = ok_rows(read_rows(V6_CSV))
    safe_rows = ok_rows(read_rows(SAFE_CSV))
    learn_rows = ok_rows(read_rows(LEARNABLE_CSV))

    lines = [
        "# Learnable Safe-ASG Univariate Summary",
        "",
        f"Generated from `{LEARNABLE_CSV.relative_to(ROOT)}` with references from v5/v6/fixed Safe-ASG CSVs.",
        "",
        "Learnable Safe-ASG uses `A * (1 + rho*(s_norm - 1))`, where `s_norm = (1 + alpha*w) / mean_F(1 + alpha*w)` and `rho = sigmoid(RhoNet(pool(A,E,w)))` with one rho per sample.",
        "",
        "The paper-facing table selects each method/config by validation MSE. The oracle table selects by test MAE for debugging only.",
    ]

    append_comparison_table(lines, "Validation-Selected Comparison", "vali", v5_rows, v6_rows, safe_rows, learn_rows)
    append_comparison_table(lines, "Oracle Test-Best Comparison", "mae", v5_rows, v6_rows, safe_rows, learn_rows)

    lines += [
        "",
        "## Learnable Safe-ASG Runs",
        "",
        "| Dataset | Alpha | Rho Init | Test MAE | Test MSE | Vali MSE | Rho Mean | Rho Std | Rho Min | Rho Max | Log | Rho Values |",
        "|---------|-------|----------|----------|----------|----------|----------|---------|---------|---------|-----|------------|",
    ]
    for dataset in DATASETS:
        rows = sorted(
            rows_for(learn_rows, dataset, "learnable_safe"),
            key=lambda r: (float(r.get("spectral_alpha") or 0.0), float(r.get("rho_init") or 0.0)),
        )
        for row in rows:
            lines.append(
                f"| {dataset} | {fmt(row.get('spectral_alpha'), 2)} | {fmt(row.get('rho_init'), 2)} | "
                f"{fmt(row.get('test_mae'))} | {fmt(row.get('test_mse'))} | {fmt(row.get('best_vali_mse'), 6)} | "
                f"{fmt(row.get('rho_mean'), 6)} | {fmt(row.get('rho_std'), 6)} | "
                f"{fmt(row.get('rho_min'), 6)} | {fmt(row.get('rho_max'), 6)} | "
                f"`{row.get('log_path', '')}` | `{row.get('rho_values_path', '')}` |"
            )

    all_learn = read_rows(LEARNABLE_CSV)
    ok = sum(1 for r in all_learn if r.get("status") in {"success", "skipped"})
    failed = sum(1 for r in all_learn if r.get("status") == "failed")
    lines += [
        "",
        "## Run Counts",
        "",
        f"- learnable_safe: {len(all_learn)} recorded ({ok} ok, {failed} failed)",
    ]

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
