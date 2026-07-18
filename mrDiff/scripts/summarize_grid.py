#!/usr/bin/env python3
"""Summarize grid search results vs paper Table 1/2."""

from __future__ import annotations

import csv
from pathlib import Path

try:
    import yaml
except ImportError:
    raise SystemExit("PyYAML required: pip install pyyaml")

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "scripts" / "experiment_grid.yaml"
RESULTS_CSV = ROOT / "results" / "grid_search.csv"
SUMMARY_MD = ROOT / "results" / "grid_summary.md"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def read_rows() -> list[dict[str, str]]:
    if not RESULTS_CSV.exists():
        return []
    with open(RESULTS_CSV, newline="") as f:
        return list(csv.DictReader(f))


def best_row(rows: list[dict], phase: str, name: str) -> dict | None:
    candidates = [
        r for r in rows
        if r.get("phase") == phase
        and r.get("dataset_name") == name
        and r.get("status") in ("success", "skipped")
        and r.get("best_vali_mse")
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda r: float(r["best_vali_mse"]))


def fmt(v: str | None, digits: int = 4) -> str:
    if not v:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except ValueError:
        return v


def pct_gap(ours: str | None, paper: float) -> str:
    if not ours:
        return "-"
    o = float(ours)
    if paper == 0:
        return "-"
    gap = (o - paper) / paper * 100
    sign = "+" if gap > 0 else ""
    return f"{sign}{gap:.1f}%"


def main() -> None:
    cfg = load_config()
    rows = read_rows()
    targets_s = cfg["paper_targets"]["univariate"]
    targets_m = cfg["paper_targets"]["multivariate"]

    lines = [
        "# mr-Diff Grid Search Summary",
        "",
        f"Generated from `{RESULTS_CSV.relative_to(ROOT)}`.",
        "",
        "## Best L (Phase L, univariate)",
        "",
        "| Dataset | Best L | Vali MSE | Test MAE | Test MSE | Paper MAE | Gap |",
        "|---------|--------|----------|----------|----------|-----------|-----|",
    ]

    for ds in cfg["datasets"]:
        name = ds["name"]
        r = best_row(rows, "L", name)
        paper = targets_s[name]
        lines.append(
            f"| {name} | {r['seq_len'] if r else '-'} | "
            f"{fmt(r['best_vali_mse'] if r else None, 6)} | "
            f"{fmt(r['test_mae'] if r else None)} | "
            f"{fmt(r['test_mse'] if r else None)} | {paper:.3f} | "
            f"{pct_gap(r['test_mae'] if r else None, paper)} |"
        )

    lines += [
        "",
        "## Best S (Phase S, univariate)",
        "",
        "| Dataset | L | smoothed_factors | Vali MSE | Test MAE | Test MSE | Paper MAE | Gap |",
        "|---------|---|------------------|----------|----------|----------|-----------|-----|",
    ]

    for ds in cfg["datasets"]:
        name = ds["name"]
        r = best_row(rows, "S", name)
        paper = targets_s[name]
        factors = r["smoothed_factors"] if r else "-"
        lines.append(
            f"| {name} | {r['seq_len'] if r else '-'} | {factors} | "
            f"{fmt(r['best_vali_mse'] if r else None, 6)} | "
            f"{fmt(r['test_mae'] if r else None)} | "
            f"{fmt(r['test_mse'] if r else None)} | {paper:.3f} | "
            f"{pct_gap(r['test_mae'] if r else None, paper)} |"
        )

    lines += [
        "",
        "## Multivariate (Phase M, Table 2)",
        "",
        "| Dataset | L | smoothed_factors | Test MAE | Test MSE | Paper MAE | Gap | Status |",
        "|---------|---|------------------|----------|----------|-----------|-----|--------|",
    ]

    for ds in cfg["datasets"]:
        name = ds["name"]
        r = next((x for x in rows if x.get("phase") == "M" and x.get("dataset_name") == name), None)
        paper = targets_m[name]
        status = r["status"] if r else "pending"
        lines.append(
            f"| {name} | {r['seq_len'] if r else '-'} | "
            f"{r['smoothed_factors'] if r else '-'} | "
            f"{fmt(r['test_mae'] if r else None)} | "
            f"{fmt(r['test_mse'] if r else None)} | {paper:.3f} | "
            f"{pct_gap(r['test_mae'] if r else None, paper)} | {status} |"
        )

    lines += [
        "",
        "## Run counts",
        "",
    ]
    for phase in ("L", "S", "M"):
        phase_rows = [r for r in rows if r.get("phase") == phase]
        ok = sum(1 for r in phase_rows if r.get("status") in ("success", "skipped"))
        fail = sum(1 for r in phase_rows if r.get("status") == "failed")
        oom = sum(1 for r in phase_rows if r.get("status") == "oom")
        lines.append(f"- Phase {phase}: {len(phase_rows)} recorded ({ok} ok, {fail} failed, {oom} oom)")

    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {SUMMARY_MD}")


if __name__ == "__main__":
    main()
