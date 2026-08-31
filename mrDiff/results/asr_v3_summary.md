# ASR-Diff v3 Summary

Generated from `results/asr_v3_univariate.csv`.

This run completed the ETTh1 gating experiment from `answerv3_6.md`. Because v3 did not improve ETTh1 versus v2, the full 9-dataset run was not started.

`R` is `--num_refine`; total diffusion workers / stages are `K = R + 1`.

## ETTh1 v3 Ablation

| residual_energy_ratio | R=0 / K=1 MAE | R=0 / K=1 MSE | R=1 / K=2 MAE | R=1 / K=2 MSE | R=2 / K=3 MAE | R=2 / K=3 MSE |
|-----------------------|---------------|---------------|---------------|---------------|---------------|---------------|
| 0.5 | 0.2233 | 0.0827 | 0.2331 | 0.1101 | 0.2460 | 0.1264 |
| 0.8 | 0.2233 | 0.0827 | 0.2353 | 0.1132 | 0.2488 | 0.1319 |
| 0.9 | 0.2233 | 0.0827 | 0.2357 | 0.1139 | 0.2506 | 0.1320 |

## ETTh1 Comparison

| Method | Best K | Best MAE | Best MSE |
|--------|--------|----------|----------|
| v1 | 1 | 0.2233 | 0.0827 |
| v2 | 3 | 0.2110 | 0.0751 |
| v3 | 1 | 0.2233 | 0.0827 |
| Grid reproduction | - | 0.2301 | 0.0887 |
| Paper | - | 0.196 | - |

## Notes

- v3 preserves the v2 base-only behavior when `K=1`; the repeated ratios produce identical ETTh1 results.
- Frequency-filtered residual targets did not improve recursive refinement on ETTh1. The best refinement result is `K=2, ratio=0.5` with MAE 0.2331, still worse than both v2 K=3 and base-only K=1.
- Increasing the retained residual energy ratio from 0.5 to 0.9 monotonically worsens ETTh1 refinement in this run, suggesting the selected residual target still introduces error accumulation rather than useful correction.
- Per the confirmed experiment gate, the full 9-dataset v3 run should wait for a revised design or explicit override.

## Artifacts

- Results CSV: `results/asr_v3_univariate.csv`
- Logs: `logs/asr_v3/`
- Runner: `scripts/run_asr_v3_univariate.py`
