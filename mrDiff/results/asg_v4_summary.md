# ASG-Diff v4 Univariate Summary

Generated from `results/asg_v4_univariate.csv`.

All 27 v4 univariate experiments finished successfully. The run compares:

- `mrdiff`: original mr-Diff reproduction without ASR guidance.
- `fft`: v2 FFT-style spectral guidance using each dataset's v2-best `num_refine`.
- `asg`: v4 Adaptive Spectral Gated guidance using the same `num_refine` as `fft`.

`K = num_refine + 1` for `fft` and `asg`; `mrdiff` has no ASR refinement stage.

## Main Comparison

| Dataset | FFT/ASG K | mr-Diff MAE | mr-Diff MSE | FFT MAE | FFT MSE | ASG MAE | ASG MSE | ASG vs FFT MAE | ASG vs mr-Diff MAE | Paper MAE | ASG vs Paper MAE |
|---------|-----------|-------------|-------------|---------|---------|---------|---------|----------------|--------------------|-----------|------------------|
| Exchange | 2 | 0.1026 | 0.0190 | 0.1034 | 0.0197 | 0.1099 | 0.0229 | +6.3% | +7.0% | 0.094 | +16.9% |
| ETTh1 | 3 | 0.2332 | 0.0904 | 0.2110 | 0.0751 | 0.2098 | 0.0740 | -0.6% | -10.0% | 0.196 | +7.0% |
| ETTm1 | 1 | 0.1625 | 0.0487 | 0.1628 | 0.0484 | 0.1590 | 0.0434 | -2.3% | -2.2% | 0.149 | +6.7% |
| Electricity | 1 | 0.3807 | 0.3033 | 0.3491 | 0.2810 | 0.3541 | 0.2785 | +1.4% | -7.0% | 0.332 | +6.7% |
| Traffic | 1 | 0.2023 | 0.1239 | 0.2053 | 0.1225 | 0.2007 | 0.1224 | -2.2% | -0.8% | 0.197 | +1.9% |
| Wind | 1 | 1.3549 | 2.8709 | 1.2688 | 2.5857 | 1.2490 | 2.6364 | -1.6% | -7.8% | 1.168 | +6.9% |
| Weather | 2 | 0.0622 | 0.0338 | 0.0624 | 0.0074 | 0.0957 | 0.0371 | +53.3% | +53.9% | 0.032 | +199.0% |
| Caiso | 1 | 0.2249 | 0.1497 | 0.2244 | 0.1416 | 0.3045 | 0.2352 | +35.7% | +35.4% | 0.212 | +43.7% |
| NorPool | 1 | 0.7123 | 0.8918 | 0.6903 | 0.8516 | 0.6981 | 0.8465 | +1.1% | -2.0% | 0.609 | +14.6% |

## Findings

- ASG improves MAE over FFT guidance on 4/9 datasets: ETTh1, ETTm1, Traffic, and Wind.
- ASG improves over mr-Diff on 6/9 datasets: ETTh1, ETTm1, Electricity, Traffic, Wind, and NorPool.
- ASG is clearly harmful on Weather and Caiso, and also weaker on Exchange.
- Electricity and NorPool show a mixed pattern: ASG slightly worsens MAE versus FFT but improves MSE.
- The strongest positive ASG result is ETTm1, where MAE improves from FFT 0.1628 to 0.1590 and MSE improves from 0.0484 to 0.0434.
- The strongest negative ASG result is Weather, where MAE worsens from FFT 0.0624 to 0.0957.
- ASG still does not beat the paper MAE on any of the 9 univariate datasets.

## Gate Weight Artifacts

ASG test runs save average spectral gate weights as:

`checkpoints/<setting>/spectral_gate_weights.csv`

These files contain:

| Column | Meaning |
|--------|---------|
| `frequency_index` | rFFT frequency-bin index |
| `average_weight` | mean gate weight over test batches, samples, and channels |

## Notes

- v4 did not use v3 frequency-filtered residual targets. All v4 runs set `use_asr_v3=False`.
- The runner disables large test artifacts with `--save_test_artifacts False`; logs, metrics, checkpoints, and gate weights are retained.
- During the first run the filesystem filled up because older checkpoints contained many large `pred.npy`, `true.npy`, and PNG files. Those regenerable test artifacts were removed, and `/root/mrDiff/mrDiff.zip` was deleted to restore space.

## Artifacts

- Results CSV: `results/asg_v4_univariate.csv`
- Logs: `logs/asg_v4/`
- Runner: `scripts/run_asg_v4_univariate.py`
