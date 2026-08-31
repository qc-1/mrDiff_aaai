# ASR-Diff v2 Univariate Summary

Generated from `results/asr_v2_univariate.csv`.

All 27 ASR-Diff v2 univariate experiments finished successfully.

`R` is `--num_refine`; total diffusion workers / stages are `K = R + 1`.

## R/K Ablation

| Dataset | R=0 / K=1 MAE | R=0 / K=1 MSE | R=1 / K=2 MAE | R=1 / K=2 MSE | R=2 / K=3 MAE | R=2 / K=3 MSE |
|---------|---------------|---------------|---------------|---------------|---------------|---------------|
| Exchange | 0.1054 | 0.0203 | 0.1034 | 0.0197 | 0.1044 | 0.0199 |
| ETTh1 | 0.2233 | 0.0827 | 0.2359 | 0.1141 | 0.2110 | 0.0751 |
| ETTm1 | 0.1628 | 0.0484 | 0.1683 | 0.0553 | 0.1758 | 0.0638 |
| Electricity | 0.3491 | 0.2810 | 0.3919 | 0.3211 | 0.3930 | 0.3284 |
| Traffic | 0.2053 | 0.1225 | 0.2171 | 0.1335 | 0.2305 | 0.1394 |
| Wind | 1.2688 | 2.5857 | 1.3031 | 2.9185 | 1.3372 | 3.1589 |
| Weather | 0.0635 | 0.0082 | 0.0624 | 0.0074 | 0.0633 | 0.0088 |
| Caiso | 0.2244 | 0.1416 | 0.3015 | 0.2801 | 0.3241 | 0.3416 |
| NorPool | 0.6903 | 0.8516 | 0.7263 | 1.0575 | 0.7629 | 1.3112 |

## Best v2 vs Baselines

| Dataset | Best R | Best K | v2 MAE | v2 MSE | v1 Best MAE | v1 Best MSE | Grid MAE | Grid MSE | Paper MAE | v2 vs Grid MAE | v2 vs Paper MAE |
|---------|--------|--------|--------|--------|-------------|-------------|----------|----------|-----------|----------------|-----------------|
| Exchange | 1 | 2 | 0.1034 | 0.0197 | 0.1042 | 0.0194 | 0.1018 | 0.0188 | 0.094 | +1.6% | +10.0% |
| ETTh1 | 2 | 3 | 0.2110 | 0.0751 | 0.2233 | 0.0827 | 0.2301 | 0.0887 | 0.196 | -8.3% | +7.7% |
| ETTm1 | 0 | 1 | 0.1628 | 0.0484 | 0.1628 | 0.0484 | 0.1626 | 0.0486 | 0.149 | +0.1% | +9.2% |
| Electricity | 0 | 1 | 0.3491 | 0.2810 | 0.3491 | 0.2810 | 0.3883 | 0.2928 | 0.332 | -10.1% | +5.2% |
| Traffic | 0 | 1 | 0.2053 | 0.1225 | 0.2053 | 0.1225 | 0.2028 | 0.1231 | 0.197 | +1.2% | +4.2% |
| Wind | 0 | 1 | 1.2688 | 2.5857 | 1.2688 | 2.5857 | 1.2905 | 2.7798 | 1.168 | -1.7% | +8.6% |
| Weather | 1 | 2 | 0.0624 | 0.0074 | 0.0635 | 0.0082 | 0.1049 | 0.0223 | 0.032 | -40.5% | +95.0% |
| Caiso | 0 | 1 | 0.2244 | 0.1416 | 0.2244 | 0.1416 | 0.2271 | 0.1481 | 0.212 | -1.2% | +5.8% |
| NorPool | 0 | 1 | 0.6903 | 0.8516 | 0.6903 | 0.8516 | 0.7104 | 0.8854 | 0.609 | -2.8% | +13.3% |

## Observations

- v2 fixes the most important v1 failure on ETTh1: the best setting moves from K=1 to K=3 and improves MAE from 0.2233 to 0.2110, MSE from 0.0827 to 0.0751.
- Weather also benefits from one residual refinement: K=2 reaches MAE 0.0624 and MSE 0.0074, better than v1 K=1 and far better than the previous grid.
- Multi-stage refinement is still not generally reliable. K=2/K=3 degrades ETTm1, Electricity, Traffic, Wind, Caiso, and NorPool.
- Against the paper MAE targets, best v2 remains worse on all 9 univariate datasets, but closes the gap versus the local grid on 6/9 datasets: ETTh1, Electricity, Wind, Weather, Caiso, and NorPool.
- Compared with v1, v2 gives meaningful gains on ETTh1, small gains on Exchange/Weather, and keeps the same K=1 behavior on datasets where refinement is harmful.

## Artifacts

- Results CSV: `results/asr_v2_univariate.csv`
- Logs: `logs/asr_v2/`
- Runner: `scripts/run_asr_v2_univariate.py`
