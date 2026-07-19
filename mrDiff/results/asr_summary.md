# ASR-Diff Univariate Summary

Generated from `results/asr_univariate.csv`.

All 27 ASR-Diff univariate experiments finished successfully.

## K Ablation

| Dataset | K=1 MAE | K=1 MSE | K=2 MAE | K=2 MSE | K=3 MAE | K=3 MSE |
|---------|---------|---------|---------|---------|---------|---------|
| Exchange | 0.1054 | 0.0203 | 0.1042 | 0.0194 | 0.1053 | 0.0197 |
| ETTh1 | 0.2233 | 0.0827 | 0.2336 | 0.1068 | 0.2236 | 0.0818 |
| ETTm1 | 0.1628 | 0.0484 | 0.1727 | 0.0557 | 0.1733 | 0.0598 |
| Electricity | 0.3491 | 0.2810 | 0.4063 | 0.3278 | 0.5330 | 0.7437 |
| Traffic | 0.2053 | 0.1225 | 0.2722 | 0.1719 | 0.3435 | 0.2424 |
| Wind | 1.2688 | 2.5857 | 1.3134 | 2.7813 | 1.3536 | 3.0726 |
| Weather | 0.0635 | 0.0082 | 0.0990 | 0.0209 | 0.1308 | 0.0343 |
| Caiso | 0.2244 | 0.1416 | 0.3080 | 0.2715 | 0.3101 | 0.2922 |
| NorPool | 0.6903 | 0.8516 | 0.7162 | 1.0285 | 0.7565 | 1.1924 |

## Best ASR vs Previous Grid

| Dataset | Best K | ASR MAE | ASR MSE | Previous Grid MAE | Paper MAE | vs Grid | vs Paper |
|---------|--------|---------|---------|-------------------|-----------|---------|----------|
| Exchange | 2 | 0.1042 | 0.0194 | 0.1018 | 0.094 | +2.4% | +10.9% |
| ETTh1 | 1 | 0.2233 | 0.0827 | 0.2301 | 0.196 | -3.0% | +13.9% |
| ETTm1 | 1 | 0.1628 | 0.0484 | 0.1626 | 0.149 | +0.1% | +9.2% |
| Electricity | 1 | 0.3491 | 0.2810 | 0.3883 | 0.332 | -10.1% | +5.2% |
| Traffic | 1 | 0.2053 | 0.1225 | 0.2028 | 0.197 | +1.2% | +4.2% |
| Wind | 1 | 1.2688 | 2.5857 | 1.2905 | 1.168 | -1.7% | +8.6% |
| Weather | 1 | 0.0635 | 0.0082 | 0.1049 | 0.032 | -39.4% | +98.5% |
| Caiso | 1 | 0.2244 | 0.1416 | 0.2271 | 0.212 | -1.2% | +5.8% |
| NorPool | 1 | 0.6903 | 0.8516 | 0.7104 | 0.609 | -2.8% | +13.3% |

## Notes

- K=1 is the strongest ASR setting on 8/9 datasets; Exchange is best at K=2 by a small margin.
- The first ASR implementation improves the previous single-variable grid MAE on ETTh1, Electricity, Wind, Weather, Caiso, and NorPool.
- Weather improves substantially versus the previous grid but remains far from the paper target.
- K=2/K=3 often degrade MAE, suggesting the current stage conditioning or component target design needs refinement before treating multi-stage ASR as the final method.
