# Final 9-Dataset Results

Generated from `results/final_9datasets_main.csv`.

Main Residual Safe-ASG config: `alpha=0.25, rho=0.25, residual_lambda=0.10`.

The main table uses fixed Residual Safe-ASG results only. Existing sanity rows use validation-MSE-selected test metrics, not oracle test-best configs.

## Main MAE Table

| Dataset | mr-Diff MAE | FFT MAE | Residual Safe-ASG MAE | Residual vs mr-Diff | Residual vs FFT | Status |
|---------|-------------|---------|------------------------|---------------------|-----------------|--------|
| Exchange | 0.1026 | 0.1034 | 0.1098 | +7.0% | +6.2% | success/success/success |
| ETTh1 | 0.2332 | 0.2110 | 0.2117 | -9.2% | +0.3% | success/success/success |
| ETTm1 | 0.1625 | 0.1628 | 0.1613 | -0.7% | -0.9% | success/success/success |
| Electricity | 0.3807 | 0.3491 | 0.3464 | -9.0% | -0.8% | success/success/success |
| Traffic | 0.2023 | 0.2053 | 0.2042 | +0.9% | -0.5% | success/success/success |
| Wind | 1.3549 | 1.2688 | 1.2723 | -6.1% | +0.3% | success/success/success |
| Weather | 0.0622 | 0.0624 | 0.0566 | -9.0% | -9.3% | success/success/success |
| Caiso | 0.2249 | 0.2244 | 0.2252 | +0.1% | +0.4% | success/success/success |
| NorPool | 0.7123 | 0.6903 | 0.6901 | -3.1% | -0.0% | success/success/success |

## Main MSE Table

| Dataset | mr-Diff MSE | FFT MSE | Residual Safe-ASG MSE | Residual vs mr-Diff | Residual vs FFT |
|---------|-------------|---------|------------------------|---------------------|-----------------|
| Exchange | 0.0190 | 0.0197 | 0.0223 | +17.5% | +13.5% |
| ETTh1 | 0.0904 | 0.0751 | 0.0747 | -17.5% | -0.6% |
| ETTm1 | 0.0487 | 0.0484 | 0.0475 | -2.5% | -1.8% |
| Electricity | 0.3033 | 0.2810 | 0.2906 | -4.2% | +3.4% |
| Traffic | 0.1239 | 0.1225 | 0.1237 | -0.2% | +0.9% |
| Wind | 2.8709 | 2.5857 | 2.5819 | -10.1% | -0.1% |
| Weather | 0.0338 | 0.0074 | 0.0079 | -76.5% | +7.6% |
| Caiso | 0.1497 | 0.1416 | 0.1428 | -4.6% | +0.9% |
| NorPool | 0.8918 | 0.8516 | 0.8544 | -4.2% | +0.3% |

## Main Counts

- complete Residual Safe-ASG datasets: 9/9
- Residual Safe-ASG MAE wins vs mr-Diff: 6/9
- Residual Safe-ASG MAE wins vs FFT guidance: 5/9

## Existing Ablation MAE Table

This table uses existing rows only and does not trigger reruns.

| Dataset | FFT guidance | v5 reweight | v6 normalized_reweight | Fixed Safe-ASG | Learnable Safe-ASG | Fixed Residual Safe-ASG |
|---------|--------------|-------------|------------------------|----------------|--------------------|-------------------------|
| ETTh1 | 0.2110 | 0.2113 | 0.2503 | 0.2517 | 0.2537 | 0.2117 |
| ETTm1 | 0.1628 | 0.1571 | 0.1584 | 0.1583 | 0.1822 | 0.1613 |
| Weather | 0.0624 | 0.0578 | 0.0442 | 0.0442 | 0.0653 | 0.0566 |
| Caiso | 0.2244 | 0.2376 | 0.2370 | 0.2341 | 0.2287 | 0.2252 |

## Existing Ablation MSE Table

| Dataset | FFT guidance | v5 reweight | v6 normalized_reweight | Fixed Safe-ASG | Learnable Safe-ASG | Fixed Residual Safe-ASG |
|---------|--------------|-------------|------------------------|----------------|--------------------|-------------------------|
| ETTh1 | 0.0751 | 0.0752 | 0.1413 | 0.1410 | 0.1404 | 0.0747 |
| ETTm1 | 0.0484 | 0.0426 | 0.0431 | 0.0433 | 0.0571 | 0.0475 |
| Weather | 0.0074 | 0.0066 | 0.0101 | 0.0101 | 0.0099 | 0.0079 |
| Caiso | 0.1416 | 0.1627 | 0.1617 | 0.1572 | 0.1478 | 0.1428 |
