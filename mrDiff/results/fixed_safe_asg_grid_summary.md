# Fixed Safe-ASG Grid Summary

Generated from `results/fixed_safe_asg_grid_revalidated.csv`.

Selection tables use: validation MSE, validation MAE, and oracle test MAE. Oracle is for debugging only.

## Validation-MSE Selected

| Dataset | Selected Safe Config | Safe MAE | Safe MSE | FFT MAE | v5 MAE | v6 MAE | Prev Safe Best MAE | Learnable MAE | Safe vs FFT | Status |
|---------|----------------------|----------|----------|---------|--------|--------|--------------------|---------------|-------------|--------|
| ETTh1 | a=0.10, rho=0.50 | 0.2517 | 0.1410 | 0.2110 | 0.2113 | 0.2503 | 0.2091 | 0.2537 | +19.3% | success |
| ETTm1 | a=0.25, rho=0.10 | 0.1583 | 0.0433 | 0.1628 | 0.1571 | 0.1584 | 0.1550 | 0.1822 | -2.8% | reused |
| Weather | a=0.25, rho=1.00 | 0.0442 | 0.0101 | 0.0624 | 0.0578 | 0.0442 | 0.0584 | 0.0653 | -29.2% | reused |
| Caiso | a=0.50, rho=0.25 | 0.2341 | 0.1572 | 0.2244 | 0.2376 | 0.2370 | 0.2357 | 0.2287 | +4.3% | success |

## Validation-MAE Selected

| Dataset | Selected Safe Config | Safe MAE | Safe MSE | FFT MAE | v5 MAE | v6 MAE | Prev Safe Best MAE | Learnable MAE | Safe vs FFT | Status |
|---------|----------------------|----------|----------|---------|--------|--------|--------------------|---------------|-------------|--------|
| ETTh1 | a=0.50, rho=1.00 | 0.2515 | 0.1424 | 0.2110 | 0.2113 | 0.2503 | 0.2091 | 0.2537 | +19.2% | reused |
| ETTm1 | a=0.10, rho=0.25 | 0.1678 | 0.0504 | 0.1628 | 0.1571 | 0.1584 | 0.1550 | 0.1822 | +3.1% | success |
| Weather | a=0.25, rho=1.00 | 0.0442 | 0.0101 | 0.0624 | 0.0578 | 0.0442 | 0.0584 | 0.0653 | -29.2% | reused |
| Caiso | a=0.50, rho=0.25 | 0.2337 | 0.1566 | 0.2244 | 0.2376 | 0.2370 | 0.2357 | 0.2287 | +4.2% | success |

## Oracle Test-MAE Selected

| Dataset | Selected Safe Config | Safe MAE | Safe MSE | FFT MAE | v5 MAE | v6 MAE | Prev Safe Best MAE | Learnable MAE | Safe vs FFT | Status |
|---------|----------------------|----------|----------|---------|--------|--------|--------------------|---------------|-------------|--------|
| ETTh1 | a=0.25, rho=0.50 | 0.2091 | 0.0731 | 0.2110 | 0.2113 | 0.2503 | 0.2091 | 0.2537 | -0.9% | reused |
| ETTm1 | a=0.25, rho=0.25 | 0.1550 | 0.0416 | 0.1628 | 0.1571 | 0.1584 | 0.1550 | 0.1822 | -4.7% | reused |
| Weather | a=0.25, rho=1.00 | 0.0442 | 0.0101 | 0.0624 | 0.0578 | 0.0442 | 0.0584 | 0.0653 | -29.2% | reused |
| Caiso | a=0.10, rho=0.50 | 0.2313 | 0.1481 | 0.2244 | 0.2376 | 0.2370 | 0.2357 | 0.2287 | +3.1% | success |

## Grid Rows

| Dataset | Alpha | Rho | Status | Source | Vali MSE | Vali MAE | MSE-Selected MAE | MAE-Selected MAE | Oracle MAE | Log |
|---------|-------|-----|--------|--------|----------|----------|------------------|------------------|------------|-----|
| Caiso | 0.10 | 0.10 | success | new_grid | 0.211451 | 0.298723 | 0.2382 | 0.2373 | 0.2373 | `logs/fixed_safe_asg_grid/Caiso_safe_R0_a0p1_r0p1.log` |
| Caiso | 0.10 | 0.25 | success | new_grid | 0.216178 | 0.301407 | 0.2382 | 0.2377 | 0.2377 | `logs/fixed_safe_asg_grid/Caiso_safe_R0_a0p1_r0p25.log` |
| Caiso | 0.10 | 0.50 | success | new_grid | 0.231021 | 0.307141 | 0.2313 | 0.2316 | 0.2313 | `logs/fixed_safe_asg_grid/Caiso_safe_R0_a0p1_r0p5.log` |
| Caiso | 0.10 | 1.00 | success | new_grid | 0.206691 | 0.295415 | 0.2357 | 0.2356 | 0.2356 | `logs/fixed_safe_asg_grid/Caiso_safe_R0_a0p1_r1p0.log` |
| Caiso | 0.25 | 0.10 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.239668 | 0.312099 | 0.2357 | 0.2357 | 0.2357 | `logs/safe_asg/Caiso_safe_R0_a0p25_r0p1.log` |
| Caiso | 0.25 | 0.25 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.293476 | 0.354370 | 0.2412 | 0.2412 | 0.2412 | `logs/safe_asg/Caiso_safe_R0_a0p25_r0p25.log` |
| Caiso | 0.25 | 0.50 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.248028 | 0.335360 | 0.2369 | 0.2369 | 0.2369 | `logs/safe_asg/Caiso_safe_R0_a0p25_r0p5.log` |
| Caiso | 0.25 | 1.00 | reused | asg_v6_normalized_reweight_vali_mae_at_saved_checkpoint | 0.297420 | 0.342374 | 0.2370 | 0.2370 | 0.2370 | `logs/asg_v6/Caiso_normalized_reweight_R0_a0p25.log` |
| Caiso | 0.50 | 0.10 | success | new_grid | 0.252700 | 0.316227 | 0.2415 | 0.2433 | 0.2415 | `logs/fixed_safe_asg_grid/Caiso_safe_R0_a0p5_r0p1.log` |
| Caiso | 0.50 | 0.25 | success | new_grid | 0.201304 | 0.291052 | 0.2341 | 0.2337 | 0.2337 | `logs/fixed_safe_asg_grid/Caiso_safe_R0_a0p5_r0p25.log` |
| Caiso | 0.50 | 0.50 | success | new_grid | 0.218327 | 0.302175 | 0.2383 | 0.2378 | 0.2378 | `logs/fixed_safe_asg_grid/Caiso_safe_R0_a0p5_r0p5.log` |
| Caiso | 0.50 | 1.00 | reused | asg_v6_normalized_reweight_vali_mae_at_saved_checkpoint | 0.263357 | 0.331958 | 0.2379 | 0.2379 | 0.2379 | `logs/asg_v6/Caiso_normalized_reweight_R0_a0p5.log` |
| ETTh1 | 0.10 | 0.10 | success | new_grid | 0.113723 | 0.264055 | 0.2505 | 0.2495 | 0.2495 | `logs/fixed_safe_asg_grid/ETTh1_safe_R2_a0p1_r0p1.log` |
| ETTh1 | 0.10 | 0.25 | success | new_grid | 0.114846 | 0.264984 | 0.2509 | 0.2520 | 0.2509 | `logs/fixed_safe_asg_grid/ETTh1_safe_R2_a0p1_r0p25.log` |
| ETTh1 | 0.10 | 0.50 | success | new_grid | 0.109117 | 0.262966 | 0.2517 | 0.2519 | 0.2517 | `logs/fixed_safe_asg_grid/ETTh1_safe_R2_a0p1_r0p5.log` |
| ETTh1 | 0.10 | 1.00 | success | new_grid | 0.110795 | 0.264582 | 0.2507 | 0.2513 | 0.2507 | `logs/fixed_safe_asg_grid/ETTh1_safe_R2_a0p1_r1p0.log` |
| ETTh1 | 0.25 | 0.10 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.113410 | 0.264212 | 0.2523 | 0.2523 | 0.2523 | `logs/safe_asg/ETTh1_safe_R2_a0p25_r0p1.log` |
| ETTh1 | 0.25 | 0.25 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.111957 | 0.263437 | 0.2514 | 0.2514 | 0.2514 | `logs/safe_asg/ETTh1_safe_R2_a0p25_r0p25.log` |
| ETTh1 | 0.25 | 0.50 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.113895 | 0.265597 | 0.2091 | 0.2091 | 0.2091 | `logs/safe_asg/ETTh1_safe_R2_a0p25_r0p5.log` |
| ETTh1 | 0.25 | 1.00 | reused | asg_v6_normalized_reweight_vali_mae_at_saved_checkpoint | 0.113917 | 0.264130 | 0.2503 | 0.2503 | 0.2503 | `logs/asg_v6/ETTh1_normalized_reweight_R2_a0p25.log` |
| ETTh1 | 0.50 | 0.10 | success | new_grid | 0.112447 | 0.263497 | 0.2503 | 0.2501 | 0.2501 | `logs/fixed_safe_asg_grid/ETTh1_safe_R2_a0p5_r0p1.log` |
| ETTh1 | 0.50 | 0.25 | success | new_grid | 0.113144 | 0.264198 | 0.2519 | 0.2513 | 0.2513 | `logs/fixed_safe_asg_grid/ETTh1_safe_R2_a0p5_r0p25.log` |
| ETTh1 | 0.50 | 0.50 | success | new_grid | 0.111107 | 0.263088 | 0.2523 | 0.2530 | 0.2523 | `logs/fixed_safe_asg_grid/ETTh1_safe_R2_a0p5_r0p5.log` |
| ETTh1 | 0.50 | 1.00 | reused | asg_v6_normalized_reweight_vali_mae_at_saved_checkpoint | 0.109184 | 0.261759 | 0.2515 | 0.2515 | 0.2515 | `logs/asg_v6/ETTh1_normalized_reweight_R2_a0p5.log` |
| ETTm1 | 0.10 | 0.10 | success | new_grid | 0.083184 | 0.213804 | 0.1676 | 0.1675 | 0.1675 | `logs/fixed_safe_asg_grid/ETTm1_safe_R0_a0p1_r0p1.log` |
| ETTm1 | 0.10 | 0.25 | success | new_grid | 0.081578 | 0.211412 | 0.1678 | 0.1678 | 0.1678 | `logs/fixed_safe_asg_grid/ETTm1_safe_R0_a0p1_r0p25.log` |
| ETTm1 | 0.10 | 0.50 | success | new_grid | 0.076725 | 0.212164 | 0.1601 | 0.1679 | 0.1601 | `logs/fixed_safe_asg_grid/ETTm1_safe_R0_a0p1_r0p5.log` |
| ETTm1 | 0.10 | 1.00 | success | new_grid | 0.081341 | 0.211907 | 0.1676 | 0.1675 | 0.1675 | `logs/fixed_safe_asg_grid/ETTm1_safe_R0_a0p1_r1p0.log` |
| ETTm1 | 0.25 | 0.10 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.076348 | 0.214459 | 0.1583 | 0.1583 | 0.1583 | `logs/safe_asg/ETTm1_safe_R0_a0p25_r0p1.log` |
| ETTm1 | 0.25 | 0.25 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.076937 | 0.215280 | 0.1550 | 0.1550 | 0.1550 | `logs/safe_asg/ETTm1_safe_R0_a0p25_r0p25.log` |
| ETTm1 | 0.25 | 0.50 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.077266 | 0.214760 | 0.1574 | 0.1574 | 0.1574 | `logs/safe_asg/ETTm1_safe_R0_a0p25_r0p5.log` |
| ETTm1 | 0.25 | 1.00 | reused | asg_v6_normalized_reweight_vali_mae_at_saved_checkpoint | 0.081608 | 0.212014 | 0.1677 | 0.1677 | 0.1677 | `logs/asg_v6/ETTm1_normalized_reweight_R0_a0p25.log` |
| ETTm1 | 0.50 | 0.10 | success | new_grid | 0.078203 | 0.212438 | 0.1631 | 0.1678 | 0.1631 | `logs/fixed_safe_asg_grid/ETTm1_safe_R0_a0p5_r0p1.log` |
| ETTm1 | 0.50 | 0.25 | success | new_grid | 0.076658 | 0.212680 | 0.1560 | 0.1675 | 0.1560 | `logs/fixed_safe_asg_grid/ETTm1_safe_R0_a0p5_r0p25.log` |
| ETTm1 | 0.50 | 0.50 | success | new_grid | 0.081447 | 0.212060 | 0.1678 | 0.1680 | 0.1678 | `logs/fixed_safe_asg_grid/ETTm1_safe_R0_a0p5_r0p5.log` |
| ETTm1 | 0.50 | 1.00 | reused | asg_v6_normalized_reweight_vali_mae_at_saved_checkpoint | 0.076557 | 0.214016 | 0.1584 | 0.1584 | 0.1584 | `logs/asg_v6/ETTm1_normalized_reweight_R0_a0p5.log` |
| Weather | 0.10 | 0.10 | success | new_grid | 0.002311 | 0.035631 | 0.0532 | 0.0532 | 0.0532 | `logs/fixed_safe_asg_grid/Weather_safe_R1_a0p1_r0p1.log` |
| Weather | 0.10 | 0.25 | success | new_grid | 0.002229 | 0.035250 | 0.0647 | 0.0646 | 0.0646 | `logs/fixed_safe_asg_grid/Weather_safe_R1_a0p1_r0p25.log` |
| Weather | 0.10 | 0.50 | success | new_grid | 0.002400 | 0.037706 | 0.1224 | 0.1228 | 0.1224 | `logs/fixed_safe_asg_grid/Weather_safe_R1_a0p1_r0p5.log` |
| Weather | 0.10 | 1.00 | success | new_grid | 0.002279 | 0.035714 | 0.0574 | 0.0573 | 0.0573 | `logs/fixed_safe_asg_grid/Weather_safe_R1_a0p1_r1p0.log` |
| Weather | 0.25 | 0.10 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.002047 | 0.034228 | 0.0584 | 0.0584 | 0.0584 | `logs/safe_asg/Weather_safe_R1_a0p25_r0p1.log` |
| Weather | 0.25 | 0.25 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.002057 | 0.033894 | 0.0793 | 0.0793 | 0.0793 | `logs/safe_asg/Weather_safe_R1_a0p25_r0p25.log` |
| Weather | 0.25 | 0.50 | reused | safe_asg_vali_mae_at_saved_checkpoint | 0.002394 | 0.037287 | 0.0865 | 0.0865 | 0.0865 | `logs/safe_asg/Weather_safe_R1_a0p25_r0p5.log` |
| Weather | 0.25 | 1.00 | reused | asg_v6_normalized_reweight_vali_mae_at_saved_checkpoint | 0.002010 | 0.033086 | 0.0442 | 0.0442 | 0.0442 | `logs/asg_v6/Weather_normalized_reweight_R1_a0p25.log` |
| Weather | 0.50 | 0.10 | success | new_grid | 0.002783 | 0.040132 | 0.0921 | 0.0922 | 0.0921 | `logs/fixed_safe_asg_grid/Weather_safe_R1_a0p5_r0p1.log` |
| Weather | 0.50 | 0.25 | success | new_grid | 0.004365 | 0.049347 | 0.0705 | 0.0704 | 0.0704 | `logs/fixed_safe_asg_grid/Weather_safe_R1_a0p5_r0p25.log` |
| Weather | 0.50 | 0.50 | success | new_grid | 0.011869 | 0.082443 | 0.0834 | 0.0834 | 0.0834 | `logs/fixed_safe_asg_grid/Weather_safe_R1_a0p5_r0p5.log` |
| Weather | 0.50 | 1.00 | reused | asg_v6_normalized_reweight_vali_mae_at_saved_checkpoint | 0.002203 | 0.035135 | 0.0791 | 0.0791 | 0.0791 | `logs/asg_v6/Weather_normalized_reweight_R1_a0p5.log` |

## Run Counts

- total rows: 48
- statuses: reused=20, success=28
