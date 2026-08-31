# Residual Safe-ASG Summary

Generated from `results/residual_safe_asg_univariate.csv`.

Residual Safe-ASG uses the existing FFT guidance path as the anchor and injects a Safe-ASG correction.

Formula: `c = c_base + residual_lambda * (c_safe - c_base)`.

`c_base` is the existing `AdaptiveSpectralDecomposer -> SpectralGuidanceEncoder` path. `c_safe` is the Safe-ASG amplitude path.

Selection tables use validation MSE, validation MAE, and oracle test MAE. Oracle is for debugging only.

## Validation-MSE Selected

| Dataset | Residual Config | Residual MAE | Residual MSE | FFT MAE | v5 MAE | v6 MAE | Fixed Safe MAE | Learnable MAE | vs FFT | vs Fixed Safe | vs Learnable | Status |
|---------|-----------------|--------------|--------------|---------|--------|--------|----------------|---------------|--------|---------------|--------------|--------|
| ETTh1 | rho=0.50, lambda=0.25 | 0.2171 | 0.0783 | 0.2110 | 0.2113 | 0.2503 | 0.2517 | 0.2537 | +2.9% | -13.7% | -14.4% | success |
| ETTm1 | rho=0.50, lambda=0.10 | 0.1612 | 0.0476 | 0.1628 | 0.1571 | 0.1584 | 0.1583 | 0.1822 | -1.0% | +1.8% | -11.5% | success |
| Weather | rho=1.00, lambda=0.50 | 0.0484 | 0.0057 | 0.0624 | 0.0578 | 0.0442 | 0.0442 | 0.0653 | -22.5% | +9.4% | -25.9% | success |
| Caiso | rho=0.50, lambda=0.10 | 0.2251 | 0.1433 | 0.2244 | 0.2376 | 0.2370 | 0.2341 | 0.2287 | +0.3% | -3.9% | -1.6% | success |

## Validation-MAE Selected

| Dataset | Residual Config | Residual MAE | Residual MSE | FFT MAE | v5 MAE | v6 MAE | Fixed Safe MAE | Learnable MAE | vs FFT | vs Fixed Safe | vs Learnable | Status |
|---------|-----------------|--------------|--------------|---------|--------|--------|----------------|---------------|--------|---------------|--------------|--------|
| ETTh1 | rho=0.25, lambda=0.10 | 0.2112 | 0.0746 | 0.2110 | 0.2113 | 0.2503 | 0.2515 | 0.2537 | +0.1% | -16.0% | -16.8% | success |
| ETTm1 | rho=0.25, lambda=0.10 | 0.1619 | 0.0477 | 0.1628 | 0.1571 | 0.1584 | 0.1678 | 0.1822 | -0.5% | -3.6% | -11.2% | success |
| Weather | rho=1.00, lambda=0.50 | 0.0484 | 0.0055 | 0.0624 | 0.0578 | 0.0442 | 0.0442 | 0.0653 | -22.5% | +9.4% | -25.9% | success |
| Caiso | rho=0.25, lambda=0.25 | 0.2250 | 0.1422 | 0.2244 | 0.2376 | 0.2370 | 0.2337 | 0.2287 | +0.3% | -3.7% | -1.6% | success |

## Oracle Test-MAE Selected

| Dataset | Residual Config | Residual MAE | Residual MSE | FFT MAE | v5 MAE | v6 MAE | Fixed Safe MAE | Learnable MAE | vs FFT | vs Fixed Safe | vs Learnable | Status |
|---------|-----------------|--------------|--------------|---------|--------|--------|----------------|---------------|--------|---------------|--------------|--------|
| ETTh1 | rho=0.25, lambda=0.10 | 0.2112 | 0.0746 | 0.2110 | 0.2113 | 0.2503 | 0.2091 | 0.2537 | +0.1% | +1.0% | -16.8% | success |
| ETTm1 | rho=1.00, lambda=0.10 | 0.1609 | 0.0472 | 0.1628 | 0.1571 | 0.1584 | 0.1550 | 0.1822 | -1.1% | +3.8% | -11.7% | success |
| Weather | rho=1.00, lambda=0.50 | 0.0484 | 0.0057 | 0.0624 | 0.0578 | 0.0442 | 0.0442 | 0.0653 | -22.5% | +9.4% | -25.9% | success |
| Caiso | rho=0.25, lambda=0.25 | 0.2250 | 0.1422 | 0.2244 | 0.2376 | 0.2370 | 0.2313 | 0.2287 | +0.3% | -2.7% | -1.6% | success |

## Residual Grid Rows

| Dataset | Rho | Lambda | Status | Vali MSE | Vali MAE | MSE-Selected MAE | MAE-Selected MAE | Oracle MAE | Log |
|---------|-----|--------|--------|----------|----------|------------------|------------------|------------|-----|
| Caiso | 0.25 | 0.10 | success | 0.176521 | 0.265273 | 0.2252 | 0.2260 | 0.2252 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r0p25_rl0p1.log` |
| Caiso | 0.25 | 0.25 | success | 0.175669 | 0.264656 | 0.2256 | 0.2250 | 0.2250 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r0p25_rl0p25.log` |
| Caiso | 0.25 | 0.50 | success | 0.179744 | 0.269991 | 0.2262 | 0.2264 | 0.2262 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r0p25_rl0p5.log` |
| Caiso | 0.50 | 0.10 | success | 0.175502 | 0.265701 | 0.2251 | 0.2255 | 0.2251 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r0p5_rl0p1.log` |
| Caiso | 0.50 | 0.25 | success | 0.181776 | 0.269971 | 0.2296 | 0.2290 | 0.2290 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r0p5_rl0p25.log` |
| Caiso | 0.50 | 0.50 | success | 0.176752 | 0.267471 | 0.2280 | 0.2279 | 0.2279 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r0p5_rl0p5.log` |
| Caiso | 1.00 | 0.10 | success | 0.176932 | 0.265651 | 0.2261 | 0.2270 | 0.2261 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r1p0_rl0p1.log` |
| Caiso | 1.00 | 0.25 | success | 0.178954 | 0.268074 | 0.2284 | 0.2294 | 0.2284 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r1p0_rl0p25.log` |
| Caiso | 1.00 | 0.50 | success | 0.178665 | 0.267686 | 0.2269 | 0.2273 | 0.2269 | `logs/residual_safe_asg/Caiso_residual_safe_R0_a0p25_r1p0_rl0p5.log` |
| ETTh1 | 0.25 | 0.10 | success | 0.111521 | 0.263257 | 0.2117 | 0.2112 | 0.2112 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r0p25_rl0p1.log` |
| ETTh1 | 0.25 | 0.25 | success | 0.112769 | 0.264131 | 0.2155 | 0.2155 | 0.2155 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r0p25_rl0p25.log` |
| ETTh1 | 0.25 | 0.50 | success | 0.111808 | 0.264283 | 0.2189 | 0.2189 | 0.2189 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r0p25_rl0p5.log` |
| ETTh1 | 0.50 | 0.10 | success | 0.111411 | 0.263314 | 0.2151 | 0.2147 | 0.2147 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r0p5_rl0p1.log` |
| ETTh1 | 0.50 | 0.25 | success | 0.111098 | 0.263986 | 0.2171 | 0.2169 | 0.2169 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r0p5_rl0p25.log` |
| ETTh1 | 0.50 | 0.50 | success | 0.113367 | 0.264826 | 0.2200 | 0.2181 | 0.2181 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r0p5_rl0p5.log` |
| ETTh1 | 1.00 | 0.10 | success | 0.111317 | 0.263335 | 0.2153 | 0.2141 | 0.2141 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r1p0_rl0p1.log` |
| ETTh1 | 1.00 | 0.25 | success | 0.112805 | 0.264209 | 0.2153 | 0.2152 | 0.2152 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r1p0_rl0p25.log` |
| ETTh1 | 1.00 | 0.50 | success | 0.112955 | 0.264634 | 0.2188 | 0.2193 | 0.2188 | `logs/residual_safe_asg/ETTh1_residual_safe_R2_a0p25_r1p0_rl0p5.log` |
| ETTm1 | 0.25 | 0.10 | success | 0.071723 | 0.202696 | 0.1613 | 0.1619 | 0.1613 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r0p25_rl0p1.log` |
| ETTm1 | 0.25 | 0.25 | success | 0.073852 | 0.205135 | 0.1614 | 0.1614 | 0.1614 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r0p25_rl0p25.log` |
| ETTm1 | 0.25 | 0.50 | success | 0.072215 | 0.204478 | 0.1615 | 0.1615 | 0.1615 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r0p25_rl0p5.log` |
| ETTm1 | 0.50 | 0.10 | success | 0.071578 | 0.203495 | 0.1612 | 0.1614 | 0.1612 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r0p5_rl0p1.log` |
| ETTm1 | 0.50 | 0.25 | success | 0.072911 | 0.204572 | 0.1618 | 0.1621 | 0.1618 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r0p5_rl0p25.log` |
| ETTm1 | 0.50 | 0.50 | success | 0.071781 | 0.205004 | 0.1616 | 0.1617 | 0.1616 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r0p5_rl0p5.log` |
| ETTm1 | 1.00 | 0.10 | success | 0.072451 | 0.203314 | 0.1609 | 0.1613 | 0.1609 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r1p0_rl0p1.log` |
| ETTm1 | 1.00 | 0.25 | success | 0.072497 | 0.203711 | 0.1616 | 0.1617 | 0.1616 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r1p0_rl0p25.log` |
| ETTm1 | 1.00 | 0.50 | success | 0.072556 | 0.204648 | 0.1616 | 0.1616 | 0.1616 | `logs/residual_safe_asg/ETTm1_residual_safe_R0_a0p25_r1p0_rl0p5.log` |
| Weather | 0.25 | 0.10 | success | 0.001970 | 0.033164 | 0.0566 | 0.0567 | 0.0566 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r0p25_rl0p1.log` |
| Weather | 0.25 | 0.25 | success | 0.002761 | 0.041269 | 0.0987 | 0.0988 | 0.0987 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r0p25_rl0p25.log` |
| Weather | 0.25 | 0.50 | success | 0.002586 | 0.038962 | 0.1334 | 0.1332 | 0.1332 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r0p25_rl0p5.log` |
| Weather | 0.50 | 0.10 | success | 0.002372 | 0.036677 | 0.0621 | 0.0621 | 0.0621 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r0p5_rl0p1.log` |
| Weather | 0.50 | 0.25 | success | 0.020337 | 0.103386 | 0.1043 | 0.0943 | 0.0943 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r0p5_rl0p25.log` |
| Weather | 0.50 | 0.50 | success | 0.002299 | 0.036206 | 0.1215 | 0.1213 | 0.1213 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r0p5_rl0p5.log` |
| Weather | 1.00 | 0.10 | success | 0.002351 | 0.036935 | 0.0654 | 0.0654 | 0.0654 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r1p0_rl0p1.log` |
| Weather | 1.00 | 0.25 | success | 0.034323 | 0.141348 | 0.1080 | 0.1055 | 0.1055 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r1p0_rl0p25.log` |
| Weather | 1.00 | 0.50 | success | 0.001855 | 0.031961 | 0.0484 | 0.0484 | 0.0484 | `logs/residual_safe_asg/Weather_residual_safe_R1_a0p25_r1p0_rl0p5.log` |

## Run Counts

- total rows: 36
- statuses: success=36
