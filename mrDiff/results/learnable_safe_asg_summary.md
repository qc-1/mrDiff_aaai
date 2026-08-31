# Learnable Safe-ASG Univariate Summary

Generated from `results/learnable_safe_asg_univariate.csv` with references from v5/v6/fixed Safe-ASG CSVs.

Learnable Safe-ASG uses `A * (1 + rho*(s_norm - 1))`, where `s_norm = (1 + alpha*w) / mean_F(1 + alpha*w)` and `rho = sigmoid(RhoNet(pool(A,E,w)))` with one rho per sample.

The paper-facing table selects each method/config by validation MSE. The oracle table selects by test MAE for debugging only.

## Validation-Selected Comparison

| Dataset | K | FFT MAE | v5 Reweight MAE | v6 Normalized MAE | Fixed Safe MAE | Learnable Safe MAE | Learnable MSE | Learnable vs FFT | Learnable vs Fixed Safe | Learnable Config | Fixed Safe Config | Paper MAE |
|---------|---|---------|-----------------|-------------------|----------------|--------------------|---------------|------------------|-------------------------|------------------|-------------------|-----------|
| ETTh1 | 3 | 0.2110 | 0.2113 | 0.2515 | 0.2514 | 0.2537 | 0.1404 | +20.2% | +0.9% | a=0.25, init=0.25 | rho=0.25 | 0.196 |
| ETTm1 | 1 | 0.1628 | 0.1571 | 0.1584 | 0.1583 | 0.1822 | 0.0571 | +12.0% | +15.1% | a=0.25, init=0.25 | rho=0.10 | 0.149 |
| Weather | 2 | 0.0624 | 0.0908 | 0.0442 | 0.0584 | 0.0653 | 0.0099 | +4.6% | +11.7% | a=0.25, init=0.25 | rho=0.10 | 0.032 |
| Caiso | 1 | 0.2244 | 0.2376 | 0.2370 | 0.2369 | 0.2287 | 0.1478 | +1.9% | -3.5% | a=0.25, init=0.25 | rho=0.50 | 0.212 |

## Oracle Test-Best Comparison

| Dataset | K | FFT MAE | v5 Reweight MAE | v6 Normalized MAE | Fixed Safe MAE | Learnable Safe MAE | Learnable MSE | Learnable vs FFT | Learnable vs Fixed Safe | Learnable Config | Fixed Safe Config | Paper MAE |
|---------|---|---------|-----------------|-------------------|----------------|--------------------|---------------|------------------|-------------------------|------------------|-------------------|-----------|
| ETTh1 | 3 | 0.2110 | 0.2113 | 0.2503 | 0.2091 | 0.2537 | 0.1404 | +20.2% | +21.4% | a=0.25, init=0.25 | rho=0.50 | 0.196 |
| ETTm1 | 1 | 0.1628 | 0.1571 | 0.1584 | 0.1550 | 0.1822 | 0.0571 | +12.0% | +17.5% | a=0.25, init=0.25 | rho=0.25 | 0.149 |
| Weather | 2 | 0.0624 | 0.0578 | 0.0442 | 0.0584 | 0.0653 | 0.0099 | +4.6% | +11.7% | a=0.25, init=0.25 | rho=0.10 | 0.032 |
| Caiso | 1 | 0.2244 | 0.2376 | 0.2370 | 0.2357 | 0.2287 | 0.1478 | +1.9% | -2.9% | a=0.25, init=0.25 | rho=0.10 | 0.212 |

## Learnable Safe-ASG Runs

| Dataset | Alpha | Rho Init | Test MAE | Test MSE | Vali MSE | Rho Mean | Rho Std | Rho Min | Rho Max | Log | Rho Values |
|---------|-------|----------|----------|----------|----------|----------|---------|---------|---------|-----|------------|
| ETTh1 | 0.25 | 0.25 | 0.2537 | 0.1404 | 0.115655 | 0.001942 | 0.003682 | 0.000000 | 0.020791 | `logs/learnable_safe_asg/ETTh1_learnable_safe_R2_a0p25_rhoinit0p25.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asglearnablesafe_a0p25_rhoinit0p25_learnable_safe_asg_ETTh1_R2_a0p25_rhoinit0p25/rho_values.csv` |
| ETTm1 | 0.25 | 0.25 | 0.1822 | 0.0571 | 0.082420 | 1.000000 | 0.000003 | 0.999908 | 1.000000 | `logs/learnable_safe_asg/ETTm1_learnable_safe_R0_a0p25_rhoinit0p25.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asglearnablesafe_a0p25_rhoinit0p25_learnable_safe_asg_ETTm1_R0_a0p25_rhoinit0p25/rho_values.csv` |
| Weather | 0.25 | 0.25 | 0.0653 | 0.0099 | 0.002037 | 1.000000 | 0.000000 | 0.999999 | 1.000000 | `logs/learnable_safe_asg/Weather_learnable_safe_R1_a0p25_rhoinit0p25.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asglearnablesafe_a0p25_rhoinit0p25_learnable_safe_asg_Weather_R1_a0p25_rhoinit0p25/rho_values.csv` |
| Caiso | 0.25 | 0.25 | 0.2287 | 0.1478 | 0.197770 | 0.990836 | 0.015524 | 0.884196 | 1.000000 | `logs/learnable_safe_asg/Caiso_learnable_safe_R0_a0p25_rhoinit0p25.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asglearnablesafe_a0p25_rhoinit0p25_learnable_safe_asg_Caiso_R0_a0p25_rhoinit0p25/rho_values.csv` |

## Run Counts

- learnable_safe: 4 recorded (4 ok, 0 failed)
