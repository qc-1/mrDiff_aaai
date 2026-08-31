# Safe-ASG Univariate Summary

Generated from `results/safe_asg_univariate.csv` with references from `results/asg_v5_univariate.csv` and `results/asg_v6_univariate.csv`.

Safe-ASG uses `A * (1 + rho*(s_norm - 1))`, where `s_norm = (1 + alpha*w) / mean_F(1 + alpha*w)`. New runs use `alpha=0.25`; v6 `alpha=0.25` is the `rho=1.0` reference.

## Main Comparison

| Dataset | K | FFT MAE | Best v5 MAE | v6/rho=1 MAE | Best Safe Rho | Best Safe MAE | Best Safe MSE | Safe vs FFT | Safe vs v5 | Safe vs v6 | Paper MAE |
|---------|---|---------|-------------|--------------|---------------|---------------|---------------|-------------|------------|------------|-----------|
| ETTh1 | 3 | 0.2110 | 0.2113 | 0.2503 | 0.50 | 0.2091 | 0.0731 | -0.9% | -1.1% | -16.5% | 0.196 |
| ETTm1 | 1 | 0.1628 | 0.1571 | 0.1677 | 0.25 | 0.1550 | 0.0416 | -4.7% | -1.3% | -7.6% | 0.149 |
| Weather | 2 | 0.0624 | 0.0578 | 0.0442 | 0.10 | 0.0584 | 0.0066 | -6.4% | +1.1% | +32.2% | 0.032 |
| Caiso | 1 | 0.2244 | 0.2376 | 0.2370 | 0.10 | 0.2357 | 0.1568 | +5.0% | -0.8% | -0.6% | 0.212 |

## Safe Rho Ablation

| Dataset | Rho | Test MAE | Test MSE | Vali MSE | Log | Gate Weights |
|---------|-----|----------|----------|----------|-----|--------------|
| ETTh1 | 0.10 | 0.2523 | 0.1429 | 0.113500 | `logs/safe_asg/ETTh1_safe_R2_a0p25_r0p1.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgsafe_a0p25_r0p1_safe_asg_ETTh1_R2_a0p25_r0p1/spectral_gate_weights.csv` |
| ETTh1 | 0.25 | 0.2514 | 0.1405 | 0.112232 | `logs/safe_asg/ETTh1_safe_R2_a0p25_r0p25.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgsafe_a0p25_r0p25_safe_asg_ETTh1_R2_a0p25_r0p25/spectral_gate_weights.csv` |
| ETTh1 | 0.50 | 0.2091 | 0.0731 | 0.113721 | `logs/safe_asg/ETTh1_safe_R2_a0p25_r0p5.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgsafe_a0p25_r0p5_safe_asg_ETTh1_R2_a0p25_r0p5/spectral_gate_weights.csv` |
| ETTh1 | 1.00 | 0.2503 | 0.1413 | 0.114015 | `logs/asg_v6/ETTh1_normalized_reweight_R2_a0p25.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgnormalized_reweight_a0p25_asg_v6_ETTh1_normalized_reweight_R2_a0p25/spectral_gate_weights.csv` |
| ETTm1 | 0.10 | 0.1583 | 0.0433 | 0.076344 | `logs/safe_asg/ETTm1_safe_R0_a0p25_r0p1.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgsafe_a0p25_r0p1_safe_asg_ETTm1_R0_a0p25_r0p1/spectral_gate_weights.csv` |
| ETTm1 | 0.25 | 0.1550 | 0.0416 | 0.076934 | `logs/safe_asg/ETTm1_safe_R0_a0p25_r0p25.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgsafe_a0p25_r0p25_safe_asg_ETTm1_R0_a0p25_r0p25/spectral_gate_weights.csv` |
| ETTm1 | 0.50 | 0.1574 | 0.0426 | 0.077311 | `logs/safe_asg/ETTm1_safe_R0_a0p25_r0p5.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgsafe_a0p25_r0p5_safe_asg_ETTm1_R0_a0p25_r0p5/spectral_gate_weights.csv` |
| ETTm1 | 1.00 | 0.1677 | 0.0502 | 0.081595 | `logs/asg_v6/ETTm1_normalized_reweight_R0_a0p25.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgnormalized_reweight_a0p25_asg_v6_ETTm1_normalized_reweight_R0_a0p25/spectral_gate_weights.csv` |
| Weather | 0.10 | 0.0584 | 0.0066 | 0.002048 | `logs/safe_asg/Weather_safe_R1_a0p25_r0p1.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgsafe_a0p25_r0p1_safe_asg_Weather_R1_a0p25_r0p1/spectral_gate_weights.csv` |
| Weather | 0.25 | 0.0793 | 0.0349 | 0.002056 | `logs/safe_asg/Weather_safe_R1_a0p25_r0p25.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgsafe_a0p25_r0p25_safe_asg_Weather_R1_a0p25_r0p25/spectral_gate_weights.csv` |
| Weather | 0.50 | 0.0865 | 0.0383 | 0.002394 | `logs/safe_asg/Weather_safe_R1_a0p25_r0p5.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgsafe_a0p25_r0p5_safe_asg_Weather_R1_a0p25_r0p5/spectral_gate_weights.csv` |
| Weather | 1.00 | 0.0442 | 0.0101 | 0.002010 | `logs/asg_v6/Weather_normalized_reweight_R1_a0p25.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgnormalized_reweight_a0p25_asg_v6_Weather_normalized_reweight_R1_a0p25/spectral_gate_weights.csv` |
| Caiso | 0.10 | 0.2357 | 0.1568 | 0.213121 | `logs/safe_asg/Caiso_safe_R0_a0p25_r0p1.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgsafe_a0p25_r0p1_safe_asg_Caiso_R0_a0p25_r0p1/spectral_gate_weights.csv` |
| Caiso | 0.25 | 0.2412 | 0.1558 | 0.250533 | `logs/safe_asg/Caiso_safe_R0_a0p25_r0p25.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgsafe_a0p25_r0p25_safe_asg_Caiso_R0_a0p25_r0p25/spectral_gate_weights.csv` |
| Caiso | 0.50 | 0.2369 | 0.1606 | 0.208692 | `logs/safe_asg/Caiso_safe_R0_a0p25_r0p5.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgsafe_a0p25_r0p5_safe_asg_Caiso_R0_a0p25_r0p5/spectral_gate_weights.csv` |
| Caiso | 1.00 | 0.2370 | 0.1617 | 0.212977 | `logs/asg_v6/Caiso_normalized_reweight_R0_a0p25.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgnormalized_reweight_a0p25_asg_v6_Caiso_normalized_reweight_R0_a0p25/spectral_gate_weights.csv` |

## Run Counts

- safe: 12 recorded (12 ok, 0 failed)
