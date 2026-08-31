# ASG-Diff v6 Univariate Summary

Generated from `results/asg_v6_univariate.csv` with FFT/v5 references from `results/asg_v5_univariate.csv`.

v6 uses normalized spectral reweighting: `A * (1 + alpha*w) / mean(1 + alpha*w)` with the mean taken over frequency bins per sample and channel.

## Main Comparison

| Dataset | K | FFT MAE | Best v5 Alpha | Best v5 MAE | Best v6 Alpha | Best v6 MAE | Best v6 MSE | v6 vs FFT | v6 vs v5 | Paper MAE |
|---------|---|---------|---------------|-------------|---------------|-------------|-------------|-----------|----------|-----------|
| ETTh1 | 3 | 0.2110 | 0.10 | 0.2113 | 0.25 | 0.2503 | 0.1413 | +18.6% | +18.5% | 0.196 |
| ETTm1 | 1 | 0.1628 | 0.25 | 0.1571 | 0.50 | 0.1584 | 0.0431 | -2.7% | +0.8% | 0.149 |
| Weather | 2 | 0.0624 | 0.25 | 0.0578 | 0.25 | 0.0442 | 0.0101 | -29.2% | -23.5% | 0.032 |
| Caiso | 1 | 0.2244 | 0.10 | 0.2376 | 0.25 | 0.2370 | 0.1617 | +5.6% | -0.2% | 0.212 |

## v6 Alpha Ablation

| Dataset | Alpha | Test MAE | Test MSE | Vali MSE | Log | Gate Weights |
|---------|-------|----------|----------|----------|-----|--------------|
| ETTh1 | 0.25 | 0.2503 | 0.1413 | 0.114015 | `logs/asg_v6/ETTh1_normalized_reweight_R2_a0p25.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgnormalized_reweight_a0p25_asg_v6_ETTh1_normalized_reweight_R2_a0p25/spectral_gate_weights.csv` |
| ETTh1 | 0.50 | 0.2515 | 0.1424 | 0.109449 | `logs/asg_v6/ETTh1_normalized_reweight_R2_a0p5.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgnormalized_reweight_a0p5_asg_v6_ETTh1_normalized_reweight_R2_a0p5/spectral_gate_weights.csv` |
| ETTm1 | 0.25 | 0.1677 | 0.0502 | 0.081595 | `logs/asg_v6/ETTm1_normalized_reweight_R0_a0p25.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgnormalized_reweight_a0p25_asg_v6_ETTm1_normalized_reweight_R0_a0p25/spectral_gate_weights.csv` |
| ETTm1 | 0.50 | 0.1584 | 0.0431 | 0.076489 | `logs/asg_v6/ETTm1_normalized_reweight_R0_a0p5.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgnormalized_reweight_a0p5_asg_v6_ETTm1_normalized_reweight_R0_a0p5/spectral_gate_weights.csv` |
| Weather | 0.25 | 0.0442 | 0.0101 | 0.002010 | `logs/asg_v6/Weather_normalized_reweight_R1_a0p25.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgnormalized_reweight_a0p25_asg_v6_Weather_normalized_reweight_R1_a0p25/spectral_gate_weights.csv` |
| Weather | 0.50 | 0.0791 | 0.0146 | 0.002203 | `logs/asg_v6/Weather_normalized_reweight_R1_a0p5.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgnormalized_reweight_a0p5_asg_v6_Weather_normalized_reweight_R1_a0p5/spectral_gate_weights.csv` |
| Caiso | 0.25 | 0.2370 | 0.1617 | 0.212977 | `logs/asg_v6/Caiso_normalized_reweight_R0_a0p25.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgnormalized_reweight_a0p25_asg_v6_Caiso_normalized_reweight_R0_a0p25/spectral_gate_weights.csv` |
| Caiso | 0.50 | 0.2379 | 0.1604 | 0.214134 | `logs/asg_v6/Caiso_normalized_reweight_R0_a0p5.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgnormalized_reweight_a0p5_asg_v6_Caiso_normalized_reweight_R0_a0p5/spectral_gate_weights.csv` |

## Run Counts

- normalized_reweight: 8 recorded (8 ok, 0 failed)
