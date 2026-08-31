# ASG-Diff v5 Univariate Summary

Generated from `results/asg_v5_univariate.csv`.

The sanity run compares FFT guidance, ASG v4 gate mode, and ASG v5 reweight mode.

## Main Comparison

| Dataset | K | FFT MAE | Gate/v4 MAE | Best v5 Alpha | Best v5 MAE | Best v5 MSE | v5 vs FFT | v5 vs Gate | Paper MAE |
|---------|---|---------|-------------|----------------|-------------|-------------|-----------|------------|-----------|
| ETTh1 | 3 | 0.2110 | 0.2098 | 0.10 | 0.2113 | 0.0752 | +0.1% | +0.7% | 0.196 |
| ETTm1 | 1 | 0.1628 | 0.1590 | 0.25 | 0.1571 | 0.0426 | -3.5% | -1.2% | 0.149 |
| Weather | 2 | 0.0624 | 0.0957 | 0.25 | 0.0578 | 0.0066 | -7.3% | -39.6% | 0.032 |
| Caiso | 1 | 0.2244 | 0.3045 | 0.10 | 0.2376 | 0.1627 | +5.9% | -22.0% | 0.212 |

## Alpha Ablation

| Dataset | Alpha | Test MAE | Test MSE | Vali MSE | Log | Gate Weights |
|---------|-------|----------|----------|----------|-----|--------------|
| ETTh1 | 0.10 | 0.2113 | 0.0752 | 0.112255 | `logs/asg_v5/ETTh1_reweight_R2_a0p1.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgreweight_a0p1_asg_v5_ETTh1_reweight_R2_a0p1/spectral_gate_weights.csv` |
| ETTh1 | 0.25 | 0.2506 | 0.1407 | 0.114434 | `logs/asg_v5/ETTh1_reweight_R2_a0p25.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgreweight_a0p25_asg_v5_ETTh1_reweight_R2_a0p25/spectral_gate_weights.csv` |
| ETTh1 | 0.50 | 0.2503 | 0.1402 | 0.113481 | `logs/asg_v5/ETTh1_reweight_R2_a0p5.log` | `checkpoints/DDPM_ETTh1_ftS_sl720_ll720_pl168_lr0.001_bs64_invFalse_itr0_asrR2_asgG0p001_asgreweight_a0p5_asg_v5_ETTh1_reweight_R2_a0p5/spectral_gate_weights.csv` |
| ETTm1 | 0.10 | 0.1675 | 0.0502 | 0.081794 | `logs/asg_v5/ETTm1_reweight_R0_a0p1.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgreweight_a0p1_asg_v5_ETTm1_reweight_R0_a0p1/spectral_gate_weights.csv` |
| ETTm1 | 0.25 | 0.1571 | 0.0426 | 0.076766 | `logs/asg_v5/ETTm1_reweight_R0_a0p25.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgreweight_a0p25_asg_v5_ETTm1_reweight_R0_a0p25/spectral_gate_weights.csv` |
| ETTm1 | 0.50 | 0.1809 | 0.0562 | 0.078353 | `logs/asg_v5/ETTm1_reweight_R0_a0p5.log` | `checkpoints/DDPM_ETTm1_ftS_sl1440_ll1440_pl192_lr0.001_bs64_invFalse_itr0_asrR0_asgG0p001_asgreweight_a0p5_asg_v5_ETTm1_reweight_R0_a0p5/spectral_gate_weights.csv` |
| Weather | 0.10 | 0.0908 | 0.0157 | 0.002036 | `logs/asg_v5/Weather_reweight_R1_a0p1.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgreweight_a0p1_asg_v5_Weather_reweight_R1_a0p1/spectral_gate_weights.csv` |
| Weather | 0.25 | 0.0578 | 0.0066 | 0.006182 | `logs/asg_v5/Weather_reweight_R1_a0p25.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgreweight_a0p25_asg_v5_Weather_reweight_R1_a0p25/spectral_gate_weights.csv` |
| Weather | 0.50 | 0.0815 | 0.0122 | 0.011325 | `logs/asg_v5/Weather_reweight_R1_a0p5.log` | `checkpoints/DDPM_autoformer_weather_ftS_sl720_ll720_pl672_lr0.001_bs32_invFalse_itr0_asrR1_asgG0p001_asgreweight_a0p5_asg_v5_Weather_reweight_R1_a0p5/spectral_gate_weights.csv` |
| Caiso | 0.10 | 0.2376 | 0.1627 | 0.210038 | `logs/asg_v5/Caiso_reweight_R0_a0p1.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgreweight_a0p1_asg_v5_Caiso_reweight_R0_a0p1/spectral_gate_weights.csv` |
| Caiso | 0.25 | 0.2423 | 0.1563 | 0.256871 | `logs/asg_v5/Caiso_reweight_R0_a0p25.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgreweight_a0p25_asg_v5_Caiso_reweight_R0_a0p25/spectral_gate_weights.csv` |
| Caiso | 0.50 | 0.2387 | 0.1612 | 0.219534 | `logs/asg_v5/Caiso_reweight_R0_a0p5.log` | `checkpoints/DDPM_caiso_ftS_sl720_ll720_pl720_lr0.001_bs32_invFalse_itr0_asrR0_asgG0p001_asgreweight_a0p5_asg_v5_Caiso_reweight_R0_a0p5/spectral_gate_weights.csv` |

## Run Counts

- fft: 4 recorded (4 ok, 0 failed)
- gate: 4 recorded (4 ok, 0 failed)
- reweight: 12 recorded (12 ok, 0 failed)
