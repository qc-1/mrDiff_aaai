# Final 9-Dataset Runner Confirmation

## 1. Command format

Use the current code arguments.

Correct command template:

python -u iclr24_main_default.py \
  --dataset <DATASET_ARG> \
  --use_asr True \
  --use_asg True \
  --asg_mode residual_safe \
  --spectral_alpha 0.25 \
  --spectral_rho 0.25 \
  --residual_lambda 0.10 \
  --num_refine <DATASET_REFINE> \
  --tag final_residual_safe_asg

Do NOT use:

--data

Do NOT use:

--des

Use:

--dataset

and:

--tag

---

## 2. Final fixed config

Confirmed.

Use one unified fixed Residual Safe-ASG config for all 9 datasets:

spectral_alpha = 0.25

spectral_rho = 0.25

residual_lambda = 0.10

This is the final main-method configuration.

Do NOT perform per-dataset validation selection for the main table.

Reason:

The goal is to show a stable unified method, not dataset-specific hyperparameter tuning.

---

## 3. Reuse existing Residual Safe-ASG runs

Reuse existing fixed-config residual runs when available.

The following datasets already have:

alpha = 0.25
rho = 0.25
residual_lambda = 0.10

from residual_safe_asg_univariate.csv:

- ETTh1
- ETTm1
- Weather
- Caiso

Do not rerun these unless the checkpoint/result is missing.

Only run missing datasets:

- Exchange
- Electricity
- Traffic
- Wind
- NorPool

---

## 4. Reuse mr-Diff and FFT guidance baselines

Confirmed.

Use:

results/asg_v4_univariate.csv

as the primary source for main-table baselines:

- mr-Diff
- FFT guidance

Reason:

It already organizes results by mrdiff / fft / asg modes and is most suitable for aggregation.

Use results/asr_v2_univariate.csv only as backup if needed.

---

## 5. Final output

Create:

results/final_9datasets_main.csv

logs/final_9datasets/

results/final_9datasets_summary.md

Each row should include:

dataset
method
mae
mse
status
source
config

For Residual Safe-ASG, config should be:

alpha=0.25, rho=0.25, residual_lambda=0.10

---

## 6. Final summary table

Generate main paper-facing table:

| Dataset | mr-Diff MAE | FFT MAE | Residual Safe-ASG MAE | Residual vs mr-Diff | Residual vs FFT |
|---------|-------------|---------|------------------------|---------------------|-----------------|

Also include MSE table.

Do not use oracle test-best residual configs in the main table.

---

## 7. Stop rule

After this final 9-dataset run:

Do not add new model variants.

Only do:

1. result aggregation
2. figure / visualization
3. ablation table
4. paper writing
5. optional 3-seed verification on ETTh1, ETTm1, Weather, Caiso