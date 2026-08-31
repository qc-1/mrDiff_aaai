# Final 9-Dataset Experiments

## Main config

Use Residual Safe-ASG as final method:

alpha = 0.25
rho = 0.25
residual_lambda = 0.10

Formula:

c = c_base + residual_lambda * (c_safe - c_base)

---

## Datasets

Run on:

- Exchange
- ETTh1
- ETTm1
- Electricity
- Traffic
- Wind
- Weather
- Caiso
- NorPool

---

## Methods

Run / collect three main methods:

1. mr-Diff
2. FFT guidance
3. Residual Safe-ASG

Reuse existing mr-Diff and FFT guidance results if already available.

Only run missing experiments.

---

## Residual Safe-ASG command template

For each dataset, run:

python iclr24_main_default.py \
  --use_asr True \
  --use_asg True \
  --asg_mode residual_safe \
  --spectral_alpha 0.25 \
  --spectral_rho 0.25 \
  --residual_lambda 0.10 \
  --num_refine <DATASET_REFINE> \
  --data <DATASET_NAME> \
  --des final_residual_safe_asg

Use the same seq_len / label_len / pred_len / batch_size / K / num_refine settings as previous best FFT-guidance experiments for each dataset.

---

## Output paths

Save results to:

results/final_9datasets_main.csv

logs/final_9datasets/

results/final_9datasets_summary.md

Do not overwrite previous v5/v6/Safe-ASG/Residual results.

---

## Summary table

Generate one main paper-facing table:

| Dataset | mr-Diff MAE | FFT MAE | Residual Safe-ASG MAE | vs mr-Diff | vs FFT |
|---------|-------------|---------|------------------------|------------|--------|

Also report MSE.

---

## Extra analysis

Save an ablation table using existing results:

- FFT guidance
- v5 reweight
- v6 normalized_reweight
- fixed Safe-ASG
- learnable Safe-ASG
- Residual Safe-ASG

Do not rerun these unless results are missing.

---

## Stop rule

After the 9-dataset run finishes, do not add new model variants.

Only do:

1. result aggregation
2. visualization
3. paper writing
4. optional 3-seed runs on ETTh1, ETTm1, Weather, Caiso