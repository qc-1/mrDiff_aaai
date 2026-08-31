# Next Experiment Plan: Learnable Safe-ASG

## Goal

Current Safe-ASG uses a manually selected interpolation strength:

A_weighted = A * (1 + rho * (s_norm - 1))

where rho is fixed.

Results show that different datasets prefer different rho values.

Next goal:

Learn rho from the input spectrum automatically.

This avoids manually tuning rho on the test set and makes the method more suitable for paper submission.


---

# Part 1: Implement Learnable Safe-ASG

## 1. Add new ASG mode

Add:

--asg_mode learnable_safe

Keep existing modes:

- gate
- reweight
- normalized_reweight
- safe
- learnable_safe

Default remains:

gate

for backward compatibility.


---

## 2. Formula

Given historical input:

X

Compute:

F = rFFT(X)

A = abs(F)

E = A^2

Gate:

w = sigmoid(Gate([A, E]))

Raw scale:

s = 1 + alpha * w

Normalize over frequency dimension only:

s_norm = s / (s.mean(dim=-1, keepdim=True) + eps)

Learn rho:

rho = sigmoid(RhoNet(pool(A, E, w)))

Final safe modulation:

s_safe = 1 + rho * (s_norm - 1)

A_weighted = A * s_safe


---

## 3. Shape requirements

Assume amplitude shape:

[B, C, F]

The normalization mean is only over frequency dimension F.

rho should be a per-sample scalar:

rho shape:

[B, 1, 1]

Do NOT use per-frequency rho in the first version.

Do NOT normalize across batch or channel.


---

## 4. RhoNet design

Keep it simple.

Use pooled spectral features:

pool(A, E, w)

Suggested features per sample:

- mean(A)
- std(A)
- mean(E)
- std(E)
- mean(w)
- std(w)

Then:

MLP

↓

Sigmoid

Output:

rho in [0, 1]

Do not use transformer or attention.


---

## 5. Rho initialization

Add:

--rho_init

default:

0.25

Initialize the last bias of RhoNet so that initial rho is close to rho_init.

Use:

bias = logit(rho_init)

This makes training start from moderate safe modulation.


---

## 6. Loss

No new loss.

For:

asg_mode in {
  "reweight",
  "normalized_reweight",
  "safe",
  "learnable_safe"
}

gate_loss() should return None.

Training loss remains:

L = L_diffusion


---

## 7. Visualization / logging

Continue saving:

frequency_index

average_gate_weight

average_effective_weight

Also save a new file:

rho_values.csv

with:

sample_index

rho_value

And in summary report:

- mean rho
- std rho
- min rho
- max rho

This is important for paper analysis.


---

# Part 2: Sanity Experiments

Do not run all 9 datasets immediately.

First run 4 datasets:

- ETTh1
- ETTm1
- Weather
- Caiso

Use the same K / num_refine settings as previous best experiments.

Set:

alpha = 0.25

rho_init = 0.25

Compare:

1. FFT guidance
2. v5 reweight
3. v6 normalized_reweight
4. fixed Safe-ASG
5. Learnable Safe-ASG


Reuse existing CSV results for FFT/v5/v6/fixed Safe-ASG when possible.

Only train new learnable_safe runs.


---

# Part 3: Selection Rule

Important:

Do NOT select hyperparameters by test MAE.

For paper, select by validation MSE.

Summary should report two tables:

1. Validation-selected result

This is the table used for paper.

2. Oracle test-best result

This is only for debugging and should not be used as the main result.

For each dataset, choose the checkpoint/config with best validation MSE.


---

# Part 4: Expanded Hyperparameter Sanity

If alpha=0.25 works reasonably, run a small grid:

alpha in {0.1, 0.25, 0.5}

rho_init in {0.1, 0.25, 0.5}

Only on:

- ETTh1
- ETTm1
- Weather
- Caiso

Goal:

Find whether learnable rho is stable across different initializations.

Do not run full 9 datasets before this sanity check.


---

# Part 5: Full 9-Dataset Run

After learnable_safe passes sanity check, run full 9 datasets.

Datasets:

- Exchange
- ETTh1
- ETTm1
- Electricity
- Traffic
- Wind
- Weather
- Caiso
- NorPool

Methods:

1. mr-Diff
2. FFT guidance
3. Learnable Safe-ASG

Optional ablation:

4. fixed Safe-ASG
5. v5 reweight
6. v6 normalized_reweight

For final paper table, prioritize:

mr-Diff vs FFT guidance vs Learnable Safe-ASG


---

# Part 6: Multi-Seed Experiments

After full 9-dataset run, run 3 seeds on key datasets:

- ETTh1
- ETTm1
- Weather
- Caiso

Report:

mean ± std

This is important because current improvements are sometimes small.


---

# Part 7: Paper Ablation Table

Prepare the following ablation table:

| Method | FFT Guidance | Adaptive Gate | Reweight | Normalize | Learnable Safe rho |
|--------|-------------|---------------|----------|-----------|--------------------|
| mr-Diff | No | No | No | No | No |
| FFT guidance | Yes | No | No | No | No |
| ASG gate | Yes | Yes | No | No | No |
| ASG reweight | Yes | Yes | Yes | No | No |
| Normalized ASG | Yes | Yes | Yes | Yes | No |
| Learnable Safe-ASG | Yes | Yes | Yes | Yes | Yes |

This table should use validation-selected results.


---

# Part 8: Output Paths

Save new results to:

results/learnable_safe_asg_univariate.csv

logs/learnable_safe_asg/

results/learnable_safe_asg_summary.md

Do not overwrite previous results.


---

# Part 9: Report After Implementation

Please report:

1. Modified files
2. Learnable Safe-ASG formula
3. RhoNet architecture
4. New CLI arguments
5. Validation-selection logic
6. Sanity experiment commands
7. Sanity results table
8. rho distribution statistics


Important:

Do not add:

- transformer spectral encoder
- complex-valued network
- frequency-domain diffusion
- new diffusion loss
- new refinement mechanism