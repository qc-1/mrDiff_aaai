# Learnable Safe-ASG Implementation Confirmation

Your understanding is correct. Please implement in the following order.

---

## 1. First-stage experiment scope

Confirmed.

First only run Part 2:

- alpha = 0.25
- rho_init = 0.25
- datasets:
  - ETTh1
  - ETTm1
  - Weather
  - Caiso

Only train learnable_safe.

Total new experiments:

4 runs

Do NOT run the 3 x 3 alpha/rho_init grid yet.

Part 4 grid search should only start after the first 4-run sanity check confirms that Learnable Safe-ASG works.

---

## 2. RhoNet input statistics

Confirmed.

rho should be per sample:

rho shape:

[B, 1, 1]

For input tensors:

A, E, w

with shape:

[B, C, F]

Compute statistics over channel and frequency dimensions:

mean(dim=(1,2))

std(dim=(1,2))

Use six scalar features per sample:

mean(A)
std(A)
mean(E)
std(E)
mean(w)
std(w)

Final pooled feature shape:

[B, 6]

Do NOT compute rho per channel.

Do NOT compute rho per frequency.

Do NOT aggregate across batch.

---

## 3. rho_values.csv

Confirmed.

During test, save per-sample rho values.

CSV format:

sample_index,rho_value

It is acceptable to save all test samples.

The summary should additionally report:

- mean rho
- std rho
- min rho
- max rho

This is important for paper visualization and analysis.

---

## 4. Validation-selected result

Confirmed.

For the first-stage Learnable Safe-ASG sanity run, each dataset only has one configuration, so validation-selected result is the same as that configuration.

However, when comparing against fixed Safe-ASG, v5, or v6, the summary should include two tables:

1. Validation-selected table

This is the paper-facing table.

Use validation MSE to select configuration.

2. Oracle test-best table

This is only for debugging.

Do not use oracle test-best as the main paper result.

This replaces the previous summary logic that selected “Best Safe MAE” directly by test MAE.

---

## 5. rho_init and checkpoint naming

Confirmed.

Add:

--rho_init

default:

0.25

Initialize the last bias of RhoNet using:

bias = logit(rho_init)

Checkpoint / setting name must include rho_init.

Use format such as:

_rhoinit0p25

Example:

_asglearnablesafe_a0p25_rhoinit0p25

This avoids overwriting future grid runs.

---

## 6. lambda_gate behavior

Confirmed.

For:

asg_mode = learnable_safe

gate_loss() should return None.

No gate regularization should be applied.

Training loss remains:

L = L_diffusion

Runner may still pass --lambda_gate 0.001 for compatibility, but CSV should record the effective lambda_gate as:

0.0

to avoid confusion.

---

## 7. Implementation order

Please implement in this order:

1. Add asg_mode="learnable_safe"
2. Add --rho_init
3. Implement RhoNet
4. Implement rho bias initialization
5. Implement rho_values.csv export
6. Add independent runner
7. Add independent summary script
8. Dry-run one small experiment
9. Run the 4 sanity experiments

---

## 8. Output paths

Save results to:

results/learnable_safe_asg_univariate.csv

logs/learnable_safe_asg/

results/learnable_safe_asg_summary.md

Do not overwrite previous v5/v6/Safe-ASG results.

---

## 9. Report after implementation

Please report:

1. Modified files
2. Learnable Safe-ASG formula
3. RhoNet input/output shapes
4. rho_init implementation
5. rho_values.csv format
6. Dry-run result
7. Four-dataset sanity results
8. Validation-selected and oracle test-best comparison tables

Do not add:

- transformer spectral encoder
- complex-valued network
- frequency-domain diffusion
- new diffusion loss
- new refinement mechanism