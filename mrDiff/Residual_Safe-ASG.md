# Residual Safe-ASG Experiment Plan

## Motivation

Current observations:

1. FFT guidance is stable.
2. Safe-ASG has strong oracle potential on ETTh1, ETTm1, and Weather.
3. But validation-based alpha/rho selection is unstable.
4. Replacing FFT guidance with ASG modulation can hurt performance.

Therefore, the next step is:

Do not replace FFT guidance.

Instead:

Preserve FFT guidance as the main branch and add ASG modulation as a residual guidance correction.

---

# Core Idea

Current Safe-ASG:

c = G(A_safe)

New Residual Safe-ASG:

c_fft = G(A)

c_safe = G(A_safe)

c = c_fft + lambda_res * (c_safe - c_fft)

Equivalent interpretation:

- c_fft is stable original FFT guidance.
- c_safe - c_fft is adaptive spectral correction.
- lambda_res controls how much ASG correction is injected.

When:

lambda_res = 0

the model becomes FFT guidance.

When:

lambda_res = 1

the model becomes Safe-ASG.

With:

0 < lambda_res < 1

the model keeps FFT stability while using partial adaptive spectral correction.

---

# Keep Unchanged

Do NOT modify:

- diffusion backbone
- DDPM denoising process
- UNet architecture
- residual refinement pipeline
- dataset processing
- training objective

Only modify:

- spectral guidance module
- CLI arguments
- runner / summary scripts

---

# 1. Add New ASG Mode

Add:

--asg_mode residual_safe

Keep existing modes:

- gate
- reweight
- normalized_reweight
- safe
- learnable_safe
- residual_safe

Default remains:

gate

for backward compatibility.

---

# 2. Add Residual Guidance Strength

Add:

--residual_lambda

default:

0.5

Only used when:

asg_mode = residual_safe

Formula:

c = c_fft + residual_lambda * (c_safe - c_fft)

---

# 3. Safe Spectrum Construction

Use the same Safe-ASG spectrum formula.

Given historical sequence X:

F = rFFT(X)

A = abs(F)

E = A^2

Gate:

w = sigmoid(Gate([A,E]))

Raw scale:

s = 1 + alpha * w

Normalize along frequency dimension only:

s_norm = s / (s.mean(dim=-1, keepdim=True) + eps)

Safe modulation:

s_safe = 1 + rho * (s_norm - 1)

A_safe = A * s_safe

Important:

For A shape:

[B, C, F]

mean must be computed only over F.

Do NOT normalize across batch or channel.

---

# 4. Residual Guidance Fusion

Compute two guidance embeddings:

c_fft = Encoder(A)

c_safe = Encoder(A_safe)

Then fuse:

c = c_fft + residual_lambda * (c_safe - c_fft)

Output shape must remain:

[B, C, pred_len]

Do not change the condition interface.

Base condition remains:

[X, c]

Refinement condition remains:

[X, current_prediction + c]

---

# 5. Encoder Sharing

Use the same spectral guidance encoder G for both branches:

c_fft = G(A)

c_safe = G(A_safe)

Do NOT create two independent encoders in the first version.

Reason:

We want the difference to come from spectral modulation, not extra parameters.

---

# 6. Gate Loss

No gate regularization for residual_safe.

For:

asg_mode in {
  "reweight",
  "normalized_reweight",
  "safe",
  "learnable_safe",
  "residual_safe"
}

gate_loss() should return None.

Training loss remains:

L = L_diffusion

---

# 7. Visualization

Continue saving:

frequency_index

average_gate_weight

average_effective_weight

For residual_safe:

average_effective_weight = mean(s_safe)

Also save:

residual_lambda

alpha

rho

in the result CSV.

---

# 8. First Sanity Experiment

Do not run all 9 datasets immediately.

Run only:

- ETTh1
- ETTm1
- Weather
- Caiso

Use the same K / num_refine settings as previous experiments.

Fixed:

alpha = 0.25

Sweep:

rho in {0.25, 0.5, 1.0}

residual_lambda in {0.25, 0.5}

Total new runs:

4 datasets × 3 rho × 2 lambda = 24 runs

Reuse existing FFT / v5 / v6 / Safe-ASG results for comparison.

---

# 9. Selection Rule

Do NOT select by test MAE for paper-facing tables.

Summary should report three tables:

1. validation-MSE selected

Select config by lowest validation MSE.

2. validation-MAE selected

Select config by lowest validation MAE.

3. oracle test-MAE selected

Only for debugging.

The paper-facing result should use validation-selected results.

---

# 10. Expected Behavior

Residual Safe-ASG should:

1. Avoid ETTh1 collapse.
2. Keep ETTm1 near the best Safe-ASG result.
3. Preserve most Weather gain.
4. Reduce Caiso degradation relative to Safe-ASG.
5. Be more stable than directly replacing FFT guidance.

Target numbers:

ETTh1:

close to 0.211 or better

ETTm1:

close to 0.155 - 0.158

Weather:

better than FFT 0.0624

Caiso:

close to FFT 0.2244

---

# 11. Output Paths

Save:

results/residual_safe_asg_univariate.csv

logs/residual_safe_asg/

results/residual_safe_asg_summary.md

Do not overwrite previous results.

---

# 12. Summary Requirements

The summary should compare:

1. FFT guidance
2. v5 reweight
3. v6 normalized_reweight
4. fixed Safe-ASG
5. Learnable Safe-ASG
6. Residual Safe-ASG

Report:

- best validation-MSE selected config
- best validation-MAE selected config
- oracle test-best config
- residual_safe vs FFT
- residual_safe vs fixed Safe-ASG
- residual_safe vs Learnable Safe-ASG

---

# 13. Report After Implementation

Please report:

1. Modified files
2. Exact Residual Safe-ASG formula
3. Whether encoder is shared
4. New CLI arguments
5. Experiment commands
6. Sanity comparison table
7. Validation-MSE / validation-MAE / oracle test-MAE selection results

Do not add:

- new networks
- learnable rho
- new losses
- frequency-domain diffusion
- complex FFT
- transformer spectral encoder
- new refinement mechanism