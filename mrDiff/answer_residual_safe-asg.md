# Residual Safe-ASG Confirmation

Your observation is correct.

The current repository's FFT guidance baseline is NOT:

c_fft = Encoder(A)

Instead, the current FFT-style guidance path is:

x_past
-> AdaptiveSpectralDecomposer(x_past)
-> dominant time-domain component
-> SpectralGuidanceEncoder
-> c_base

Therefore, we should NOT implement Option 1 as the main experiment.

Please implement Option 2.

---

## Main Decision

Use the existing FFT guidance path as the anchor branch.

Use Safe-ASG as an additional residual correction branch.

The goal is:

residual_lambda = 0

must exactly recover the current FFT guidance baseline.

---

## Formula

Current FFT guidance branch:

c_base = OldSpectralGuidance(
    spectral_decomposer(x_past)
)

Safe-ASG branch:

A = abs(rFFT(x_past))

E = A^2

w = sigmoid(Gate([A, E]))

s = 1 + alpha * w

s_norm = s / (s.mean(dim=-1, keepdim=True) + eps)

s_safe = 1 + rho * (s_norm - 1)

A_safe = A * s_safe

c_safe = AdaptiveSpectralGuidanceEncoder(A_safe)

Residual fusion:

c = c_base + residual_lambda * (c_safe - c_base)

---

## Interpretation

residual_lambda = 0:

c = c_base

Exactly equivalent to the existing FFT guidance baseline.

residual_lambda = 1:

c = c_safe

Equivalent to replacing FFT guidance with Safe-ASG guidance.

0 < residual_lambda < 1:

Use FFT guidance as the stable anchor and inject partial adaptive spectral correction.

---

## Important Override

The previous instruction said:

"Use the same encoder for both branches."

Please override that instruction.

In this version, use two branches:

1. Existing FFT guidance branch:
   - AdaptiveSpectralDecomposer
   - SpectralGuidanceEncoder

2. Safe-ASG branch:
   - rFFT amplitude / energy
   - Adaptive spectral gate
   - Safe spectral modulation
   - AdaptiveSpectralGuidanceEncoder

Reason:

The priority is strict fallback to the existing FFT baseline.

Parameter sharing is less important than preserving the stable baseline.

---

## Keep Condition Shape

The final fused guidance c must keep the same shape as previous guidance:

[B, C, pred_len]

Condition remains unchanged.

Base stage:

[X, c]

Refinement stage:

[X, current_prediction + c]

Do NOT change UNet input.

---

## CLI Arguments

Add:

--asg_mode residual_safe

Add:

--residual_lambda

default:

0.5

Use existing:

--spectral_alpha

--spectral_rho

For residual_safe:

alpha controls Safe-ASG modulation strength.

rho controls Safe-ASG interpolation strength.

residual_lambda controls how much Safe-ASG correction is injected into the FFT baseline.

---

## Gate Loss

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

## Experiment Plan

Run four sanity datasets first:

- ETTh1
- ETTm1
- Weather
- Caiso

Use the same K / num_refine settings as previous experiments.

Fixed:

alpha = 0.25

Sweep:

rho in {0.25, 0.5, 1.0}

residual_lambda in {0.1, 0.25, 0.5}

Total new runs:

4 datasets × 3 rho × 3 lambda = 36 runs

Do not rerun FFT/v5/v6/Safe-ASG baselines.

Reuse existing CSVs for comparison.

---

## Selection Rule

Do not select by test MAE for paper-facing results.

Summary should report:

1. validation-MSE selected table
2. validation-MAE selected table
3. oracle test-MAE selected table

Oracle test-MAE is only for debugging.

---

## Output Paths

Save:

results/residual_safe_asg_univariate.csv

logs/residual_safe_asg/

results/residual_safe_asg_summary.md

Do not overwrite previous results.

---

## Summary Requirements

Compare against:

1. FFT guidance
2. v5 reweight
3. v6 normalized reweight
4. fixed Safe-ASG
5. Learnable Safe-ASG
6. Residual Safe-ASG

Report:

- selected rho
- selected residual_lambda
- Safe vs FFT
- Safe vs fixed Safe-ASG
- Safe vs Learnable Safe-ASG

---

## Report After Implementation

Please report:

1. Modified files
2. Exact anchored residual formula
3. Difference from the previous shared-encoder formulation
4. New CLI arguments
5. Experiment commands
6. Validation-MSE / validation-MAE / oracle test-MAE tables

Do not add:

- new losses
- learnable rho
- new refinement mechanism
- frequency-domain diffusion
- complex FFT
- transformer spectral encoder