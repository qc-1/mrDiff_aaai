# Safe-ASG Implementation Confirmation

Your understanding is correct. Please implement Safe-ASG with the following decisions.

---

## 1. New experiments

Do NOT rerun rho=1.0.

rho=1.0 is equivalent to v6 normalized_reweight with alpha=0.25.

Reuse existing v6 alpha=0.25 results as the rho=1.0 reference in the summary.

New Safe-ASG runs only use:

rho = 0.1, 0.25, 0.5

alpha = 0.25

Datasets:

ETTh1, ETTm1, Weather, Caiso

Total new runs:

4 datasets × 3 rho = 12 runs

---

## 2. CLI argument

Add:

--spectral_rho

default:

1.0

Only used when:

--asg_mode safe

This allows rho=1.0 to be reproduced by command, but the runner should not run it by default.

---

## 3. Required code changes

The following changes are allowed:

1. iclr24_main_default.py

Add:

--spectral_rho

Add safe to --asg_mode choices.

2. DDPM.py

Read spectral_rho and pass it to AdaptiveSpectralGuidanceEncoder.

3. spectral_guidance.py

Implement safe mode.

This is only parameter passing and ASG module logic.

Do not modify diffusion backbone.

---

## 4. Safe-ASG formula

Given amplitude:

A

Gate output:

w = sigmoid(gate_output)

Compute:

s = 1 + alpha * w

Normalize along frequency dimension only:

s_norm = s / (s.mean(dim=-1, keepdim=True) + eps)

Safe interpolation:

s_safe = 1 + rho * (s_norm - 1)

Final:

A_weighted = A * s_safe

For amplitude shape:

[B, C, F]

the mean is only over F.

Do not normalize across batch or channel.

---

## 5. Checkpoint naming

Checkpoint setting names must include rho.

Use format such as:

_asgsafe_a0p25_r0p1

or:

_asgsafe_a0p25_r0p1_<tag>

Avoid overwriting different rho runs.

---

## 6. Gate loss behavior

Update gate_loss logic:

if asg_mode in {"reweight", "normalized_reweight", "safe"}:
    return None

Only keep gate regularization for:

asg_mode="gate"

Training loss for Safe-ASG remains:

L = L_diffusion

---

## 7. Output paths

Save new Safe-ASG results to:

results/safe_asg_univariate.csv

logs/safe_asg/

results/safe_asg_summary.md

Do not overwrite v5/v6 results.

---

## 8. Summary logic

safe_asg_summary.md should read:

FFT/v5 reference:

results/asg_v5_univariate.csv

v6 reference:

results/asg_v6_univariate.csv

Safe-ASG new results:

results/safe_asg_univariate.csv

In the summary, treat:

v6 normalized_reweight alpha=0.25

as:

Safe-ASG rho=1.0 reference.

Report:

1. best rho per dataset
2. Safe-ASG vs FFT
3. Safe-ASG vs v5
4. Safe-ASG vs v6
5. whether Safe-ASG avoids ETTh1/Caiso collapse while preserving Weather gain

---

## 9. Naming

Use:

asg_mode=safe

in CSV and runner.

The output files are already named safe_asg_*.

Do not use another mode name such as safe_asg.

---

## 10. Report after implementation

Please report:

1. Modified files
2. Exact Safe-ASG formula
3. Normalization dimension
4. New CLI arguments
5. Experiment commands
6. Sanity comparison table

Do not add:

- new networks
- new losses
- frequency diffusion
- complex FFT
- transformer spectral encoder