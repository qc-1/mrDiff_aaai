# Safe-ASG: Safe Adaptive Spectral Modulation

## Motivation

Current results:

- v5 reweighting improves ETTm1 and Weather.
- v6 normalized reweighting strongly improves Weather.
- But v6 severely hurts ETTh1 and still does not recover Caiso.

Problem:

Full spectral modulation is sometimes too aggressive.

We need a safe interpolation mechanism that can fall back to the original FFT spectrum.


---

# Core idea

Use v6 normalized reweighting as the base modulation:

s = 1 + alpha * w

s_norm = s / mean(s)


v6 uses:

A_weighted = A * s_norm


Safe-ASG uses:

A_weighted = A * (1 + rho * (s_norm - 1))


where:

rho in [0,1]


Interpretation:

rho = 0:

A_weighted = A

equivalent to original FFT guidance


rho = 1:

A_weighted = A * s_norm

equivalent to v6 normalized reweighting


0 < rho < 1:

safe partial spectral modulation



---

# Keep unchanged

Do NOT modify:

- diffusion backbone
- DDPM
- UNet
- refinement pipeline
- dataset processing
- training objective


Only modify:

Adaptive Spectral Guidance module

and required CLI / runner scripts.


---

# 1. Add new ASG mode


Add a new mode:


--asg_mode safe


Keep existing modes:


gate

reweight

normalized_reweight


Default remains:


gate


for backward compatibility.


---

# 2. Add rho parameter


Add:


--spectral_rho


Default:


1.0


Only used when:


asg_mode=safe


Recommended sweep:


rho in {0.1, 0.25, 0.5, 1.0}



---

# 3. Formula


Input historical sequence:

X


FFT:


F = rFFT(X)


Amplitude:


A = abs(F)


Energy:


E = A^2


Gate:


w = sigmoid(Gate([A,E]))


Raw scale:


s = 1 + alpha * w


Normalize over frequency dimension only:


s_norm = s / (s.mean(dim=-1, keepdim=True) + eps)


Safe modulation:


s_safe = 1 + rho * (s_norm - 1)


Weighted amplitude:


A_weighted = A * s_safe



Important:

For amplitude shape:

[B, C, F]


mean must be computed only over frequency dimension F.


Do NOT normalize across batch or channel.


---

# 4. Relation to previous modes


gate / v4:


A_weighted = A * w



reweight / v5:


A_weighted = A * (1 + alpha*w)



normalized_reweight / v6:


A_weighted = A * s_norm



safe / new:


A_weighted = A * (1 + rho*(s_norm - 1))



---

# 5. Loss


No gate regularization.


For:


asg_mode in {
    "reweight",
    "normalized_reweight",
    "safe"
}


gate_loss() should return None.


Training loss remains:


L = L_diffusion



Keep gate regularization only for:


asg_mode="gate"


if already implemented.


---

# 6. Visualization


Continue saving the same columns as v5/v6:


frequency_index

average_gate_weight

average_effective_weight


For safe mode:


average_effective_weight = mean(s_safe)



Do not change CSV column names.


---

# 7. Experiment plan


Do NOT rerun FFT/v5/v6 baselines.


Reuse existing:

results/asg_v5_univariate.csv

results/asg_v6_univariate.csv


Run only Safe-ASG sanity experiments.


Datasets:


ETTh1

ETTm1

Weather

Caiso



Use:


alpha = 0.25


Sweep:


rho = 0.1

rho = 0.25

rho = 0.5

rho = 1.0



rho=1.0 is equivalent to v6 alpha=0.25, so it can be reused from v6 results if available.


Actual new runs can be:


rho = 0.1, 0.25, 0.5



Total new runs:

4 datasets × 3 rho = 12



---

# 8. Expected behavior


Safe-ASG should:

1. Keep Weather improvement from v6 as much as possible.
2. Avoid ETTh1 collapse.
3. Keep ETTm1 close to v5 best.
4. Move Caiso closer to FFT guidance.


Target behavior:


ETTh1:

close to FFT/v5 around 0.211


ETTm1:

around 0.157-0.159


Weather:

better than FFT 0.0624, ideally near v6 0.0442


Caiso:

close to FFT 0.2244



---

# 9. Output paths


Save:


results/safe_asg_univariate.csv


logs/safe_asg/


results/safe_asg_summary.md



Do not overwrite previous results.


---

# 10. Summary requirements


The summary should compare:


1. FFT guidance

2. v5 reweight

3. v6 normalized_reweight

4. Safe-ASG


Use existing CSV files for FFT/v5/v6 references.


Report:


- best rho per dataset
- Safe-ASG vs FFT
- Safe-ASG vs v5
- Safe-ASG vs v6


---

# 11. Report after implementation


Provide:

1. Modified files.
2. Formula implementation.
3. Normalization dimension.
4. New CLI arguments.
5. Experiment commands.
6. Sanity comparison table.


Important:

Do not introduce:

- new networks
- new losses
- frequency diffusion
- complex FFT
- transformer spectral encoder