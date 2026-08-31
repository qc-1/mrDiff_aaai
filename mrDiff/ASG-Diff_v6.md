# ASG-Diff v6: Normalized Adaptive Spectral Reweighting

## Motivation

v5 changes spectral gating into spectral reweighting:

A_weighted = A * (1 + alpha * w)

where:

w = sigmoid(gate_output)


v5 improves:
- ETTm1
- Weather

but alpha sensitivity is high.

Problem:

The reweighting changes the overall spectrum magnitude.

The model may learn amplitude scaling instead of frequency importance.


v6 goal:

Preserve the original spectral scale while adaptively modifying frequency importance.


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

Adaptive Spectral Guidance module.


---

# 1. Keep Adaptive Spectral Gate


Input:


Historical sequence X


FFT:


F = rFFT(X)


Amplitude:


A = abs(F)


Energy:


E = A^2


Gate network:


[A,E]

↓

MLP

↓

Sigmoid


Output:


w


where:


w in (0,1)



---

# 2. Replace v5 Reweight Formula


## v5:


A_v5 = A * (1 + alpha*w)



## v6:


First compute raw weight:


s = 1 + alpha*w



Then normalize:


s_norm = s / mean(s)


Final weighted spectrum:


A_weighted = A * s_norm



The purpose:

- preserve overall spectral magnitude
- only modify relative frequency importance



---

# 3. Alpha parameter


Keep:


--spectral_alpha


Default:


0.5


For first experiment test:


alpha:

0.25

0.5



Do not run large alpha sweep.


---

# 4. Keep v4/v5 compatibility


Keep:


--asg_mode


Modes:


gate:

v4


Formula:


A_weighted = w*A



reweight:

v5


Formula:


A_weighted = A*(1+alpha*w)



normalized_reweight:

v6


Formula:


A_weighted =
A*(1+alpha*w)/mean(1+alpha*w)



Default remains:


gate


for backward compatibility.


---

# 5. Loss


No gate regularization.


Keep:


L = L_diffusion


Do not add:

lambda_gate


---

# 6. Visualization


Save:


1. raw gate weight:

w


2. effective weight:


v6:

s_norm


CSV columns:


frequency_index

gate_weight

effective_weight


This is needed for paper analysis.


---

# 7. Experiment plan


First sanity check only:


Datasets:

ETTh1

ETTm1

Weather

Caiso



Compare:


1. FFT guidance


2. ASG v5:

asg_mode=reweight


3. ASG v6:

asg_mode=normalized_reweight



Alpha:


0.25

0.5



---

# 8. Expected behavior


v6 should:

- keep v5 improvements on ETTm1
- keep Weather recovery
- reduce sensitivity to alpha
- avoid harming Caiso due to scale shift


---

# 9. Output


Save:


results/asg_v6_univariate.csv


logs/asg_v6/


results/asg_v6_summary.md


Do not overwrite:

v4/v5 results.



---

# 10. Report after implementation


Provide:

1. Modified files.

2. Difference between v5 and v6 formulas.

3. Training/inference flow.

4. Experiment commands.

5. Sanity experiment results.


Important:

Do not add:

- new networks
- new losses
- frequency diffusion
- complex FFT