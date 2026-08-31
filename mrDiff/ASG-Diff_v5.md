# ASG-Diff v5: Adaptive Spectral Reweighting

## Motivation

v4 Adaptive Spectral Gating shows improvements on:

- ETTh1
- ETTm1
- Traffic
- Wind

but causes severe degradation on:

- Weather
- Caiso

Analysis:

The sigmoid gate:

A_weighted = w * A

only suppresses frequency components.

This may remove low-energy but important predictive frequencies.

v5 changes the mechanism from:

frequency selection

to:

frequency reweighting.


---

# Keep unchanged

Do NOT modify:

- diffusion backbone
- DDPM
- UNet
- refinement pipeline
- dataset processing
- training loop structure


Only modify:

spectral guidance module.


---

# 1. Remove gate sparsity regularization

Disable:


L_gate = mean(abs(w))


Do NOT add:

lambda_gate


The total loss becomes:


L = L_diffusion


Reason:

The previous regularization encourages suppression,
which may remove useful frequency components.


---

# 2. Adaptive Spectral Reweighting


Current v4:


A_weighted = w * A


where:


w = sigmoid(gate_output)


Problem:

w in (0,1)

only decreases amplitude.


---

Modify to:


A_weighted = A * (1 + alpha * w)


where:


w = sigmoid(gate_output)


alpha is a scaling factor.



Default:


--spectral_alpha 0.5



Therefore:


w_effective range:


[1, 1.5]


The original spectrum is always preserved.


---

# 3. Optional stronger version

If the above is too weak, support:


A_weighted = A * (beta + alpha*w)


where:


beta = 0.5


alpha = 1.0


so:


weight range:

[0.5,1.5]


But first implement:


A_weighted = A*(1+alpha*w)



---

# 4. Keep Adaptive Gate


The gate network remains:


Input:

[A,E]


where:


A = abs(FFT(X))

E = A^2


Network:


Linear

↓

GELU

↓

Linear

↓

Sigmoid


Output:


w



---

# 5. Spectral Guidance Encoder


Keep unchanged.


Pipeline:


Historical X

↓

FFT

↓

Amplitude/Energy

↓

Adaptive Gate

↓

Spectral Reweighting

↓

Guidance Encoder

↓

Diffusion condition



Output shape must remain:


[B,C,pred_len]


---

# 6. Condition interface


Keep exactly the same as v4.


Base:


[X, spectral_condition]


Refinement:


[X, current_prediction + spectral_condition]


Do not modify UNet input.


---

# 7. Experiment plan


First run sanity check:


Datasets:


ETTh1

ETTm1

Weather

Caiso



Compare:


v4:

Adaptive gating


v5:

Adaptive reweighting



Expected:


1. Keep v4 improvements:
- ETTh1
- ETTm1


2. Recover degraded:
- Weather
- Caiso



If successful:

run full 9 datasets.


---

# 8. Output


Save:


results/asg_v5_univariate.csv


logs/asg_v5/


results/asg_v5_summary.md



Keep v4 results unchanged.


---

# 9. Report after implementation


Provide:


1. Modified files.

2. Difference between v4 and v5.

3. Exact formula of spectral weighting.

4. Training/inference flow.

5. Experiment commands.


Important:

Do not introduce:

- new neural networks
- transformer spectral encoder
- complex FFT
- frequency diffusion
- additional losses