# ASR-Diff v3: Frequency-aware Residual Refinement

Based on v2, keep:

- spectral guidance
- base diffusion
- residual refinement framework


Problem:

v2 uses:

R = Y - Y_hat_base

as refinement target.

This contains unpredictable noise.

Modify refinement target using residual spectrum selection.


## Training

After base prediction:

raw_residual = Y - Y_hat_base


Apply FFT:

F = FFT(raw_residual)


Compute spectral energy:

E = |F|^2


Select top energy residual frequencies:

F_selected


Inverse FFT:

R_selected = IFFT(F_selected)


Use:

R_selected

as refinement diffusion target.


## Refinement condition

Keep:

[X, spectral_guidance, current_prediction]


Optionally add residual spectral embedding.


## Inference

Do not use future information.

Generate:

Y_base

then:

Residual diffusion predicts correction:

DeltaY


Final:

Y = Y_base + DeltaY


## Add parameter:

--residual_energy_ratio

default=0.8


Test:

0.5 / 0.8 / 0.9


Keep all other v2 settings unchanged.