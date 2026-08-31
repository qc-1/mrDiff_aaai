# ASR-Diff v3 Implementation Confirmation

All your understanding is correct. Please implement according to the following decisions.

---

## 1. residual_energy_ratio

Confirmed.

Use cumulative spectral energy ratio.

Procedure:

Given raw residual:

R = Y - Y_hat_previous


FFT:

F = FFT(R)


Energy:

E_k = |F_k|^2


Sort frequency bins by energy descending.

Select the minimum number of frequencies whose cumulative energy reaches:

residual_energy_ratio


Example:

ratio=0.8

means keep frequency components containing 80% of residual spectral energy.


Do NOT use:

top ratio * number_of_frequency_bins


---

## 2. FFT dimension and frequency mask

Use:

FFT along prediction time dimension only.


Input:

[B, C, pred_len]


Apply:

torch.fft.rfft(
    residual,
    dim=-1
)


For frequency selection:

Use per-sample per-channel independent frequency mask.


That means:

each (B,C) has its own spectral selection.


Do NOT share mask across:
- batch
- channels


Reason:

different variables may contain different residual dynamics.


---

## 3. Multiple refinement stages target

Confirmed.


For num_refine > 1:


Each refinement stage independently recomputes filtered residual.


Stage i:


raw_residual_i:

Y - previous_prediction.detach()


Then:


FFT(raw_residual_i)

↓

energy selection

↓

R_selected_i


Train refinement worker i on:


R_selected_i


Do NOT reuse the same residual target for all refinement workers.


---

## 4. Inference pipeline

Confirmed.


Keep v2 recursive refinement.


Definitions:


num_refine=0:

Base diffusion only


num_refine=1:

Base diffusion

+

one residual correction


num_refine=2:

Base diffusion

+

first residual correction

+

second residual correction


Inference:


Y_hat = BaseDiffusion(X,c_s)


for each refinement worker:

DeltaY = RefinementDiffusion(
    X,
    c_s,
    Y_hat
)


Y_hat += DeltaY


Final output:

Y_hat


---

## 5. Residual spectral embedding

Do NOT add.

First v3 version only modifies residual target selection.


Keep UNet condition unchanged from v2:


[X, spectral_guidance, current_prediction]


Reason:

Need a clean comparison:

v2 vs v3 difference should only be:

raw residual target

vs

frequency-filtered residual target


---

## 6. Experiment output

Confirmed.


Use:


results/asr_v3_univariate.csv


logs/asr_v3/


results/asr_v3_summary.md


Do not overwrite v1/v2.


---

## Experiment plan

First:

ETTh1 sanity check.


Compare:


v2:

num_refine=0/1/2


v3:

num_refine=0/1/2


with:

residual_energy_ratio:

0.5

0.8

0.9


If ETTh1 improves:

run full 9 datasets.


---

Implementation priority:

1. Keep v2 behavior unchanged when v3 disabled.
2. Make v3 only affect residual target generation.
3. Avoid additional model parameters.
4. Report modified files and training/inference flow after implementation.