# ASR-Diff v2 Confirmation

Please implement according to the following decisions.

---

## 1. Parameter compatibility

Confirmed.

Add:

--num_refine


Keep:

--num_stages

for backward compatibility only.

If both exist:

use num_refine.

Checkpoint naming:

use:

_asrR{num_refine}


Do not remove old arguments.


---

## 2. Diffusion worker number

Confirmed.

Use:

num_refine=0:

1 diffusion worker

(base diffusion only)


num_refine=1:

2 diffusion workers

(base + one residual refinement)


num_refine=2:

3 diffusion workers

(base + two residual refinements)


The meaning changes from spectral stages to refinement stages.


---

## 3. Residual target generation during training

Use the simpler first version.

Do not run diffusion sampling inside training.

Use teacher-forced residual schedule.


Implementation:

Stage 0:

target:

Y


After base prediction:

prev_hat = model_output.detach()


Stage i:

residual target:


R_i = Y - prev_hat.detach()


Train refinement worker to predict residual.


The diffusion worker should support:

return_pred=True


Only enable this for ASR v2.

Keep original training path unchanged.


---

## 4. Refinement condition

Confirmed.


Use:


Base stage:

condition:

[X, spectral_guidance]


Refinement stage:


condition:

[X, current_prediction, spectral_guidance]


Keep tensor shape:

[B,C,seq_len+pred_len]


Do not modify UNet input structure.


Avoid introducing new condition branches.


---

## 5. Spectral guidance stage design

Simplify.

Do NOT create separate SpectralGuidanceEncoder for every stage initially.


Use one shared spectral guidance encoder.


Reason:

The main contribution is spectral guidance itself, not stage-specific spectral embedding.


All stages receive:


same spectral guidance:


c_s


with different prediction states:


base:

c_s


refine:

c_s + current_prediction


This reduces parameters and avoids overfitting.


---

## 6. Experiment output

Confirmed.


Use new paths:


results/asr_v2_univariate.csv


logs/asr_v2/


results/asr_v2_summary.md


Do not overwrite v1 results.


---

## 7. Experiment scope

Confirmed.


Run:


Datasets:

same 9 datasets as v1


Settings:

same best L/S configuration


Compare:


1. mr-Diff baseline

2. ASR-Diff v2 num_refine=0

3. ASR-Diff v2 num_refine=1

4. ASR-Diff v2 num_refine=2


Use cuda2/cuda3/cuda4/cuda5 parallel execution.


---

## Additional requirement

Before large-scale experiments:

First run a sanity check on one dataset:


ETTh1


Compare:


mr-Diff

ASR-R0

ASR-R1


Verify:


1. training converges
2. inference works
3. refinement improves or does not degrade significantly


Then launch full experiments.


---

Implementation priority:

1. Correctness
2. Reproducibility
3. Experimental comparison

Avoid adding:
- frequency loss
- extra attention
- stage-specific modules
- complex spectral mechanisms