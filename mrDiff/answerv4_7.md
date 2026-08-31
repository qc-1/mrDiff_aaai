# ASG-Diff v4 Implementation Confirmation

Please implement according to the following decisions.

The main goal of v4 is:

Compare:

FFT-based spectral guidance

vs

Adaptive Spectral Gated guidance


Only modify spectral guidance module.

Do not change diffusion/refinement logic.


---

## 1. Base version

Confirmed.

Build v4 based on v2.

Use:

use_asr=True

use_asr_v3=False


Keep v3 code but disable it.

v4 experiments should NOT use frequency-filtered residual target.


Reason:

Need clean comparison:

v2 residual refinement

+

new ASG guidance


---

## 2. Add explicit ASG switch

Confirmed.


Add:


--use_asg


Default:

False


Behavior:


use_asg=False:

Use previous spectral guidance implementation.


use_asg=True:

Use new Adaptive Spectral Guidance module.


This is required for ablation:

1. mr-Diff
2. FFT guidance
3. ASG guidance


---

## 3. ASG input source

Confirmed.


ASG should directly use:

historical sequence x_past


Input:

[B,L,C]


Do NOT use dominant component from AdaptiveSpectralDecomposer.


Reason:

The purpose of ASG is to replace fixed spectral extraction with adaptive spectral reasoning.


Old guidance:

x_past
-> decomposer
-> dominant component
-> guidance


New ASG:

x_past
-> FFT
-> amplitude/energy
-> spectral gate
-> weighted spectrum
-> guidance


Keep them as two different baselines.


---

## 4. Condition dimension

Confirmed.


Keep UNet input unchanged.


ASG output should have same shape as previous spectral guidance:


[B,C,pred_len]


Condition remains:


Base:


[X, c_s]


Refinement:


[X, current_prediction + c_s]


Do not modify diffusion backbone.


---

## 5. Gate regularization

Confirmed.


Add:


--lambda_gate


default:

0.001


Only activate when:


use_asg=True


Loss:


total_loss =
diffusion_loss
+
lambda_gate * gate_loss


where:


gate_loss = mean(abs(gate_weights))


Apply once per batch.

Do NOT duplicate gate loss for each refinement stage.


---

## 6. Visualization

Use low-intrusion implementation.


Do NOT write files every batch.


Implement:


SpectralGuidance module stores:

last_gate_weights


During test:

save average gate weights.


Save:


frequency index

average weight


for visualization.


No epoch-level dumping.


---

## 7. Experiment plan


First:

ETTh1 sanity check.


Compare:


1. mr-Diff

use_asg=False


2. FFT guidance

use_asg=False + existing guidance


3. ASG-Diff

use_asg=True


After sanity check:


Run 9 datasets.


Settings:


num_refine:

keep v2 best settings


Compare:

K=1/2/3 only if needed.


Do NOT run v3 ratio experiments.


---

## 8. Output paths


Confirmed.


Use:


results/asg_v4_univariate.csv


logs/asg_v4/


results/asg_v4_summary.md



---

## Additional implementation requirements


Keep backward compatibility.

Do not add:

- transformer spectral encoder
- complex FFT network
- frequency diffusion
- new UNet blocks


The only architectural change should be:


FFT amplitude/energy

↓

Adaptive Spectral Gate

↓

Weighted spectrum

↓

Spectral guidance embedding


After implementation report:

1. Modified files.
2. ASG module architecture.
3. Training flow.
4. Inference flow.
5. Experiment commands.