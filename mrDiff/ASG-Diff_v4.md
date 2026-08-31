# ASG-Diff v4: Adaptive Spectral Guidance Module Upgrade

## Goal

Upgrade the current spectral guidance module.

Current issue:

The current spectral guidance is similar to Fourier feature augmentation:

FFT -> MLP -> diffusion condition

This may be considered as simple frequency feature injection.

We want to introduce an adaptive spectral reasoning mechanism.

The new module should learn:

"which frequency components are important for the current forecasting task"

instead of treating all frequencies equally.


---

# Keep unchanged

Do NOT modify:

- diffusion backbone
- DDPM training process
- UNet architecture
- residual refinement pipeline
- dataset processing


Only modify:

spectral guidance module.


---

# New Adaptive Spectral Guidance (ASG)


## Pipeline


Historical sequence:

X


↓

FFT


↓

Amplitude spectrum


↓

Energy-aware spectral gating


↓

Weighted spectrum


↓

Spectral guidance encoder


↓

Condition for diffusion



---

# 1. Spectral Representation


Input:


X:

[B, L, C]


Apply FFT:


F = torch.fft.rfft(X, dim=1)


Amplitude:


A = abs(F)


Energy:


E = A ** 2


Use amplitude and energy as spectral features.


---

# 2. Adaptive Spectral Gate


Add a learnable frequency weighting module.


Implement:


class SpectralGate(nn.Module)


Input:

spectral features:

[A, E]


Output:


frequency weights:


w


where:


0 < w < 1



Suggested implementation:


Linear

↓

GELU

↓

Linear

↓

Sigmoid



The output shape should match frequency bins.



---

# 3. Weighted Spectrum


Apply:


A_weighted = w * A



The weighted spectrum represents important frequency components.


Do NOT perform frequency-domain diffusion.


Frequency domain is only used to generate guidance.



---

# 4. Spectral Guidance Encoder


Encode:


A_weighted


into diffusion condition embedding.


Example:


Linear projection

↓

MLP encoder

↓

spectral embedding


Return:


spectral_condition



---

# 5. Diffusion Condition


Keep current condition interface.


Original:


condition =
history representation
+
spectral guidance


Only replace the old spectral guidance encoder output.


Do not change UNet input dimension if possible.



---

# 6. Spectral Gate Regularization


Add optional regularization to avoid all frequencies receiving weight=1.


Add:


L_gate = mean(abs(w))


Total loss:


L = L_diffusion + lambda_gate * L_gate



Add parameter:


--lambda_gate


default:


0.001



If adding loss requires large changes:

make it optional.


---

# 7. Visualization


Save spectral weights:


frequency index

weight value


Example:


frequency:
[1,2,3,...]


weight:
[0.8,0.2,0.05,...]


This is required for paper visualization.


---

# 8. Ablation experiments


Support:


1.

mr-Diff


2.

FFT-guidance baseline

(old spectral guidance)


3.

ASG-Diff

(adaptive spectral gate)



Expected comparison:


Model | Adaptive Gate
------|--------------
mr-Diff | No
FFT guidance | No
ASG-Diff | Yes



---

# 9. Implementation constraints


- Keep code changes minimal.
- Do not add transformer modules.
- Do not add complex-valued networks.
- Do not implement frequency diffusion.
- Keep backward compatibility.

After implementation report:

1. Modified files.
2. New spectral guidance architecture.
3. Training changes.
4. Example experiment commands.