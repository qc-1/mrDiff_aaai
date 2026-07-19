# Task: Extend mr-Diff into Adaptive Spectral Refinement Diffusion (ASR-Diff)


You are modifying an existing PyTorch implementation of:

"Multi-Resolution Diffusion Models for Time Series Forecasting"

The goal is to extend it into:

**Adaptive Spectral Refinement Diffusion (ASR-Diff) for Long-Term Time Series Forecasting**

---

# Important Design Principles

DO NOT rewrite the existing framework.

Keep:
- dataset pipeline
- evaluation metrics
- diffusion backbone
- training pipeline
- original mr-Diff functionality

The new model should be an extension of mr-Diff.

The original mr-Diff should still run with:

use_asr=False


The new ASR-Diff should run with:

use_asr=True


---

# Core Idea

Existing mr-Diff models temporal multi-resolution dynamics.

ASR-Diff introduces:

1. Energy-aware spectral decomposition
2. Spectral-guided temporal diffusion
3. Multi-stage temporal refinement diffusion


Important:

The diffusion process remains in the TIME DOMAIN.

DO NOT implement frequency-domain diffusion.

Frequency domain is only used for:

- decomposition
- condition generation
- guidance


---

# Overall Architecture


Input:

Historical sequence:

X_history

Shape:

[B, input_length, channels]


Future:

Y_future

Shape:

[B, pred_length, channels]


The model learns:


Y = Y1 + Y2 + ... + YK


where:

Yi is a temporal component corresponding to one spectral energy level.


---

# Part 1: Implement Adaptive Spectral Decomposition


Create:

models/spectral_decomposer.py


Implement:


class AdaptiveSpectralDecomposer(nn.Module):


Input:

x:

[B,L,C]


Output:

spectral_components

and

spectral_guidance


---

## Step 1: FFT


Apply:


F = torch.fft.rfft(
    x,
    dim=1
)


where:

F contains:

amplitude + phase


---

## Step 2: Compute spectral energy


Energy:


E_k = |F_k|^2


For each frequency bin.


---

## Step 3: Energy-based frequency grouping


DO NOT split by frequency index.

DO NOT use:

low frequency / high frequency cutoff.


Instead:

sort frequency components according to energy.


For K stages:


K is configurable.


Example:

K=3


The spectrum is divided into:


Stage 1:

highest energy components


Stage 2:

medium energy components


Stage 3:

remaining low-energy components



Use cumulative energy:


C(k)=
sum(E_i before k) / sum(E_all)


Support:


--num_stages


Examples:

--num_stages 1
--num_stages 2
--num_stages 3
--num_stages 4


---

## Step 4: Convert each spectral group back to time domain


For each stage i:


F_i


contains selected frequency bins.


Apply:


Y_i = IFFT(F_i)


Return:


[
Y_1,
Y_2,
...
Y_K
]


Each component is still a time-domain signal.


---

# Part 2: Future Target Spectral Decomposition During Training


During training:


Given ground truth future:


Y


perform:


FFT(Y)


Energy decomposition:


Y -> {Y1,Y2,...,YK}


The diffusion model learns each component separately.


---

# Part 3: Modify Diffusion Training


Original mr-Diff:

Input:

history X


Target:

future Y



New ASR-Diff:


For stage i:


Target:

Yi


Condition:


history representation

+

spectral guidance


+

previous generated components



Training:


Stage 1:

learn:


p(Y1 | X, c1)



Stage 2:

learn:


p(Y2 | X, Y1, c2)



Stage K:

learn:


p(YK | X, Y1,...,Y(K-1), cK)



---

# Part 4: Modify Diffusion Sampling


Inference:


Given history:


X


First generate:


Y1_hat


Then:


Y2_hat conditioned on:


X + Y1_hat


Then:


Y3_hat conditioned on:


X + Y1_hat + Y2_hat


...


Finally:


Y_hat = sum(Yi_hat)



---

# Part 5: Model Conditioning Modification


Find the original mr-Diff conditioning mechanism.


Currently:

condition =
historical representation
+
multi-resolution representation


Modify to:


condition =
historical representation
+
multi-resolution representation
+
spectral guidance


The original temporal resolution information MUST remain.


ASR-Diff combines:


temporal hierarchy

+

spectral hierarchy



---

# Part 6: Add Spectral Guidance Encoder


Implement:


class SpectralGuidanceEncoder(nn.Module)


Input:

spectral component Yi


Output:


embedding vector


Example:


FFT component

↓

MLP / Linear projection

↓

spectral embedding


Concatenate with original diffusion condition.


---

# Part 7: Loss Function


Keep original diffusion loss.


For each stage:


L_i = diffusion_loss(Y_i)


Total:


L = sum_i L_i



Optional:

Add spectral reconstruction loss:


L_freq =

||FFT(Y)-FFT(Y_hat)||2



Total:


L_total =
L_diffusion
+
lambda_freq * L_freq



Add argument:


--lambda_freq


default:

0.01


---

# Part 8: Ablation Support


The code must support:


## Baseline

Original mr-Diff:


use_asr=False



## Ablation 1

Spectral guidance only:


use_asr=True

num_stages=1



## Ablation 2

Two-stage refinement:


num_stages=2



## Ablation 3

Three-stage refinement:


num_stages=3



## Full ASR-Diff:


num_stages=3


---

# Part 9: Experiments


Add command line arguments:


--use_asr

bool


--num_stages

int


--lambda_freq

float


Examples:


Baseline:

python train.py


ASR-Diff:

python train.py \
--use_asr True \
--num_stages 3


Ablation:


python train.py \
--use_asr True \
--num_stages 1


python train.py \
--use_asr True \
--num_stages 2



---

# Part 10: Visualization Support


During testing save:


1. Frequency energy distribution


Example:


frequency_index

energy


2. Stage assignment:


frequency bin -> stage id


3. Prediction decomposition:


Y1

Y2

...

YK



This is needed for paper visualization.


---

# Implementation Constraints


1. Keep backward compatibility.
2. Do not modify dataset format.
3. Do not remove original mr-Diff modules.
4. Use PyTorch native FFT.
5. Add comments explaining ASR-Diff.
6. Keep code style consistent.


Before finishing:

Provide:

1. Modified files list.
2. Architecture explanation.
3. Training flow.
4. Inference flow.
5. Commands for baseline and ASR-Diff.