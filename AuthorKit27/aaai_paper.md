# AAAI 2027 Paper Writing Task

## Target Paper

Title:

Residual Adaptive Spectral Guidance for Diffusion-based Long-term Time Series Forecasting

Short name:

RASG-Diff


## Writing Goal

Write a complete AAAI 2027 main conference paper draft.

The paper should follow AAAI style:

- Two-column AAAI format
- Abstract without citations
- Main sections:
  1. Introduction
  2. Related Work
  3. Method
  4. Experiments
  5. Conclusion
  References

Follow AAAI2027 template requirements.

Do not change the LaTeX style file.
Do not use forbidden packages.
Do not use hyperref.
Do not modify margins/font/spacing.

---

# Core Paper Story

The paper is NOT about inventing a stronger frequency predictor.

The central research question:

"How can adaptive spectral information be effectively incorporated into diffusion-based time series forecasting without destabilizing the original guidance mechanism?"

The main observation:

1. Spectral information is useful for time series forecasting.
2. Direct adaptive spectral modulation can enhance informative frequencies.
3. However, directly replacing the original spectral guidance may distort useful frequency structures and cause unstable performance.
4. Therefore, adaptive spectral information should complement rather than replace stable guidance.

The key idea:

Residual Adaptive Spectral Guidance.

Instead of:

c = c_ASG

we propose:

c = c_base + lambda(c_ASG - c_base)

where:

- c_base:
  original stable spectral guidance

- c_ASG:
  adaptive Safe-ASG guidance

- lambda:
  residual correction strength


---

# Abstract Writing

Write an abstract with this structure:

Paragraph 1:
Motivation.

Explain:

- diffusion models are promising for long-term forecasting;
- spectral information is important;
- existing methods either ignore frequency information or introduce it through unstable direct modulation.


Paragraph 2:
Method.

Introduce:

RASG-Diff.

Explain:

- preserve stable spectral guidance;
- adaptive spectral modulation;
- residual correction mechanism.


Paragraph 3:
Experiments.

Mention:

- 9 benchmark datasets;
- competitive performance against diffusion forecasting baselines;
- ablation shows residual correction is more stable than direct spectral modulation.


Do NOT write:

- "state-of-the-art"
- "outperforms all methods"
- "consistently achieves best results"


---

# 1. Introduction

Write 4 paragraphs.


## Paragraph 1: Diffusion forecasting background

Discuss:

- diffusion models for time series forecasting;
- probabilistic forecasting ability;
- iterative denoising formulation.


Example direction:

"Diffusion models have recently emerged as powerful generative approaches for modeling complex temporal distributions."


---

## Paragraph 2: Frequency-domain motivation

Explain:

Time series contain:

- trend information;
- periodic patterns;
- multi-scale frequency components.


Existing spectral methods:

- Fourier decomposition;
- frequency-aware representation learning;
- spectral conditioning.


However:

frequency information is difficult to incorporate into diffusion models.


Important:

Do not claim nobody uses frequency information.


---

## Paragraph 3: Problem and motivation

This is the most important paragraph.

Explain:

Current adaptive spectral modulation has a limitation:

Direct replacement:

c = c_ASG

may amplify useful frequencies but also distort stable temporal structures.


Introduce the observation:

The original spectral guidance provides a reliable prior.

Therefore:

adaptive spectral information should act as correction.


---

## Paragraph 4: Contribution

Write contributions as bullet points.

Contribution 1:

We identify the instability problem of directly injecting adaptive spectral modulation into diffusion forecasting.


Contribution 2:

We propose RASG-Diff, a residual adaptive spectral guidance framework that preserves stable spectral guidance and injects adaptive frequency correction.


Contribution 3:

Extensive experiments on nine benchmarks demonstrate competitive performance and validate the stability advantage of residual spectral correction.


---

# 2. Related Work


Write three subsections.


## 2.1 Diffusion Models for Time Series Forecasting

Discuss:

- TimeGrad
- CSDI
- SSSD
- Diffusion-TS
- mr-Diff


Position:

Existing methods focus on temporal modeling, decomposition, or resolution.


Our difference:

adaptive spectral guidance for diffusion conditioning.


---

## 2.2 Frequency-domain Time Series Forecasting

Discuss:

- Fourier analysis
- frequency decomposition
- FEDformer
- TimesNet
- frequency-aware models


Position:

Existing works mainly use frequency information for representation learning.

Our work studies spectral guidance in diffusion models.


---

## 2.3 Conditional Guidance in Diffusion Models

Discuss:

- conditional generation;
- guidance mechanisms;
- conditioning strategies.


Position:

Our spectral guidance can be viewed as a condition refinement mechanism.


---

# 3. Method


Need one overview figure.


Figure:

Historical sequence X

       |
       |------------------------
       |                        |
Base Spectral Guidance     Adaptive Spectral Branch

       |                        |
     c_base                  c_ASG

              |
       Residual Fusion

              |
      Diffusion Model

              |
        Forecast


---

# 3.1 Preliminary

Introduce diffusion forecasting.


Include:

Forward diffusion:

x_t = sqrt(alpha_t)x_0 + sqrt(1-alpha_t)epsilon


Reverse process:

epsilon_theta(x_t,t,c)


Explain:

c is conditioning information.

Our contribution modifies c.


---

# 3.2 Motivation

Explain why residual guidance is needed.

Compare:


Direct modulation:

c = c_ASG


Residual correction:

c = c_base + lambda(c_ASG-c_base)


Explain:

lambda=0:
recover original guidance


lambda=1:
full adaptive spectral guidance


---

# 3.3 Residual Adaptive Spectral Guidance


Three steps.


## Step 1: Spectral Importance Estimation

Input:

historical sequence X


FFT:

A = |FFT(X)|


Energy:

E = A^2


Learnable gate:

w = sigmoid(G(A,E))


---

## Step 2: Safe Spectral Modulation


Use:

s = 1 + alpha*w


Normalize:

s_norm = s / mean(s)


Safe modulation:

s_safe = 1 + rho(s_norm-1)


Weighted spectrum:

A_safe = A*s_safe


---

## Step 3: Residual Spectral Fusion


Base branch:

c_base


Adaptive branch:

c_ASG


Final condition:

c = c_base + lambda(c_ASG-c_base)


---

# 3.4 Training Objective


Keep diffusion loss unchanged.

Explain:

RASG-Diff does not introduce additional optimization objectives.

Only modifies conditioning.


---

# 4. Experiments


## 4.1 Experimental Setup


Datasets:

9 benchmarks:

- ETTh1
- ETTm1
- Exchange
- Electricity
- Traffic
- Weather
- Wind
- Caiso
- NorPool


Metrics:

MAE
MSE


Baselines:

External:

- mr-Diff


Internal ablations:

- Base Spectral Guidance
- Direct ASG
- Safe-ASG
- RASG-Diff


Important:

Do not call Base Spectral Guidance "existing FFT method".

It is an internal ablation variant.


---

# 4.2 Main Results


Main table:

Compare:

mr-Diff

Base Spectral Guidance

RASG-Diff


Discuss:

- improvement over mr-Diff;
- competitive with spectral guidance;
- stability.


Do not claim:

RASG-Diff wins every dataset.


---

# 4.3 Ablation Studies


Include:

## Direct spectral modulation

Show:

adaptive modulation can be unstable.


## Residual correction

Show:

residual fusion improves stability.


Table:

Variant:

- Base guidance
- Direct ASG
- Normalized ASG
- Safe-ASG
- RASG-Diff


---

# 4.4 Spectral Analysis


Add visualization:

- learned spectral weights;
- effective modulation strength;
- examples from datasets.


Explain:

RASG-Diff adjusts frequency information conservatively.


---

# Conclusion


Write:

1. Adaptive spectral information is useful.
2. Direct replacement is unstable.
3. Residual spectral correction provides a stable solution.


Do not claim universal SOTA.


---

# Writing Style Requirements

Use AAAI style:

- concise;
- technical;
- avoid exaggerated claims;
- focus on insight.

Avoid phrases:

"first time"
"novel paradigm"
"significant breakthrough"
"state-of-the-art"


Prefer:

"we propose"
"we investigate"
"we demonstrate"
"we observe"


---

# Final Check

Before finishing:

Check:

- abstract <= normal AAAI length
- contributions match experiments
- no unsupported claims
- Base Spectral Guidance is clearly marked as ablation
- RASG-Diff motivation is residual correction, not frequency prediction