# RASG-Diff Paper Revision

Revise the current AAAI 2027 draft according to the following instructions.

## Abstract

Save the current abstract.

## Introduction

Rewrite the introduction into five parts:

1. diffusion forecasting background;
2. importance of spectral structure;
3. empirical instability of direct adaptive spectral modulation;
4. the principle that adaptive information should complement rather than replace stable guidance;
5. three concrete contributions.

Add the research question:

"How can adaptive spectral information be introduced into a diffusion forecaster without destroying the stability of its original conditioning pathway?"

Do not report 6/9 or 5/9 in the introduction.

## Related Work

Keep three subsections but make the positioning clearer.

Clarify that:

- prior diffusion forecasters mainly improve denoising architectures, decomposition, or resolution;
- frequency-domain forecasters mainly use spectral information for deterministic representation learning;
- RASG-Diff refines historical conditioning rather than classifier-based diffusion guidance.

Do not describe Base Spectral Guidance as an existing external method.

## Method

Use the structure:

3.1 Problem Formulation and Diffusion Forecasting
3.2 Overview of RASG-Diff
3.3 Base Spectral Guidance
3.4 Adaptive Spectral Modulation
3.5 Residual Spectral Correction
3.6 Training Objective

Define the real implementation of the base branch:

X -> spectral decomposition -> dominant time-domain reconstruction -> base guidance encoder -> c_b.

Define the adaptive branch:

X -> rFFT -> amplitude and energy -> gate -> safe normalization -> adaptive encoder -> c_a.

Use:

Delta c = c_a - c_b

c = c_b + lambda Delta c

Clarify:

- lambda=0 exactly recovers Base Spectral Guidance;
- lambda=1 fully uses the adaptive condition;
- residual correction occurs in condition space, not prediction space.

Use cumulative diffusion notation with bar alpha_t.

Specify that safe normalization is performed only over the frequency dimension.

Do not claim that the two guidance encoders share parameters.

## Figure 1

Replace the text-only pipeline with a proper architecture figure containing:

- historical sequence;
- base spectral branch;
- adaptive spectral branch;
- amplitude and energy;
- salience gate;
- safe modulation;
- c_b and c_a;
- residual correction;
- diffusion denoiser;
- forecast.

Visually emphasize that the base branch is preserved.

## Experiments

Remove the Status column.

Merge MAE and MSE into one compact main table if possible.

Use method names:

- mr-Diff
- Base Spectral Guidance
- RASG-Diff

Do not call Base Spectral Guidance an existing FFT method.

Expand implementation details:

- data split;
- input and prediction lengths;
- optimizer;
- learning rate;
- batch size;
- diffusion steps;
- early stopping;
- seed;
- hardware.

State clearly that alpha=0.25, rho=0.25, and lambda=0.10 are fixed across all datasets.

## Main Results

Avoid leaderboard-style counting.

Discuss:

- overall competitive performance;
- clear gains on ETTh1, Electricity, ETTm1, and Weather;
- near-base behavior on Wind, Caiso, and NorPool;
- degradation on Exchange.

Do not claim universal improvement.

## Ablation

Keep the current seven variants, but explain the role of every variant.

Emphasize:

- direct adaptive variants can achieve strong dataset-specific results;
- they also cause severe failures;
- RASG-Diff reduces worst-case degradation;
- residual correction improves cross-dataset stability.

Add a quantitative stability measure if possible, such as worst-case degradation or average relative change against Base Spectral Guidance.

## Residual Strength Analysis

Add a subsection analyzing lambda.

Use existing grid results where possible.

Show performance for multiple residual strengths on representative datasets.

Explain why a small fixed lambda provides a conservative unified configuration.

## Spectral Analysis

Add actual spectral plots.

Visualize:

- average gate weight;
- safe effective weight;
- final residual correction strength.

Use representative datasets such as ETTh1, Weather, and Caiso.

Do not leave this section as purely qualitative text.

## Conclusion

Remove the sentence about future dataset-adaptive residual strengths and validation criteria.

End with the broader principle:

"Adaptive conditioning signals should complement rather than replace reliable historical guidance."

## Claim Rules

Do not use:

- state-of-the-art
- consistently outperforms
- first
- universal improvement

Use:

- competitive
- stable
- conservative
- residual correction
- unified fixed configuration