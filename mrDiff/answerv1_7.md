

## 1. Module location

Use:

models_diffusion/spectral_decomposer.py
models_diffusion/spectral_guidance.py

Do not create a new models directory.

---

## 2. Spectral decomposition granularity

Use:

Per-sample cross-channel aggregated spectral energy.

Given:

X: [B,L,C]

Compute:

F = FFT(X)

Energy:

E_k = sum_c |F_{k,c}|^2

Each sample has its own frequency ranking.

Do NOT use:
- per-channel independent assignment
- batch-level shared assignment

---

## 3. Frequency grouping

Use energy-based grouping.

Do NOT split by frequency index.

For num_stages=K:

Sort frequencies by energy.

Divide frequency components into K groups according to cumulative energy.

Example:

Stage 1:
highest energy components

Stage 2:
medium energy components

Stage K:
remaining components


---

## 4. ASR and mr-Diff relation

Do NOT create outer spectral stages on top of mr-Diff bridges.

Do NOT multiply spectral stages with original bridges.

Instead:

Replace the original multi-resolution bridge target decomposition with spectral-stage decomposition.

The number of diffusion workers should remain unchanged.

ASR stage corresponds to:

spectral energy refinement stage.

---

## 5. Training target

During training:

Future Y is available.

Decompose:

Y -> {Y1,Y2,...,YK}

using FFT energy grouping.

Each stage learns:

Stage i:

p(Y_i | X, previous generated components, spectral guidance)


---

## 6. Inference

Do NOT use future information.

Spectral guidance comes from:

historical sequence X only.

Inference:

Stage 1:
condition on X spectral guidance

Stage 2:
condition on X spectral guidance + generated Y1

Stage 3:
condition on X spectral guidance + generated Y1+Y2

Final:

Y_hat=sum(Y_i_hat)

---

## 7. num_stages=1

Implement as ablation:

Spectral guidance only.

No decomposition.

Target:

full future Y.


---

## 8. Loss

Do not implement lambda_freq in first version.

Only use original diffusion loss:

L=sum_i L_diffusion(Y_i)


Keep code simple.

---

## 9. First implementation goal

Prioritize:

1. train successfully
2. test successfully
3. reproduce baseline
4. run K=1/2/3 ablation


Do not add:
- frequency reconstruction loss
- complex-valued network
- additional attention modules

After implementation, report:
- modified files
- training flow
- inference flow
- commands