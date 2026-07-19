# Modify ASR-Diff: Spectral Guidance + Residual Refinement

Current issue:
The previous implementation decomposes future Y into multiple spectral components:
Y = Y1 + Y2 + ... + YK

and trains each stage to predict Yi.

Experiments show:
- K=1 spectral guidance works well.
- K=2/K=3 spectral component prediction degrades.

Please change the design to residual refinement.

---

## New ASR-Diff Design

Keep:

1. Adaptive spectral guidance module
2. Temporal diffusion backbone
3. Original mr-Diff compatibility

Remove:

- future spectral component target decomposition
- independent diffusion prediction for each spectral band


---

# New Training Pipeline


## Stage 0: Base Diffusion

Use the original diffusion objective.

Input:

history X

+

spectral guidance c_s


Target:

future Y


Learn:

Y0_hat = Diffusion(X, c_s)


---

## Stage 1+ Residual Refinement


For refinement stage i:


Compute residual target:

R_i = Y - Y_(i-1)_hat


Train diffusion model to predict residual:


DeltaY_i = Diffusion(
    X,
    c_s,
    Y_(i-1)_hat
)


Update:


Y_i_hat = Y_(i-1)_hat + DeltaY_i


Repeat for multiple refinement stages.


---

# Inference Pipeline


Given history X:


1. Generate base prediction:

Y0_hat = BaseDiffusion(X, c_s)


2. Refinement:


for i in range(num_refine):

    residual = RefinementDiffusion(
        X,
        c_s,
        current_prediction
    )

    current_prediction += residual


Final:

Y_hat = current_prediction


---

# Spectral Guidance


Keep current adaptive spectral decomposition.

Important:

Frequency domain is only used for:

- extracting spectral guidance
- visualization


Do NOT perform diffusion in frequency domain.


Inference spectral guidance must come from:

historical sequence X only.


Do NOT use future information.


---

# Hyperparameters


Replace:

num_stages


with:

num_refine


Meaning:

num_refine=0:

ASR-Diff with spectral guidance only


num_refine=1:

Base diffusion + one residual refinement


num_refine=2:

Base diffusion + two residual refinements


---

# Loss


Keep original diffusion loss.

For residual stage:

target = residual


No frequency reconstruction loss for now.


---

# Ablation experiments


Need support:


1. Original mr-Diff

use_asr=False


2. Spectral guidance only

use_asr=True

num_refine=0


3. One refinement

num_refine=1


4. Two refinements

num_refine=2


---

# Implementation requirement


Modify minimally.

Do not rewrite diffusion backbone.

Reuse existing DDPM and UNet.

Report:

1. Modified files.
2. Training flow.
3. Inference flow.
4. Example commands.