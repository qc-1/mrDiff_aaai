# ASG-Diff v6 Implementation Confirmation

Your suggestions are correct. Please implement v6 with the following decisions.

---

## 1. Frequency normalization dimension

Confirmed.


Amplitude shape:


[B, C, F]


Normalize independently for each sample and each channel.


Use:


s = 1 + alpha * w


s_norm = s / (s.mean(dim=-1, keepdim=True) + eps)


Final:


A_weighted = A * s_norm



Do NOT normalize across:

- batch dimension
- channel dimension


Reason:

Each variable should preserve its own spectral scale.


---

## 2. Implementation scope

Confirmed.


Although the main modification is inside ASG module, the following changes are allowed:


Modify:


1. iclr24_main_default.py

Add:


normalized_reweight


to:

--asg_mode choices



2. scripts/run_asg_v6_univariate.py


New runner only for v6 sanity experiments.



3. scripts/summarize_asg_v6.py


Generate v6 summary using existing v5 CSV as reference.



Do NOT modify diffusion backbone.


DDPM.py should remain unchanged if current asg_mode passing is already sufficient.


---

## 3. Gate loss behavior

Confirmed.


v6 should follow v5 behavior.


For:


mode in:

{
"reweight",
"normalized_reweight"
}


Return:


gate_loss = None



Total loss:


L = L_diffusion



Keep gate regularization only for:

mode="gate"


---

## 4. CSV compatibility

Confirmed.


Keep the same column names as v5:


average_gate_weight


average_effective_weight



For v6:


average_effective_weight


stores:


mean(s_norm)



Do not create new column names.


---

## 5. Experiment strategy

Confirmed.


Do NOT rerun FFT baseline or v5.


Reuse:

results/asg_v5_univariate.csv


for comparison.


Only run v6:


Datasets:


ETTh1

ETTm1

Weather

Caiso



Alpha:


0.25

0.5



Total:


4 datasets × 2 alpha = 8 experiments


---

## 6. Storage constraint

Confirmed.


Avoid redundant experiments.

Do not run full 9 datasets now.


Only perform sanity validation.


---

## 7. Output


Save:


results/asg_v6_univariate.csv


logs/asg_v6/


results/asg_v6_summary.md



Summary should compare:


FFT guidance:

from v5 CSV


ASG v5:

from v5 CSV


ASG v6:

from new results



---

## 8. Report after implementation


Provide:


1. Modified files.

2. Exact v5 vs v6 formula.

3. Normalization dimension.

4. Experiment commands.

5. ETTh1/ETTm1/Weather/Caiso comparison table.