# Next Step: Validation Selection + Fixed Safe-ASG Grid

## Motivation

Learnable Safe-ASG does not work well.

Observed issue:

- rho collapses to near 0 or near 1
- Learnable Safe-ASG only improves over fixed Safe-ASG on Caiso
- It does not outperform FFT guidance on the 4 sanity datasets

Therefore, stop learnable_safe grid search for now.

The next priority is to fix validation-based model/config selection.

---

## 1. Add validation MAE logging

Current summaries mainly use validation MSE for configuration selection.

Add validation MAE to logs/results.

For every run, record:

- vali_mae
- vali_mse
- test_mae
- test_mse

Update summary scripts accordingly.

---

## 2. Compare selection rules

For each method/config group, report three tables:

### Table 1: validation-MSE selected

Select config by lowest validation MSE.

### Table 2: validation-MAE selected

Select config by lowest validation MAE.

### Table 3: oracle test-MAE selected

Only for debugging.

Do not use oracle test-best as the paper-facing table.

---

## 3. Stop Learnable Safe-ASG for now

Do not run the 3x3 alpha/rho_init grid.

Keep learnable_safe code, but do not use it as the main method.

Reason:

rho is saturating and does not reliably improve performance.

---

## 4. Fixed Safe-ASG grid

Run fixed Safe-ASG small grid on 4 datasets:

Datasets:

- ETTh1
- ETTm1
- Weather
- Caiso

Grid:

alpha ∈ {0.1, 0.25, 0.5}

rho ∈ {0.1, 0.25, 0.5, 1.0}

Reuse existing runs when possible:

- rho=1.0, alpha=0.25 from v6
- alpha=0.25, rho={0.1,0.25,0.5} from Safe-ASG

Only run missing combinations.

---

## 5. Summary requirement

Generate:

results/fixed_safe_asg_grid.csv

results/fixed_safe_asg_grid_summary.md

Summary should include:

1. validation-MSE selected table
2. validation-MAE selected table
3. oracle test-MAE selected table
4. best alpha/rho per dataset
5. comparison against:
   - FFT guidance
   - v5 reweight
   - v6 normalized reweight
   - fixed Safe-ASG previous best
   - Learnable Safe-ASG

---

## 6. Decision rule after grid

If validation-MAE selected Safe-ASG improves over FFT on at least 3/4 sanity datasets without severe degradation, use fixed Safe-ASG as the final method.

If not, final paper should use FFT guidance as main method and keep ASG modulation as ablation/case study.

---

## 7. Do not add new modules

Do not add:

- new RhoNet variants
- new losses
- transformer spectral encoder
- complex FFT network
- frequency-domain diffusion
- new refinement mechanism