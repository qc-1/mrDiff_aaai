# Fixed Safe-ASG Grid / Validation MAE Confirmation

Your understanding is mostly correct. Please implement according to the following decisions.

---

## 1. Old results need validation MAE re-evaluation

Confirmed.

Old v5/v6/Safe-ASG CSVs do not contain validation MAE.

Please add a revalidation script that reloads existing checkpoints and evaluates the validation set again.

For each old run, compute:

- vali_mse
- vali_mae

using the saved checkpoint.

Add these fields into the merged summary.

If a checkpoint is missing, mark:

status = missing_checkpoint

and do not use that row for validation-MAE selection.

Do not invent validation MAE from logs.

---

## 2. Early stopping and validation-MAE tracking

Keep training early stopping based on validation MSE for backward compatibility.

However, for new fixed Safe-ASG grid runs, track both:

1. best validation MSE
2. best validation MAE

During training, save two checkpoints:

- best_vali_mse checkpoint
- best_vali_mae checkpoint

Then test both checkpoints and record both result sets.

The summary should support:

### MSE-selected result

Use test result from best_vali_mse checkpoint.

### MAE-selected result

Use test result from best_vali_mae checkpoint.

For old reused runs, if only one checkpoint exists, treat it as:

best_vali_mse checkpoint

and record:

vali_mae_at_saved_checkpoint

Do not claim it is the true best validation MAE over training.

---

## 3. Validation subset

Confirmed.

Validation MAE should use exactly the same validation procedure and subset as current vali().

If current vali() breaks after the first 6 batches for Caiso/production, keep the same behavior for both MSE and MAE.

Reason:

vali_mse and vali_mae must be computed on the same validation subset.

---

## 4. fixed_safe_asg_grid.csv should contain all configs

Confirmed.

The final CSV should contain the full 4 × 3 × 4 grid:

Datasets:

- ETTh1
- ETTm1
- Weather
- Caiso

Alpha:

- 0.1
- 0.25
- 0.5

Rho:

- 0.1
- 0.25
- 0.5
- 1.0

Total:

48 rows

Rows should include a status field:

- reused
- success
- failed
- missing_checkpoint

Reused rows should be explicitly marked.

---

## 5. rho=1.0 reuse rule

Confirmed.

Safe-ASG with:

rho = 1.0

is equivalent to:

normalized_reweight

Therefore:

Reuse existing v6 results for the same alpha whenever available.

Currently available:

- alpha=0.25, rho=1.0
- alpha=0.5, rho=1.0

Missing:

- alpha=0.1, rho=1.0

So alpha=0.1, rho=1.0 still needs a new run.

---

## 6. Validation-MAE selection table

Generate three tables:

### Table 1: validation-MSE selected

Use best_vali_mse checkpoint where available.

This is backward-compatible with previous experiments.

### Table 2: validation-MAE selected

Use best_vali_mae checkpoint for new grid runs.

For reused old rows, only include them if validation MAE was recomputed from the saved checkpoint. Mark clearly as:

vali_mae_at_saved_checkpoint

### Table 3: oracle test-MAE selected

Only for debugging.

Do not use oracle test-best as the paper-facing table.

---

## 7. Implementation requirements

Please implement:

1. vali() returns both MSE and MAE.
2. Runner parses and records both validation MSE and validation MAE.
3. New training runs track best validation MSE and best validation MAE.
4. New fixed grid runner supports reuse of existing results.
5. Revalidation script fills validation MAE for old checkpoints.
6. Summary script merges:
   - v5 CSV
   - v6 CSV
   - Safe-ASG CSV
   - new fixed grid CSV
   - revalidated validation metrics

---

## 8. Output paths

Save:

results/fixed_safe_asg_grid.csv

results/fixed_safe_asg_grid_revalidated.csv

results/fixed_safe_asg_grid_summary.md

logs/fixed_safe_asg_grid/

Do not overwrite previous v5/v6/Safe-ASG results.

---

## 9. Important note

Do not run Learnable Safe-ASG grid now.

Current Learnable Safe-ASG shows rho collapse/saturation, so focus on fixed Safe-ASG grid and validation-based selection.