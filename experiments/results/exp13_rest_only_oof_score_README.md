# Experiment 13 exact-S3 rest-only OOF score

**File:** `experiments/results/exp13_rest_only_oof_score.csv`

**Columns:** `Subject`, `rest_only_score`

- `Subject` — HCP Young Adult subject ID as a string, in the same identifier format used by the task experiments. This is the join column. Rows are in ascending `Subject` order.
- `rest_only_score` — out-of-fold ridge prediction for `CogTotalComp_AgeAdj` (target units), one score per subject.

**Rows:** 960 data rows, 960 unique `Subject` IDs, no NaNs or infinite values. The IDs match the same 960 all-7-task-complete subjects used by Experiments 10, 12 and 13, and join one to one (960/960) with the task-stack rows.

**Split design:** outer split design rep 0, seed `20261231`, family-batch-grouped 10-fold CV (20 family-disjoint batches). This is the rep-0 split design used in Experiments 12 and 13. It is a single OOF vector for rep 0; for same-fold stacking on other split designs or the fresh exp17 seeds, rebuild the rest-only score fold-wise from the exact rest block.

**Rest extraction pipeline:** HCP-YA open-access S3 (`hcp-openaccess/HCP_1200`), `MNINonLinear/Results/rfMRI_REST{1,2}_{LR,RL}/*_Atlas_MSMAll_hp2000_clean.dtseries.nii`; exact Experiment 11 pipeline at the Schaefer-200 parcellation, cortical parcel means with the same cached Experiment 9/10/12 Schaefer-200 matrix and label-0 fill, per-run Pearson r clipped to ±0.9999, Fisher-z, four runs averaged in Fisher-z, upper triangle 19,900 edges. No extra 0.009–0.08 Hz bandpass filter. Raw dtseries were streamed and discarded; no raw edges or full FC matrices are committed.

**How the score was produced:** rest-only ridge using the same protocol as Experiment 12/13:
1. Row-wise z-score the 19,900 rest edges within each subject.
2. Inside each outer-training fold only, residualise edges and target on an intercept plus covariates: age, sex and the seven task motion summaries. Covariate medians and standardisation use outer-training rows only.
3. Standardise residual edges on the outer-training rows.
4. Fit ridge on the residual target with alpha chosen by inner 4-fold subject-unique CV (MSE objective, alpha grid 0.01–100,000). **Alpha chosen: 10000 in every one of the 10 outer folds.**
5. Add the outer-training linear covariate part back to the outer-test residual prediction.
6. Outer-test subjects never enter scaling, residualisation, alpha choice or fitting.

**Rep-0 checks (exact-S3 score):**
- r = 0.484083, R² = 0.226816, MAE = 14.172117, high/low formula = 59.2158%, high/low empirical = 68.0208% (matches the stored Experiment 13 rest-only rep-0 result exactly).
- Score mean = 114.43529801, population SD (ddof=0) = 11.46606497, range 43.41302822 to 150.48401955.

**Comparison with the Experiment 12 bandpassed rest-only score:** recomputed with the same protocol, rows, covariates and rep-0 split design from the Experiment 12 public LLNL/UCSD bandpassed rest FC release (19,900 Schaefer-200 edges). Pearson correlation between the two 960-subject OOF score vectors = **0.94297496**. Experiment 12 bandpassed score mean = 114.44287198, population SD = 11.52934838; rep-0 rest-only r = 0.486331, R² = 0.228833, MAE = 14.154953. Alpha was also 10000 in every fold for the bandpassed score. The score loses little correlation; the edge-level change is the removal of the extra 0.009–0.08 Hz bandpass (mean Fisher-z 0.2279 exact S3 vs 0.3166 public bandpassed).

**Rebuild script:** `experiments/exp13_hcp_rest_s3/export_rest_score.py` (requires the caches outside git in `~/hcp_cache/exp13` and `~/hcp_cache/exp12`). It also checks both rep-0 metrics against the stored aggregate JSON files.
