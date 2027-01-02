# Experiment 32 kill rule — repaired HCP fit and frozen transfer to AOMIC-PIOP1 (ds002785), target Raven raw score

Date written: 2027-01-02, before the HCP feature fit.

## Claim type and record

- **Label:** external transfer test on Raven's Standard Progressive Matrices raw score (`raven_score`), a named intelligence measure. **Never an IQ record.** Full-scale IQ is required for any record claim.
- **Record line:** unchanged at **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack). **Bar:** r = 0.68 across any scan type.
- **Scope:** exp32 repairs only the HCP training side of exp31 and reruns the same frozen transfer test on ds002785 (AOMIC-PIOP1). exp31 stays a dead end for its broken 50-subject Zenodo fit.

## HCP credentials and source

- Attached `hcp-s3.txt` was copied to `~/hcp-s3.txt` (mode 600, outside the repo). It is never committed, printed, or written to logs.
- Signed S3 list on `hcp-openaccess` prefix `HCP_1200/` verified before this file was written.
- Training data are the level-2 MSMAll tfMRI cope maps from the official HCP open-access S3 bucket, not a proxy release.

## HCP cohort (fixed before extraction)

Reconstructed exactly from the exp7/exp8/exp10/exp11/exp20 rules:

1. Public HCP behavioral table, subjects with non-missing `CogTotalComp_AgeAdj`: **1,187**.
2. Complete exp8 WM/rest keys (WM cope11, four cleaned MSMAll rest runs, two MSMAll WM task runs, WM and rest motion files): **996** (confirmed by signed S3 checks).
3. Complete all 7 task families (7 level-2 MSMAll cope maps + 14 task motion files): **960** (confirmed by signed S3 checks). This is the same 960-subject all-7-task-complete set as the exp11/exp20 record line.

No outcome-based filtering. Target: `CogTotalComp_AgeAdj` (mean 114.2097, SD 20.1132 in the 960 reconstructed rows). Covariates per training row: age (HCP band midpoint), sex, and **task motion** (mean relative RMS of that task's LR and RL runs).

## HCP features and exact atlas labels

- Seven HCP task contrasts from the tfMRI cope maps: wm cope11 2BK−0BK, relational cope4 REL−MATCH, social cope6 TOM−RANDOM, motor cope21 AVG−CUE, language cope4 STORY−MATH, emotion cope3 FACES−SHAPES, gambling cope6 REWARD−PUNISH. One 59,412-vertex cortical cope vector per subject-task.
- Schaefer-2018 7-network fslr32k dlabel atlases from CBIG, mapped onto HCP cortical grayordinates with the exp9/exp11 reference-surface medial-wall nearest-neighbour rule. Parcel order is fixed by ascending **label ID**, not by row position.
- **Schaefer-200:** 200 populated labels (1–200). **Schaefer-1000:** 998 populated labels; labels 533 and 903 have zero vertices in the public CBIG fslr32k dlabel and are absent from training. PIOP1 saved features are sliced by explicit label ID (HCP label `l` goes to PIOP1 column `l-1`), never by assumed row order.
- Each subject-task parcel vector is row-z scored across parcels (same transform as exp11 and exp31). HCP training rows = 960 subjects × 7 contrasts = **6,720 rows per scale**; no missing task cells.
- HCP-only cache stays outside git under `~/hcp_cache/exp32/` (one part per subject). No subject IDs or rows go in the repo.

## HCP model recipe (fixed before fit)

Task-general ridge per scale, same recipe as exp11/exp25/exp31: row-z features; training-fold covariate residualisation of features and target; training standardisation; linear ridge solved by dual Gram; inner 4-fold subject-unique alpha tuning on the alpha grid 0.01–100000; covariate add-back. Covariates age, sex, task motion. HCP-only OOF diagnostics use 5-fold × 5-repeat subject-unique folds (seed 20270125); each subject's OOF score is the mean of that subject's 7 task predictions; HCP OOF r is Pearson r of those 960 OOF scores against `CogTotalComp_AgeAdj`. Task-only NNLS stack weights of the Schaefer-200 and Schaefer-1000 OOF scores are fitted on HCP OOF only.

## Pre-registered HCP fit-quality gate (must pass before any transfer test)

The record line uses this task activation feature family at r = 0.6802 (exp11 single-scale all-7-task base scores at n=960 are about 0.64). A fit is accepted only if, at **both** Schaefer-200 and Schaefer-1000:

- **Inner r >= 0.40** (positive, same order as the record line), and
- **HCP out-of-fold r >= 0.40** (positive, same order as the record line).

In addition, the HCP OOF task-only stack r must be **>= 0.40**. If any HCP fit-quality gate fails, **stop**: report the HCP numbers and call the fit broken; do not run the PIOP1 transfer and do not substitute another data source.

## Frozen transfer protocol (only if the HCP fit gate passes)

- Apply the frozen HCP models to the saved ds002785 features (`~/hcp_cache/exp31_external/features.npz`; 205 subjects, emomatching + workingmemory, Schaefer-200/1000). **No refit and no PIOP1-fitted scaling.** The only per-subject operation is within-subject row-z of each task activation vector. For Schaefer-1000, slice the PIOP1 columns by the 998 exact HCP label IDs.
- Missing age/sex (7 of 205 subjects) are set to the HCP training-mean covariate profile before frozen application; 198 have complete age/sex.
- Models reported side by side: Schaefer-200 task score, Schaefer-1000 task score (pre-specified primary), task-only NNLS stack with frozen HCP-OOF weights. Per-task breakdown for emomatching and workingmemory.
- Statistics: Pearson r against `raven_score`; 1,000-resample subject bootstrap 95% CI (seed 20270126); 1,000-permutation label null (seed 20270127, same predictions); two-sided permutation p. Report HCP fit quality (inner r and HCP OOF r) in the same table as the transfer r.
- Put the **0.6802 record line** and the **r = 0.68 bar** in the same table.

## Transfer verdict rule

- **Dead end:** primary (Schaefer-1000) bootstrap 95% CI includes zero.
- **Tie or replication:** primary r <= 0.68 with bootstrap 95% CI above zero.
- **Above the bar:** primary r > 0.68 with bootstrap CI above zero (still not an IQ record).
- Record line stays **0.6802** regardless of the transfer result. Do not deploy the site unless the HCP fit and transfer both finish.

## Amendment 1 — 2027-01-02, before the ensemble HCP fit and before any PIOP1 transfer

- The originally pre-registered pooled task-general fit (960 subjects x 7 contrasts = 6,720 rows, one shared weight vector per scale, covariates age/sex/task motion) was run first. It **failed** the pre-registered fit-quality gate: Schaefer-200 alpha=1000, row-level inner r=0.1738, HCP OOF r=0.3872; Schaefer-1000 alpha=10000, row-level inner r=0.2146, HCP OOF r=0.4141; HCP OOF stack r=0.4141. No PIOP1 transfer was run under the pooled model.
- Reason: pooling seven heterogeneous task contrasts into one shared weight vector cannot reach the exp11/exp20 record feature-family strength (exp11 single-scale all-7-task base scores are r = 0.639 at Schaefer-200 and 0.644 at Schaefer-1000). The owner requires HCP fit quality of the same order as the 0.68 record line.
- **Repaired HCP fit pre-registered here (thresholds unchanged):** an ensemble of **seven per-task ridge models per scale**, one for each HCP contrast, each fitted on the same 960 subjects with features = that contrast's row-z parcel vector, covariates = age, sex, and that task's motion, target `CogTotalComp_AgeAdj`, same ridge recipe and alpha grid (0.01-100000, inner 4-fold subject-unique tuning). The HCP fit score per subject is the mean of the seven task-model predictions.
- **Fit-quality gate (same numbers as above):** ensemble inner r **>= 0.40** and ensemble OOF r **>= 0.40** at both scales, and ensemble OOF stack r **>= 0.40**. Ensemble inner r is Pearson r across the 960 subjects between `y` and the mean across the 7 task models of their inner 4-fold subject-unique CV predictions (covariate add-back included; alpha tuned within each task model). Ensemble OOF r uses 5-fold x 5-repeat subject-unique folds (seed 20270125), mean across 5 repeats and 7 task models; NNLS stack weights are fitted on HCP OOF only. If the ensemble fit fails this gate, stop and do not run the transfer.
- **Frozen transfer (only if the gate passes):** for each scale and each of the 7 HCP task models, predict every PIOP1 task vector (emomatching, workingmemory) after exact-label slicing and within-subject row-z. Scale score = mean over 7 HCP task models x 2 PIOP1 tasks; per-task score = mean over the 7 HCP task models for that PIOP1 task; stack applies the frozen HCP-OOF NNLS weights. Covariates at transfer: saved PIOP1 age and sex (missing age/sex set to HCP training-mean profile); task motion set to each HCP model's training mean motion (standardized z=0), because PIOP1 mean FD is not on the HCP Movement_RelativeRMS scale. No PIOP1-fitted mean, SD, alpha, calibration or weights. Bootstrap/permutation seeds (20270126/20270127) and verdict rules are unchanged. The failed pooled fit numbers are reported beside the final ensemble fit.
