# Experiment 34 kill rule — task-matched frozen HCP → PIOP1 transfer (ds002785, Raven raw score)

Date written: 2027-01-02, before any exp34 HCP cross-task fit, before any PIOP1 transfer test, and before extraction of new PIOP1 tasks.

## Claim label, record and reference

- **Label:** external transfer test on Raven's Standard Progressive Matrices raw score (`raven_score`), a named intelligence measure. **Never an IQ record.**
- **Record line:** unchanged at **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack). **Bar:** **r = 0.68** across any scan type.
- **Exp32 reference (fixed, already logged):** primary unmatched 7-task-model ensemble at Schaefer-1000 applied to PIOP1 emomatching + workingmemory (n = 205): **r = 0.1302, bootstrap 95% CI [0.0017, 0.2642]**, permutation two-sided p = 0.0430. Workingmemory alone r = 0.1905 [0.0401, 0.3220]; emomatching alone r = 0.0334 [−0.0996, 0.1765]. HCP OOF r = 0.6026 at Schaefer-1000.

## Hypothesis and bar

**Hypothesis:** a task-matched frozen mapping from HCP to PIOP1 gives a higher transfer r than the exp32 unmatched ensemble, at the same n = 205 and the same Raven raw-score label.

**Primary test:** the HCP-selected task-matched model for PIOP1 workingmemory at Schaefer-1000 (see selection rule below) applied frozen to PIOP1 workingmemory, compared with the exp32 primary prediction (unmatched 7-model × 2-task ensemble at Schaefer-1000) on the same 205 subjects.

**Bar:** a **paired bootstrap gain** over the exp32 primary whose 95% interval excludes zero:

- Point gain: Δr = r(matched primary, Raven) − r(exp32 primary, Raven), same 205 subjects.
- Paired bootstrap: 1,000 resamples of the 205 subject indices (seed **20270128**), recompute both correlations on each resample, use the 2.5–97.5 percentile interval of Δr. The bar is met only if **point Δr > 0 and the 95% CI of Δr excludes zero**.
- Matched primary r also gets the same single-model bootstrap (1,000 subject resamples, seed 20270126) and label-permutation null (1,000 permutations, seed 20270127) as exp32.
- **Dead end:** paired gain 95% CI includes zero (or point Δr ≤ 0). A matched mapping that is not better than the exp32 ensemble is a dead end for the task-match hypothesis, even if its own r is positive. If the primary matched r bootstrap CI includes zero, also call it a dead end. If the gain bar is met but matched r is below 0.68, the label is a tie or replication; above 0.68 with a CI above zero, "above the bar" (still not an IQ record because the target is Raven raw score). The 0.6802 record line never changes.

## HCP-only cross-task validation matrix (built before looking at PIOP1 outcomes)

Use the saved exp32 HCP features only: 960 HCP Young Adult subjects, 7 task contrasts (wm, relational, social, motor, language, emotion, gambling), CBIG Schaefer-2018 fslr32k exact labels (Schaefer-200 = 200 features; Schaefer-1000 = 998 populated labels, CBIG labels 533 and 903 empty), row-z features, target `CogTotalComp_AgeAdj`, covariates age, sex and task motion (mean relative RMS of LR+RL). No PIOP1 data enter this matrix.

For every ordered pair of HCP tasks (A, B):

1. Train the same ridge model as exp32 on task A features (960 training subjects in each outer fold), covariates age, sex, motion of task A, same ridge recipe (training-fold covariate residualisation of features and target, standardisation, inner 4-fold subject-unique alpha tuning on 0.01–100000, covariate add-back).
2. Apply that model to held-out subjects' **task B** features inside HCP, with covariates age, sex and motion of **task B** (HCP relative-RMS scale; no PIOP1 data).
3. Outer evaluation uses grouped subject-unique folds: 5-fold × 5-repeat (seed 20270125). Each cell R[A, B] is Pearson r over the 960 subjects between `CogTotalComp_AgeAdj` and the mean OOF prediction across 5 repeats.

This gives a 7 × 7 matrix at each scale (Schaefer-200 and Schaefer-1000). The matrix is computed before any PIOP1 transfer evaluation.

## Selection rule for pairings (HCP-only, no PIOP1 outcomes)

Pre-specified semantic proxy map from PIOP1 task to HCP reference task B, based only on public task descriptions (no Raven outcome): **workingmemory → wm** (working-memory task), **emomatching → emotion** (matching emotional faces vs control), **faces → emotion** (face stimuli vs shapes baseline), **gstroop → wm** (cognitive-control / conflict proxy), **anticipation → emotion** (affective picture anticipation proxy). The workingmemory → wm proxy is the pre-specified primary; the other proxies are secondary/exploratory.

For each proxy B, choose the HCP training task **A\*(B) = argmax_A R[A, B]** (ties broken by the fixed task order wm, relational, social, motor, language, emotion, gambling). Keep a pairing (A\*(B), PIOP1 task) only if its HCP cross-task OOF r **R[A\*(B), B] ≥ 0.40** (same 0.40 HCP fit-quality threshold as exp32). The selected pairings form the "handful" used in the matched ensemble. Self-pair A = B is allowed if it wins the row/column maximum. If the primary workingmemory pairing's HCP cross-task OOF r is below 0.40, stop and report a failed fit; do not run transfer.

## PIOP1 tasks and extraction

- Existing saved PIOP1 features: emomatching and workingmemory for 205 subjects with Raven score (exp31/exp32 cache, reused unchanged).
- If disk and time allow, extract the other public PIOP1 tasks **anticipation, faces, gstroop** for the same 205 subjects from OpenNeuro ds002785 fMRIPrep fsaverage5 surface BOLD + confounds + raw events, using the exp31 pipeline (Schaefer-200/1000 fsaverage5 parcel time series, HRF-convolved event-condition GLM with motion/trend nuisance, contrast = mean beta over conditions with ≥3 trials, task > implicit baseline, mean FD). Record which tasks were extracted and used. No outcome-based selection of tasks or subjects.
- Primary comparison stays on the fixed n = 205 exp32 subjects; secondary tasks/ensembles report their own n (subjects with Raven and all tasks in that ensemble).

## Frozen application and statistics

- **No PIOP1 refit and no PIOP1-fitted scaling.** Apply the full-HCP frozen model A\* to each selected PIOP1 task vector after exact label slicing (Schaefer-1000 columns by 998 HCP label IDs; Schaefer-200 200 labels) and within-subject row-z only.
- Transfer covariates: saved PIOP1 age and sex; missing age/sex (7 subjects) set to HCP training-mean profile. Task motion set to the HCP model's training mean motion (standardized z = 0), because PIOP1 mean FD is not on the HCP Movement_RelativeRMS scale. No PIOP1 motion or fitted statistic enters the model.
- Primary scale: **Schaefer-1000**. Report Schaefer-200 as secondary.
- Single-pairing transfer: Pearson r vs `raven_score`; bootstrap 95% CI (1,000 subject resamples, seed 20270126); permutation two-sided p (1,000 label permutations, seed 20270127, same predictions).
- Paired gain vs exp32 primary: seed 20270128 as above, n = 205.
- **Matched ensemble:** if more than one pairing passes the 0.40 HCP gate, the matched-ensemble score is the mean of the selected matched predictions across those PIOP1 tasks, on subjects with all tasks in the ensemble. Evaluate with the same bootstrap/permutation seeds and report n.
- **Leave-one-task-out ensemble:** from the selected matched PIOP1 pairings at Schaefer-1000, drop one PIOP1 task at a time and average the remaining selected matched predictions; evaluate each LOO ensemble on subjects with Raven and all remaining tasks, with the same bootstrap/permutation seeds and report n. Also report the full matched ensemble. No PIOP1 refit or task weights.
- Multiple secondary pairings and LOO ensembles are exploratory; permutation p values are reported uncorrected with that label.

## Reporting requirements

Report a table with: pairing (HCP model task → PIOP1 task, and proxy), n, HCP cross-task OOF r for that pairing, transfer r, bootstrap 95% CI, permutation p, and paired gain over exp32 primary (point and 95% CI when n = 205; otherwise state n and descriptive gain). Include the exp32 primary reference row, record line 0.6802, and bar 0.68 in the same table. Report the full matched ensemble and leave-one-task-out ensembles. Name the result honestly as above-bar, tie/replication, or dead end (never an IQ record). Push the report and JSON, deploy the lab site to production, keep all credentials outside the repo and never in logs.
