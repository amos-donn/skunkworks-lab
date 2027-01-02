# Experiment 35 kill rule — within-PIOP1 ceiling and target reliability diagnostic

Date written: 2027-01-02, before any exp35 model fit, before any cross-validated prediction, and before any age-corrected re-test.

## Question

How much intelligence-test signal exists **inside AOMIC-PIOP1 itself** with the lab's frozen ridge recipe, and how reliable is each target? This is a diagnostic, not a new record attempt. The record line stays **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack); the bar stays **r = 0.68** across any scan type. The target is Raven raw score, a named intelligence measure; **never an IQ record**.

The exp32/exp34 results are fixed input:

- exp32 cross-cohort transfer: unmatched HCP seven-task-model ensemble applied to PIOP1 emomatching + workingmemory, n = 205, **r = 0.1302**, bootstrap 95% CI [0.0017, 0.2642]; HCP within-cohort OOF r = 0.6026 at Schaefer-1000 (0.5699 at Schaefer-200).
- exp34 cross-cohort transfer: task-matched HCP wm → PIOP1 workingmemory, n = 205, **r = 0.1543**, 95% CI [0.0082, 0.2827]; paired gain over exp32 +0.0241 [−0.1012, +0.1458], **dead end**.

## What PIOP1 provides (target audit)

From the public OpenNeuro release ds002785 (`participants.tsv`, CC0; 216 participants, our fixed 205-subject feature cohort):

- **Only intelligence test:** `raven_score`, the sum score of the 36-item Raven's Advanced Progressive Matrices Test, Set II (range 0–36). In the 205-subject cohort: mean 24.66, SD 4.73, observed range 12–35, 25 distinct values.
- **Available covariates:** age (mean 22.17 y, SD 1.79, range 18.25–26.25), sex (87 M, 111 F, 7 missing), BMI, handedness, education category, religious status and NEO-FFI personality scales. Age and sex are missing for the same 7 subjects; 198 have both.
- **No full-scale IQ, no total IQ, and no second intelligence or cognitive-ability test** exists in ds002785. Therefore Raven raw score is the primary target; there is no full-scale or total IQ target to promote.
- **No repeated measures:** ds002785 has one session and one run per task (no `ses-` or `run-` entities in the fMRIPrep derivatives; 2–5 modeled conditions per task), and `participants.tsv` has one Raven score per participant. There are no item-level Raven responses. AOMIC-PIOP2 (ds002790) is an independent sample (collected 2017, different participants), not a retest, and must not be used as test-retest reliability.
- Consequence: **test-retest and split-half reliability are not directly estimable from the PIOP1 release** for the target or for task activation features. We will report this gap plainly, give the target distribution and age correlation, and may quote published psychometric reliability of the 36-item Raven APM only as context, never as a computed reliability from PIOP1. We will not invent a reliability coefficient.

## Within-PIOP1 experiment

Use the saved exp34 PIOP1 features for the fixed 205 exp31/exp32 subjects (all five tasks extracted with the exp31 pipeline, fMRIPrep fsaverage5 surface BOLD, Schaefer-2018 parcels, condition-mean beta task > baseline). No HCP features enter any exp35 fit. No subject or task selection based on outcomes.

Tasks: **anticipation** (n usable 200), **emomatching** (205), **faces** (199), **gstroop** (202), **workingmemory** (205); all five usable in 193 subjects.

Scales: **Schaefer-1000 primary**, **Schaefer-200 secondary**. At Schaefer-1000 use the same 998 HCP-populated label columns as exp32/exp34 (CBIG labels 1–1000 excluding 533 and 903) so the feature space is comparable with the transfer experiments; Schaefer-200 uses 200 labels. Within-subject row-z of each task vector is the only preprocessing (no cohort-level scaling outside training folds, no task weights fitted on test data).

### Model and cross-validation (the lab recipe)

For each task and scale, fit the same ridge recipe as exp11/exp31/exp32/exp34:

1. Target: Raven raw score (`raven_score`) for the primary analysis.
2. Covariates: age, sex, and that task's mean framewise displacement (PIOP1 FD); missing covariates are imputed with the **training-fold median** (the lab recipe), not HCP means. This is the within-cohort counterpart of the frozen transfer recipe.
3. Within each outer training fold: residualise features and target on covariates, standardise features, tune ridge alpha on 0.01–100000 by inner 4-fold subject-unique CV, fit ridge, add covariates back for prediction.
4. Outer CV: **5-fold × 5-repeat subject-unique grouped folds, seed 20270125** (subjects never split across folds; same seeded fold generator as exp34). The per-subject OOF prediction is the mean over the 5 repeats.
5. Evaluation: Pearson r between OOF prediction and target; bootstrap 95% CI with 1,000 subject resamples, seed 20270126; permutation two-sided p with 1,000 label permutations, seed 20270127 (same predictions). Report n for each row.

Per-task rows: one model per task (separate n per task as listed above).

Stacked row (primary ceiling): at each scale concatenate the five row-z task vectors (anticipation, emomatching, faces, gstroop, workingmemory) for subjects with all five tasks (n = 193), fit one ridge with covariates age, sex and the five task FD values, using the same residualisation, standardisation, inner 4-fold alpha tuning and outer 5-fold × 5-repeat CV (seed 20270125), and evaluate OOF r on the same target with the same bootstrap/permutation seeds. Secondary stacked summaries: (a) the mean of the five per-task OOF predictions on the same all-five subjects; (b) the same stack at Schaefer-200. Also report the Schaefer-1000 + Schaefer-200 stack only if pre-specified here: a 2-score NNLS stack is **not** pre-specified and will not be used for the primary verdict. No HCP data and no cross-cohort weights.

### Age-corrected Raven secondary analysis

Raw Raven scores confound with age. Age-corrected re-test (secondary, not the primary verdict):

- Restrict to subjects with observed age and sex (n = 198 demo-complete; per-task complete counts: anticipation 193, emomatching 198, faces 192, gstroop 195, workingmemory 198; all five 186).
- Within each outer training fold, fit OLS `raven_score ~ 1 + age + sex` on training subjects only; subtract the fitted age/sex component from training and test targets to form the residual target. Then fit the same ridge recipe on the residual target with covariates sex and task FD (age removed because it is residualised), same outer/inner CV and seeds. Report OOF r for each task and the five-task stack, with bootstrap 95% CI and permutation p.
- Also report the simple descriptive correlation of raw Raven with age and sex, and the age/sex model R² in the 198 demo-complete subjects, so the size of the age correction is visible.

## Pre-registered ceiling interpretation

Primary ceiling = **five-task stacked OOF r at Schaefer-1000** (n = 193, Raven raw target, 95% CI).

- **Input data can support transfer:** ceiling point estimate **≥ 0.40 with bootstrap 95% CI excluding zero** (the lab's own 0.40 fit-quality gate). Strong support: ceiling **≥ 0.60**, matching the HCP within-cohort OOF level of 0.6026; if the cross-cohort transfer r stays ≈ 0.13–0.15 while the within-PIOP1 ceiling is ≥ 0.60, the transfer gap is attributed mainly to cohort/preprocessing/label shift, not to a weak target or HCP-specific recipe.
- **Recipe is HCP-specific or the target is too weak:** ceiling point estimate **< 0.30 with 95% CI upper bound < 0.40** (and a fortiori if the CI includes zero). Then even inside PIOP1 the lab recipe extracts little signal; more HCP → PIOP1 task matching cannot be expected to reach the 0.68 bar.
- **Mixed:** ceiling between 0.30 and 0.40, or a CI spanning these thresholds; report both possibilities and do not claim a clean answer.
- **Target-reliability cap:** because PIOP1 has no repeated Raven administration and no item-level responses, target reliability ρ cannot be measured here. If published 36-item Raven APM reliability is quoted, the attenuation ceiling is sqrt(ρ); a ceiling close to sqrt(ρ) would mean target reliability is the cap, while a ceiling far below it means the recipe or the brain-target relationship is the block. This is context only; no direct reliability test can be run in ds002785.

## Label rule

One of four labels, applied to the primary five-task Schaefer-1000 stack:

- **record:** primary ceiling r > 0.6802 with bootstrap 95% CI lower bound > 0. Even then it is a within-cohort Raven raw-score result, **not an IQ record**; the 0.6802 record line does not change because the target is not full-scale IQ and the cohort is not HCP.
- **tie:** bootstrap 95% CI lower bound > 0 and point estimate ≥ 0.40 (ceiling reaches at least the lab fit-quality gate; if the ceiling CI overlaps the HCP within-cohort OOF 0.6026, call it a tie with HCP and name cohort/preprocessing shift as the likely transfer block).
- **replication:** bootstrap 95% CI lower bound > 0 and point estimate in [0.20, 0.40) (positive but below the lab gate; if the CI includes the exp32 transfer r 0.1302 or the ceiling is close to it, this replicates the weak external signal and points to target/recipe restriction).
- **dead end:** bootstrap 95% CI includes zero, or point estimate < 0.20. This means the within-PIOP1 ceiling is not usable and the lab recipe/target in PIOP1 is a dead end for reaching the bar; report which component (task reliability, target variance, HCP-specific preprocessing) the evidence points to.

The 0.6802 record line and 0.68 bar are unchanged. All secondary analyses (Schaefer-200, age-corrected, per-task rows, mean-prediction ensemble) are reported with that status and do not change the label.

## Reporting requirements

1. Target audit table: Raven distribution (n, mean, SD, median, IQR, range, skew, histogram), age/sex descriptives, missingness, age/sex R² and age correlation, absence of full-scale/total IQ, and explicit reliability status (not estimable; no repeated measures or item-level data; PIOP2 is independent).
2. Within-PIOP1 table for Schaefer-1000 and Schaefer-200: task, n, OOF r, bootstrap 95% CI, permutation p, alpha summary; stacked row and mean-ensemble summary; age-corrected rows.
3. One side-by-side table: exp32 (cross-cohort, unmatched), exp34 (cross-cohort, task-matched), exp35 (within-PIOP1 per-task and stack, raw and age-corrected), plus within-HCP reference rows (0.6802 record line, HCP OOF 0.6026 at 1000, 0.5699 at 200, bar 0.68). Columns: experiment, cohort/target, model/task pairing, n, r, 95% CI, label/verdict. The table must answer with numbers whether the lab model fails outside HCP because of cohort shift or because the target is too weak.
4. Plain verdict and label under the rule above; state what remains unexplained and the one next lever.
5. Push report and JSON to the lab repo, deploy the lab site to production, keep all credentials outside the repo and never print or commit them.
