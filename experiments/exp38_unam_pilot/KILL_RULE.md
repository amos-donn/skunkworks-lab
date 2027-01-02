# Experiment 38 kill rule — small feasibility pilot on UNAM TLE ds004469 (Sternberg task fMRI + WAIS-IV Global IQ)

Date written: 2027-01-02, before any exp38 image download, before any motion correction, before any atlas registration, before any condition-level beta computation, before any split-half or positive-control or motion-control computation, and before any IQ fit.

## Label, scope and fixed record

- **Label:** small feasibility pilot; **not a record attempt**. No IQ record claim is allowed from this pilot, even if a correlation is high.
- **Record line:** unchanged at **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack). **Bar:** unchanged at **r = 0.68** across any scan type.
- **Scope:** pull OpenNeuro ds004469 (Temporal Lobe Epilepsy - UNAM; CC0; about 7.17 GB listed) and use its Sternberg task fMRI and WAIS-IV Global IQ (`IQ` column) only. Do not start any download over 100 GB and do not spend time on access paperwork.
- **What must not happen:** no IQ fit is run before the reliability/positive/motion gates; no threshold is relaxed; patients are never silently pooled into a headline number; no record claim.

## Data and fixed eligibility (decided before extraction)

- **Release:** OpenNeuro ds004469, DOI 10.18112/openneuro.ds004469.v1.2.0, CC0. Pull the full public release to a cache outside git (`~/hcp_cache/exp38/ds004469`); raw data stay outside git.
- **Eligible subjects (fixed from public phenotype only):** participant `IQ` non-missing (this is WAIS-IV Global IQ per `participants.json`), `task_fmri_vw == 1`, `task.fmri_cognition == 1`, and Sternberg task BOLD plus events present. This gives **49 subjects: 23 Healthy controls and 26 Patients** (26 with temporal lobe epilepsy). One additional patient (`sub-27960`, Patient) has IQ and task files but is flagged `task_fmri_vw=0` and `task.fmri_cognition=0`; that participant is **excluded** because the public release does not flag the task scan for use. No subject is added or removed on the basis of task outcomes.
- **Task:** one Sternberg working-memory run per subject. Every one of the 63 public events files has exactly three conditions, each with 12 trials: `Coding`, `Retention`, `Test`. TR = 2.0 s (190 volumes in the checked subjects). Condition counts are 3; all have ≥3 trials.
- **IQ target (used only after gates pass):** `IQ` = WAIS-IV Global IQ (full-scale IQ). Healthy subset n = 23; patient (mixed clinical TLE) subset n = 26. Group comes from the `Group` column (`Healthy` vs `Patient`).

## Extraction pipeline (fixed before any run)

Because ds004469 is raw BIDS with no fMRIPrep derivatives, use a simple, explicit raw-volume pipeline:

1. **Motion correction and motion measure:** for each subject, rigid-register each BOLD volume to the first volume with SimpleITK (Euler 3D, 6 DOF; correlation metric; gradient-descent optimizer; three resolution levels), then compute the 6 motion parameters per volume. Mean framewise displacement (FD) = mean over volumes 2..T of the Power definition: sum of absolute frame-to-frame translations (mm) + 50 × sum of absolute frame-to-frame rotations (radians). This mean FD is the subject motion value. The 6 motion parameters and their first differences are nuisance regressors.
2. **Atlas registration:** coregister the mean BOLD image rigidly (6 DOF) to the subject T1w, and register T1w affinely (12 DOF) to the cached MNI152 NLIN6 asymmetric 2 mm T1w template (`mni152nlin6asym_res02_T1w.nii.gz`) with the cached MNI brain mask. Compose the transforms and resample the CBIG Schaefer-2018 7-network MNI152 2 mm label atlases with nearest-neighbour interpolation onto the BOLD grid. Use **Schaefer-200** (200 parcels) and **Schaefer-1000** (the same **998 common labels**, CBIG labels 1..1000 excluding 533 and 903, as exp32/exp36/exp37). Parcel time series = mean over all voxels carrying each label; no smoothing outside the resampling implied by registration. Report atlas/registration quality plainly; no outcome-based subject exclusion.
3. **Condition-level GLM:** at each atlas, fit an OLS GLM per parcel on the motion-corrected parcel time series with:
   - HRF-convolved condition regressors for `Coding`, `Retention`, `Test` (canonical double-gamma HRF as in exp31, boxcar per trial, conditions with ≥3 trials), and
   - nuisance: 6 rigid motion parameters, their first differences, and constant + linear + quadratic trend.
   Save the 3 condition betas per subject × parcel at each atlas outside git. If a subject fails extraction, report it; do not substitute or silently drop.
4. **Full task feature:** mean beta across all three conditions (`Coding`, `Retention`, `Test`) versus implicit baseline. Row-z each full feature across parcels within subject for all classification/motion controls and for the IQ fit.

**Preprocessing differences to report plainly:** ds004469 is native-space raw EPI/T1w, not fMRIPrep surface data. Movement, registration, and parcellation are done here in volume space with SimpleITK and MNI152 2 mm Schaefer atlases; there is one 190-volume run per subject, TR 2 s, and 3 conditions (Coding/Retention/Test) with 12 trials each. This differs from PIOP1 fMRIPrep fsaverage5 and from HCP group MSMAll data; the atlas parcel labels and counts are matched at 200 and 998.

## Control 1 — true split-half across independent conditions

Within each subject, sort the three modeled condition names alphabetically (ASCII): `Coding`, `Retention`, `Test`. Assign alternating conditions to halves exactly as exp37: **half A = positions 0 and 2 (`Coding` + `Test` mean beta); half B = position 1 (`Retention` beta)**. Both halves are task > implicit baseline. For each subject and atlas, compute Pearson r across parcels between half A and half B maps. Average across subjects with Fisher z, back-transform, and report the mean r. Bootstrap 95% CI: 1,000 subject resamples, seed 20270126. If a subject lacks a usable half, exclude that subject from reliability and report the n.

**Pass rule (same as exp36/exp37, both Schaefer-200 and Schaefer-1000):** pooled mean split-half r **≥ 0.50**, bootstrap 95% CI lower bound **> 0.30**, and the task mean split-half r **≥ 0.30**. No threshold is relaxed.

## Control 2 — positive control: condition decoding (task-or-condition positive control)

Because ds004469 has one task, the positive control is **condition identity decoding**: classify `Coding` vs `Retention` vs `Test` from the row-z condition-level beta maps (one row per subject × condition, 3 rows per subject). Use the same nearest-centroid classifier (minimum Euclidean distance to training-fold condition mean map) and the same outer folds as exp37: 5-fold × 5-repeat subject-unique grouped folds, seed 20270125; subjects stay together across folds; distances averaged over repeats. Chance = 1/3 = 0.3333. Report overall accuracy, balanced accuracy (mean per-condition recall), and per-condition recall.

**Pass rule (same thresholds as exp37, both atlases):** overall accuracy **≥ 0.50** and balanced accuracy **≥ 0.40**.

## Control 3 — motion / nuisance control

Identical logic to exp37, applied to the single Sternberg task at each atlas:

1. **Motion predictability:** z-score mean FD across subjects. Predict each subject's FD z-score from the row-z full task feature with ridge at fixed alpha **1000.0** with intercept, using 5-fold × 5-repeat subject-unique grouped folds (seed 20270125). Report OOF r and mean absolute r. **Pass rule:** mean absolute motion-predictability r **< 0.50**.
2. **Motion-adjusted condition classifier:** within each outer training fold, residualise every feature column on global intercept + the row's z-scored mean FD using training-fold OLS (pooled rows, condition mean maps preserved), apply the same coefficients to the held-out fold, and rerun the Control 2 nearest-centroid condition classifier with the same folds and repeats. **Pass rule:** overall accuracy **≥ 0.50** and balanced accuracy **≥ 0.40**.

**Nuisance pass requires both parts to pass at both atlases.**

## Gate rule — no IQ fit unless all gates pass

All three controls are run first at both atlases, without using IQ in any control.

- **GATE_FAIL / STOP:** if split-half OR the positive control fails at either Schaefer-200 or Schaefer-1000, report the gate failure with the exact numbers and **stop there**. Do not fit IQ; do not run any IQ correlation.
- **NUISANCE_TIE / STOP:** if split-half and positive control pass at both atlases but the motion/nuisance control fails at either atlas, report the nuisance failure with exact numbers and stop before any IQ fit; fix the nuisance/preprocessing issue first.
- **GATES_PASS / IQ FIT:** only if split-half, positive control, and motion/nuisance control all pass at both Schaefer-200 and Schaefer-1000, fit the frozen recipe against WAIS-IV Global IQ on the eligible subjects (49 expected), and report healthy and patient subsets separately.

## Frozen IQ recipe (run only if gates pass)

The **frozen lab ridge recipe** is the within-cohort recipe of exp11/exp31/exp32/exp34/exp35/exp36, fixed here before any fit:

- **Feature:** row-z full Sternberg task feature (mean beta across Coding, Retention, Test) across parcels; one feature vector per subject per atlas.
- **Scales:** **Schaefer-1000 primary** (998 common labels), **Schaefer-200 secondary**.
- **Subsets:** analyze the **healthy-control subset (n = 23 expected)** separately from the **patient TLE subset (n = 26 expected)**. **Headline = healthy-control subset at Schaefer-1000.** Report the patient subset separately at both atlases. A pooled all-49 result may be shown only as an explicitly labelled **mixed sensitivity analysis**, never as the headline and never without saying patients are included.
- **Covariates:** age, sex (M = 1, F = 0), and mean FD. Missing covariates, if any, are imputed with the training-fold median.
- **Model:** within each subset separately, process each outer training fold as follows: residualise features and target on covariates, standardize features on the training fold, tune ridge alpha on `[0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]` by inner 4-fold subject-unique CV, fit ridge, and add covariates back for prediction. No cohort-level scaling outside training folds, no target leakage.
- **Outer CV:** 5-fold × 5-repeat subject-unique grouped folds, seed 20270125. Per-subject OOF prediction = mean over the 5 repeats.
- **Evaluation:** Pearson r between OOF prediction and WAIS-IV Global IQ; bootstrap 95% CI with 1,000 subject resamples, seed 20270126; permutation two-sided p with 1,000 label permutations, seed 20270127 (same predictions). Report n, r, CI, p, alpha choices and per-repeat r.
- Because n is small (23 healthy, 26 patients), every IQ fit is a **pilot** estimate, not a stable model, and never an IQ record.

## Label rule (fixed in advance)

- `GATE_FAIL` / **gate failure**: split-half or positive-control failure at either atlas. Stop; no IQ fit.
- `NUISANCE_TIE` / **nuisance flag**: core controls pass but motion/nuisance fails at either atlas. Stop; no IQ fit.
- `PILOT_FIT_RAN`: all gates pass at both atlases and the frozen recipe is fit within the healthy and patient subsets. Report the healthy subset as the headline pilot result and the patient subset separately; pooled result is mixed sensitivity only. **Never label the result "record".** Record line 0.6802 and bar 0.68 stay unchanged.

## Reporting requirements

1. Data/eligibility table: 49 flagged (23 Healthy, 26 Patient); one additional patient excluded by public task-use flag; Sternberg conditions and counts; downloaded size and raw cache location outside git.
2. One control table at both Schaefer-200 and Schaefer-1000: n, split-half pooled mean r [95% CI], task mean (the only task), split-half pass; condition-decoding accuracy (balanced; chance), positive-control pass; motion mean |r|, motion-adjusted accuracy (balanced), nuisance pass; all gates pass/fail.
3. Plain statement of pipeline and preprocessing differences vs exp37 (raw native volume, own motion correction and affine atlas registration, one 190-volume run, 3 conditions, TR 2 s, no fMRIPrep derivatives).
4. If gates fail: exact failing number(s) and stop; no IQ fit. If gates pass: separate healthy (n≈23 headline) and patient (n≈26) IQ fit tables at both atlases with n, r, 95% CI, permutation p, and explicit pilot label; pooled mixed row clearly marked if shown.
5. Push kill rule before any run; push report, status and results JSON; publish site to production; keep credentials out of the repo and never log or print them.
