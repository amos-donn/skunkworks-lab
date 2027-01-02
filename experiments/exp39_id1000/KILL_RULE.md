# Experiment 39 kill rule — AOMIC-ID1000 ds003097 passive movie pilot (IST total intelligence)

Date written: 2027-01-02, before any exp39 dataset-file download, before any parcel extraction, before any half-run beta computation, before any split-half or positive-control or motion-control computation, and before any intelligence fit.

## Label, target name, scope and fixed record

- **Label:** feasibility pilot on the passive movie cohort; this pre-registration can assign **pilot**, **replication** or **record** only through the fixed numeric rule at the end of this file. Outcome-based relabelling is forbidden.
- **Target name:** `IST_intelligence_total` = IST total intelligence from `participants.tsv` (a named intelligence total, not WAIS full-scale IQ). It is always named by its target name in the report and never called full-scale IQ.
- **Record line before this experiment:** **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack). **Bar:** **r = 0.68** across any scan type.
- **Scope:** AOMIC-ID1000, OpenNeuro ds003097 v1.2.1, CC0, 928 participants (926 with `IST_intelligence_total` per the exp37 cohort hunt). Do not pull the full release (OpenNeuro lists 90.71 GB; the S3 release also has large derivatives). Take only the smallest file set that yields usable movie-run features in the same parcel space as exp37 PIOP1.
- **What must not happen:** no intelligence fit before all three gates pass at both atlases; no threshold is relaxed; no raw images, subject rows or subject identifiers are committed; no credentials in the repo or chat.

## Data and fixed eligibility (decided before any dataset-file download)

- **Release:** OpenNeuro ds003097 v1.2.1 (AOMIC-ID1000; CC0), single 3T Philips site. Public S3 metadata checked without downloading dataset files: 928 participant rows, 881 participants with `task-moviewatching` raw BOLD and complete fMRIPrep movie derivatives (`space-fsaverage5_hemi-L.func.gii`, `space-fsaverage5_hemi-R.func.gii`, `desc-confounds_regressors.tsv`). The 881 raw movie files have a full raw-movie set; the 47 participants without movie fMRI cannot enter a movie-feature analysis.
- **Eligible subjects (fixed from public files and phenotype, no outcome selection):** participants with (a) non-missing numeric `IST_intelligence_total`, (b) both movie surface files and movie confounds present, and (c) valid extraction (T >= 2 volumes, finite values, same T in L, R and confounds). Expected n up to **881**; report the exact n and all exclusions.
- **Movie run:** one passive continuous movie run per participant (`task-moviewatching`), TR = 2.2 s from `task-moviewatching_bold.json`; the paper describes a 638 s Koyaanisqatsi compilation of 22 natural scenes with music. The public root `task-moviewatching_events.tsv` has only two rows: `onset_movie` (onset 0.0, duration 638) and `end_movie` (onset 638.0, duration 1). It has **no scene or task-condition labels**. There are no repeats and no rest run.
- **Files actually taken (smallest sufficient set):** `participants.tsv`; root `task-moviewatching_bold.json` for records; and for each eligible subject only:
  - `derivatives/fmriprep/sub-XXXX/func/sub-XXXX_task-moviewatching_space-fsaverage5_hemi-L.func.gii`
  - `derivatives/fmriprep/sub-XXXX/func/sub-XXXX_task-moviewatching_space-fsaverage5_hemi-R.func.gii`
  - `derivatives/fmriprep/sub-XXXX/func/sub-XXXX_task-moviewatching_desc-confounds_regressors.tsv`
  No raw BOLD, no T1w, no MNI volume, no FreeSurfer anatomy, no DWI, no stimuli video, no full fMRIPrep tree. Public S3 metadata shows 881 complete sets of these movie surface files and confounds (mean 26.3 MB per subject, about 23 GB total network). Each subject is streamed into a temporary folder and raw files are deleted after the per-subject feature part is saved outside git; disk use stays bounded. This is the smallest set that yields movie-run features on the fsaverage5 surface Schaefer parcels used in exp37 PIOP1.

## Same parcel space as exp37 PIOP1 (fixed)

- Use the cached fsaverage5 Schaefer-2018 7-network surface annotations from exp28/exp31 (`lh/rh.Schaefer2018_{200,1000}Parcels_7Networks_order.annot`) exactly as in exp31/exp37: parcel time series = mean over all vertices carrying each label in left then right hemisphere.
- **Schaefer-200:** 200 parcels (100 left, 100 right).
- **Schaefer-1000:** the same **998 common labels** as exp32/exp36/exp37: CBIG labels 1-1000 excluding 533 and 903, in ascending column order. If a label has zero vertices on fsaverage5, it is absent by geometry only; row-z features are computed over parcels present and absent parcels are set to 0 after row-z (same geometry-only rule as exp38). Report present counts; no outcome-based subject exclusion.
- No spatial smoothing beyond what fMRIPrep v1.4.1 surface output already contains; no surface resampling beyond the release's fsaverage5 output; no additional group alignment.

## Passive movie pipeline and half-run "betas" (fixed before any extraction)

fMRIPrep v1.4.1 outputs are already motion-corrected, slice-time corrected and sampled to fsaverage5. No raw-space motion correction or anatomical registration is run here. For each subject and atlas:

1. Load left and right surface GIFTI arrays, concatenate vertices (left then right), and compute parcel-mean time series `Y` of shape `T x P`. Require finite `Y` and the same `T` in L, R and confounds; otherwise exclude and report.
2. Build nuisance `N` from the fMRIPrep confounds TSV: 6 rigid motion parameters (`trans_x`, `trans_y`, `trans_z`, `rot_x`, `rot_y`, `rot_z`), their first differences (first row zero), and constant + linear + quadratic trend over volume index, exactly as exp31/exp37 `_mot`. Missing/non-finite confound entries are treated as 0 as in exp31/exp37. Mean FD = mean of the fMRIPrep `framewise_displacement` column across all rows with non-finite entries treated as 0 (same convention as exp31/exp37).
3. Define temporal halves from volume index, not from scene labels: first half = volumes `0 .. floor(T/2)-1` (`h1 = 1` there, 0 otherwise); second half = volumes `floor(T/2) .. T-1` (`h2 = 1` there, 0 otherwise). For the expected T = 290 this is 145 vs 145 volumes.
4. Fit per-parcel OLS with design matrix `D = [h1, h2, 6 motion, 6 motion first differences, centered linear trend, centered quadratic trend]` (no separate constant; `h1 + h2` spans the constant and half step). The two coefficients for `h1` and `h2` are the **half-run beta maps** `half_A` (first half) and `half_B` (second half), each a P-vector per subject per atlas. The **full movie feature** is `full = 0.5 * (half_A + half_B)`. Row-z each half/full map across parcels within subject for controls and the intelligence fit; Pearson split-half r is invariant to common row-z scaling and is computed from the raw half maps.
5. These are not event-condition betas: the passive movie has no task conditions or scene labels. The half-run betas are mean-level movie responses per time half adjusted for shared motion and quadratic drift. Report this difference from exp37/exp38 plainly.

## Control 1 — true split-half from first and second halves of the movie run

For each subject and atlas, compute Pearson r across present parcels between `half_A` and `half_B` (first-half vs second-half map). Clip r to +/-0.999999, Fisher-z transform, average across subjects, and back-transform. Bootstrap 95% CI: 1,000 subject resamples, seed 20270126, percentile 2.5/97.5. The only task is `moviewatching`, so its mean r equals the pooled mean.

**Pass rule (same as exp36/exp37/exp38, both Schaefer-200 and Schaefer-1000):** pooled mean split-half r **>= 0.50**, bootstrap 95% CI lower bound **> 0.30**, and the single-task mean r **>= 0.30**. No threshold is relaxed.

## Control 2 — passive-paradigm positive control: movie-locked intersubject correlation (ISC)

**Why this control:** ds003097 has one continuous passive movie and no task conditions or scene labels, so task/condition decoding is not possible and no task-decoding claim is made. Intersubject correlation is the standard positive control for naturalistic paradigms: it tests whether the movie evokes a shared, time-locked BOLD signal across independent people in the same parcel space. If the extraction pipeline works, parcel time series must be more correlated across subjects at the same movie time than expected from unrelated signal. This is a positive control for shared stimulus-locked signal, not a decoding result and not a task-decoding claim.

**Fixed computation:** For each subject, atlas and parcel, residualise the parcel time series on the nuisance matrix `N` (6 motion, their first differences, constant, linear, quadratic trend), standardise each subject x parcel residual series to zero mean and unit variance over time, and discard a series if its SD is < 1e-12. Compute leave-one-subject-out ISC: for subject i and parcel p, Pearson r between subject i's standardised time series and the mean of the other included subjects' standardised time series at the same movie time; Fisher-z transform each r_i,p. Overall mean ISC = tanh(mean over all included subject x parcel Fisher z values). Bootstrap 95% CI: 1,000 subject resamples of the subject-mean Fisher z (all parcels kept), seed 20270126.

**Pass rule (fixed before run, both atlases):** mean leave-one-out ISC r **>= 0.10** and bootstrap 95% CI lower bound **> 0.05**. This is a new threshold because exp36-exp38 used classification accuracy; it is a small-to-moderate shared-signal bar for passive movie data, fixed in advance and not tuned. No classification or task-decoding threshold is claimed or applied.

## Control 3 — motion / nuisance control (same logic as exp37/exp38)

Two parts at both atlases:

1. **Motion predictability:** z-score mean FD across included subjects. Predict each subject's mean FD z-score from the row-z full movie feature with ridge at fixed alpha **1000.0** with intercept, using 5-fold x 5-repeat subject-unique grouped folds (seed 20270125), per-subject OOF prediction averaged over repeats. Report OOF r and mean absolute r. **Pass rule:** mean absolute motion-predictability r **< 0.50**.
2. **Motion-adjusted ISC:** at each atlas, residualise the nuisance-residual parcel time series on global intercept + within-sample z-scored mean FD across subjects at each parcel and time point (OLS across subjects); recompute leave-one-subject-out ISC with the same definition, bootstrap and seed. **Pass rule:** motion-adjusted ISC mean r **>= 0.10** and bootstrap 95% CI lower bound **> 0.05**.

**Nuisance control passes only if both parts pass at both atlases.** No other motion-adjusted classifier is run because there is no task classifier and no task-decoding claim.

## Gate rule — no intelligence fit unless all gates pass

All three controls run first at both atlases without using `IST_intelligence_total` in any control.

- **GATE_FAIL / STOP / dead end:** if split-half OR the ISC positive control fails at either Schaefer-200 or Schaefer-1000, report the exact gate numbers and stop there. Do not fit intelligence; do not compute any brain-target correlation.
- **NUISANCE_TIE / STOP:** if split-half and positive control pass at both atlases but the motion/nuisance control fails at either atlas, report the nuisance numbers and stop before any intelligence fit.
- **GATES_PASS / IQ FIT:** only if split-half, ISC positive control and motion/nuisance control all pass at both atlases, fit the frozen recipe against `IST_intelligence_total` and report both atlases.

## Frozen IQ recipe (run only if gates pass)

Use the frozen within-cohort ridge recipe of exp11/exp31/exp32/exp34-exp38, exactly as implemented in exp38's conditional fit:

- **Target:** `IST_intelligence_total` from `participants.tsv` (IST total intelligence; named by its own name). Target mean/SD/range and missingness reported; no target enters any control.
- **Feature:** row-z full movie feature `0.5 * (half_A + half_B)` across present parcels within subject, one P-vector per subject per atlas. No other brain features, no task weights, no multi-scale stack.
- **Scales:** **Schaefer-1000 primary** (998 common labels), **Schaefer-200 secondary**.
- **Covariates:** age, sex (male = 1, female = 0; other/missing = NaN), and mean FD. Missing covariates are imputed with the training-fold median inside each outer training fold only.
- **Model:** within each outer training fold, residualise features and target on covariates, standardise features on the training fold, tune ridge alpha on `[0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]` by inner 4-fold subject-unique CV, fit ridge, and add covariates back for prediction. No cohort-level scaling outside training folds; no target leakage.
- **Outer CV:** 5-fold x 5-repeat subject-unique grouped folds, seed 20270125. Per-subject OOF prediction = mean over the 5 repeats. Use the exact `fit_ridge_primal`/`predict_ridge` implementation from exp32/exp38.
- **Evaluation:** Pearson r between OOF prediction and `IST_intelligence_total`; bootstrap 95% CI with 1,000 subject resamples, seed 20270126; permutation two-sided p with 1,000 label permutations, seed 20270127 (same predictions). Report n, r, CI, p, alpha choices, per-repeat r, target summary, and both scales.

## Pre-registered label rule (numeric; never by feel)

- **dead end:** gate failure (split-half or positive control fails at either atlas) or nuisance failure -> stop; no intelligence fit. This is the label for a stopped experiment.
- If all gates pass and the frozen fit runs, apply this order to the **primary Schaefer-1000 OOF r** against the fixed 0.6802 record and 0.68 bar:
  1. **record:** primary OOF r **> 0.6802** AND bootstrap 95% CI lower bound **> 0.68**. Then and only then does the record line update to the exp39 OOF r (named target: IST total intelligence).
  2. **replication:** primary OOF r **>= 0.68** but the record rule is not met. The 0.68 bar is reached; 0.6802 remains the record unless the record rule was met.
  3. **pilot:** primary OOF r **< 0.68**. Report it as a pilot estimate below the bar; record stays 0.6802 and bar stays 0.68.
- The secondary Schaefer-200 result never changes the label. Always report the target name with the label; never call IST total intelligence full-scale IQ.

## Reporting requirements

1. Data/eligibility table: 928 participants, 926 with IST total, 881 with complete fMRIPrep movie surface files; final extracted n, missing/invalid exclusions, files taken and bytes/why; events file contents (only onset_movie/end_movie; no scenes), one passive movie run, TR 2.2 s, expected T = 290, halves by volume index.
2. One gate table at Schaefer-200 and Schaefer-1000: n, split-half pooled mean r [95% CI], single-task mean r, pass; ISC positive-control mean r [95% CI], pass and why chosen; motion predictability mean |r|, motion-adjusted ISC mean r [95% CI], nuisance pass; all gates.
3. Plain statement of passive-paradigm differences from exp37/exp38: no task conditions, no condition decoding, no repeats, fMRIPrep fsaverage5 surface output (no raw-space registration), half-run beta design with two temporal halves and no scene labels.
4. If gates fail: exact failing number(s), stop, label dead end, no IQ fit. If gates pass: n, target summary, both scales' OOF r [95% CI], permutation p, alpha summary, per-repeat r, direct comparison with 0.6802 and 0.68, and the label from the numeric rule above.
5. Push this kill rule before any dataset-file download; push report, status and results JSON; publish the site to production and verify HTTP/markers/JSON; keep credentials out of repo and chat.
