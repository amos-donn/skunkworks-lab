# Experiment 36 kill rule — feature reliability and positive-control check in HCP and PIOP1

Date written: 2027-01-02, before any exp36 control run, before any split-half reliability computation, before any task classifier fit, and before any motion control fit.

## Question and decision rule

Do the PIOP1 task features pass the same reliability and positive-control checks as the HCP task features, or are the PIOP1 features unusable? The record line stays **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack); the bar stays **r = 0.68** across any scan type. This experiment uses no IQ target for its decision and makes **no record attempt**; the target remains Raven raw score in the earlier diagnostic, never an IQ record.

**Pre-registered decision rule (PIOP1):**

- **PASS / RETIRE:** if PIOP1 passes **all three** controls (split-half reliability, task-identity positive control, and motion/nuisance control), the HCP → PIOP1 mapping line is **retired** and the lab moves to a cohort with full-scale IQ and repeated task scans. The cohort hunt runs in the same turn.
- **FAIL / FIX FIRST:** if PIOP1 fails either of the two core controls (split-half reliability or task-identity positive control), the pipeline or the extracted contrasts are the fault and get fixed first; the mapping line is not retired.
- **Mixed:** if the two core controls pass but the motion/nuisance control fails, call it a tie and inspect/fix the motion or preprocessing nuisance issue before retiring the line.

## Data and identical controls

Use saved exp32 HCP features and saved exp34 PIOP1 features. No outcome or target IQ enters any exp36 control. All controls use the same 998 Schaefer-1000 parcel columns: CBIG labels 1–1000 excluding 533 and 903 (ascending present-label order). Features are row-z per subject per task. Schaefer-200 may be reported only as a secondary check and does not change the decision.

- **HCP:** 960 subjects × 7 tasks (`wm`, `relational`, `social`, `motor`, `language`, `emotion`, `gambling`), features `hcp_features.npz` `X1000` (960 × 7 × 998), motion `motion` (mean relative RMS of LR+RL per task), 2 runs per task (LR and RL) combined into one level-2 MSMAll tfMRI cope contrast map per task.
- **PIOP1:** fixed 205 exp31/exp32/exp34 subjects × 5 tasks (`anticipation`, `emomatching`, `faces`, `gstroop`, `workingmemory`; usable 200/205/199/202/205), `piop1_features_all.npz` `task1000` sliced to the same 998 columns, motion `fd` (mean framewise displacement per task), **1 run per task**. Features are fMRIPrep fsaverage5 surface BOLD parcel means from the exp31 event-condition GLM (HRF-convolved conditions with ≥3 trials, motion/trend nuisance, mean beta across 2–5 conditions, task > implicit baseline).

### Control 1 — split-half reliability of task contrasts per subject

Deterministic spatial split-half across the 998 present parcels: odd positions (0, 2, 4, …; 499 parcels) = half A, even positions (1, 3, 5, …; 499 parcels) = half B. For each subject and task, compute Pearson r between the 998-column row-z map's half A and half B (Pearson r is invariant to common row-z scaling). Average across subjects with Fisher z transform; report back-transformed mean r and per-task means. Bootstrap 95% CI: 1,000 subject resamples, seed 20270126 (resample subjects within each task, mean over tasks).

**Pass number (PIOP1, same threshold applied to HCP for comparison):** pooled mean split-half r **≥ 0.50** with bootstrap 95% CI lower bound **> 0.30**, **and every one of the five PIOP1 tasks has mean split-half r ≥ 0.30**. Any task below 0.30 fails the split-half check even if the pooled mean passes.

This is a spatial parcel split-half of one contrast map per subject, not a repeated-run test-retest (PIOP1 has one run per task; HCP level-2 maps combine two runs). State this limitation plainly.

### Control 2 — positive control: features carry the task they came from

Leave-subject-out task classification in each cohort with a nearest-centroid classifier (minimum Euclidean distance to the training-fold task mean map) on row-z features. Outer folds: 5-fold × 5-repeat subject-unique grouped folds, seed 20270125 (all task rows of a subject are together in train or test). Per-subject task prediction is averaged over the 5 repeats; report overall accuracy, balanced accuracy (mean per-task recall), and per-task recall. Chance accuracy is 1/5 = 0.200 in PIOP1 and 1/7 = 0.1429 in HCP; report chance beside accuracy.

**Pass number (PIOP1, same threshold applied to HCP for comparison):** overall task-classification accuracy **≥ 0.50** and balanced accuracy **≥ 0.40**.

### Control 3 — motion / nuisance predictability control

Two pre-registered parts, both run identically in HCP and PIOP1:

1. **Motion predictability:** within each task, z-score motion across subjects (HCP relative RMS; PIOP1 FD; scale differs, so within-task z-scoring makes the control comparable). Predict each subject's task motion z-score from that task's row-z feature map with ridge regression at fixed alpha **1000.0** (no other covariates), using 5-fold × 5-repeat subject-unique grouped outer folds (seed 20270125). Report per-task OOF r, pooled mean Fisher-z back-transformed r, and the absolute magnitude. **Pass number:** pooled mean absolute motion-predictability r **< 0.50**.
2. **Motion-adjusted task classifier:** within each outer training fold, residualise every feature column on motion using training-fold OLS (intercept + that task's motion) and apply the same coefficients to the held-out fold; then rerun the Control 2 nearest-centroid classifier with the same folds and repeats. **Pass number:** overall accuracy **≥ 0.50** and balanced accuracy **≥ 0.40**.

**Nuisance control passes only if both parts pass.** If motion predictability is ≥ 0.50 or the motion-adjusted classifier drops below 0.50/0.40, the nuisance control fails and the result is reported as a motion/nuisance flag even if the core controls pass.

## What counts as passing, summary

| Control | PIOP1 pass rule | HCP comparison rule |
|---|---|---|
| Split-half reliability | pooled mean r ≥ 0.50; 95% CI lower > 0.30; all 5 tasks mean r ≥ 0.30 | same thresholds |
| Positive control (task classification) | accuracy ≥ 0.50; balanced accuracy ≥ 0.40 (chance 0.20) | accuracy ≥ 0.50; balanced accuracy ≥ 0.40 (chance 0.143) |
| Motion/nuisance control | mean absolute motion OOF r < 0.50; motion-adjusted accuracy ≥ 0.50 and balanced ≥ 0.40 | same thresholds |

All thresholds are fixed before any computation. No threshold will be changed after seeing results. HCP results are reported only as the fair comparison; the decision is made on PIOP1. If HCP itself fails a control, flag that the control may be invalid or the pipeline is poor in both cohorts; do not silently relax the threshold.

## Label rule

One of four labels, fixed in advance:

- **replication:** PIOP1 passes split-half, positive control and motion/nuisance control → decision **RETIRE**; the controls replicate in PIOP1. Perform the cohort hunt.
- **tie:** PIOP1 passes split-half and positive control but fails the motion/nuisance control (mixed) → fix/inspect the nuisance issue first; do not treat the line as retired yet.
- **dead end:** PIOP1 fails split-half OR fails the positive control → decision **FAIL/FIX FIRST**; the extracted PIOP1 contrasts or pipeline are faulty, so fix the pipeline first and do not retire the mapping line on these features.
- **record:** never assigned. No IQ target is predicted and no record is attempted; the 0.6802 record line is unchanged.

## Preprocessing and event differences to report plainly

The report must state whether the PIOP1 contrasts are built the same way as the HCP ones, and flag every difference that could lower reliability:

- HCP: HCP-YA level-2 MSMAll tfMRI cope maps, one contrast per task, 2 runs per task combined, group surface alignment/smoothing, motion is mean relative RMS of LR+RL runs.
- PIOP1: fMRIPrep fsaverage5 surface BOLD, single subject space, exp31 GLM with HRF-convolved event conditions (2–5 conditions per task with ≥3 trials), motion/trend nuisance, condition-mean beta task > implicit baseline, 1 run per task, no level-2 MSMAll group smoothing, motion is mean FD. Event types, condition counts, run counts, acquisition (seq vs mb3), preprocessing, and contrast construction differ; these are flagged as possible causes of low reliability or classification.

## Cohort hunt (only if decision is RETIRE)

If the decision is RETIRE, in the same turn find open datasets with **full-scale or total IQ plus task fMRI or repeated scans**, check license, subject count and download size, and list the top three with exact reasons each is usable or blocked. Do not download any large dataset. Prefer CC0/CC-BY open access, full-scale/total IQ (not Raven raw score), n ≥ 200, task fMRI or repeated scans with task runs, and feasible download size. Report license, n, modality, target type, size, and usable/blocked reason for each of the top three.

## Reporting requirements

1. One table with both cohorts: cohort, n, tasks, runs per task, split-half reliability (mean, 95% CI, task range), positive-control accuracy (chance; balanced accuracy), motion predictability (mean absolute r), motion-adjusted accuracy, pass/fail per control.
2. Plain statement of whether PIOP1 contrasts are built like HCP contrasts and the preprocessing/event differences.
3. Verdict on the decision rule with numbers, label under the rule above, and record/bar unchanged.
4. If RETIRE, the cohort-hunt top three table.
5. Push report, JSON and kill rule; deploy site to production; keep credentials out of the repo and never log them.
