# Experiment 37 kill rule — true split-half reliability and identical controls in HCP and PIOP1

Date written: 2027-01-02, before any exp37 extraction, before any condition-level beta computation, before any run-level map computation, before any split-half reliability computation, before any task classifier fit, and before any motion control fit.

## Question and decision rule

Exp36 passed the task-identity positive control and the motion/nuisance control in both cohorts (HCP decoding 0.950, PIOP1 0.855; PIOP1 motion predictability mean |r| 0.161, motion-adjusted accuracy 0.855), but its spatial odd/even **parcel** split-half failed in both cohorts (HCP 0.333, PIOP1 0.371). The suspect part was the parcel split-half check, not the model. Exp37 replaces it with a **true split-half across independent data**: condition-level betas split into two halves in PIOP1, and run-level maps split LR versus RL in HCP.

The record line stays **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack); the bar stays **r = 0.68** across any scan type. No IQ target enters any exp37 control and no record attempt is made; the earlier target remains Raven raw score in the diagnostic only, never an IQ record.

**Pre-registered decision rule (PIOP1, same as exp36, applied at both atlases):**

- **PASS / RETIRE:** if PIOP1 passes **all three** controls (true split-half reliability, task-identity positive control, and motion/nuisance control) at **both** Schaefer-200 and Schaefer-1000, the HCP → PIOP1 mapping line is **retired** and the lab moves to a cohort with full-scale IQ and repeated task scans. The cohort hunt runs in the same turn.
- **FAIL / FIX FIRST:** if PIOP1 fails either of the two core controls (true split-half reliability or task-identity positive control) at either atlas, the pipeline or the extracted contrasts are the fault and get fixed first; the mapping line is not retired.
- **Mixed / tie:** if the two core controls pass at both atlases but the motion/nuisance control fails at either atlas, call it a tie and inspect/fix the motion or preprocessing nuisance issue before retiring the line.

**Do not relax a threshold to get a pass.** All thresholds below are fixed before any computation. HCP is the fair comparison; the decision is made on PIOP1. If HCP itself fails a control, flag that the control may be invalid or the pipeline is poor in both cohorts; do not silently relax the threshold.

## Data: true independent halves, same subjects and atlases within each cohort

- **PIOP1:** fixed 205 exp31/exp32/exp34 subjects × 5 tasks (`anticipation`, `emomatching`, `faces`, `gstroop`, `workingmemory`); target is not used. Re-extract **condition-level betas** from public OpenNeuro ds002785 (CC0) fMRIPrep fsaverage5 surface BOLD, confounds and raw BIDS events with the exp31 pipeline: parcel time series at Schaefer-200 and Schaefer-1000 (fsaverage5 annotations, left+right parcel means); event-condition GLM with canonical HRF-convolved conditions having **≥3 trials**, plus motion/trend nuisance (6 motion parameters, their first differences, constant/linear/quadratic trend); OLS betas for every usable condition, saved per subject/task outside git. The task contrast is mean beta across modeled conditions versus implicit baseline (task > implicit baseline). Use the same fixed 205 subjects and the same missing runs as exp34 (usable rows: anticipation 200, emomatching 205, faces 199, gstroop 202, workingmemory 205; total 1,011; no imputation). Task condition counts are 2–5 (anticipation 4, emomatching 2, faces 5, gstroop 2, workingmemory 3).
- **HCP:** the HCP unrelated release with run-level task maps (Functional Fusion HCPur100 task data, CC0, Zenodo 16903949) is used because it is the only HCP release in this workspace with run-level LR/RL task maps; the 960-subject HCP-YA S3 release has only combined-run level-2 cope maps. This release contains **50 subjects** × 7 tasks (`wm`, `relational`, `social`, `motor`, `language`, `emotion`, `gambling`), 24 modeled conditions per subject, and two run halves per task: half 1 = **LR** (runs 1–7) and half 2 = **RL** (runs 8–14). Each condition has one beta map per run half. Read the already cached subject zips outside git and extract run-half-specific parcel maps at Schaefer-200 and Schaefer-1000 using the CBIG Schaefer-2018 MNI152 2mm atlases cached in `~/hcp_cache/exp31_hcp/atlases` (parcel means on the MNI 2 mm grid, same atlas files as exp31). Same 50 HCP subjects are used for both halves, all controls and both atlases. **Flag:** n = 50 is a different, smaller HCP sample than the exp36 960-subject comparison and is not the record cohort; report this limitation plainly.
- **Atlases and feature scaling:** Schaefer-2018 7-network **200** parcels and **1000** parcels; the 1000-parcel analysis uses the **998 labels common to both cohorts** (CBIG labels 1–1000 excluding 533 and 903, ascending present-label order, as in exp32/exp36), so both cohorts use the same number of columns at each scale. HCP uses MNI152 2mm volume parcellation; PIOP1 uses fsaverage5 surface parcellation. Row-z features per subject per task across parcels for all classification and motion controls.

## The new halves

### PIOP1: condition-level split-half

Within each subject and task, take all modeled conditions with ≥3 trials; sort condition names alphabetically (ASCII order). Assign alternating conditions to two halves: **half A = positions 0, 2, 4, …; half B = positions 1, 3, …**. With 2 conditions this is 1 vs 1; with 3 it is 2 vs 1; with 4 it is 2 vs 2; with 5 it is 3 vs 2. Half map A = mean beta across conditions in half A; half map B = mean beta across conditions in half B (both task > implicit baseline). Both halves always contain at least one condition. Full task feature for Controls 2–3 = mean beta across **all** usable conditions.

### HCP: run-level split-half (LR vs RL)

Within each subject and task, compute the HCP task contrast separately in each run half from that half's condition betas:

- `wm`: mean(`2BK_BODY`,`2BK_FACE`,`2BK_PLACE`,`2BK_TOOL`) − mean(`0BK_BODY`,`0BK_FACE`,`0BK_PLACE`,`0BK_TOOL`)
- `relational`: `REL` − `MATCH`
- `social`: `TOM` − `RANDOM`
- `motor`: mean(`LF`,`LH`,`RF`,`RH`,`T`) − `CUE`
- `language`: `STORY` − `MATH`
- `emotion`: `FACES` − `SHAPES`
- `gambling`: `REWARD` − `PUNISH`

Half A = LR run contrast map; half B = RL run contrast map. Full task feature for Controls 2–3 = 0.5 × (LR map + RL map), equivalent to the HCP 2-run average contrast.

## Control 1 — true split-half reliability (primary replacement)

For each subject and task and each atlas, compute Pearson r across parcels between the two independent half maps (half A vs half B; Pearson r is invariant to a common row-z scaling and centers each half map). Average across subjects with Fisher z transform, back-transform, and report per-task mean r. Bootstrap 95% CI: 1,000 subject resamples within each task, mean over tasks, seed 20270126. If a subject/task is missing a condition in either half, it is excluded from that task's reliability.

**Pass number (same bar as exp36, PIOP1; applied at both Schaefer-200 and Schaefer-1000):** pooled mean split-half r **≥ 0.50**, bootstrap 95% CI lower bound **> 0.30**, and **every one of the five PIOP1 tasks has mean split-half r ≥ 0.30**. Any task below 0.30 fails the split-half check at that atlas. HCP is held to the same numeric thresholds for comparison at both atlases.

## Control 2 — positive control: task decoding (same as exp36)

Leave-subject-out task classification in each cohort at each atlas using a nearest-centroid classifier (minimum Euclidean distance to the training-fold task mean map) on row-z full task features. Outer folds: 5-fold × 5-repeat subject-unique grouped folds, seed 20270125 (all task rows of a subject stay together in train or test). Distances are averaged over the 5 repeats; report overall accuracy, balanced accuracy (mean per-task recall), and per-task recall. Chance is 1/5 = 0.200 in PIOP1 and 1/7 = 0.142857 in HCP.

**Pass number (PIOP1, both atlases; same applied to HCP):** overall accuracy **≥ 0.50** and balanced accuracy **≥ 0.40**.

## Control 3 — motion / nuisance control (same as exp36)

Two parts, identical in both cohorts at both atlases:

1. **Motion predictability:** within each task, z-score motion across subjects. HCP motion = mean relative RMS of the LR and RL runs from the HCP-YA S3 motion files for the same 50 HCP subjects (task motion = 0.5 × (LR + RL)); PIOP1 motion = mean framewise displacement (FD) per task from saved exp34 features. Predict each subject's task motion z-score from that task's row-z full task feature by ridge at fixed alpha **1000.0** with intercept, 5-fold × 5-repeat subject-unique grouped outer folds (seed 20270125). Report per-task OOF r, pooled mean Fisher-z back-transformed r, and mean absolute r. **Pass number:** mean absolute motion-predictability r **< 0.50**.
2. **Motion-adjusted task classifier:** within each outer training fold, residualise every feature column on global intercept + the row's within-task z-scored motion using training-fold OLS (pooled rows, preserving task mean maps), apply the same coefficients to the held-out fold, and rerun the Control 2 nearest-centroid classifier with the same folds and repeats. **Pass number:** overall accuracy **≥ 0.50** and balanced accuracy **≥ 0.40**.

**Nuisance control passes only if both parts pass at both atlases.** If motion predictability is ≥ 0.50 or the motion-adjusted classifier drops below 0.50/0.40 at either atlas, the nuisance control fails and is reported as a motion/nuisance flag even if the core controls pass.

## What counts as passing, summary

| Control | PIOP1 pass rule (both Schaefer-200 and Schaefer-1000) | HCP comparison rule |
|---|---|---|
| True split-half reliability | pooled mean r ≥ 0.50; 95% CI lower > 0.30; all 5 tasks mean r ≥ 0.30 | same thresholds |
| Positive control (task classification) | accuracy ≥ 0.50; balanced accuracy ≥ 0.40 (chance 0.20) | accuracy ≥ 0.50; balanced accuracy ≥ 0.40 (chance 0.1429) |
| Motion/nuisance control | mean absolute motion OOF r < 0.50; motion-adjusted accuracy ≥ 0.50 and balanced ≥ 0.40 | same thresholds |

All thresholds are fixed before any computation. No threshold will be changed after seeing results.

## Label rule (fixed in advance; same as exp36)

- **replication:** PIOP1 passes split-half, positive control and motion/nuisance control at both atlases → decision **RETIRE**; perform the cohort hunt.
- **tie:** PIOP1 passes split-half and positive control at both atlases but fails the motion/nuisance control at either atlas → fix/inspect the nuisance issue first; do not treat the line as retired yet.
- **dead end:** PIOP1 fails split-half OR fails the positive control at either atlas → decision **FAIL/FIX FIRST**; the extracted PIOP1 contrasts or pipeline are faulty, so fix the pipeline first and do not retire the mapping line on these features.
- **record:** never assigned. No IQ target is predicted and no record is attempted; the 0.6802 record line is unchanged.

## If the decision is FAIL: required explanation

Name the failing number, name the pipeline difference most likely to cause it (candidate differences include: PIOP1 one run per task vs HCP two runs; PIOP1 fMRIPrep single-subject fsaverage5 surface vs HCP group MSMAll / volume atlas; PIOP1 event-condition GLM with 2–5 conditions and unequal half sizes vs HCP task contrasts; acquisition seq vs mb3; motion metric FD vs relative RMS; MNI volume vs surface atlas), and propose the **one repair** to test next. Keep it to one repair.

## Cohort hunt (only if decision is RETIRE)

If the decision is RETIRE, in the same turn find open datasets with **full-scale or total IQ plus task fMRI or repeated scans**, check license, subject count and download size, and list the top three with the exact reasons each is usable or blocked. Do not download any large dataset. Prefer CC0/CC-BY open access, full-scale/total IQ (not Raven raw score), n ≥ 200, task fMRI or repeated scans with task runs, and feasible download size. Report license, n, modality, target type, size, and usable/blocked reason for each of the top three.

## Preprocessing and event differences to report plainly

- HCP run-level maps: HCP unrelated release, 50 subjects, 7 tasks, two run halves (LR and RL), 24 condition beta maps per subject from FSL run-level GLMs on preprocessed HCP data (no smoothing), MNI152 2 mm volume parcellation. HCP contrasts are specific condition subtractions (2BK−0BK, REL−MATCH, TOM−RANDOM, etc.).
- PIOP1 condition-level maps: fMRIPrep fsaverage5 single-subject surface BOLD, exp31 event-condition GLM with HRF-convolved conditions (≥3 trials), 2–5 conditions per task, motion/trend nuisance, mean beta task > implicit baseline, one run per task, no level-2 group smoothing, acquisition seq or mb3, mean FD. Half maps average different numbers of conditions (1v1, 2v1, 2v2, 3v2).
- Atlas space differs (MNI152 2 mm volume for HCP; fsaverage5 surface for PIOP1); the Schaefer-2018 7-network parcellation labels and counts are matched (200 and 998 common columns at 1000).

## Reporting requirements

1. One table with both cohorts at both atlases: cohort, n, tasks, runs/conditions per task, true split-half reliability (pooled mean, 95% CI, task range), positive-control accuracy (chance; balanced accuracy), motion predictability (mean absolute r), motion-adjusted accuracy, pass/fail per control.
2. Plain statement of whether PIOP1 contrasts are built like HCP contrasts and the preprocessing/event differences.
3. Verdict on the decision rule with numbers, label under the rule above, record/bar unchanged.
4. If FAIL: failing number, likely pipeline difference, one repair to test next. If RETIRE: cohort-hunt top three table.
5. Push report, JSON and kill rule; deploy site to production; keep credentials out of the repo and never log them.
