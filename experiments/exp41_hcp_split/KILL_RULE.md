# Experiment 41 kill rule — repair the HCP reliability control on 960 task-complete subjects (LR vs RL run-level maps)

Date written: 2027-01-02, before any exp41 cortical extraction, before any parcel-map computation, before any split-half reliability computation, before any task classifier fit, and before any motion control fit.

## Question and fixed decision rule

Exp37 retired the HCP -> PIOP1 mapping line after PIOP1 passed its controls, but the HCP comparison split-half failed mechanically: it used 50 subjects from the HCP unrelated release whose run-level maps were the only run-level HCP maps then in the working set. Exp41 repairs that control by running the same true split-half on the **960 task-complete HCP Young Adult subjects** (the same 960-subject all-7-task cohort used by exp11/exp20/exp32) at both Schaefer-200 and Schaefer-1000, with LR and RL run-level contrast maps per task.

**The record line stays 0.6802 (HCP Young Adult, n = 960, within-cohort seven-input stack); the bar stays r = 0.68 across any scan type.** Exp41 makes no new-record attempt. The pre-registered rule is:

- **PASS (all three controls pass at both Schaefer-200 and Schaefer-1000):** the 0.6802 line is **reinstated as a replication of the Sripada et al. 0.68 precedent**, in-cohort only (HCP Young Adult, n = 960), **not as a record**. Then, and only then, run the honest seven-input stack once on the run-level features on fresh family-batch-grouped seeds and report whether it holds near 0.6802 (see below). No tuning.
- **FAIL (any control fails at either atlas):** the 0.6802 line **stays retired** as a record attempt. Report the failing numbers. Do not run the seven-input stack. Label: **dead end**.

Label rule (fixed in advance; never by feel):

- **dead end:** any split-half, task-decoding or motion/nuisance control fails at either atlas. Line stays retired; no stack rerun.
- **replication:** all three controls pass at both atlases AND the single seven-input stack rerun reaches median fresh-seed r **>= 0.68**. The 0.6802 line is reinstated only as an in-cohort replication of the Sripada 0.68 precedent, never a record.
- **tie:** all three controls pass at both atlases but the seven-input stack rerun median r is **< 0.68**. The control repair passes, but the 0.6802 number does not hold; the 0.68 bar is a tie at best; still not a record.
- **record:** never assigned by exp41; no new record is claimed either way.

All thresholds are fixed before any exp41 computation. No threshold is relaxed after seeing results. No IQ target enters any exp41 control.

## Data source and run-level map recovery (verified from S3 metadata before extraction)

- **Release:** HCP Young Adult open-access S3 bucket `hcp-openaccess`, prefix `HCP_1200/`, region `us-east-1` (HCP S1200 release). Credentials are read from the attached key file copied outside the repository to `~/hcp-s3.txt`; credentials are never printed, logged or committed.
- **Subjects:** the exact 960-subject all-7-task-complete cohort from `~/hcp_cache/exp32/cohort_960.json` (same rows, order, target `CogTotalComp_AgeAdj`, age, sex and task motion as exp11/exp17/exp20/exp32). Seven tasks: `wm`, `relational`, `social`, `motor`, `language`, `emotion`, `gambling`; contrasts and cope indices are the same as exp11/exp32: WM cope11 (2BK-0BK), RELATIONAL cope4 (REL-MATCH), SOCIAL cope6 (TOM-RANDOM), MOTOR cope21 (AVG-CUE), LANGUAGE cope4 (STORY-MATH), EMOTION cope3 (FACES-SHAPES), GAMBLING cope6 (REWARD-PUNISH).
- **What the bucket actually stores (checked across all 960 subjects):** there are no separate LR/RL cope files under `MNINonLinear/Results/tfMRI_{TASK}_{LR|RL}/`. Each task's combined level-2 MSMAll FEAT directory
  `HCP_1200/{sid}/MNINonLinear/Results/tfMRI_{TASK}/tfMRI_{TASK}_hp200_s2_level2_MSMAll.feat/`
  contains, for each contrast `c`, `GrayordinatesStats/cope{c}.feat/` with:
  - `pe1.dtseries.nii`: one volume (the fixed-effects parameter estimate, equal to the combined cope map);
  - `res4d.dtseries.nii`: **two volumes** (the residuals for the two lower-level run inputs);
  - `design.fsf`: `feat_files(1)` = `../../tfMRI_{TASK}_RL/tfMRI_{TASK}_RL_hp200_s2_MSMAll.feat`, `feat_files(2)` = `../../tfMRI_{TASK}_LR/tfMRI_{TASK}_LR_hp200_s2_MSMAll.feat`, with a one-column design (`design.mat` = 1,1) and fixed effects (`mixed_yn = 3`).
- **Run-level recovery (fixed algebra, not tuned):** with design X = [1, 1], the two level-2 input maps are
  `run_RL = pe1 + res4d[volume 1]` and `run_LR = pe1 + res4d[volume 2]` (input order read from each subject-task `design.fsf`; if the order is not RL then LR, map volumes by the parsed file order). These are the per-run level-1 MSMAll s2 cope maps that were the two inputs to the combined level-2 analysis. The full task feature is `0.5 * (run_LR + run_RL)`; it must reproduce `pe1` and the cached exp32 combined parcel maps in the QC check below.
- **Streaming budget and raw deletion:** for each subject-task, fetch only the 540-byte NIfTI header (to read `vox_offset`; no large XML provenance) and S3 byte ranges covering the first `N_CORT = 59,412` cortical grayordinates of `pe1` (1 volume = 237,648 bytes) and `res4d` (2 volumes = 475,296 bytes). Expected download is `960 * 7 * (540 + 237,648 + 540 + 475,296 + small design.fsf text) = about 4.80 GB decimal`, below the 6 GB cap. If the projected or actual download exceeds 6 GB, stop and report; do not fetch full objects. Raw byte buffers are held in memory only for the current subject and discarded after parcel means are saved; no raw files are kept. Per-subject parcel-mean parts stay outside git under `~/hcp_cache/exp41/`; only aggregate JSON and report text go in the repository. No subject IDs or subject rows are committed.
- **Data-integrity QC (required before any gate):** all 960 subjects × 7 tasks must be present and finite. For every subject-task, the two residual volumes must sum to near zero and `0.5 * (run_LR + run_RL)` must equal `pe1` (tolerance 1e-4 of the map SD); at the parcel level, the reconstructed full task features must match the cached exp32 combined features (`X200`/`X1000` in `~/hcp_cache/exp32/hcp_features.npz`) for all 960 × 7 rows at both atlases (max absolute difference after identical parcelization <= 1e-4). If QC fails, stop as **dead end** and report; no substitute dataset or sign/scale choice is used.

## Atlases and features (fixed; exact labels)

- **Schaefer-2018 7-network** CBIG fslr32k dlabel atlases mapped onto the 59,412 HCP cortical grayordinates with the same exp32/exp11 label rule and medial-wall nearest-neighbour fill (`P_schaefer200.npz`, `P_schaefer1000.npz` in `~/hcp_cache/exp32/atlases/`).
- **Schaefer-200:** 200 parcels, labels 1-200 in ascending label ID (left labels 1-100, right labels 101-200).
- **Schaefer-1000:** 998 populated parcels, labels 1-1000 excluding CBIG labels 533 and 903, in ascending label ID order. No assumed row order: label ID determines the column.
- Each subject-task parcel map is the mean over all cortical vertices carrying each label. Row-z features are computed across parcels within each subject-task for all classification and motion controls. Split-half Pearson r is computed on raw parcel maps (Pearson r is invariant to common row-z scaling).
- **Conditional stack scales:** if the gates pass, the same reconstructed vertex maps are also parcelized at Schaefer-100, 400 and 600 (same CBIG atlas source and label rule; small atlas files only) so the five task scales (100, 200, 400, 600, 1000) can be built for the seven-input stack without any extra map download.

## Control 1 — true split-half reliability (LR vs RL, 960 subjects)

For each subject, task and atlas, compute Pearson r across parcels between the LR run map and the RL run map. Clip r to +/-0.999999, Fisher-z transform, average across subjects within each task, back-transform to a per-task mean r. Pooled mean r = tanh(mean over the seven task mean Fisher-z values). Bootstrap 95% CI: 1,000 resamples of subjects within each task (task equal weight), seed 20270126, percentile 2.5/97.5. Report per-task mean r with bootstrap CI, pooled mean r with CI, and the minimum per-task mean r with a bootstrap CI (bootstrap distribution of the minimum over tasks from the same draws).

**Pass bar (both Schaefer-200 and Schaefer-1000):**
- pooled mean split-half r **>= 0.50**;
- pooled bootstrap 95% CI lower bound **> 0.30**;
- **every one of the seven tasks has mean split-half r >= 0.50** (owner's bar; stricter than exp37's 0.30 task floor, fixed before run).

## Control 2 — positive control: condition/task decoding (same as exp37)

Leave-subject-out task classification at each atlas using a nearest-centroid classifier (minimum Euclidean distance to the training-fold task mean map) on row-z full task features (`0.5 * (run_LR + run_RL)`). Outer folds: 5-fold × 5-repeat subject-unique grouped folds, seed 20270125 (all task rows of a subject stay together in train or test); distances averaged over the 5 repeats. Report overall accuracy, balanced accuracy (mean per-task recall), per-task recall and the 7×7 confusion matrix. Chance is 1/7 = 0.142857.

**Pass bar (both atlases; "clearly above chance" fixed at exp37's numbers):** overall accuracy **>= 0.50** and balanced accuracy **>= 0.40**.

## Control 3 — motion / nuisance control (same as exp37)

1. **Motion predictability:** HCP task motion = mean relative RMS of the LR and RL runs from the HCP S3 `Movement_RelativeRMS_mean.txt` files for the same 960 subjects, averaged over the two runs per task (same definition as exp32/exp37). Within each task, z-score motion across subjects. Predict each subject's task motion z-score from that task's row-z full task feature by ridge at fixed alpha **1000.0** with intercept, using 5-fold × 5-repeat subject-unique grouped outer folds (seed 20270125), per-subject OOF prediction averaged over repeats. Report per-task OOF r, pooled mean Fisher-z r, and mean absolute r. **Pass bar:** mean absolute motion-predictability r **< 0.50**.
2. **Motion-adjusted task classifier:** within each outer training fold, residualise every feature column on global intercept + the row's within-task z-scored motion using training-fold OLS (pooled rows, preserving task mean maps), apply the same coefficients to the held-out fold, and rerun the Control 2 nearest-centroid classifier with the same folds and repeats. **Pass bar:** overall accuracy **>= 0.50** and balanced accuracy **>= 0.40**.

The nuisance control passes only if both parts pass at both atlases. If motion predictability is >= 0.50 or the motion-adjusted classifier drops below 0.50/0.40 at either atlas, the nuisance control fails.

## Gate rule (both atlases required)

| Control | Pass rule at Schaefer-200 and Schaefer-1000 |
|---|---|
| True split-half (LR vs RL) | pooled mean r >= 0.50; pooled 95% CI lower > 0.30; every one of 7 tasks mean r >= 0.50 |
| Positive control (task decoding) | accuracy >= 0.50; balanced accuracy >= 0.40 (chance 1/7 = 0.142857) |
| Motion/nuisance | mean absolute motion OOF r < 0.50; motion-adjusted accuracy >= 0.50 and balanced >= 0.40 |

All three controls must pass at both atlases for the gate to pass. All thresholds are fixed before any computation; no threshold is changed after seeing results.

## Conditional seven-input stack rerun (only if the gates pass)

- **Recipe:** the same honest seven-input nested stack as exp20 (record 0.6802): five Schaefer task scales (100, 200, 400, 600, 1000 parcels; seven task contrasts each), the exact-S3 Schaefer-200 rest block (19,900 edges), and the 86-contrast Schaefer-1000 score, combined by NNLS with free intercept learned on inner-OOF base scores within each outer-training fold only. Task-scale features are the run-level maps' mean `0.5 * (run_LR + run_RL)`; covariates age, sex, task motion; row-z per subject-task; outer-training residualisation and column standardisation; inner 4-fold subject-unique alpha tuning on the fixed grid 0.01-100000; no tuning outside that recipe.
- **Fresh seeds:** 20 new family-batch-grouped 10-fold split designs with base **20270203** and seeds `20270203 + 1000*r` for r = 0..19, using the same public Brainmarks family-disjoint batches as exp11/exp17/20. These seeds must be checked disjoint from all earlier seed bases (20261231, 20270101, 20270103 and their r = 0..19 sequences); if any collision exists, stop and report.
- **What is reported:** per-seed r for the seven-input stack, median r and 95% seed interval, the same-fold Schaefer-1000 task baseline, NNLS weights, and a direct comparison with 0.6802 and the 0.68 bar. No record claim in any outcome.
- **If a mandatory stack input cannot be rebuilt or found in the existing outside-git cache within the 6 GB cap:** say so plainly; do not substitute a weaker model, do not tune a replacement, and do not claim a stack result. The gate-pass label remains **replication** for the control repair; the unavailable stack rerun is reported as a stated limitation, not as a number.

## Reporting requirements

1. One table at both atlases: n = 960, 7 tasks, split-half pooled mean r [95% CI], per-task mean r [95% CI], minimum task mean r [95% CI], task-decoding accuracy (chance; balanced accuracy), motion mean |r| (signed), motion-adjusted accuracy (balanced), pass/fail per control and overall gate.
2. Plain statement of how the run-level maps were recovered (`pe1 + res4d` from the combined level-2 fixed-effects fit; `design.fsf` RL/LR input order), the bytes streamed, the raw deletion, and the QC match to cached exp32 combined features.
3. Verdict under the fixed rule with numbers, label (record / tie / replication / dead end), and record/bar statement: 0.6802 unchanged; never a record either way.
4. If the gates pass: the single seven-input stack rerun table with fresh seeds and weights, or a plain statement of any mandatory input that could not be rebuilt within the cap.
5. Keep credentials out of the repo and chat; aggregate-only JSON; push kill rule before extraction; push report/results/status; update notebook and site with the honest label (replication, in-cohort only, HCP Young Adult) and deploy production; verify HTTP markers and JSON.
