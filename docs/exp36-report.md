# Experiment 36 — feature reliability and positive-control check in HCP and PIOP1

**Label:** feature reliability and positive-control diagnostic, no IQ target predicted and no record attempt. **Dead end** under the pre-registered decision rule (FAIL/FIX FIRST branch). The HCP record line is unchanged at **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack); the bar stays **r = 0.68** across any scan type. The earlier target remains Raven raw score, never an IQ record.

**Status:** finished · pre-registered before any run (`experiments/exp36_reliability/KILL_RULE.md`, commit `d2117deb996b1b27dc3004d3b5928b81fb47d510`) · identical controls run in HCP (n = 960, 7 tasks) and PIOP1 (n = 205, 5 tasks) · report/JSON pushed · site deployed · aggregate-only files.

## Result summary

The pre-registered decision rule asks whether PIOP1 passes **all three** controls: split-half reliability, task-identity positive control, and motion/nuisance control.

- **PIOP1 split-half reliability fails:** pooled mean split-half r = **0.3709**, bootstrap 95% CI **[0.3653, 0.3771]**, against the pre-registered pass rule of pooled mean **≥ 0.50**, CI lower **> 0.30**, and every task mean **≥ 0.30**. The minimum task is faces at **0.2917**, below 0.30. Workingmemory is highest at 0.4958.
- **PIOP1 positive control passes strongly:** nearest-centroid task classification accuracy = **0.8546**, balanced accuracy = **0.8539** (chance 0.200; pass rule ≥ 0.50 / ≥ 0.40). The features carry the task they came from.
- **PIOP1 motion/nuisance control passes:** mean absolute motion-predictability r = **0.1614** (threshold < 0.50; pooled signed r = 0.0385); motion-adjusted task accuracy = **0.8546**, balanced = **0.8539** (threshold ≥ 0.50 / ≥ 0.40). Task identity is not just motion.
- **HCP comparison:** positive control passes (accuracy **0.9497**, balanced 0.9497; chance 0.1429), motion control passes (mean |r| = **0.2942**, pooled 0.2974; motion-adjusted accuracy **0.9501**), **but HCP also fails the split-half rule**: pooled mean r = **0.3325**, 95% CI [0.3307, 0.3345], min task gambling **0.2392** (below 0.50 and 0.30).

**Decision rule outcome: FAIL/FIX FIRST; label: dead end.** PIOP1 fails the core split-half control, so under the pre-registered rule the mapping line is **not retired** and the pipeline/contrasts must be fixed first. **However, the pre-registered HCP-failure caveat also applies:** HCP itself fails the same split-half rule, with a lower pooled value than PIOP1 (0.333 vs 0.371). This flags the spatial odd/even parcel split-half control as possibly invalid for these maps, or both pipelines as having low parcel-level spatial split-half. Thresholds were not changed after seeing results. The fair comparison therefore does **not** show a PIOP1-specific reliability deficit; it shows the reliability check must be rebuilt before the retire-versus-fix decision is trusted. No cohort hunt was run because the decision is not RETIRE.

## Both cohorts in one table

| Control / quantity | HCP | PIOP1 | Pass rule |
|---|---:|---:|---|
| Subjects, n | 960 | 205 | — |
| Tasks | 7 (`wm`, `relational`, `social`, `motor`, `language`, `emotion`, `gambling`) | 5 (`anticipation`, `emomatching`, `faces`, `gstroop`, `workingmemory`) | — |
| Runs per task | 2 (LR+RL combined into one level-2 cope map) | 1 per task | — |
| Usable subject-task rows | 6,720 | 1,011 | — |
| **Split-half reliability**, pooled mean r [95% CI] | **0.3325 [0.3307, 0.3345]** | **0.3709 [0.3653, 0.3771]** | pooled mean ≥ 0.50; CI lower > 0.30 |
| Split-half minimum task mean r | 0.2392 (gambling) | 0.2917 (faces) | every task ≥ 0.30 |
| Split-half tasks ≥ 0.30 | 6 of 7 | 4 of 5 (faces 0.2917 fails) | all tasks |
| **Split-half pass** | **False** | **False** | — |
| **Positive control**: task accuracy (chance) | **0.9497** (0.1429) | **0.8546** (0.2000) | ≥ 0.50 |
| Positive control: balanced accuracy | 0.9497 | 0.8539 | ≥ 0.40 |
| **Positive control pass** | **True** | **True** | — |
| Motion predictability, mean absolute r | 0.2942 (pooled 0.2974) | 0.1614 (pooled 0.0385) | < 0.50 |
| Motion-adjusted task accuracy | 0.9501 | 0.8546 | ≥ 0.50 |
| Motion-adjusted balanced accuracy | 0.9501 | 0.8539 | ≥ 0.40 |
| **Motion/nuisance pass** | **True** | **True** | both parts |
| **All three pass** | **False** | **False** | — |
| Overall | fails split-half | fails split-half | decision on PIOP1 |

Per-task split-half reliability (Fisher-z mean across subjects, back-transformed):

| PIOP1 task | n | split-half r | Positive-control recall |
|---|---:|---:|---:|
| anticipation | 200 | 0.4030 | 0.8350 |
| emomatching | 205 | 0.3197 | 0.8780 |
| faces | 199 | 0.2917 | 0.8040 |
| gstroop | 202 | 0.3315 | 0.7624 |
| workingmemory | 205 | 0.4958 | 0.9902 |

| HCP task | n | split-half r |
|---|---:|---:|
| wm | 960 | 0.3556 |
| relational | 960 | 0.2699 |
| social | 960 | 0.2732 |
| motor | 960 | 0.4298 |
| language | 960 | 0.4068 |
| emotion | 960 | 0.3410 |
| gambling | 960 | 0.2392 |

PIOP1 motion predictability by task: anticipation −0.0945, emomatching +0.1877, faces −0.2134, gstroop +0.1613, workingmemory +0.1501. HCP range +0.0927 (gambling) to +0.4499 (motor). All are below the 0.50 threshold.

## Method (pre-registered, identical in both cohorts)

- **Features:** row-z per subject per task on the same 998 Schaefer-1000 parcels (CBIG labels 1–1000 excluding 533 and 903). No IQ target and no outcome enters any control.
- **Split-half:** deterministic spatial split of the 998 present parcels: odd positions (499 parcels) vs even positions (499 parcels); per subject and task compute Pearson r between half maps; average across subjects with Fisher z transform, back-transform; bootstrap 1,000 subject resamples within each task (seed 20270126), average over tasks. This is a spatial parcel split-half of one map per subject, not repeated-run test-retest.
- **Positive control:** nearest-centroid classifier (minimum Euclidean distance to the training-fold task mean map) on row-z features; 5-fold × 5-repeat subject-unique grouped folds (seed 20270125); distances averaged over repeats; overall accuracy, balanced accuracy and per-task recall. Chance is 1/5 = 0.200 in PIOP1 and 1/7 = 0.1429 in HCP.
- **Motion/nuisance control:** (a) per-task within-task z-scored motion predicted from features by ridge at fixed alpha 1000.0 with intercept, 5-fold × 5-repeat grouped CV (seed 20270125), OOF r; (b) motion-adjusted classifier: within each outer training fold, residualise every feature column on global intercept + the row's within-task z-scored motion, apply to test rows, and rerun the same nearest-centroid classifier/folds.
- **Thresholds fixed before any run:** split-half pooled mean ≥ 0.50, CI lower > 0.30, every PIOP1 task ≥ 0.30; positive control accuracy ≥ 0.50 and balanced ≥ 0.40; nuisance mean |motion r| < 0.50 and motion-adjusted accuracy ≥ 0.50 with balanced ≥ 0.40. No threshold was changed after results.

## Are PIOP1 contrasts built the same way as HCP contrasts?

**No.** The key differences that can lower reliability or classification:

- **HCP:** HCP-YA level-2 MSMAll tfMRI **cope contrast maps**, one chosen contrast per task (for example 2BK-0BK for WM), **two runs per task (LR+RL) combined** before the level-2 map, group surface alignment/msmAll smoothing, motion covariate = mean relative RMS of LR+RL runs.
- **PIOP1:** fMRIPrep **fsaverage5 single-subject** surface BOLD, exp31 event-condition GLM with HRF-convolved conditions that have ≥3 trials, motion/trend nuisance, **mean beta across 2–5 conditions vs implicit baseline**, **one run per task**, no level-2 MSMAll group smoothing, acquisitions seq (anticipation, emomatching, gstroop, workingmemory) or mb3 (faces), motion = mean framewise displacement (FD).
- **Event/condition differences:** HCP contrast is a specific task subtraction; PIOP1 averages across all modeled event conditions (e.g., 5 conditions for faces, 4 for anticipation) and has fewer/noisier trials per condition. Motion metrics are not on the same scale (relative RMS vs FD), so the motion control uses within-task z-scores.

These differences can lower split-half reliability. In this run they did not make PIOP1 worse than HCP on the spatial split-half metric; PIOP1 scored slightly higher (0.371 vs 0.333), while task classification was lower but still strong (85.5% vs 95.0%). The low split-half values in **both** cohorts indicate the odd/even parcel metric is harsh for these maps (or both pipelines are noisy at parcel level), not a PIOP1-only failure.

## Verdict and label

**Decision rule: FAIL/FIX FIRST. Label: dead end.** PIOP1 fails the pre-registered split-half check (0.371 < 0.50; min task 0.292 < 0.30) while passing the positive control and motion controls. Under the published rule, failing split-half means the pipeline or extracted contrasts get fixed first and the mapping line is not retired. The HCP comparison also fails split-half (0.333; min task 0.239), so the control itself is suspect; this is reported as a caveat, not as a reason to relax the threshold. The table does **not** support retiring the HCP→PIOP1 line: task identity is strong in both cohorts and not motion-driven, but the spatial split-half reliability check is not valid enough to settle the retire/fix decision. Record 0.6802 and bar 0.68 stay unchanged; no IQ record claim.

## Cohort hunt

Not performed: the decision rule requires the hunt only if the decision is **RETIRE**, and the decision is FAIL/FIX FIRST. The mapping line is not retired.

## Next job (one)

**Rebuild the split-half reliability check as a true split-half across independent runs or conditions** — condition-level betas for PIOP1 and run-level maps for HCP — and rerun the identical controls. If true reliability passes, retire the HCP→PIOP1 mapping line and move to a cohort with full-scale IQ and repeated task scans; if it fails, fix the pipeline/contrasts first. Do not run the cohort hunt until that check decides the branch.

## Files

- `experiments/exp36_reliability/KILL_RULE.md` — pre-registered decision rule, controls, thresholds, label rule and cohort-hunt criteria (commit `d2117deb996b1b27dc3004d3b5928b81fb47d510`).
- `experiments/exp36_reliability/exp36_controls.py` — identical HCP and PIOP1 controls.
- `experiments/results/exp36_reliability_results.json` — aggregate control results and decision.
- `experiments/results/exp36_reliability_status.json` — experiment status summary.
- `experiments/exp36_reliability/exp36_reliability_site_update.py` — site section builder.
- `site/public/exp36_reliability_results.json` — aggregate JSON served with the site.

**Claim label repeated:** feature reliability and positive-control diagnostic; no IQ target predicted, no record attempt; Raven raw-score line remains transfer-only, never an IQ record.
