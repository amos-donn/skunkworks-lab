# Experiment 34 — task-matched frozen HCP → PIOP1 transfer test (ds002785, Raven raw score)

**Label:** external transfer test on Raven's Standard Progressive Matrices raw score (`raven_score`), a named intelligence measure. **Never an IQ record.** The HCP record line is unchanged at **0.6802 (HCP Young Adult, n = 960, within-cohort seven-input stack)**; the bar is **r = 0.68** across any scan type.

**Status:** finished · pre-registered before any fit · HCP-only cross-task matrix built · PIOP1 anticipation, faces and gstroop extracted · frozen transfer run · **result: dead end** (paired gain bar not met) · site deployed · aggregate-only files.

## Result summary

**Hypothesis:** a task-matched frozen HCP → PIOP1 mapping gives a higher transfer r than the exp32 unmatched ensemble. **Bar:** paired bootstrap gain over the exp32 primary with a 95% interval excluding zero, at the same n = 205 and the same Raven raw-score label. The pre-registered kill rule is in `experiments/exp34_taskmatch/KILL_RULE.md`, pushed first at commit `072bcd1e315f809acb43989534eb6ae35a9794b8`.

**Primary test (pre-registered):** HCP working-memory model `wm` → PIOP1 workingmemory at Schaefer-1000, n = 205:

- **HCP cross-task OOF r = 0.5758** (inside HCP, wm model on wm features).
- **Transfer r = 0.1543, bootstrap 95% CI [0.0082, 0.2827]**, permutation two-sided p = 0.0300 (1,000 label permutations, seed 20270127).
- **Paired gain over exp32 primary:** Δr = r_matched − r_exp32 = 0.1543 − 0.1302 = **+0.0241, 95% CI [−0.1012, +0.1458]** (1,000 paired subject resamples, seed 20270128). The interval includes zero, so the **bar is not met** and the pre-registered label is **dead end**.

The matched workingmemory r (0.1543) is actually lower than the exp32 unmatched ensemble's workingmemory-only r (0.1905); the small +0.0241 gain over the exp32 primary comes only from dropping the null emomatching component (0.0334). Task matching did not improve prediction on the task itself.

## Table — pairings, HCP OOF, transfer r, paired gain, record and bar

HCP OOF r is the HCP-only cross-task OOF correlation for that pairing. Paired gain vs exp32 is on the same subjects (n shown); the pre-registered bar applies to the scale-1000 primary row at n = 205. The scale-200 rows are secondary and compare with the exp32 Schaefer-200 score (r = 0.0987) where marked.

| Row / pairing (HCP model → PIOP1 task; proxy) | n | HCP OOF r | Transfer r | Bootstrap 95% CI | Perm p (2-sided) | Paired gain over exp32 [95% CI] | Note |
|---|---:|---:|---:|---|---:|---|---|
| **HCP record line (reference)** | 960 (HCP-YA) | — | **0.6802** | 0.6706–0.6853 (record CI) | — | — | within-cohort seven-input stack; unchanged |
| **Bar to beat** | — | — | **0.68** | — | — | — | across any scan type |
| **exp32 primary reference: unmatched 7-model ensemble** | 205 | 0.6026 | **0.1302** | [0.0017, 0.2642] | 0.0430 | 0 (reference) | 7 HCP models × emomatching + workingmemory |
| **exp34 primary: wm → workingmemory (proxy wm), Schaefer-1000** | 205 | **0.5758** | **0.1543** | **[0.0082, 0.2827]** | **0.0300** | **+0.0241 [−0.1012, +0.1458]** | **bar not met (CI includes zero) → dead end** |
| exp34 secondary: wm → gstroop (proxy wm), Schaefer-1000 | 202 | 0.5758 | −0.0572 | [−0.1941, 0.0796] | 0.3946 | −0.1877 [−0.3476, −0.0098] | gain vs exp32 primary on same 202 subjects |
| exp34 secondary: wm → workingmemory, Schaefer-200 | 205 | 0.5545 | 0.1547 | [0.0182, 0.2837] | 0.0240 | +0.0561 [−0.0815, +0.1888] | vs exp32 task200 (0.0987) |
| exp34 secondary: wm → gstroop, Schaefer-200 | 202 | 0.5545 | −0.0624 | [−0.2032, 0.0735] | 0.3776 | −0.1621 [−0.3244, +0.0205] | vs exp32 task200 on same 202 subjects |
| Excluded: emotion → emomatching / faces / anticipation (proxy emotion) | — | 0.3540 (0.3568 at 200) | not run | — | — | — | HCP-only gate failed: best proxy-emotion OOF r < 0.40 |
| Matched ensemble: wm→workingmemory + wm→gstroop, Schaefer-1000 | 202 | 0.5758 (wm model) | 0.0322 | [−0.1115, 0.1819] | 0.6504 | −0.0983 [−0.2451, +0.0512] | mean of selected matched predictions |
| Leave-one-task-out: leave workingmemory out (gstroop only) | 202 | 0.5758 | −0.0572 | [−0.1941, 0.0796] | 0.3946 | −0.1877 [−0.3476, −0.0098] | LOO ensemble |
| Leave-one-task-out: leave gstroop out (workingmemory only) | 205 | 0.5758 | 0.1543 | [0.0082, 0.2827] | 0.0300 | +0.0241 [−0.1012, +0.1458] | LOO ensemble = primary |

Raven raw score in the transfer cohort: mean 24.66, SD 4.73, range 12–35. Primary matched prediction mean 108.26, SD 8.18 (HCP `CogTotalComp_AgeAdj` scale). r²/MAE against Raven raw points are not interpretable and are omitted. All secondary pairings/ensembles are exploratory and permutation p values are uncorrected.

## HCP-only cross-task validation matrix

Built before any PIOP1 outcome was read, using only the saved exp32 HCP features (960 subjects, 7 task contrasts, exact CBIG Schaefer labels, target `CogTotalComp_AgeAdj`, covariates age, sex and task motion, same ridge recipe, grouped 5-fold × 5-repeat subject-unique folds, seed 20270125). Each cell R[A,B] is the OOF Pearson r for a model trained on task A features and applied to task B features inside HCP (age, sex, motion_B covariates at prediction).

Schaefer-1000 matrix (rows = HCP train task A, columns = HCP test task B):

| Train A \ Test B | wm | relational | social | motor | language | emotion | gambling |
|---|---:|---:|---:|---:|---:|---:|---:|
| wm | **0.5758** | 0.3168 | 0.0831 | 0.0128 | −0.1019 | 0.1121 | 0.0397 |
| relational | 0.4487 | **0.4658** | −0.0221 | 0.2217 | 0.1745 | 0.2007 | 0.1757 |
| social | 0.1711 | 0.0440 | **0.3875** | 0.1438 | 0.2375 | 0.1617 | 0.0991 |
| motor | 0.2855 | 0.2403 | 0.0672 | **0.4358** | 0.2553 | 0.1877 | 0.0637 |
| language | −0.1958 | 0.1488 | 0.0755 | 0.1405 | **0.4993** | 0.0885 | 0.0250 |
| emotion | 0.2213 | 0.3199 | 0.1530 | 0.1770 | 0.2439 | **0.3540** | 0.1062 |
| gambling | 0.2129 | 0.2910 | 0.2308 | 0.2543 | 0.2209 | 0.1938 | **0.2295** |

At Schaefer-1000: diagonal mean 0.4211, off-diagonal mean 0.1554, wm row off-diagonal mean 0.0771, largest off-diagonal cell relational → wm 0.4487. At Schaefer-200: diagonal mean 0.4079, off-diagonal mean 0.1578, largest off-diagonal relational → wm 0.4169. The matrix is strongly task-specific: models lose most skill when moved to a different task inside HCP.

**HCP-only selection rule (pre-registered):** for each PIOP1 task's semantic proxy B, choose A*(B) = argmax_A R[A,B]; keep only if R[A*(B),B] ≥ 0.40. Results at Schaefer-1000 (Schaefer-200 same choices): workingmemory → proxy wm, selects **wm** (0.5758, pass); gstroop → proxy wm, selects **wm** (0.5758, pass); emomatching, faces and anticipation → proxy emotion, selects **emotion** (0.3540, **fail**; 0.3568 at 200, fail). Thus the selected pairings used for transfer are **wm → workingmemory** (pre-registered primary) and **wm → gstroop** (secondary).

## PIOP1 tasks extracted and used

The fixed 205 exp32 subjects (Raven score + emomatching + workingmemory) were reused. The three missing tasks were extracted from public OpenNeuro ds002785 (CC0) using the exp31 pipeline: fMRIPrep fsaverage5 surface BOLD, fsaverage5 Schaefer-200/1000 parcel means, HRF-convolved event-condition GLM with motion/trend nuisance, mean beta over conditions with ≥3 trials (task > implicit baseline), mean FD. No credentials were needed for PIOP1; no subject IDs or rows are in git.

| PIOP1 task | Status | Usable in 205 | Mean FD | Mean conditions | Used in exp34 transfer? |
|---|---|---:|---:|---:|---|
| anticipation | newly extracted (acq-seq) | 200 | 0.1577 | 4.0 | No — proxy emotion failed HCP 0.40 gate |
| emomatching | reused from exp31 (acq-seq) | 205 | 0.1213 | 2.0 | No — proxy emotion failed HCP 0.40 gate |
| faces | newly extracted (acq-mb3) | 199 | 0.1045 | 5.0 | No — proxy emotion failed HCP 0.40 gate |
| gstroop | newly extracted (acq-seq) | 202 | 0.1194 | 2.0 | Yes — secondary pairing wm → gstroop |
| workingmemory | reused from exp31 (acq-seq) | 205 | 0.1381 | 3.0 | Yes — pre-registered primary pairing |

Extraction: 601/615 subject-task runs completed, 14 missing, 0 errors, 191 s with 6 workers; all five tasks usable in 193 subjects; raw downloads deleted after extraction. Cache is outside git under `~/hcp_cache/exp34_taskmatch/`; aggregate metadata is in `experiments/results/exp34_piop1_features_meta.json`.

## Frozen transfer protocol

- No PIOP1 fit and no PIOP1-fitted scaling. Full-HCP frozen per-task ridge models (same exp32 recipe: row-z task features, training-fold covariate residualisation, standardisation, inner 4-fold subject-unique alpha tuning 0.01–100000, covariate add-back) are applied to PIOP1 task vectors after exact label slicing (Schaefer-1000 = 998 HCP label IDs; labels 533 and 903 absent) and within-subject row-z only.
- Covariates: saved PIOP1 age and sex; the 7 missing age/sex values were set to the HCP training-mean profile (age 28.8016, sex 0.4708). Task motion was set to each HCP model's training mean motion (standardized z = 0), because PIOP1 mean FD is not on the HCP Movement_RelativeRMS scale. No PIOP1 motion or fitted statistic enters the model.
- Primary scale: Schaefer-1000. Single-pairing transfer uses Pearson r vs `raven_score`, bootstrap 95% CI (1,000 subject resamples, seed 20270126), permutation two-sided p (1,000 label permutations, seed 20270127, same predictions).
- Paired gain vs exp32 primary uses the same 205 subjects and 1,000 paired subject resamples (seed 20270128). The matched ensemble and leave-one-task-out ensembles use the same frozen predictions and statistics on the subjects with the required tasks.
- Reconstruction check: the exp32 primary and Schaefer-200 predictions were rebuilt from the frozen exp32 protocol and matched the logged r values exactly (0.130210 and 0.098690).

## Verdict and gap decomposition

**Verdict: dead end.** The pre-registered bar — a positive paired bootstrap gain over the exp32 primary with a 95% CI excluding zero — is not met (Δr = +0.0241, 95% CI [−0.1012, +0.1458]). The matched primary r = 0.1543 is weakly positive on its own (CI [0.0082, 0.2827]), but it does not beat the exp32 primary, and the matched ensemble with gstroop is null (r = 0.0322, CI includes zero). Per the kill rule, this is a dead end for the task-match hypothesis. The record line stays **0.6802**. The target is Raven raw score, never an IQ record.

**Where the 0.6802 → 0.1302 gap (0.5500) sits:**

- **HCP single-scale base vs record stack: 0.0776 (≈14% of the gap).** HCP OOF is 0.6026 at Schaefer-1000 vs the 0.6802 seven-input record stack. This is the feature/model-family ceiling, not transfer loss.
- **Task mismatch: at most ≈0.024 point (≈4% of the gap) in the primary transfer test.** The paired gain is +0.0241 with a wide CI [−0.1012, +0.1458]; the upper CI bound is ≈26% of the gap, but there is no significant evidence that task matching recovers it. The matched wm → workingmemory r (0.1543) is below the exp32 workingmemory-only ensemble r (0.1905), and gstroop is negative (r = −0.0572). Inside HCP the matrix shows strong task specificity (diagonal mean 0.4211 vs off-diagonal 0.1554), but that specificity did not translate into a PIOP1 gain.
- **Residual HCP-to-PIOP1 loss: 0.6026 − 0.1543 = 0.4483 (≈81% of the total gap).** This sits between the HCP cross-task fit and the matched transfer. It is a mix of preprocessing/atlas/scanner shift (HCP level-2 MSMAll surface cope contrasts vs PIOP1 fMRIPrep fsaverage5 mean beta maps) and a weak, single-test Raven raw-score target (n = 205, mean 24.66, SD 4.73, range 12–35). These two components cannot be separated with the current design; a within-PIOP1 ceiling/reliability estimate or a full-scale IQ target would be needed. The result therefore points away from task mismatch as the main cause of the 0.68 → 0.13 gap.

## Next lever

**Build a within-PIOP1 upper bound and target/reliability check** using the five extracted tasks and the same frozen features (for example, within-PIOP1 cross-validated task models and split-half/Raven reliability, ideally with a full-scale IQ target). This tests how much of the remaining 0.45 loss is preprocessing/measurement shift and how much is the weak single Raven raw-score target before spending more effort on HCP-to-PIOP1 task mappings. No PIOP1 refit enters any cross-dataset transfer; the 0.6802 record line and r = 0.68 bar stay unchanged.

## Files

- `experiments/exp34_taskmatch/KILL_RULE.md` — pre-registered hypothesis, bar, dead-end rule, HCP-only selection rule, proxy map, PIOP1 extraction and transfer protocol (commit `072bcd1e315f809acb43989534eb6ae35a9794b8`).
- `experiments/exp34_taskmatch/exp34_hcp_crosstask.py` — HCP-only 7 × 7 cross-task validation matrix and selection.
- `experiments/exp34_taskmatch/exp34_piop1_prepare.py` — extraction of anticipation, faces and gstroop for the 205 exp32 subjects.
- `experiments/exp34_taskmatch/exp34_transfer.py` — frozen matched transfer, paired gain, ensembles and leave-one-task-out evaluation.
- `experiments/results/exp34_hcp_crosstask.json` — HCP cross-task matrices and selections.
- `experiments/results/exp34_piop1_features_meta.json` — PIOP1 extraction metadata (aggregate only).
- `experiments/results/exp34_taskmatch_results.json` — aggregate transfer results (no subject rows, IDs, raw features or credentials).
- `experiments/results/exp34_taskmatch_status.json` — experiment status summary.
- `experiments/exp34_taskmatch/exp34_taskmatch_site_update.py` — site section builder.
- `site/public/exp34_taskmatch_results.json` — aggregate JSON served with the site.

**Claim label repeated:** external transfer test on Raven's Standard Progressive Matrices raw score (`raven_score`); named intelligence measure, never an IQ record.
