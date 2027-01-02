# Experiment 32 — repaired HCP fit and frozen transfer to OpenNeuro ds002785 (AOMIC-PIOP1)

**Label:** external transfer test on Raven's Standard Progressive Matrices raw score (`raven_score`), a named intelligence measure. **Never an IQ record.** The HCP record line is unchanged at **0.6802 (HCP Young Adult, n = 960, within-cohort seven-input stack)**; the bar is **r = 0.68** across any scan type.

**Status:** finished · **HCP fit rebuilt from the official BALSA/HCP Open Access S3 bucket** · **transfer test ran** · **result: tie or replication (weak, CI barely above zero)** · site deployed · aggregate-only files.

## Result summary

The pre-specified primary model is the frozen **Schaefer-1000** 7-task-model HCP ensemble applied to the saved ds002785 task activation maps with no refit and no PIOP1-fitted scaling. In the transfer cohort (n = 205 with usable emomatching + workingmemory runs and a Raven score), the primary correlation is:

- **Schaefer-1000 task score: r = 0.1302, bootstrap 95% CI [0.0017, 0.2642]** (1,000 subject resamples, seed 20270126)
- Permutation null (1,000 label permutations, seed 20270127, same predictions): mean r = −0.0014, SD = 0.0665, 2.5–97.5% [−0.1253, +0.1232], 95th percentile = 0.1073; |r_null| ≥ |r_obs| in 42/1,000 draws, two-sided p = 0.0430 (one-sided positive p = 0.0200).
- Schaefer-200 task score: r = 0.0987 [−0.0321, +0.2291]; permutation null mean = −0.0010, SD = 0.0682, p = 0.1309.
- Task-only NNLS stack: HCP-OOF stack weights w200 = 0, w1000 = 1.8544, intercept = −97.7023; the stack is a positive rescaling of the primary score, so r = 0.1302 [0.0017, 0.2642], p = 0.0430. It is not a constant predictor.
- Per task, Schaefer-1000: workingmemory r = 0.1905 [0.0401, 0.3220], p = 0.0080; emomatching r = 0.0334 [−0.0996, 0.1765], p = 0.6024. The weak positive transfer is carried by workingmemory; emomatching alone is null.

**Verdict: tie or replication, weak.** Under the fixed kill rule the primary bootstrap CI excludes zero (lower bound 0.0017), so the line of work is technically alive; it is far below the r = 0.68 bar and the lower CI bound is extremely close to zero. The signal is not a replication of the 0.6802 record line; the record stays 0.6802.

## Table — HCP fit quality beside the transfer result, record line and bar

HCP fit rows are the 960-subject HCP Young Adult fit; transfer rows are n = 205 AOMIC-PIOP1 subjects. HCP inner/OOF r are for the fitted model shown; transfer r is Pearson correlation against Raven raw score.

| Row | n | HCP inner r | HCP OOF r | r [bootstrap 95% CI] | permutation p (two-sided) | Note |
|---|---:|---:|---:|---|---:|---|
| **HCP record line (reference)** | 960 (HCP-YA) | — | — | **0.6802** [0.6706, 0.6853] | — | HCP Young Adult, within-cohort seven-input stack; unchanged |
| **Bar to beat** | — | — | — | **0.68** | — | across any scan type; at or below is a tie or replication |
| HCP fit: Schaefer-200 7-task ensemble | 960 | 0.5772 | 0.5699 | — | — | fit-quality gate passed |
| HCP fit: Schaefer-1000 7-task ensemble | 960 | 0.5936 | 0.6026 | — | — | fit-quality gate passed |
| HCP OOF task-only stack | 960 | — | 0.6026 | — | — | NNLS w200 = 0, w1000 = 1.8544, intercept = −97.70 |
| Initial pre-registered pooled fit, Schaefer-200 | 960 (6,720 rows) | 0.1738 (row) | 0.3872 | — | — | failed gate; no transfer run under this model |
| Initial pre-registered pooled fit, Schaefer-1000 | 960 (6,720 rows) | 0.2146 (row) | 0.4141 | — | — | failed gate; no transfer run under this model |
| **exp32 primary: Schaefer-1000 7-task ensemble** | 205 | 0.5936 | 0.6026 | **0.1302** [0.0017, 0.2642] | 0.0430 | pre-specified primary; frozen HCP models |
| exp32: Schaefer-200 7-task ensemble | 205 | 0.5772 | 0.5699 | 0.0987 [−0.0321, 0.2291] | 0.1309 | frozen HCP models |
| exp32: task-only NNLS stack | 205 | — | 0.6026 | 0.1302 [0.0017, 0.2642] | 0.0430 | frozen HCP-OOF stack weights; w200 = 0, w1000 = 1.8544 |
| Per task: emomatching, Schaefer-1000 | 205 | — | — | 0.0334 [−0.0996, 0.1765] | 0.6024 | 7 HCP task models averaged |
| Per task: workingmemory, Schaefer-1000 | 205 | — | — | 0.1905 [0.0401, 0.3220] | 0.0080 | 7 HCP task models averaged |
| Per task: emomatching, Schaefer-200 | 205 | — | — | 0.0333 [−0.0980, 0.1713] | 0.6034 | 7 HCP task models averaged |
| Per task: workingmemory, Schaefer-200 | 205 | — | — | 0.1347 [−0.0107, 0.2763] | 0.0480 | 7 HCP task models averaged |
| Per task: emomatching, stack | 205 | — | — | 0.0334 [−0.0996, 0.1765] | 0.6024 | frozen stack |
| Per task: workingmemory, stack | 205 | — | — | 0.1905 [0.0401, 0.3220] | 0.0080 | frozen stack |

Raven raw score in the transfer cohort: mean 24.66, SD 4.73, range 12–35. Predictions are on the HCP `CogTotalComp_AgeAdj` scale (primary predicted mean 109.58, SD 2.13), so r² and MAE against Raven raw points are not interpretable and are omitted; Pearson r is the transfer statistic. The task score is the mean over 2 PIOP1 tasks × 7 HCP task models (14 predictions per subject per scale).

## HCP training side — rebuilt from the official S3 bucket

### Credentials and source

- The attached `hcp-s3.txt` was readable; it was copied to `~/hcp-s3.txt` (mode 600, 177 bytes, outside the repository). The secret was never printed in chat, never written to a log, and never committed.
- A **signed S3 list** on bucket `hcp-openaccess`, region `us-east-1`, prefix `HCP_1200/` was verified first (KeyCount = 5 returned; sample level-2 cope map and motion files downloaded; a sample ~1 MB cope download took 0.16 s).
- All HCP training data are the official open-access S3 level-2 MSMAll tfMRI cope maps. No proxy dataset, no Zenodo beta release, no volume-atlas substitution.

### Cohort (fixed before extraction; same as exp11/exp20 where files overlap)

| Gate | n |
|---|---:|
| HCP behavioral rows with non-missing `CogTotalComp_AgeAdj` | 1,187 |
| Complete exp8 WM/rest keys (WM cope11, 4 cleaned rest runs, 2 WM task runs, WM/rest motion) | 996 |
| **All-7-task complete: 7 level-2 MSMAll cope maps + 14 task motion files** | **960** |

These are the same 960 all-7-task-complete HCP Young Adult subjects as the exp11/exp20 record line. No outcome-based filtering. Target `CogTotalComp_AgeAdj` in the 960 reconstructed rows: mean **114.2097**, SD **20.1132**. Age (HCP band midpoint) mean **28.8016**; male fraction **0.4708**. No subject IDs on disk in git; per-subject caches are under `~/hcp_cache/exp32/` outside the repo.

### Seven contrasts, exact atlas labels, motion

- Seven HCP task contrasts from the tfMRI cope maps: **wm** cope11 `2BK−0BK`, **relational** cope4 `REL−MATCH`, **social** cope6 `TOM−RANDOM`, **motor** cope21 `AVG−CUE`, **language** cope4 `STORY−MATH`, **emotion** cope3 `FACES−SHAPES`, **gambling** cope6 `REWARD−PUNISH`.
- Atlas: CBIG Schaefer-2018 7-network **fslr32k dlabel** files on the 59,412 HCP cortical grayordinates with the exp9/exp11 reference-surface medial-wall nearest-neighbour rule. Parcel order is fixed by ascending **label ID**, never by row position. Schaefer-200 has 200 labels (1–200). Schaefer-1000 has **998 populated labels** because public CBIG labels **533 and 903** have zero vertices; PIOP1 features are sliced by exact label ID (`l → l−1`), asserted 998 unique columns.
- Task motion is the mean relative RMS of the LR and RL runs for that task; task means (960 subjects) are wm 0.0876, relational 0.0906, social 0.0877, motor 0.0941, language 0.0897, emotion 0.0863, gambling 0.0856.
- Extraction completed **960/960 subjects, 0 errors in 73 s** (24 workers). Feature sanity checks against published lab results: single-task WM Schaefer-200 OOF r = 0.550 (exp10 0.555); concatenated all-7-task Schaefer-200 OOF r = 0.641 (exp11 0.639). Per-task OOF r values in the repaired ensemble closely match the published exp10 values (wm 0.554, relational 0.466, social 0.367, motor 0.395, language 0.502, emotion 0.357, gambling 0.215 at Schaefer-200).

### Pre-registration and the initial pooled fit failure

`experiments/exp32_external/KILL_RULE.md` was written and pushed to GitHub main **before the HCP fit** (commit `a49a7012233cc61f3746ec1e59d47af6f7032311`). It fixed the HCP fit-quality gate before any fit: **inner r ≥ 0.40 and HCP OOF r ≥ 0.40 at both scales, plus HCP OOF stack r ≥ 0.40**; if any gate failed, stop and do not run transfer.

The originally pre-registered pooled task-general model (960 subjects × 7 contrasts = 6,720 rows, one shared weight vector per scale, covariates age/sex/task motion) was run first and **failed the gate**:

- Schaefer-200: alpha = 1000, row-level inner r = **0.1738**, HCP OOF r = **0.3872**.
- Schaefer-1000: alpha = 10000, row-level inner r = **0.2146**, HCP OOF r = **0.4141**.
- HCP OOF stack r = **0.4141** (w200 = 0, w1000 = 1.624, intercept = −71.29).

Per the kill rule, no PIOP1 transfer was run under the pooled model. Pooling seven heterogeneous contrasts into one shared weight vector does not reach the exp11/exp20 record feature family (single-scale all-7-task base r ≈ 0.64). **Amendment 1** was pushed before the ensemble fit (commit `d3a37111fa60979a1b45cbb4df511e720ca73607`) and pre-registered the repaired HCP fit with the **same numeric thresholds**:

- **Model form:** an ensemble of **7 per-task ridge models per scale**, one per HCP contrast. Each model uses that contrast's row-z parcel vector (200 or 998 features), covariates age + sex + that task's motion, target `CogTotalComp_AgeAdj`, and the same ridge recipe (inner 4-fold subject-unique alpha tuning on 0.01–100000, training-fold covariate residualisation, standardisation, covariate add-back). The subject's HCP fit score is the mean of the 7 task-model predictions.
- **HCP fit result (gate passed):** Schaefer-200 inner r = **0.5772**, OOF r = **0.5699**; Schaefer-1000 inner r = **0.5936**, OOF r = **0.6026**; HCP OOF task-only stack r = **0.6026**. OOF used 5-fold × 5-repeat subject-unique folds (seed 20270125); per-rep OOF r ranged 0.560–0.572 at 200 and 0.589–0.600 at 1000. Full-fit alphas were 1,000 for all seven tasks at Schaefer-200 except gambling (10,000); at Schaefer-1000 wm and language were 1,000 and the other five tasks 10,000. OOF alphas ranged 1,000–100,000.
- The HCP fit is now positive and of the same order as the 0.68 record line, at both scales, using the real 960-subject HCP surface data with motion and exact atlas labels. The failed pooled fit is reported beside it in the results JSON and table above.

## Frozen transfer protocol

- **Saved ds002785 (AOMIC-PIOP1) features reused unchanged** from exp31 (`~/hcp_cache/exp31_external/features.npz`): 205 subjects with usable emomatching + workingmemory runs and Raven raw score; 198 complete age/sex, 7 missing age and sex.
- **No refit and no PIOP1-fitted scaling.** The only per-subject operation on PIOP1 features is within-subject row-z of each task activation vector after slicing Schaefer-1000 columns by the exact 998 HCP label IDs.
- **Covariates at transfer:** saved PIOP1 age and sex; missing age/sex replaced with the HCP training-mean profile (age 28.8016, sex 0.4708). Task motion is set to each HCP model's training mean motion (standardized z = 0), because PIOP1 mean FD is not on the HCP `Movement_RelativeRMS` scale; no PIOP1 motion or fitted statistic enters the model.
- **Frozen model application:** per scale, all 7 HCP task models are applied to each of the 2 PIOP1 task vectors; the scale score is the mean over 7 HCP models × 2 PIOP1 tasks (14 predictions per subject per scale); the per-task score is the mean over the 7 HCP models for that PIOP1 task. The stack applies the frozen HCP-OOF NNLS weights (w200 = 0, w1000 = 1.8544, intercept = −97.7023).
- **Statistics:** Pearson r against `raven_score`; 1,000-resample subject bootstrap 95% CI (seed 20270126); 1,000-permutation label null (seed 20270127, same predictions); two-sided permutation p. Primary model was fixed before transfer: Schaefer-1000 task score.

## Interpretation and next lever

- The rebuilt HCP fit is credible on its own target: HCP OOF r = 0.570 (Schaefer-200) and 0.603 (Schaefer-1000), single-task values matching exp10, and the all-7-task ensemble reaching the same order as the 0.64 single-scale record-family base. This removes the exp31 defects (50 subjects, no motion, volume atlas order, negative OOF).
- Transfer to Raven raw score is **weakly positive** at the primary scale (r = 0.1302, CI [0.0017, 0.2642], p = 0.0430), with the lower bound almost on zero and far below the 0.68 bar. It is not a replication of 0.6802 and cannot set an IQ record regardless, because the target is Raven raw score.
- The per-task split is informative: workingmemory r = 0.1905 [0.0401, 0.3220], p = 0.0080; emomatching r = 0.0334 [−0.0996, 0.1765], p = 0.6024. Uniformly averaging all 7 HCP task models onto both PIOP1 tasks likely dilutes a task-matched signal. The Schaefer-200 ensemble is also weaker and its CI includes zero.
- **Next lever:** pre-register a **task-matched frozen HCP→PIOP1 mapping** rather than a uniform all-7-task average (for example, workingmemory to HCP WM first, and select other task pairings using HCP-only cross-task validation, not PIOP1 labels), and/or extract more PIOP1 tasks (faces, gstroop, anticipation) to test whether task alignment raises transfer. Do not refit on PIOP1 and keep the 0.6802 record line and r = 0.68 bar unchanged.

## Files

- `experiments/exp32_external/KILL_RULE.md` — pre-registered gate, protocol, stop rule, and Amendment 1 (pushed before ensemble fit).
- `experiments/exp32_external/exp32_hcp_manifest.py` — reconstructs the 960-subject all-7-task cohort from the public behavioral table and signed S3 checks.
- `experiments/exp32_external/exp32_hcp_fit.py` — atlas build, S3 cope extraction, HCP 7-task ensemble fit/OOF/stack, frozen PIOP1 transfer, bootstrap/permutation/per-task evaluation.
- `experiments/results/exp32_external_results.json` — aggregate results and metadata (no subject rows, IDs, raw features, or credentials).
- `experiments/results/exp32_external_status.json` — experiment status summary.
- `experiments/exp32_external/exp32_external_site_update.py` — site section builder.
- `site/public/exp32_external_results.json` — aggregate JSON served with the site.

**Claim label repeated:** external transfer test on Raven's Standard Progressive Matrices raw score (`raven_score`); named intelligence measure, never an IQ record.
