# Experiment 28 — External transfer test on AOMIC-PIOP2 (ds002790), target Raven raw score

**Date:** 2027-01-01. **Status:** transfer test finished on one cohort. **Labels:** every model is a dead end. **No IQ record.** The bar stays r = 0.68 and the record line stays 0.6802.

Kill rule (amended by owner): full-scale IQ is required for any record claim. A named general-intelligence total may be used for a transfer test only, labelled by its target name and never called IQ. See `experiments/exp28_external/KILL_RULE.md`.

**Correction note (2027-01-02):** OpenNeuro metadata gives **ds002790 = AOMIC-PIOP2** and **ds002785 = AOMIC-PIOP1**. This experiment tested **ds002790**, not ds002785. Earlier text here called ds002790 "AOMIC-PIOP1"; that label was wrong and is fixed in this report. exp28 never tested ds002785 (AOMIC-PIOP1). All counts and results below are for ds002790 (AOMIC-PIOP2). exp28 stays a dead end for what it actually tested, and the record line stays 0.6802.

## 1. What passed the amended rule

| Cohort | Status |
|---|---|
| **ds002790 AOMIC-PIOP2** | PASS for a transfer test. CC0. 226 participants, 225 with `raven_score` (Raven's Standard Progressive Matrices raw score, mean 24.31 SD 4.83, range 13–35). fMRIPrep derivatives (fsaverage5 surface BOLD gifti + confounds) for restingstate plus workingmemory, stopsignal, emomatching. 217 usable subjects (9 excluded: 2 missing target/demographics, 7 missing a run or events). |
| **ds003097 AOMIC-ID1000** | NOT TESTED. The OpenNeuro derivatives and raw data contain only the moviewatching task (881 subjects in derivatives). There is no resting-state run and no second task in the release, so the exp25 fixed-parcel set (rest200, task200, task1000, stack) cannot be built. Recorded as a blocked check, not a failed model. |
| ds000030, NKI-RS-wide, ds001021, ds000221, HCP-Aging | Failed the earlier audit (no full-scale IQ column / no MNI derivatives / DUA / blocked). No new download. |

## 2. Recipe (same models as exp25; two noted differences)

- **Target:** Raven raw score (`raven_score`). This is a named intelligence total, **not full-scale IQ**. It is a transfer test only and cannot set a record.
- **Parcels:** Schaefer-2018 7-network **fsaverage5 surface** parcels at 200 (100 per hemisphere) and 1000 (500 per hemisphere), from the CBIG annotations. Parcel means of fMRIPrep fsaverage5 BOLD.
- **Rest:** confounds TSV (6 motion + derivatives, linear and quadratic trend) nuisance OLS; 0.01–0.08 Hz Butterworth bandpass; Fisher-z of 19,900 edges on Schaefer-200.
- **Tasks:** workingmemory, stopsignal, emomatching. Canonical-HRF regressors for each event condition with at least 3 trials; motion/trend nuisance; primary contrast is the mean beta across all modelled conditions (task > implicit baseline). Three contrast maps concatenated per scale: 600 features (200 scale) and 3,000 features (1,000 scale), each block row-z within subject.
- **No 86-contrast score:** three tasks only; the stack has three inputs (task200, task1000, rest200).
- **Within-cohort ceiling:** direct ridge on 23,500 concatenated row-z features (600 + 3,000 + 19,900).
- **Covariates:** age, sex and mean FD for the matching runs (task models: WM, stopsignal, emomatching FD; rest: rest FD; ceiling: all four).
- **Protocol:** 20 fresh subject-unique 6-fold splits (seeds 20270125 + 1000·rep), inner 4-fold tuning strictly inside each outer-training fold, 1,000-resample subject bootstrap (seed 20270126), paired fresh-seed intervals from the 20 per-repeat deltas. Pre-specified single-scale base: Schaefer-1000 task score.
- **Recipe differences from exp25:** surface parcels (not volume Schaefer parcels); task contrast is mean task-evoked activation (not a differential contrast). Both are noted limits.
- **Download:** lean only: fMRIPrep fsaverage5 gifti + confounds + raw BIDS events; about 15 GB, streamed one subject at a time and deleted after extraction. Per-subject parts saved; extraction log `PART [i/N] ok <s>`. 217 of 217 parts written, 0 missing; extraction runtime about 3.5 min on 6 workers.

## 3. Cohort counts (ds002790, n = 217)

Sex 93 M / 124 F; age mean 21.9 SD 1.76 y (range 18.25–25.75); Raven raw mean 24.31 SD 4.83 (range 13–35); mean FD rest 0.126, workingmemory 0.109, stopsignal 0.127, emomatching 0.126. All four runs present for every usable subject.

## 4. Results on ds002790 (n = 217, 20 fresh 6-fold splits)

Bar to compare: **r = 0.68 across any scan type.** Transfer test on Raven raw score — not an IQ record.

| Model | r [bootstrap 95% CI] | Repeat median r [2.5–97.5%] | R² | MAE (Raven pts) | Label |
|---|---|---|---|---|---|
| Within-cohort ceiling | 0.0401 [−0.0695, 0.1776] | 0.0297 [−0.0212, 0.0783] | −0.1160 | 4.088 | dead end |
| Stack rebuilt on ds002790 folds | −0.1519 [−0.2634, −0.0283] | −0.0891 [−0.1887, −0.0261] | −0.0116 | 3.980 | dead end (CI entirely below zero) |
| Schaefer-1000 task base | 0.0364 [−0.0753, 0.1636] | 0.0274 [−0.0564, 0.0887] | −0.0323 | 4.000 | dead end |
| Schaefer-200 task | 0.0441 [−0.0658, 0.1744] | 0.0493 [−0.0422, 0.0885] | −0.0276 | 3.997 | dead end |
| Schaefer-200 rest | 0.0113 [−0.1241, 0.1403] | 0.0238 [−0.0773, 0.0683] | −0.0331 | 3.994 | dead end |

Paired fresh-seed comparisons:

| Comparison | Median Δr [paired 95% interval] | Seeds first better | Excludes zero |
|---|---|---|---|
| Stack − Schaefer-1000 base | −0.1178 [−0.2063, −0.0469] | 0/20 | yes (stack worse) |
| Stack − Schaefer-200 task | −0.1176 [−0.2120, −0.0589] | 0/20 | yes (stack worse) |
| Stack − Schaefer-200 rest | −0.1003 [−0.1868, +0.0101] | 1/20 | no |
| Ceiling − stack | +0.1214 [+0.0211, +0.2204] | 20/20 | yes |
| Ceiling − Schaefer-1000 base | +0.0025 [−0.0725, +0.1012] | 12/20 | no |

Stack weights over 120 outer folds: median task200 0.000, task1000 0.000, rest200 0.000; intercept median 21.51; positive fractions task200 33.3%, task1000 13.3%, rest200 37.5%. The free intercept takes the cohort mean, so the stack predicts near the mean and tracks anti-correlated noise (r = −0.1519, CI below zero).

## 5. Record decision

- Rule: full-scale IQ is required for any record claim. This target is Raven raw score, so **this test cannot set the record**.
- External stack r = −0.1519, below the 0.68 bar; bootstrap CI [−0.2634, −0.0283] entirely below zero. Primary paired interval vs the Schaefer-1000 base excludes zero but is negative (stack worse).
- **Record line:** 0.6802 (HCP Young Adult, n = 960), unchanged.
- **Labels:** all five models are dead ends on this transfer target.

## 6. Limits

- **Not IQ.** Raven raw score (range 13–35, SD 4.83 in young adults aged 18–26) is a narrow named intelligence total. The r values are not comparable to a full-scale IQ record and cannot support an IQ claim.
- **Surface parcels at fsaverage5** (10,242 vertices per hemisphere): the 1,000-parcel scale has about 10 vertices per parcel, which is coarse compared with the 2 mm volume Schaefer parcels in exp25.
- **Task contrast** is mean task-evoked activation across conditions, not a differential contrast.
- **One site, young healthy sample**, three tasks; no 86-contrast score and no multi-site breakdown.
- Paired intervals are split-design intervals over 20 fresh seeds; the bootstrap covers subject sampling conditional on these folds.

## 7. What would still be needed for a record

An openly licensed cohort with at least 200 usable subjects, a **full-scale IQ** column (for example WASI/WAIS FSIQ), and MNI-space preprocessed BOLD for rest plus tasks. None of the audited cohorts meets that yet.

## Files

- `experiments/exp28_external/KILL_RULE.md` — amended rule.
- `experiments/exp28_external/exp28_external_prepare.py` — lean extraction (gifti + confounds + events, per-subject parts).
- `experiments/exp28_external/exp28_external_run.py` — exp25-style fixed-parcel models and protocol.
- `experiments/exp28_external/exp28_external_audit.py` — HTTP audit from the first stage.
- `experiments/results/exp28_external_results.json` — aggregate results only (no subject rows or ids).
- `experiments/results/exp28_external_audit.json` — audit record.
