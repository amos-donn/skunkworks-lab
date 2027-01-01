# Experiment 25 — External cohort audit and fixed-parcel test on ds004796

**Date:** 2027-01-01. **Status:** complete. **Label:** dead end.
**Bar to beat:** r = 0.68 across any scan type. **Record line:** 0.6802 (HCP Young Adult, n = 960), unchanged.
**Aggregate-only JSON:** `experiments/results/exp25_external_results.json` (no subject rows, ids or raw images).

## 1. Cohort audit

| Cohort | N usable | Score and scale | Rest coverage | Task coverage | Raw size needed | Feasible |
|---|---|---|---|---|---|---|
| **ds007286** YaleNeuroConnect (CC0) | 403 | WAIS-IV subtest scaled scores (mean 10, SD 3) and WASI-II T-scores (mean 50, SD 10); no full-scale IQ | 409/410 have 2 runs | 6 tasks; nBack 410/410 | rest 442.4 GB; rest + nBack 664.1 GB; all 1,770.9 GB | **NO** — needs raw BOLD; derivatives use Shen-268/368, not Schaefer-200/1000 |
| **ds005237** Transdiagnostic Connectome Project (CC0) | 196 | TMB Matrix Reasoning raw 4–34 (two versions); Stroop accuracy for 216 | 4 runs; 230/241 have all 4 | Stroop 2 runs + Faces/Shapes 1 run; 207/241 have all 7 | 837.5 GB for 196 usable; 999.8 GB for all 241 | **NO** — needs raw BOLD; derivatives use a 434-region atlas, not Schaefer-200/1000 |
| **ds004796** PEARL-Neuro (CC0) | 69 | Raven's Progressive Matrices (RPM) total raw score; mean 53.13, SD 4.14, range 43–60 | 2 runs each (138 runs, 70.2 GB) | Sternberg 2 runs + MSIT 2 runs (276 runs, 106.2 GB); events for all | 176.43 GB | **YES** — streamed run by run |

Chosen cohort: **ds004796** (one site, 3T Siemens Prisma Fit). Age 55.57 ± 3.12 years (range 50–63); sex 35 M / 34 F; 69 of 79 second-phase participants have fMRI. Raw images were deleted after extraction and are not in git.

## 2. Features and protocol

- Fixed Schaefer-2018 7-network parcels at 200 and 1000, resampled to each native EPI grid.
- Rest: Schaefer-200 Fisher-z edges (19,900), AP/PA averaged, nuisance regression and 0.01–0.08 Hz bandpass.
- Task: MSIT FS > 00 and Sternberg high > low contrast betas, AP/PA averaged; two contrast maps concatenated per scale (400 and 2,000 features).
- No 86-contrast score: ds004796 has only two tasks. The stack has three inputs: task200, task1000, rest200.
- Pre-specified single-scale base: Schaefer-1000 task score.
- Within-cohort ceiling: direct ridge on 22,300 concatenated parcel features.
- Covariates: age, sex and mean FD for the matching runs.
- 20 fresh subject-unique 6-fold splits (seeds 20270125 + 1000·rep); inner 4-fold tuning inside each outer-training fold; 1,000-resample subject bootstrap; paired fresh-seed intervals from the 20 per-repeat deltas.
- QC: 69/69 assembled, 0 missing parts; all parcels present for all subjects; 0 bad-motion volumes; mean FD rest 0.208, MSIT 0.231, Sternberg 0.226; extraction runtime 31,691 s.

## 3. Results (n = 69)

| Model | r [bootstrap 95% CI] | Repeat median r [2.5–97.5%] | R² | MAE (RPM pts) | Label |
|---|---|---|---|---|---|
| Within-cohort ceiling | 0.0383 [−0.1691, 0.2563] | 0.0325 [−0.0844, 0.1594] | −0.2595 | 3.876 | dead end |
| Stack rebuilt on ds004796 folds | −0.1610 [−0.3493, 0.0638] | −0.1102 [−0.2723, 0.0469] | −0.0669 | 3.650 | dead end |
| Schaefer-1000 task base | 0.0733 [−0.2194, 0.3513] | 0.0604 [−0.1613, 0.1831] | −0.1864 | 3.686 | dead end |
| Schaefer-200 task | 0.1193 [−0.1516, 0.4000] | 0.1004 [−0.0800, 0.2194] | −0.1046 | 3.587 | dead end |
| Schaefer-200 rest | 0.0980 [−0.1285, 0.3164] | 0.0868 [−0.0267, 0.2109] | −0.1163 | 3.665 | dead end |

Paired fresh-seed comparisons:

| Comparison | Median Δr [paired 95% interval] | Seeds first better | Excludes zero |
|---|---|---|---|
| Stack − Schaefer-1000 base | −0.1591 [−0.3247, +0.0664] | 1/20 | no |
| Stack − Schaefer-200 task | −0.1960 [−0.3475, −0.0193] | 1/20 | yes (stack worse) |
| Stack − Schaefer-200 rest | −0.1823 [−0.3321, −0.0556] | 0/20 | yes (stack worse) |
| Ceiling − stack | +0.1333 [+0.0077, +0.3330] | 19/20 | yes |
| Ceiling − Schaefer-1000 base | −0.0401 [−0.1550, +0.1521] | 8/20 | no |

Stack weights over 120 outer folds: median task200 0.000, task1000 0.000, rest200 0.071; intercept median 44.42; positive fraction task200 29.2%, task1000 25.0%, rest200 67.5%. The free intercept absorbs most of the variance, so the stack predicts near the cohort mean (SD 0.59 vs target SD 4.11).

## 4. Record decision

- Rule: set the record only if a fresh-seed paired interval excludes zero on an external cohort. The interval must be positive, and the external r must be above the 0.68 bar across any scan type.
- External stack r = −0.1610, below 0.68; paired interval vs the single-scale base includes zero.
- **Record set: NO.** Record line stays 0.6802 (HCP Young Adult, n = 960).
- Every ds004796 model is a **dead end**: r is near zero and every bootstrap CI includes zero.

## 5. Limits and owner needs

- One site, healthy middle-aged sample, narrow RPM range (43–60, SD 4.14); r is attenuated compared with a broad IQ scale.
- Two tasks only; no 86-contrast score and no multi-site breakdown.
- Compact preprocessing: raw BOLD only, affine EPI-to-MNI registration, rigid motion correction, parcel means; no T1w, aCompCor, slice-timing correction or smoothing.
- To strengthen external validity, a larger open cohort with preprocessed MNI BOLD, more than one site, full-scale IQ and a seven-task battery is needed for a weight-level zero-shot test.
