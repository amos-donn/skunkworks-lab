# Experiment 39 — AOMIC-ID1000 ds003097 passive movie pilot (IST total intelligence)

**Label: pilot.** All three pre-registered gates passed at Schaefer-200 and Schaefer-1000, so the frozen lab ridge recipe ran against **IST total intelligence** (`IST_intelligence_total`, not WAIS full-scale IQ). Primary Schaefer-1000 out-of-fold **r = 0.2398** (bootstrap 95% CI [0.1662, 0.3144], permutation p = 0.001); secondary Schaefer-200 **r = 0.2274** [0.1532, 0.2998]. This is below the **0.6802** record and the **0.68** bar. By the pre-registered numeric rule the label is pilot; the record line and bar are unchanged. No task decoding claim is made.

**Status:** finished · pre-registered and pushed before any dataset-file download (`experiments/exp39_id1000/KILL_RULE.md`, commit `2d2a5805e092ec3320fd26d4744b417581a9d3e3`) · 879/881 surface-complete participants with non-missing IST total intelligence extracted · gates passed at both atlases · frozen IQ fit ran · report/status/JSON pushed · production site deployed and verified · aggregate-only files.

## Pre-registration and small file set

The kill rule was written and pushed at commit `2d2a5805e092ec3320fd26d4744b417581a9d3e3` (blob `0d76aac82eecedc29d2d1107ae94a72d9a8d3d1b`) before any ds003097 data file was downloaded. Thresholds are the same as exp36–exp38 and were not relaxed.

- **Dataset:** OpenNeuro ds003097 v1.2.1 AOMIC-ID1000 (CC0). S3 metadata shows 928 participants, 926 with non-missing `IST_intelligence_total`, and 881 with complete fMRIPrep movie fsaverage5 files.
- **File set taken:** for each of the 879 eligible participants (non-missing IST total intelligence + complete movie surface files), only three files were streamed: `sub-XXXX_task-moviewatching_space-fsaverage5_hemi-L.func.gii`, `sub-XXXX_task-moviewatching_space-fsaverage5_hemi-R.func.gii`, and `sub-XXXX_task-moviewatching_desc-confounds_regressors.tsv`. Each subject was downloaded, reduced to parcel-level parts, and the raw files were deleted. No raw BOLD, T1w, MNI volume, DWI, stimuli, or other fMRIPrep derivatives were pulled.
- **Why this set:** fMRIPrep already provides motion-corrected, surface-mapped BOLD on fsaverage5, the same surface and Schaefer-2018 parcel space as exp37 PIOP1. These three files are sufficient for movie-run parcel time series, first/second-half beta maps, confound regression and mean FD. The streamed subset is about **23.05 GB decimal** (881 surface subjects, mean about 26.3 MB per subject), not the ~90 GB full dataset. All 879 have 290 volumes, 200/200 Schaefer-200 parcels and 998/998 common Schaefer-1000 parcels present; 0 extraction failures.

## Controls and gates

| Control | Schaefer-200 | Schaefer-1000 | Pre-registered threshold | Pass? |
|---|---:|---:|---|---|
| True split-half pooled mean r [bootstrap 95% CI] | **0.9998 [0.9998, 0.9998]** | **0.9998 [0.9998, 0.9998]** | pooled mean ≥ 0.50, CI lower > 0.30, task mean ≥ 0.30 | Yes at both scales |
| Movie-locked ISC mean r [95% CI] | **0.1549 [0.1508, 0.1593]** | **0.1523 [0.1486, 0.1561]** | mean r ≥ 0.10, CI lower > 0.05 | Yes at both scales |
| Motion predictability mean abs r (signed r) | **0.1478 (0.1478)** | **0.1666 (0.1666)** | mean abs r < 0.50 | Yes at both scales |
| Motion-adjusted ISC mean r [95% CI] | **0.7204 [0.6813, 0.7519]** | **0.7218 [0.6828, 0.7531]** | mean r ≥ 0.10, CI lower > 0.05 | Yes at both scales |
| All three controls | **True** | **True** | all three pass at both scales | **GATES_PASS** |

- **True split-half:** one passive movie run per subject (290 volumes, TR 2.2 s), no repeats. Half A is the first `floor(T/2)=145` volumes and half B is the remaining 145 volumes. Each half-run map comes from a per-parcel OLS design `[h1, h2, 6 motion, 6 motion first differences, centered linear, centered quadratic]`. The split-half value is the Pearson r across parcels between the half-A and half-B raw beta maps per subject, averaged across subjects on the Fisher-z scale with 1,000-subject bootstrap seed 20270126. Per-subject r SD is 0.00037 (200) and 0.00043 (1000); minimum 0.9913 (200) and 0.9904 (1000).
- **Positive control chosen for a passive paradigm:** movie-locked leave-one-subject-out intersubject correlation (ISC) after nuisance regression. The movie has no task conditions or scene labels: the root events file has only `onset_movie` and `end_movie`. Condition or task decoding is therefore impossible and is not attempted. ISC tests shared time-locked BOLD signal across subjects watching the same continuous movie, which is the standard naturalistic positive control. It passes with mean r about 0.15 at both atlases. There are 0 invalid subject-parcel series at 200 and 5 at 1000 (out of 879×998).
- **Motion control:** mean FD is 0.1778 mm (median 0.1517, range 0.0421–1.4384). The row-z full movie feature predicts z-scored mean FD with ridge alpha 1000, 5-fold × 5-repeat subject-grouped folds seed 20270125; mean abs r is 0.148 (200) and 0.167 (1000), below 0.50. Motion-adjusted ISC residualises the nuisance-residual time series on intercept + z-scored mean FD across subjects at each parcel and movie time; it passes strongly (0.720/0.722).

**Important caveat on split-half:** the pre-registered split-half gate passed near ceiling (r = 0.9998), because both half-run maps share the same spatial baseline pattern of the mean movie response; this is a property of mean-level half betas, not strong evidence of independent temporal reliability. The protocol was fixed before the run and was not changed after seeing the data. The passive ISC positive control and the frozen IQ fit do not depend on the split-half value. The gate result is reported as pre-registered; the caveat is stated plainly.

## Frozen recipe and IST total intelligence fit

Gate rule fixed before the run: split-half or ISC positive control fails at either atlas → `GATE_FAIL`/stop/dead end, no IQ fit; all pass but motion fails → `NUISANCE_TIE`/stop; all pass → frozen IQ fit. All passed, so the fit ran.

- **Target:** `IST_intelligence_total` (IST total intelligence), n = 879, mean 200.45, SD 40.69, range 68–296. This is not WAIS full-scale IQ.
- **Recipe:** row-z full movie feature (mean of half-A and half-B maps); features and target residualised on age, sex (male=1, female=0) and mean FD within each training fold; training-fold standardisation; inner 4-fold subject-unique alpha tuning on `[0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]`; covariates added back; outer 5-fold × 5-repeat subject-grouped CV seed 20270125; per-subject OOF mean over repeats; bootstrap 1,000 subject resamples seed 20270126; permutation 1,000 labels seed 20270127. Primary scale Schaefer-1000; secondary Schaefer-200.

| Atlas | n | OOF r [bootstrap 95% CI] | Permutation p (2-sided) | r by repeat | Alpha median (counts) |
|---|---:|---:|---:|---|---|
| **Schaefer-1000 (primary)** | 879 | **0.2398 [0.1662, 0.3144]** | 0.000999 | 0.2265, 0.2324, 0.2356, 0.2270, 0.2501 | 10000 (10000×24, 100000×1) |
| Schaefer-200 (secondary) | 879 | 0.2274 [0.1532, 0.2998] | 0.000999 | 0.1994, 0.2071, 0.2272, 0.2118, 0.2271 | 1000 (1000×13, 10000×11, 100000×1) |

- OOF predictions are strongly shrunk: predicted SD 10.37 (1000) and 10.60 (200) vs target SD 40.66; this is expected when regularisation is high and the feature signal is weak. The high selected alphas (median 10000 at 1000) point the same way.
- The permutation null (1,000 label permutations) has mean r about 0 and SD 0.034 at both scales; no null draw reached the observed r, so p = 0.000999 is the minimum possible with 1,000 permutations.
- **Comparison to record and bar:** primary Schaefer-1000 r = 0.2398 is **0.4404 below 0.6802** and **0.4402 below the 0.68 bar**. Record rule (`r > 0.6802` AND CI lower > 0.68) is not met; bar is not met. Pre-registered label: **pilot**. Record line stays **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack) and the bar stays **0.68**.

## Interpretation

On this passive movie cohort the pipeline yields a small, statistically nonzero association with IST total intelligence (r about 0.24, CI excludes 0), but it is far from the pre-registered record bar. The result is a **pilot** on a passive cohort in a different atlas space, with a different target (IST total intelligence, not WAIS full-scale IQ), one run per subject, and no repeats. The ISC positive control confirms shared movie-locked signal at the group level. The near-ceiling split-half is a weak reliability check and should not be read as strong temporal reliability. No task decoding is claimed. No threshold was relaxed. The record line and bar are unchanged.

## Files

- `experiments/exp39_id1000/KILL_RULE.md` — pre-registered eligibility, file set, split-half, ISC positive control, motion control, thresholds, gate/stop rule, frozen IQ recipe, labels (commit `2d2a5805`).
- `experiments/exp39_id1000/exp39_extract.py` — S3 manifest, streaming extraction of three files per subject, parcel-level half maps and residuals, raw deletion, QC.
- `experiments/exp39_id1000/exp39_controls.py` — split-half, movie-locked LOO ISC, motion predictability, motion-adjusted ISC; writes results JSON.
- `experiments/exp39_id1000/exp39_iq_fit.py` — pre-registered conditional frozen ridge fit; ran because gates passed.
- `experiments/results/exp39_id1000_results.json` — aggregate results, controls, IQ fit, decision.
- `experiments/results/exp39_id1000_status.json` — status summary.
- `experiments/exp39_id1000/exp39_id1000_site_update.py` — site section builder.
- `site/public/exp39_id1000_results.json` — aggregate JSON served with the site.

**Claim label repeated:** passive movie pilot on ds003097; pre-registered pilot rule (primary OOF r < 0.68) on IST total intelligence; record 0.6802 and bar 0.68 unchanged.
