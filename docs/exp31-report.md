# Experiment 31 — external transfer test on OpenNeuro ds002785 (AOMIC-PIOP1)

**Label:** external transfer test on Raven's Standard Progressive Matrices raw score (`raven_score`), a named intelligence measure. **Never an IQ record.** The HCP record line is unchanged at **0.6802 (HCP Young Adult, n = 960, within-cohort seven-input stack)**; the bar is **r = 0.68** across any scan type.

**Status:** finished · **transfer test ran** · **result: dead end** (primary bootstrap 95% CI includes zero) · site deployed · aggregate-only files.

## Result summary

The pre-specified primary model is the frozen **Schaefer-1000** task-general HCP model applied to the saved ds002785 task activation maps with no refit and no PIOP1-fitted scaling. In the transfer cohort (n = 205 with usable emomatching + workingmemory runs and a Raven score), the primary correlation is:

- **Schaefer-1000 task score: r = −0.0714, bootstrap 95% CI [−0.2041, +0.0602]** (1,000 subject resamples, seed 20270126)
- Permutation null (1,000 label permutations, seed 20270127, same predictions): mean r = +0.0002, SD = 0.0698, 2.5–97.5% [−0.1370, +0.1396], 95th percentile = 0.1170; |r_null| ≥ |r_obs| in 303/1,000 draws, two-sided p = 0.3037.
- Schaefer-200 task score: r = −0.0723 [−0.2046, +0.0609]; permutation null mean = +0.0002, SD = 0.0696, p = 0.3007.
- Task-only NNLS stack: both HCP-OOF stack weights fitted to zero (w200 = 0, w1000 = 0, intercept = 110.1172), so the frozen stack is a constant predictor (r defined as 0.0, 95% CI [0, 0], p = 1.0). It is not a fitted predictor for this cohort.

**Verdict: DEAD END.** The kill rule says dead end if the primary bootstrap 95% CI includes zero; it does. The line of work (this HCP-frozen activation-map transfer to ds002785 under the available public HCP training source) is a **dead end**. The record stays 0.6802.

## Table — exp31 transfer result with the record line and bar

| Row | n | r | bootstrap 95% CI (r) | permutation p (two-sided) | Note |
|---|---:|---:|---|---:|---|
| **HCP record line** | 960 (HCP-YA) | **0.6802** | 0.6706–0.6853 (record line CI) | — | HCP Young Adult, within-cohort seven-input stack; unchanged |
| **Bar to beat** | — | **0.68** | — | — | across any scan type; at or below is a tie or replication, not an improvement |
| **exp31 primary: Schaefer-1000 task score** | 205 | **−0.0714** | [−0.2041, +0.0602] | 0.3037 | pre-specified primary; frozen HCP task-general model |
| exp31: Schaefer-200 task score | 205 | −0.0723 | [−0.2046, +0.0609] | 0.3007 | frozen HCP task-general model |
| exp31: task-only NNLS stack | 205 | 0.0000 | [0.0000, 0.0000] | 1.0000 | constant predictor: both HCP-OOF NNLS weights were 0 |
| **Per task: emomatching, Schaefer-1000** | 205 | −0.0783 | [−0.2083, +0.0513] | 0.2577 | single-task prediction |
| **Per task: workingmemory, Schaefer-1000** | 205 | −0.0641 | [−0.2018, +0.0700] | 0.3536 | single-task prediction |
| Per task: emomatching, Schaefer-200 | 205 | −0.0741 | [−0.2063, +0.0586] | 0.2857 | single-task prediction |
| Per task: workingmemory, Schaefer-200 | 205 | −0.0705 | [−0.2041, +0.0629] | 0.3077 | single-task prediction |
| Per task: emomatching, stack | 205 | 0.0000 | [0.0000, 0.0000] | 1.0000 | constant predictor |
| Per task: workingmemory, stack | 205 | 0.0000 | [0.0000, 0.0000] | 1.0000 | constant predictor |

Raven raw score in the transfer cohort: mean 24.66, SD 4.73, range 12–35. Predictions are on the HCP `CogTotalComp_AgeAdj` scale (mean ≈ 107–110), so r² and MAE against Raven raw points are not interpretable and are omitted; Pearson r is the transfer statistic. The task score is the mean of the two per-task predictions for each subject.

## Gate counts and extracted PIOP1 features

Gate rule: at least 200 subjects with 2+ usable task runs (fsaverage5 gifti L+R + confounds + per-subject events) and a Raven score. Resting state is excluded (no events).

| Gate / coverage count | n |
|---|---:|
| Participant rows | 216 |
| With Raven score | 215 |
| With Raven + complete age/sex | 208 |
| **Gate subjects (2+ usable tasks + events + Raven)** | **208** |
| Usable + events + Raven: anticipation | 202 |
| Usable + events + Raven: emomatching | 207 |
| Usable + events + Raven: faces | 202 |
| Usable + events + Raven: gstroop | 204 |
| Usable + events + Raven: workingmemory | 206 |
| Usable + events + Raven: restingstate | 0 (no events) |

Chosen gate-clearing pair: **emomatching + workingmemory** (5.475 GB gifti/confounds/events; cheapest pair clearing 200). Extraction: **205/205 subjects**, 0 missing parts, 77.6 s, TR 2.0 s; emomatching 2 conditions, workingmemory 3; mean FD 0.121 and 0.138. Raw files were deleted after extraction; per-subject parts and features stay outside git in `~/hcp_cache/exp31_external`. The transfer cohort has 205 subjects with Raven; 198 have complete age/sex and **7 are missing age and sex**. Missing age/sex were replaced with the HCP training mean covariate profile (age 29.68, sex 0.5) before applying the frozen model, per the pre-specified HCP-mean covariate rule.

Saved features: Schaefer-2018 7-network fsaverage5 surface parcels at **200** (100 per hemisphere) and **1000** (500 per hemisphere); per task, the parcel-level contrast map is the mean beta across modelled event conditions with ≥3 trials (task > implicit baseline), canonical-HRFs and motion/trend nuisance on parcel time series.

## HCP training side — what was actually used

### 1. Signed BALSA S3: not available in this session

The credentials from the previous turn were not reachable in this session: no key file existed at `~/hcp-s3.txt`, no HCP/AWS secret was present in the command environment, and no credential record was found in the session history. No signed request was made, no key was written or printed, and unsigned requests to `hcp-openaccess.s3.amazonaws.com` returned HTTP 403. This path could not be used.

### 2. Public LLNL/UCSD connectome archive: located, but not applicable to these features

The exp26 public recipe and its commit history point to the LLNL/UCSD release **“Derived Products from HCP-YA fMRI”** (Tipnis et al., 2022; DOI 10.6075/J0C24WMW; object `https://library.ucsd.edu/dc/object/bb59818382`). The Schaefer-200 non-GSR connectome component is `_2_1.tbz2` (2.33 GB): `https://library.ucsd.edu/dc/object/bb59818382/_2_1.tbz2/download`. The release contains timeseries and correlation connectome edge vectors (GSR and non-GSR), from **Schaefer 100 to 900 parcels only**; there is **no Schaefer-1000 component**, and it contains no task activation maps. A model fitted to 19,900 task-FC edges at Schaefer-200 cannot be applied to the saved 200- or 1000-parcel activation-map features, and the archive cannot yield the requested 1000-parcel model. It was therefore not used for the fit.

### 3. Public HCP task activation source used: Functional Fusion HCP unrelated-100 task beta release

To complete the HCP fit without the S3 credentials, the HCP training side came from the public **Functional Fusion HCP unrelated-100 task beta release** (Zenodo record 16903949; README/dataset_description state CC0; Zenodo record metadata lists CC-BY-4.0). This is a real HCP Young Adult task release, not a substitute cohort:

- **50 HCP subjects** (25 male / 25 female; HCP age-band midpoint mean 29.68, SD 3.66); all 50 zip files were downloaded to `~/hcp_cache/exp31_hcpur100` (outside git) and processed. **No 400-subject fixed random subsample was possible** because this public HCP task release contains only 50 subjects; all 50 (the full available release) were used rather than subsampling. No full-cohort 960-subject run exists in this environment.
- **24 condition beta maps** across the 7 HCP tasks (EMOTION, GAMBLING, LANGUAGE, MOTOR, RELATIONAL, SOCIAL, WM). The two run halves were averaged per condition; the 7 HCP task contrasts were then built with the HCP stack contrast definitions: wm 2BK−0BK, relational REL−MATCH, social TOM−RANDOM, motor AVG−CUE, language STORY−MATH, emotion FACES−SHAPES, gambling REWARD−PUNISH. This gives **350 subject-contrast rows per scale** (50 subjects × 7 contrasts).
- Maps are MNI 2 mm beta volumes, parcellated with the CBIG Schaefer-2018 7-network MNI152 2 mm atlases at **200** and **1000** parcels. The saved ds002785 features are fsaverage5 surface parcel means; the frozen HCP weights are applied by matching parcel label order (labels 1–200 or 1–1000, left then right hemisphere; volume atlas verified as left 1–N/2, right N/2+1–N). This volume-atlas-to-surface-feature application is a recipe deviation.
- Target: HCP `CogTotalComp_AgeAdj` (mean 110.12, SD 17.23 in these 50). Covariates: age (HCP band midpoint) and sex. The HCPur100 release has no task-motion regressors, so **mean FD could not be a covariate** in the HCP fit; PIOP1 FD exists in the saved features but is not used in the frozen model.
- Model recipe (same ridge recipe as the HCP stack): row-z feature block, training-fold covariate residualisation, training standardisation, linear ridge, inner 4-fold subject-unique alpha tuning, covariate add-back. In the full HCP fits, alpha selected at the grid maximum (100,000) at both scales; HCP inner r = −0.390 (200) and −0.384 (1000). HCP-only 5-fold × 5-repeat subject-unique OOF diagnostics were also negative: **r = −0.189 (Schaefer-200), −0.185 (Schaefer-1000)**; the NNLS stack fitted on those OOF scores gave weights 0 and 0. The public 50-subject HCP fit therefore shows no task-score skill on its own target. The small 50-subject HCP sample, volume-vs-surface feature mismatch and absence of motion covariates are major limits on this test.

### 4. Frozen transfer protocol

No model was refit on ds002785 and no scaling was fitted on PIOP1. The only per-subject operation on the saved PIOP1 features is within-subject row-z of each task activation vector (same transformation as in training). Frozen HCP feature means/SDs, covariate residualisation, ridge weights, covariate coefficients and HCP-OOF NNLS stack weights were applied unchanged. Primary model was fixed before the transfer run: Schaefer-1000 task score. Bootstrap CI: 1,000 subject resamples, seed 20270126. Permutation null: 1,000 label permutations, seed 20270127, same predictions, two-sided p.

## Interpretation

- The pre-specified primary transfer correlation is essentially zero and its bootstrap 95% CI includes zero, with permutation p = 0.304. Under the kill rule this is a **dead end**, not a tie or a replication.
- The HCP-side fit itself had negative OOF correlation and selected maximum ridge shrinkage in the 50-subject public release, so the null transfer is consistent with a weak training fit rather than evidence that HCP task maps in general cannot transfer. The test is still the honest outcome of the pre-specified recipe with the available HCP training source.
- The HCP record line remains **0.6802**; the exp31 result does not approach the r = 0.68 bar and cannot set an IQ record regardless, because the target is Raven raw score, not full-scale IQ.
- What would make the planned test informative: access to the real HCP task cope maps with the lab's 960-subject surface stack at Schaefer-200 and Schaefer-1000 (including task-motion covariates), or a larger public HCP task activation release at both scales. That would remove the main deviations (50 subjects, volume atlas applied to surface features, no motion covariate).

## Files

- `experiments/exp31_external/KILL_RULE.md` — fixed gate, protocol, stop rule and 2027-01-02 amendment for the public HCP fallback.
- `experiments/exp31_external/exp31_external_audit.py`, `experiments/results/exp31_external_audit.json` — gate and pair audit.
- `experiments/exp31_external/exp31_external_prepare.py`, `experiments/results/exp31_external_features_meta.json` — ds002785 PIOP1 extraction metadata.
- `experiments/exp31_external/exp31_hcp_fit.py` — HCPur100 extraction, HCP task-general ridge fits, HCP OOF stack, frozen PIOP1 transfer, bootstrap/permutation/per-task evaluation.
- `experiments/results/exp31_external_results.json` — aggregate transfer results (no subject rows or IDs).
- `experiments/results/exp31_external_status.json` — experiment status summary.
- `experiments/exp31_external/exp31_external_site_update.py` — site section builder.

**Claim label repeated:** external transfer test on Raven's Standard Progressive Matrices raw score (`raven_score`); named intelligence measure, never an IQ record.
