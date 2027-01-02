# Experiment 31 kill rule — task-only external transfer on AOMIC-PIOP1 (ds002785), target Raven raw score

Date written: 2027-01-02, before any BOLD download for exp31.

## Record correction (done first)
OpenNeuro `dataset_description.json`: **ds002785 = AOMIC-PIOP1** and **ds002790 = AOMIC-PIOP2**. exp28 tested **ds002790** but its report called it "AOMIC-PIOP1". That label is corrected in `docs/exp28-report.md`; exp28 stays a dead end for what it actually tested. **ds002785 (AOMIC-PIOP1) was never tested.** exp31 tests ds002785.

## Claim type
- External transfer test on a **named intelligence measure**: Raven's Standard Progressive Matrices raw score (`raven_score`). It is labelled by that name, never called IQ, and cannot set an IQ record.
- Full-scale IQ is required for any record claim. Bar: **r = 0.68** across any scan type. Record line stays **0.6802** (HCP Young Adult, n = 960), unchanged.

## Gate
Before download (metadata) and again after extraction, ds002785 passes only if at least **200 subjects** have:
1. **2+ usable task derivatives with events:** for each of at least two non-rest tasks, fMRIPrep fsaverage5 surface BOLD (left and right hemisphere gifti) + confound regressors TSV + a per-subject BIDS `_events.tsv` file; and
2. **Raven score:** `raven_score` present as a per-subject number in `participants.tsv`.
Age and sex are model covariates. Seven participants in the gate set have `age` blank and `sex` = `n/a`; the pre-specified covariate rule is to keep them in the test and set their covariates to the HCP training-mean profile (no PIOP1-derived covariate statistic). Report both the gate n and the complete-covariate n.
If the gate fails: **stop**, report counts, and do not run a model.

**Metadata audit result (before download, `experiments/results/exp31_external_audit.json`):** 216 participant rows; 215 with `raven_score`; **208 subjects with 2+ usable task runs + events + Raven** (gate passes, >= 200). Per-task usable+Raven: anticipation 202, emomatching 207, faces 202, gstroop 204, workingmemory 206. Cheapest gate-clearing pair: **emomatching + workingmemory, 5.475 GB, n = 205 with Raven (198 with complete age/sex)**; next cheapest anticipation+emomatching 6.066 GB, n = 201. The seven subjects with missing age/sex stay in the test under the HCP-mean covariate rule above.

## Download rule
- Cheapest sufficient set only: the two non-rest task runs with the smallest total GB (gifti L+R + confounds + events) whose subject pair still clears the 200 gate. Chosen pair: **emomatching + workingmemory (5.475 GB)**.
- Add more tasks only if the first two pass the gate and hours allow.
- Log every subject; save one part per subject so a stop loses nothing.
- Do not commit image data, subject rows or subject IDs.

## Model and protocol (fixed before download)
- **Task-only.** No resting-state features. Target for the transfer test: `raven_score`.
- **Features:** Schaefer-2018 7-network fsaverage5 surface parcels at **200** (100 per hemisphere) and **1000** (500 per hemisphere). For each task, a parcel-level contrast map = mean beta across all modelled event conditions with at least 3 trials (task > implicit baseline), using the exp28 task GLM (canonical HRF, motion + linear/quadratic trend nuisance).
- **HCP fit:** fit the task models the same way as the HCP stack at Schaefer-200 and Schaefer-1000, on HCP Young Adult (target `CogTotalComp_AgeAdj`), with HCP rows pooled across the 7 HCP task contrasts at each scale (features = parcel activation map of one task contrast; covariates = age, sex, task motion; ridge recipe: row-z feature block, training-fold covariate residualisation, training standardisation, inner 4-fold subject-unique alpha tuning, covariate add-back). PIOP1 tasks differ from the HCP 7-task battery, so a 7-task concatenated HCP vector cannot be applied; the frozen task-general HCP model at each scale is the zero-shot transfer form.
- **No refitting and no scaling fitted on PIOP1:** freeze HCP feature means/SDs, covariate coefficients, ridge weights and HCP OOF NNLS stack weights; apply to ds002785 unchanged. The only per-subject operation on PIOP1 is the same within-subject row-z of each task contrast block used in training. No PIOP1 cohort mean, SD, alpha, calibration or weights enter the fit.
- **Models:** Schaefer-200 task score, Schaefer-1000 task score, and a task-only stack (NNLS of the two scale scores; weights fitted on HCP OOF only). Pre-specified primary = Schaefer-1000 task score (same single-scale base as exp25/exp28).
- **Statistics:** Pearson r against `raven_score`; 1,000-resample subject bootstrap 95% CI (seed 20270126); 1,000-permutation null (seed 20270127, labels permuted, same predictions); per-task breakdown (each task alone and the chosen pair). Put the r = 0.68 bar and the 0.6802 record line in the same table.
- **Labels:** dead end if the bootstrap 95% CI includes zero; tie or replication if r <= 0.68 with CI above zero; above the bar if r > 0.68 (still not an IQ record).

## Stop rule
- If HCP training features/target are not available in the environment, stop before the transfer test and report the blocker; do not substitute a different training cohort or refit on ds002785.
- Do not deploy the site unless a result finishes.

## Amendment 2027-01-02 — HCP fit completed from public HCP task release
- The user directed that the HCP fit be completed and not treated as blocked. Signed BALSA S3 could not be used because no credential file, environment secret or credential record was reachable in this session. The public LLNL/UCSD connectome archive named by the exp26 recipe was located (`https://library.ucsd.edu/dc/object/bb59818382/_2_1.tbz2`, Schaefer-200 non-GSR connectomes) but it covers Schaefer 100-900 only and stores task-FC edge vectors, so it cannot train or apply the saved Schaefer-200/1000 activation-map features.
- HCP training side used: public Functional Fusion HCP unrelated-100 task beta release (Zenodo 16903949; 50 HCP subjects, 24 condition betas across 7 tasks, two run halves averaged, 7 HCP task contrasts per subject built with the HCP stack contrast definitions, MNI 2 mm beta volumes parcellated with CBIG Schaefer-2018 MNI152 2 mm atlases at 200 and 1000). Target `CogTotalComp_AgeAdj`; covariates age (HCP band midpoint) and sex only (no task-motion regressors in this release). No 400-subject fixed random subsample was possible because this public release has only 50 subjects; all 50 subjects (350 subject-contrast rows per scale) were used.
- Fixed protocol otherwise unchanged: task-general ridge recipe per scale (row-z features, training-fold covariate residualisation, training standardisation, inner 4-fold subject-unique alpha tuning, covariate add-back); HCP-only OOF NNLS stack; frozen application to saved ds002785 features with no refit and no PIOP1-fitted scaling; only within-subject row-z on PIOP1; missing age/sex (7 subjects) replaced by the HCP mean covariate profile; primary = Schaefer-1000 task score; bootstrap seed 20270126, permutation seed 20270127.
- Outcome: primary r = -0.0714, bootstrap 95% CI [-0.2041, +0.0602], permutation p = 0.3037; verdict dead end under the rule above. Record line unchanged at 0.6802. Details and deviations in `docs/exp31-report.md`.
