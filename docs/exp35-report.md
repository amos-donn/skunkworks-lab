# Experiment 35 — within-PIOP1 ceiling and target reliability diagnostic

**Label:** within-PIOP1 diagnostic on Raven raw score (Raven's Advanced Progressive Matrices, 36-item Set II sum score), a named intelligence measure. **Never an IQ record.** The HCP record line is unchanged at **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack); the bar is **r = 0.68** across any scan type.

**Status:** finished · pre-registered before any fit (`commit 3e54732d56462c2008aeff49b34d891924cd3779`) · within-PIOP1 fits and age-corrected re-test complete · **result: dead end** (within-PIOP1 ceiling CI includes zero) · report/JSON pushed · site deployed · aggregate-only files.

## Question and headline

How much intelligence-test signal exists **inside AOMIC-PIOP1 itself** with the lab's ridge recipe, and how reliable is each target? Primary test: five-task feature stack at Schaefer-1000 (n = 193), within-PIOP1 grouped cross-validation, target Raven raw score.

- **Primary within-PIOP1 ceiling:** r = **0.0326**, bootstrap 95% CI **[−0.0975, 0.1766]**, permutation two-sided p = **0.6643**. The CI includes zero and the point estimate is below 0.20, so the pre-registered label is **dead end**.
- The best single task is anticipation at Schaefer-1000: r = 0.1263, 95% CI [0.0021, 0.2555], p = 0.0729 (uncorrected; one of five tasks). The five-task mean-prediction ensemble is r = 0.0902, 95% CI [−0.0475, 0.2321].
- Age/sex correction does not rescue the result: the age/sex-residualised five-task stack is r = **−0.0176**, 95% CI [−0.1403, 0.1254], p = 0.8202 (n = 186). Raven raw score has almost no age association in this cohort (r = 0.0485; age+sex R² = 0.0120).
- **Ceiling interpretation (pre-registered):** ceiling < 0.30 with CI upper bound < 0.40 → **the input data do not support transfer under this recipe**; even inside PIOP1 the lab recipe extracts weak signal, pointing to an HCP-specific recipe and/or a weak brain–Raven target relationship in PIOP1.

## Target audit — what PIOP1 actually provides

ds002785 (`participants.tsv`, CC0; 216 participants, our fixed 205-subject feature cohort):

| Quantity | Value |
|---|---|
| Intelligence measures in release | **Only `raven_score`** — Raven's Advanced Progressive Matrices, 36-item Set II sum score (range 0–36) |
| Full-scale / total IQ | **Not available**; no other intelligence test exists in the release |
| Raven n | 205 |
| Mean (SD) | 24.663 (4.740 sample SD; 4.729 population SD) |
| Median (Q1, Q3; IQR) | 25.0 (22.0, 28.0; 6.0) |
| Range; distinct values | 12–35; 23 distinct values |
| Skew (sample) | −0.193 |
| Histogram, bins 10–15 / 15–20 / 20–25 / 25–30 / 30–36 | 5 / 29 / 65 / 73 / 33 |
| Age (observed n = 198) | Mean 22.17 y (SD 1.79), range 18.25–26.25; 7 missing |
| Sex | 87 M, 111 F, 7 missing |
| Raven–age r (Spearman) | 0.0485 (0.0620) |
| Raven–sex r (M=1, F=0) | 0.0903 |
| OLS Raven ~ age + sex (n = 198) | Intercept 20.651; age coef +0.165/y; sex coef M−F +0.941; **R² = 0.0120** |
| Education categories in cohort | 114 academic, 91 applied |

### Reliability — what can and cannot be estimated

- **Target test-retest and split-half reliability are not estimable from ds002785.** The release has one session and one run per task (no `ses-` or `run-` entities in the fMRIPrep derivatives), one Raven sum score per participant, and **no item-level Raven responses**. AOMIC-PIOP2 (ds002790) is an **independent sample** (collected in 2017, different participants), not a longitudinal retest; using it as test-retest would be wrong. No reliability coefficient was fabricated.
- **Task-feature test-retest and split-half reliability are not estimable** from the saved single-run condition-mean beta features (2–5 modeled conditions per task).
- **External context only (not a PIOP1 estimate):** published internal-consistency estimates for the 36-item Raven APM are Cronbach α ≈ 0.82–0.84 (Bors & Stokes 1998; Arthur & Day 1994; Springer 2018 validation). If ρ ≈ 0.82–0.84, the attenuation ceiling is √ρ ≈ **0.906–0.917**. The observed within-PIOP1 ceiling (0.033) is far below this, so ordinary target unreliability alone does not explain the near-zero ceiling. Because PIOP1 has no direct reliability measure for either target or task features, the split between recipe/data and weak target cannot be closed further from this release.

## Within-PIOP1 method (lab recipe, no HCP data)

- Fixed exp31/exp32/exp34 PIOP1 subjects (n = 205) and five extracted tasks: anticipation (200 usable), emomatching (205), faces (199), gstroop (202), workingmemory (205); all five usable in 193. Task features from fMRIPrep fsaverage5 surface BOLD, Schaefer-2018 parcels, exp31 condition-mean beta (task > baseline).
- Scales: **Schaefer-1000 primary** using the same 998 HCP-populated label columns as exp32/exp34 (CBIG labels 1–1000 excluding 533, 903); **Schaefer-200 secondary** (200 labels). Within-subject row-z per task only; no cohort-level scaling outside training folds.
- Ridge recipe: training-fold covariate residualisation of features and target, training standardisation, inner 4-fold subject-unique alpha tuning on 0.01–100000, covariate add-back. Per-task covariates: age, sex, task mean FD; missing covariates imputed with the training-fold median. Stack covariates: age, sex and five task FD values.
- Outer CV: 5-fold × 5-repeat subject-unique grouped folds, seed 20270125; per-subject OOF score is the mean over 5 repeats. Bootstrap 95% CI: 1,000 subject resamples, seed 20270126. Permutation p: 1,000 label permutations, seed 20270127.
- Five-task stack: concatenate the five row-z task vectors (n = 193; 998×5 = 4,990 features at 1000, 1,000 at 200) and fit one ridge. The stack uses an exact dual-SVD equivalent of the lab primal ridge (validation max absolute prediction difference vs primal on real data = 0.0).
- Age/sex-residualised secondary: restrict to observed age/sex (n = 186 all-five, 192–198 per task); within each outer training fold fit OLS `raven_score ~ 1 + age + sex`, subtract fitted age/sex component from training and test targets, then fit ridge on the residual target with covariates sex + task FD (age removed), same CV and seeds.
- No HCP data enter any exp35 fit; no cross-cohort weights; no outcome-based task/subject selection.

## Within-PIOP1 results — Schaefer-1000 (primary scale)

| Model / task | n | OOF r | Bootstrap 95% CI | Perm p (2-sided) |
|---|---:|---:|---|---:|
| **Five-task feature stack (primary ceiling)** | **193** | **0.0326** | **[−0.0975, 0.1766]** | **0.6643** |
| Five-task mean-prediction ensemble | 193 | 0.0902 | [−0.0475, 0.2321] | 0.2298 |
| Five-task stack, age/sex-residualised Raven | 186 | −0.0176 | [−0.1403, 0.1254] | 0.8202 |
| anticipation | 200 | 0.1263 | [0.0021, 0.2555] | 0.0729 |
| emomatching | 205 | 0.0489 | [−0.0879, 0.1923] | 0.5085 |
| faces | 199 | 0.0517 | [−0.0957, 0.1917] | 0.4545 |
| gstroop | 202 | 0.0172 | [−0.1216, 0.1459] | 0.8052 |
| workingmemory | 205 | 0.0573 | [−0.0682, 0.1880] | 0.3956 |
| anticipation, age/sex-residualised | 193 | 0.0842 | [−0.0488, 0.2165] | 0.2378 |
| emomatching, age/sex-residualised | 198 | 0.0033 | [−0.1374, 0.1354] | 0.9610 |
| faces, age/sex-residualised | 192 | 0.0837 | [−0.0571, 0.2282] | 0.2577 |
| gstroop, age/sex-residualised | 195 | 0.0484 | [−0.0880, 0.1796] | 0.5135 |
| workingmemory, age/sex-residualised | 198 | 0.0437 | [−0.0867, 0.1726] | 0.5375 |

Per-repeat stack r values at 1000 were [0.0864, 0.0108, 0.0050, 0.0587, −0.0118] (mean 0.0326), showing no repeat is strong. Per-task and ensemble rows are secondary; permutation p values are uncorrected.

## Within-PIOP1 results — Schaefer-200 (secondary scale)

| Model / task | n | OOF r | Bootstrap 95% CI | Perm p (2-sided) |
|---|---:|---:|---|---:|
| Five-task feature stack | 193 | 0.0140 | [−0.1197, 0.1681] | 0.8601 |
| Five-task mean-prediction ensemble | 193 | 0.0947 | [−0.0439, 0.2342] | 0.2088 |
| Five-task stack, age/sex-residualised Raven | 186 | −0.0016 | [−0.1339, 0.1475] | 0.9790 |
| anticipation | 200 | 0.1248 | [−0.0016, 0.2631] | 0.0839 |
| emomatching | 205 | 0.0622 | [−0.0764, 0.2046] | 0.3826 |
| faces | 199 | 0.0628 | [−0.0796, 0.2024] | 0.3646 |
| gstroop | 202 | 0.0436 | [−0.0930, 0.1676] | 0.5415 |
| workingmemory | 205 | 0.0258 | [−0.1006, 0.1577] | 0.7183 |
| anticipation, age/sex-residualised | 193 | 0.1090 | [−0.0162, 0.2401] | 0.1119 |
| emomatching, age/sex-residualised | 198 | 0.0200 | [−0.1219, 0.1531] | 0.7912 |
| faces, age/sex-residualised | 192 | 0.0582 | [−0.0795, 0.1931] | 0.4426 |
| gstroop, age/sex-residualised | 195 | 0.0436 | [−0.0843, 0.1702] | 0.5594 |
| workingmemory, age/sex-residualised | 198 | 0.0180 | [−0.1021, 0.1470] | 0.7892 |

## Side-by-side table — within-HCP, within-PIOP1, cross-cohort

| Experiment | Cohort / target | Model / pairing | n | r | Bootstrap 95% CI | Label / verdict |
|---|---|---|---:|---:|---|---|
| Record line | HCP-YA; CogTotalComp_AgeAdj (full-scale composite) | seven-input stack, within-HCP | 960 | **0.6802** | 0.6706–0.6853 (record CI) | record (unchanged) |
| Bar | any scan type | bar | — | **0.68** | — | bar |
| exp32 | within-HCP; CogTotalComp_AgeAdj | 7-task per-task ensemble (OOF, Schaefer-1000) | 960 | **0.6026** | — | within-HCP reference |
| exp32 | within-HCP; CogTotalComp_AgeAdj | 7-task per-task ensemble (OOF, Schaefer-200) | 960 | 0.5699 | — | within-HCP reference |
| exp32 | HCP → PIOP1; Raven raw score | unmatched 7-model × 2-task ensemble, Schaefer-1000 | 205 | 0.1302 | [0.0017, 0.2642] | alive (positive, below bar) |
| exp34 | HCP → PIOP1; Raven raw score | frozen task-matched wm → workingmemory, Schaefer-1000 | 205 | 0.1543 | [0.0082, 0.2827] | dead end (paired gain bar not met) |
| **exp35** | **within-PIOP1; Raven raw score** | **five-task feature stack, Schaefer-1000** | **193** | **0.0326** | **[−0.0975, 0.1766]** | **dead end** |
| exp35 | within-PIOP1; Raven raw score | five-task mean-prediction ensemble, Schaefer-1000 | 193 | 0.0902 | [−0.0475, 0.2321] | secondary |
| exp35 | within-PIOP1; Raven raw score | five-task feature stack, Schaefer-200 | 193 | 0.0140 | [−0.1197, 0.1681] | secondary |
| exp35 | within-PIOP1; age/sex-residualised Raven | five-task feature stack, Schaefer-1000 | 186 | −0.0176 | [−0.1403, 0.1254] | secondary |
| exp35 | within-PIOP1; Raven raw score | best single task (anticipation), Schaefer-1000 | 200 | 0.1263 | [0.0021, 0.2555] | secondary (uncorrected p = 0.073) |

## Verdict, label and what the table says

**Label: dead end.** Under the pre-registered rule, the primary five-task Schaefer-1000 stack has a bootstrap 95% CI that includes zero and r < 0.20. No within-PIOP1 task or ensemble clears the lab's 0.40 fit-quality gate, and age/sex correction leaves the ceiling at −0.018. The 0.6802 record line and 0.68 bar stay unchanged; this is a Raven raw-score diagnostic, never an IQ record.

**What the side-by-side table says about the line of work:** within-HCP the lab recipe reaches **0.603** (and the record stack 0.680), but within-PIOP1 itself it reaches only **0.033** (best single task 0.126, mean-prediction ensemble 0.090), while cross-cohort transfer is **0.130–0.154**. The external transfer r is therefore not a strong within-PIOP1 signal lost to cohort shift: **there is almost no signal to lose inside PIOP1 with this recipe**. Cohort shift alone cannot explain the failure. The block lies in the lab recipe/task features and/or the Raven raw-score target/brain relationship in PIOP1. Age is not the problem (Raven–age r = 0.049, R² = 0.012), and published internal consistency for the 36-item Raven APM (α ≈ 0.82–0.84, attenuation ceiling ≈ 0.91) makes ordinary target unreliability an unlikely sole cause; however, neither target reliability nor task-feature reliability can be measured directly in ds002785 because it has no repeated measures or item-level responses. The honest split: the data show the recipe yields no usable Raven signal inside PIOP1; they do not separate an HCP-specific recipe/preprocessing failure from weak task-feature reliability or weak brain–Raven coupling, because the release lacks retest data.

## Next lever

**Measure task-feature reliability directly with split-half condition contrasts and a positive-control task-decoding check inside PIOP1.** If the task features are reliable, retire the HCP → PIOP1 mapping line and move to an open cohort with full-scale IQ and repeated task scans. This tests the remaining ambiguity (task-feature reliability versus recipe/target) without another unmotivated HCP → PIOP1 pairing and without touching the 0.6802 record line or the 0.68 bar.

## Files

- `experiments/exp35_piop1_ceiling/KILL_RULE.md` — pre-registered question, target audit, model/CV, ceiling thresholds, label rule (commit `3e54732d56462c2008aeff49b34d891924cd3779`).
- `experiments/exp35_piop1_ceiling/exp35_ceiling.py` — within-PIOP1 fit, target audit, age/sex-residualised re-test, tables.
- `experiments/results/exp35_piop1_ceiling_results.json` — aggregate results (no subject rows, IDs, raw features or credentials).
- `experiments/results/exp35_piop1_ceiling_status.json` — experiment status summary.
- `experiments/exp35_piop1_ceiling/exp35_piop1_ceiling_site_update.py` — site section builder.
- `site/public/exp35_piop1_ceiling_results.json` — aggregate JSON served with the site.

**Claim label repeated:** within-PIOP1 diagnostic on Raven raw score (`raven_score`, Raven APM 36-item Set II sum); named intelligence measure, never an IQ record.
