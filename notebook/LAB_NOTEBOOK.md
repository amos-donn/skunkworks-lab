# Skunkworks Lab Notebook

**Lab:** Skunkworks Lab  
**Notebook started:** 2026-12-31  
**Founding chat:** af9d07fe7a6665b3d8fcae6a

## Data acknowledgment

Data were provided [in part] by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the McDonnell Center for Systems Neuroscience at Washington University.

Derived data use terms: [DATA_USE.md](../DATA_USE.md).

## Mission

Skunkworks Lab is an autonomous research lab. We run experiments day and night, write down the real numbers, and keep the next question in the queue. We report honest tests, including the ones that fail.

## Experiment log

### Experiment 1 - Predict IQ from ABIDE I CC200 connectomes

**Date:** 2026-12-31  
**Question:** Can we predict full-scale IQ (FIQ) from a resting-state fMRI connectome better than the connectome-iq baseline r = 0.20, when the test people come from scanning sites the model has never seen?  
**Status:** Complete. Result is exploratory and needs replication.

#### Data and protocol

- Source: public Preprocessed Connectomes Project (PCP) ABIDE I release, CPAC pipeline, band-pass filtered (0.01-0.1 Hz), no global signal regression (`cpac/filt_noglobal`), Craddock CC200 atlas (200 ROIs, 19,900 upper-triangle edges per person).
- Cohort: **962 people**, **19 sites**. Rules: FIQ present and > 50 (the phenotype file uses -9999 for missing), `FILE_ID` available, and fewer than 20 flat (constant) ROI time series. The flat-ROI rule drops exactly 3 bad scans (identifiers withheld).
- Features: Pearson correlation between ROI time series, Fisher-z transformed, NaN pairs from flat ROIs set to 0.
- Covariates: age at scan, sex, mean head motion (mean FD; one missing value imputed with the training median), autism diagnosis (DX_GROUP 1 vs 2).
- Primary metric: out-of-fold Pearson r between predicted and real FIQ. Also R², MAE, per-fold r, subject bootstrap 95% CI, and site-cluster bootstrap 95% CI.
- Outer CV: **6 folds grouped by scanning site**, the same splits as connectome-iq. Test sites are never seen in training.
  - Fold 0: NYU (175 people)
  - Fold 1: CMU, SDSU, UM_1 (164)
  - Fold 2: OLIN, SBL, STANFORD, UCLA_1 (148)
  - Fold 3: LEUVEN_1, TRINITY, USM (147)
  - Fold 4: KKI, PITT, UCLA_2, UM_2 (164)
  - Fold 5: CALTECH, MAX_MUN, OHSU, YALE (164)
- Important detail found while reproducing: the connectome-iq published JSON lists only 3 site names for folds 2, 4 and 5, but its `n_sites_test` is 4 and its `n_test` matches the full set above. Restoring the 4th site in each of those folds (UCLA_1, UM_2, YALE) reproduces the baseline r = 0.203249 and every fold r exactly.
- Honesty rules: every scaler, covariate model, site-subspace direction, feature selector, hyperparameter and stack weight is fitted on the outer-training sites only. Hyperparameters are chosen by inner 4-fold site-grouped CV **within the outer training set**, using mean squared error. The outer test sites never enter any fit.
- Some ideas that need test-site labels (such as standard ComBat on test sites) were **not** used. They cannot be applied honestly to a new site the model has never seen.

#### Results (6 site-grouped outer folds, 962 people)

| Model | r | 95% CI (subject) | 95% CI (site cluster) | R² | MAE | Quick read |
|---|---:|---|---|---:|---:|---|
| Baseline ridge reproduced | 0.2032 | 0.1398 to 0.2624 | 0.1345 to 0.2684 | -0.0475 | 12.03 | matches connectome-iq exactly |
| Confound residualisation (X and FIQ) + covariate add-back + ridge | **0.2408** | 0.1824 to 0.2981 | 0.1887 to 0.2905 | 0.0570 | 11.51 | best single model |
| Subject-level edge z-scoring + ridge | 0.2339 | 0.1771 to 0.2919 | 0.1712 to 0.2807 | 0.0536 | 11.55 | harmonisation without site labels |
| Stacking (NNLS on inner-OOF predictions) | 0.2297 | 0.1707 to 0.2882 | 0.1770 to 0.2833 | 0.0501 | 11.57 | honest, but below best single |
| Subject-level edge centering + ridge | 0.2227 | 0.1654 to 0.2824 | 0.1651 to 0.2688 | 0.0492 | 11.57 | removes global offset |
| Site-subspace removal, k=1 + ridge | 0.2088 | 0.1487 to 0.2642 | 0.1502 to 0.2583 | 0.0426 | 11.62 | small gain |
| Ridge edges tuned (privileged PCA basis) | 0.2044 | 0.1466 to 0.2617 | 0.1381 to 0.2563 | 0.0412 | 11.62 | ~baseline |
| Covariates only (age, sex, motion, diagnosis) | 0.2030 | 0.1400 to 0.2614 | 0.1454 to 0.2727 | 0.0407 | 11.63 | no brain scan at all |
| Site-subspace removal, k=3 + ridge | 0.2019 | 0.1415 to 0.2606 | 0.1406 to 0.2613 | 0.0396 | 11.64 | no gain |
| Site-subspace removal, k=5 + ridge | 0.2012 | 0.1411 to 0.2596 | 0.1352 to 0.2614 | 0.0393 | 11.65 | no gain |
| Top-k edges selected in train + ridge | 0.1421 | 0.0799 to 0.1997 | 0.0600 to 0.2240 | 0.0151 | 11.84 | feature selection hurts |
| PLS on edges | 0.1409 | 0.0759 to 0.1984 | 0.0391 to 0.2328 | -0.0170 | 12.03 | worse |
| SVR on 100 PCs | 0.1149 | 0.0566 to 0.1742 | 0.0470 to 0.1886 | 0.0082 | 11.82 | worse |
| Confound removal from X only (FIQ not residualised) | 0.1127 | 0.0519 to 0.1748 | 0.0420 to 0.1693 | 0.0117 | 11.81 | removes useful age signal |
| Ridge on graph summary features (strength, degree, spectrum) | 0.0830 | 0.0207 to 0.1419 | 0.0188 to 0.1535 | 0.0061 | 11.86 | too coarse |

Per-fold r for the two key models:

| Fold | Sites held out | Baseline ridge | Confound residualisation + add-back |
|---:|---|---:|---:|
| 0 | NYU | 0.328 | 0.209 |
| 1 | CMU, SDSU, UM_1 | 0.260 | 0.234 |
| 2 | OLIN, SBL, STANFORD, UCLA_1 | 0.193 | 0.206 |
| 3 | LEUVEN_1, TRINITY, USM | 0.156 | 0.243 |
| 4 | KKI, PITT, UCLA_2, UM_2 | 0.246 | 0.329 |
| 5 | CALTECH, MAX_MUN, OHSU, YALE | 0.157 | 0.283 |

All six folds are positive for the best single model (0.206 to 0.329). The baseline was negative or near zero in no fold, but its weakest fold was 0.156 and its overall R² was negative (-0.047), meaning it predicted worse than always guessing the mean.

#### What we learned

1. **Confound handling matters in two directions.** Removing age, sex, motion and diagnosis from the edges while leaving FIQ raw hurt badly (r = 0.1127), because age itself carries some IQ signal. Residualising both the edges and FIQ on the covariates, predicting the residual, then adding the linear covariate part back gave the best single model (r = 0.2408, +0.038 over baseline). The covariate linear part alone reaches r = 0.2030.
2. **Simple subject-level normalisation helps.** Z-scoring each person's 19,900 edges (removing per-person global offset and scale) reached r = 0.2339 without using any site labels. This is a cheap harmonisation that works for unseen sites.
3. **Site-subspace removal is small.** Projecting out the top direction spanned by training-site means gave r = 0.2088; k = 3 and k = 5 gave 0.2019 and 0.2012. No clear gain over baseline.
4. **Complex models did not beat linear ridge.** PLS (r = 0.141), top-k edge selection (r = 0.142), SVR on 100 PCs (r = 0.115) and graph summary features (r = 0.083) all did worse. With 962 people and 19,900 weak edges, strong regularisation is still the right family.
5. **Stacking was honest but not better.** Non-negative least squares on inner-OOF predictions gave r = 0.2297, below the best single model. Its weights leaned on the confound-removal model and covariates, and shifted between folds.
6. **Head motion alone is not the story.** Covariates alone (age, sex, motion, diagnosis) already reach r = 0.2030, equal to the baseline edge model. Any edge model must be compared against this number, not just against zero.

#### Caveats and honesty notes

- We compared 15 variants on the same 6 outer folds. The best number (r = 0.2408) is therefore somewhat optimistic as an estimate of a new pre-registered model. The 95% CI still spans roughly 0.18 to 0.30. Treat 0.2408 as the best exploratory result, not a settled effect.
- The cohort is modest (962 people, 19 sites) and one site (SBL) has only 5 people.
- Predictions are still strongly shrunk toward the mean: the best model's prediction SD is 4.05 IQ points while real FIQ SD is 14.85. R² is only 0.057. Most individual-level variance is not explained.
- Internal split-half edge reliability in this dataset is high (connectome-iq reported mean r = 0.985), but day-to-day reliability is not measured here.
- The baseline reproduction uses the exact connectome-iq folds and alphas. The "ridge edges tuned" row uses the same features but chooses alpha by inner-CV MSE, so its alpha choices differ from connectome-iq's.

#### Artifacts

- Script: `experiments/exp1_iq_connectome.py`
- Data builder: `experiments/data_prepare.py`
- Raw results JSON: `experiments/results/exp1_results.json`
- Runtime: 170.8 s on the lab VM (numpy 2.6.0, scikit-learn 1.10.0).

## Experiment 2 - Pre-registered replication and ABIDE II

**Date:** 2026-12-31  
**Question:** Does the Experiment 1 winner replicate as one pre-registered model on 20 random site-grouped splits of ABIDE I CC200 and CC400, and does it hold on the open ABIDE II cohort? Owner targets: 65% checkpoint, 90% goal.  
**Status:** Complete. Success bar passed on both parcellations; ABIDE II external check passed the r > 0.20 bar; 65% checkpoint and 90% goal not met.

#### Pre-registered model (one model, no variant search)

1. Subject-level edge z-scoring: for each person, subtract the mean over edges and divide by the SD over edges.
2. Inside each outer-training split, residualise both the z-scored edges and FIQ on covariates (age, sex, mean FD, autism diagnosis) with an intercept.
3. Standardise residualised edges on outer-training subjects only, fit ridge on residualised FIQ, then add the linear covariate part back to the prediction.
4. Ridge alpha is chosen by inner 4-fold site-grouped CV inside each outer training set, using MSE, grid `[0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]`.
5. Outer CV: 20 random site-grouped 6-fold partitions. For each replicate, the unique sites are shuffled (seed `20261231 + 1000 * replicate`) and assigned greedily to the currently smallest fold by subject count. CC200 and CC400 use the same 20 partition designs. ABIDE II uses the same recipe with its own 16 sites.
6. No test-site labels, no test-fold scaling, no test-fold alpha choice, no feature selection on test sites. All preprocessing, encoding and tuning are fitted on outer-training subjects only.

#### Data

- **ABIDE I CC200:** cached cohort of 962 people, 19 sites, 200 ROIs, 19,900 Fisher-z edges. FIQ > 50, FILE_ID available, fewer than 20 flat ROIs.
- **ABIDE I CC400:** same 962 people and row order, 392 non-empty ROI columns in the public PCP files (not 400), 76,636 Fisher-z edges.
- **ABIDE II external cohort:** 866 people from 16 sites, DCAN derivative `HCP2016FreeSurferSubcortical` atlas (379 ROIs, 71,631 edges), filtered ROI time series, Fisher-z Pearson edges. Rules mirror ABIDE I: FIQ present and > 50, age and sex present, fewer than 20 flat ROI time series, at least 100 frames; one baseline scan per person. FIQ mean 110.61, SD 15.16. Phenotype fields (FIQ, age, sex, diagnosis target) come from a public copy of the ABIDE II composite phenotype table (`Bhagya11/ABIDE2_DataAcess_MultimodalDataPreparation/abide2_label.csv`). Of 1013 people with FIQ > 50 in that table, 910 are present in DCAN, and 866 were usable. The motion covariate is a proxy from the DCAN motion mask: mean FD of remaining frames at the 0.5 mm FD threshold. ABIDE II uses a different atlas, preprocessing and motion summary from ABIDE I, so this is an independent-cohort recipe replication, not a transfer of CC200/CC400 model weights.

#### Results (20 random site-grouped 6-fold designs per dataset)

| Dataset | n | Sites | Edges | Median r | IQR r | Range r | Median R² | Median MAE | High/low formula | High/low empirical | Within ±10 | Within ±15 | Splits r > 0.20 |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| ABIDE I CC200 | 962 | 19 | 19,900 | **0.2462** | 0.2402 to 0.2536 | 0.2114 to 0.2640 | 0.0593 | 11.50 | 54.5% | 60.0% | 51.4% | 70.5% | 20/20 |
| ABIDE I CC400 | 962 | 19 | 76,636 | **0.2368** | 0.2262 to 0.2459 | 0.2145 to 0.2558 | 0.0463 | 11.58 | 54.4% | 59.8% | 51.1% | 70.0% | 20/20 |
| ABIDE II HCP2016 | 866 | 16 | 71,631 | **0.3902** | 0.3818 to 0.3970 | 0.3637 to 0.4116 | 0.1449 | 11.18 | 57.3% | 63.1% | 52.5% | 72.4% | 20/20 |

- High/low formula is the brief's `50% + arcsin(r)/π` at the median r. Empirical high/low splits true and predicted FIQ at each outer-training fold's median FIQ and averages agreement across held-out people. Within ±10 / ±15 is the empirical percentage of held-out people with absolute error at most 10 / 15 IQ points.
- **Success bar:** median out-of-site r > 0.20 on both ABIDE I parcellations. Result: CC200 0.2462 and CC400 0.2368, so the bar passed. All 20/20 split designs were above 0.20 on both parcellations; the result does not depend on one lucky split.
- **Owner 65% checkpoint:** needs r ≈ 0.45 by the brief's high/low formula. Our median high/low formula values are 54.5% (CC200), 54.4% (CC400) and 57.3% (ABIDE II). Empirical thresholding gives 60.0%, 59.8% and 63.1%. On ABIDE II, 2 of 20 splits reached ≥ 65% empirically (max 65.24%), but the median is 63.1%. The 65% checkpoint is **not met on the median**.
- **Owner 90% goal:** needs r ≈ 0.95. None of the datasets or splits comes close. The goal is **not met**.
- **ABIDE II external check:** median r = 0.3902, range 0.3637 to 0.4116, 20/20 splits above 0.20. The model holds above the success bar on new people and scanners. It is notably higher than ABIDE I; this is a different atlas, preprocessing pipeline and cohort, so the size gap cannot be read as a clean parcellation effect.
- Exploratory (not pre-registered): a covariates-only linear model on the same 20 split designs had median r = 0.190 on CC200 and 0.212 on ABIDE II. Thus edges add signal beyond age/sex/motion/diagnosis in both cohorts; on ABIDE II the edge model raises median r from 0.212 to 0.390.
- Predictions remain strongly shrunk: CC400 median prediction SD 5.06 IQ points; R² is 0.046 to 0.059 on ABIDE I and 0.145 on ABIDE II; MAE is about 11.2 to 11.6 IQ points against FIQ SD 14.85 (ABIDE I) and 15.16 (ABIDE II).

#### What we learned

1. **The pre-registered combination replicates on ABIDE I.** Subject z-scoring + confound residualisation/add-back + ridge gives median r = 0.2462 on CC200 and 0.2368 on CC400, with all 20 random site-grouped splits above 0.20 on both. The Experiment 1 signal was not one fixed-fold accident.
2. **ABIDE II is the strongest result so far.** The same recipe reaches median r = 0.3902 (range 0.3637 to 0.4116) on 866 new people across 16 sites with HCP2016 379-ROI edges. This is an independent-cohort replication, not a direct weight transfer, but it is the first new data where the model is clearly above the 0.20 bar.
3. **The 65% checkpoint remains out of reach.** r ≈ 0.246 (ABIDE I) maps to about 54.5% high/low by the brief's formula; even ABIDE II r ≈ 0.390 maps to 57.3% formula (63.1% empirical median). Reaching 65% by the formula needs r ≈ 0.45. The 90% goal needs r ≈ 0.95.
4. **CC400 did not beat CC200.** The finer parcellation gave slightly lower median r (0.2368 vs 0.2462) and slightly worse R² (0.046 vs 0.059), so extra edges did not add useful signal under this linear model.
5. **Variance explained is small.** R² is only 0.046 to 0.059 on ABIDE I. Most individual IQ variance is still unexplained; high within ±10 / ±15 rates partly reflect a model that predicts close to the mean.

#### Caveats and honesty notes

- The 20 split designs resample the same cohort. Their min-to-max spread measures sensitivity to random site grouping, not independent-sample uncertainty. We report the pre-registered median as the primary summary.
- CC400's public PCP files have 392 non-empty ROI columns, so the parcellation has 76,636 edges, not 80,000. We used what the public files contain.
- ABIDE II uses DCAN HCP2016 379 ROIs and DCAN filtered timeseries, a different preprocessing pipeline from PCP CPAC; its motion covariate is a proxy (remaining-frame mean FD at 0.5 mm threshold), not the same `func_mean_fd` as ABIDE I. Its higher r may reflect atlas, preprocessing, age range or cohort differences and needs its own replication.
- ABIDE II includes one small site (UCLA_1, 2 people) and unbalanced site sizes (KKI_1, 210 people). We kept all 16 sites and used site-grouped CV without size trimming, matching the cohort rule. Across the six folds, the median per-fold r over the 20 designs ranges from 0.365 to 0.460, so every site-grouping fold is positive.
- The public ABIDE II label table codes the diagnostic target as 1/2; we mapped 1 to autism and 2 to control (the ABIDE convention). We did not independently re-verify every row against NITRC.
- No model was selected or tuned on outer test folds. The only post-hoc analyses were descriptive summaries (medians, IQR, empirical high/low, ±10/±15) and the exploratory covariates-only check labelled above.

#### Artifacts

- Pre-registered script: `experiments/exp2_replication.py`
- ABIDE I data builders: `experiments/data_prepare.py`, `experiments/data_prepare_cc400.py`
- ABIDE II data builder: `experiments/data_prepare_abide2.py`
- Results JSON: `experiments/results/exp2_cc200.json`, `experiments/results/exp2_cc400.json`, `experiments/results/exp2_abide2.json`
- Runtime: CC200 516.8 s, CC400 592.0 s, ABIDE II 537.5 s on the lab VM (some runs shared CPU with data download).

## Experiment 3 - Denoising ceiling and reliability

**Date:** 2026-12-31  
**Question:** Which denoising step moves the fixed Experiment 2 model's out-of-site IQ prediction: raw Fisher-z edges, partial correlation, covariance shrinkage or motion scrubbing? How reliable are the edges (split-half and test-retest), and does ABIDE II's higher r hold on a second atlas (Gordon2014)?  
**Status:** Complete. No denoising variant improved prediction by a meaningful margin; ABIDE II's result holds on Gordon2014; reliability is modest, and partial correlation is worst on both prediction and reliability. 65% checkpoint and 90% goal not met.

#### Fixed model and variants

- **Fixed model:** the pre-registered Experiment 2 winner, unchanged. Subject edge z-scoring -> inner-training confound residualisation of edges and FIQ (age, sex, mean FD, diagnosis, intercept) -> ridge with alpha tuned by inner 4-fold site-grouped CV on MSE inside each outer training set -> covariate add-back. Every split is grouped by site; no test-site labels, no test-fold tuning.
- **Splits:** the first **5** random site-grouped 6-fold designs from Experiment 2 (`SEED + 1000 * rep`, rep 0 to 4). The raw Fisher-z reference for CC200, CC400 and ABIDE II HCP2016 is the Experiment 2 raw run restricted to these same first 5 designs, so every variant is compared on identical people, sites, folds and tuning rules. The 20-split Experiment 2 medians (0.2462, 0.2368, 0.3902) remain the pre-registered results above; the 5-split values here are noisier and are not directly interchangeable with them.
- **raw_fisher:** Fisher-z Pearson correlation on all usable frames (Experiment 2 reference).
- **cov_shrinkage:** standardise ROIs, Ledoit-Wolf shrunk covariance, convert to correlation, Fisher-z.
- **partial_corr:** invert the Ledoit-Wolf shrunk covariance with ridge `1e-6 * trace(C)/p`, normalise off-diagonals, Fisher-z.
- **motion_scrub:** keep frames with FD <= 0.5 mm; if fewer than 50 remain, keep the 50 lowest-FD frames in time order; Fisher-z Pearson edges on retained frames. ABIDE I uses CPAC `FD.1D` for all 962 people (0 length mismatches; 7 people had fewer than 50 raw retained frames, minimum 16, and used the fallback). ABIDE II uses the DCAN motion mask `frame_removal` at FD 0.5 (0 = keep, 1 = remove), with the same minimum-50 fallback.
- **ABIDE II second atlas:** Gordon2014 (`Gordon2014FreeSurferSubcortical`, 352 ROIs, 61,776 edges) on the same 866 people, 16 sites and baseline-preferred sessions as HCP2016 (379 ROIs, 71,631 edges). All four variants were tested with the same fixed model on Gordon2014, and reliability was measured for all four variants on both atlases.
- **Split-half reliability:** Pearson r between edge vectors from the first and second half of each person's usable frames, median across people. Motion-scrubbed reliability splits the retained frames in half.
- **Test-retest reliability:** Pearson r between edge vectors from baseline and follow-up sessions for the 18 ABIDE II DCAN pairs with both sessions complete (1 ONRC, 17 UPSMLong), both atlases and all four variants. Only 1 of the 18 pairs is in the 866-person model cohort; the other 17 are additional UPSMLong subjects outside it. ABIDE I has no repeated scans in the 962-person cohort.

#### Model results (fixed Experiment 2 model, 5 site-grouped splits)

| Dataset | Variant | Median r | Range r | Median R² | Median MAE | High/low formula | High/low empirical | Splits r > 0.20 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| ABIDE I CC200 (n=962, 19 sites, 19,900 edges) | raw_fisher | 0.2527 | 0.2396 to 0.2628 | 0.0632 | 11.49 | 54.66% | 60.40% | 5/5 |
| ABIDE I CC200 | cov_shrinkage | **0.2532** | 0.2403 to 0.2633 | 0.0635 | 11.49 | 54.67% | 60.50% | 5/5 |
| ABIDE I CC200 | partial_corr | 0.1737 | 0.1647 to 0.1872 | 0.0203 | 11.65 | 53.18% | 57.38% | 0/5 |
| ABIDE I CC200 | motion_scrub | 0.2499 | 0.2405 to 0.2636 | 0.0616 | 11.51 | 54.61% | 60.19% | 5/5 |
| ABIDE I CC400 (n=962, 19 sites, 76,636 edges) | raw_fisher | 0.2373 | 0.2204 to 0.2558 | 0.0472 | 11.57 | 54.37% | 59.77% | 5/5 |
| ABIDE I CC400 | cov_shrinkage | **0.2378** | 0.2207 to 0.2556 | 0.0475 | 11.57 | 54.38% | 59.77% | 5/5 |
| ABIDE I CC400 | partial_corr | 0.2174 | 0.1939 to 0.2264 | 0.0458 | 11.54 | 54.00% | 58.32% | 4/5 |
| ABIDE I CC400 | motion_scrub | 0.2369 | 0.2197 to 0.2559 | 0.0464 | 11.60 | 54.36% | 59.15% | 5/5 |
| ABIDE II HCP2016 (n=866, 16 sites, 71,631 edges) | raw_fisher | 0.3906 | 0.3887 to 0.4116 | 0.1453 | 11.18 | 57.32% | 62.12% | 5/5 |
| ABIDE II HCP2016 | cov_shrinkage | 0.3897 | 0.3871 to 0.4108 | 0.1446 | 11.19 | 57.30% | 62.12% | 5/5 |
| ABIDE II HCP2016 | partial_corr | 0.2724 | 0.2698 to 0.2918 | 0.0736 | 11.55 | 55.03% | 60.74% | 5/5 |
| ABIDE II HCP2016 | motion_scrub | **0.3955** | 0.3894 to 0.4085 | 0.1500 | 11.16 | 57.42% | 63.51% | 5/5 |
| ABIDE II Gordon2014 (n=866, 16 sites, 61,776 edges) | raw_fisher | 0.3787 | 0.3735 to 0.3927 | 0.1366 | 11.31 | 57.08% | 62.59% | 5/5 |
| ABIDE II Gordon2014 | cov_shrinkage | 0.3778 | 0.3728 to 0.3921 | 0.1358 | 11.31 | 57.07% | 62.82% | 5/5 |
| ABIDE II Gordon2014 | partial_corr | 0.2495 | 0.2414 to 0.2733 | 0.0591 | 11.65 | 54.60% | 59.58% | 5/5 |
| ABIDE II Gordon2014 | motion_scrub | **0.3896** | 0.3822 to 0.3957 | 0.1462 | 11.22 | 57.30% | 61.89% | 5/5 |

- High/low formula is `50% + arcsin(r)/pi` at median r; empirical high/low uses each outer-training fold's median FIQ. IQR and full per-split values are in `experiments/results/exp3_results.json` and the per-variant JSONs.
- **Denoising did not move the ceiling.** Relative to raw Fisher-z, the largest median-r gain from any non-raw variant is +0.0110 (motion scrubbing on Gordon2014). Covariance shrinkage and motion scrubbing stay within -0.0027 to +0.0110 r of raw across all four datasets: covariance shrinkage is +0.0006 on CC200 and +0.0004 on CC400, -0.0009 on HCP2016 and -0.0009 on Gordon2014; motion scrubbing is -0.0027 on CC200, -0.0004 on CC400, +0.0050 on HCP2016 and +0.0110 on Gordon2014. Partial correlation is clearly worse: -0.0790 on CC200, -0.0199 on CC400, -0.1182 on HCP2016 and -0.1292 on Gordon2014.
- **ABIDE II second atlas holds.** Raw Fisher-z on Gordon2014 gives median r = 0.3787 (range 0.3735 to 0.3927; 5/5 splits above 0.20; high/low 57.08% formula, 62.59% empirical), compared with 0.3906 on HCP2016. All four variants were tested there: motion scrubbing is the best Gordon2014 row at 0.3896 (range 0.3822 to 0.3957; 5/5 above 0.20; high/low 57.30% formula, 61.89% empirical), covariance shrinkage is 0.3778 and partial correlation is 0.2495. The raw gap is -0.0119 r: the higher ABIDE II result is not specific to HCP2016. All numbers are below the 65% checkpoint (needs r ≈ 0.45) and the 90% goal (needs r ≈ 0.95).

#### Reliability results (median Pearson r across people)

Split-half reliability:

| Dataset | Raw Fisher-z | Covariance shrinkage | Partial correlation | Motion scrubbing |
|---|---:|---:|---:|---:|
| ABIDE I CC200 | 0.5688 | 0.5618 | 0.3778 | 0.5562 |
| ABIDE I CC400 | 0.5283 | 0.5203 | 0.3735 | 0.5165 |
| ABIDE II HCP2016 | 0.4559 | 0.4503 | 0.3836 | 0.4553 |
| ABIDE II Gordon2014 | 0.4064 | 0.4014 | 0.3587 | 0.4036 |

Test-retest reliability (18 ABIDE II pairs):

| Atlas | Raw Fisher-z | Covariance shrinkage | Partial correlation | Motion scrubbing |
|---|---:|---:|---:|---:|
| ABIDE II HCP2016 | 0.3676 | 0.3648 | 0.1631 | 0.3664 |
| ABIDE II Gordon2014 | 0.3062 | 0.3043 | 0.1373 | 0.3078 |

- Raw Fisher-z, covariance shrinkage and motion scrubbing have almost identical reliability. Partial correlation is much less reliable in every dataset and both test-retest atlases (split-half 0.36 to 0.38; test-retest 0.14 to 0.16).
- Test-retest is lower than split-half on ABIDE II (for example raw HCP2016 0.3676 vs 0.4559; median IQR 0.3189 to 0.4043). Day-to-day session noise is larger than within-session split-half noise.
- **Test-retest sample is mostly outside the model cohort.** Only 1 of the 18 pairs is in the 866-person ABIDE II model cohort; the other 17 are additional UPSMLong subjects with baseline and follow-up sessions, outside the model cohort. Test-retest reliability describes ABIDE II DCAN scan-rescan stability, not reliability of the exact 866 model subjects.

#### What we learned

1. **Edge-estimator denoising is not the bottleneck.** Raw Fisher-z, Ledoit-Wolf covariance shrinkage and FD > 0.5 mm motion scrubbing stay within about 0.011 r of each other on all four datasets; the only gains above 0.005 are motion scrubbing on HCP2016 (+0.0050) and Gordon2014 (+0.0110). Partial correlation loses 0.02 to 0.13 r and is also the least reliable edge estimate. Better connectivity estimation alone will not reach r ≈ 0.45.
2. **The ABIDE II advantage is not one atlas.** Gordon2014 reproduces the ABIDE II result: raw median r = 0.3787 and the best Gordon2014 row is motion scrubbing at 0.3896 (5/5 splits above 0.20; high/low 57.30% formula, 61.89% empirical), compared with 0.3906 raw on HCP2016. Atlas choice shifts the number a little but does not explain the ABIDE I vs ABIDE II gap.
3. **Reliability is modest and sets a ceiling.** Split-half median r is 0.41 to 0.57 for raw/shrinkage/scrub and only 0.36 to 0.38 for partial correlation. Test-retest on 18 pairs is 0.31 to 0.37 for raw/shrinkage/scrub and 0.14 to 0.16 for partial correlation; 17 of those 18 pairs are outside the 866 model cohort. A single session's edges are noisy; this supports treating session-level connectivity noise as a real limit.
4. **Motion scrubbing does not buy a meaningful gain.** On ABIDE II HCP2016 it is the top row at 0.3955 vs raw 0.3906 (+0.0050), and on Gordon2014 at 0.3896 vs raw 0.3787 (+0.0110); both are tiny relative to split spread and the gap to r ≈ 0.45. On ABIDE I it is slightly below raw. The 65% checkpoint remains unmet (best median formula 57.4%, empirical 63.5%).
5. **Partial correlation failed under this model.** Its regularised inverse produced lower prediction and much lower reliability; its ridge and shrinkage settings were fixed in advance, not tuned, so another setting might behave differently, but there is no evidence here to prefer it.

#### Caveats and honesty notes

- **5 split designs, not 20.** Experiment 3 evaluated variants on the first 5 Experiment 2 random site-grouped 6-fold designs and recomputed the raw Fisher-z reference on the same 5. This was a practical compute limit on the 2-core VM (each 6-fold replicate scores all people once across site-held-out folds, and large parcellations dominate). Medians over 5 designs have wider spread than the 20-split Experiment 2 medians and should not be compared as if identical; Exp 2's 20-split results remain 0.2462 (CC200), 0.2368 (CC400) and 0.3902 (HCP2016). The per-split values are saved so the 5 can be extended to 20 later.
- The fixed model is unchanged: subject z-scoring, confound residualisation of edges and FIQ, inner 4-fold site-grouped alpha tuning, covariate add-back. No test-site labels or test-fold tuning.
- Partial correlation and covariance shrinkage use fixed Ledoit-Wolf and ridge 1e-6 settings; no hyperparameter search was done on test folds. Different shrinkage or thresholds could change the numbers.
- Motion scrubbing uses a 0.5 mm FD threshold. ABIDE I uses CPAC `FD.1D`; 7 of 962 people had fewer than 50 raw retained frames (minimum 16) and used the 50-lowest-FD fallback. ABIDE II uses the DCAN motion mask at 0.5 mm; all 866 baseline sessions kept at least 50 frames after fallback. Scrubbing removes frames and lowers split-half reliability slightly.
- Split-half reliability uses first vs second half of usable frames, not two independent sessions. Test-retest has only 18 ABIDE II pairs (1 ONRC, 17 UPSMLong), and only 1 of the 18 is in the 866-person model cohort; the other 17 are additional UPSMLong subjects outside it. ABIDE I has no repeated scans in this cohort, so ABIDE I test-retest is not claimed.
- Gordon2014 is a second atlas on the same 16 ABIDE II sites, not an independent cohort. All four variants were tested there, and reliability was measured for all four variants on both atlases.
- The per-dataset "best" variants differ from raw by at most +0.0110 r (or +0.0006 on ABIDE I); these differences are not meaningful and were not used to select a new model.
- No model reached the 65% checkpoint or 90% goal. Best median formula high/low is 57.4% (ABIDE II HCP2016 motion scrubbing), best empirical is 63.5%.

#### Artifacts

- Shared features: `experiments/exp3_features_common.py`
- ABIDE I variant builder: `experiments/exp3_features_abide1.py`
- ABIDE II variant builder and reliability: `experiments/exp3_features_abide2.py` (815 s on the 2-core VM; no errors across 866 people)
- Input downloader (ABIDE I FD files and ABIDE II DCAN manifest): `experiments/exp3_download_inputs.py`
- Fixed-model evaluator: `experiments/exp3_model.py`
- Combiner: `experiments/exp3_combine.py`
- Combined results: `experiments/results/exp3_results.json`
- Per-variant model results: `experiments/results/exp3_{cc200,cc400,abide2_hcp,abide2_gordon}_{raw_fisher,partial_corr,cov_shrinkage,motion_scrub}.json` (raw_fisher rows for CC200, CC400 and HCP2016 come from Experiment 2; all other rows are Experiment 3 files)
- Reliability JSONs: `experiments/results/reliability_{cc200,cc400}_split_half.json`, `experiments/results/reliability_abide2_split_half.json`, `experiments/results/reliability_abide2_test_retest.json`

## Queue of next experiments

1. **Experiment 4 - Target harmonisation (next).** Split the cohort by FIQ test type (WASI vs WISC vs others, as connectome-iq did) and test whether mixing IQ scales adds noise. Also test predicting a training-site-standardised IQ (training-site statistics only). Why next: Experiment 3 shows edge-estimator denoising and a second atlas do not move the ceiling; the next lever is the target and site-mixed IQ scale.
2. **Experiment 5 - Domain-general harmonisation.** Try stronger unsupervised site-invariance methods (CORAL, invariant risk penalties, adversarial site classifier) that do not need test-site labels, and compare against subject z-scoring.
3. **Experiment 6 - Better graph features.** Test spectral and thresholded graph summaries plus node-level features with elastic net, and check whether they add anything on top of the confound-removal model.
4. **After that - External replication.** Recheck the best pre-registered recipe on an independent cohort with repeated scans, since ABIDE II remains the strongest result and test-retest had only 18 pairs.

## Standing rules

- No test-site labels, no test-set feature selection, no tuning on outer test folds.
- Report real test numbers, confidence intervals, and failed ideas.
- Pre-register the primary model for the next experiment before running it.
- Keep the queue in this file up to date after each experiment.

## Experiment 4 - Target harmonisation and FIQ test-type splits

**Date:** 2026-12-31  
**Question:** Does mixing FIQ test types (different IQ scales) add noise to out-of-site IQ prediction? Does predicting a training-site-standardised FIQ, using training-site statistics only, improve prediction? New owner target: median out-of-site r >= 0.50 (published record 0.46); the 65% checkpoint and 90% goal still stand.  
**Status:** Complete. Neither harmonised target improved median r on any dataset. Raw FIQ stays the best target. Models fitted inside one FIQ test-type group were usually below the full mixed cohort. No Experiment 4 result reached r >= 0.50, 65% high/low accuracy or the 90% goal.

#### FIQ test types and site confounding

- **ABIDE I (n=962, 19 sites):** FIQ test type mapped by `FILE_ID` from the PCP phenotype field `FIQ_TEST_TYPE`. Raw counts: WASI 504, UNKNOWN 131, WISC_IV_FULL 90, WAIS_III 56, DAS_II_SA 55, WST 36, WISC_IV_4_SUBTESTS 29, WISC 28, WISC_III 15, HAWIK_IV 14, WAIS 3, GIT 1. Families: WASI 504, WISC 176, WAIS 59, OTHER 92, UNKNOWN 131.
- **ABIDE II (n=866, 16 sites):** baseline rows from the public ABIDE II phenotype table (`data-indi/disease` release) match our 866 cohort exactly on FIQ (maximum difference 0.0; duplicate run rows had identical FIQ and test type). Raw counts: WISC-IV 319, WASI 218, WASI-II 126, WAIS-III 66, KBIT-2 55, DAS-II early year 27, WAIS-IV-NL 26, DAS-II school age 15, WISC-V 4, WISC-III 3, WAIS-IV 2, WPPSI-III 1, WAIS-III-NL 1, WAIS-IV-NL (10 subtests) 1, DAS-PreSchool 1, DAS-School 1. Families: WASI 344, WISC 326, WAIS 96, OTHER 100.
- **Family map:** WASI/WASI-II -> WASI; WISC*/HAWIK* -> WISC; WAIS* -> WAIS; UNKNOWN -> UNKNOWN; all others (DAS, KBIT-2, WST, WPPSI, GIT) -> OTHER.
- **Test type is heavily confounded with site.** In ABIDE I only 9 of 19 sites have more than one family; the largest site holds 34.7% of WASI, 27.3% of WISC, 49.2% of WAIS and 59.8% of OTHER. In ABIDE II only 5 of 16 sites have more than one family; the largest site holds 64.2% of WISC and 56.2% of WAIS. Some raw types are single-site only: DAS_II_SA (YALE), WST (MAX_MUN), KBIT-2 (ABIDEII-BNI_1), WAIS-IV-NL (ABIDEII-KUL_3). UNKNOWN is 131 ABIDE I people at UM_1 and UM_2 only. A test-type split is therefore also close to a site split, and it cannot cleanly separate scale noise from site effects.

#### Protocol

- **Fixed model:** identical to Experiments 2 and 3. Subject edge z-scoring, confound residualisation of edges and target on age, sex, mean FD and diagnosis, ridge alpha tuned by inner 4-fold site-grouped CV on MSE inside each outer training set, covariate add-back. Every split is grouped by site; no test-site labels and no test-fold tuning.
- **Target modes:**
  - `raw`: raw FIQ reference.
  - `type_z`: FIQ z-scored inside each FIQ test-type family using outer-training mean and SD only. Test predictions are mapped back to raw FIQ with the training family mean/SD (global training mean/SD if that family has fewer than 10 training subjects or invalid SD).
  - `site_z`: FIQ z-scored inside each scanning site using outer-training mean and SD only (sites with fewer than 5 training subjects or invalid SD use global training stats). Held-out sites have no site statistics, so test predictions are mapped back to raw FIQ with the global training mean/SD. All target statistics and mapping parameters come from outer-training subjects only.
- **Splits:** first 5 random site-grouped 6-fold designs from Experiment 2 (`SEED + 1000 * rep`, reps 0-4), same people and folds for every target mode. CC200 and CC400 share folds; ABIDE II HCP2016 and Gordon2014 share folds. Raw mode reproduces Experiment 3's first-5 raw reference exactly (CC200 0.2527, CC400 0.2373, HCP2016 0.3906, Gordon2014 0.3787; rep 0 CC200 0.2628).
- **Scoring:** out-of-fold raw-FIQ predictions are scored against raw FIQ: Pearson r, R², MAE, high/low formula (`50% + arcsin(r)/pi` at median r), empirical high/low (training-fold median FIQ), and count of splits with r > 0.20 and r >= 0.50. For `type_z` we also report `r_harmonized`: prediction and test target both in the training-family z scale (using training family mean/SD; no test labels used for scaling).
- **Type-split models:** fixed raw-FIQ model ran inside each FIQ family and each raw test type with at least 30 people and at least 3 sites. Groups with fewer than 30 people or fewer than 3 sites were skipped. Folds use the same seeds and site grouping inside the group with `n_folds = min(6, group sites)`; inner 4-fold site-grouped tuning uses the training group only. Groups with 6 or fewer sites are leave-one-site-out: each site is its own fold, and the 5 seeds only permute fold labels, so those repeated designs give identical out-of-fold predictions and are not independent repeats.

#### Target harmonisation results (fixed model, first 5 site-grouped splits)

| Dataset | Target | Median r | IQR r | Range r | R² | MAE | High/low formula | High/low empirical | Splits r > 0.20 | Splits r >= 0.50 |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| ABIDE I CC200 (n=962, 19 sites, 19,900 edges) | raw | **0.2527** | 0.2475 to 0.2624 | 0.2396 to 0.2628 | 0.0632 | 11.49 | 54.66% | 60.40% | 5/5 | 0/5 |
| ABIDE I CC200 | type_z | 0.1547 | 0.1356 to 0.1672 | 0.1245 to 0.2069 | -0.0059 | 11.99 | 52.83% | 54.47% | 1/5 | 0/5 |
| ABIDE I CC200 | site_z | 0.2448 | 0.2445 to 0.2579 | 0.2363 to 0.2623 | 0.0599 | 11.50 | 54.51% | 60.91% | 5/5 | 0/5 |
| ABIDE I CC400 (n=962, 19 sites, 76,636 edges) | raw | **0.2373** | 0.2364 to 0.2457 | 0.2204 to 0.2558 | 0.0472 | 11.57 | 54.37% | 59.77% | 5/5 | 0/5 |
| ABIDE I CC400 | type_z | 0.1547 | 0.1521 to 0.1719 | 0.1442 to 0.2090 | -0.0159 | 12.00 | 52.83% | 55.41% | 1/5 | 0/5 |
| ABIDE I CC400 | site_z | 0.2282 | 0.2185 to 0.2372 | 0.2136 to 0.2443 | 0.0455 | 11.57 | 54.20% | 58.84% | 5/5 | 0/5 |
| ABIDE II HCP2016 (n=866, 16 sites, 71,631 edges) | raw | **0.3906** | 0.3898 to 0.4044 | 0.3887 to 0.4116 | 0.1453 | 11.18 | 57.32% | 62.12% | 5/5 | 0/5 |
| ABIDE II HCP2016 | type_z | 0.3706 | 0.3682 to 0.3759 | 0.3542 to 0.3861 | 0.1193 | 11.41 | 56.92% | 62.36% | 5/5 | 0/5 |
| ABIDE II HCP2016 | site_z | 0.3857 | 0.3852 to 0.3890 | 0.3835 to 0.4054 | 0.1429 | 11.15 | 57.22% | 63.16% | 5/5 | 0/5 |
| ABIDE II Gordon2014 (n=866, 16 sites, 61,776 edges) | raw | **0.3787** | 0.3760 to 0.3909 | 0.3735 to 0.3927 | 0.1366 | 11.31 | 57.08% | 62.59% | 5/5 | 0/5 |
| ABIDE II Gordon2014 | type_z | 0.3495 | 0.3494 to 0.3531 | 0.3252 to 0.3594 | 0.0960 | 11.56 | 56.51% | 61.78% | 5/5 | 0/5 |
| ABIDE II Gordon2014 | site_z | 0.3705 | 0.3704 to 0.3725 | 0.3688 to 0.3810 | 0.1334 | 11.33 | 56.92% | 62.12% | 5/5 | 0/5 |

- **Raw FIQ is the best target on every dataset.** `type_z` loses -0.0980 r on CC200, -0.0827 on CC400, -0.0200 on HCP2016 and -0.0292 on Gordon2014. `site_z` is close to raw but loses on every dataset: -0.0078, -0.0091, -0.0049 and -0.0082 r. Neither harmonised target helps, so raw FIQ is carried into the full model; the full-model numbers in the usual format are the `raw` rows above.
- **Harmonised-scale diagnostic.** In the training-family z space, `type_z` median r is 0.2517 (CC200), 0.2379 (CC400), 0.3908 (HCP2016) and 0.3698 (Gordon2014), against raw-target 0.2527, 0.2373, 0.3906 and 0.3787. It is essentially the raw baseline on CC200/CC400/HCP2016 and slightly worse on Gordon2014; it never gives a clear gain. When mapped back to raw FIQ, `type_z` loses more because it does not predict the between-test-type mean differences.
- **Fallbacks:** ABIDE I `type_z` used the global fallback once across 5 reps (one fold had a family with fewer than 10 training subjects); ABIDE II `type_z` used no fallbacks. ABIDE II `site_z` used the global site-stat fallback for the 2-person ABIDEII-UCLA_1 site in 5 of 5 reps; held-out test sites always map back with the training global mean/SD by design.
- Non-primary `r_harmonized` for `site_z` (0.2703 CC200, 0.2468 CC400, 0.3988 HCP2016, 0.3858 Gordon2014) pools fold-specific training-global standardisation; it is not a raw-FIQ score and did not translate into raw-scale gains, so we do not use it to claim improvement.

#### FIQ test-type split results (fixed raw-FIQ model inside each group)

Family groups:

| Dataset | Family | n | Sites | Median r | Range r | High/low formula | High/low empirical |
|---|---|---:|---:|---:|---|---:|---:|
| ABIDE I CC200 | WASI | 504 | 10 | 0.1580 | 0.1402 to 0.1806 | 52.89% | 58.33% |
| ABIDE I CC200 | WISC | 176 | 10 | 0.0730 | 0.0508 to 0.1166 | 51.33% | 59.66% |
| ABIDE I CC200 | WAIS | 59 | 6 | -0.0141 | -0.0141 to -0.0141 | 49.74% | 57.63% |
| ABIDE I CC200 | OTHER | 92 | 3 | -0.2791 | -0.2791 to -0.2791 | 44.84% | 65.22% |
| ABIDE I CC400 | WASI | 504 | 10 | 0.1778 | 0.1568 to 0.1934 | 53.26% | 56.94% |
| ABIDE I CC400 | WISC | 176 | 10 | 0.0850 | 0.0595 to 0.1193 | 51.55% | 55.68% |
| ABIDE I CC400 | WAIS | 59 | 6 | 0.0541 | 0.0541 to 0.0541 | 50.99% | 57.63% |
| ABIDE I CC400 | OTHER | 92 | 3 | -0.2569 | -0.2569 to -0.2569 | 45.26% | 66.30% |
| ABIDE II HCP2016 | WASI | 344 | 11 | 0.2988 | 0.2739 to 0.3067 | 55.53% | 63.95% |
| ABIDE II HCP2016 | WISC | 326 | 5 | 0.3346 | 0.3346 to 0.3346 | 56.22% | 56.75% |
| ABIDE II HCP2016 | WAIS | 96 | 4 | -0.0396 | -0.0396 to -0.0396 | 49.28% | 50.00% |
| ABIDE II HCP2016 | OTHER | 100 | 5 | -0.2347 | -0.2347 to -0.2347 | 45.68% | 43.00% |
| ABIDE II Gordon2014 | WASI | 344 | 11 | 0.2472 | 0.2339 to 0.2622 | 54.56% | 62.50% |
| ABIDE II Gordon2014 | WISC | 326 | 5 | 0.3844 | 0.3844 to 0.3844 | 57.20% | 60.12% |
| ABIDE II Gordon2014 | WAIS | 96 | 4 | -0.0990 | -0.0990 to -0.0990 | 48.19% | 50.00% |
| ABIDE II Gordon2014 | OTHER | 100 | 5 | -0.2355 | -0.2355 to -0.2355 | 45.66% | 41.00% |

Raw test-type groups that met the n >= 30 and sites >= 3 rule:

| Dataset | Raw test type | n | Sites | Median r | Range r | High/low formula | High/low empirical |
|---|---|---:|---:|---:|---|---:|---:|
| ABIDE I CC200 | WASI | 504 | 10 | 0.1580 | 0.1402 to 0.1806 | 52.89% | 58.33% |
| ABIDE I CC200 | WISC_IV_FULL | 90 | 4 | -0.1847 | -0.1847 to -0.1847 | 46.61% | 45.56% |
| ABIDE I CC200 | WAIS_III | 56 | 4 | -0.0529 | -0.0529 to -0.0529 | 49.04% | 55.36% |
| ABIDE I CC400 | WASI | 504 | 10 | 0.1778 | 0.1568 to 0.1934 | 53.26% | 56.94% |
| ABIDE I CC400 | WISC_IV_FULL | 90 | 4 | -0.2635 | -0.2635 to -0.2635 | 45.14% | 44.44% |
| ABIDE I CC400 | WAIS_III | 56 | 4 | 0.0078 | 0.0078 to 0.0078 | 50.14% | 62.50% |
| ABIDE II HCP2016 | WASI | 218 | 8 | 0.2025 | 0.1887 to 0.2174 | 53.72% | 61.01% |
| ABIDE II HCP2016 | WASI-II | 126 | 3 | -0.1961 | -0.1961 to -0.1961 | 46.40% | 60.32% |
| ABIDE II HCP2016 | WISC-IV | 319 | 4 | 0.3565 | 0.3565 to 0.3565 | 56.65% | 58.31% |
| ABIDE II Gordon2014 | WASI | 218 | 8 | 0.1565 | 0.1456 to 0.1733 | 52.87% | 59.17% |
| ABIDE II Gordon2014 | WASI-II | 126 | 3 | -0.1537 | -0.1537 to -0.1537 | 47.19% | 62.70% |
| ABIDE II Gordon2014 | WISC-IV | 319 | 4 | 0.4055 | 0.4055 to 0.4055 | 57.62% | 61.44% |

- **Within-type models are mostly below the full mixed cohort.** On ABIDE I CC200 the full-cohort raw r is 0.2527, but WASI is 0.1580 and WISC is 0.0730; on CC400 full raw is 0.2373, WASI 0.1778 and WISC 0.0850. On ABIDE II HCP2016 full raw is 0.3906, but WASI is 0.2988, WISC 0.3346 and WISC-IV 0.3565. On Gordon2014 full raw is 0.3787, WASI 0.2472; WISC is 0.3844 and WISC-IV 0.4055, the only feasible group clearly above its full-cohort raw value (+0.0268). That WISC-IV Gordon result is one leave-one-site-out design on 4 sites and does not replicate on HCP2016 (0.3565 vs 0.3906), so it is not robust evidence that mixing IQ scales adds major noise.
- **Skipped type groups (fewer than 30 people or fewer than 3 sites):** ABIDE I: UNKNOWN (n=131, 2 sites), DAS_II_SA (55, 1), WST (36, 1), WISC (28, 2), WISC_IV_4_SUBTESTS (29, 2), WISC_III (15, 2), HAWIK_IV (14, 1), WAIS (3, 2), GIT (1, 1). ABIDE II: KBIT-2 (55, 1), WAIS-III (66, 2), WAIS-IV-NL (26, 1), DAS-II early year (27, 2), DAS-II school age (15, 2), WISC-V (4, 1), WISC-III (3, 2), WAIS-IV (2, 2), WPPSI-III (1, 1), WAIS-III-NL (1, 1), WAIS-IV-NL (10 subtests) (1, 1), DAS-PreSchool (1, 1), DAS-School (1, 1).
- **Small groups are unstable, not informative.** WAIS and OTHER have few sites and tiny or singleton held-out sites; some folds extrapolate covariates far outside the training range. Example: ABIDE II OTHER has MAE 59.84 and R² -31.76 because the 55-person ABIDEII-BNI_1 site is held out as a block while training ages have a much narrower range. Their negative r values do not show that within-scale IQ is unpredictable; they show that this fixed model does not transfer to those tiny site-grouped subsets. Every fitted group had 0/5 splits with r >= 0.50.

#### What we learned

1. **Target harmonisation did not help.** Both training-only target transforms lost on raw FIQ: `type_z` lost 0.020 to 0.098 r and `site_z` lost 0.005 to 0.009 r across all four datasets. Raw FIQ remains the best target and was carried into the full model; no new better target exists to carry forward.
2. **Removing test-type scale differences does not reveal hidden signal.** Even in the harmonised family-z space, `type_z` matched or slightly underperformed the raw baseline (0.2517 vs 0.2527 CC200; 0.2379 vs 0.2373 CC400; 0.3908 vs 0.3906 HCP2016; 0.3698 vs 0.3787 Gordon2014). Mixing IQ scales is not the main ceiling in this fixed model.
3. **Within-type fits are mostly lower and heavily confounded with site.** Feasible groups mostly fall below the full mixed cohort; the single exception (ABIDE II Gordon WISC-IV 0.4055 vs full 0.3787) is one leave-one-site-out design, does not replicate on HCP2016, and stays below r = 0.50. Test type and site overlap strongly, so this analysis cannot isolate scale noise from site differences.
4. **Owner targets remain unmet.** The new r >= 0.50 target and the published record 0.46 were not beaten. The best Experiment 4 full-cohort median r is 0.3906 (ABIDE II HCP2016 raw FIQ); the best feasible type-split median r is 0.4055 (ABIDE II Gordon WISC-IV, 4 sites, one leave-one-site-out design). Best Experiment 4 high/low accuracy by the formula is 57.32% (HCP2016 raw) and empirically 63.16% (HCP2016 site_z); the 65% checkpoint and 90% goal are not met. The lab's overall best formula high/low remains Experiment 3 motion scrubbing on HCP2016 at 57.42% (63.51% empirical).
5. **Next lever is domain-general harmonisation.** Since the target transform is not the bottleneck, Experiment 5 tests stronger unsupervised site-invariance methods (CORAL, invariant risk penalties, adversarial site classifier) against subject z-scoring.

#### Caveats and honesty notes

- **5 splits, not 20.** Experiment 4 uses the first 5 Experiment 2 site-grouped 6-fold designs. Raw reference reproduces Experiment 3's first-5 numbers; Experiment 2's 20-split medians (0.2462 CC200, 0.2368 CC400, 0.3902 HCP2016) remain the pre-registered results.
- **Test-type source.** ABIDE I test type comes from the PCP phenotype `FIQ_TEST_TYPE` keyed by `FILE_ID`. ABIDE II test type comes from a public mirror of the ABIDE II phenotype table, not from the NITRC website (which is behind a bot challenge); baseline rows matched all 866 cohort FIQ values exactly, and duplicate run rows had identical FIQ/test type. We did not independently re-verify every row against NITRC.
- **Families are a pre-specified grouping.** WASI/WASI-II, WISC/HAWIK, WAIS and OTHER were grouped to reduce the 12-16 raw test types to usable sizes. Exact raw-type splits are also reported. Different groupings could give different subgroup numbers.
- **Thresholds and fallbacks were fixed in advance.** `type_z` falls back to global training mean/SD when a family has fewer than 10 training subjects or invalid SD; `site_z` uses global training stats when a training site has fewer than 5 subjects or invalid SD. Test sites never have site statistics, so they map back with global training stats. No threshold was tuned on outer test folds.
- **Repeated seeds are not independent repeats for small groups.** For groups with 6 or fewer sites, every site is its own fold; repeated seeds only reorder folds and give identical out-of-fold predictions. The 5-rep median for those groups is one leave-one-site-out estimate, not 5 independent designs.
- **Small-group failures.** Tiny site-grouped groups have extreme covariate extrapolation on held-out sites and wildly negative R²/MAE (for example ABIDE II OTHER). We report them but do not use them to claim that IQ is unpredictable within a test type. We did not change the fixed model or add covariate clipping after seeing these results.
- **No test labels enter target scaling.** `type_z` and `site_z` use outer-training mean/SD only; evaluated test predictions are mapped back to raw FIQ using training statistics only. `r_harmonized` uses training family stats for both prediction and test target; it is a diagnostic, not the primary raw-FIQ score.

#### Artifacts

- Shared helpers: `experiments/exp4_common.py`
- Target-mode evaluator: `experiments/exp4_model.py`
- FIQ test-type split evaluator: `experiments/exp4_type_splits.py`
- Combiner: `experiments/exp4_combine.py`
- Combined results: `experiments/results/exp4_results.json`
- Per-dataset target results: `experiments/results/exp4_cc200.json`, `experiments/results/exp4_cc400.json`, `experiments/results/exp4_abide2_hcp.json`, `experiments/results/exp4_abide2_gordon.json`
- Per-dataset type-split results: `experiments/results/exp4_type_splits_cc200.json`, `experiments/results/exp4_type_splits_cc400.json`, `experiments/results/exp4_type_splits_abide2_hcp.json`, `experiments/results/exp4_type_splits_abide2_gordon.json`
- Runtime: 244.6 s total for all four target-mode runs (52.5 s CC200, 75.8 s CC400, 58.6 s HCP2016, 57.7 s Gordon2014) and 91.7 s for all four type-split runs (13.2 s, 37.6 s, 21.3 s, 19.6 s) on the 2-core VM.

## Queue update after Experiment 4

1. **Experiment 5 - Domain-general harmonisation (next).** Try stronger unsupervised site-invariance methods (CORAL, invariant risk penalties, adversarial site classifier) that do not need test-site labels, and compare against subject z-scoring. Why next: Experiment 4 shows changing the FIQ target does not move r, and test-type splits are confounded with site; the remaining lever in the current plan is stronger site-invariant representations.
2. **Experiment 6 - Better graph features.** Test spectral and thresholded graph summaries plus node-level features with elastic net, and check whether they add anything on top of the confound-removal model.
3. **After that - External replication.** Recheck the best pre-registered recipe on an independent cohort with repeated scans, since ABIDE II remains the strongest result and test-retest had only 18 pairs.

## Experiment 5 - Honest reliability ceiling

**Date:** 2026-12-31  
**Question:** Given the reliability of 6-minute resting-state scans and IQ tests, what observed correlation r can an honest IQ model reach? What is needed for r = 0.50, 0.71 and 0.95?  
**Status:** Complete. This is a ceiling calculation, not a new prediction model. No estimate beats the 0.457 published HCP record. At 6-minute ABIDE reliability the calibrated model reaches about r = 0.25 to 0.35; r = 0.50, 0.71 and 0.95 are not reachable by brain reliability alone under this model.

#### Method and inputs

- **Formula:** `r_observed = r_true * sqrt(rel_brain * rel_iq)`. Here `r_true` is the correlation between the true stable brain trait and true stable IQ; `rel_brain` is the reliability of the brain measure; `rel_iq` is the reliability of the IQ measure. This is the standard attenuation formula for classical measurement error.
- **Published inputs (supplied with this experiment, not re-derived here):**
  - Published HCP observed correlation: **0.457** at high reliability.
  - HCP 60-minute functional connectivity (FC) reliability: **above 0.96**; we use **0.96** as the lower bound.
  - Published 6-minute resting-state edge ICC (intraclass correlation, a reliability measure): **about 0.29**.
  - NIH Toolbox composite reliability: **0.79 fluid** and **0.86 total**.
- **Calibration to reproduce 0.457:** using total IQ reliability 0.86 gives `r_true = 0.457 / sqrt(0.96 * 0.86) = 0.5030`. Using fluid IQ reliability 0.79 gives `r_true = 0.457 / sqrt(0.96 * 0.79) = 0.5248`. Both calibrations reproduce 0.457 at 60-minute HCP reliability by construction.
- **Experiment 3 reliability used:** raw Fisher-z edge vectors, split-half and test-retest medians. Split-half: ABIDE I CC200 0.5688, CC400 0.5283; ABIDE II HCP2016 0.4559, Gordon2014 0.4064. Test-retest (18 ABIDE II pairs, only 1 of 18 in the 866-person model cohort): HCP2016 0.3676, Gordon2014 0.3062. Other Experiment 3 variants are in `experiments/results/exp5_ceiling.json`; partial correlation is lower (.14 to .38), which would lower the ceiling further.

#### Attainable observed r at each brain reliability

All values use total IQ reliability 0.86 unless stated. Using fluid IQ reliability 0.79 consistently at both ends gives the same attainable r; if the published 0.457 used total IQ (0.86) but ABIDE FIQ behaves more like fluid IQ (0.79), multiply the ABIDE rows by 0.9585 (for example 0.2512 becomes 0.2407).

| Brain reliability source | rel_brain | Attainable observed r |
|---|---:|---:|
| Published 6-minute rest edge ICC | 0.2900 | **0.2512** |
| Experiment 3 test-retest, ABIDE II Gordon2014 raw | 0.3062 | 0.2581 |
| Experiment 3 test-retest, ABIDE II HCP2016 raw | 0.3676 | 0.2828 |
| Experiment 3 split-half, ABIDE II Gordon2014 raw | 0.4064 | 0.2973 |
| Experiment 3 split-half, ABIDE II HCP2016 raw | 0.4559 | 0.3149 |
| Experiment 3 split-half, ABIDE I CC400 raw | 0.5283 | 0.3390 |
| Experiment 3 split-half, ABIDE I CC200 raw | 0.5688 | 0.3518 |
| Reference: HCP 60-minute FC reliability | 0.9600 | 0.4570 (calibration point) |

- **What 6-minute ABIDE scans can reach:** about **r = 0.25** at the published 6-minute edge ICC of 0.29, and **r = 0.26 to 0.35** across Experiment 3's own test-retest and split-half reliability values. This is well below 0.50.
- **Check against our observed results:** ABIDE I CC200 raw r = 0.2527 sits at the 0.2512 estimate. ABIDE II HCP2016 raw r = 0.3906 and best motion-scrub r = 0.3955 are above the 0.258 to 0.352 attenuation range, while still below the 0.457 record. The simple attenuation model is a benchmark, not a strict cap; the model may also pick up non-brain variance such as age, sex, motion or cohort differences, and the 18-pair test-retest reliability sample is small and mostly outside the model cohort. This analysis does not claim the record is beaten on any dataset or estimate.
- **Perfect brain reliability cap:** with the calibrated `r_true` (0.503 for total IQ) and IQ reliability 0.86, even perfect brain reliability (`rel_brain = 1`) caps observed r at **0.4664**. It cannot reach 0.50 without a higher `r_true` or higher IQ reliability.

#### What is needed for r = 0.50, 0.71 and 0.95

A required `r_true` above 1 is impossible, because a correlation cannot exceed 1.

| Target observed r | Required `r_true` at 6-min ICC 0.29 (IQ total 0.86 / fluid 0.79) | Required `r_true` at Experiment 3 test-retest HCP 0.3676 | Required `r_true` at optimistic split-half CC200 0.5688 | Required `r_true` at HCP 60-min 0.96 | Required brain reliability at calibrated `r_true` 0.503 and IQ 0.86 | Required IQ reliability at calibrated `r_true` and perfect brain |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 1.001 / 1.045 | 0.889 | 0.715 | 0.550 | 1.15 (impossible) | 0.988 (needs near-perfect IQ reliability; current 0.86) |
| 0.71 | 1.422 / 1.483 | 1.263 | 1.015 | 0.781 | 2.32 (impossible) | 1.99 (impossible) |
| 0.95 | 1.902 / 1.985 | 1.690 | 1.358 | 1.046 | 4.15 (impossible) | 3.57 (impossible) |

- **r = 0.50:** at 6-minute ICC 0.29 it needs `r_true` = 1.001 with IQ reliability 0.86, slightly above 1 and therefore not attainable under this model. Even the optimistic ABIDE I split-half reliability 0.5688 needs `r_true` = 0.715, far above the calibrated 0.503. At HCP 60-minute reliability 0.96 it needs `r_true` = 0.550.
- **r = 0.71:** at 6-minute ICC 0.29 it needs `r_true` = 1.422 (impossible). Even the optimistic split-half 0.5688 needs `r_true` = 1.015 (impossible). At HCP 60-minute reliability 0.96 it needs `r_true` = 0.781, well above 0.503.
- **r = 0.95:** at 6-minute ICC 0.29 it needs `r_true` = 1.902 (impossible). Even at HCP 60-minute reliability 0.96 it needs `r_true` = 1.046 (impossible). Also, with perfect brain reliability and `r_true` = 1, IQ reliability 0.86 caps observed r at `sqrt(0.86) = 0.927`, below 0.95; reaching 0.95 needs IQ reliability at least 0.9025 even with perfect brain reliability and `r_true` = 1.
- **Plain reading:** at 6-minute ABIDE reliability, r around 0.25 to 0.35 is what this attenuation model allows. The target r = 0.50 needs either a much longer or more reliable brain measure or a higher true correlation and better IQ reliability. r = 0.71 and 0.95 are outside the reach of 6-minute ABIDE data under this model; 0.95 is also outside reach at 60-minute HCP reliability with current IQ reliability.

#### Caveats and honesty notes

- The 0.457 observed HCP value and the published reliability inputs (60-min FC >0.96, 6-min edge ICC ~0.29, NIH Toolbox fluid 0.79 and total 0.86) were supplied with this experiment; we did not re-derive them from raw data. We used 0.96 as the lower bound for "above 0.96".
- The attenuation formula assumes independent classical measurement error and a single true-score correlation. It is a benchmark, not a strict upper bound for every possible model. ABIDE II's observed r = 0.3955 is above the Experiment 3 reliability range (0.258 to 0.352), which shows this limitation; it is still below 0.457, and we do not claim the record is beaten.
- Experiment 3 reliability is measured on edge vectors, not directly on the trait-relevant brain signal. Split-half shares session noise and overstates day-to-day reliability. Test-retest has only 18 ABIDE II pairs and only 1 of 18 is in the 866-person model cohort. Raw Fisher-z is primary; partial correlation reliability is lower (.14 to .38), which would lower the ceiling.
- NIH Toolbox composite reliability is used as a proxy for IQ reliability; ABIDE FIQ tests may have different reliability. Lower IQ reliability lowers every attainable r.
- No Experiment 5 estimate beats 0.457. All numbers are ceilings or requirements under the stated model, not new model results.

#### Artifacts

- Script: `experiments/exp5_ceiling.py`
- Results JSON: `experiments/results/exp5_ceiling.json`

## Queue update after Experiment 5

- **Owner cancelled site-harmonisation work.** No Experiment 5 CORAL, invariant-risk or adversarial site-classifier runs. The methods review says gains must come from the target and the data.
- **Next focus:** better target and data. Longer or repeated scans, better IQ measurement and richer brain features are needed; the ceiling analysis shows that 6-minute ABIDE reliability caps r near 0.25 to 0.35 under this model, and 0.50, 0.71 and 0.95 need much higher true correlation and reliability.
- **Experiment 6 - Better graph features** remains queued if it can add signal beyond the fixed model.


## Experiment 7 - HCP task fMRI vs rest for NIH Toolbox cognition

**Date:** 2026-12-31. **Status:** complete. **Cohort:** HCP Young Adult 1200 (3T), first 300 complete subjects sorted by ID. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted).

**Question.** Does a working-memory task fMRI scan beat resting-state connectivity on the same people for predicting NIH Toolbox cognition? Published anchors from the methods review: HCP 2-back vs 0-back r = 0.50 on 967 people, rest r = 0.26, 2025 stack of task contrasts, task connectivity, rest connectivity and structural MRI about 0.60.

#### Data and cohort protocol

- **Source:** HCP open-access S3, bucket `hcp-openaccess`, prefix `HCP_1200/`, region us-east-1. The S3 key file was kept outside the repository (`~/hcp-s3.txt`, chmod 600) and is never printed or committed.
- **Behavior:** public open-access mirror of the HCP unrestricted behavioral CSV (`unrestricted_HCP_behavioral.csv`, 1,206 unique subjects). Age was banded (`22-25`, `26-30`, `31-35`, `36+`); we used band midpoints and coded `36+` as 38. Sex was M/F.
- **Availability:** 1,187 subjects had `CogTotalComp_AgeAdj`; 996 of them also had WM `cope11` (MSMAll), four cleaned MSMAll rest runs, two MSMAll WM task runs and all six motion files. We selected the first 300 by sorted subject ID.
- **Selected cohort:** n = 300; target mean 112.91, SD 21.24; age mean 29.0; male fraction 0.47; mean relative RMS motion 0.0892 (task) and 0.0897 (rest).
- **Scaling:** a first pass on the first 200 complete subjects gave task activation median r = 0.4310 and rest connectivity 0.1297; the task estimate rose with sample size, so before final evaluation we extended the cohort to the first 300 complete subjects. The first 200 rows are unchanged in the 300-person cohort.
- **Task activation:** level-2 2-back minus 0-back `cope11` from `tfMRI_WM_hp200_s2_level2_MSMAll.feat`, mean over the 360 Glasser MMP cortical parcels. Cortical grayordinates only (59,412 of 91,282; subcortical, cerebellar and brainstem grayordinates excluded).
- **Rest connectivity:** four cleaned MSMAll resting-state runs (`rfMRI_REST{1,2}_{LR,RL}_Atlas_MSMAll_hp2000_clean.dtseries.nii`), 360 parcel mean time series, Pearson correlation, Fisher-z, averaged over the four runs; 64,620 edges.
- **Task connectivity:** two MSMAll WM task runs (`tfMRI_WM_{LR,RL}_Atlas_MSMAll.dtseries.nii`), same 360-parcel Fisher-z FC averaged over the two runs; 64,620 edges. No `hp2000_clean` task dtseries exists.
- **Motion:** mean relative RMS per run from `Movement_RelativeRMS_mean.txt`; task motion is the mean of the two WM runs, rest motion the mean of the four rest runs.
- **Streaming:** raw dtseries files were never saved. S3 HTTP Range requests read grayordinate-major chunks of 6,000 grayordinates in parallel, reduced them to parcel means with a sparse parcel-averaging matrix, and discarded each chunk after use. Only small per-subject vectors were written under `~/hcp_cache/exp7/` (outside git). The CIFTI dtseries layout is grayordinate-major (`[91282, T]` row-major; nibabel exposes it transposed as `(T, 91282)`); an initial time-major read was caught by a run-to-run edge correlation of 0.99 and implausible parcel variance and fixed before extraction.
- **Run reliability:** median run-to-run edge correlation 0.746 for rest (4 runs) and 0.468 for task (2 WM runs).

#### Pre-registered model

- Same recipe as Experiments 2/3, unchanged: subject z-score → inside each outer-training split, residualise both features and target on covariates (age, sex, motion) with an intercept, fit ridge on the residualised features and target, add the linear covariate part back → ridge alpha chosen by inner 4-fold subject-unique CV (MSE, alphas 0.01 to 100000) → 20 random subject-unique 10-fold CV partitions.
- **One-site adaptation:** ABIDE used site-grouped folds; HCP is one scanning cohort, so inner and outer folds are subject-unique (GroupKFold groups = subject ID inside each outer-training set; outer random balanced 10-fold partitions).
- **Target scaling, feature scaling, confound model and alpha tuning** use outer-training subjects only.
- **Feature-level stacks** subject-z-score each block separately and concatenate the z-scored blocks; **NNLS prediction stack** uses the lab Experiment 1 stacking convention: inside each outer-training split, task and rest base models produce inner 4-fold subject-unique OOF predictions and outer-train test predictions; non-negative weights are fitted on the inner-OOF predictions only.
- **Metrics:** out-of-fold Pearson r, 95% CI = 2.5–97.5 percentile of r over the 20 split designs, R², MAE, high/low accuracy by formula 50 + degrees(arcsin(r))/π and empirical train-fold median threshold, within 10 and 15 points.

#### Results

Target: `CogTotalComp_AgeAdj`, n = 300, 20 random subject-unique 10-fold splits per model. Values are medians over splits unless noted. 95% CI is the split-design interval.

| Model | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task activation (2BK-0BK, 360 parcels) | 360 | 0.5134 | [0.4957, 0.5234] | 0.2631 | 14.64 | 59.83% | 66.33% | 40.7% | 58.7% |
| Rest connectivity (4 runs, 64,620 edges) | 64,620 | 0.2268 | [0.1885, 0.2595] | 0.0379 | 16.94 | 54.17% | 57.00% | 35.3% | 51.8% |
| Task + rest stack (concatenated features) | 64,980 | 0.2362 | [0.2171, 0.2819] | 0.0404 | 16.89 | 54.35% | 58.17% | 36.0% | 51.7% |
| Task + rest stack (NNLS predictions) | 0 | 0.5047 | [0.4892, 0.5242] | 0.2544 | 14.74 | 59.65% | 67.00% | 39.7% | 58.7% |
| Task connectivity (2 WM runs, 64,620 edges) | 64,620 | 0.2664 | [0.2380, 0.2975] | 0.0447 | 16.97 | 54.92% | 59.00% | 35.7% | 51.3% |
| All-three stack (features) | 129,600 | 0.2740 | [0.2346, 0.3100] | 0.0520 | 16.81 | 55.06% | 61.00% | 36.0% | 51.7% |

- Task + rest best stack: Task + rest stack (NNLS predictions) median r = 0.5047.

#### What we learned

- **Task beat rest on the same 300 people:** task activation median r = 0.5134 (95% CI [0.4957, 0.5234]) versus rest connectivity r = 0.2268 (95% CI [0.1885, 0.2595]), difference Δr = 0.2865. The split-design intervals do not overlap. Both use the same pre-registered model and the same people.
- **Task + rest stacks:** feature concatenation 0.2362; NNLS prediction stack 0.5047; all-three feature stack 0.2740; mean NNLS weights task 0.96, rest 0.11; task activation alone 0.5134; best stack 0.5047. At n = 300 no stack beat task activation alone; feature concatenation is dominated by the 64,620 rest edges against 360 task activation columns, and the NNLS stack gives rest connectivity only a small weight.
- **Task accuracy and error:** R² = 0.2631, MAE = 14.64 NIH Toolbox points, high/low formula 59.83% and empirical 66.33%, within 10 points 40.7%, within 15 points 58.7%.
- **Task connectivity:** median r = 0.2664 (95% CI [0.2380, 0.2975]) alone; all-three feature stack median r = 0.2740.
- **Published anchors:** at n = 300, task activation median r = 0.5134 reached the published ~0.50 task anchor (0.50 on 967 people) and rest connectivity = 0.2268 was close to the published ~0.26 rest anchor (0.26). The 2025 stack ~0.60 also included structural MRI and other task/connectivity blocks we did not run; our best task + rest stack reached 0.5047, so ~0.60 is not confirmed here. What is confirmed is the within-cohort ordering: on these 300 HCP Young Adults the 2-back vs 0-back contrast predicts NIH Toolbox total cognition better than rest connectivity alone; stacks did not beat the task contrast.

#### Caveats and honesty notes

- **Subset and CI meaning:** n = 300 subset of 996 complete subjects; 95% CI is split-design variability on these same people, not sampling uncertainty across people/cohorts (roughly ±0.06 for r at n = 300).
- **Single site:** all subjects are from one HCP Young Adult cohort; outer folds are subject-unique random 10-fold, not site-grouped.
- **Target differs from ABIDE:** CogTotalComp_AgeAdj in healthy young adults, not ABIDE FIQ; age (band midpoint; 36+ as 38) remains in the confound model.
- **Preprocessing as provided:** rest cleaned MSMAll hp2000 runs; task connectivity from MSMAll WM runs (noisier: run-to-run edge r median 0.468 vs rest 0.746); task activation level-2 MSMAll cope11. No extra global-signal regression was added.
- **No structural MRI, no other task contrasts:** the 2025 stack ~0.60 cannot be directly tested here.
- **Stack dilution:** ridge on concatenated features weights features equally; with 360 task columns against 64,620 rest edges the rest block dominates. NNLS prediction stack weights are honest (inner-OOF only) but noisy at n = 300.
- **No data or matrices committed:** only code and small aggregate JSON results are in the repository.

#### Artifacts

- Scripts: `experiments/exp7_task/exp7_common.py`, `select_cohort.py`, `extract_features.py`, `run_model.py`, `site_update.py`, `notebook_update.py`
- Results JSON: `experiments/results/exp7_results.json` and `experiments/results/exp7_*.json`
- Site: `site/public/index.html` (Experiment 7 section and real-numbers table), JSON copies in `site/public/exp7_*.json`

## Queue update after Experiment 7

- **Experiment 7 complete:** on the first 300 complete HCP Young Adults, the 2-back vs 0-back activation contrast beat 4-run rest connectivity under the fixed pre-registered model (median r 0.5134 vs 0.2268); task + rest stacks did not beat the task contrast; task activation reached the published ~0.50 task anchor, rest was close to the published ~0.26 rest anchor, and the 2025 ~0.60 stack (which includes structural MRI) was not tested and is not claimed.
- **Experiment 6 - Better graph features** remains queued on ABIDE.
- **Next for HCP/task:** scale the HCP cohort toward the published 967 (subject-unique streaming extraction is the bottleneck, about 10 s per subject for four rest runs plus two task runs), add structural MRI and other task contrasts for a real 2025-style stack, and test other task contrasts/parcellations and additional NIH Toolbox composites as secondary outcomes.


## Experiment 8 - Full HCP cohort, structural MRI and second task stack

**Date:** 2027-01-01. **Status:** complete. **Cohort:** all 996 HCP Young Adults with complete 3T WM task, four rest runs, two WM task runs, six motion files and CogTotalComp_AgeAdj; relational task models use the 979 complete cases. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted).

**Question.** Scale Experiment 7 from 300 to the full complete HCP Young Adult cohort; add structural MRI per subject; add a second task family (RELATIONAL REL-MATCH); and test regularised regression on concatenated features so the 0.60-style stack is properly tested. Report median r, 95% CI, R², MAE and both high/low accuracy numbers at n = 500, n = 750 and full.

#### Data and cohort protocol

- **Source:** HCP open-access S3, bucket `hcp-openaccess`, prefix `HCP_1200/`, region us-east-1. The S3 key file stayed outside the repository (`~/hcp-s3.txt`, chmod 600) and is never printed or committed.
- **Cohort selection:** 1,187 of 1,206 behavioral subjects had `CogTotalComp_AgeAdj`; 996 had complete WM level-2 cope11 (MSMAll), four cleaned MSMAll rest runs, two MSMAll WM task runs and all six motion files. All 996 were used. n=500 and n=750 are the first 500/750 sorted subject IDs (nested prefixes); full is all 996.
- **Cohort summary:** target mean 113.9956, SD 20.2219; age mean 28.84; male fraction 0.464; mean relative RMS motion task 0.088, rest 0.0873.
- **Structural MRI (complete for all 996):** MSMAll 32k_fs_LR cortical thickness and T1w/T2w myelin (`MyelinMap_BC_MSMAll`) dscalar maps reduced from 59,412 cortical grayordinate values to 360 Glasser parcels; parcel surface area computed from the subject's MSMAll 32k midthickness surf GIFTI triangle areas (each vertex gets one third of adjacent face areas, summed by parcel using the atlasroi mask and MMP labels); 17 FreeSurfer `aseg.stats` subcortical volumes (8 bilateral pairs + brainstem: Left-Thalamus-Proper, Right-Thalamus-Proper, Left-Caudate, Right-Caudate, Left-Putamen, Right-Putamen, Left-Pallidum, Right-Pallidum, Left-Hippocampus, Right-Hippocampus, Left-Amygdala, Right-Amygdala, Left-Accumbens-area, Right-Accumbens-area, Left-VentralDC, Right-VentralDC, Brain-Stem). The structural block has 1,097 columns in four separately per-subject z-scored blocks: thickness 360, area 360, myelin 360, subcortical 17.
- **Relational task (n=979):** `tfMRI_RELATIONAL` level-2 MSMAll activation contrast `REL-MATCH` (contrast list line 4, cope4), mean over 360 Glasser cortical parcels; motion_rel is the mean relative RMS of the two RELATIONAL runs. 17 cohort subjects had no relational cope file and were excluded from relational models only; the complete-case list was fixed by file availability before modelling. Structural derivatives were complete for all 996.
- **Streaming:** structural files (thickness/myelin dscalar ~0.6 MB each, two midthickness surfaces ~0.7 MB each, two atlasroi masks, aseg.stats) and relational cope (~1 MB) were read over S3, reduced in memory to small per-subject vectors, and raw files were never saved. The WM/rest/task-FC features came from the same Range-streamed extraction as Experiment 7 (grayordinate-major chunks of 6,000; raw dtseries never saved). No data, matrices or subject-level files are committed.
- **Target and covariates:** CogTotalComp_AgeAdj. Covariates: task activation/task FC: age, sex, motion_task; rest FC: age, sex, motion_rest; structural alone: age, sex, mean(task, rest) motion; task+structural and all HRF feature stacks: age, sex, motion_task, motion_rest; relational alone: age, sex, motion_rel; WM+relational stack: age, sex, motion_task, motion_rel; full stack: age, sex, motion_task, motion_rest, motion_rel.

#### Pre-registered model (same design, no leakage)

- Subject z-score per feature block (structural measurements are four separate blocks), then inside each outer-training split residualise both features and target on covariates with an intercept, fit ridge on residualised features and target, add the covariate part back; alpha chosen by inner 4-fold subject-unique CV (MSE, alphas 0.01–100000); 20 random subject-unique 10-fold outer partitions. Feature scaling, confound models, target residualisation and alpha tuning use outer-training subjects only.
- **Exact computation:** Exp 8 uses the dual-kernel equivalent of Exp 7's ridge: outer Gram G = Xtr Xtr^T and cross-Gram K = Xte Xtr^T; inner folds centre G blocks with P = I − 11^T/m and eigendecompose the centred inner Gram once for all alphas; outer fit solves (G + alpha I)c = yres. A 300-subject pilot reproduced Experiment 7's rep-0 result exactly (r = 0.516258, identical alphas), confirming the implementation is mathematically the same pre-registered model.
- **Stacks:** all feature-level stacks concatenate the per-block subject-z-scored blocks and fit one ridge with alpha tuned inside outer folds. This is regularised regression on concatenated features, not NNLS on predictions. Exp 7's NNLS prediction stack (n=300) was not rerun at full n.

#### Results

##### Full-cohort and full-stack table

Values are medians across 20 random subject-unique 10-fold splits; 95% CI is the 2.5–97.5 percentile of r across split designs. Target: `CogTotalComp_AgeAdj`.

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task activation (WM 2-back minus 0-back, 360 parcels) | 996 | 360 | 0.5411 | [0.5338, 0.5484] | 0.2928 | 13.67 | 60.43% | 68.47% | 42.8% | 61.3% |
| Rest connectivity (4 runs, 64,620 edges) | 996 | 64,620 | 0.4371 | [0.4251, 0.4548] | 0.1908 | 14.80 | 58.25% | 64.71% | 39.6% | 56.9% |
| Structural MRI alone (thickness + area + myelin + subcortical) | 996 | 1,097 | 0.3396 | [0.3340, 0.3470] | 0.1143 | 15.58 | 56.32% | 60.79% | 37.4% | 55.2% |
| Structural: cortical thickness only | 996 | 360 | 0.2899 | [0.2842, 0.2954] | 0.0840 | 15.85 | 55.36% | 59.39% | 37.2% | 53.6% |
| Structural: surface area only | 996 | 360 | 0.3072 | [0.2841, 0.3264] | 0.0885 | 15.64 | 55.69% | 59.94% | 37.7% | 55.7% |
| Structural: T1w/T2w myelin only | 996 | 360 | 0.2643 | [0.2585, 0.2706] | 0.0698 | 15.97 | 54.88% | 58.79% | 36.8% | 54.9% |
| Structural: subcortical volumes only | 996 | 17 | 0.2578 | [0.2464, 0.2632] | 0.0662 | 16.02 | 54.75% | 58.03% | 36.0% | 54.4% |
| Task + structural stack (concatenated features, ridge) | 996 | 1,457 | 0.5119 | [0.5021, 0.5289] | 0.2528 | 14.16 | 59.80% | 67.17% | 40.7% | 59.1% |
| Task + rest stack (concatenated features, ridge) | 996 | 64,980 | 0.4691 | [0.4430, 0.4909] | 0.2180 | 14.54 | 58.91% | 66.11% | 40.2% | 57.6% |
| Task + structural + rest stack (concatenated features, ridge) | 996 | 66,077 | 0.4755 | [0.4476, 0.5042] | 0.2207 | 14.50 | 59.04% | 66.42% | 40.4% | 57.8% |
| Task connectivity (2 WM runs, 64,620 edges) | 996 | 64,620 | 0.4203 | [0.4068, 0.4307] | 0.1766 | 15.00 | 57.91% | 63.55% | 38.3% | 56.6% |
| Relational activation (REL-MATCH, 360 parcels, n=979) | 979 | 360 | 0.4311 | [0.4164, 0.4467] | 0.1842 | 14.57 | 58.13% | 65.58% | 41.9% | 59.0% |
| WM task activation on the n=979 relational subset | 979 | 360 | 0.5342 | [0.5254, 0.5401] | 0.2854 | 13.65 | 60.28% | 67.98% | 42.8% | 61.1% |
| WM + relational task stack (concatenated features, ridge) | 979 | 720 | 0.5507 | [0.5393, 0.5593] | 0.3004 | 13.46 | 60.64% | 69.77% | 44.8% | 62.5% |
| Full feature stack: WM + relational + structural + task FC + rest FC (n=979) | 979 | 131,057 | 0.5134 | [0.4998, 0.5206] | 0.2627 | 14.01 | 59.83% | 67.06% | 41.8% | 60.5% |

##### Sample-size curve: n = 500, n = 750 and full

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Task activation (WM 2-back minus 0-back) | 500 | 360 | 0.5736 | [0.5634, 0.5780] | 0.3276 | 13.81 | 61.14% | 69.40% | 42.9% | 60.6% |
| Task activation (WM 2-back minus 0-back) | 750 | 360 | 0.5702 | [0.5591, 0.5783] | 0.3249 | 13.79 | 61.07% | 69.20% | 42.1% | 60.9% |
| Task activation (WM 2-back minus 0-back) | 996 | 360 | 0.5411 | [0.5338, 0.5484] | 0.2928 | 13.67 | 60.43% | 68.47% | 42.8% | 61.3% |
| Rest connectivity (4 runs) | 500 | 64,620 | 0.4121 | [0.3850, 0.4350] | 0.1698 | 15.62 | 57.75% | 62.20% | 38.0% | 54.7% |
| Rest connectivity (4 runs) | 750 | 64,620 | 0.4188 | [0.3980, 0.4300] | 0.1753 | 15.40 | 57.88% | 63.60% | 37.0% | 55.1% |
| Rest connectivity (4 runs) | 996 | 64,620 | 0.4371 | [0.4251, 0.4548] | 0.1908 | 14.80 | 58.25% | 64.71% | 39.6% | 56.9% |
| Structural MRI alone | 500 | 1,097 | 0.3407 | [0.3155, 0.3625] | 0.1159 | 16.16 | 56.34% | 59.30% | 35.6% | 53.6% |
| Structural MRI alone | 750 | 1,097 | 0.3407 | [0.3097, 0.3493] | 0.1158 | 16.03 | 56.34% | 60.93% | 36.5% | 53.5% |
| Structural MRI alone | 996 | 1,097 | 0.3396 | [0.3340, 0.3470] | 0.1143 | 15.58 | 56.32% | 60.79% | 37.4% | 55.2% |
| WM task + structural stack | 500 | 1,457 | 0.5270 | [0.5146, 0.5334] | 0.2713 | 14.49 | 60.12% | 67.20% | 39.6% | 58.0% |
| WM task + structural stack | 750 | 1,457 | 0.5302 | [0.5121, 0.5403] | 0.2734 | 14.37 | 60.19% | 67.73% | 39.1% | 57.4% |
| WM task + structural stack | 996 | 1,457 | 0.5119 | [0.5021, 0.5289] | 0.2528 | 14.16 | 59.80% | 67.17% | 40.7% | 59.1% |
| WM task + rest stack | 500 | 64,980 | 0.4361 | [0.4212, 0.4587] | 0.1857 | 15.46 | 58.23% | 62.60% | 38.4% | 54.9% |
| WM task + rest stack | 750 | 64,980 | 0.4492 | [0.4239, 0.4674] | 0.2007 | 15.19 | 58.50% | 64.60% | 38.1% | 55.3% |
| WM task + rest stack | 996 | 64,980 | 0.4691 | [0.4430, 0.4909] | 0.2180 | 14.54 | 58.91% | 66.11% | 40.2% | 57.6% |
| WM task + structural + rest stack | 500 | 66,077 | 0.4399 | [0.4230, 0.4624] | 0.1864 | 15.45 | 58.31% | 62.90% | 38.4% | 54.9% |
| WM task + structural + rest stack | 750 | 66,077 | 0.4502 | [0.4269, 0.4688] | 0.2023 | 15.17 | 58.52% | 64.73% | 38.3% | 55.5% |
| WM task + structural + rest stack | 996 | 66,077 | 0.4755 | [0.4476, 0.5042] | 0.2207 | 14.50 | 59.04% | 66.42% | 40.4% | 57.8% |
| Task connectivity (2 WM runs) | 996 | 64,620 | 0.4203 | [0.4068, 0.4307] | 0.1766 | 15.00 | 57.91% | 63.55% | 38.3% | 56.6% |
| Relational activation (REL-MATCH) | 500 | 360 | 0.4641 | [0.4530, 0.4803] | 0.2145 | 14.83 | 58.80% | 65.50% | 41.0% | 58.6% |
| Relational activation (REL-MATCH) | 750 | 360 | 0.4656 | [0.4565, 0.4768] | 0.2157 | 14.76 | 58.83% | 66.80% | 41.0% | 57.9% |
| Relational activation (REL-MATCH) | 979 | 360 | 0.4311 | [0.4164, 0.4467] | 0.1842 | 14.57 | 58.13% | 65.58% | 41.9% | 59.0% |
| WM + relational task stack | 500 | 720 | 0.5945 | [0.5819, 0.6032] | 0.3533 | 13.28 | 61.61% | 72.80% | 44.8% | 62.2% |
| WM + relational task stack | 750 | 720 | 0.5852 | [0.5761, 0.5934] | 0.3417 | 13.48 | 61.40% | 71.73% | 43.8% | 61.7% |
| WM + relational task stack | 979 | 720 | 0.5507 | [0.5393, 0.5593] | 0.3004 | 13.46 | 60.64% | 69.77% | 44.8% | 62.5% |
| Full feature stack (all blocks) | 500 | 131,057 | 0.5035 | [0.4884, 0.5282] | 0.2439 | 14.78 | 59.62% | 66.20% | 38.2% | 57.4% |
| Full feature stack (all blocks) | 750 | 131,057 | 0.4967 | [0.4846, 0.5107] | 0.2451 | 14.65 | 59.48% | 67.20% | 38.4% | 58.4% |
| Full feature stack (all blocks) | 979 | 131,057 | 0.5134 | [0.4998, 0.5206] | 0.2627 | 14.01 | 59.83% | 67.06% | 41.8% | 60.5% |

#### What we learned

- **Task vs rest on the same 996 people:** WM task activation median r = 0.5411 (95% CI [0.5338, 0.5484]) versus rest connectivity r = 0.4371 (95% CI [0.4251, 0.4548]), Δr = 0.1040. The split-design intervals do not overlap. Both use the same pre-registered model and the same people.
- **Structural MRI alone (n=996):** median r = 0.3396 (95% CI [0.3340, 0.3470]), R² = 0.1143, MAE = 15.58, high/low formula 56.32% and empirical 60.79%.
- **Task + structural stack (n=996, concatenated features):** median r = 0.5119 (95% CI [0.5021, 0.5289]), R² = 0.2528, MAE = 14.16, high/low formula 59.80% and empirical 67.17%.
- **Second task family — RELATIONAL REL-MATCH (n=979):** relational activation alone median r = 0.4311 (95% CI [0.4164, 0.4467]), R² = 0.1842, MAE = 14.57. On the same 979 subjects, WM task activation alone reached median r = 0.5342. The WM + relational task feature stack reached median r = 0.5507 (95% CI [0.5393, 0.5593]), R² = 0.3004, MAE = 13.46, high/low formula 60.64% and empirical 69.77%.
- **Best regularised feature stack:** WM + relational task stack (n=979) median r = 0.5507 (95% CI [0.5393, 0.5593]), R² = 0.3004, MAE = 13.46, high/low formula 60.64% and empirical 69.77%.
- **Stack trade-off:** concatenating all columns into one ridge did not beat the best single task block. Task + structural stack reached 0.5119 vs 0.5411 for WM activation alone (n=996); task + rest stack reached 0.4691 vs 0.4371 for rest alone; the full 131,057-feature stack reached 0.5134 (n=979). The one positive stack was WM + relational: 0.5507 vs 0.4311 for relational alone and 0.5342 for WM activation alone on the same 979 people (Δr = +0.0165). Less equal-sized feature blocks survive ridge dilution better than 64,620-edge FC or 1,097-column structural blocks.
- **Full-cohort task activation accuracy/error:** R² = 0.2928, MAE = 13.67 NIH Toolbox points, high/low formula 60.43% and empirical 68.47%, within 10 points 42.8%, within 15 points 61.3% (n=996).
- **Confirmed on this cohort:** the full-cohort WM task-activation result, the rest comparison, the structural-alone and task+structural stack results, the regularised concatenated-feature stack results, the n=500/750/full curve, and the relational-activation and WM+relational stack results on the 979 complete cases. All use the fixed pre-registered model with tuning strictly inside training folds.
- **Not confirmed / not available:** the external 2025 ~0.60 stack is a published anchor on a different cohort/feature set and is not directly replicated; reaching or not reaching 0.60 here does not confirm or refute that study. The 17 subjects without relational cope have no second-task result. NNLS prediction stacking at full n, other task contrasts/parcellations, secondary NIH Toolbox composites, site harmonisation and independent-cohort replication were not run.

#### Caveats and honesty notes

- **Cohort completeness and rule:** 996 is every complete subject among the 1,187 with CogTotalComp_AgeAdj. No subject was included or excluded based on outcomes. Structural data were complete for all 996; relational cope4 was available for 979 and missing for 17.
- **Curve interpretation:** n=500 and n=750 are nested prefixes of the sorted cohort, not independent samples; the curve shows stability with sample size, not external validation.
- **CI meaning:** the 95% CI is split-design variability across the 20 random 10-fold designs on these same people, not sampling uncertainty across people or cohorts (roughly ±0.03 for r at n=996).
- **Single site:** all subjects are HCP Young Adults; folds are subject-unique random 10-fold, not site-grouped.
- **Related subjects:** HCP Young Adults include twins and siblings. Folds are subject-unique random 10-fold, not family-grouped; family IDs were not available in the open behavioral table used, so related people can fall in training and test. This is a potential source of optimism in the high-dimensional FC and structural models and was not tuned after seeing results.
- **Rest result above the anchor:** full-cohort rest connectivity r = 0.4371 is higher than Experiment 7's n=300 subset (0.2268) and the external ~0.26 anchor. The n=500 point is already 0.4121; a diagnostic fit on rows 300-500 alone gave rest r about 0.53 (not part of the main curve), while the first 300 gave 0.2268. Treat this as cohort-composition/sample heterogeneity observed on this cohort, not an outcome-based cohort change or external confirmation.
- **Structural approximation:** surface area is computed from the MSMAll 32k midthickness mesh triangle areas and atlasroi masks rather than an HCP-provided area map; thickness and myelin are parcel means of the corresponding MSMAll dscalar maps; subcortical volumes come from FreeSurfer aseg.stats.
- **Second-task choice:** RELATIONAL REL-MATCH (cope4) was chosen as the second task family; SOCIAL TOM-RANDOM was not run. The 979-person relational subset is smaller than the 996-person structural/task/rest cohort by 17 subjects.
- **Stack dilution and block sizes:** feature-level ridge treats columns equally, so 64,620-edge FC blocks and 1,097 structural columns can dominate 360-column activation blocks; the full stack has 131,057 features. Alpha is still tuned strictly inside outer-training folds.
- **No data or matrices committed:** only code, small aggregate JSON results and site/notebook text are in the repository.

#### Artifacts

- Scripts: `experiments/exp8_hcp/exp8_common.py`, `extract_extra.py`, `combine_fmri.py`, `run_model_exp8.py`, `aggregate_exp8.py`, `site_update_exp8.py`, `notebook_update_exp8.py` (cohort selection reused `experiments/exp7_task/select_cohort.py` with a new cache directory).
- Results JSON: `experiments/results/exp8_results.json` and `experiments/results/exp8_*.json`.
- Site: `site/public/index.html` (Experiment 8 section, full table and sample-size curve table), JSON copies in `site/public/exp8_*.json`.

## Queue update after Experiment 8

- **Experiment 8 complete:** scaled to all 996 complete HCP Young Adults, added structural MRI (all 996) and relational task activation (n=979), and tested regularised concatenated-feature stacks. Full-cohort WM task activation median r = 0.5411; rest = 0.4371; structural alone = 0.3396; task+structural stack = 0.5119; relational activation = 0.4311; best regularised stack = 0.5507.
- **Experiment 6 - Better graph features** remains queued on ABIDE.
- **Next for HCP/task:** check secondary NIH Toolbox composites, other task contrasts/parcellations, calibrated stacking and independent-cohort replication; NNLS prediction stacking at full n was not rerun.


## Experiment 9 - Family-grouped folds, rest gap, SOCIAL task and Schaefer-200 atlas

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adults — WM task activation n=996, relational stack n=979, SOCIAL n=987 complete cases. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted). **Design:** identical pre-registered ridge recipe; alpha tuned strictly inside outer-training folds; no leakage; no subject IDs or data committed.

**Question.** Address the two Experiment 8 weaknesses and widen: (1) rerun full-cohort WM task activation (996) and WM + relational stack (979) with family-grouped / leave-one-family-out folds and compare with subject-unique results; (2) fit rest FC on the same nested prefixes (300, 500, 750, 996) with the identical design to explain the 0.4371 vs 0.2268 gap; (3) add SOCIAL TOM−RANDOM contrasts for as many subjects as files allow, run SOCIAL alone and SOCIAL + WM stack, and compare with WM alone on the same subjects; (4) repeat WM task activation on a second parcellation (Schaefer-200).

#### Data and protocol

- **Family grouping:** exact HCP family IDs / Pedigree_ID and twin/zygosity metadata are Tier 1 restricted and are absent from the open behavioral CSV (1,206 rows, 499 columns) and open session-summary CSVs. We use the public MIT-licensed MedARC-AI/Brainmarks file `datasets/HCP-YA/metadata/hcpya_subject_batch_splits.json` at commit `02c2fbdfbd699afa90a48c3335b0e2a90f0d098d`: 20 family-disjoint batches built from restricted Pedigree_ID with GroupKFold. All 996 cohort subjects and all 979 rel-complete subjects map to all 20 batches (batch sizes 41–58 in this cohort; 46–60 across the 1,098 subjects in the public file). Whole batches are held out together. **Exact leave-one-family-out could not be run; this is the strongest public family-disjoint proxy.**
- **Outer CV variants:** subject-unique reference (Exp 8: 20 random subject-unique 10-fold partitions); family-batch-grouped 10-fold CV (whole family-disjoint batches assigned to 10 folds with greedy size balancing, 20 random designs, seed = SEED + 1000 × rep); leave-one-family-batch-out (20 folds, one deterministic design, point estimate only). Family CV changes only outer folds; inner alpha tuning remains subject-unique 4-fold CV inside outer-training folds, identical to the pre-registered design.
- **Rest gap:** four-run resting-state FC (64,620 Glasser edges) fit on nested prefixes n=300, 500, 750, 996 of the sorted complete cohort with the identical Exp 8 design and seed. n=500/750/996 are the Experiment 8 reference runs; n=300 was rerun in Experiment 9 and reproduced Experiment 7's median r=0.2268 exactly. Disjoint contiguous row blocks (0–300, 300–500, 500–750, 750–996) are fit with the same design as a heterogeneity diagnostic, not part of the main curve.
- **SOCIAL task (n=987):** `tfMRI_SOCIAL` level-2 MSMAll contrast TOM−RANDOM (contrast list line 6, cope6), mean over 360 Glasser cortical parcels; `contrast 6 = cope6 = TOM-RANDOM`. Motion covariate is the mean relative RMS of `tfMRI_SOCIAL_LR` and `tfMRI_SOCIAL_RL`. 9 of 996 cohort subjects lacked complete SOCIAL cope/motion data and were excluded from SOCIAL models only. Models: SOCIAL alone, SOCIAL + WM stack (concatenated per-block z-scored features, one ridge), and WM alone on the same 987 subjects.
- **Schaefer-200 atlas:** Schaefer 2018 200 parcels, 7 networks (CBIG `fslr32k` dlabel, `Schaefer2018_200Parcels_7Networks_order.dlabel.nii`). HCP cortical grayordinate order is left atlasroi 29,696 vertices then right atlasroi 29,716. 803 cortex vertices with label 0 were assigned the nearest labelled vertex on the same hemisphere using public HCP reference subject midthickness coordinates (subject ID not stored). The atlas matches the Glasser-360 grayordinate order; WM cope11 parcel averages reproduce the Glasser-360 values exactly (max abs diff 0). All 996 subjects refit with the same covariates, alpha tuning and outer splits.
- **Data hygiene:** new S3 reads were streamed over Range requests; only small per-subject vectors stayed in cache outside git (`~/hcp_cache/exp9/`); raw files were never saved. No subject IDs, raw data, matrices or credentials are committed.

#### Pre-registered model (unchanged)

- Per-block subject z-score → inside each outer-training split residualise features and target on covariates with an intercept and add the covariate part back → ridge alpha tuned by inner 4-fold subject-unique CV (MSE, alphas 0.01–100000) → outer CV. No scaling, confound fit, target residualisation or alpha tuning uses outer-test subjects.
- Covariates: WM task / Schaefer WM: age, sex, motion_task; rest FC: age, sex, motion_rest; SOCIAL alone: age, sex, motion_social; SOCIAL + WM stack: age, sex, motion_task, motion_social; WM on SOCIAL subset: age, sex, motion_task; WM + relational stack: age, sex, motion_task, motion_rel.
- Metrics: median r across split designs; 95% CI is the 2.5–97.5 percentile across split designs (leave-one-family-batch-out has one deterministic design, so no split-design CI); R², MAE, high/low accuracy by formula and empirical median threshold, within 10 and 15 points.

#### Results

##### 1. Family-grouped fold check

Exact family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from the open behavioral and session CSVs. The public 20 family-disjoint batches are the strongest available proxy. Family-batch-grouped 10-fold CV puts whole batches in each outer fold; leave-one-family-batch-out holds out each batch in turn. Inner alpha tuning stays subject-unique inside outer training, identical to the pre-registered design.

| Model | n | Outer CV | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WM task activation — subject-unique (Exp 8 reference) | 996 | subject-unique 10-fold, 20 designs | 360 | 0.5411 | [0.5338, 0.5484] | 0.2928 | 13.67 | 60.43% | 68.47% | 42.8% | 61.3% | 20/20 |
| WM task activation — family-batch-grouped 10-fold | 996 | whole family-disjoint batches, 20 designs | 360 | 0.5336 | [0.5281, 0.5435] | 0.2846 | 13.78 | 60.26% | 68.57% | 42.4% | 61.4% | 20/20 |
| WM task activation — leave-one-family-batch-out | 996 | 20 folds, one deterministic design | 360 | 0.5366 | single design | 0.2879 | 13.75 | 60.33% | 68.78% | 42.7% | 61.2% | 1/1 |
| WM + relational stack — subject-unique (Exp 8 reference) | 979 | subject-unique 10-fold, 20 designs | 720 | 0.5507 | [0.5393, 0.5593] | 0.3004 | 13.46 | 60.64% | 69.77% | 44.8% | 62.5% | 20/20 |
| WM + relational stack — family-batch-grouped 10-fold | 979 | whole family-disjoint batches, 20 designs | 720 | 0.5443 | [0.5334, 0.5508] | 0.2926 | 13.51 | 60.50% | 69.51% | 44.5% | 62.1% | 20/20 |
| WM + relational stack — leave-one-family-batch-out | 979 | 20 folds, one deterministic design | 720 | 0.5457 | single design | 0.2941 | 13.51 | 60.53% | 69.87% | 45.3% | 62.7% | 1/1 |

##### 2. Rest connectivity gap: nested prefixes and disjoint row blocks

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rest FC n=300 (n=300 rerun reproduces Exp 7 exactly) | 300 | 64,620 | 0.2268 | [0.1885, 0.2595] | 0.0379 | 16.94 | 54.17% | 57.00% | 35.3% | 51.8% | 0/20 |
| Rest FC n=500 (Exp 8 reference) | 500 | 64,620 | 0.4121 | [0.3850, 0.4350] | 0.1698 | 15.62 | 57.75% | 62.20% | 38.0% | 54.7% | 0/20 |
| Rest FC n=750 (Exp 8 reference) | 750 | 64,620 | 0.4188 | [0.3980, 0.4300] | 0.1753 | 15.40 | 57.88% | 63.60% | 37.0% | 55.1% | 0/20 |
| Rest FC n=996 (Exp 8 reference) | 996 | 64,620 | 0.4371 | [0.4251, 0.4548] | 0.1908 | 14.80 | 58.25% | 64.71% | 39.6% | 56.9% | 0/20 |

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rest FC rows 0–300 (disjoint block, diagnostic) | 300 | 64,620 | 0.2268 | [0.1885, 0.2595] | 0.0379 | 16.94 | 54.17% | 57.00% | 35.3% | 51.8% | 0/20 |
| Rest FC rows 300–500 (disjoint block, diagnostic) | 200 | 64,620 | 0.5302 | [0.4933, 0.5724] | 0.2698 | 14.22 | 60.19% | 65.50% | 38.8% | 59.8% | 19/20 |
| Rest FC rows 500–750 (disjoint block, diagnostic) | 250 | 64,620 | 0.3058 | [0.2608, 0.3386] | 0.0860 | 15.64 | 55.67% | 60.80% | 39.2% | 56.8% | 0/20 |
| Rest FC rows 750–996 (disjoint block, diagnostic) | 246 | 64,620 | 0.2244 | [0.1962, 0.2703] | 0.0402 | 14.27 | 54.13% | 60.16% | 42.7% | 60.4% | 0/20 |

| Set | Rows | n | target mean | target SD | age mean | male fraction | motion_rest mean | corr(target, motion_rest) | corr(target, age) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nested prefix | 0–300 | 300 | 112.91 | 21.24 | 28.96 | 0.470 | 0.0897 | -0.191 | -0.038 |
| Nested prefix | 0–500 | 500 | 112.35 | 20.87 | 28.90 | 0.452 | 0.0885 | -0.268 | -0.037 |
| Nested prefix | 0–750 | 750 | 112.96 | 20.70 | 28.90 | 0.451 | 0.0877 | -0.235 | -0.015 |
| Nested prefix | 0–996 | 996 | 114.00 | 20.22 | 28.84 | 0.464 | 0.0873 | -0.214 | -0.036 |
| Disjoint block | 0–300 | 300 | 112.91 | 21.24 | 28.96 | 0.470 | 0.0897 | -0.191 | -0.038 |
| Disjoint block | 300–500 | 200 | 111.50 | 20.27 | 28.81 | 0.425 | 0.0866 | -0.405 | -0.036 |
| Disjoint block | 500–750 | 250 | 114.20 | 20.32 | 28.90 | 0.448 | 0.0861 | -0.162 | +0.029 |
| Disjoint block | 750–996 | 246 | 117.14 | 18.32 | 28.65 | 0.504 | 0.0861 | -0.128 | -0.093 |

##### 3. SOCIAL (TOM−RANDOM) alone and SOCIAL + WM stack (n=987)

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WM task activation alone — same SOCIAL subset | 987 | 360 | 0.5372 | [0.5262, 0.5426] | 0.2885 | 13.73 | 60.34% | 67.93% | 42.5% | 60.9% | 20/20 |
| SOCIAL TOM−RANDOM alone (contrast 6, cope6) | 987 | 360 | 0.3793 | [0.3618, 0.3904] | 0.1409 | 15.16 | 57.09% | 61.85% | 38.6% | 56.9% | 0/20 |
| SOCIAL + WM stack | 987 | 720 | 0.5362 | [0.5281, 0.5449] | 0.2842 | 13.67 | 60.32% | 67.98% | 43.7% | 61.7% | 20/20 |

##### 4. Second parcellation: Schaefer-200 WM task activation

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glasser-360 WM task activation (Exp 8 reference) | 996 | 360 | 0.5411 | [0.5338, 0.5484] | 0.2928 | 13.67 | 60.43% | 68.47% | 42.8% | 61.3% | 20/20 |
| Schaefer-200 WM task activation (same 996, same folds) | 996 | 200 | 0.5605 | [0.5553, 0.5653] | 0.3128 | 13.50 | 60.85% | 69.83% | 44.3% | 62.4% | 20/20 |

#### What we found

- **Family-grouped WM task activation:** On the same 996 complete subjects, family-batch-grouped 10-fold CV gives median r = 0.5336 (95% CI [0.5281, 0.5435]) versus 0.5411 (95% CI [0.5338, 0.5484]) for the subject-unique folds (Δr = -0.0075); R² = 0.2846, MAE = 13.78, high/low formula 60.26% and empirical 68.57%, within 10 points 42.4% and within 15 points 61.4%. All 20/20 family-grouped split designs had r >= 0.50. Leave-one-family-batch-out (one deterministic design, point estimate only) gives median r = 0.5366. The family-grouped estimate is slightly lower than the subject-unique estimate; the split-design intervals overlap, so the drop is small relative to split-design spread. The headline number stands with a modest family-grouping optimism of 0.0075 r.
- **Family-grouped WM + relational stack:** On the 979 rel-complete subjects, WM + relational task activation with family-batch-grouped 10-fold CV gives median r = 0.5443 (95% CI [0.5334, 0.5508]) versus 0.5507 (95% CI [0.5393, 0.5593]) with subject-unique folds (Δr = -0.0064); R² = 0.2926, MAE = 13.51, high/low formula 60.50% and empirical 69.51%, within 10 points 44.5% and within 15 points 62.1%. All 20/20 family-grouped split designs had r >= 0.50. Leave-one-family-batch-out gives median r = 0.5457 (single design). The family-grouped stack estimate is close to the subject-unique estimate; the split-design CIs overlap.
- **Family-grouping caveat:** Exact HCP family IDs and twin metadata are restricted (Tier 1) and absent from the open behavioral and session CSVs, so exact leave-one-family-out could not be run. The 20 public family-disjoint batches from MedARC-AI/Brainmarks (MIT; built from restricted Pedigree_ID) map all 996 cohort subjects and are the strongest available proxy: whole batches are held out together in both family-batch-grouped 10-fold CV and leave-one-family-batch-out. Inner alpha tuning remains subject-unique inside outer-training folds, identical to the pre-registered design.
- **Rest curve with the identical design:** Rest FC median r on nested prefixes of the sorted complete cohort: n=300: 0.2268 (95% CI [0.1885, 0.2595]); n=500: 0.4121 (95% CI [0.3850, 0.4350]); n=750: 0.4188 (95% CI [0.3980, 0.4300]); n=996: 0.4371 (95% CI [0.4251, 0.4548]). The n=300 rerun reproduces Experiment 7's 0.2268 exactly (same values, design, and seed), so the gap to n=996 is not a pipeline, feature, or alpha-tuning difference. The curve jumps from 0.2268 at n=300 to 0.4121 at n=500, then is nearly flat at n=750 and n=996.
- **Rest disjoint row blocks:** The same design on disjoint contiguous cohort rows: rows 0–300 (n=300): r = 0.2268 [0.1885, 0.2595]; rows 300–500 (n=200): r = 0.5302 [0.4933, 0.5724]; rows 500–750 (n=250): r = 0.3058 [0.2608, 0.3386]; rows 750–996 (n=246): r = 0.2244 [0.1962, 0.2703]. Rows 300–500 alone carry a high rest r, while the first 300 rows are low; this non-monotone block pattern is sample heterogeneity across sorted subject IDs, not a smooth sample-size effect.
- **Rest composition context:** Across the nested prefixes, target SD ranges 20.22–21.24, mean age 28.84–28.96, and corr(target, motion_rest) ranges -0.268 to -0.191. Disjoint-block target/motion correlations: 0–300 r(target,motion)=-0.191, target mean 112.91, SD 21.24; 300–500 r(target,motion)=-0.405, target mean 111.50, SD 20.27; 500–750 r(target,motion)=-0.162, target mean 114.20, SD 20.32; 750–996 r(target,motion)=-0.128, target mean 117.14, SD 18.32. The earlier n=300 sample was the first 300 sorted complete subjects, not a random sample; the 0.2268 estimate is therefore a non-representative small-prefix estimate, not a stable full-cohort rest result. No subject was selected or removed by outcome.
- **SOCIAL alone and SOCIAL + WM stack (n=987):** On the 987 subjects with complete SOCIAL TOM-RANDOM (contrast 6, cope6) and SOCIAL motion: WM task activation alone median r = 0.5372 (95% CI [0.5262, 0.5426]); SOCIAL alone median r = 0.3793 (95% CI [0.3618, 0.3904]) (R² = 0.1409, MAE = 15.16, high/low formula 57.09% and empirical 61.85%, within 10 points 38.6% and within 15 points 56.9%); SOCIAL + WM stack median r = 0.5362 (95% CI [0.5281, 0.5449]) (R² = 0.2842, MAE = 13.67, high/low formula 60.32% and empirical 67.98%, within 10 points 43.7% and within 15 points 61.7%). Paired stack − WM Δr = +0.0016 (95% interval across 20 paired split designs [-0.0070, +0.0079]), improved in 11/20 split designs; ΔR² = -0.0017, ΔMAE = -0.066. The point estimate is positive (Δr = +0.0016) but the paired split-design interval [-0.0070, +0.0079] includes zero and only 11/20 split designs improve; the added signal is small and not consistent across split designs, so the multi-task route is not confirmed.
- **SOCIAL availability:** SOCIAL TOM minus RANDOM is contrast 6 (cope6) in tfMRI_SOCIAL level-2 MSMAll; 987 of the 996 cohort subjects had both cope6 and both SOCIAL motion files; 9 lacked complete SOCIAL data and were excluded from SOCIAL models only. Motion covariate is the mean relative RMS of the SOCIAL LR and RL runs.
- **Schaefer-200 atlas check (n=996):** Repeating WM task activation (same subjects, covariates, alpha tuning, and outer splits) with 200 Schaefer-7Network parcels gives median r = 0.5605 (95% CI [0.5553, 0.5653]) versus Glasser-360 0.5411 (95% CI [0.5338, 0.5484]) (Δr = +0.0194); R² = 0.3128, MAE = 13.50, high/low formula 60.85% and empirical 69.83%, within 10 points 44.3% and within 15 points 62.4% versus R² = 0.2928, MAE = 13.67, high/low formula 60.43% and empirical 68.47%, within 10 points 42.8% and within 15 points 61.3%. Schaefer-200 is close to Glasser-360 (Δr = +0.0194; paired split-design interval [+0.0142, +0.0244]; 20/20 paired split designs favour Schaefer-200). Schaefer-200 reproduces the result and is slightly higher, so the WM task-activation result is not a Glasser-360-only parcellation artefact.
- **Schaefer-200 construction:** Schaefer 2018 200 parcels, 7 networks (CBIG fslr32k dlabel); 803 cortex vertices with label 0 were assigned the nearest labelled vertex on the same hemisphere using public HCP reference subject midthickness coordinates (subject ID not stored); the atlas matches the Glasser-360 grayordinate order and the WM cope11 parcel average reproduces the Glasser-360 values exactly.

#### Confirmed vs left

- Confirmed on this HCP cohort: the family-batch-grouped WM task activation and WM + relational stack estimates, the rest nested-prefix curve and row-block heterogeneity, the SOCIAL-alone and SOCIAL + WM results on the 987 complete cases, and the Schaefer-200 WM activation result. All use the same pre-registered ridge design with alpha tuned strictly inside outer-training folds.
- Rest gap: the n=300 rerun reproduces 0.2268 exactly, and the n=500/750/996 curve plus disjoint row blocks show sample composition across sorted subject IDs; the earlier 0.2268 was a small-prefix estimate, not evidence of a pipeline selection bug.
- Family grouping: exact family-disjoint batches from the public Brainmarks split are a proxy for exact leave-one-family-out because HCP family identifiers are restricted. The proxy does not collapse the WM activation result; exact leave-one-family-out remains unavailable.
- SOCIAL: n=987, not 996; 9 subjects lacked complete SOCIAL cope/motion data. SOCIAL alone (median r = 0.3793) did not add reliable signal over WM on the same subjects (WM alone 0.5372; SOCIAL + WM stack 0.5362; paired Δr = +0.0016, improved in 11/20 split designs, interval [-0.0070, +0.0079]). The multi-task route is not confirmed; the WM + relational stack from Experiment 8 remains the strongest task stack on the overlapping cohort.
- Not confirmed / left: exact leave-one-family-out with HCP restricted Pedigree_ID; Tian S2 atlas (Schaefer-200 was used instead); external independent-cohort replication; sampling-uncertainty CIs (all CIs are split-design percentiles); 17 subjects without relational cope and 9 without SOCIAL; secondary NIH Toolbox composites and site harmonisation were not run; no subject IDs, raw data, matrices, or credentials are committed.

#### Caveats and honesty notes

- **No leakage:** feature scaling, confound residualisation, target residualisation and alpha tuning use outer-training subjects only; family-batch-grouped folds exclude every subject of a held-out batch from outer training.
- **Exact leave-one-family-out not run:** HCP family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from the open behavioral and session CSVs. Public MedARC-AI/Brainmarks family-disjoint batches (MIT; commit `02c2fbdfbd699afa90a48c3335b0e2a90f0d098d`; 20 batches built from restricted Pedigree_ID) map all 996 cohort subjects and are the strongest public proxy; whole batches are held out in both family-batch-grouped 10-fold CV and leave-one-family-batch-out. This is not exact leave-one-family-out.
- **Split-design CI only:** 95% CIs are 2.5–97.5 percentiles across 20 random split designs on the same people, not sampling uncertainty; leave-one-family-batch-out is one deterministic design and has no split-design CI.
- **Rest gap:** nested prefixes overlap; disjoint row blocks are diagnostics only and are not part of the main curve. The n=300 rerun reproduces Experiment 7's 0.2268 exactly, so the gap is sample composition/cohort ordering across sorted subject IDs, not a pipeline or alpha-tuning difference. No subject was selected or removed by outcome.
- **SOCIAL:** n=987 of 996; 9 subjects lacked complete SOCIAL cope6 or motion files and were excluded from SOCIAL models only. Contrast is TOM−RANDOM (cope6), 360 Glasser parcels; motion_social is the mean relative RMS of the LR and RL runs.
- **Schaefer-200:** CBIG Schaefer 2018 200 parcels, 7 networks (fslr32k dlabel); 803 cortex vertices with label 0 filled by the nearest labelled vertex on the same hemisphere using public HCP reference subject midthickness coordinates (subject ID not stored); same 996 subjects, covariates, alpha tuning and outer splits as Glasser-360. Tian S2 was not run.
- **Single site / external limits:** all HCP Young Adults; no external cohort replication, site harmonisation or external 0.60 confirmation; 17 subjects lack relational cope.
- **Not run / left:** exact restricted-family leave-one-family-out, Tian S2 atlas, secondary NIH Toolbox composites, NNLS/calibrated prediction stacking at full n, independent-cohort replication. No subject IDs, raw data, matrices or credentials are committed.

#### Artifacts

- Scripts: `experiments/exp9_hcp/exp9_common.py`, `prepare_exp9.py`, `extract_exp9.py`, `run_model_exp9.py`, `rest_diagnostics_exp9.py`, `aggregate_exp9.py`, `exp9_report_common.py`, `site_update_exp9.py`, `notebook_update_exp9.py`.
- Results JSON: `experiments/results/exp9_results.json` and `experiments/results/exp9_*.json`; reference `experiments/results/exp8_results.json` and `exp8_*.json`.
- Site: `site/public/index.html` (Experiment 9 section, tables and curves), JSON copies in `site/public/exp9_*.json`.

## Queue update after Experiment 9

- **Experiment 9 — Family-grouped folds, rest gap, SOCIAL task and Schaefer-200 atlas (complete).** WM task activation family-batch-grouped median r = 0.5336 (95% CI [0.5281, 0.5435]) vs subject-unique 0.5411; leave-one-family-batch-out point estimate 0.5366; WM + relational stack family-batch-grouped 0.5443 vs subject-unique 0.5507 (LOBO 0.5457); rest curve 0.2268/0.4121/0.4188/0.4371 at n=300/500/750/996 (n=300 exact Exp 7 rerun); SOCIAL alone 0.3793; SOCIAL + WM stack 0.5362 vs WM alone 0.5372 on n=987; Schaefer-200 WM task activation 0.5605.
- **Exact leave-one-family-out remains unavailable** because HCP family identifiers are restricted; public family-disjoint batches are a proxy, not exact family IDs.
- **Experiment 6 - Better graph features** remains queued on ABIDE. Next for HCP/task: exact restricted-family validation if access permits, Tian S2 or other parcellations, additional SOCIAL/task contrasts, secondary NIH Toolbox composites, calibrated stacking and independent-cohort replication.

## Experiment 10 - Stack gap, multi-task stacks and all HCP task families

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adults — full n=996; WM + relational n=979; all-7-task common complete n=960; single-task n=984–996. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted). **Design:** identical pre-registered ridge recipe; family-batch-grouped 10-fold CV is the headline for every model with subject-unique 10-fold beside it; alpha, stacker weights and calibrations fitted only inside outer-training folds; no leakage; no subject IDs or data committed.

**Question.** Build on Experiment 9: (1) explain why the Glasser WM + relational stack fell from r=0.5945 at n=500 to 0.5507 at n=979 using steps at n=500/750/979 and random-500 subsets, separating cohort composition from feature scaling with n; (2) run full-cohort multi-task stacks on both Glasser-360 and Schaefer-200 with NNLS and nested-calibrated blend stacking, not only ridge on concatenated features; (3) add motor, language, social, emotion, gambling and relational task families from the open HCP release as single-task models and stacked, with a leave-one-task-out check; (4) make family-batch-grouped folds the headline for every number and report the subject-unique number beside it.

#### Data and protocol

- **Task families (all 7 HCP tasks, one raw level-2 MSMAll cope map per task, reduced to Glasser-360 and Schaefer-200 cortical parcel means):** wm = 2BK−0BK (cope11), relational = REL−MATCH (cope4), social = TOM−RANDOM (cope6), motor = AVG−CUE (cope21), language = STORY−MATH (cope4), emotion = FACES−SHAPES (cope3), gambling = REWARD−PUNISH (cope6). Motion covariate per task = mean relative RMS of that task's LR and RL runs. Extraction checks: Glasser WM/relational/social and Schaefer WM reproduce Experiments 8/9 exactly (max abs difference 0); WM motion difference below 1e-8.
- **Availability:** wm 996, relational 979, social 987, motor 990, language 988, emotion 984, gambling 992; all 7 common complete = 960. Single-task models use each task's complete cases; all-7-task stacks and leave-one-task-out use the common 960 subjects. No subject was selected or removed by outcome; missingness is file availability only.
- **Outer CV:** family-batch-grouped 10-fold CV (whole family-disjoint batches per fold, 20 random designs, seed = SEED + 1000 × rep) is the headline. Subject-unique 10-fold (20 random designs) is reported beside every headline. Inner alpha tuning remains subject-unique 4-fold CV inside outer-training folds, identical to the pre-registered design.
- **Family grouping:** exact HCP family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from open CSVs. The public MIT-licensed MedARC-AI/Brainmarks `hcpya_subject_batch_splits.json` at commit `02c2fbdfbd699afa90a48c3335b0e2a90f0d098d` gives 20 family-disjoint batches built from restricted Pedigree_ID; whole batches are held out together. Exact leave-one-family-out could not be run; this is the strongest public proxy.
- **Gap diagnosis:** same WM + relational stack fit on nested sorted-ID prefixes n=500/750/979 with both outer-CV designs; 20 random 500-subject subsets of the 979 rel-complete subjects (one family10 and one subject-unique 10-fold design per subset, seed = SEED + 1000 × k); disjoint row blocks 500–750 and 750–979; composition stats for prefixes/blocks; row-wise z-score n-independence and unit-scaling invariance checks; tuned alpha distributions. No subject IDs are written.
- **Regularised stacking:** base task ridge models use the fixed recipe (inner 4-fold alpha tuning inside each outer-training fold). Ridge concat fits one ridge on concatenated per-block z-scored features with the identical alpha grid. NNLS fits nonnegative weights plus a free intercept on inner 4-fold out-of-fold base predictions on the outer-training set. Nested-calibrated blend fits nonnegative simplex weights (sum to 1) followed by a linear slope/intercept calibration, all on the same inner OOF predictions. Outer-test base predictions receive only the fitted weights/calibration; no outer-test subject enters stacker fitting.
- **Leave-one-task-out:** each task family is removed in turn from the all-7-task stack on the same 960 subjects, and ridge concat, NNLS and nested-calibrated blend are refit with the same outer folds and alpha-tuning protocol.
- **Data hygiene:** only small per-subject vectors and aggregate results exist outside git; no raw data, matrices, subject IDs or credentials are committed.

#### Results

##### 1. Why the WM + relational stack fell from n=500 to n=979

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WM + rel stack n=500 — family10 headline (nested prefix) | 500 | 720 | 0.5882 | [0.5712, 0.5986] | 0.3456 | 13.33 | 61.47% | 72.60% | 44.8% | 61.3% | 20/20 |
| WM + rel stack n=750 — family10 headline (nested prefix) | 750 | 720 | 0.5828 | [0.5755, 0.5904] | 0.3387 | 13.53 | 61.35% | 72.13% | 44.0% | 61.1% | 20/20 |
| WM + rel stack n=979 — family10 headline (full rel-complete) | 979 | 720 | 0.5443 | [0.5334, 0.5508] | 0.2926 | 13.51 | 60.50% | 69.51% | 44.5% | 62.1% | 20/20 |
| WM + rel stack n=500 — subject-unique (Exp 8 reference) | 500 | 720 | 0.5945 | [0.5819, 0.6032] | 0.3533 | 13.28 | 61.61% | 72.80% | 44.8% | 62.2% | 20/20 |
| WM + rel stack n=750 — subject-unique (Exp 8 reference) | 750 | 720 | 0.5852 | [0.5761, 0.5934] | 0.3417 | 13.48 | 61.40% | 71.73% | 43.8% | 61.7% | 20/20 |
| WM + rel stack n=979 — subject-unique (Exp 8 reference; beside headline) | 979 | 720 | 0.5507 | [0.5393, 0.5593] | 0.3004 | 13.46 | 60.64% | 69.77% | 44.8% | 62.5% | 20/20 |

| Model | n | median r | 2.5–97.5 percentile across draws | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | mean ± SD (range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random 500 draws — family10 headline | 500 | 0.5206 | [0.4594, 0.5792] | 0.2679 | 13.79 | 59.99% | 68.50% | 43.4% | 60.1% | 0.5204 ± 0.0350 (range 0.4471–0.5889) |
| Random 500 draws — subject-unique | 500 | 0.5231 | [0.4779, 0.5872] | 0.2696 | 13.76 | 60.04% | 68.20% | 43.4% | 60.4% | 0.5263 ± 0.0306 (range 0.4714–0.5944) |

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WM + rel stack — rows 500–750 (family10, disjoint block) | 250 | 720 | 0.5035 | [0.4864, 0.5189] | 0.2507 | 14.29 | 59.62% | 68.40% | 39.8% | 61.6% | 15/20 |
| WM + rel stack — rows 750–979 (family10, disjoint block) | 229 | 720 | 0.3251 | [0.2688, 0.3651] | 0.0938 | 13.58 | 56.04% | 61.14% | 41.9% | 62.9% | 0/20 |
| WM + rel stack — rows 500–750 (subject, disjoint block) | 250 | 720 | 0.5193 | [0.4946, 0.5390] | 0.2682 | 14.09 | 59.96% | 68.60% | 42.6% | 61.2% | 19/20 |
| WM + rel stack — rows 750–979 (subject, disjoint block) | 229 | 720 | 0.3143 | [0.2873, 0.3490] | 0.0864 | 13.65 | 55.83% | 59.39% | 42.4% | 62.9% | 0/20 |

| Set | Rows | n | target mean | target SD | age mean | male fraction | motion_wm | motion_rel | corr(target, age) | corr(target, motion_wm) | corr(target, motion_rel) | mean raw WM within-subject SD | mean raw rel within-subject SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nested prefix | 0–500 | 500 | 112.43 | 20.74 | 28.84 | 0.460 | 0.0888 | 0.0939 | -0.024 | -0.292 | -0.327 | 14.5 | 12.3 |
| Nested prefix | 0–750 | 750 | 113.34 | 20.65 | 28.87 | 0.460 | 0.0882 | 0.0919 | -0.025 | -0.263 | -0.280 | 14.3 | 12.2 |
| Nested prefix | 0–979 | 979 | 114.22 | 20.07 | 28.84 | 0.468 | 0.0877 | 0.0907 | -0.045 | -0.226 | -0.264 | 14.3 | 12.1 |
| Disjoint block | 0–500 | 500 | 112.43 | 20.74 | 28.84 | 0.460 | 0.0888 | 0.0939 | -0.024 | -0.292 | -0.327 | 14.5 | 12.3 |
| Disjoint block | 500–750 | 250 | 115.16 | 20.36 | 28.94 | 0.460 | 0.0871 | 0.0881 | -0.030 | -0.199 | -0.155 | 13.9 | 12.1 |
| Disjoint block | 750–979 | 229 | 117.11 | 17.72 | 28.72 | 0.493 | 0.0861 | 0.0867 | -0.115 | -0.072 | -0.175 | 14.3 | 11.9 |
| Disjoint block | 0–750 | 750 | 113.34 | 20.65 | 28.87 | 0.460 | 0.0882 | 0.0919 | -0.025 | -0.263 | -0.280 | 14.3 | 12.2 |

| Model / source | alpha values | min | median | max | % at 1000 | % at 100000 | % at 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stack_wm_rel_glasser_n500_family10 | 200 | 1000 | 1000 | 1000 | 100.0% | 0.0% | 0.0% |
| stack_wm_rel_glasser_n750_family10 | 200 | 1000 | 1000 | 1000 | 100.0% | 0.0% | 0.0% |
| stack_wm_rel_glasser_family10_n979 | 200 | 1000 | 1000 | 10000 | 99.5% | 0.0% | 0.0% |
| stack_wm_rel_glasser_subject_n979 | 200 | 1000 | 1000 | 1000 | 100.0% | 0.0% | 0.0% |
| exp8:stack_task_rel_n979 | 200 | 1000 | 1000 | 1000 | 100.0% | 0.0% | 0.0% |

| Check | Result | Interpretation |
| --- | ---: | ---: |
| Row-wise z-score prefix vs full (WM) | 0.00e+00 (500), 0.00e+00 (750) | max abs difference; independent of n |
| Row-wise z-score prefix vs full (relational) | 0.00e+00 (500), 0.00e+00 (750) | max abs difference; independent of n |
| Unit scaling ×1e6 before z-score (rep 0, subject fold 0) | max pred diff 1.32e-05; alpha 1000 vs 1000 | same fold r (0.4239 vs 0.4239); no unit-scaling artefact |

##### 2. All 7 HCP task families as single-task models at both atlases

| Model | n | Outer CV | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WM 2BK-0BK (2BK-0BK) — glasser — family10 headline | 996 | family-batch-grouped 10-fold, 20 designs | 360 | 0.5336 | [0.5281, 0.5435] | 0.2846 | 13.78 | 60.26% | 68.57% | 42.4% | 61.4% | 20/20 |
| WM 2BK-0BK (2BK-0BK) — glasser — subject-unique | 996 | subject-unique 10-fold, 20 designs (beside) | 360 | 0.5411 | [0.5338, 0.5484] | 0.2928 | 13.67 | 60.43% | 68.47% | 42.8% | 61.3% | 20/20 |
| Language STORY-MATH (STORY-MATH) — glasser — family10 headline | 988 | family-batch-grouped 10-fold, 20 designs | 360 | 0.4597 | [0.4524, 0.4635] | 0.2109 | 14.50 | 58.71% | 66.09% | 40.5% | 57.6% | 0/20 |
| Language STORY-MATH (STORY-MATH) — glasser — subject-unique | 988 | subject-unique 10-fold, 20 designs (beside) | 360 | 0.4697 | [0.4639, 0.4770] | 0.2205 | 14.41 | 58.92% | 66.85% | 41.3% | 57.8% | 0/20 |
| Relational REL-MATCH (REL-MATCH) — glasser — family10 headline | 979 | family-batch-grouped 10-fold, 20 designs | 360 | 0.4299 | [0.4147, 0.4416] | 0.1827 | 14.59 | 58.10% | 65.99% | 41.5% | 58.8% | 0/20 |
| Relational REL-MATCH (REL-MATCH) — glasser — subject-unique | 979 | subject-unique 10-fold, 20 designs (beside) | 360 | 0.4311 | [0.4164, 0.4467] | 0.1842 | 14.57 | 58.13% | 65.58% | 41.9% | 59.0% | 0/20 |
| Motor AVG-CUE (AVG-CUE) — glasser — family10 headline | 990 | family-batch-grouped 10-fold, 20 designs | 360 | 0.3786 | [0.3638, 0.3876] | 0.1405 | 15.44 | 57.08% | 62.83% | 36.7% | 54.9% | 0/20 |
| Motor AVG-CUE (AVG-CUE) — glasser — subject-unique | 990 | subject-unique 10-fold, 20 designs (beside) | 360 | 0.3907 | [0.3796, 0.4001] | 0.1506 | 15.36 | 57.32% | 61.82% | 36.6% | 55.3% | 0/20 |
| Social TOM-RANDOM (TOM-RANDOM) — glasser — family10 headline | 987 | family-batch-grouped 10-fold, 20 designs | 360 | 0.3716 | [0.3607, 0.3815] | 0.1343 | 15.23 | 56.94% | 62.01% | 38.4% | 57.0% | 0/20 |
| Social TOM-RANDOM (TOM-RANDOM) — glasser — subject-unique | 987 | subject-unique 10-fold, 20 designs (beside) | 360 | 0.3793 | [0.3618, 0.3904] | 0.1409 | 15.16 | 57.09% | 61.85% | 38.6% | 56.9% | 0/20 |
| Emotion FACES-SHAPES (FACES-SHAPES) — glasser — family10 headline | 984 | family-batch-grouped 10-fold, 20 designs | 360 | 0.3192 | [0.3010, 0.3280] | 0.0963 | 15.60 | 55.93% | 61.18% | 37.7% | 54.5% | 0/20 |
| Emotion FACES-SHAPES (FACES-SHAPES) — glasser — subject-unique | 984 | subject-unique 10-fold, 20 designs (beside) | 360 | 0.3406 | [0.3261, 0.3519] | 0.1130 | 15.45 | 56.34% | 61.94% | 37.9% | 54.9% | 0/20 |
| Gambling REWARD-PUNISH (REWARD-PUNISH) — glasser — family10 headline | 992 | family-batch-grouped 10-fold, 20 designs | 360 | 0.2125 | [0.1992, 0.2220] | 0.0440 | 16.15 | 53.91% | 57.71% | 36.0% | 53.9% | 0/20 |
| Gambling REWARD-PUNISH (REWARD-PUNISH) — glasser — subject-unique | 992 | subject-unique 10-fold, 20 designs (beside) | 360 | 0.2257 | [0.2182, 0.2320] | 0.0504 | 16.10 | 54.15% | 57.76% | 36.5% | 53.8% | 0/20 |
| WM 2BK-0BK (2BK-0BK) — schaefer — family10 headline | 996 | family-batch-grouped 10-fold, 20 designs | 200 | 0.5548 | [0.5497, 0.5618] | 0.3066 | 13.55 | 60.73% | 69.28% | 44.1% | 62.4% | 20/20 |
| WM 2BK-0BK (2BK-0BK) — schaefer — subject-unique | 996 | subject-unique 10-fold, 20 designs (beside) | 200 | 0.5605 | [0.5553, 0.5653] | 0.3128 | 13.50 | 60.85% | 69.83% | 44.3% | 62.4% | 20/20 |
| Language STORY-MATH (STORY-MATH) — schaefer — family10 headline | 988 | family-batch-grouped 10-fold, 20 designs | 200 | 0.4873 | [0.4840, 0.4925] | 0.2368 | 14.22 | 59.28% | 66.70% | 42.3% | 59.7% | 0/20 |
| Language STORY-MATH (STORY-MATH) — schaefer — subject-unique | 988 | subject-unique 10-fold, 20 designs (beside) | 200 | 0.4952 | [0.4904, 0.5020] | 0.2443 | 14.13 | 59.45% | 66.90% | 42.2% | 60.1% | 2/20 |
| Relational REL-MATCH (REL-MATCH) — schaefer — family10 headline | 979 | family-batch-grouped 10-fold, 20 designs | 200 | 0.4608 | [0.4546, 0.4676] | 0.2123 | 14.32 | 58.73% | 67.11% | 42.2% | 59.6% | 0/20 |
| Relational REL-MATCH (REL-MATCH) — schaefer — subject-unique | 979 | subject-unique 10-fold, 20 designs (beside) | 200 | 0.4695 | [0.4633, 0.4752] | 0.2204 | 14.24 | 58.91% | 67.31% | 42.7% | 60.1% | 0/20 |
| Motor AVG-CUE (AVG-CUE) — schaefer — family10 headline | 990 | family-batch-grouped 10-fold, 20 designs | 200 | 0.3829 | [0.3684, 0.3902] | 0.1459 | 15.33 | 57.17% | 61.31% | 37.7% | 56.9% | 0/20 |
| Motor AVG-CUE (AVG-CUE) — schaefer — subject-unique | 990 | subject-unique 10-fold, 20 designs (beside) | 200 | 0.3954 | [0.3888, 0.4059] | 0.1560 | 15.23 | 57.41% | 61.06% | 37.8% | 57.7% | 0/20 |
| Social TOM-RANDOM (TOM-RANDOM) — schaefer — family10 headline | 987 | family-batch-grouped 10-fold, 20 designs | 200 | 0.3525 | [0.3470, 0.3621] | 0.1227 | 15.37 | 56.57% | 62.41% | 38.2% | 54.9% | 0/20 |
| Social TOM-RANDOM (TOM-RANDOM) — schaefer — subject-unique | 987 | subject-unique 10-fold, 20 designs (beside) | 200 | 0.3655 | [0.3606, 0.3782] | 0.1329 | 15.27 | 56.82% | 62.97% | 38.8% | 55.1% | 0/20 |
| Emotion FACES-SHAPES (FACES-SHAPES) — schaefer — family10 headline | 984 | family-batch-grouped 10-fold, 20 designs | 200 | 0.3279 | [0.3205, 0.3380] | 0.1060 | 15.58 | 56.09% | 60.32% | 37.9% | 56.1% | 0/20 |
| Emotion FACES-SHAPES (FACES-SHAPES) — schaefer — subject-unique | 984 | subject-unique 10-fold, 20 designs (beside) | 200 | 0.3472 | [0.3366, 0.3613] | 0.1201 | 15.46 | 56.47% | 60.62% | 37.8% | 55.8% | 0/20 |
| Gambling REWARD-PUNISH (REWARD-PUNISH) — schaefer — family10 headline | 992 | family-batch-grouped 10-fold, 20 designs | 200 | 0.2161 | [0.2036, 0.2241] | 0.0457 | 16.13 | 53.97% | 57.61% | 36.4% | 53.7% | 0/20 |
| Gambling REWARD-PUNISH (REWARD-PUNISH) — schaefer — subject-unique | 992 | subject-unique 10-fold, 20 designs (beside) | 200 | 0.2270 | [0.2191, 0.2305] | 0.0511 | 16.09 | 54.18% | 57.51% | 36.6% | 53.6% | 0/20 |

##### 3. Full-cohort WM + relational stacks on Glasser-360 and Schaefer-200 (n=979)

| Model | n | Outer CV | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WM + rel stack — glasser — ridge on concatenated features — family10 | 979 | 20 designs, full rel-complete n=979 | 720 | 0.5443 | [0.5334, 0.5508] | 0.2926 | 13.51 | 60.50% | 69.51% | 44.5% | 62.1% | 20/20 |
| WM + rel stack — glasser — NNLS stack (nested inner OOF) — family10 | 979 | 20 designs, full rel-complete n=979 | 720 | 0.5545 | [0.5460, 0.5601] | 0.3070 | 13.44 | 60.72% | 69.00% | 44.5% | 62.3% | 20/20 |
| WM + rel stack — glasser — nested-calibrated blend (nested inner OOF) — family10 | 979 | 20 designs, full rel-complete n=979 | 720 | 0.5527 | [0.5429, 0.5583] | 0.3050 | 13.46 | 60.68% | 69.10% | 44.4% | 62.3% | 20/20 |
| Base WM 2BK-0BK alone — glasser — family10 | 979 | same n=979 subjects/folds as stack rows | 360 | 0.5306 | [0.5261, 0.5372] | 0.2814 | 13.66 | 60.20% | 68.59% | 44.0% | 61.5% | 20/20 |
| Base Relational REL-MATCH alone — glasser — family10 | 979 | same n=979 subjects/folds as stack rows | 360 | 0.4293 | [0.4172, 0.4411] | 0.1822 | 14.60 | 58.09% | 65.73% | 41.4% | 58.7% | 0/20 |
| WM + rel stack — glasser — ridge on concatenated features — subject | 979 | 20 designs, full rel-complete n=979 | 720 | 0.5507 | [0.5393, 0.5593] | 0.3004 | 13.46 | 60.64% | 69.77% | 44.8% | 62.5% | 20/20 |
| WM + rel stack — glasser — NNLS stack (nested inner OOF) — subject | 979 | 20 designs, full rel-complete n=979 | 720 | 0.5605 | [0.5527, 0.5673] | 0.3140 | 13.40 | 60.85% | 69.25% | 44.5% | 62.2% | 20/20 |
| WM + rel stack — glasser — nested-calibrated blend (nested inner OOF) — subject | 979 | 20 designs, full rel-complete n=979 | 720 | 0.5595 | [0.5500, 0.5668] | 0.3130 | 13.41 | 60.83% | 69.36% | 44.5% | 62.2% | 20/20 |
| Base WM 2BK-0BK alone — glasser — subject | 979 | same n=979 subjects/folds as stack rows | 360 | 0.5378 | [0.5300, 0.5445] | 0.2891 | 13.59 | 60.35% | 69.10% | 44.1% | 61.6% | 20/20 |
| Base Relational REL-MATCH alone — glasser — subject | 979 | same n=979 subjects/folds as stack rows | 360 | 0.4327 | [0.4156, 0.4461] | 0.1851 | 14.56 | 58.16% | 65.32% | 42.0% | 58.9% | 0/20 |
| WM + rel stack — schaefer — ridge on concatenated features — family10 | 979 | 20 designs, full rel-complete n=979 | 400 | 0.5781 | [0.5739, 0.5856] | 0.3341 | 13.08 | 61.24% | 71.09% | 45.9% | 63.7% | 20/20 |
| WM + rel stack — schaefer — NNLS stack (nested inner OOF) — family10 | 979 | 20 designs, full rel-complete n=979 | 400 | 0.5763 | [0.5726, 0.5798] | 0.3317 | 13.14 | 61.20% | 69.87% | 45.9% | 64.4% | 20/20 |
| WM + rel stack — schaefer — nested-calibrated blend (nested inner OOF) — family10 | 979 | 20 designs, full rel-complete n=979 | 400 | 0.5735 | [0.5700, 0.5778] | 0.3286 | 13.16 | 61.14% | 70.02% | 46.2% | 64.0% | 20/20 |
| Base WM 2BK-0BK alone — schaefer — family10 | 979 | same n=979 subjects/folds as stack rows | 200 | 0.5485 | [0.5414, 0.5527] | 0.3002 | 13.47 | 60.59% | 68.95% | 45.0% | 62.8% | 20/20 |
| Base Relational REL-MATCH alone — schaefer — family10 | 979 | same n=979 subjects/folds as stack rows | 200 | 0.4609 | [0.4542, 0.4671] | 0.2123 | 14.31 | 58.74% | 66.91% | 42.3% | 59.6% | 0/20 |
| WM + rel stack — schaefer — ridge on concatenated features — subject | 979 | 20 designs, full rel-complete n=979 | 400 | 0.5878 | [0.5815, 0.5936] | 0.3455 | 13.00 | 61.46% | 71.40% | 46.7% | 63.5% | 20/20 |
| WM + rel stack — schaefer — NNLS stack (nested inner OOF) — subject | 979 | 20 designs, full rel-complete n=979 | 400 | 0.5834 | [0.5783, 0.5879] | 0.3402 | 13.07 | 61.36% | 70.43% | 45.5% | 64.0% | 20/20 |
| WM + rel stack — schaefer — nested-calibrated blend (nested inner OOF) — subject | 979 | 20 designs, full rel-complete n=979 | 400 | 0.5811 | [0.5761, 0.5858] | 0.3375 | 13.09 | 61.31% | 70.17% | 45.9% | 63.7% | 20/20 |
| Base WM 2BK-0BK alone — schaefer — subject | 979 | same n=979 subjects/folds as stack rows | 200 | 0.5530 | [0.5493, 0.5578] | 0.3050 | 13.44 | 60.69% | 69.41% | 45.0% | 63.1% | 20/20 |
| Base Relational REL-MATCH alone — schaefer — subject | 979 | same n=979 subjects/folds as stack rows | 200 | 0.4697 | [0.4624, 0.4747] | 0.2206 | 14.23 | 58.92% | 67.16% | 43.1% | 59.8% | 0/20 |

##### 4. All-7-task stacks on the common-complete subjects (n=960)

| Model | n | Outer CV | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All-7-task stack — glasser — ridge on concatenated 7 task blocks — family10 | 960 | 20 designs, common complete n=960 | 2,520 | 0.5659 | [0.5548, 0.5811] | 0.3180 | 13.47 | 60.97% | 70.16% | 42.9% | 62.3% | 20/20 |
| All-7-task stack — glasser — NNLS stack (nested inner OOF) — family10 | 960 | 20 designs, common complete n=960 | 2,520 | 0.5838 | [0.5790, 0.5873] | 0.3401 | 13.15 | 61.37% | 70.00% | 46.7% | 63.4% | 20/20 |
| All-7-task stack — glasser — nested-calibrated blend (nested inner OOF) — family10 | 960 | 20 designs, common complete n=960 | 2,520 | 0.5812 | [0.5762, 0.5851] | 0.3368 | 13.17 | 61.31% | 69.64% | 46.9% | 63.1% | 20/20 |
| Base WM 2BK-0BK alone on common n=960 — glasser — family10 | 960 | same 960 subjects/folds | 360 | 0.5360 | [0.5295, 0.5407] | 0.2869 | 13.63 | 60.32% | 68.28% | 43.9% | 61.7% | 20/20 |
| Base Relational REL-MATCH alone on common n=960 — glasser — family10 | 960 | same 960 subjects/folds | 360 | 0.4369 | [0.4294, 0.4471] | 0.1870 | 14.66 | 58.25% | 65.21% | 41.2% | 58.4% | 0/20 |
| All-7-task stack — glasser — ridge on concatenated 7 task blocks — subject | 960 | 20 designs, common complete n=960 | 2,520 | 0.5806 | [0.5663, 0.5912] | 0.3362 | 13.34 | 61.30% | 69.53% | 44.1% | 62.6% | 20/20 |
| All-7-task stack — glasser — NNLS stack (nested inner OOF) — subject | 960 | 20 designs, common complete n=960 | 2,520 | 0.5882 | [0.5799, 0.5954] | 0.3452 | 13.08 | 61.47% | 70.36% | 46.8% | 63.5% | 20/20 |
| All-7-task stack — glasser — nested-calibrated blend (nested inner OOF) — subject | 960 | 20 designs, common complete n=960 | 2,520 | 0.5870 | [0.5782, 0.5948] | 0.3438 | 13.10 | 61.44% | 70.00% | 46.9% | 63.4% | 20/20 |
| Base WM 2BK-0BK alone on common n=960 — glasser — subject | 960 | same 960 subjects/folds | 360 | 0.5395 | [0.5333, 0.5502] | 0.2908 | 13.59 | 60.39% | 68.23% | 44.4% | 61.7% | 20/20 |
| Base Relational REL-MATCH alone on common n=960 — glasser — subject | 960 | same 960 subjects/folds | 360 | 0.4381 | [0.4194, 0.4525] | 0.1889 | 14.64 | 58.27% | 64.58% | 41.5% | 58.4% | 0/20 |
| All-7-task stack — schaefer — ridge on concatenated 7 task blocks — family10 | 960 | 20 designs, common complete n=960 | 1,400 | 0.6391 | [0.6243, 0.6431] | 0.4070 | 12.46 | 62.65% | 72.50% | 47.0% | 64.7% | 20/20 |
| All-7-task stack — schaefer — NNLS stack (nested inner OOF) — family10 | 960 | 20 designs, common complete n=960 | 1,400 | 0.6096 | [0.6045, 0.6144] | 0.3712 | 12.71 | 61.95% | 70.62% | 47.7% | 64.7% | 20/20 |
| All-7-task stack — schaefer — nested-calibrated blend (nested inner OOF) — family10 | 960 | 20 designs, common complete n=960 | 1,400 | 0.6047 | [0.5990, 0.6095] | 0.3652 | 12.75 | 61.84% | 70.05% | 47.6% | 64.5% | 20/20 |
| Base WM 2BK-0BK alone on common n=960 — schaefer — family10 | 960 | same 960 subjects/folds | 200 | 0.5530 | [0.5447, 0.5568] | 0.3054 | 13.45 | 60.69% | 68.33% | 45.1% | 63.2% | 20/20 |
| Base Relational REL-MATCH alone on common n=960 — schaefer — family10 | 960 | same 960 subjects/folds | 200 | 0.4639 | [0.4578, 0.4725] | 0.2147 | 14.39 | 58.80% | 66.51% | 41.7% | 59.0% | 0/20 |
| All-7-task stack — schaefer — ridge on concatenated 7 task blocks — subject | 960 | 20 designs, common complete n=960 | 1,400 | 0.6477 | [0.6414, 0.6540] | 0.4183 | 12.38 | 62.85% | 72.34% | 47.6% | 65.5% | 20/20 |
| All-7-task stack — schaefer — NNLS stack (nested inner OOF) — subject | 960 | 20 designs, common complete n=960 | 1,400 | 0.6150 | [0.6093, 0.6190] | 0.3779 | 12.66 | 62.08% | 70.73% | 47.8% | 65.3% | 20/20 |
| All-7-task stack — schaefer — nested-calibrated blend (nested inner OOF) — subject | 960 | 20 designs, common complete n=960 | 1,400 | 0.6086 | [0.6039, 0.6143] | 0.3698 | 12.71 | 61.93% | 70.10% | 47.6% | 64.9% | 20/20 |
| Base WM 2BK-0BK alone on common n=960 — schaefer — subject | 960 | same 960 subjects/folds | 200 | 0.5558 | [0.5510, 0.5632] | 0.3087 | 13.42 | 60.75% | 68.33% | 45.3% | 63.1% | 20/20 |
| Base Relational REL-MATCH alone on common n=960 — schaefer — subject | 960 | same 960 subjects/folds | 200 | 0.4729 | [0.4662, 0.4818] | 0.2234 | 14.30 | 58.98% | 66.67% | 42.1% | 59.1% | 0/20 |

##### 5. Leave-one-task-out check on the all-7-task stack (n=960)

| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 | splits r≥0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nnls — exclude WM 2BK-0BK — family10 (LOTO -0.0578 vs full) | 960 | 2,160 | 0.5261 | [0.5176, 0.5311] | 0.2761 | 13.76 | 60.10% | 69.11% | 43.4% | 60.9% | 20/20 |
| nnls — exclude Relational REL-MATCH — family10 (LOTO -0.0044 vs full) | 960 | 2,160 | 0.5794 | [0.5748, 0.5828] | 0.3349 | 13.18 | 61.27% | 69.74% | 46.0% | 63.6% | 20/20 |
| nnls — exclude Social TOM-RANDOM — family10 (LOTO +0.0002 vs full) | 960 | 2,160 | 0.5841 | [0.5791, 0.5873] | 0.3404 | 13.15 | 61.38% | 69.95% | 46.7% | 63.4% | 20/20 |
| nnls — exclude Motor AVG-CUE — family10 (LOTO +0.0002 vs full) | 960 | 2,160 | 0.5840 | [0.5793, 0.5880] | 0.3404 | 13.15 | 61.37% | 69.90% | 46.8% | 63.3% | 20/20 |
| nnls — exclude Language STORY-MATH — family10 (LOTO -0.0260 vs full) | 960 | 2,160 | 0.5578 | [0.5525, 0.5640] | 0.3099 | 13.46 | 60.79% | 69.53% | 45.5% | 62.0% | 20/20 |
| nnls — exclude Emotion FACES-SHAPES — family10 (LOTO +0.0004 vs full) | 960 | 2,160 | 0.5842 | [0.5796, 0.5879] | 0.3404 | 13.15 | 61.38% | 70.00% | 46.9% | 63.3% | 20/20 |
| nnls — exclude Gambling REWARD-PUNISH — family10 (LOTO +0.0000 vs full) | 960 | 2,160 | 0.5838 | [0.5790, 0.5873] | 0.3401 | 13.15 | 61.37% | 70.00% | 46.7% | 63.4% | 20/20 |
| nested_calibrated_blend — exclude WM 2BK-0BK — family10 (LOTO -0.0562 vs full) | 960 | 2,160 | 0.5251 | [0.5160, 0.5301] | 0.2751 | 13.74 | 60.08% | 69.17% | 43.8% | 60.9% | 20/20 |
| nested_calibrated_blend — exclude Relational REL-MATCH — family10 (LOTO -0.0022 vs full) | 960 | 2,160 | 0.5790 | [0.5742, 0.5822] | 0.3346 | 13.18 | 61.26% | 69.69% | 46.3% | 63.2% | 20/20 |
| nested_calibrated_blend — exclude Social TOM-RANDOM — family10 (LOTO +0.0002 vs full) | 960 | 2,160 | 0.5814 | [0.5765, 0.5850] | 0.3371 | 13.16 | 61.32% | 69.69% | 46.8% | 63.0% | 20/20 |
| nested_calibrated_blend — exclude Motor AVG-CUE — family10 (LOTO +0.0004 vs full) | 960 | 2,160 | 0.5816 | [0.5764, 0.5851] | 0.3375 | 13.16 | 61.32% | 69.58% | 46.8% | 63.2% | 20/20 |
| nested_calibrated_blend — exclude Language STORY-MATH — family10 (LOTO -0.0258 vs full) | 960 | 2,160 | 0.5555 | [0.5501, 0.5612] | 0.3075 | 13.47 | 60.74% | 69.38% | 45.3% | 62.1% | 20/20 |
| nested_calibrated_blend — exclude Emotion FACES-SHAPES — family10 (LOTO +0.0000 vs full) | 960 | 2,160 | 0.5812 | [0.5764, 0.5849] | 0.3369 | 13.16 | 61.31% | 69.58% | 46.8% | 63.1% | 20/20 |
| nested_calibrated_blend — exclude Gambling REWARD-PUNISH — family10 (LOTO +0.0001 vs full) | 960 | 2,160 | 0.5813 | [0.5764, 0.5851] | 0.3370 | 13.16 | 61.31% | 69.64% | 46.9% | 63.1% | 20/20 |
| ridge_concat — exclude WM 2BK-0BK — family10 (LOTO -0.0534 vs full) | 960 | 2,160 | 0.5126 | [0.4931, 0.5285] | 0.2627 | 13.95 | 59.81% | 68.44% | 42.7% | 59.8% | 18/20 |
| ridge_concat — exclude Relational REL-MATCH — family10 (LOTO -0.0011 vs full) | 960 | 2,160 | 0.5649 | [0.5475, 0.5756] | 0.3108 | 13.55 | 60.95% | 67.86% | 42.9% | 61.4% | 20/20 |
| ridge_concat — exclude Social TOM-RANDOM — family10 (LOTO +0.0103 vs full) | 960 | 2,160 | 0.5762 | [0.5641, 0.5904] | 0.3275 | 13.31 | 61.20% | 70.83% | 44.9% | 62.7% | 20/20 |
| ridge_concat — exclude Motor AVG-CUE — family10 (LOTO -0.0105 vs full) | 960 | 2,160 | 0.5554 | [0.5439, 0.5704] | 0.3055 | 13.57 | 60.74% | 70.21% | 42.6% | 62.0% | 20/20 |
| ridge_concat — exclude Language STORY-MATH — family10 (LOTO -0.0215 vs full) | 960 | 2,160 | 0.5444 | [0.5298, 0.5613] | 0.2957 | 13.70 | 60.50% | 68.91% | 42.7% | 60.5% | 20/20 |
| ridge_concat — exclude Emotion FACES-SHAPES — family10 (LOTO -0.0020 vs full) | 960 | 2,160 | 0.5639 | [0.5471, 0.5738] | 0.3169 | 13.41 | 60.93% | 69.74% | 43.8% | 62.6% | 20/20 |
| ridge_concat — exclude Gambling REWARD-PUNISH — family10 (LOTO +0.0105 vs full) | 960 | 2,160 | 0.5764 | [0.5672, 0.5924] | 0.3275 | 13.31 | 61.20% | 70.62% | 44.5% | 63.0% | 20/20 |
| nnls — exclude WM 2BK-0BK — subject (LOTO -0.0570 vs full) | 960 | 2,160 | 0.5312 | [0.5173, 0.5376] | 0.2815 | 13.71 | 60.21% | 68.85% | 43.6% | 61.2% | 20/20 |
| nnls — exclude Relational REL-MATCH — subject (LOTO -0.0042 vs full) | 960 | 2,160 | 0.5840 | [0.5763, 0.5904] | 0.3403 | 13.10 | 61.37% | 70.26% | 46.5% | 63.5% | 20/20 |
| nnls — exclude Social TOM-RANDOM — subject (LOTO +0.0000 vs full) | 960 | 2,160 | 0.5882 | [0.5801, 0.5954] | 0.3453 | 13.08 | 61.47% | 70.36% | 46.8% | 63.5% | 20/20 |
| nnls — exclude Motor AVG-CUE — subject (LOTO +0.0018 vs full) | 960 | 2,160 | 0.5900 | [0.5800, 0.5959] | 0.3477 | 13.07 | 61.51% | 70.42% | 46.7% | 63.5% | 20/20 |
| nnls — exclude Language STORY-MATH — subject (LOTO -0.0270 vs full) | 960 | 2,160 | 0.5611 | [0.5525, 0.5693] | 0.3140 | 13.43 | 60.87% | 69.74% | 45.3% | 62.6% | 20/20 |
| nnls — exclude Emotion FACES-SHAPES — subject (LOTO +0.0003 vs full) | 960 | 2,160 | 0.5885 | [0.5807, 0.5968] | 0.3456 | 13.07 | 61.47% | 70.26% | 46.6% | 63.5% | 20/20 |
| nnls — exclude Gambling REWARD-PUNISH — subject (LOTO +0.0000 vs full) | 960 | 2,160 | 0.5882 | [0.5799, 0.5954] | 0.3452 | 13.08 | 61.47% | 70.36% | 46.8% | 63.5% | 20/20 |
| nested_calibrated_blend — exclude WM 2BK-0BK — subject (LOTO -0.0572 vs full) | 960 | 2,160 | 0.5297 | [0.5131, 0.5385] | 0.2800 | 13.71 | 60.18% | 68.80% | 44.1% | 61.3% | 20/20 |
| nested_calibrated_blend — exclude Relational REL-MATCH — subject (LOTO -0.0036 vs full) | 960 | 2,160 | 0.5834 | [0.5752, 0.5910] | 0.3396 | 13.11 | 61.36% | 70.21% | 46.5% | 63.5% | 20/20 |
| nested_calibrated_blend — exclude Social TOM-RANDOM — subject (LOTO -0.0001 vs full) | 960 | 2,160 | 0.5869 | [0.5785, 0.5947] | 0.3437 | 13.09 | 61.44% | 70.05% | 46.9% | 63.3% | 20/20 |
| nested_calibrated_blend — exclude Motor AVG-CUE — subject (LOTO +0.0002 vs full) | 960 | 2,160 | 0.5872 | [0.5783, 0.5948] | 0.3443 | 13.10 | 61.45% | 70.05% | 46.9% | 63.4% | 20/20 |
| nested_calibrated_blend — exclude Language STORY-MATH — subject (LOTO -0.0288 vs full) | 960 | 2,160 | 0.5582 | [0.5492, 0.5685] | 0.3104 | 13.44 | 60.80% | 69.84% | 45.5% | 62.3% | 20/20 |
| nested_calibrated_blend — exclude Emotion FACES-SHAPES — subject (LOTO +0.0001 vs full) | 960 | 2,160 | 0.5871 | [0.5782, 0.5948] | 0.3439 | 13.09 | 61.44% | 70.05% | 46.9% | 63.3% | 20/20 |
| nested_calibrated_blend — exclude Gambling REWARD-PUNISH — subject (LOTO +0.0002 vs full) | 960 | 2,160 | 0.5872 | [0.5783, 0.5948] | 0.3441 | 13.09 | 61.45% | 70.05% | 46.9% | 63.4% | 20/20 |
| ridge_concat — exclude WM 2BK-0BK — subject (LOTO -0.0529 vs full) | 960 | 2,160 | 0.5276 | [0.5129, 0.5489] | 0.2782 | 13.80 | 60.14% | 68.02% | 43.6% | 60.5% | 20/20 |
| ridge_concat — exclude Relational REL-MATCH — subject (LOTO -0.0047 vs full) | 960 | 2,160 | 0.5759 | [0.5518, 0.5878] | 0.3243 | 13.46 | 61.19% | 67.86% | 43.2% | 62.5% | 20/20 |
| ridge_concat — exclude Social TOM-RANDOM — subject (LOTO +0.0089 vs full) | 960 | 2,160 | 0.5895 | [0.5701, 0.6037] | 0.3409 | 13.19 | 61.50% | 70.78% | 45.0% | 63.1% | 20/20 |
| ridge_concat — exclude Motor AVG-CUE — subject (LOTO -0.0111 vs full) | 960 | 2,160 | 0.5694 | [0.5564, 0.5788] | 0.3216 | 13.42 | 61.05% | 69.58% | 43.4% | 62.4% | 20/20 |
| ridge_concat — exclude Language STORY-MATH — subject (LOTO -0.0261 vs full) | 960 | 2,160 | 0.5545 | [0.5397, 0.5732] | 0.3070 | 13.61 | 60.72% | 68.23% | 42.7% | 60.7% | 20/20 |
| ridge_concat — exclude Emotion FACES-SHAPES — subject (LOTO -0.0040 vs full) | 960 | 2,160 | 0.5765 | [0.5546, 0.5894] | 0.3289 | 13.31 | 61.21% | 69.74% | 44.4% | 62.4% | 20/20 |
| ridge_concat — exclude Gambling REWARD-PUNISH — subject (LOTO +0.0065 vs full) | 960 | 2,160 | 0.5871 | [0.5660, 0.6004] | 0.3401 | 13.23 | 61.44% | 70.21% | 44.8% | 63.6% | 20/20 |
| nnls — exclude WM 2BK-0BK — family10 (LOTO -0.0516 vs full) | 960 | 1,200 | 0.5579 | [0.5519, 0.5626] | 0.3108 | 13.39 | 60.79% | 69.95% | 45.0% | 62.3% | 20/20 |
| nnls — exclude Relational REL-MATCH — family10 (LOTO -0.0072 vs full) | 960 | 1,200 | 0.6024 | [0.5965, 0.6068] | 0.3625 | 12.75 | 61.79% | 70.10% | 47.2% | 64.6% | 20/20 |
| nnls — exclude Social TOM-RANDOM — family10 (LOTO +0.0000 vs full) | 960 | 1,200 | 0.6096 | [0.6045, 0.6144] | 0.3712 | 12.71 | 61.95% | 70.62% | 47.7% | 64.7% | 20/20 |
| nnls — exclude Motor AVG-CUE — family10 (LOTO +0.0000 vs full) | 960 | 1,200 | 0.6096 | [0.6045, 0.6144] | 0.3712 | 12.71 | 61.95% | 70.62% | 47.7% | 64.7% | 20/20 |
| nnls — exclude Language STORY-MATH — family10 (LOTO -0.0346 vs full) | 960 | 1,200 | 0.5749 | [0.5681, 0.5803] | 0.3301 | 13.23 | 61.17% | 69.43% | 46.5% | 63.4% | 20/20 |
| nnls — exclude Emotion FACES-SHAPES — family10 (LOTO +0.0000 vs full) | 960 | 1,200 | 0.6096 | [0.6045, 0.6144] | 0.3712 | 12.71 | 61.95% | 70.62% | 47.7% | 64.7% | 20/20 |
| nnls — exclude Gambling REWARD-PUNISH — family10 (LOTO +0.0000 vs full) | 960 | 1,200 | 0.6096 | [0.6045, 0.6144] | 0.3712 | 12.71 | 61.95% | 70.62% | 47.7% | 64.7% | 20/20 |
| nested_calibrated_blend — exclude WM 2BK-0BK — family10 (LOTO -0.0462 vs full) | 960 | 1,200 | 0.5586 | [0.5539, 0.5637] | 0.3115 | 13.35 | 60.81% | 70.00% | 45.5% | 62.1% | 20/20 |
| nested_calibrated_blend — exclude Relational REL-MATCH — family10 (LOTO -0.0029 vs full) | 960 | 1,200 | 0.6018 | [0.5954, 0.6060] | 0.3615 | 12.76 | 61.78% | 69.90% | 47.4% | 64.6% | 20/20 |
| nested_calibrated_blend — exclude Social TOM-RANDOM — family10 (LOTO -0.0001 vs full) | 960 | 1,200 | 0.6047 | [0.5988, 0.6092] | 0.3651 | 12.75 | 61.84% | 70.10% | 47.7% | 64.5% | 20/20 |
| nested_calibrated_blend — exclude Motor AVG-CUE — family10 (LOTO +0.0001 vs full) | 960 | 1,200 | 0.6048 | [0.5995, 0.6088] | 0.3652 | 12.75 | 61.85% | 70.10% | 47.8% | 64.5% | 20/20 |
| nested_calibrated_blend — exclude Language STORY-MATH — family10 (LOTO -0.0307 vs full) | 960 | 1,200 | 0.5741 | [0.5676, 0.5786] | 0.3290 | 13.20 | 61.15% | 69.69% | 46.9% | 62.9% | 20/20 |
| nested_calibrated_blend — exclude Emotion FACES-SHAPES — family10 (LOTO -0.0001 vs full) | 960 | 1,200 | 0.6047 | [0.5985, 0.6090] | 0.3650 | 12.75 | 61.84% | 70.00% | 47.9% | 64.5% | 20/20 |
| nested_calibrated_blend — exclude Gambling REWARD-PUNISH — family10 (LOTO +0.0001 vs full) | 960 | 1,200 | 0.6049 | [0.5991, 0.6092] | 0.3654 | 12.75 | 61.85% | 70.00% | 47.8% | 64.5% | 20/20 |
| ridge_concat — exclude WM 2BK-0BK — family10 (LOTO -0.0586 vs full) | 960 | 1,200 | 0.5806 | [0.5679, 0.5878] | 0.3342 | 13.20 | 61.30% | 69.01% | 44.8% | 62.2% | 20/20 |
| ridge_concat — exclude Relational REL-MATCH — family10 (LOTO -0.0187 vs full) | 960 | 1,200 | 0.6204 | [0.6065, 0.6243] | 0.3844 | 12.76 | 62.21% | 69.69% | 45.8% | 64.8% | 20/20 |
| ridge_concat — exclude Social TOM-RANDOM — family10 (LOTO +0.0098 vs full) | 960 | 1,200 | 0.6490 | [0.6352, 0.6541] | 0.4206 | 12.29 | 62.88% | 73.12% | 48.0% | 65.2% | 20/20 |
| ridge_concat — exclude Motor AVG-CUE — family10 (LOTO -0.0071 vs full) | 960 | 1,200 | 0.6320 | [0.6190, 0.6350] | 0.3985 | 12.50 | 62.48% | 72.08% | 47.8% | 64.6% | 20/20 |
| ridge_concat — exclude Language STORY-MATH — family10 (LOTO -0.0496 vs full) | 960 | 1,200 | 0.5895 | [0.5767, 0.5957] | 0.3440 | 13.19 | 61.50% | 70.78% | 45.6% | 62.8% | 20/20 |
| ridge_concat — exclude Emotion FACES-SHAPES — family10 (LOTO -0.0097 vs full) | 960 | 1,200 | 0.6294 | [0.6153, 0.6332] | 0.3948 | 12.62 | 62.42% | 72.29% | 47.0% | 64.5% | 20/20 |
| ridge_concat — exclude Gambling REWARD-PUNISH — family10 (LOTO +0.0059 vs full) | 960 | 1,200 | 0.6450 | [0.6339, 0.6501] | 0.4154 | 12.33 | 62.79% | 73.02% | 48.5% | 65.8% | 20/20 |
| nnls — exclude WM 2BK-0BK — subject (LOTO -0.0506 vs full) | 960 | 1,200 | 0.5644 | [0.5579, 0.5697] | 0.3181 | 13.31 | 60.94% | 69.84% | 45.2% | 62.3% | 20/20 |
| nnls — exclude Relational REL-MATCH — subject (LOTO -0.0082 vs full) | 960 | 1,200 | 0.6068 | [0.5988, 0.6104] | 0.3679 | 12.71 | 61.89% | 70.10% | 47.0% | 64.5% | 20/20 |
| nnls — exclude Social TOM-RANDOM — subject (LOTO +0.0000 vs full) | 960 | 1,200 | 0.6150 | [0.6093, 0.6190] | 0.3779 | 12.66 | 62.08% | 70.73% | 47.8% | 65.3% | 20/20 |
| nnls — exclude Motor AVG-CUE — subject (LOTO +0.0000 vs full) | 960 | 1,200 | 0.6150 | [0.6093, 0.6190] | 0.3779 | 12.66 | 62.08% | 70.73% | 47.8% | 65.3% | 20/20 |
| nnls — exclude Language STORY-MATH — subject (LOTO -0.0346 vs full) | 960 | 1,200 | 0.5804 | [0.5778, 0.5874] | 0.3362 | 13.17 | 61.29% | 69.38% | 46.6% | 63.7% | 20/20 |
| nnls — exclude Emotion FACES-SHAPES — subject (LOTO +0.0000 vs full) | 960 | 1,200 | 0.6150 | [0.6093, 0.6190] | 0.3779 | 12.66 | 62.08% | 70.73% | 47.8% | 65.3% | 20/20 |
| nnls — exclude Gambling REWARD-PUNISH — subject (LOTO +0.0000 vs full) | 960 | 1,200 | 0.6150 | [0.6093, 0.6190] | 0.3779 | 12.66 | 62.08% | 70.73% | 47.8% | 65.3% | 20/20 |
| nested_calibrated_blend — exclude WM 2BK-0BK — subject (LOTO -0.0440 vs full) | 960 | 1,200 | 0.5645 | [0.5560, 0.5697] | 0.3182 | 13.28 | 60.94% | 69.84% | 45.3% | 62.3% | 20/20 |
| nested_calibrated_blend — exclude Relational REL-MATCH — subject (LOTO -0.0028 vs full) | 960 | 1,200 | 0.6057 | [0.5978, 0.6102] | 0.3664 | 12.73 | 61.87% | 70.16% | 47.2% | 64.7% | 20/20 |
| nested_calibrated_blend — exclude Social TOM-RANDOM — subject (LOTO -0.0001 vs full) | 960 | 1,200 | 0.6085 | [0.6040, 0.6143] | 0.3696 | 12.71 | 61.93% | 70.16% | 47.7% | 65.0% | 20/20 |
| nested_calibrated_blend — exclude Motor AVG-CUE — subject (LOTO +0.0002 vs full) | 960 | 1,200 | 0.6088 | [0.6036, 0.6141] | 0.3701 | 12.71 | 61.94% | 70.10% | 47.8% | 64.9% | 20/20 |
| nested_calibrated_blend — exclude Language STORY-MATH — subject (LOTO -0.0289 vs full) | 960 | 1,200 | 0.5797 | [0.5759, 0.5873] | 0.3356 | 13.15 | 61.28% | 69.32% | 46.6% | 63.2% | 20/20 |
| nested_calibrated_blend — exclude Emotion FACES-SHAPES — subject (LOTO +0.0001 vs full) | 960 | 1,200 | 0.6087 | [0.6037, 0.6144] | 0.3699 | 12.71 | 61.93% | 70.10% | 47.5% | 64.9% | 20/20 |
| nested_calibrated_blend — exclude Gambling REWARD-PUNISH — subject (LOTO -0.0000 vs full) | 960 | 1,200 | 0.6086 | [0.6038, 0.6144] | 0.3698 | 12.71 | 61.93% | 70.21% | 47.7% | 65.0% | 20/20 |
| ridge_concat — exclude WM 2BK-0BK — subject (LOTO -0.0543 vs full) | 960 | 1,200 | 0.5934 | [0.5833, 0.6013] | 0.3496 | 13.07 | 61.59% | 69.17% | 45.4% | 63.0% | 20/20 |
| ridge_concat — exclude Relational REL-MATCH — subject (LOTO -0.0196 vs full) | 960 | 1,200 | 0.6281 | [0.6204, 0.6341] | 0.3938 | 12.69 | 62.38% | 70.52% | 46.0% | 65.1% | 20/20 |
| ridge_concat — exclude Social TOM-RANDOM — subject (LOTO +0.0069 vs full) | 960 | 1,200 | 0.6546 | [0.6478, 0.6626] | 0.4279 | 12.23 | 63.02% | 73.49% | 48.0% | 66.2% | 20/20 |
| ridge_concat — exclude Motor AVG-CUE — subject (LOTO -0.0080 vs full) | 960 | 1,200 | 0.6397 | [0.6321, 0.6464] | 0.4080 | 12.43 | 62.66% | 71.77% | 47.4% | 65.7% | 20/20 |
| ridge_concat — exclude Language STORY-MATH — subject (LOTO -0.0474 vs full) | 960 | 1,200 | 0.6003 | [0.5938, 0.6076] | 0.3573 | 13.07 | 61.74% | 70.52% | 45.0% | 63.3% | 20/20 |
| ridge_concat — exclude Emotion FACES-SHAPES — subject (LOTO -0.0083 vs full) | 960 | 1,200 | 0.6393 | [0.6306, 0.6442] | 0.4077 | 12.54 | 62.65% | 72.19% | 47.7% | 65.3% | 20/20 |
| ridge_concat — exclude Gambling REWARD-PUNISH — subject (LOTO +0.0072 vs full) | 960 | 1,200 | 0.6549 | [0.6500, 0.6627] | 0.4281 | 12.20 | 63.02% | 73.49% | 49.0% | 66.6% | 20/20 |

##### 6. Paired split-design comparisons

| Comparison (B − A) | paired designs | median r A | median r B | median Δr | 95% interval Δr | B better | median ΔR² | median ΔMAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all_tasks_family10_nested_calibrated_blend_schaefer_minus_glasser | 20 | 0.5812 | 0.6047 | +0.0231 | [+0.0197, +0.0273] | 20/20 | +0.0277 | -0.409 |
| all_tasks_family10_nnls_schaefer_minus_glasser | 20 | 0.5838 | 0.6096 | +0.0257 | [+0.0222, +0.0296] | 20/20 | +0.0309 | -0.432 |
| all_tasks_family10_ridge_concat_schaefer_minus_glasser | 20 | 0.5659 | 0.6391 | +0.0694 | [+0.0592, +0.0799] | 20/20 | +0.0829 | -0.977 |
| all_tasks_glasser_family10_blend_minus_concat | 20 | 0.5659 | 0.5812 | +0.0154 | [-0.0008, +0.0265] | 19/20 | +0.0189 | -0.251 |
| all_tasks_glasser_family10_nested_calibrated_blend_minus_base_relational | 20 | 0.4369 | 0.5812 | +0.1433 | [+0.1353, +0.1524] | 20/20 | +0.1488 | -1.476 |
| all_tasks_glasser_family10_nested_calibrated_blend_minus_base_wm | 20 | 0.5360 | 0.5812 | +0.0447 | [+0.0400, +0.0500] | 20/20 | +0.0498 | -0.441 |
| all_tasks_glasser_family10_nnls_minus_base_relational | 20 | 0.4369 | 0.5838 | +0.1463 | [+0.1384, +0.1533] | 20/20 | +0.1519 | -1.513 |
| all_tasks_glasser_family10_nnls_minus_base_wm | 20 | 0.5360 | 0.5838 | +0.0483 | [+0.0424, +0.0525] | 20/20 | +0.0539 | -0.459 |
| all_tasks_glasser_family10_nnls_minus_concat | 20 | 0.5659 | 0.5838 | +0.0166 | [+0.0020, +0.0291] | 20/20 | +0.0210 | -0.258 |
| all_tasks_glasser_family10_ridge_concat_minus_base_relational | 20 | 0.4369 | 0.5659 | +0.1309 | [+0.1167, +0.1445] | 20/20 | +0.1320 | -1.219 |
| all_tasks_glasser_family10_ridge_concat_minus_base_wm | 20 | 0.5360 | 0.5659 | +0.0277 | [+0.0198, +0.0465] | 20/20 | +0.0299 | -0.169 |
| all_tasks_glasser_subject_blend_minus_concat | 20 | 0.5806 | 0.5870 | +0.0073 | [-0.0031, +0.0156] | 18/20 | +0.0097 | -0.234 |
| all_tasks_glasser_subject_nested_calibrated_blend_minus_base_relational | 20 | 0.4381 | 0.5870 | +0.1455 | [+0.1352, +0.1651] | 20/20 | +0.1529 | -1.537 |
| all_tasks_glasser_subject_nested_calibrated_blend_minus_base_wm | 20 | 0.5395 | 0.5870 | +0.0462 | [+0.0423, +0.0508] | 20/20 | +0.0519 | -0.486 |
| all_tasks_glasser_subject_nnls_minus_base_relational | 20 | 0.4381 | 0.5882 | +0.1477 | [+0.1377, +0.1647] | 20/20 | +0.1548 | -1.545 |
| all_tasks_glasser_subject_nnls_minus_base_wm | 20 | 0.5395 | 0.5882 | +0.0474 | [+0.0418, +0.0532] | 20/20 | +0.0531 | -0.483 |
| all_tasks_glasser_subject_nnls_minus_concat | 20 | 0.5806 | 0.5882 | +0.0079 | [-0.0004, +0.0157] | 19/20 | +0.0104 | -0.240 |
| all_tasks_glasser_subject_ridge_concat_minus_base_relational | 20 | 0.4381 | 0.5806 | +0.1406 | [+0.1286, +0.1534] | 20/20 | +0.1476 | -1.323 |
| all_tasks_glasser_subject_ridge_concat_minus_base_wm | 20 | 0.5395 | 0.5806 | +0.0396 | [+0.0296, +0.0495] | 20/20 | +0.0424 | -0.249 |
| all_tasks_schaefer_family10_blend_minus_concat | 20 | 0.6391 | 0.6047 | -0.0320 | [-0.0396, -0.0234] | 0/20 | -0.0390 | +0.274 |
| all_tasks_schaefer_family10_nested_calibrated_blend_minus_base_relational | 20 | 0.4639 | 0.6047 | +0.1405 | [+0.1331, +0.1452] | 20/20 | +0.1498 | -1.630 |
| all_tasks_schaefer_family10_nested_calibrated_blend_minus_base_wm | 20 | 0.5530 | 0.6047 | +0.0519 | [+0.0487, +0.0558] | 20/20 | +0.0599 | -0.681 |
| all_tasks_schaefer_family10_nnls_minus_base_relational | 20 | 0.4639 | 0.6096 | +0.1458 | [+0.1392, +0.1499] | 20/20 | +0.1561 | -1.669 |
| all_tasks_schaefer_family10_nnls_minus_base_wm | 20 | 0.5530 | 0.6096 | +0.0570 | [+0.0545, +0.0612] | 20/20 | +0.0663 | -0.722 |
| all_tasks_schaefer_family10_nnls_minus_concat | 20 | 0.6391 | 0.6096 | -0.0271 | [-0.0336, -0.0183] | 0/20 | -0.0333 | +0.240 |
| all_tasks_schaefer_family10_ridge_concat_minus_base_relational | 20 | 0.4639 | 0.6391 | +0.1732 | [+0.1630, +0.1799] | 20/20 | +0.1915 | -1.926 |
| all_tasks_schaefer_family10_ridge_concat_minus_base_wm | 20 | 0.5530 | 0.6391 | +0.0843 | [+0.0770, +0.0913] | 20/20 | +0.0991 | -0.968 |
| all_tasks_schaefer_subject_blend_minus_concat | 20 | 0.6477 | 0.6086 | -0.0369 | [-0.0462, -0.0340] | 0/20 | -0.0453 | +0.322 |
| all_tasks_schaefer_subject_nested_calibrated_blend_minus_base_relational | 20 | 0.4729 | 0.6086 | +0.1374 | [+0.1275, +0.1432] | 20/20 | +0.1484 | -1.607 |
| all_tasks_schaefer_subject_nested_calibrated_blend_minus_base_wm | 20 | 0.5558 | 0.6086 | +0.0529 | [+0.0499, +0.0588] | 20/20 | +0.0612 | -0.708 |
| all_tasks_schaefer_subject_nnls_minus_base_relational | 20 | 0.4729 | 0.6150 | +0.1421 | [+0.1339, +0.1477] | 20/20 | +0.1544 | -1.653 |
| all_tasks_schaefer_subject_nnls_minus_base_wm | 20 | 0.5558 | 0.6150 | +0.0586 | [+0.0546, +0.0640] | 20/20 | +0.0682 | -0.747 |
| all_tasks_schaefer_subject_nnls_minus_concat | 20 | 0.6477 | 0.6150 | -0.0319 | [-0.0397, -0.0289] | 0/20 | -0.0394 | +0.274 |
| all_tasks_schaefer_subject_ridge_concat_minus_base_relational | 20 | 0.4729 | 0.6477 | +0.1743 | [+0.1663, +0.1811] | 20/20 | +0.1943 | -1.933 |
| all_tasks_schaefer_subject_ridge_concat_minus_base_wm | 20 | 0.5558 | 0.6477 | +0.0897 | [+0.0848, +0.0978] | 20/20 | +0.1069 | -1.026 |
| all_tasks_subject_nested_calibrated_blend_schaefer_minus_glasser | 20 | 0.5870 | 0.6086 | +0.0236 | [+0.0155, +0.0286] | 20/20 | +0.0284 | -0.400 |
| all_tasks_subject_nnls_schaefer_minus_glasser | 20 | 0.5882 | 0.6150 | +0.0265 | [+0.0202, +0.0326] | 20/20 | +0.0321 | -0.436 |
| all_tasks_subject_ridge_concat_schaefer_minus_glasser | 20 | 0.5806 | 0.6477 | +0.0681 | [+0.0576, +0.0761] | 20/20 | +0.0836 | -0.958 |
| wm_rel_family10_nested_calibrated_blend_schaefer_minus_glasser | 20 | 0.5527 | 0.5735 | +0.0217 | [+0.0153, +0.0283] | 20/20 | +0.0247 | -0.317 |
| wm_rel_family10_nnls_schaefer_minus_glasser | 20 | 0.5545 | 0.5763 | +0.0221 | [+0.0165, +0.0286] | 20/20 | +0.0252 | -0.311 |
| wm_rel_family10_ridge_concat_schaefer_minus_glasser | 20 | 0.5443 | 0.5781 | +0.0349 | [+0.0288, +0.0443] | 20/20 | +0.0428 | -0.448 |
| wm_rel_glasser_family10_blend_minus_concat | 20 | 0.5443 | 0.5527 | +0.0085 | [+0.0021, +0.0156] | 19/20 | +0.0125 | -0.048 |
| wm_rel_glasser_family10_nested_calibrated_blend_minus_base_wm | 20 | 0.5306 | 0.5527 | +0.0206 | [+0.0143, +0.0256] | 20/20 | +0.0222 | -0.194 |
| wm_rel_glasser_family10_nnls_minus_base_wm | 20 | 0.5306 | 0.5545 | +0.0220 | [+0.0175, +0.0279] | 20/20 | +0.0237 | -0.222 |
| wm_rel_glasser_family10_nnls_minus_concat | 20 | 0.5443 | 0.5545 | +0.0107 | [+0.0059, +0.0165] | 20/20 | +0.0151 | -0.081 |
| wm_rel_glasser_family10_ridge_concat_minus_base_wm | 20 | 0.5306 | 0.5443 | +0.0125 | [+0.0039, +0.0182] | 20/20 | +0.0102 | -0.146 |
| wm_rel_glasser_subject_blend_minus_concat | 20 | 0.5507 | 0.5595 | +0.0076 | [+0.0020, +0.0133] | 20/20 | +0.0114 | -0.043 |
| wm_rel_glasser_subject_nested_calibrated_blend_minus_base_wm | 20 | 0.5378 | 0.5595 | +0.0213 | [+0.0149, +0.0252] | 20/20 | +0.0231 | -0.181 |
| wm_rel_glasser_subject_nnls_minus_base_wm | 20 | 0.5378 | 0.5605 | +0.0226 | [+0.0165, +0.0269] | 20/20 | +0.0246 | -0.192 |
| wm_rel_glasser_subject_nnls_minus_concat | 20 | 0.5507 | 0.5605 | +0.0093 | [+0.0038, +0.0147] | 20/20 | +0.0133 | -0.056 |
| wm_rel_glasser_subject_ridge_concat_minus_base_wm | 20 | 0.5378 | 0.5507 | +0.0127 | [+0.0071, +0.0206] | 20/20 | +0.0112 | -0.134 |
| wm_rel_schaefer_family10_blend_minus_concat | 20 | 0.5781 | 0.5735 | -0.0047 | [-0.0095, -0.0015] | 0/20 | -0.0058 | +0.077 |
| wm_rel_schaefer_family10_nested_calibrated_blend_minus_base_wm | 20 | 0.5485 | 0.5735 | +0.0251 | [+0.0218, +0.0294] | 20/20 | +0.0285 | -0.316 |
| wm_rel_schaefer_family10_nnls_minus_base_wm | 20 | 0.5485 | 0.5763 | +0.0278 | [+0.0244, +0.0322] | 20/20 | +0.0316 | -0.334 |
| wm_rel_schaefer_family10_nnls_minus_concat | 20 | 0.5781 | 0.5763 | -0.0019 | [-0.0060, +0.0003] | 2/20 | -0.0025 | +0.055 |
| wm_rel_schaefer_family10_ridge_concat_minus_base_wm | 20 | 0.5485 | 0.5781 | +0.0298 | [+0.0265, +0.0346] | 20/20 | +0.0339 | -0.403 |
| wm_rel_schaefer_subject_blend_minus_concat | 20 | 0.5878 | 0.5811 | -0.0063 | [-0.0105, -0.0043] | 0/20 | -0.0077 | +0.095 |
| wm_rel_schaefer_subject_nested_calibrated_blend_minus_base_wm | 20 | 0.5530 | 0.5811 | +0.0279 | [+0.0250, +0.0298] | 20/20 | +0.0321 | -0.336 |
| wm_rel_schaefer_subject_nnls_minus_base_wm | 20 | 0.5530 | 0.5834 | +0.0301 | [+0.0276, +0.0324] | 20/20 | +0.0349 | -0.357 |
| wm_rel_schaefer_subject_nnls_minus_concat | 20 | 0.5878 | 0.5834 | -0.0041 | [-0.0083, -0.0020] | 0/20 | -0.0049 | +0.069 |
| wm_rel_schaefer_subject_ridge_concat_minus_base_wm | 20 | 0.5530 | 0.5878 | +0.0341 | [+0.0307, +0.0391] | 20/20 | +0.0396 | -0.427 |
| wm_rel_subject_nested_calibrated_blend_schaefer_minus_glasser | 20 | 0.5595 | 0.5811 | +0.0230 | [+0.0163, +0.0287] | 20/20 | +0.0262 | -0.312 |
| wm_rel_subject_nnls_schaefer_minus_glasser | 20 | 0.5605 | 0.5834 | +0.0238 | [+0.0177, +0.0293] | 20/20 | +0.0272 | -0.325 |
| wm_rel_subject_ridge_concat_schaefer_minus_glasser | 20 | 0.5507 | 0.5878 | +0.0367 | [+0.0307, +0.0475] | 20/20 | +0.0447 | -0.470 |

#### What we found

- **WM + relational stack nested-prefix curve:** Same features and same pre-registered ridge design at n=500, 750 and 979 on nested sorted-ID prefixes of the 979 rel-complete subjects. Family-batch-grouped 10-fold (headline): n=500: 0.5882 (95% CI [0.5712, 0.5986]); n=750: 0.5828 (95% CI [0.5755, 0.5904]); n=979: 0.5443 (95% CI [0.5334, 0.5508]). Subject-unique 10-fold (beside): n=500: 0.5945 (95% CI [0.5819, 0.6032]); n=750: 0.5852 (95% CI [0.5761, 0.5934]); n=979: 0.5507 (95% CI [0.5393, 0.5593]).
- **Random 500-subset diagnostic:** 20 random draws of 500 subjects without replacement from the same 979 people (one 10-fold design per draw, seeds SEED + 1000·k): family-batch-grouped median r = 0.5206 (mean 0.5204, SD 0.0350, range 0.4471–0.5889, 2.5–97.5 percentiles [0.4594, 0.5792]); subject-unique median r = 0.5231 (mean 0.5263, SD 0.0306, range 0.4714–0.5944). The prefix n=500 values are 0.5882 family / 0.5945 subject, while full n=979 is 0.5443 / 0.5507. Random 500 draws sit below full n=979 but far below the prefix n=500 value; at the same n=500 the prefix is +0.0676 above the random-draw median, which isolates composition.
- **Feature scaling with n:** Per-subject block z-scoring is row-wise and independent of n: applying it to the full 979 rows and to the first 500 or 750 rows gives max absolute difference 0.00e+00 in the z-scored features. Multiplying the raw WM and relational features by 1e6 before z-scoring changes the fold prediction by max 1.32e-05 with the same tuned alpha (1000 vs 1000); column standardisation is fitted inside outer-training only. Tuned alpha distributions: n500_family10: median 1000, range 1000–1000, 100.0% at 1000, 0.0% at 100000; n750_family10: median 1000, range 1000–1000, 100.0% at 1000, 0.0% at 100000; family10_n979: median 1000, range 1000–10000, 99.5% at 1000, 0.0% at 100000; subject_n979: median 1000, range 1000–1000, 100.0% at 1000, 0.0% at 100000; exp8_n979: median 1000, range 1000–1000, 100.0% at 1000, 0.0% at 100000. Feature units and the row-wise transform therefore do not create an n-dependent scaling artefact.
- **Cohort composition:** Prefix 500 vs full 979: target mean/SD 112.43/20.74 vs 114.22/20.07; age 28.84 vs 28.84; male fraction 0.460 vs 0.468; motion_wm 0.0888 vs 0.0877; motion_rel 0.0939 vs 0.0907; corr(target, age) -0.024 vs -0.045. Disjoint contiguous blocks: rows 0–500 (n=500): target SD 20.74, age 28.84, motion_wm 0.0888, motion_rel 0.0939; rows 500–750 (n=250): target SD 20.36, age 28.94, motion_wm 0.0871, motion_rel 0.0881; rows 750–979 (n=229): target SD 17.72, age 28.72, motion_wm 0.0861, motion_rel 0.0867; rows 0–750 (n=750): target SD 20.65, age 28.87, motion_wm 0.0882, motion_rel 0.0919. The last block (rows 750–979) has a lower target SD and a much lower stack r than the 500–750 block; the prefixed n=500 sample is not a random 500-subset of the 979.
- **Disjoint row-block check:** Same WM + relational ridge on disjoint contiguous row blocks: family10 rows 500–750 (n=250): 0.5035 [0.4864, 0.5189]; family10 rows 750–979 (n=229): 0.3251 [0.2688, 0.3651]; subject rows 500–750 (n=250): 0.5193 [0.4946, 0.5390]; subject rows 750–979 (n=229): 0.3143 [0.2873, 0.3490].
- **Gap verdict:** Conclusion: the n=500→n=979 drop is cohort composition, not feature scaling with n. Random 500-subsets of the same 979 people give median 0.5206, closer to the full-cohort number 0.5443 than to the nested prefix n=500 value 0.5882; at equal n=500 the prefix is +0.0676 above random draws. The prefix 500 is a non-representative small sample, the last block (rows 750–979) is weaker with lower target SD, and row-wise z-scoring/unit scaling are n-invariant. No subject was selected or removed by outcome; the nested prefix follows sorted cohort order.
- **All 7 HCP task families at both atlases:** Single-task models now cover wm, relational, social, motor, language, emotion and gambling, each fit with the identical pre-registered ridge design at Glasser-360 and Schaefer-200 on its complete-case n (984–996). Family-batch-grouped headline (subject-unique beside): WM 2BK-0BK glasser (n=996): family10 0.5336 vs subject-unique 0.5411; Language STORY-MATH glasser (n=988): family10 0.4597 vs subject-unique 0.4697; Relational REL-MATCH glasser (n=979): family10 0.4299 vs subject-unique 0.4311; Motor AVG-CUE glasser (n=990): family10 0.3786 vs subject-unique 0.3907; Social TOM-RANDOM glasser (n=987): family10 0.3716 vs subject-unique 0.3793; Emotion FACES-SHAPES glasser (n=984): family10 0.3192 vs subject-unique 0.3406; Gambling REWARD-PUNISH glasser (n=992): family10 0.2125 vs subject-unique 0.2257; WM 2BK-0BK schaefer (n=996): family10 0.5548 vs subject-unique 0.5605; Language STORY-MATH schaefer (n=988): family10 0.4873 vs subject-unique 0.4952; Relational REL-MATCH schaefer (n=979): family10 0.4608 vs subject-unique 0.4695; Motor AVG-CUE schaefer (n=990): family10 0.3829 vs subject-unique 0.3954; Social TOM-RANDOM schaefer (n=987): family10 0.3525 vs subject-unique 0.3655; Emotion FACES-SHAPES schaefer (n=984): family10 0.3279 vs subject-unique 0.3472; Gambling REWARD-PUNISH schaefer (n=992): family10 0.2161 vs subject-unique 0.2270. Family-grouped estimates are slightly lower than subject-unique estimates for most tasks; the task ordering is robust: WM is the strongest single task, language and relational are next, then motor/social/emotion/gambling.
- **Best single task:** Best single-task family-batch-grouped headline is WM 2BK-0BK at schaefer (n=996): r = 0.5548 (95% CI [0.5497, 0.5618]); subject-unique beside: 0.5605 (95% CI [0.5553, 0.5653]). R² = 0.3066, MAE = 13.55, high/low formula 60.73% and empirical 69.28%, within 10 points 44.1% and within 15 points 62.4%.
- **Relational atlas difference:** Relational REL-MATCH is higher on Schaefer-200 than Glasser-360: family10 0.4608 vs 0.4299 (subject-unique 0.4695 vs 0.4311). WM and relational both benefit from Schaefer-200, which is why the full-cohort Schaefer-200 task stacks are the strongest.
- **WM + relational stack at full n=979:** Glasser-360, family10 (headline): ridge_concat 0.5443 (95% CI [0.5334, 0.5508]); nnls 0.5545 (95% CI [0.5460, 0.5601]); nested_calibrated_blend 0.5527 (95% CI [0.5429, 0.5583]). Glasser-360, subject-unique (beside): ridge_concat 0.5507 (95% CI [0.5393, 0.5593]); nnls 0.5605 (95% CI [0.5527, 0.5673]); nested_calibrated_blend 0.5595 (95% CI [0.5500, 0.5668]). Schaefer-200, family10 (headline): ridge_concat 0.5781 (95% CI [0.5739, 0.5856]); nnls 0.5763 (95% CI [0.5726, 0.5798]); nested_calibrated_blend 0.5735 (95% CI [0.5700, 0.5778]). Schaefer-200, subject-unique (beside): ridge_concat 0.5878 (95% CI [0.5815, 0.5936]); nnls 0.5834 (95% CI [0.5783, 0.5879]); nested_calibrated_blend 0.5811 (95% CI [0.5761, 0.5858]).
- **Regularised stacking vs ridge concat (family10):** Paired split-design comparisons: wm_rel glasser: NNLS − concat Δr = +0.0107 (95% paired split-design interval [+0.0059, +0.0165], B better in 20/20 split designs; ΔR² = +0.0151, ΔMAE = -0.081); blend − concat Δr = +0.0085 (95% paired split-design interval [+0.0021, +0.0156], B better in 19/20 split designs; ΔR² = +0.0125, ΔMAE = -0.048); all_tasks glasser: NNLS − concat Δr = +0.0166 (95% paired split-design interval [+0.0020, +0.0291], B better in 20/20 split designs; ΔR² = +0.0210, ΔMAE = -0.258); blend − concat Δr = +0.0154 (95% paired split-design interval [-0.0008, +0.0265], B better in 19/20 split designs; ΔR² = +0.0189, ΔMAE = -0.251); wm_rel schaefer: NNLS − concat Δr = -0.0019 (95% paired split-design interval [-0.0060, +0.0003], B better in 2/20 split designs; ΔR² = -0.0025, ΔMAE = +0.055); blend − concat Δr = -0.0047 (95% paired split-design interval [-0.0095, -0.0015], B better in 0/20 split designs; ΔR² = -0.0058, ΔMAE = +0.077); all_tasks schaefer: NNLS − concat Δr = -0.0271 (95% paired split-design interval [-0.0336, -0.0183], B better in 0/20 split designs; ΔR² = -0.0333, ΔMAE = +0.240); blend − concat Δr = -0.0320 (95% paired split-design interval [-0.0396, -0.0234], B better in 0/20 split designs; ΔR² = -0.0390, ΔMAE = +0.274).
- **Regularised stacking vs ridge concat (subject):** Paired split-design comparisons: wm_rel glasser: NNLS − concat Δr = +0.0093 (95% paired split-design interval [+0.0038, +0.0147], B better in 20/20 split designs; ΔR² = +0.0133, ΔMAE = -0.056); blend − concat Δr = +0.0076 (95% paired split-design interval [+0.0020, +0.0133], B better in 20/20 split designs; ΔR² = +0.0114, ΔMAE = -0.043); all_tasks glasser: NNLS − concat Δr = +0.0079 (95% paired split-design interval [-0.0004, +0.0157], B better in 19/20 split designs; ΔR² = +0.0104, ΔMAE = -0.240); blend − concat Δr = +0.0073 (95% paired split-design interval [-0.0031, +0.0156], B better in 18/20 split designs; ΔR² = +0.0097, ΔMAE = -0.234); wm_rel schaefer: NNLS − concat Δr = -0.0041 (95% paired split-design interval [-0.0083, -0.0020], B better in 0/20 split designs; ΔR² = -0.0049, ΔMAE = +0.069); blend − concat Δr = -0.0063 (95% paired split-design interval [-0.0105, -0.0043], B better in 0/20 split designs; ΔR² = -0.0077, ΔMAE = +0.095); all_tasks schaefer: NNLS − concat Δr = -0.0319 (95% paired split-design interval [-0.0397, -0.0289], B better in 0/20 split designs; ΔR² = -0.0394, ΔMAE = +0.274); blend − concat Δr = -0.0369 (95% paired split-design interval [-0.0462, -0.0340], B better in 0/20 split designs; ΔR² = -0.0453, ΔMAE = +0.322).
- **Stack weights and calibration:** Mean fitted weights across outer folds/replicates: wm_rel glasser nnls: [wm 0.797, relational 0.429]; wm_rel glasser nested_calibrated_blend: [wm 0.718, relational 0.282], calibration slope 1.192; wm_rel schaefer nnls: [wm 0.825, relational 0.483]; wm_rel schaefer nested_calibrated_blend: [wm 0.705, relational 0.295], calibration slope 1.277; all_tasks glasser nnls: [wm 0.628, relational 0.223, social 0.003, motor 0.059, language 0.444, emotion 0.012, gambling 0.000]; all_tasks glasser nested_calibrated_blend: [wm 0.568, relational 0.104, social 0.000, motor 0.000, language 0.326, emotion 0.000, gambling 0.001], calibration slope 1.305; all_tasks schaefer nnls: [wm 0.628, relational 0.287, social 0.000, motor 0.000, language 0.527, emotion 0.000, gambling 0.000]; all_tasks schaefer nested_calibrated_blend: [wm 0.538, relational 0.111, social 0.001, motor 0.000, language 0.348, emotion 0.000, gambling 0.002], calibration slope 1.396.
- **All-7-task stack n=960 glasser:** Family10 (headline): ridge_concat 0.5659 (95% CI [0.5548, 0.5811]); nnls 0.5838 (95% CI [0.5790, 0.5873]); nested_calibrated_blend 0.5812 (95% CI [0.5762, 0.5851]). Subject-unique (beside): ridge_concat 0.5806 (95% CI [0.5663, 0.5912]); nnls 0.5882 (95% CI [0.5799, 0.5954]); nested_calibrated_blend 0.5870 (95% CI [0.5782, 0.5948]).
- **All-7-task stack n=960 schaefer:** Family10 (headline): ridge_concat 0.6391 (95% CI [0.6243, 0.6431]); nnls 0.6096 (95% CI [0.6045, 0.6144]); nested_calibrated_blend 0.6047 (95% CI [0.5990, 0.6095]). Subject-unique (beside): ridge_concat 0.6477 (95% CI [0.6414, 0.6540]); nnls 0.6150 (95% CI [0.6093, 0.6190]); nested_calibrated_blend 0.6086 (95% CI [0.6039, 0.6143]).
- **Leave-one-task-out check (all-7 stack, n=960):** Each task family is removed from the stack in turn, with the same outer folds and same 960 subjects; values are median r of the LOTO model and Δr = r(LOTO) − r(full stack). glasser family10 nested_calibrated_blend: range 0.5251–0.5816; largest drop when excluding wm (-0.0562 vs full); smallest/positive change excluding motor (+0.0004); glasser family10 nnls: range 0.5261–0.5842; largest drop when excluding wm (-0.0578 vs full); smallest/positive change excluding emotion (+0.0004); glasser family10 ridge_concat: range 0.5126–0.5764; largest drop when excluding wm (-0.0534 vs full); smallest/positive change excluding gambling (+0.0105); glasser subject nested_calibrated_blend: range 0.5297–0.5872; largest drop when excluding wm (-0.0572 vs full); smallest/positive change excluding motor (+0.0002); glasser subject nnls: range 0.5312–0.5900; largest drop when excluding wm (-0.0570 vs full); smallest/positive change excluding motor (+0.0018); glasser subject ridge_concat: range 0.5276–0.5895; largest drop when excluding wm (-0.0529 vs full); smallest/positive change excluding social (+0.0089); schaefer family10 nested_calibrated_blend: range 0.5586–0.6049; largest drop when excluding wm (-0.0462 vs full); smallest/positive change excluding motor (+0.0001); schaefer family10 nnls: range 0.5579–0.6096; largest drop when excluding wm (-0.0516 vs full); smallest/positive change excluding social (+0.0000); schaefer family10 ridge_concat: range 0.5806–0.6490; largest drop when excluding wm (-0.0586 vs full); smallest/positive change excluding social (+0.0098); schaefer subject nested_calibrated_blend: range 0.5645–0.6088; largest drop when excluding wm (-0.0440 vs full); smallest/positive change excluding motor (+0.0002); schaefer subject nnls: range 0.5644–0.6150; largest drop when excluding wm (-0.0506 vs full); smallest/positive change excluding social (+0.0000); schaefer subject ridge_concat: range 0.5934–0.6549; largest drop when excluding wm (-0.0543 vs full); smallest/positive change excluding gambling (+0.0072). On the best Schaefer-200 concatenated stack (family10), excluding WM drops r to 0.5806; excluding language drops it to 0.5895; excluding social or gambling changes it by +0.0098 and +0.0059 (no unique signal in that concat fit).
- **New best vs previous best:** New best family-batch-grouped headline: ridge on concatenated task blocks (wm, relational, social, motor, language, emotion, gambling), schaefer parcels (schaefer, n=960) median r = 0.6391 (95% CI [0.6243, 0.6431]); subject-unique beside: 0.6477 (95% CI [0.6414, 0.6540]). R² = 0.4070, MAE = 12.46, high/low formula 62.65% and empirical 72.50%, within 10 points 47.0% and within 15 points 64.7%. Previous best single model was Schaefer-200 WM activation at subject-unique r = 0.5605 (family10 0.5548). Same-subset comparison: stack − base WM Δr = +0.0843 (95% paired split-design interval [+0.0770, +0.0913], stack better in 20/20 split designs; ΔR² = +0.0991, ΔMAE = -0.968).

#### Confirmed vs left

- Confirmed on this HCP cohort: all 7 task families at both atlases, the full-n WM + relational stack at both atlases, NNLS and nested-calibrated stacking, the all-7-task stack on the 960 common-complete subjects with leave-one-task-out, and every headline number using family-batch-grouped folds with the subject-unique number beside it. All use the same pre-registered ridge design; base alpha tuning, stacker weights and calibrations use outer-training data only.
- Gap: nested prefix n=500 family10 stack r = 0.5882, while 20 random 500-subset draws from the same 979 people give median 0.5206; row-wise z-scoring and unit scaling are n-invariant, alpha is stable across n, and the disjoint row-block pattern plus composition show the drop is cohort composition/ordering, not feature scaling with n.
- New best: ridge on concatenated task blocks (wm, relational, social, motor, language, emotion, gambling), schaefer parcels with family10 median r = 0.6391 (95% CI [0.6243, 0.6431]), n=960; subject-unique beside is reported in the table. This is a split-design interval, not sampling uncertainty.
- Not confirmed / left: exact HCP leave-one-family-out with restricted Pedigree_ID (public family-disjoint batches are a proxy); external independent-cohort replication (all results are one HCP Young Adult cohort); sampling-uncertainty CIs; the all-task stack uses the 960 common-complete subjects, while single-task models use 979–996 complete cases, so those numbers are not paired across different n; missingness is file availability only; secondary NIH Toolbox composites and site harmonisation were not run. No subject IDs, raw data, matrices, or credentials are committed.

#### Caveats and honesty notes

- **No leakage:** feature scaling, confound residualisation, target residualisation, base alpha tuning, stacker weights and blend calibration use outer-training subjects only; family-batch-grouped outer folds exclude every subject in a held-out batch.
- **Exact leave-one-family-out not run:** HCP family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from open CSVs. Public MedARC-AI/Brainmarks family-disjoint batches (MIT; 20 batches built from restricted Pedigree_ID) are a proxy; exact family IDs were not verified here.
- **Split-design CI only:** 95% CIs are 2.5–97.5 percentiles across the 20 split designs on the same people, not sampling uncertainty; random-500 intervals are percentiles across 20 random subsets, not split-design CIs.
- **Common n=960:** all-7-task stacks and leave-one-task-out use the 960 subjects complete across all 7 tasks, not 996; single-task models use 984–996 complete cases. Numbers across different n are not paired comparisons; same-subset base rows are included.
- **Single cohort:** HCP Young Adults only; no external independent-cohort replication, site harmonisation or external 0.60 confirmation.
- **Stacking caveats:** NNLS has a free intercept and nonnegative weights; the nested-calibrated blend uses simplex weights plus linear slope/intercept fitted on inner OOF predictions. SLSQP is a numerical optimiser with bounds and weights/calibration may vary across folds. Exact family-family leakage remains untestable without the restricted pedigree file.
- **Gap diagnosis caveats:** nested prefixes overlap and are not random samples; random-500 draws are diagnostics, not a replacement for the full-cohort estimate; disjoint row blocks are diagnostic only. The n=500 prefix is high because of sorted-cohort composition, not feature scaling.
- **Not run / left:** exact restricted-family leave-one-family-out, external replication, sampling-uncertainty CIs, secondary NIH Toolbox composites, site harmonisation, Tian S2 atlas. No subject IDs, raw data, matrices or credentials are committed.

#### Artifacts

- Scripts: `experiments/exp10_hcp/exp10_common.py`, `extract_exp10.py`, `run_ridge_exp10.py`, `run_stack_exp10.py`, `gap_exp10.py`, `aggregate_exp10.py`, `exp10_report_common.py`, `site_update_exp10.py`, `notebook_update_exp10.py`.
- Results JSON: `experiments/results/exp10_results.json`, `exp10_gap_diagnostics.json` and `exp10_*.json`; references `exp8_results.json`, `exp9_results.json`.
- Site: `site/public/index.html` (Experiment 10 section, tables), JSON copies in `site/public/exp10_*.json`.

## Queue update after Experiment 10

- **Experiment 10 — Stack gap, multi-task stacks and all HCP task families (complete).** Best family-grouped result: ridge on concatenated task blocks (wm, relational, social, motor, language, emotion, gambling), schaefer parcels median r = 0.6391 (subject-unique beside 0.6477) on n=960; WM + relational full n=979 Schaefer-200 family10 0.5781; all-7-task common n=960 Schaefer-200 family10 0.6391.
- **Exact leave-one-family-out remains unavailable** because HCP family identifiers are restricted; public family-disjoint batches are a proxy, not exact family IDs.
- **Experiment 6 - Better graph features** remains queued on ABIDE. Next for HCP/task: external independent-cohort replication, exact restricted-family validation if access permits, other parcellations (Tian S2), secondary NIH Toolbox composites, and calibration/stacking checks in an external sample.

## Experiment 11 - Full-cohort HCP-YA rest FC: family-batch folds, elastic net, RBF kernel and covariate checks

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adults, n=1079 extracted resting-state matrices (all available runs averaged: 1,005 with 4 runs, 11 with 3, 57 with 2, 6 with 1). **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted), same as Experiments 7–9. **Features:** Glasser MMP1.0 360 cortical parcels, 64,620 Fisher-z edges. **Outer CV:** 20 random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold), seeds 20261231 + 1000×rep. **No subject rows, matrices or credentials are committed.**

**Question.** What does the pre-registered rest model give on all 1079 extracted HCP-YA resting-state matrices with family-batch-grouped folds, and what is the gap against the 996-subject rest result (0.4371)? Are elastic net or RBF kernel ridge better than ridge? How do brain volume (ICV) and head motion affect the rest model when added or removed?

**Protocol.** Subject-level edge z-scoring → inside each outer-training fold, residualise edges and target on an intercept plus covariates (training rows only) → standardise residual edges on training rows → fit the model on the residual target → add the linear covariate part back. All scaling, confound fits, feature screening and hyperparameter tuning use outer-training rows only. Inner tuning is subject-unique 4-fold CV. Primary ridge uses covariates age, sex and head motion (mean relative RMS), alpha grid 0.01–100,000, MSE objective.

**Sensitivity models (same folds, target and pre-processing):**
- **Elastic net:** top 2,000 edges by absolute correlation with the outer-training residual target; ElasticNetCV with l1_ratio 0.1/0.5/0.9 and a 10-point alpha grid from 0.005×alpha_max to 0.8×alpha_max, tuned by inner 4-fold subject-unique CV.
- **RBF kernel ridge:** Gaussian kernel on standardised residual edges; gamma 0.25/0.5/1/2 × (1/median squared distance) and alpha 0.01–100,000 tuned by inner 4-fold CV on outer-training rows only.
- **Covariate variants:** ridge without head motion (age, sex); ridge with brain volume added (age, sex, motion, FS_IntraCranial_Vol); ridge with head motion removed and brain volume added (age, sex, ICV).

**Family proxy.** MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit 02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; 20 family-disjoint batches built from HCP restricted Pedigree_ID). Family-batch summary: 20 batches, sizes 45–59 (median 54.0), 1079/1079 subjects mapped. Exact family IDs / Pedigree_ID and twin metadata are restricted; exact leave-one-family-out remains unavailable. Whole batches are held out per outer fold.

### Table 1 — Primary and sensitivity models (median over 20 family-batch-grouped split designs)

95% range is the 2.5–97.5 percentile across the 20 split designs (split-design spread, not a subject-sampling CI). High/low accuracy = 50% + arcsin(r)/π computed from each split's r.

| Model | Covariates | n | median r (95% split-design range) | R² | MAE | high/low accuracy |
|---|---|---:|---:|---:|---:|---:|
| Pre-registered ridge (primary) | age, sex, motion | 1079 | 0.4796 (0.4597 to 0.4868) | 0.2285 | 14.53 | 59.10% |
| Ridge, motion removed | age, sex | 1079 | 0.4667 (0.4426 to 0.4732) | 0.2148 | 14.66 | 58.90% |
| Ridge, brain volume added | age, sex, motion, ICV | 1079 | 0.4839 (0.4785 to 0.4901) | 0.2341 | 14.53 | 59.20% |
| Ridge, motion removed + brain volume | age, sex, ICV | 1079 | 0.4693 (0.4638 to 0.4755) | 0.2200 | 14.66 | 58.90% |
| Elastic net sensitivity | age, sex, motion | 1079 | 0.4616 (0.4524 to 0.4745) | 0.2090 | 14.76 | 58.75% |
| RBF kernel ridge sensitivity | age, sex, motion | 1079 | 0.4747 (0.4678 to 0.4826) | 0.2226 | 14.53 | 59.02% |

### Table 2 — Gap against the 996-subject rest result

| Result | n | median r (95% split-design range) | R² | MAE | high/low accuracy |
|---|---:|---:|---:|---:|---:|
| Exp 9 / Exp 8 rest reference (20 subject-unique splits) | 996 | 0.4371 (0.4251 to 0.4548) | 0.1908 | 14.80 | 58.25% |
| Exp 11 full rest primary (20 family-batch-grouped splits) | 1079 | 0.4796 (0.4597 to 0.4868) | 0.2285 | 14.53 | 59.10% |

Full n=1079 family-batch primary median r = 0.4796 vs Exp 9 n=996 subject-unique rest median r = 0.4371; gap = +0.0425 r. This gap is not paired: the sample and the outer-fold grouping both differ. The 996 result is valid for its protocol and cohort; the full result is not a direct replication of it.

### Table 3 — Paired comparisons across the 20 split designs

Positive Δr/ΔR² means the second named model is higher; negative ΔMAE means lower error. Paired by identical split design.

| Contrast (B − A) | paired designs | median Δr | 95% split-design interval Δr | B better | median ΔR² | median ΔMAE |
|---|---:|---:|---:|---:|---:|---:|
| RBF kernel ridge − pre-registered ridge | 20 | -0.0045 | -0.0103 to +0.0147 | 3/20 | -0.0058 | +0.006 |
| Elastic net − pre-registered ridge | 20 | -0.0168 | -0.0250 to -0.0009 | 0/20 | -0.0195 | +0.224 |
| Ridge without head motion − primary | 20 | -0.0139 | -0.0170 to -0.0116 | 0/20 | -0.0141 | +0.130 |
| Ridge + brain volume (ICV) − primary | 20 | +0.0038 | +0.0018 to +0.0248 | 20/20 | +0.0052 | +0.010 |
| Ridge without head motion + ICV − primary | 20 | -0.0109 | -0.0134 to +0.0109 | 2/20 | -0.0089 | +0.135 |
| Ridge + ICV (no motion) − ridge without motion | 20 | +0.0027 | +0.0006 to +0.0278 | 20/20 | +0.0046 | +0.000 |

**Plain reading.**
- **Primary full-cohort result:** median r = 0.4796 (95% split-design range 0.4597 to 0.4868), R² = 0.2285, MAE = 14.53, high/low accuracy 59.10%. Above the published 0.457 benchmark with the split-design range above 0.457 on this protocol; 0.50 owner target not met.
- **Gap vs 996:** Full n=1079 family-batch primary median r = 0.4796 vs Exp 9 n=996 subject-unique rest median r = 0.4371; gap = +0.0425 r. This gap is not paired: the sample and the outer-fold grouping both differ. The 996 result is valid for its protocol and cohort; the full result is not a direct replication of it.
- **Elastic net vs ridge: paired median Δr = -0.0168 (95% split-design interval -0.0250 to -0.0009); did not improve in 0/20 split designs; ΔR² = -0.0195, ΔMAE = +0.224.**
- **RBF kernel ridge vs ridge: paired median Δr = -0.0045 (95% split-design interval -0.0103 to +0.0147); did not improve in 3/20 split designs; ΔR² = -0.0058, ΔMAE = +0.006.**
- **Head motion removed: paired median Δr = -0.0139 (95% split-design interval -0.0170 to -0.0116); did not improve in 0/20 split designs; ΔR² = -0.0141, ΔMAE = +0.130.**
- **Brain volume added: paired median Δr = +0.0038 (95% split-design interval +0.0018 to +0.0248); improved in 20/20 split designs; ΔR² = +0.0052, ΔMAE = +0.010.**
- **Head motion removed + brain volume added: paired median Δr = -0.0109 (95% split-design interval -0.0134 to +0.0109); did not improve in 2/20 split designs; ΔR² = -0.0089, ΔMAE = +0.135.**

### What is confirmed and what is still unconfirmed

- **Confirmed on this protocol:** on all 1079 extracted resting-state matrices with 20 family-batch-grouped 10-fold split designs, the pre-registered ridge model has median r = 0.4796 (range 0.4597 to 0.4868), with R² = 0.2285, MAE = 14.53, high/low accuracy 59.10%. Elastic net, RBF kernel ridge, brain volume (ICV) and head motion variants are reported as sensitivity checks with their paired split-design deltas above; they do not replace the primary model.
- **Not confirmed:** exact leave-one-family-out and twin-pair validation (HCP Pedigree_ID restricted; public 20 family-disjoint batches are a proxy); a paired gap against the 996-subject rest result (that reference used subject-unique folds and a complete-case cohort of 996, while the full result adds 83 subjects and uses family-batch folds); subject-sampling confidence intervals (all ranges are split-design percentiles across 20 designs that share the same subjects and batches); other sparse penalties or screening sizes, other kernels/gamma grids, other NIH Toolbox composites, other parcellations, site harmonisation and independent-cohort replication.
- **Single cohort:** HCP Young Adults only; all available resting runs were averaged (1,005 of 1,079 have four runs; 69 have fewer). No subject IDs, raw data, matrices or credentials are in the repository.

#### Artifacts

- Scripts: `experiments/exp11_hcp_rest/prepare_exp11.py`, `run_exp11.py`, `aggregate_exp11.py`, `site_update_exp11.py`, `notebook_update_exp11.py`; extraction provenance `experiments/exp11_hcp_rest/extract_hcp.py`.
- Results JSON (aggregate only): `experiments/results/exp11_results.json`, `experiments/results/exp10_ridge_age_sex_motion.json`, and the other `exp11_*` model JSONs.
- Site: `site/public/index.html` (Experiment 11 section, tables and paired comparisons); JSON copies in `site/public/exp11_*.json`.
- Runtime data and matrices stay in `~/hcp_cache/exp10` outside the repository.

## Queue update after Experiment 11

- **Experiment 11 — Full-cohort HCP-YA rest FC with family-batch folds and model/covariate checks (complete).** n=1079, target CogTotalComp_AgeAdj, 20 family-batch-grouped 10-fold split designs; primary ridge median r = 0.4796 (0.4597 to 0.4868); gap vs 996 rest result 0.4371 = +0.0425 r (not paired); elastic net and RBF kernel ridge paired comparisons and brain-volume / head-motion covariate checks reported separately. Exact restricted-family validation, paired 996-vs-1,079 comparison on identical folds and independent-cohort replication remain unconfirmed.

## Experiment 11 - Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness

2027-01-01 · Complete · HCP Young Adult 1200 (n=960 all-7-task; n=954 all-task with diffusion) · Same pre-registered ridge model · Family-batch-grouped headline with subject-unique beside it

**Question.** Experiment 10 reached family-grouped r = 0.6391 with all seven task blocks at Schaefer-200, but 200 parcels also beat Glasser-360 (0.5659). Why do more Glasser parcels do worse, and can the design go further? Experiment 11 sweeps Schaefer resolutions 100/200/400/600/1000, matches Glasser feature count and alpha grid, adds structural MRI and diffusion connectivity at the best atlas alone/stacked with leave-one-block-out, and reports 20 random n=500 subject-subset medians beside full-cohort numbers.

### Data, design and guardrails

- **Same recipe:** ridge on concatenated per-subject block z-scored features; age, sex and seven task motions as covariates; alpha tuned by inner 4-fold subject-unique CV strictly inside each outer-training fold; fixed alpha grid 0.01–100000; 20 random family-batch-grouped 10-fold splits for the headline and 20 subject-unique 10-fold splits beside it; no leakage.
- **Resolution sweep:** one raw cope map per task per subject reduced onto Schaefer-100/200/400/600/1000; n=960 all-7-task complete; Schaefer-200 reuses the exact Experiment 9 matrix so Experiment 10 reproduces exactly. The public CBIG Schaefer-1000 7-network file has 998 populated labels (labels 533 and 903 are empty); all 998 populated parcels are used.
- **Glasser matched comparison:** same 200 random Glasser parcels across all seven task blocks (1,400 features; primary draw seed 20261231), same 20 family10 splits and same alpha grid; 9 extra parcel draws (seeds 20261231 + 50000·k) as sensitivity.
- **Non-task blocks (n=954):** structural thickness, surface area, T1w/T2w myelin and 17 FreeSurfer subcortical volumes at Schaefer-1000; diffusion connectivity from Rosen & Halgren (2021) individual raw streamline counts (Zenodo 4060485, CC BY 4.0), symmetrised, log1p, strict upper-triangle edges. No individual Schaefer-1000 connectome exists in the open release, so diffusion is native Glasser-360 (64,620 edges) while task/structural blocks are Schaefer-1000. All block models use the same 954 subjects and identical covariates.
- **n=500 robustness:** for every model, 20 random subsets of 500 subjects without replacement from its eligible cohort, each with one family10 and one subject-unique 10-fold design (seed SEED + 1000·k), same ridge recipe.
- **Metrics:** out-of-fold median r with 95% split-design CI, R², MAE, high/low accuracy by formula 50 + degrees(arcsin(r))/π and empirical train-fold median, within 10/15 points; paired split-design comparisons subtract the same split design.

### Headline result

- **New best:** Schaefer-1000 (998 populated parcels), all-7-task concat ridge, family10 r = **0.6444** (95% CI [0.6309, 0.6526]); subject-unique beside **0.6558** (95% CI [0.6414, 0.6686]), n=960, 6,986 features.
- **New best other metrics (family10):** R² = 0.4133, MAE = 12.40, high/low formula 62.77% and empirical 72.71%, within 10 points 48.3% and within 15 points 65.0%; splits r≥0.50 = 20/20. Improvement over Experiment 10 Schaefer-200: +0.0053 family10 and +0.0081 subject-unique.

### 1. Schaefer resolution sweep (all 7 task blocks, n=960)

| Model | Populated parcels | Features | family10 r | 95% CI | R² | MAE | hi/lo formula | hi/lo empirical | within 10 | within 15 | splits ≥0.5 | subject r | subject 95% CI | subject R² | subject MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Schaefer-100 | 100 | 700 | 0.6041 | [0.5940, 0.6119] | 0.3643 | 12.97 | 61.83% | 69.79% | 45.1% | 63.6% | 20/20 | 0.6139 | [0.6035, 0.6217] | 0.3765 | 12.88 |
| Schaefer-200 | 200 | 1,400 | 0.6391 | [0.6243, 0.6431] | 0.4070 | 12.46 | 62.65% | 72.50% | 47.0% | 64.7% | 20/20 | 0.6477 | [0.6414, 0.6540] | 0.4183 | 12.38 |
| Schaefer-400 | 400 | 2,800 | 0.6380 | [0.6255, 0.6438] | 0.4029 | 12.46 | 62.62% | 72.50% | 47.9% | 65.8% | 20/20 | 0.6504 | [0.6394, 0.6579] | 0.4193 | 12.32 |
| Schaefer-600 | 600 | 4,200 | 0.6311 | [0.6183, 0.6392] | 0.3932 | 12.56 | 62.45% | 72.60% | 47.7% | 65.6% | 20/20 | 0.6425 | [0.6300, 0.6538] | 0.4094 | 12.46 |
| Schaefer-1000 (998/1000 populated; 533, 903 empty) | 998 | 6,986 | 0.6444 | [0.6309, 0.6526] | 0.4133 | 12.40 | 62.77% | 72.71% | 48.3% | 65.0% | 20/20 | 0.6558 | [0.6414, 0.6686] | 0.4278 | 12.26 |

Paired split-design resolution comparisons (family10; subject in the JSON/site tables):
- **Schaefer-200 - Schaefer-100:** Δr = +0.0328 (95% paired split-design interval [+0.0296, +0.0380], B better in 20/20; ΔR² = +0.0402, ΔMAE = -0.477)
- **Schaefer-400 - Schaefer-200:** Δr = +0.0002 (95% paired split-design interval [-0.0039, +0.0031], B better in 11/20; ΔR² = -0.0025, ΔMAE = -0.019)
- **Schaefer-600 - Schaefer-400:** Δr = -0.0059 (95% paired split-design interval [-0.0108, -0.0026], B better in 0/20; ΔR² = -0.0086, ΔMAE = +0.116)
- **Schaefer-1000 - Schaefer-600:** Δr = +0.0134 (95% paired split-design interval [+0.0087, +0.0186], B better in 20/20; ΔR² = +0.0195, ΔMAE = -0.182)
- **Schaefer-1000 - Schaefer-200:** Δr = +0.0073 (95% paired split-design interval [+0.0014, +0.0122], B better in 20/20; ΔR² = +0.0081, ΔMAE = -0.090)

### 2. Schaefer vs Glasser — feature count, alpha grid or atlas?

| Model | Features | family10 r | 95% CI | R² | MAE | hi/lo formula | hi/lo empirical | within 10 | within 15 | splits ≥0.5 | subject r | subject 95% CI | subject R² | subject MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Glasser-360 | 2,520 | 0.5659 | [0.5548, 0.5811] | 0.3180 | 13.47 | 60.97% | 70.16% | 42.9% | 62.3% | 20/20 | 0.5806 | [0.5663, 0.5912] | 0.3362 | 13.34 |
| Glasser-360 matched 200 parcels (draw 0) | 1,400 | 0.5671 | [0.5542, 0.5756] | 0.3137 | 13.40 | 61.00% | 69.38% | 44.7% | 62.7% | 20/20 | 0.5735 | [0.5518, 0.5880] | 0.3226 | 13.33 |
| Schaefer-200 | 1,400 | 0.6391 | [0.6243, 0.6431] | 0.4070 | 12.46 | 62.65% | 72.50% | 47.0% | 64.7% | 20/20 | 0.6477 | [0.6414, 0.6540] | 0.4183 | 12.38 |
| Schaefer-1000 (best) | 6,986 | 0.6444 | [0.6309, 0.6526] | 0.4133 | 12.40 | 62.77% | 72.71% | 48.3% | 65.0% | 20/20 | 0.6558 | [0.6414, 0.6686] | 0.4278 | 12.26 |

- **Matched-sensitivity (9 extra parcel draws, family10):** median 0.5653, range 0.5333–0.5961; all 10 draws including primary median 0.5662 (range 0.5333–0.5961). Every draw stays far below Schaefer-200 (0.6391).

Paired split-design comparisons:
- **family10 Glasser matched200 - Glasser360:** Δr = -0.0009 (95% paired split-design interval [-0.0090, +0.0091], B better in 8/20; ΔR² = -0.0089, ΔMAE = -0.018)
- **family10 Schaefer-200 - Glasser matched200:** Δr = +0.0694 (95% paired split-design interval [+0.0641, +0.0790], B better in 20/20; ΔR² = +0.0905, ΔMAE = -0.907)
- **family10 Schaefer-1000 - Glasser matched200:** Δr = +0.0757 (95% paired split-design interval [+0.0708, +0.0874], B better in 20/20; ΔR² = +0.0975, ΔMAE = -1.001)
- **family10 Schaefer-200 - Glasser360:** Δr = +0.0694 (95% paired split-design interval [+0.0592, +0.0799], B better in 20/20; ΔR² = +0.0829, ΔMAE = -0.977)
- **family10 Schaefer-1000 - Glasser360:** Δr = +0.0771 (95% paired split-design interval [+0.0637, +0.0896], B better in 20/20; ΔR² = +0.0921, ΔMAE = -1.044)
- **family10 Schaefer-1000 - Schaefer-200:** Δr = +0.0073 (95% paired split-design interval [+0.0014, +0.0122], B better in 20/20; ΔR² = +0.0081, ΔMAE = -0.090)
- **subject Glasser matched200 - Glasser360:** Δr = -0.0071 (95% paired split-design interval [-0.0231, +0.0056], B better in 4/20; ΔR² = -0.0125, ΔMAE = +0.029)
- **subject Schaefer-200 - Glasser matched200:** Δr = +0.0758 (95% paired split-design interval [+0.0628, +0.0924], B better in 20/20; ΔR² = +0.0983, ΔMAE = -0.967)
- **subject Schaefer-1000 - Glasser matched200:** Δr = +0.0839 (95% paired split-design interval [+0.0673, +0.0970], B better in 20/20; ΔR² = +0.1093, ΔMAE = -1.122)
- **subject Schaefer-200 - Glasser360:** Δr = +0.0681 (95% paired split-design interval [+0.0576, +0.0761], B better in 20/20; ΔR² = +0.0836, ΔMAE = -0.958)
- **subject Schaefer-1000 - Glasser360:** Δr = +0.0767 (95% paired split-design interval [+0.0651, +0.0869], B better in 20/20; ΔR² = +0.0944, ΔMAE = -1.049)
- **subject Schaefer-1000 - Schaefer-200:** Δr = +0.0091 (95% paired split-design interval [-0.0021, +0.0172], B better in 17/20; ΔR² = +0.0109, ΔMAE = -0.111)

Fixed-alpha diagnostic (no inner tuning; same 20 family10 splits):

| Alpha | Glasser-360 | Glasser matched200 | Schaefer-200 | Schaefer-1000 | Schaefer-200 − Glasser-360 Δr [CI] | Schaefer-1000 − matched200 Δr [CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.4735 | 0.3896 | 0.4874 | 0.6336 | +0.0113 [-0.0025, +0.0298] (18/20) | +0.2423 [+0.2226, +0.2604] (20/20) |
| 0.1 | 0.4736 | 0.3898 | 0.4876 | 0.6336 | +0.0115 [-0.0023, +0.0300] (18/20) | +0.2421 [+0.2224, +0.2602] (20/20) |
| 1 | 0.4740 | 0.3918 | 0.4896 | 0.6336 | +0.0132 [-0.0006, +0.0316] (18/20) | +0.2400 [+0.2203, +0.2579] (20/20) |
| 10 | 0.4782 | 0.4091 | 0.5067 | 0.6337 | +0.0267 [+0.0133, +0.0442] (20/20) | +0.2228 [+0.2031, +0.2390] (20/20) |
| 100 | 0.5075 | 0.4836 | 0.5755 | 0.6353 | +0.0652 [+0.0567, +0.0818] (20/20) | +0.1500 [+0.1389, +0.1633] (20/20) |
| 1000 | 0.5778 | 0.5695 | 0.6391 | 0.6456 | +0.0586 [+0.0545, +0.0681] (20/20) | +0.0763 [+0.0709, +0.0851] (20/20) |
| 10000 | 0.5903 | 0.5667 | 0.6084 | 0.6486 | +0.0175 [+0.0152, +0.0204] (20/20) | +0.0805 [+0.0776, +0.0842] (20/20) |
| 100000 | 0.4616 | 0.4069 | 0.4339 | 0.5592 | -0.0282 [-0.0293, -0.0274] (0/20) | +0.1523 [+0.1508, +0.1549] (20/20) |

- **Tuned alpha distributions (family10 full runs):** Glasser-360: median 10000, mode 10000 (52.5% of folds); Glasser matched200: median 1000, mode 1000 (97.0% of folds); Schaefer-200: median 1000, mode 1000 (100.0% of folds); Schaefer-1000: median 1000, mode 1000 (98.5% of folds).
- **Conclusion:** Matching Glasser-360 to the Schaefer-200 feature count (200 parcels per task, 1400 features) and using the identical alpha grid does not close the gap. At the best fixed alpha, Glasser-360 reaches 0.5903 (alpha 10000) and Glasser matched200 reaches 0.5695 (alpha 1000), while Schaefer-200 reaches 0.6391 and Schaefer-1000 reaches 0.6486 (alpha 10000): large gaps of 0.0488-0.0791 remain even with no inner tuning. Per-fold alpha tuning adds about 0.024 to the Glasser-360 gap because its tuned folds mix alpha 1000 and 10000 and heterogeneous shrinkage lowers pooled OOF r (Glasser-360 tuned 0.5659 vs fixed-10000 0.5903); the same fixed-alpha ordering holds across the grid. Varying parcels within Glasser (360 vs 200) changes r little (matched200 0.5671 tuned). The largest part of the gap is therefore atlas/parcel geometry, with a smaller contribution from alpha-selection variance, not feature count. The unusually sharp 600 drop and 1000 recovery suggests parcel-boundary noise and atlas-specific parcel geometry matter; this remains an atlas/feature-quality explanation, not a proven anatomical mechanism.

### 3. Non-task blocks at the best atlas (Schaefer-1000 task/structural; diffusion Glasser-360 native; n=954)

All 19 models use the same 954 subjects with matched diffusion and identical covariates. Diffusion is native Glasser-360 (64,620 edges) because no individual Schaefer-1000 connectome exists in the public release; it contributes about 9× the standardized variance of the seven task blocks (6,986 features) in naive concatenated ridge. `lobo_diffusion` is the same block set as `task_plus_struct`.

**Family-batch-grouped headline (family10)**

| Model | Features | r | 95% CI | R² | MAE | hi/lo formula | hi/lo empirical | within 10 | within 15 | splits ≥0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All 7 task blocks (baseline, n=954) | 6,986 | 0.6434 | [0.6296, 0.6492] | 0.4116 | 12.40 | 62.75% | 72.38% | 48.0% | 65.0% | 20/20 |
| Cortical thickness alone | 998 | 0.3154 | [0.3046, 0.3225] | 0.0988 | 15.54 | 55.85% | 59.12% | 38.1% | 55.7% | 0/20 |
| Surface area alone | 998 | 0.3422 | [0.3332, 0.3495] | 0.1171 | 15.33 | 56.37% | 61.64% | 39.8% | 56.3% | 0/20 |
| T1w/T2w myelin alone | 998 | 0.2936 | [0.2807, 0.3016] | 0.0849 | 15.63 | 55.43% | 58.54% | 38.1% | 55.2% | 0/20 |
| Subcortical volumes alone (17) | 17 | 0.2737 | [0.2626, 0.2812] | 0.0730 | 15.73 | 55.06% | 58.07% | 37.2% | 55.1% | 0/20 |
| Structural MRI alone (4 blocks) | 3,011 | 0.3403 | [0.3311, 0.3516] | 0.1143 | 15.38 | 56.33% | 60.12% | 38.7% | 56.0% | 0/20 |
| Diffusion connectivity alone (Glasser-360 native) | 64,620 | 0.3237 | [0.3165, 0.3329] | 0.0870 | 15.58 | 56.01% | 58.54% | 39.0% | 54.1% | 0/20 |
| Task stack + thickness | 7,984 | 0.6268 | [0.6171, 0.6335] | 0.3902 | 12.63 | 62.36% | 71.80% | 47.1% | 64.3% | 20/20 |
| Task stack + area | 7,984 | 0.6378 | [0.6262, 0.6435] | 0.4044 | 12.46 | 62.61% | 72.48% | 48.6% | 65.1% | 20/20 |
| Task stack + myelin | 7,984 | 0.6353 | [0.6230, 0.6436] | 0.4016 | 12.49 | 62.55% | 71.75% | 47.7% | 65.5% | 20/20 |
| Task stack + subcortical | 7,003 | 0.6435 | [0.6298, 0.6490] | 0.4117 | 12.40 | 62.75% | 72.33% | 48.0% | 64.9% | 20/20 |
| Task stack + all structural | 9,997 | 0.6228 | [0.6140, 0.6290] | 0.3857 | 12.66 | 62.26% | 71.33% | 47.6% | 65.0% | 20/20 |
| Task stack + diffusion | 71,606 | 0.4835 | [0.4711, 0.4931] | 0.2235 | 14.42 | 59.20% | 64.15% | 39.9% | 57.8% | 0/20 |
| Task stack + all structural + diffusion (full) | 74,617 | 0.4882 | [0.4790, 0.4988] | 0.2262 | 14.42 | 59.30% | 64.10% | 40.1% | 58.2% | 0/20 |
| Full stack without thickness | 73,619 | 0.4881 | [0.4776, 0.4993] | 0.2261 | 14.42 | 59.30% | 64.20% | 40.0% | 58.2% | 1/20 |
| Full stack without area | 73,619 | 0.4868 | [0.4765, 0.4968] | 0.2257 | 14.41 | 59.27% | 64.20% | 40.2% | 58.2% | 0/20 |
| Full stack without myelin | 73,619 | 0.4874 | [0.4761, 0.4981] | 0.2241 | 14.43 | 59.28% | 64.31% | 39.9% | 58.3% | 0/20 |
| Full stack without subcortical | 74,600 | 0.4880 | [0.4788, 0.4986] | 0.2259 | 14.43 | 59.30% | 64.15% | 40.1% | 58.1% | 0/20 |
| Full stack without diffusion (= task + structural) | 9,997 | 0.6228 | [0.6140, 0.6290] | 0.3857 | 12.66 | 62.26% | 71.33% | 47.6% | 65.0% | 20/20 |

**Subject-unique beside**

| Model | Features | r | 95% CI | R² | MAE | hi/lo formula | hi/lo empirical | within 10 | within 15 | splits ≥0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All 7 task blocks (baseline, n=954) | 6,986 | 0.6529 | [0.6443, 0.6595] | 0.4249 | 12.28 | 62.98% | 73.11% | 48.4% | 66.1% | 20/20 |
| Cortical thickness alone | 998 | 0.3264 | [0.3191, 0.3401] | 0.1060 | 15.48 | 56.06% | 59.17% | 37.9% | 55.8% | 0/20 |
| Surface area alone | 998 | 0.3563 | [0.3398, 0.3692] | 0.1268 | 15.26 | 56.64% | 61.69% | 39.3% | 56.9% | 0/20 |
| T1w/T2w myelin alone | 998 | 0.3119 | [0.2968, 0.3241] | 0.0968 | 15.53 | 55.79% | 59.49% | 37.9% | 55.6% | 0/20 |
| Subcortical volumes alone (17) | 17 | 0.2778 | [0.2627, 0.2885] | 0.0755 | 15.73 | 55.13% | 57.97% | 37.1% | 55.3% | 0/20 |
| Structural MRI alone (4 blocks) | 3,011 | 0.3708 | [0.3612, 0.3864] | 0.1373 | 15.21 | 56.93% | 60.95% | 38.9% | 56.1% | 0/20 |
| Diffusion connectivity alone (Glasser-360 native) | 64,620 | 0.3588 | [0.3468, 0.3787] | 0.1192 | 15.33 | 56.69% | 60.27% | 39.8% | 54.7% | 0/20 |
| Task stack + thickness | 7,984 | 0.6403 | [0.6266, 0.6452] | 0.4073 | 12.44 | 62.67% | 72.17% | 47.4% | 65.4% | 20/20 |
| Task stack + area | 7,984 | 0.6489 | [0.6353, 0.6568] | 0.4185 | 12.31 | 62.88% | 72.33% | 48.9% | 65.6% | 20/20 |
| Task stack + myelin | 7,984 | 0.6511 | [0.6421, 0.6575] | 0.4221 | 12.29 | 62.93% | 72.27% | 48.3% | 66.2% | 20/20 |
| Task stack + subcortical | 7,003 | 0.6534 | [0.6448, 0.6600] | 0.4253 | 12.26 | 62.99% | 72.75% | 48.4% | 66.0% | 20/20 |
| Task stack + all structural | 9,997 | 0.6402 | [0.6298, 0.6473] | 0.4084 | 12.43 | 62.67% | 71.65% | 48.1% | 65.3% | 20/20 |
| Task stack + diffusion | 71,606 | 0.5094 | [0.4885, 0.5260] | 0.2513 | 14.13 | 59.75% | 65.62% | 41.0% | 58.9% | 18/20 |
| Task stack + all structural + diffusion (full) | 74,617 | 0.5173 | [0.5060, 0.5386] | 0.2589 | 14.08 | 59.92% | 65.72% | 41.5% | 59.6% | 20/20 |
| Full stack without thickness | 73,619 | 0.5155 | [0.5022, 0.5393] | 0.2576 | 14.09 | 59.88% | 65.72% | 41.3% | 59.4% | 19/20 |
| Full stack without area | 73,619 | 0.5099 | [0.4946, 0.5296] | 0.2522 | 14.12 | 59.76% | 65.46% | 41.2% | 59.2% | 18/20 |
| Full stack without myelin | 73,619 | 0.5140 | [0.4962, 0.5334] | 0.2551 | 14.11 | 59.84% | 65.57% | 41.4% | 59.3% | 18/20 |
| Full stack without subcortical | 74,600 | 0.5174 | [0.5027, 0.5384] | 0.2587 | 14.08 | 59.92% | 65.67% | 41.5% | 59.7% | 19/20 |
| Full stack without diffusion (= task + structural) | 9,997 | 0.6402 | [0.6298, 0.6473] | 0.4084 | 12.43 | 62.67% | 71.65% | 48.1% | 65.3% | 20/20 |

Paired comparisons vs task stack and leave-one-block-out:
- **family10 Task + thickness - task stack:** Δr = -0.0158 (95% paired split-design interval [-0.0221, -0.0111], B better in 0/20; ΔR² = -0.0209, ΔMAE = +0.224)
- **family10 Task + area - task stack:** Δr = -0.0050 (95% paired split-design interval [-0.0094, -0.0015], B better in 0/20; ΔR² = -0.0066, ΔMAE = +0.059)
- **family10 Task + myelin - task stack:** Δr = -0.0069 (95% paired split-design interval [-0.0107, -0.0045], B better in 0/20; ΔR² = -0.0079, ΔMAE = +0.078)
- **family10 Task + subcortical - task stack:** Δr = +0.0000 (95% paired split-design interval [-0.0003, +0.0004], B better in 12/20; ΔR² = -0.0000, ΔMAE = +0.001)
- **family10 Task + struct_all - task stack:** Δr = -0.0201 (95% paired split-design interval [-0.0267, -0.0135], B better in 0/20; ΔR² = -0.0247, ΔMAE = +0.272)
- **family10 Task + diffusion - task stack:** Δr = -0.1594 (95% paired split-design interval [-0.1703, -0.1495], B better in 0/20; ΔR² = -0.1869, ΔMAE = +2.027)
- **family10 Task + all_non_task - task stack:** Δr = -0.1539 (95% paired split-design interval [-0.1622, -0.1361], B better in 0/20; ΔR² = -0.1822, ΔMAE = +2.021)
- **family10 struct_all - task stack:** Δr = -0.3015 (95% paired split-design interval [-0.3135, -0.2895], B better in 0/20; ΔR² = -0.2962, ΔMAE = +2.977)
- **family10 diffusion - task stack:** Δr = -0.3180 (95% paired split-design interval [-0.3264, -0.3087], B better in 0/20; ΔR² = -0.3227, ΔMAE = +3.182)
- **family10 Without thickness - full stack:** Δr = +0.0003 (95% paired split-design interval [-0.0051, +0.0009], B better in 13/20; ΔR² = -0.0002, ΔMAE = -0.005)
- **family10 Without area - full stack:** Δr = -0.0018 (95% paired split-design interval [-0.0070, +0.0025], B better in 1/20; ΔR² = -0.0017, ΔMAE = +0.004)
- **family10 Without myelin - full stack:** Δr = -0.0009 (95% paired split-design interval [-0.0064, +0.0028], B better in 3/20; ΔR² = -0.0018, ΔMAE = +0.015)
- **family10 Without subcortical - full stack:** Δr = -0.0002 (95% paired split-design interval [-0.0003, -0.0001], B better in 0/20; ΔR² = -0.0003, ΔMAE = +0.001)
- **family10 Without diffusion - full stack:** Δr = +0.1320 (95% paired split-design interval [+0.1203, +0.1429], B better in 20/20; ΔR² = +0.1595, ΔMAE = -1.748)
- **subject Task + thickness - task stack:** Δr = -0.0134 (95% paired split-design interval [-0.0184, -0.0090], B better in 0/20; ΔR² = -0.0173, ΔMAE = +0.185)
- **subject Task + area - task stack:** Δr = -0.0043 (95% paired split-design interval [-0.0090, +0.0021], B better in 2/20; ΔR² = -0.0059, ΔMAE = +0.037)
- **subject Task + myelin - task stack:** Δr = -0.0024 (95% paired split-design interval [-0.0083, +0.0034], B better in 4/20; ΔR² = -0.0025, ΔMAE = +0.021)
- **subject Task + subcortical - task stack:** Δr = +0.0006 (95% paired split-design interval [-0.0002, +0.0012], B better in 18/20; ΔR² = +0.0008, ΔMAE = -0.012)
- **subject Task + struct_all - task stack:** Δr = -0.0132 (95% paired split-design interval [-0.0200, -0.0048], B better in 0/20; ΔR² = -0.0165, ΔMAE = +0.173)
- **subject Task + diffusion - task stack:** Δr = -0.1434 (95% paired split-design interval [-0.1630, -0.1284], B better in 0/20; ΔR² = -0.1683, ΔMAE = +1.852)
- **subject Task + all_non_task - task stack:** Δr = -0.1362 (95% paired split-design interval [-0.1474, -0.1155], B better in 0/20; ΔR² = -0.1650, ΔMAE = +1.803)
- **subject struct_all - task stack:** Δr = -0.2836 (95% paired split-design interval [-0.2937, -0.2633], B better in 0/20; ΔR² = -0.2879, ΔMAE = +2.935)
- **subject diffusion - task stack:** Δr = -0.2936 (95% paired split-design interval [-0.3083, -0.2743], B better in 0/20; ΔR² = -0.3040, ΔMAE = +3.031)
- **subject Without thickness - full stack:** Δr = +0.0002 (95% paired split-design interval [-0.0069, +0.0011], B better in 11/20; ΔR² = -0.0003, ΔMAE = -0.001)
- **subject Without area - full stack:** Δr = -0.0042 (95% paired split-design interval [-0.0203, -0.0015], B better in 0/20; ΔR² = -0.0039, ΔMAE = +0.033)
- **subject Without myelin - full stack:** Δr = -0.0018 (95% paired split-design interval [-0.0118, +0.0004], B better in 3/20; ΔR² = -0.0024, ΔMAE = +0.023)
- **subject Without subcortical - full stack:** Δr = -0.0002 (95% paired split-design interval [-0.0061, +0.0000], B better in 1/20; ΔR² = -0.0003, ΔMAE = +0.001)
- **subject Without diffusion - full stack:** Δr = +0.1226 (95% paired split-design interval [+0.0982, +0.1351], B better in 20/20; ΔR² = +0.1490, ΔMAE = -1.626)

- **Reading:** structural blocks are individually weak and structural-only is below the task stack; adding structural blocks to the task stack gives little or no gain (paired intervals show the uncertainty). Diffusion alone reaches about 0.32, but adding 64,620 diffusion edges to 6,986 task features lowers r to about 0.48–0.49 under the pre-registered equal-feature concatenated ridge — a dilution/regularisation cost of naive stacking, not evidence that diffusion has no signal. No block was dropped to improve the headline.

### 4. Robustness — 20 random n=500 subject subsets beside the full-cohort number

Each model has 20 random subsets of 500 subjects without replacement, each with one family10 and one subject-unique 10-fold design (seed SEED + 1000·k). The table shows full-cohort r and the median over subsets with its 2.5th–97.5th percentile interval, plus subset R², MAE, high/low accuracy and within-10/15 medians. The subset median is a robustness summary, not a replacement for the full-cohort estimate.

| Model | Group | n full | Full family10 r [95% CI] | n=500 median r [2.5–97.5] | r500 R² | r500 MAE | r500 hi/lo formula | r500 hi/lo empirical | r500 within 10 | r500 within 15 | Full subject r | n=500 subject median r [2.5–97.5] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Schaefer-100 | atlas | 960 | 0.6041 [0.5940, 0.6119] | 0.5663 [0.5181, 0.6178] | 0.3195 | 13.31 | 60.98% | 69.00% | 43.6% | 62.8% | 0.6139 | 0.5722 [0.5335, 0.6161] |
| Schaefer-200 | atlas | 960 | 0.6391 [0.6243, 0.6431] | 0.5852 [0.5492, 0.6417] | 0.3403 | 12.97 | 61.40% | 70.30% | 45.8% | 63.8% | 0.6477 | 0.5938 [0.5686, 0.6396] |
| Schaefer-400 | atlas | 960 | 0.6380 [0.6255, 0.6438] | 0.5869 [0.5504, 0.6367] | 0.3395 | 12.95 | 61.44% | 70.70% | 46.1% | 63.7% | 0.6504 | 0.5986 [0.5641, 0.6361] |
| Schaefer-600 | atlas | 960 | 0.6311 [0.6183, 0.6392] | 0.5902 [0.5533, 0.6381] | 0.3425 | 13.05 | 61.51% | 70.90% | 45.4% | 64.0% | 0.6425 | 0.5974 [0.5651, 0.6310] |
| Schaefer-1000 | atlas | 960 | 0.6444 [0.6309, 0.6526] | 0.6063 [0.5633, 0.6460] | 0.3649 | 12.93 | 61.88% | 70.90% | 46.6% | 63.6% | 0.6558 | 0.6092 [0.5716, 0.6438] |
| Glasser-360 | atlas | 960 | 0.5659 [0.5548, 0.5811] | 0.5381 [0.4725, 0.5828] | 0.2790 | 13.76 | 60.36% | 68.50% | 42.8% | 61.6% | 0.5806 | 0.5435 [0.5006, 0.5946] |
| Glasser-360 matched 200 parcels | atlas | 960 | 0.5671 [0.5542, 0.5756] | 0.5267 [0.4686, 0.5736] | 0.2675 | 13.83 | 60.12% | 68.10% | 43.4% | 60.8% | 0.5735 | 0.5370 [0.4874, 0.5849] |
| All 7 task blocks (baseline, n=954) | block | 954 | 0.6434 [0.6296, 0.6492] | 0.5973 [0.5549, 0.6368] | 0.3535 | 13.08 | 61.67% | 70.30% | 46.1% | 63.4% | 0.6529 | 0.6098 [0.5557, 0.6536] |
| Cortical thickness alone | block | 954 | 0.3154 [0.3046, 0.3225] | 0.2706 [0.2096, 0.3486] | 0.0683 | 15.64 | 55.00% | 57.40% | 38.0% | 55.4% | 0.3264 | 0.2822 [0.2029, 0.3549] |
| Surface area alone | block | 954 | 0.3422 [0.3332, 0.3495] | 0.2953 [0.2220, 0.3548] | 0.0635 | 15.57 | 55.47% | 59.20% | 38.8% | 55.4% | 0.3563 | 0.3115 [0.2134, 0.3849] |
| T1w/T2w myelin alone | block | 954 | 0.2936 [0.2807, 0.3016] | 0.2279 [0.1588, 0.3229] | 0.0228 | 15.91 | 54.19% | 57.40% | 37.1% | 53.8% | 0.3119 | 0.2546 [0.1870, 0.3459] |
| Subcortical volumes alone (17) | block | 954 | 0.2737 [0.2626, 0.2812] | 0.2407 [0.1856, 0.3126] | 0.0493 | 15.81 | 54.43% | 56.70% | 36.7% | 54.4% | 0.2778 | 0.2435 [0.1900, 0.3340] |
| Structural MRI alone (4 blocks) | block | 954 | 0.3403 [0.3311, 0.3516] | 0.2749 [0.2215, 0.3579] | 0.0447 | 15.75 | 55.08% | 58.50% | 38.0% | 54.4% | 0.3708 | 0.3091 [0.2643, 0.3985] |
| Diffusion connectivity alone (Glasser-360 native) | block | 954 | 0.3237 [0.3165, 0.3329] | 0.2748 [0.1985, 0.3479] | 0.0473 | 15.78 | 55.08% | 58.10% | 38.1% | 54.2% | 0.3588 | 0.3054 [0.2244, 0.3967] |
| Task stack + thickness | block | 954 | 0.6268 [0.6171, 0.6335] | 0.5869 [0.5478, 0.6360] | 0.3404 | 13.20 | 61.44% | 70.80% | 44.8% | 62.8% | 0.6403 | 0.5962 [0.5478, 0.6524] |
| Task stack + area | block | 954 | 0.6378 [0.6262, 0.6435] | 0.6000 [0.5578, 0.6339] | 0.3574 | 13.00 | 61.74% | 70.80% | 45.6% | 63.2% | 0.6489 | 0.6106 [0.5704, 0.6558] |
| Task stack + myelin | block | 954 | 0.6353 [0.6230, 0.6436] | 0.5903 [0.5476, 0.6295] | 0.3445 | 13.15 | 61.52% | 69.50% | 44.8% | 63.2% | 0.6511 | 0.6039 [0.5512, 0.6520] |
| Task stack + subcortical | block | 954 | 0.6435 [0.6298, 0.6490] | 0.5975 [0.5542, 0.6367] | 0.3540 | 13.09 | 61.68% | 69.70% | 45.8% | 63.2% | 0.6534 | 0.6106 [0.5561, 0.6544] |
| Task stack + all structural | block | 954 | 0.6228 [0.6140, 0.6290] | 0.5854 [0.5443, 0.6260] | 0.3407 | 13.15 | 61.40% | 69.00% | 45.1% | 62.5% | 0.6402 | 0.6001 [0.5577, 0.6530] |
| Task stack + diffusion | block | 954 | 0.4835 [0.4711, 0.4931] | 0.3950 [0.3578, 0.4902] | 0.1279 | 15.05 | 57.41% | 62.60% | 39.7% | 56.2% | 0.5094 | 0.4157 [0.3674, 0.5295] |
| Task stack + all structural + diffusion (full) | block | 954 | 0.4882 [0.4790, 0.4988] | 0.3940 [0.3574, 0.4927] | 0.1250 | 15.06 | 57.39% | 62.20% | 39.4% | 56.2% | 0.5173 | 0.4205 [0.3740, 0.5357] |

- Leave-one-block-out models have full-cohort numbers in section 3; the n=500 robustness table covers the headline resolution/Glasser models and the main block models.

### What remains unconfirmed

- **Exact anatomy of the atlas gap:** matching feature count and alpha grid rules out those two explanations, but this experiment does not prove which Schaefer parcel geometry or boundary property causes the advantage. The 600-parcel dip and 1000-parcel recovery are empirical and need independent replication.
- **Diffusion at Schaefer-1000:** no individual Schaefer-1000 diffusion connectome exists in the open HCP release; the diffusion block is native Glasser-360. A Schaefer-1000 connectome, block-weighted/regularised stacking (per-block alpha or NNLS), or network-level diffusion summary could change the diffusion result and remains untested.
- **Diffusion dilution:** the drop when adding 64,620 diffusion edges to 6,986 task features is a property of naive equal-feature concatenated ridge here; a block-weighted stack was not run in Experiment 11 and is not claimed.
- **Schaefer-1000 release quirk:** labels 533 and 903 are empty in the public 7-network dlabel, so the best model uses 998 populated parcels, not 1000. Whether other label sets or medial-wall rules change the result is unconfirmed.
- **External/generalisation:** all numbers are HCP Young Adult single-cohort out-of-fold estimates; n=500 subset medians are resampling diagnostics, not external replication. Family identifiers remain restricted, so exact leave-one-family-out is unavailable and public family-disjoint batches are used.
- **Multiple comparisons:** the resolution sweep and block models are exploratory families; paired intervals are split-design intervals, not multiplicity-adjusted confirmatory tests.

## Queue update after Experiment 11 (task/atlas sweep)

- **Experiment 11 — Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness (complete).** New best family-grouped all-7-task concat ridge at Schaefer-1000 (998 populated parcels): r = 0.6444 (95% CI [0.6309, 0.6526]; subject-unique 0.6558) on n=960; +0.0053 over Experiment 10 Schaefer-200 (0.6391). Resolution family10 curve: 100 0.6041, 200 0.6391, 400 0.6380, 600 0.6311, 1000 0.6444. Glasser gap: Glasser-360 0.5659, matched 200 parcels 0.5671, Schaefer-200 0.6391; same alpha grid and fixed-alpha curves leave a 0.049–0.079 gap at the best fixed alpha (Glasser-360 0.5903, matched200 0.5695, Schaefer-200 0.6391, Schaefer-1000 0.6486), so the main gap is atlas/parcel geometry rather than feature count or the grid; per-fold alpha tuning adds about 0.024 for Glasser-360. Blocks n=954: task baseline 0.6434, task + structural 0.6228, task + structural + diffusion 0.4882 (diffusion native Glasser-360 64,620 edges; naive concat dilution). 20× n=500 subset medians reported beside every full number. Schaefer-1000 has two empty labels (533, 903); 998 populated parcels used. Results on site and notebook.
- **Unconfirmed:** exact anatomical cause of the atlas gap; diffusion connectivity at Schaefer-1000 (no individual open connectome); block-weighted stacking/diffusion feature engineering; independent-cohort replication; exact leave-one-family-out (restricted family IDs).
- **Experiment 6 - Better graph features** remains queued on ABIDE. Next for HCP/task: block-weighted or regularised diffusion stacks, other parcellations (e.g. Tian S2), external replication, secondary NIH Toolbox composites.

## Experiment 12 - Does resting-state FC add anything on top of the all-7-task Schaefer-200 task stack?

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adults, n=960 (all 7 task families complete, all four extracted rest runs, finite CogTotalComp_AgeAdj). **Target:** CogTotalComp_AgeAdj. **Features:** 7 task activation blocks at Schaefer-200 (1,400 features) + 19,900 resting-state Schaefer-200 upper-triangle edges + one structural block (617 features: thickness, surface area, myelin, 17 subcortical volumes). **Outer CV:** 20 random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold), seeds 20261231 + 1000×rep. **No subject rows, matrices or credentials are committed.**

**Question.** Experiment 10's all-7-task Schaefer-200 concatenated task stack reached family-batch-grouped median r = 0.6391 on 960 HCP subjects. Does resting-state FC add anything on top of that stack? Test three forms — (a) plain feature concat, (b) per-block ridge scores blended, (c) NNLS stack of the task score and rest score — plus a rest-only reverse check on the same rows and one structural block on the winning combination, with paired deltas against the task-only reference.

**Cohort selection and reference.** The 1,079-subject rest cohort contains 990 subjects complete on all 7 tasks; 960 of them have all four extracted resting runs. Those 960 match Exp 10's 960-row reference cohort (target mean 114.2097, SD 20.1132; age mean 28.80; male fraction 0.471) and reproduce the Experiment 10 task-only reference on the same rows.

Exp 10 published all-7-task Schaefer-200 family-batch reference (n=960): median r = 0.6391; Exp 12 task-only reference on the same 960 rows: median r = 0.6391 (95% split-design range 0.6243 to 0.6431); Δr vs Exp 10 = +0.000000. The 1,079-subject rest cohort has 990 subjects complete on all 7 task families; 960 of them also have all four extracted resting-state runs. Those 960 match the Exp 10 reference cohort (target mean/SD, age mean and male fraction match to the reported precision) and the task-only reference is recomputed on those exact 960 rows with the Experiment 10 protocol. Exp 10's subject list is not stored (aggregate only); the match is verified by reproducing the reference metrics.

**Protocol.** Each feature block is z-scored within subject (row-wise) before modelling; the four structural measurement blocks are z-scored separately. Inside each outer-training fold, features and target are residualised on covariates (age, sex, 7 task motion summaries) with an intercept (training rows only), residual features are standardised on training rows, ridge is fitted on the residual target with alpha chosen by inner 4-fold subject-unique CV (MSE, alphas 0.01–100,000), and the linear covariate part is added back. No outer-test subject enters scaling, residualisation, alpha tuning, stack weights or calibration.

**Rest data and caveat.** Rest edges come from the public LLNL/UCSD Derived Products from HCP-YA fMRI release (Schaefer parcellation 200, non-GSR), first 200 cortical rows/cols of the 214×214 release matrices. Per-run Pearson r was clipped to ±0.9999, Fisher-z transformed, averaged over available runs and reduced to the upper triangle (19,900 edges) — the same post-correlation edge treatment as Experiment 11. Run counts in the release: 4 run(s): 957, 3 run(s): 3. Spot-check on 2 subjects against exact S3 MSMAll hp2000_clean extraction: edge Pearson r = 0.9572; mean |edge difference| = 0.0970; mean Fisher-z 0.2322 in the public release vs 0.1678 exact. The release's extra bandpass changes edge magnitudes, so this rest block is not identical to an Experiment 11-style raw extraction. The release adds a 0.009–0.08 Hz bandpass filter that Experiment 11 did not use; this is a preprocessing difference, not just an edge-treatment difference.

**Structural block.** Exp 8 structural recipe remapped from Glasser-360 to Schaefer-200 parcels: cortical thickness (200), midthickness surface area (200), T1w/T2w myelin (200), 17 FreeSurfer aseg subcortical volumes.

**Three forms and reverse check:**
- **Form (a) plain feature concat:** ridge on summed residualised block Grams of the 7 task blocks + 19,900 rest edges (one shared alpha, inner 4-fold CV).
- **Form (b) per-block ridge scores blended:** base ridge score for each of the 7 task blocks and for rest alone; nonnegative simplex blend weights plus linear slope/intercept calibration fitted on inner out-of-fold scores inside each outer-training fold.
- **Form (c) NNLS stack:** nonnegative least-squares blend of the task-stack ridge score and the rest-only ridge score, with a free intercept, fitted on inner out-of-fold scores inside each outer-training fold.
- **Rest-only reverse check:** ridge on rest edges alone with the same 960 rows, same covariates (age, sex, 7 task motion summaries), same edge treatment and same 20 split designs.
- **Structural add-on:** the winning rest+task form gets the structural block using the same nested protocol.

### Table 1 — Task-only reference, rest forms, reverse check and structural add-on (medians over 20 family-batch-grouped split designs)

95% range is the 2.5–97.5 percentile across the 20 split designs (split-design spread, not a subject-sampling CI). Formula high/low accuracy = 50% + arcsin(r)/π computed from each split's r; empirical high/low uses the fold-training median threshold.

| Model | Features | median r (95% split-design range) | R² | MAE | high/low formula | high/low empirical |
|---|---:|---:|---:|---:|---:|---:|
| All-7-task stack (reference, Schaefer-200 ridge concat) | 1,400 | 0.6391 (0.6243 to 0.6431) | 0.4070 | 12.46 | 62.65% | 72.50% |
| Rest-only on same 960 rows (reverse check) | 19,900 | 0.4898 (0.4853 to 0.5001) | 0.2317 | 14.18 | 59.34% | 67.55% |
| Form (a) plain feature concat: task stack + rest edges | 21,300 | 0.5938 (0.5882 to 0.6030) | 0.3525 | 13.11 | 61.59% | 70.52% |
| Form (b) per-block ridge scores blended | 21,300 | 0.6141 (0.6074 to 0.6198) | 0.3764 | 12.74 | 62.06% | 71.41% |
| Form (c) NNLS stack: task score + rest score | 21,300 | 0.6577 (0.6480 to 0.6635) | 0.4322 | 12.20 | 63.09% | 72.50% |
| Winning rest+task form + structural block | 21,917 | 0.6577 (0.6480 to 0.6632) | 0.4322 | 12.20 | 63.09% | 72.45% |

### Table 2 — Paired comparisons across the 20 split designs

Positive Δr/ΔR²/Δ high-low means the second named model is higher/better; negative ΔMAE means lower error. Paired by identical split design.

| Contrast (B − A) | paired designs | median Δr | 95% split-design interval Δr | B better | median ΔR² (95% range) | median ΔMAE (95% range) | Δ high/low formula (95% range) | Δ high/low empirical (95% range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Form (a) concat − task-only reference | 20 | -0.0416 | -0.0505 to -0.0316 | 0/20 | -0.0502 (-0.0614 to -0.0375) | +0.600 (+0.466 to +0.737) | -0.97 (-1.17 to -0.73) | -1.77 (-2.93 to -0.67) |
| Form (b) per-block blend − task-only reference | 20 | -0.0223 | -0.0303 to -0.0119 | 0/20 | -0.0276 (-0.0376 to -0.0128) | +0.233 (+0.110 to +0.351) | -0.52 (-0.71 to -0.28) | -0.94 (-2.50 to +0.42) |
| Form (c) NNLS stack − task-only reference | 20 | +0.0199 | +0.0163 to +0.0240 | 20/20 | +0.0270 (+0.0218 to +0.0323) | -0.270 (-0.328 to -0.215) | +0.48 (+0.39 to +0.57) | +0.10 (-0.73 to +1.46) |
| Rest-only − task-only reference (reverse check) | 20 | -0.1456 | -0.1524 to -0.1344 | 0/20 | -0.1706 (-0.1794 to -0.1553) | +1.707 (+1.553 to +1.830) | -3.22 (-3.38 to -2.97) | -4.69 (-6.26 to -3.74) |
| Winning form + structural − task-only reference | 20 | +0.0198 | +0.0161 to +0.0240 | 20/20 | +0.0269 (+0.0214 to +0.0323) | -0.269 (-0.328 to -0.207) | +0.48 (+0.39 to +0.57) | +0.10 (-0.78 to +1.51) |
| Winning form + structural − winning form | 20 | +0.0000 | -0.0006 to +0.0000 | 0/20 | +0.0000 (-0.0008 to +0.0000) | +0.000 (+0.000 to +0.009) | +0.00 (-0.01 to +0.00) | +0.00 (-0.21 to +0.10) |

### Table 3 — Blend and NNLS weights (mean over 200 outer folds)

- **Form (b) per-block ridge scores blended mean weights:** wm 0.450, relational 0.047, social 0.003, motor 0.002, language 0.222, emotion 0.003, gambling 0.006, rest 0.267.
- **Form (b) per-block ridge scores blended calibration (mean slope/intercept):** 1.418 / -47.750.
- **Form (c) NNLS stack: task score + rest score mean weights:** task_stack 0.795, rest 0.360.
- **Form (c) NNLS stack: task score + rest score mean intercept:** -17.639.
- **Winning rest+task form + structural block mean weights:** task_stack 0.794, rest 0.359, structural 0.002.
- **Winning rest+task form + structural block mean intercept:** -17.765.

### Plain reading

- **Rest on top of the task stack:** Rest does not uniformly help or hurt; the result depends on how it is combined with the task stack. Form (a) concat -0.0416 r (95% interval -0.0505 to -0.0316, better in 0/20 designs); Form (b) per-block calibrated blend -0.0223 r (95% interval -0.0303 to -0.0119, better in 0/20 designs); Form (c) NNLS stack +0.0199 r (95% interval +0.0163 to +0.0240, better in 20/20 designs). All three paired intervals exclude zero. Winner form: `nnls_task_rest` (median r = 0.6577).
- **Form (a) concat vs task-only:** paired median Δr = -0.0416 (95% split-design interval -0.0505 to -0.0316); lower in 0/20 split designs; interval excludes zero; ΔR² = -0.0502, ΔMAE = +0.600, Δ high/low formula = -0.97 points, Δ high/low empirical = -1.77 points.
- **Form (b) per-block blend vs task-only:** paired median Δr = -0.0223 (95% split-design interval -0.0303 to -0.0119); lower in 0/20 split designs; interval excludes zero; ΔR² = -0.0276, ΔMAE = +0.233, Δ high/low formula = -0.52 points, Δ high/low empirical = -0.94 points.
- **Form (c) NNLS task+rest vs task-only:** paired median Δr = +0.0199 (95% split-design interval +0.0163 to +0.0240); higher in 20/20 split designs; interval excludes zero; ΔR² = +0.0270, ΔMAE = -0.270, Δ high/low formula = +0.48 points, Δ high/low empirical = +0.10 points.
- **Rest-only reverse check:** median r = 0.4898 vs task-only 0.6391; **Rest-only vs task-only:** paired median Δr = -0.1456 (95% split-design interval -0.1524 to -0.1344); lower in 0/20 split designs; interval excludes zero; ΔR² = -0.1706, ΔMAE = +1.707, Δ high/low formula = -3.22 points, Δ high/low empirical = -4.69 points.
- **Structural add-on to winning form:** winner+structural median r = 0.6577; **Winning form + structural vs winning form:** paired median Δr = +0.0000 (95% split-design interval -0.0006 to +0.0000); lower in 0/20 split designs; interval includes zero; ΔR² = +0.0000, ΔMAE = +0.000, Δ high/low formula = +0.00 points, Δ high/low empirical = +0.00 points. **Winning form + structural vs task-only:** paired median Δr = +0.0198 (95% split-design interval +0.0161 to +0.0240); higher in 20/20 split designs; interval excludes zero; ΔR² = +0.0269, ΔMAE = -0.269, Δ high/low formula = +0.48 points, Δ high/low empirical = +0.10 points.
- **Interval check:** any rest form interval excluding zero = True; per form {'concat': True, 'blend': True, 'nnls': True}. Structural add-on interval excluding zero = False.
- **No record claim:** one HCP-YA cohort only, no external replication; results are not a record.

### What is confirmed and what is still unconfirmed

- Row set: 960 of the 990 all-7-task-complete subjects in the 1,079-subject rest cohort have all four extracted resting runs; the other 30 have 1-3 runs and were excluded to match Exp 10's 960-row reference. Exp 10's subject list is not stored (aggregate only); the match is supported by identical target mean/SD, age mean, male fraction and task-only reproduction.
- Rest FC source is the public LLNL/UCSD HCP-YA Schaefer-200 connectome release (non-GSR), which adds a 0.009-0.08 Hz bandpass filter; Experiment 11 used HCP MSMAll ICA-FIX hp2000_clean without that extra bandpass. Same post-correlation edge treatment (clip +/-0.9999, Fisher-z, average over runs, upper triangle) was applied, but upstream preprocessing differs. Spot-check versus exact S3 extraction is recorded in meta.rest_source.spot_check_vs_exact_s3_pipeline.
- The public rest release supplies all four rest runs for 957 of the 960 subjects and three runs for 3 subjects; all available runs were averaged in Fisher-z (the three subjects were kept to preserve the Exp 10 960-row cohort).
- One HCP Young Adult cohort only; no external replication. No record claim is made.
- Exact leave-one-family-out / twin-pair validation: HCP Pedigree_ID is restricted; the public 20 family-disjoint batches are a proxy.
- The 20 split designs share the same subjects and the same 20 family batches; the 95% ranges measure split-design spread, not sampling uncertainty across people.
- Structural block is the Experiment 8 structural recipe remapped to Schaefer-200 parcels, not the original Glasser-360 structural block; only one structural recipe was tested.
- Rest-only reverse check uses the task-stack covariate set (age, sex, 7 task motion summaries), so it isolates feature-block differences under identical covariates; it is not the Experiment 11 rest model (which used rest motion).
- All rest block edges were z-scored per subject like the task blocks, and only ridge-based models were tested; elastic net, kernel ridge, nonlinear models and diffusion blocks were not tested here.

#### Artifacts

- Scripts: `experiments/exp12_hcp_rest_stack/exp12_common.py`, `extract_exp12.py`, `run_exp12.py`, `aggregate_exp12.py`, `site_update_exp12.py`, `notebook_update_exp12.py`.
- Results JSON (aggregate only): `experiments/results/exp12_results.json`.
- Site: `site/public/index.html` (Experiment 12 section, tables and paired comparisons); JSON copy in `site/public/exp12_results.json`.
- Runtime data and matrices stay in `~/hcp_cache/exp12` outside the repository.

## Queue update after Experiment 12

- **Experiment 12 — Rest FC on top of the all-7-task Schaefer-200 task stack (complete).** n=960, target CogTotalComp_AgeAdj, 20 family-batch-grouped 10-fold split designs. Task-only reference median r = 0.6391; winning rest form (nnls_task_rest) median r = 0.6577; rest forms vs task-only paired Δr: concat -0.0416, blend -0.0223, NNLS +0.0199; rest-only reverse check median r = 0.4898; structural add-on Δr vs winner = +0.0000 (95% interval -0.0006 to +0.0000). Single cohort only; rest preprocessing caveat noted; no record claim.

<!-- EXP12BS_NOTE_START -->

## Experiment 12 - Block-weighted stacking and task activation forms at Schaefer-1000

**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted). **Cohorts:** Q1 n=954 all-7-task subjects with a matched diffusion connectome and rest FC; Q2 n=960 all-7-task subjects at Schaefer-1000. **Headline CV:** 20 family-batch-grouped 10-fold split designs (seeds 20261231+1000·rep); inner tuning is 4-fold subject-unique CV inside each outer-training fold.

**Question 1.** Does diffusion or structural data add anything when it is not diluted? Experiment 11 plain concatenation on n=954 gave task baseline 0.6434, task+diffusion 0.4835 and task+all non-task 0.4882. Test per-block ridge scores (task, structural, diffusion, rest) with stack weights learned on inner folds only, block-specific ridge shrinkage alphas, plain concat and NNLS.

**Question 1 protocol.** Task block: 7 task activation blocks at Schaefer-1000 (6,986 features; 998 populated parcels). Structural block: thickness, area, myelin and 17 subcortical volumes (3,011 features). Diffusion and rest blocks: native Glasser-360 connectivity (64,620 edges each; no open individual Schaefer-1000 connectome). All 954 subjects have rest. Each block is row-z-scored within subject; inside outer-training folds features are residualised on covariates (age, sex, seven task motions) and column-standardised. Plain concat fits one ridge with one shared alpha. Block-specific alpha shrinkage gives each block its own ridge alpha, chosen jointly on inner folds (grid 0.01–100,000). Block-weighted linear and NNLS stacks fit per-block ridge scores (base alpha tuned inner); stack weights and intercept are fitted on inner-OOF block scores inside each outer-training fold only; NNLS weights are nonnegative. Outer-test subjects never enter scaling, covariate fits, alpha tuning or stack weights.

**Question 2.** At Schaefer-1000, is raw contrast activation the best form? Paired check against per-task standardised features, principal-component compression of each task block, and feature/edge-level elastic-net shrinkage, on the same n=960 cohort and the same 20 family-batch-grouped split designs as the 0.6444 baseline.

**Question 2 protocol.** Raw contrast means (current recipe): raw cope parcel means, per-subject per-task row z-score, outer-fold covariate residualisation, training-fold column standardisation, ridge (reproduces the .6444 baseline on these folds). Raw no-row-z removes the subject row z-score. Per-task standardised features z-score each task-parcel column across outer-training subjects before covariate residualisation. Per-task PCA fits SVD per task inside each outer-training fold; first K PCs per task (K=10/25/50/100/200) are scaled to unit training variance and concatenated across the 7 tasks; ridge alpha is tuned inner, and a tuned model chooses K jointly with alpha on inner folds. Edge-level shrinkage is feature-level elastic-net shrinkage on the 7 task activation blocks: top 2,000 features by outer-training |corr|, ElasticNetCV l1_ratio 0.1/0.5/0.9, 10 alpha values 0.005–0.8×alpha_max, inner 4-fold subject-unique CV (same recipe as the Experiment 11 rest elastic net). The task features are parcel activation contrast means, not connectivity edges.

### 1. Block-weighted stacking and block-specific shrinkage (n=954)

Deltas are paired against the n=954 task baseline over 20 family-batch-grouped split designs; 95% ranges are 2.5–97.5 percentiles across those 20 designs. ΔR² and ΔMAE are model minus baseline (negative ΔMAE = lower error, better).

| Model | Features | r | 95% CI | R² | MAE | Δr | Δr 95% range | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Task baseline (n=954) | 6,986 | 0.6434 | [0.6296, 0.6492] | 0.4116 | 12.40 | — | — | — | — | — |
| Plain concat: task + structural | 9,997 | 0.6228 | [0.6140, 0.6290] | 0.3857 | 12.66 | -0.0201 | [-0.0267, -0.0135] | 0/20 | -0.0247 | +0.272 |
| Plain concat: task + diffusion | 71,606 | 0.4835 | [0.4711, 0.4931] | 0.2235 | 14.42 | -0.1594 | [-0.1703, -0.1495] | 0/20 | -0.1869 | +2.027 |
| Plain concat: task + structural + diffusion | 74,617 | 0.4882 | [0.4790, 0.4988] | 0.2262 | 14.42 | -0.1539 | [-0.1622, -0.1361] | 0/20 | -0.1822 | +2.021 |
| Plain concat: task + rest | 71,606 | 0.5645 | [0.5549, 0.5765] | 0.3108 | 13.45 | -0.0767 | [-0.0891, -0.0665] | 0/20 | -0.0974 | +1.058 |
| Plain concat: task + structural + diffusion + rest | 139,237 | 0.4942 | [0.4841, 0.5055] | 0.2353 | 14.18 | -0.1484 | [-0.1591, -0.1340] | 0/20 | -0.1758 | +1.772 |
| Block-specific alpha: task + diffusion | 71,606 | 0.6026 | [0.5949, 0.6106] | 0.3426 | 13.21 | -0.0396 | [-0.0463, -0.0325] | 0/20 | -0.0658 | +0.812 |
| Block-specific alpha: task + structural | 9,997 | 0.6438 | [0.6293, 0.6502] | 0.4102 | 12.41 | +0.0012 | [-0.0028, +0.0021] | 16/20 | -0.0001 | -0.005 |
| Block-specific alpha: task + rest | 71,606 | 0.6350 | [0.6240, 0.6391] | 0.3881 | 12.65 | -0.0086 | [-0.0173, -0.0022] | 0/20 | -0.0224 | +0.263 |
| Block-specific alpha: task + structural + diffusion | 74,617 | 0.5977 | [0.5896, 0.6054] | 0.3339 | 13.34 | -0.0442 | [-0.0530, -0.0366] | 0/20 | -0.0766 | +0.923 |
| Block-specific alpha: task + structural + diffusion + rest | 139,237 | 0.5930 | [0.5855, 0.5994] | 0.2448 | 14.05 | -0.0507 | [-0.0586, -0.0420] | 0/20 | -0.1653 | +1.602 |
| Linear stack: task + structural + diffusion | 74,617 | 0.6423 | [0.6301, 0.6485] | 0.4116 | 12.41 | -0.0009 | [-0.0029, +0.0016] | 6/20 | +0.0005 | +0.021 |
| Linear stack: task + structural + diffusion + rest | 139,237 | 0.6475 | [0.6364, 0.6535] | 0.4184 | 12.30 | +0.0048 | [+0.0020, +0.0081] | 20/20 | +0.0075 | -0.093 |
| NNLS stack: task + structural + diffusion | 74,617 | 0.6429 | [0.6308, 0.6488] | 0.4122 | 12.41 | -0.0003 | [-0.0023, +0.0019] | 7/20 | +0.0012 | +0.021 |
| NNLS stack: task + structural + diffusion + rest | 139,237 | 0.6478 | [0.6356, 0.6530] | 0.4188 | 12.32 | +0.0042 | [+0.0020, +0.0068] | 20/20 | +0.0068 | -0.074 |

**Q1 tuning summaries.** Plain concat: task + structural: shared α median 1000. Plain concat: task + diffusion: shared α median 10000. Plain concat: task + structural + diffusion: shared α median 10000. Plain concat: task + rest: shared α median 10000. Plain concat: task + structural + diffusion + rest: shared α median 10000. Block-specific alpha: task + diffusion: block α median task 10000, diffusion 100000. Block-specific alpha: task + structural: block α median task 1000, structural 100000. Block-specific alpha: task + rest: block α median task 10000, rest 100000. Block-specific alpha: task + structural + diffusion: block α median task 10000, structural 100000, diffusion 100000. Block-specific alpha: task + structural + diffusion + rest: block α median task 10000, structural 100000, diffusion 100000, rest 100000. Linear stack: task + structural + diffusion: stack weights median task +0.9252, structural +0.0025, diffusion +0.1372, intercept -8.64. Linear stack: task + structural + diffusion + rest: stack weights median task +0.8843, structural -0.1630, diffusion +0.0970, rest +0.2765, intercept -11.91. NNLS stack: task + structural + diffusion: stack weights median task +0.9177, structural +0.0025, diffusion +0.1252, intercept -9.52. NNLS stack: task + structural + diffusion + rest: stack weights median task +0.8757, structural +0.0000, diffusion +0.0352, rest +0.2225, intercept -16.72.

### 2. Task activation forms at Schaefer-1000 (n=960)

Deltas are paired against raw contrast means (current recipe) over the same 20 family-batch-grouped split designs.

| Model | Features | r | 95% CI | R² | MAE | Δr | Δr 95% range | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Raw contrast means (current recipe, .6444 baseline) | 6,986 | 0.6444 | [0.6309, 0.6526] | 0.4133 | 12.40 | — | — | — | — | — |
| Raw contrast means, no subject row z | 6,986 | 0.6397 | [0.6249, 0.6462] | 0.4058 | 12.43 | -0.0056 | [-0.0098, -0.0018] | 0/20 | -0.0088 | +0.050 |
| Per-task standardised features | 6,986 | 0.6399 | [0.6251, 0.6464] | 0.4061 | 12.43 | -0.0055 | [-0.0096, -0.0016] | 0/20 | -0.0084 | +0.048 |
| Per-task PCA, K=10 | 70 | 0.5813 | [0.5758, 0.5880] | 0.3369 | 13.30 | -0.0623 | [-0.0692, -0.0533] | 0/20 | -0.0744 | +0.891 |
| Per-task PCA, K=25 | 175 | 0.6201 | [0.6052, 0.6293] | 0.3724 | 12.88 | -0.0230 | [-0.0308, -0.0147] | 0/20 | -0.0412 | +0.513 |
| Per-task PCA, K=50 | 350 | 0.6338 | [0.6231, 0.6408] | 0.3878 | 12.79 | -0.0116 | [-0.0178, -0.0042] | 0/20 | -0.0268 | +0.404 |
| Per-task PCA, K=100 | 700 | 0.6302 | [0.6200, 0.6382] | 0.3859 | 12.81 | -0.0137 | [-0.0201, -0.0099] | 0/20 | -0.0264 | +0.419 |
| Per-task PCA, K=200 | 1,400 | 0.6167 | [0.6032, 0.6238] | 0.3720 | 12.93 | -0.0279 | [-0.0374, -0.0219] | 0/20 | -0.0407 | +0.526 |
| Per-task PCA, K tuned inner | K tuned | 0.6295 | [0.6122, 0.6366] | 0.3841 | 12.82 | -0.0171 | [-0.0259, -0.0056] | 0/20 | -0.0314 | +0.446 |
| Edge-level elastic-net shrinkage (top 2,000) | 6,986 | 0.6273 | [0.6175, 0.6321] | 0.3934 | 12.63 | -0.0173 | [-0.0229, -0.0113] | 0/20 | -0.0204 | +0.269 |

**Q2 tuning summaries.** Tuned PCA K counts across outer folds: {"25": 20, "50": 125, "100": 55}; PCA variance explained mean by K: {"10": 0.2817, "25": 0.3919, "50": 0.4881, "100": 0.6108, "200": 0.7661}. Elastic-net median alpha 1.598, l1_ratio counts {"0.1": 200}, median non-zero features 1204.0 of 2,000 screened.

### Paired interval statements

- **Q1 paired intervals vs task baseline:** positive intervals excluding zero: Linear stack: task + structural + diffusion + rest (+0.0048 [+0.0020, +0.0081]); NNLS stack: task + structural + diffusion + rest (+0.0042 [+0.0020, +0.0068]). negative intervals excluding zero: Plain concat: task + structural (-0.0201 [-0.0267, -0.0135]); Plain concat: task + diffusion (-0.1594 [-0.1703, -0.1495]); Plain concat: task + structural + diffusion (-0.1539 [-0.1622, -0.1361]); Plain concat: task + rest (-0.0767 [-0.0891, -0.0665]); Plain concat: task + structural + diffusion + rest (-0.1484 [-0.1591, -0.1340]); Block-specific alpha: task + diffusion (-0.0396 [-0.0463, -0.0325]); Block-specific alpha: task + rest (-0.0086 [-0.0173, -0.0022]); Block-specific alpha: task + structural + diffusion (-0.0442 [-0.0530, -0.0366]); Block-specific alpha: task + structural + diffusion + rest (-0.0507 [-0.0586, -0.0420]). Intervals not listed include zero.
- **Q2 paired intervals vs raw baseline:** negative intervals excluding zero: Raw contrast means, no subject row z (-0.0056 [-0.0098, -0.0018]); Per-task standardised features (-0.0055 [-0.0096, -0.0016]); Per-task PCA, K=10 (-0.0623 [-0.0692, -0.0533]); Per-task PCA, K=25 (-0.0230 [-0.0308, -0.0147]); Per-task PCA, K=50 (-0.0116 [-0.0178, -0.0042]); Per-task PCA, K=100 (-0.0137 [-0.0201, -0.0099]); Per-task PCA, K=200 (-0.0279 [-0.0374, -0.0219]); Per-task PCA, K tuned inner (-0.0171 [-0.0259, -0.0056]); Edge-level elastic-net shrinkage (top 2,000) (-0.0173 [-0.0229, -0.0113]). Intervals not listed include zero.

### Confirmed on this protocol and not confirmed

- **Confirmed on these folds:** task baseline n=954 family10 r = 0.6434; raw baseline n=960 family10 r = 0.6444. Paired deltas, dR2, dMAE and improved-design counts for every block-stack and activation-form model are reported in the tables above.
- **Single cohort:** these are single-cohort HCP Young Adult out-of-fold estimates; no cross-cohort or best-in-literature claim.
- **Not confirmed:** diffusion/rest at Schaefer-1000 (only native Glasser-360 edges exist in the open release); other parcellations/atlases; other sparse penalties, screening sizes or PCA transforms; rest motion covariate was not added (all Q1 models use the task baseline covariates age, sex and seven task motions to keep the .6434 paired comparison clean); exact leave-one-family-out and twin validation (restricted family IDs); subject-sampling or external-cohort replication; multiplicity-adjusted confirmatory tests (the block and form families are exploratory).

**Aggregate JSON:** `experiments/results/exp12_block_stack_results.json` (also served at `/exp12_block_stack_results.json`). Contains split-level metrics, paired split-design summaries and alpha/weight summaries only; no subject rows, subject IDs, raw data or credentials.

<!-- EXP12BS_NOTE_END -->

<!-- EXP13C_NOTE_START -->

## Experiment 13 - All HCP task contrast (cope) maps at Schaefer-1000

**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. **Cohort:** n=960 all-7-task-complete subjects, same rows as Experiment 11's all-task Schaefer-1000 model. **Feature set:** 86 HCP task contrast (cope) maps × 998 Schaefer-1000 parcels = 85,828 features. **Headline CV:** 20 family-batch-grouped 10-fold split designs (seeds 20261231+1000·rep); inner 4-fold subject-unique alpha tuning inside each outer-training fold; same covariates as Experiment 11 (age, sex, 7 task motions). **Reference:** Experiment 11 all-7-family baseline 0.6444, recomputed here on the same rows and folds.

**Feature set and missingness.** All available level-2 MSMAll cope maps across the seven families are included: WM copes 1–30, RELATIONAL 1–6, SOCIAL 1–6, MOTOR 1–26, LANGUAGE 1–6, EMOTION 1–6, GAMBLING 1–6 (30, 6, 6, 26, 6, 6, 6 maps). Exact cope numbers and Contrasts.txt names are in the 86-row table below and in the JSON. Row count: 960. Missing subjects/contrast maps: 0 subjects with any missing contrast; 0 missing subject-contrast maps total. Selected 7 contrasts vs Experiment 11 raw features: max abs diff 0.0; row-z selected 7 max abs diff 9.5367431640625e-07. Each map is averaged into Schaefer-1000 parcels (998 populated parcels) and z-scored across parcels within each subject per contrast (row-z). Source: HCP level-2 MSMAll cope files tfMRI_<TASK>_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/cope<c>.feat/cope1.dtseries.nii, cortical grayordinates. Many of the 86 maps are mathematically related (negations, opposite subtraction pairs, marginal/category means), so the set is highly collinear; all were retained because the request was all available cope maps.

**Models.** (i) Full all-contrast ridge: one shared alpha across all 85,828 features. (ii) Family-wise ridge + NNLS stack: one ridge per task family over all contrasts in that family (7 family scores), then non-negative least-squares stack with free intercept, weights learned on inner-OOF family scores inside each outer-training fold. (iii) Lean form (a): leave-one-contrast-out on the full 86-contrast set — remove each contrast's 998 features, refit exact ridge, keep contrasts whose removal lowered median r (median Δr removed − full < 0), drop contrasts with Δr >= 0, refit ridge on the selected subset. Outer-test subjects never enter scaling, covariate fits, alpha tuning or stack weights. Results are aggregate only; no subject rows, IDs, raw data or credentials.

### Main paired models (n=960)

Deltas are paired against the exp11 7-contrast baseline over the same 20 family-batch-grouped split designs. ΔR² and ΔMAE are model minus baseline (negative ΔMAE = lower error). 95% ranges are 2.5–97.5 percentiles across the 20 split designs. Formula high/low = 50 + degrees(arcsin(r))/π; empirical high/low = 100 × balanced high/low agreement at the training-fold target median. The lean model is post-selection on these same splits.

| Model | Features | r | 95% CI | R² | MAE | Formula high/low | Empirical high/low | Δr | Δr 95% range | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exp11 7-contrast baseline (recomputed) | 6,986 | 0.6444 | [0.6309, 0.6526] | 0.4133 | 12.40 | 62.77% | 72.71% | — | — | — | — | — |
| Full all-contrast ridge (86 contrasts) | 85,828 | 0.6507 | [0.6436, 0.6580] | 0.4234 | 12.49 | 62.92% | 71.88% | +0.0093 | [-0.0005, +0.0151] | 19/20 | +0.0142 | +0.073 |
| Family-wise ridge + NNLS stack (7 families) | 85,828 | 0.6509 | [0.6458, 0.6570] | 0.4230 | 12.41 | 62.93% | 72.08% | +0.0071 | [-0.0021, +0.0190] | 18/20 | +0.0104 | +0.001 |
| Lean LOO-selected ridge (31 contrasts) | 30,938 | 0.6790 | [0.6731, 0.6883] | 0.4609 | 12.08 | 63.61% | 73.33% | +0.0362 | [+0.0254, +0.0447] | 20/20 | +0.0504 | -0.373 |

**Baseline check:** exp11 reference 0.6444; recomputed 7-contrast baseline r = 0.6444 [0.6309, 0.6526].

**Family NNLS stack weights (median over outer folds).** wm +0.5614 (mean +0.5634, nonzero fraction 1.000); relational +0.3161 (mean +0.3134, nonzero fraction 1.000); social +0.0000 (mean +0.0176, nonzero fraction 0.395); motor +0.0918 (mean +0.0962, nonzero fraction 0.965); language +0.3857 (mean +0.3809, nonzero fraction 1.000); emotion +0.0000 (mean +0.0000, nonzero fraction 0.005); gambling +0.0000 (mean +0.0000, nonzero fraction 0.000); intercept median -42.270. Base family alpha medians: wm 10000; relational 10000; social 10000; motor 10000; language 10000; emotion 10000; gambling 10000.

### Leave-one-contrast-out (LOO) on the full 86-contrast set

Rule: remove one contrast (998 features), refit exact ridge on the remaining 85 contrasts with identical folds/covariates/preprocessing/inner alpha tuning. Δr = removed minus full; negative means the contrast carries signal (removal lowers r); positive means removal helps, i.e. the contrast adds nothing. Verdict uses the pre-registered point rule (median Δr < 0 carries signal); paired 95% intervals over the 20 split designs are reported as a nominal, unadjusted sensitivity check. LOO selection and the lean refit use the same splits, so the lean estimate is post-selection.

**Contrasts carrying signal by name (31 of 86; task cope number name):** language cope1 MATH; language cope2 STORY; language cope3 MATH-STORY; language cope4 STORY-MATH; language cope5 neg_MATH; language cope6 neg_STORY; motor cope8 CUE-AVG; motor cope11 RF-AVG; motor cope21 AVG-CUE; motor cope24 AVG-RF; relational cope2 REL; relational cope3 MATCH-REL; relational cope4 REL-MATCH; relational cope6 neg_REL; social cope2 TOM; social cope5 neg_TOM; wm cope1 2BK_BODY; wm cope2 2BK_FACE; wm cope4 2BK_TOOL; wm cope5 0BK_BODY; wm cope7 0BK_PLACE; wm cope9 2BK; wm cope11 2BK-0BK; wm cope12 neg_2BK; wm cope14 0BK-2BK; wm cope19 BODY-AVG; wm cope20 FACE-AVG; wm cope21 PLACE-AVG; wm cope27 AVG-BODY; wm cope28 AVG-FACE; wm cope29 AVG-PLACE.

**Contrasts that add nothing by the point rule (55 of 86; dropped from the lean set):** emotion cope1 FACES; emotion cope2 SHAPES; emotion cope3 FACES-SHAPES; emotion cope4 neg_FACES; emotion cope5 neg_SHAPES; emotion cope6 SHAPES-FACES; gambling cope1 PUNISH; gambling cope2 REWARD; gambling cope3 PUNISH-REWARD; gambling cope4 neg_PUNISH; gambling cope5 neg_REWARD; gambling cope6 REWARD-PUNISH; motor cope1 CUE; motor cope2 LF; motor cope3 LH; motor cope4 RF; motor cope5 RH; motor cope6 T; motor cope7 AVG; motor cope9 LF-AVG; motor cope10 LH-AVG; motor cope12 RH-AVG; motor cope13 T-AVG; motor cope14 neg_CUE; motor cope15 neg_LF; motor cope16 neg_LH; motor cope17 neg_RF; motor cope18 neg_RH; motor cope19 neg_T; motor cope20 neg_AVG; motor cope22 AVG-LF; motor cope23 AVG-LH; motor cope25 AVG-RH; motor cope26 AVG-T; relational cope1 MATCH; relational cope5 neg_MATCH; social cope1 RANDOM; social cope3 RANDOM-TOM; social cope4 neg_RANDOM; social cope6 TOM-RANDOM; wm cope3 2BK_PLACE; wm cope6 0BK_FACE; wm cope8 0BK_TOOL; wm cope10 0BK; wm cope13 neg_0BK; wm cope15 BODY; wm cope16 FACE; wm cope17 PLACE; wm cope18 TOOL; wm cope22 TOOL-AVG; wm cope23 neg_BODY; wm cope24 neg_FACE; wm cope25 neg_PLACE; wm cope26 neg_TOOL; wm cope30 AVG-TOOL.

| Contrast (task cope number name) | r without | Δr removed − full | Δr 95% range | Removed better | ΔR² | ΔMAE | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wm cope11 2BK-0BK | 0.6472 | -0.0038 | [-0.0044, -0.0031] | 0/20 | -0.0049 | +0.058 | Carries signal (CI excl. 0) |
| wm cope14 0BK-2BK | 0.6472 | -0.0038 | [-0.0044, -0.0031] | 0/20 | -0.0049 | +0.058 | Carries signal (CI excl. 0) |
| relational cope3 MATCH-REL | 0.6478 | -0.0031 | [-0.0043, -0.0024] | 0/20 | -0.0040 | +0.050 | Carries signal (CI excl. 0) |
| relational cope4 REL-MATCH | 0.6478 | -0.0031 | [-0.0043, -0.0024] | 0/20 | -0.0040 | +0.050 | Carries signal (CI excl. 0) |
| language cope3 MATH-STORY | 0.6489 | -0.0019 | [-0.0027, -0.0015] | 0/20 | -0.0025 | +0.032 | Carries signal (CI excl. 0) |
| language cope4 STORY-MATH | 0.6489 | -0.0019 | [-0.0027, -0.0015] | 0/20 | -0.0025 | +0.032 | Carries signal (CI excl. 0) |
| language cope2 STORY | 0.6494 | -0.0012 | [-0.0024, +0.0002] | 2/20 | -0.0016 | +0.019 | Carries signal |
| language cope6 neg_STORY | 0.6494 | -0.0012 | [-0.0024, +0.0002] | 2/20 | -0.0016 | +0.019 | Carries signal |
| language cope1 MATH | 0.6500 | -0.0010 | [-0.0014, +0.0004] | 2/20 | -0.0013 | +0.013 | Carries signal |
| language cope5 neg_MATH | 0.6500 | -0.0010 | [-0.0014, +0.0004] | 2/20 | -0.0013 | +0.013 | Carries signal |
| wm cope5 0BK_BODY | 0.6500 | -0.0008 | [-0.0010, -0.0001] | 1/20 | -0.0010 | +0.005 | Carries signal (CI excl. 0) |
| motor cope8 CUE-AVG | 0.6501 | -0.0008 | [-0.0011, +0.0004] | 3/20 | -0.0011 | +0.014 | Carries signal |
| motor cope21 AVG-CUE | 0.6501 | -0.0008 | [-0.0011, +0.0004] | 3/20 | -0.0011 | +0.014 | Carries signal |
| wm cope20 FACE-AVG | 0.6502 | -0.0006 | [-0.0009, -0.0004] | 0/20 | -0.0008 | +0.003 | Carries signal (CI excl. 0) |
| wm cope21 PLACE-AVG | 0.6503 | -0.0006 | [-0.0011, +0.0001] | 1/20 | -0.0008 | +0.001 | Carries signal |
| wm cope28 AVG-FACE | 0.6502 | -0.0006 | [-0.0009, -0.0004] | 0/20 | -0.0008 | +0.003 | Carries signal (CI excl. 0) |
| wm cope29 AVG-PLACE | 0.6503 | -0.0006 | [-0.0011, +0.0001] | 1/20 | -0.0008 | +0.001 | Carries signal |
| social cope2 TOM | 0.6502 | -0.0006 | [-0.0009, +0.0002] | 1/20 | -0.0008 | -0.002 | Carries signal |
| social cope5 neg_TOM | 0.6502 | -0.0006 | [-0.0009, +0.0002] | 1/20 | -0.0008 | -0.002 | Carries signal |
| wm cope1 2BK_BODY | 0.6503 | -0.0005 | [-0.0006, -0.0002] | 0/20 | -0.0006 | +0.001 | Carries signal (CI excl. 0) |
| relational cope2 REL | 0.6500 | -0.0005 | [-0.0008, -0.0002] | 0/20 | -0.0006 | +0.006 | Carries signal (CI excl. 0) |
| relational cope6 neg_REL | 0.6500 | -0.0005 | [-0.0008, -0.0002] | 0/20 | -0.0006 | +0.006 | Carries signal (CI excl. 0) |
| wm cope2 2BK_FACE | 0.6505 | -0.0004 | [-0.0011, +0.0000] | 1/20 | -0.0005 | +0.014 | Carries signal |
| wm cope4 2BK_TOOL | 0.6503 | -0.0004 | [-0.0014, -0.0002] | 0/20 | -0.0005 | +0.008 | Carries signal (CI excl. 0) |
| wm cope9 2BK | 0.6504 | -0.0004 | [-0.0012, -0.0001] | 0/20 | -0.0005 | +0.006 | Carries signal (CI excl. 0) |
| wm cope12 neg_2BK | 0.6504 | -0.0004 | [-0.0012, -0.0001] | 0/20 | -0.0005 | +0.006 | Carries signal (CI excl. 0) |
| wm cope7 0BK_PLACE | 0.6506 | -0.0003 | [-0.0006, +0.0009] | 3/20 | -0.0004 | +0.003 | Carries signal |
| wm cope19 BODY-AVG | 0.6506 | -0.0002 | [-0.0008, +0.0008] | 8/20 | -0.0002 | -0.007 | Carries signal |
| wm cope27 AVG-BODY | 0.6506 | -0.0002 | [-0.0008, +0.0008] | 8/20 | -0.0002 | -0.007 | Carries signal |
| motor cope11 RF-AVG | 0.6506 | -0.0002 | [-0.0007, +0.0011] | 5/20 | -0.0003 | -0.002 | Carries signal |
| motor cope24 AVG-RF | 0.6506 | -0.0002 | [-0.0007, +0.0011] | 5/20 | -0.0003 | -0.002 | Carries signal |
| emotion cope3 FACES-SHAPES | 0.6507 | +0.0000 | [-0.0009, +0.0004] | 12/20 | +0.0001 | -0.002 | Adds nothing |
| emotion cope6 SHAPES-FACES | 0.6507 | +0.0000 | [-0.0009, +0.0004] | 12/20 | +0.0001 | -0.002 | Adds nothing |
| relational cope1 MATCH | 0.6507 | +0.0001 | [-0.0001, +0.0003] | 17/20 | +0.0002 | +0.001 | Adds nothing |
| relational cope5 neg_MATCH | 0.6507 | +0.0001 | [-0.0001, +0.0003] | 17/20 | +0.0002 | +0.001 | Adds nothing |
| motor cope12 RH-AVG | 0.6508 | +0.0001 | [-0.0003, +0.0012] | 17/20 | +0.0002 | -0.006 | Adds nothing |
| motor cope25 AVG-RH | 0.6508 | +0.0001 | [-0.0003, +0.0012] | 17/20 | +0.0002 | -0.006 | Adds nothing |
| wm cope3 2BK_PLACE | 0.6509 | +0.0002 | [-0.0002, +0.0004] | 17/20 | +0.0002 | +0.001 | Adds nothing |
| wm cope17 PLACE | 0.6511 | +0.0002 | [+0.0000, +0.0008] | 20/20 | +0.0003 | -0.005 | Adds nothing (CI excl. 0) |
| wm cope25 neg_PLACE | 0.6511 | +0.0002 | [+0.0000, +0.0008] | 20/20 | +0.0003 | -0.005 | Adds nothing (CI excl. 0) |
| motor cope1 CUE | 0.6510 | +0.0002 | [-0.0006, +0.0004] | 16/20 | +0.0002 | +0.003 | Adds nothing |
| motor cope2 LF | 0.6509 | +0.0002 | [-0.0001, +0.0004] | 18/20 | +0.0003 | -0.001 | Adds nothing |
| motor cope14 neg_CUE | 0.6510 | +0.0002 | [-0.0006, +0.0004] | 16/20 | +0.0002 | +0.003 | Adds nothing |
| motor cope15 neg_LF | 0.6509 | +0.0002 | [-0.0001, +0.0004] | 18/20 | +0.0003 | -0.001 | Adds nothing |
| gambling cope1 PUNISH | 0.6508 | +0.0002 | [-0.0008, +0.0003] | 14/20 | +0.0002 | -0.004 | Adds nothing |
| gambling cope4 neg_PUNISH | 0.6508 | +0.0002 | [-0.0008, +0.0003] | 14/20 | +0.0002 | -0.004 | Adds nothing |
| wm cope15 BODY | 0.6511 | +0.0003 | [+0.0000, +0.0004] | 19/20 | +0.0003 | -0.008 | Adds nothing (CI excl. 0) |
| wm cope18 TOOL | 0.6511 | +0.0003 | [-0.0005, +0.0005] | 18/20 | +0.0004 | -0.002 | Adds nothing |
| wm cope23 neg_BODY | 0.6511 | +0.0003 | [+0.0000, +0.0004] | 19/20 | +0.0003 | -0.008 | Adds nothing (CI excl. 0) |
| wm cope26 neg_TOOL | 0.6511 | +0.0003 | [-0.0005, +0.0005] | 18/20 | +0.0004 | -0.002 | Adds nothing |
| motor cope4 RF | 0.6509 | +0.0003 | [+0.0001, +0.0004] | 20/20 | +0.0003 | -0.006 | Adds nothing (CI excl. 0) |
| motor cope6 T | 0.6510 | +0.0003 | [-0.0001, +0.0018] | 17/20 | +0.0004 | +0.002 | Adds nothing |
| motor cope9 LF-AVG | 0.6511 | +0.0003 | [+0.0001, +0.0006] | 20/20 | +0.0004 | -0.005 | Adds nothing (CI excl. 0) |
| motor cope17 neg_RF | 0.6509 | +0.0003 | [+0.0001, +0.0004] | 20/20 | +0.0003 | -0.006 | Adds nothing (CI excl. 0) |
| motor cope19 neg_T | 0.6510 | +0.0003 | [-0.0001, +0.0018] | 17/20 | +0.0004 | +0.002 | Adds nothing |
| motor cope22 AVG-LF | 0.6511 | +0.0003 | [+0.0001, +0.0006] | 20/20 | +0.0004 | -0.005 | Adds nothing (CI excl. 0) |
| gambling cope2 REWARD | 0.6511 | +0.0003 | [-0.0005, +0.0011] | 16/20 | +0.0005 | -0.002 | Adds nothing |
| gambling cope5 neg_REWARD | 0.6511 | +0.0003 | [-0.0005, +0.0011] | 16/20 | +0.0005 | -0.002 | Adds nothing |
| wm cope16 FACE | 0.6511 | +0.0004 | [-0.0005, +0.0005] | 18/20 | +0.0005 | -0.007 | Adds nothing |
| wm cope22 TOOL-AVG | 0.6513 | +0.0004 | [-0.0002, +0.0010] | 19/20 | +0.0005 | -0.006 | Adds nothing |
| wm cope24 neg_FACE | 0.6511 | +0.0004 | [-0.0005, +0.0005] | 18/20 | +0.0005 | -0.007 | Adds nothing |
| wm cope30 AVG-TOOL | 0.6513 | +0.0004 | [-0.0002, +0.0010] | 19/20 | +0.0005 | -0.006 | Adds nothing |
| social cope3 RANDOM-TOM | 0.6511 | +0.0004 | [+0.0001, +0.0013] | 20/20 | +0.0005 | -0.004 | Adds nothing (CI excl. 0) |
| social cope6 TOM-RANDOM | 0.6511 | +0.0004 | [+0.0001, +0.0013] | 20/20 | +0.0005 | -0.004 | Adds nothing (CI excl. 0) |
| motor cope7 AVG | 0.6511 | +0.0004 | [+0.0002, +0.0006] | 20/20 | +0.0005 | -0.001 | Adds nothing (CI excl. 0) |
| motor cope20 neg_AVG | 0.6511 | +0.0004 | [+0.0002, +0.0006] | 20/20 | +0.0005 | -0.001 | Adds nothing (CI excl. 0) |
| emotion cope1 FACES | 0.6512 | +0.0004 | [+0.0002, +0.0011] | 20/20 | +0.0006 | -0.007 | Adds nothing (CI excl. 0) |
| emotion cope4 neg_FACES | 0.6512 | +0.0004 | [+0.0002, +0.0011] | 20/20 | +0.0006 | -0.007 | Adds nothing (CI excl. 0) |
| motor cope5 RH | 0.6511 | +0.0005 | [+0.0002, +0.0010] | 20/20 | +0.0007 | -0.007 | Adds nothing (CI excl. 0) |
| motor cope10 LH-AVG | 0.6514 | +0.0005 | [+0.0001, +0.0007] | 20/20 | +0.0007 | -0.008 | Adds nothing (CI excl. 0) |
| motor cope18 neg_RH | 0.6511 | +0.0005 | [+0.0002, +0.0010] | 20/20 | +0.0007 | -0.007 | Adds nothing (CI excl. 0) |
| motor cope23 AVG-LH | 0.6514 | +0.0005 | [+0.0001, +0.0007] | 20/20 | +0.0007 | -0.008 | Adds nothing (CI excl. 0) |
| emotion cope2 SHAPES | 0.6514 | +0.0006 | [-0.0001, +0.0010] | 18/20 | +0.0008 | -0.014 | Adds nothing |
| emotion cope5 neg_SHAPES | 0.6514 | +0.0006 | [-0.0001, +0.0010] | 18/20 | +0.0008 | -0.014 | Adds nothing |
| wm cope10 0BK | 0.6514 | +0.0007 | [-0.0003, +0.0008] | 18/20 | +0.0009 | -0.010 | Adds nothing |
| wm cope13 neg_0BK | 0.6514 | +0.0007 | [-0.0003, +0.0008] | 18/20 | +0.0009 | -0.010 | Adds nothing |
| motor cope13 T-AVG | 0.6516 | +0.0007 | [-0.0001, +0.0011] | 19/20 | +0.0009 | -0.009 | Adds nothing |
| motor cope26 AVG-T | 0.6516 | +0.0007 | [-0.0001, +0.0011] | 19/20 | +0.0009 | -0.009 | Adds nothing |
| wm cope6 0BK_FACE | 0.6516 | +0.0008 | [-0.0001, +0.0013] | 18/20 | +0.0011 | -0.013 | Adds nothing |
| gambling cope3 PUNISH-REWARD | 0.6517 | +0.0009 | [+0.0006, +0.0022] | 20/20 | +0.0012 | -0.020 | Adds nothing (CI excl. 0) |
| gambling cope6 REWARD-PUNISH | 0.6517 | +0.0009 | [+0.0006, +0.0022] | 20/20 | +0.0012 | -0.020 | Adds nothing (CI excl. 0) |
| wm cope8 0BK_TOOL | 0.6517 | +0.0010 | [-0.0002, +0.0012] | 17/20 | +0.0012 | -0.017 | Adds nothing |
| motor cope3 LH | 0.6519 | +0.0010 | [+0.0002, +0.0012] | 20/20 | +0.0013 | -0.009 | Adds nothing (CI excl. 0) |
| motor cope16 neg_LH | 0.6519 | +0.0010 | [+0.0002, +0.0012] | 20/20 | +0.0013 | -0.009 | Adds nothing (CI excl. 0) |
| social cope1 RANDOM | 0.6520 | +0.0011 | [+0.0005, +0.0015] | 20/20 | +0.0014 | -0.021 | Adds nothing (CI excl. 0) |
| social cope4 neg_RANDOM | 0.6520 | +0.0011 | [+0.0005, +0.0015] | 20/20 | +0.0014 | -0.021 | Adds nothing (CI excl. 0) |

### Paired interval statement

- **Paired intervals excluding zero:** lean_loo_selected_vs_baseline_exp11_7 (positive, +0.0362 [+0.0254, +0.0447]); lean_loo_selected_vs_full_all_contrasts (positive, +0.0288 [+0.0234, +0.0327]). Other main paired intervals include zero: full_all_contrasts_vs_baseline_exp11_7 (+0.0093 [-0.0005, +0.0151]); family_nnls_stack_vs_baseline_exp11_7 (+0.0071 [-0.0021, +0.0190]). In the exploratory 86-contrast leave-one-contrast-out table, 39 of 86 per-contrast paired 95% intervals exclude zero (15 negative = removal lowered r; 24 positive); these are nominal, unadjusted, and use the same splits.

### Caveats and what remains unconfirmed

- Single cohort (HCP Young Adult, n=960 all-7-task-complete); no cross-cohort or best-in-literature record claim.
- All intervals are paired split-design intervals over 20 family-batch-grouped folds of the same subjects, not subject-sampling or external-validation intervals.
- LOO contrast selection and the lean refit use the same 20 split designs and data; the lean estimate is post-selection and optimistic, not an independent validation.
- The 86-contrast set is highly collinear: many contrasts are sign reversals or linear combinations of others; individual LOO deltas are small and should not be read as unique biological importance.
- 86 LOO comparisons and multiple model comparisons are exploratory and not multiplicity-adjusted; per-contrast intervals excluding zero are nominal.
- The family NNLS stack uses one ridge per task family over all family contrasts; the stack weights are learned on inner-OOF scores only, but the model is still one of several exploratory variants tested here.
- Same covariates as Experiment 11 (age, sex, 7 task motion) so the paired comparison holds; no rest motion was used and the pure task+rest stack was not rerun in this chat.
- The family-disjoint split designs come from the public Brainmarks batch file; exact leave-one-family-out is not available from restricted pedigree IDs.

**Aggregate JSON:** `experiments/results/exp13_contrasts_results.json` (also served at `/exp13_contrasts_results.json`; intermediate aggregate files `exp13_contrasts_core.json`, `exp13_contrasts_loo.json`, `exp13_contrasts_lean.json`). Contains split-level metrics, paired split-design summaries, alpha/weight summaries and contrast metadata only; no subject rows, subject IDs, raw data or credentials.

<!-- EXP13C_NOTE_END -->

<!-- EXP14N_NOTE_START -->

## Experiment 14 - Nested validation of the lean contrast set at Schaefer-1000

**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. **Cohort:** n=960 all-7-task-complete HCP Young Adult subjects, same rows as Experiments 11–13. **Feature set:** 86 task contrast maps × 998 Schaefer-1000 parcels = 85,828 features; baseline = exp11 7 contrasts (6,986 features); rest block = Glasser-360 64,620 edges. **Headline CV:** 20 original family-batch-grouped split designs (seeds 20261231+1000·r) and 20 fresh split designs (seeds 20270101+1000·r), 10 folds each. **Question:** does the exp13 lean estimate r = 0.6790 survive nested selection inside each outer-training fold only, and does it repeat on fresh seeds?

**Protocol.**

- **Nested selection (outer-test fold never seen):** inside each outer-training fold only, use inner 4-fold subject-unique CV. Fit the full 86-contrast ridge (own inner-selected alpha) and each leave-one-contrast-out model (remove its 998 features, own inner-selected alpha); compare inner-OOF r on the outer-training rows. Keep a contrast if removing it lowers inner-OOF r (Δr removed − full < 0). Then fit the lean ridge on the selected contrasts with the same inner folds and outer-fold preprocessing, and score the held-out outer fold. Selection, scaling, covariate fitting and alpha tuning never see the outer test fold.
- **Baseline:** exp11 seven selected contrasts recomputed on the same rows and folds. Original baseline check vs exp13: max |Δr| = 0.000000; median r = 0.6444 (reference 0.6444).
- **Fresh splits:** seeds 20270101+1000·r (r=0–19), disjoint from exp11–13 seeds 20261231+1000·r. Same 960 subjects, rows, target and covariates; fresh splits test split-design variability, not new subjects or external replication.
- **Conditional stack:** if nested lean holds above baseline, NNLS stack of nested-lean task ridge OOF score and a rest-only ridge score on the exp8/exp12 Glasser-360 rest block (64,620 edges, row-z per subject), free intercept; weights/intercept learned on inner-OOF scores inside each outer-training fold only. Same covariates (age, sex, 7 task motions); no motion_rest; covariate question not rerun. All deltas are paired over the 20 split designs within each split set; aggregate only (no subject rows, IDs, raw features or credentials).

### Honest answer and record-line number

- **Plain answer:** The honest nested-lean estimate is r = 0.6487 on the 20 original split designs and r = 0.6485 on the 20 fresh split designs. The exp13 post-selection lean figure did not survive nested selection: it was mostly selection optimism, with at most a small uncertain residual above the 0.6444 baseline.
- **Where the honest number lands:** Nested lean lands at 0.649 on both split sets: original r = 0.6487 [0.6367, 0.6603], fresh r = 0.6485 [0.6382, 0.6586]. Versus the same-fold baseline (original 0.6444, fresh 0.6436), paired Δr = +0.0065 [-0.0070, +0.0164] original (15/20 improved), and +0.0083 [-0.0068, +0.0156] fresh (15/20 improved). ΔR² = +0.0089 original and +0.0120 fresh; ΔMAE = +0.093 and +0.021 (slightly worse error on original). Both paired intervals include zero.
- **Was 0.6790 selection optimism?:** The exp13 post-selection figure was mostly selection optimism, not fully real. The drop to the nested 0.6487 is about the size of the apparent exp13 gain over baseline. The nested estimate is only +0.0065 above the 0.6444 baseline, only 15/20 split designs improve, and the paired interval includes zero. At most a small part of the gain is real, but this experiment does not establish a gain above baseline; MAE is slightly worse and empirical high/low agreement is lower than baseline.
- **Number for the record line:** Nested lean r = 0.6487 (95% CI 0.6367–0.6603); Δr = +0.0065 [-0.0070, +0.0164] vs baseline 0.6444, 15/20 improved; fresh splits r = 0.6485 (Δr = +0.0083 [-0.0068, +0.0156], 15/20). Use 0.649, not the superseded exp13 post-selection figure, with baseline 0.644 and the paired interval.
- **Needs from the owner:** Owner decision: replace the exp13 post-selection figure in the record line with the nested 0.649 (baseline 0.644, paired interval includes zero). No new data, service or implementation is needed from the owner. Do not claim a reliable task-only gain over baseline on this cohort. The conditional NNLS stack with the rest block adds +0.0042 r [+0.0020, +0.0060] original and +0.0042 [+0.0026, +0.0057] fresh vs nested lean alone, but the nested lean base itself is not clearly above baseline. No motion_rest was used; the covariate question stays with the other chat.

### 1. Nested lean vs same-fold baseline, original and fresh splits side by side

ΔR² and ΔMAE are nested lean minus baseline (negative ΔMAE = lower error); 95% ranges are 2.5–97.5 percentiles across 20 split designs. Nested-lean feature count varies by fold because selection is redone inside every outer-training fold.

| Split set | Model | Features | r | 95% CI | R² | MAE | Formula high/low | Empirical high/low | Δr vs baseline | Δr 95% range | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original 20 exp13 seeds | Exp11 7-contrast baseline | 6,986 | 0.6444 | [0.6309, 0.6526] | 0.4133 | 12.40 | 62.77% | 72.71% | — | — | — | — | — |
| Original 20 exp13 seeds | Nested lean ridge (selection inside outer-training fold only) | median 37,924 (range 25,948–60,878) | 0.6487 | [0.6367, 0.6603] | 0.4188 | 12.49 | 62.87% | 71.88% | +0.0065 | [-0.0070, +0.0164] | 15/20 | +0.0089 | +0.093 |
| Fresh 20 seeds | Exp11 7-contrast baseline | 6,986 | 0.6436 | [0.6345, 0.6469] | 0.4109 | 12.39 | 62.75% | 72.50% | — | — | — | — | — |
| Fresh 20 seeds | Nested lean ridge (selection inside outer-training fold only) | median 37,924 (range 29,940–60,878) | 0.6485 | [0.6382, 0.6586] | 0.4193 | 12.44 | 62.87% | 71.93% | +0.0083 | [-0.0068, +0.0156] | 15/20 | +0.0120 | +0.021 |

| Split set | n paired | Baseline median r | Nested-lean median r | Δr | Δr 95% range | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original 20 exp13 seeds | 20 | 0.6444 | 0.6487 | +0.0065 | [-0.0070, +0.0164] | 15/20 | +0.0089 | +0.093 |
| Fresh 20 seeds | 20 | 0.6436 | 0.6485 | +0.0083 | [-0.0068, +0.0156] | 15/20 | +0.0120 | +0.021 |

### 2. NNLS stack of nested-lean task score with the rest block

NNLS stack of nested-lean task ridge OOF score and rest-only ridge score (exp8/exp12 Glasser-360 rest block, 64,620 edges, row-z per subject), free intercept; weights/intercept learned on inner-OOF scores inside each outer-training fold. Deltas are stack minus nested lean alone. Same covariates (age, sex, 7 task motions); no motion_rest.

| Split set | Model | Features | r | 95% CI | R² | MAE | Formula high/low | Empirical high/low | Δr vs nested lean | Δr 95% range | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original 20 exp13 seeds | Nested lean ridge alone | median 37,924 (range 25,948–60,878) | 0.6487 | [0.6367, 0.6603] | 0.4188 | 12.49 | 62.87% | 71.88% | — | — | — | — | — |
| Original 20 exp13 seeds | NNLS stack: nested lean + rest block | 2 scores (nested lean median 37,924 features + rest 64,620 edges) | 0.6526 | [0.6410, 0.6636] | 0.4219 | 12.42 | 62.97% | 72.24% | +0.0042 | [+0.0020, +0.0060] | 20/20 | +0.0040 | -0.054 |
| Fresh 20 seeds | Nested lean ridge alone | median 37,924 (range 29,940–60,878) | 0.6485 | [0.6382, 0.6586] | 0.4193 | 12.44 | 62.87% | 71.93% | — | — | — | — | — |
| Fresh 20 seeds | NNLS stack: nested lean + rest block | 2 scores (nested lean median 37,924 features + rest 64,620 edges) | 0.6516 | [0.6437, 0.6625] | 0.4209 | 12.40 | 62.94% | 72.34% | +0.0042 | [+0.0026, +0.0057] | 20/20 | +0.0040 | -0.051 |

**Stack weights (median over outer folds).**

| Split set | Task score weight median | Task mean | Task nonzero fraction | Rest weight median | Rest mean | Rest nonzero fraction | Intercept median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original 20 exp13 seeds | +0.9645 | +0.9746 | 1.000 | +0.1494 | +0.1511 | 1.000 | -14.400 |
| Fresh 20 seeds | +0.9709 | +0.9806 | 1.000 | +0.1480 | +0.1454 | 1.000 | -14.299 |

### 3. How often each of the 31 exp13 carrier contrasts is picked by nested selection

Counts are outer folds where a contrast survives the carrier rule inside that fold's training data: 200 original folds, 200 fresh folds, 400 combined. Median contrasts selected per fold: original 38 (range 26–61), fresh 38 (range 30–61). Rows sorted by combined pick rate; all 86 contrasts are in the JSON.

| Contrast (task cope number name) | Original picked | Original pick rate | Fresh picked | Fresh pick rate | Combined picked | Combined pick rate |
| --- | --- | --- | --- | --- | --- | --- |
| wm cope11 2BK-0BK | 200/200 | 100.0% | 200/200 | 100.0% | 400/400 | 100.0% |
| wm cope14 0BK-2BK | 200/200 | 100.0% | 200/200 | 100.0% | 400/400 | 100.0% |
| relational cope3 MATCH-REL | 200/200 | 100.0% | 200/200 | 100.0% | 400/400 | 100.0% |
| relational cope4 REL-MATCH | 200/200 | 100.0% | 200/200 | 100.0% | 400/400 | 100.0% |
| wm cope9 2BK | 200/200 | 100.0% | 199/200 | 99.5% | 399/400 | 99.8% |
| wm cope12 neg_2BK | 200/200 | 100.0% | 199/200 | 99.5% | 399/400 | 99.8% |
| language cope3 MATH-STORY | 198/200 | 99.0% | 199/200 | 99.5% | 397/400 | 99.2% |
| language cope4 STORY-MATH | 198/200 | 99.0% | 199/200 | 99.5% | 397/400 | 99.2% |
| language cope2 STORY | 197/200 | 98.5% | 197/200 | 98.5% | 394/400 | 98.5% |
| language cope6 neg_STORY | 197/200 | 98.5% | 197/200 | 98.5% | 394/400 | 98.5% |
| wm cope4 2BK_TOOL | 193/200 | 96.5% | 193/200 | 96.5% | 386/400 | 96.5% |
| motor cope8 CUE-AVG | 192/200 | 96.0% | 194/200 | 97.0% | 386/400 | 96.5% |
| motor cope21 AVG-CUE | 192/200 | 96.0% | 194/200 | 97.0% | 386/400 | 96.5% |
| wm cope2 2BK_FACE | 192/200 | 96.0% | 192/200 | 96.0% | 384/400 | 96.0% |
| language cope1 MATH | 192/200 | 96.0% | 191/200 | 95.5% | 383/400 | 95.8% |
| language cope5 neg_MATH | 192/200 | 96.0% | 191/200 | 95.5% | 383/400 | 95.8% |
| social cope2 TOM | 186/200 | 93.0% | 190/200 | 95.0% | 376/400 | 94.0% |
| social cope5 neg_TOM | 186/200 | 93.0% | 190/200 | 95.0% | 376/400 | 94.0% |
| relational cope2 REL | 181/200 | 90.5% | 186/200 | 93.0% | 367/400 | 91.8% |
| relational cope6 neg_REL | 181/200 | 90.5% | 186/200 | 93.0% | 367/400 | 91.8% |
| wm cope1 2BK_BODY | 176/200 | 88.0% | 184/200 | 92.0% | 360/400 | 90.0% |
| wm cope7 0BK_PLACE | 175/200 | 87.5% | 183/200 | 91.5% | 358/400 | 89.5% |
| wm cope20 FACE-AVG | 173/200 | 86.5% | 172/200 | 86.0% | 345/400 | 86.2% |
| wm cope28 AVG-FACE | 173/200 | 86.5% | 172/200 | 86.0% | 345/400 | 86.2% |
| wm cope5 0BK_BODY | 171/200 | 85.5% | 171/200 | 85.5% | 342/400 | 85.5% |
| wm cope21 PLACE-AVG | 147/200 | 73.5% | 140/200 | 70.0% | 287/400 | 71.8% |
| wm cope29 AVG-PLACE | 147/200 | 73.5% | 140/200 | 70.0% | 287/400 | 71.8% |
| wm cope19 BODY-AVG | 131/200 | 65.5% | 122/200 | 61.0% | 253/400 | 63.2% |
| wm cope27 AVG-BODY | 131/200 | 65.5% | 122/200 | 61.0% | 253/400 | 63.2% |
| motor cope11 RF-AVG | 90/200 | 45.0% | 112/200 | 56.0% | 202/400 | 50.5% |
| motor cope24 AVG-RF | 90/200 | 45.0% | 112/200 | 56.0% | 202/400 | 50.5% |

**Instability summary.** 0/31 exp13 carriers are never picked in any of the 400 folds; 0/31 are picked in fewer than 25% of folds; 25/31 in at least 75%; 21/31 in at least 90%. Median pick rate over the 31 carriers = 95.8% (min 50.5%, max 100.0%, q25 86.2%, q75 98.9%). 3 of the 55 non-carrier contrasts are picked more often than the least-picked exp13 carrier.

**Top 10 most-picked contrasts across 400 nested folds.**

| Contrast | Was an exp13 carrier? | Original rate | Fresh rate | Combined rate |
| --- | --- | --- | --- | --- |
| wm cope11 2BK-0BK | yes | 100.0% | 100.0% | 100.0% |
| wm cope14 0BK-2BK | yes | 100.0% | 100.0% | 100.0% |
| relational cope3 MATCH-REL | yes | 100.0% | 100.0% | 100.0% |
| relational cope4 REL-MATCH | yes | 100.0% | 100.0% | 100.0% |
| wm cope9 2BK | yes | 100.0% | 99.5% | 99.8% |
| wm cope12 neg_2BK | yes | 100.0% | 99.5% | 99.8% |
| language cope3 MATH-STORY | yes | 99.0% | 99.5% | 99.2% |
| language cope4 STORY-MATH | yes | 99.0% | 99.5% | 99.2% |
| language cope2 STORY | yes | 98.5% | 98.5% | 98.5% |
| language cope6 neg_STORY | yes | 98.5% | 98.5% | 98.5% |

**Least-picked 10 of the 31 exp13 carriers.**

| Contrast | Original rate | Fresh rate | Combined rate |
| --- | --- | --- | --- |
| motor cope11 RF-AVG | 45.0% | 56.0% | 50.5% |
| motor cope24 AVG-RF | 45.0% | 56.0% | 50.5% |
| wm cope19 BODY-AVG | 65.5% | 61.0% | 63.2% |
| wm cope27 AVG-BODY | 65.5% | 61.0% | 63.2% |
| wm cope21 PLACE-AVG | 73.5% | 70.0% | 71.8% |
| wm cope29 AVG-PLACE | 73.5% | 70.0% | 71.8% |
| wm cope5 0BK_BODY | 85.5% | 85.5% | 85.5% |
| wm cope20 FACE-AVG | 86.5% | 86.0% | 86.2% |
| wm cope28 AVG-FACE | 86.5% | 86.0% | 86.2% |
| wm cope7 0BK_PLACE | 87.5% | 91.5% | 89.5% |

### 4. Alpha and stack diagnostics

Alpha grid 0.01–100,000, tuned by inner 4-fold subject-unique CV inside each outer-training fold.

| Split set | Baseline alpha median (most common) | Nested-lean alpha median (most common) | Rest alpha median (most common) |
| --- | --- | --- | --- |
| Original 20 exp13 seeds | 1000 (1000, 98% of folds) | 1000 (1000, 76% of folds) | 100000 (100000, 100% of folds) |
| Fresh 20 seeds | 1000 (1000, 98% of folds) | 1000 (1000, 70% of folds) | 100000 (100000, 100% of folds) |

### 5. Caveats and what remains unconfirmed

- Single cohort (HCP Young Adult, n=960). The fresh split seeds test split-design variability, not subject-sampling or external-cohort replication.
- The nested selection uses inner 4-fold CV inside each outer-training fold; it never uses the outer test fold, but it uses the same inner folds for alpha tuning and the carrier-rule comparison, and it is still an exploratory procedure with 86 collinear contrasts.
- The 31 exp13 contrasts were selected on the original 20 split designs in exp13; exp14 selection frequencies show how unstable that set is across outer folds and fresh splits.
- All intervals are paired split-design intervals over 20 family-batch-grouped folds of the same subjects, not external-validation intervals; no multiplicity adjustment; no record claim on one cohort.
- The rest block is the same exp8/exp12 Glasser-360 rest FC block (64,620 edges) used in the block-stack experiment; no individual Schaefer-1000 rest connectome exists in the open release. Rest preprocessing caveat from exp12 applies.
- No motion_rest was used; covariates stay age, sex and seven task motions as in exp11-13. The covariate question belongs to the other chat and was not rerun here.
- Some contrasts are sign reversals or linear combinations of others; selected counts and coefficients are not unique biological importance.

**Aggregate JSON:** `experiments/results/exp14_nested_results.json` (also served at `/exp14_nested_results.json`). Contains split-level metrics, paired split-design summaries, selection counts for all 86 contrasts, alpha summaries and stack weights only; no subject rows, subject IDs, raw data or credentials.

<!-- EXP14N_NOTE_END -->

<!-- EXP15NL_NOTE_START -->

## Experiment 15 - Nonlinear models on the exp14 base scores

**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. **Cohort:** n=960 all-7-task-complete HCP Young Adult subjects, same rows as Experiments 11–14. **Headline CV:** 20 original family-batch-grouped 10-fold split designs (seeds 20261231+1000·r; 200 outer folds). **Question:** linear stacking has run out of room. Does nonlinearity buy anything on the exp14 base scores (nested-lean task score + rest-block ridge score) or on the 86-contrast ridge score alone? The number to beat is the exp14 nested-lean + rest NNLS stack, median r = 0.6526 on the original seeds.

**Protocol.**

- **Rows and target:** same 960 HCP Young Adult subjects, target and covariates as Experiments 11–14. 20 original exp14 split designs (10 family-batch-grouped folds each). Fresh split seeds were not rerun.
- **Base feature set (task score + rest block):** two concatenated exp14 base scores — (1) the nested-lean task ridge score (exp14 saved fold selections, exact ridge refit, inner 4-fold alpha tuning) and (2) the rest-block ridge score (Glasser-360 rest FC block, 64,620 edges, row-z per subject, inner 4-fold alpha tuning). Outer-training rows use inner-OOF scores; outer-test rows use predictions from models fit on the full outer-training fold. This matches the exp14 stack inputs.
- **Feature set (86-contrast ridge score alone):** full 86-contrast ridge score (85,828 features; inner alpha tuning inside each outer fold) as a single feature.
- **Kernel ridge RBF:** RBF kernel on training-fold-standardized features, intercept via training-fold target mean. Inner 4-fold CV tunes kernel width σ (grid 0.25, 0.5, 1, 2, 4, 8 in standardized feature units; γ = 1/(2σ²)) and ridge α (grid 0.01–100,000) by validation MSE. Final fit on outer-training rows; outer test fold never used for tuning or scaling.
- **Gradient boosting:** histogram gradient boosting, squared error, learning rate 0.05, max depth 3, min samples per leaf 10, max 300 trees. Inner 4-fold early stopping (patience 25 trees on validation MSE) chooses the tree count; the median inner choice is refit on outer-training rows. Outer test fold untouched.
- **Small MLP:** two hidden layers (16, 8), ReLU, full-batch Adam (learning rate 0.01, weight decay 0.0001), standardized features and target. Inner 4-fold early stopping (patience 20 epochs on validation MSE) chooses the epoch count; the median inner choice is refit on outer-training rows. Outer test fold untouched.
- **No leakage and covariates:** base scores carry the same covariate component as exp11–14 (age, sex, 7 task motions). No motion_rest was used; the covariate question was not rerun. Aggregate only; no subject rows, IDs, raw features or credentials.

### Plain answer and whether another pass is worth it

- **Plain answer:** None of the six nonlinear models beat the exp14 linear stack with a paired 95% interval excluding zero. The closest is RBF kernel ridge on the exp14 base scores (nested-lean task score + rest-block ridge score): median r = 0.6523 versus stack 0.6526, paired median Δr = +0.0011 [-0.0095, +0.0024], improved 16/20, ΔR² = +0.0024, ΔMAE = -0.042. Its interval includes zero. Gradient boosting and the MLP on the same base scores, and all three models on the 86-contrast ridge score alone, are at or below the stack.
- **Which models beat the linear stack?:** None. No nonlinear model has a paired 95% interval excluding zero. Only RBF kernel ridge on task score + rest block has a positive paired point estimate (+0.0011), but its interval includes zero and its median r (0.6523) is just below the stack (0.6526). The other five nonlinear models have negative point estimates versus the stack.
- **Is another pass worth it?:** No on these features. Nonlinear models on 1–2 base scores do not add reliable signal over the linear stack. RBF kernel ridge on the base scores is effectively tied, and the rest lose. Another pass with the same features and these model classes is not justified. A useful next pass needs new information or features, more subjects, or an external cohort, not more tuning of these two scores.
- **Needs from the owner:** No new data or service is needed. The record line stays at nested lean r = 0.649 (baseline 0.644, paired interval includes zero) and the conditional exp14 stack r = 0.6526. Stop the nonlinear model search on these base scores. If budget remains, put it on new subjects, new features, or external validation, not more nonlinear tuning here.

### 1. Nonlinear models versus the exp14 linear stack (n=960, original 20 split designs)

All deltas are paired against the exp14 NNLS stack over the same 20 family-batch-grouped split designs. ΔR² and ΔMAE are model minus stack (negative ΔMAE = lower error). 95% ranges are 2.5–97.5 percentiles across the 20 split designs. Nonlinear models use only 2 base score features or 1 task score feature; they do not use raw rest edges or raw contrast features as nonlinear inputs.

| Feature set | Model | Features | r | 95% CI | R² | MAE | Formula high/low | Empirical high/low | Δr vs stack | Δr 95% range | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 base scores | Exp14 NNLS stack: nested-lean task + rest block (target to beat) | 2 | 0.6526 | [0.6410, 0.6636] | 0.4219 | 12.42 | 62.97% | 72.24% | — | — | — | — | — |
| 1 task score | Linear nested-lean task score alone (reference) | 1 | 0.6487 | [0.6367, 0.6603] | 0.4188 | 12.49 | 62.87% | 71.88% | -0.0042 | [-0.0060, -0.0020] | 0/20 | -0.0040 | +0.054 |
| 1 task score | Linear 86-contrast ridge score alone (reference) | 1 | 0.6507 | [0.6436, 0.6580] | 0.4234 | 12.49 | 62.92% | 71.88% | -0.0026 | [-0.0108, +0.0055] | 6/20 | -0.0002 | +0.069 |
| 2 base scores | Kernel ridge RBF — task score + rest block | 2 | 0.6523 | [0.6386, 0.6648] | 0.4224 | 12.40 | 62.96% | 72.24% | +0.0011 | [-0.0095, +0.0024] | 16/20 | +0.0024 | -0.042 |
| 2 base scores | Gradient boosting — task score + rest block | 2 | 0.6468 | [0.6352, 0.6590] | 0.4177 | 12.45 | 62.83% | 71.98% | -0.0040 | [-0.0129, +0.0005] | 1/20 | -0.0028 | +0.052 |
| 2 base scores | Small MLP (2 hidden layers) — task score + rest block | 2 | 0.6511 | [0.6398, 0.6612] | 0.4200 | 12.44 | 62.93% | 72.50% | -0.0029 | [-0.0068, +0.0016] | 5/20 | -0.0033 | +0.004 |
| 1 task score | Kernel ridge RBF — 86-contrast ridge score alone | 1 | 0.6513 | [0.6446, 0.6584] | 0.4237 | 12.46 | 62.94% | 71.67% | -0.0026 | [-0.0084, +0.0067] | 7/20 | -0.0006 | +0.044 |
| 1 task score | Gradient boosting — 86-contrast ridge score alone | 1 | 0.6415 | [0.6361, 0.6508] | 0.4112 | 12.64 | 62.70% | 71.77% | -0.0097 | [-0.0218, +0.0008] | 1/20 | -0.0101 | +0.163 |
| 1 task score | Small MLP (2 hidden layers) — 86-contrast ridge score alone | 1 | 0.6431 | [0.6376, 0.6552] | 0.4109 | 12.58 | 62.74% | 71.35% | -0.0097 | [-0.0196, +0.0044] | 3/20 | -0.0115 | +0.148 |

**Target reconstruction check:** exp14 stack reference r = 0.6526; reconstructed stack max |Δr| = 0.000000; nested-lean reconstruction max |Δr| = 0.000000.

**Interval test against the linear stack.**

| Nonlinear model | Median Δr vs stack | 95% interval | Improved | Interval excludes zero? | Beats stack? |
| --- | --- | --- | --- | --- | --- |
| Kernel ridge RBF — task score + rest block | +0.0011 | [-0.0095, +0.0024] | 16/20 | no | no |
| Gradient boosting — task score + rest block | -0.0040 | [-0.0129, +0.0005] | 1/20 | no | no |
| Small MLP (2 hidden layers) — task score + rest block | -0.0029 | [-0.0068, +0.0016] | 5/20 | no | no |
| Kernel ridge RBF — 86-contrast ridge score alone | -0.0026 | [-0.0084, +0.0067] | 7/20 | no | no |
| Gradient boosting — 86-contrast ridge score alone | -0.0097 | [-0.0218, +0.0008] | 1/20 | no | no |
| Small MLP (2 hidden layers) — 86-contrast ridge score alone | -0.0097 | [-0.0196, +0.0044] | 3/20 | no | no |

**Plain statement:** None of the six nonlinear models beat the exp14 linear stack with a paired 95% interval excluding zero.
Point-estimate improvements without interval requirement: kernel_ridge_rbf_task_rest.

### 2. Hyperparameter choices across outer folds

All tuning and early stopping use inner 4-fold splits of the outer-training rows only. Values are medians (min–max) across 200 outer folds.

| Model | Setting | Median (min–max) | Most common |
| --- | --- | --- | --- |
| Kernel ridge RBF — task score + rest block · RBF kernel ridge | σ 8.000 (1.000–8.000) | α 0.1 (0.01–1) | σ 0.0078125, α 0.1 |
| Kernel ridge RBF — 86-contrast ridge score alone · RBF kernel ridge | σ 4.000 (0.500–8.000) | α 0.1 (0.01–1) | σ 0.03125, α 0.1 |
| Gradient boosting — task score + rest block · gradient boosting | trees 56 (40–78) | learning rate 0.05, depth 3, min leaf 10 | trees 56 |
| Gradient boosting — 86-contrast ridge score alone · gradient boosting | trees 54 (42–90) | learning rate 0.05, depth 3, min leaf 10 | trees 50 |
| Small MLP (2 hidden layers) — task score + rest block · small MLP | epochs 42 (26–72) | hidden [16, 8], learning rate 0.01, weight decay 0.0001 | epochs 40 |
| Small MLP (2 hidden layers) — 86-contrast ridge score alone · small MLP | epochs 31 (15–69) | hidden [16, 8], learning rate 0.01, weight decay 0.0001 | epochs 30 |

### 3. Caveats and what remains unconfirmed

- Single cohort (HCP Young Adult, n=960). All intervals are paired split-design intervals over 20 family-batch-grouped folds of the same subjects, not subject-sampling or external-validation intervals.
- Nonlinear models use the exp14 base scores as features: the two exp14 stack inputs (nested-lean task score, rest-block ridge score) concatenated, or the 86-contrast ridge score alone. They do not use the raw 64,620 rest edges or the raw 85,828 contrast features as nonlinear inputs.
- The nonlinear feature sets contain only 2 features or 1 feature. This tests nonlinearity and interactions in the existing scores, not new features or new data.
- Hyperparameter grids and early-stopping rules are fixed and modest; inner tuning and early stopping use inner folds of the outer-training rows only, and the outer test fold never enters scaling, tuning or early stopping.
- The exp14 stack target was recomputed and validated against exp14 parts; reconstruction max abs r difference is reported in validation_vs_exp14.
- No motion_rest was used; covariates stay age, sex and seven task motions as in exp11-14. The covariate question belongs to the other chat and was not rerun here.
- No cross-cohort or record claim on one cohort.

**Aggregate JSON:** `experiments/results/exp15_nonlinear_results.json` (also served at `/exp15_nonlinear_results.json`). Contains split-level metrics, paired split-design summaries and hyperparameter summaries only; no subject rows, subject IDs, raw data or credentials.

<!-- EXP15NL_NOTE_END -->

<!-- EXP16MA_NOTE_START -->

## Experiment 16 - Stacking the five Schaefer atlas scales plus the rest block

**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. **Cohort:** n=960 all-7-task-complete HCP Young Adult subjects, same rows as Experiments 11–15. **Headline CV:** 20 original family-batch-grouped 10-fold split designs (seeds 20261231+1000·r; 200 outer folds). **Question:** rebuild the five Schaefer task scales from exp11 (100, 200, 400, 600 and 1000 parcels) on the same 960 rows with the same covariates, learn an NNLS stack of the five scale scores plus the rest block on inner folds only (nested), pair it against the exp14 task + rest stack (0.6526) and nested lean (0.6487), then repeat with the 86-contrast ridge score added.

**Protocol.**

- **Rows, target and folds:** same 960 all-7-task-complete HCP Young Adult subjects, target and covariates as Experiments 11–15. 20 original exp13/exp14 family-batch-grouped split designs (10 folds each; 200 outer folds). Fresh split seeds were not rerun.
- **Rebuilt per-scale task scores:** for each Schaefer 7-network atlas (100, 200, 400, 600, 1000; 998 populated parcels at 1000), 7 task blocks are row-z-scored within each subject and concatenated (700, 1,400, 2,800, 4,200 and 6,986 features). Inside each outer fold, age, sex and seven task motions are residualised from features and target on outer-training rows only, columns are standardised, and ridge alpha is chosen by inner 4-fold subject-unique CV on the exp11 grid 0.01–100,000. Same protocol and seeds as exp11.
- **Rest block and 86-contrast score:** rest is the exp8/exp12 Glasser-360 rest FC block (64,620 edges, row-z per subject), same folds, covariates and inner alpha tuning as exp14. The 86-contrast score is the exp13 all-contrast matrix (85,828 features), same folds, covariates and inner alpha tuning as exp13–15.
- **Nested NNLS stack:** for each outer fold, every base score gives inner-OOF predictions on outer-training rows and outer-test predictions from fits on the full outer-training fold. NNLS with non-negative weights and a free intercept is learned on the inner-OOF scores and target of outer-training rows only, then applied to outer-test scores. Stack 1 (6 inputs): five scale scores + rest block. Stack 2 (7 inputs): five scale scores + rest block + 86-contrast score (six task scores plus rest). The outer-test fold never enters scaling, alpha tuning, stack weights or the intercept.
- **No motion_rest and aggregate only:** covariates stay age, sex and seven task motions; no motion_rest was used. Results are aggregate only: split-level metrics, paired deltas and per-fold weights; no subject rows, subject IDs, raw features or credentials.

### Plain answer, weights and whether another pass is worth it

- **Plain answer:** The five-scale + rest stack does not beat 0.6526 with a paired 95% interval excluding zero (median r = 0.6512; Δr vs exp14 stack = -0.0043, 95% interval [-0.0123, +0.0079], 7/20 improved). Adding the 86-contrast ridge score does beat it: median r = 0.6725, Δr vs exp14 stack = +0.0167, 95% interval [+0.0112, +0.0261], 20/20 improved; ΔR² = +0.0245, ΔMAE = -0.355. The 86-contrast score adds on top of the five scales + rest: Δr = +0.0209 [+0.0173, +0.0256], 20/20 improved.
- **Stack weights and consistent nonzero scales:** Five scales + rest stack weights across 200 outer folds: schaefer100_task median 0.000, nonzero 0% of folds; schaefer200_task median 0.118, nonzero 81% of folds; schaefer400_task median 0.063, nonzero 62% of folds; schaefer600_task median 0.000, nonzero 18% of folds; schaefer1000_task median 0.664, nonzero 100% of folds. Consistent nonzero scales (weight > 0 in >=90% of folds and median >= 0.01): schaefer1000_task. With the 86-contrast score added: schaefer100_task median 0.000, nonzero 0% of folds; schaefer200_task median 0.070, nonzero 70% of folds; schaefer400_task median 0.100, nonzero 72% of folds; schaefer600_task median 0.000, nonzero 12% of folds; schaefer1000_task median 0.238, nonzero 95% of folds; rest_block median 0.115, nonzero 100% of folds; full86_contrast median 0.551, nonzero 100% of folds. Consistent nonzero scales in the seven-input stack: schaefer1000_task.
- **Does anything beat 0.6526 with an interval excluding zero?** Five scales + rest: no. Five scales + 86-contrast score + rest: yes. Does the 86-contrast score add on top of the five scales + rest? yes.
- **Is another pass worth it?** Yes, this is worth a focused follow-up before any record change. The positive stack result uses the same single HCP Young Adult cohort and the 20 original split designs, and the 86-contrast score is the main added ingredient. Next check it on fresh family-batch-grouped split seeds and then an external cohort; do not promote it as a record from this run alone.
- **Needs from the owner:** No new data or service is needed for this run. Owner review is needed before adopting the new stack as a record figure. The published record line stays at nested lean r = 0.649 with baseline 0.644 and paired interval; exp14 conditional stack remains 0.6526. If budget remains, validate the seven-input stack on fresh split seeds and an external cohort.

### 1. Rebuilt scores and stacks (n=960, original 20 split designs)

Per-scale scores are rebuilt on the same 960 rows and folds as exp11; rest matches exp14 and the 86-contrast score matches exp15 exactly (validation below). 95% CIs are 2.5–97.5 percentiles across the 20 split designs.

| Model | Inputs | r | 95% CI | R² | MAE | Formula high/low | Empirical high/low |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Exp14 NNLS stack: nested-lean task + rest block (target to beat) | 2 inputs | 0.6526 | [0.6410, 0.6636] | 0.4219 | 12.42 | 62.97% | 72.24% |
| Exp14 nested-lean task score alone (comparison) | 1 inputs | 0.6487 | [0.6367, 0.6603] | 0.4188 | 12.49 | 62.87% | 71.88% |
| Schaefer-100 task ridge score alone | 1 score (700 features) | 0.6041 | [0.5940, 0.6119] | 0.3643 | 12.97 | 61.83% | 69.79% |
| Schaefer-200 task ridge score alone | 1 score (1,400 features) | 0.6391 | [0.6243, 0.6431] | 0.4070 | 12.46 | 62.65% | 72.50% |
| Schaefer-400 task ridge score alone | 1 score (2,800 features) | 0.6380 | [0.6255, 0.6438] | 0.4029 | 12.46 | 62.62% | 72.50% |
| Schaefer-600 task ridge score alone | 1 score (4,200 features) | 0.6311 | [0.6183, 0.6392] | 0.3932 | 12.56 | 62.45% | 72.60% |
| Schaefer-1000 task ridge score alone | 1 score (6,986 features) | 0.6444 | [0.6309, 0.6526] | 0.4133 | 12.40 | 62.77% | 72.71% |
| Rest-block ridge score alone | 1 score (64,620 edges) | 0.4151 | [0.4051, 0.4280] | 0.1713 | 14.76 | 57.81% | 63.18% |
| 86-contrast full task ridge score alone | 1 score (85,828 features) | 0.6507 | [0.6436, 0.6580] | 0.4234 | 12.49 | 62.92% | 71.88% |
| NNLS stack: five Schaefer scales + rest block (6 inputs) | 6 inputs | 0.6512 | [0.6404, 0.6576] | 0.4228 | 12.27 | 62.93% | 72.92% |
| NNLS stack: five scales + 86-contrast score + rest block (7 inputs) | 7 inputs | 0.6725 | [0.6626, 0.6761] | 0.4513 | 12.03 | 63.45% | 73.02% |

**Paired comparisons against the two exp14 references.**

All deltas are model minus reference over the same 20 split designs; ΔMAE negative means lower error than the reference. 95% ranges are 2.5–97.5 percentiles across split designs. Improved counts split designs with higher r than the reference.

| Model | vs 0.6526 stack Δr | 95% interval | Improved | ΔR² | ΔMAE | vs 0.6487 lean Δr | 95% interval | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Schaefer-100 task ridge score alone | -0.0505 | [-0.0618, -0.0356] | 0/20 | -0.0600 | +0.548 | -0.0461 | [-0.0583, -0.0304] | 0/20 | -0.0549 | +0.504 |
| Schaefer-200 task ridge score alone | -0.0176 | [-0.0258, -0.0040] | 0/20 | -0.0203 | +0.093 | -0.0134 | [-0.0223, +0.0012] | 1/20 | -0.0173 | +0.030 |
| Schaefer-400 task ridge score alone | -0.0172 | [-0.0255, -0.0048] | 0/20 | -0.0225 | +0.059 | -0.0133 | [-0.0225, +0.0004] | 2/20 | -0.0184 | -0.001 |
| Schaefer-600 task ridge score alone | -0.0251 | [-0.0314, -0.0107] | 0/20 | -0.0316 | +0.190 | -0.0201 | [-0.0279, -0.0063] | 0/20 | -0.0262 | +0.125 |
| Schaefer-1000 task ridge score alone | -0.0104 | [-0.0195, +0.0022] | 3/20 | -0.0118 | -0.037 | -0.0065 | [-0.0164, +0.0070] | 5/20 | -0.0089 | -0.093 |
| Rest-block ridge score alone | -0.2369 | [-0.2479, -0.2228] | 0/20 | -0.2500 | +2.340 | -0.2326 | [-0.2451, -0.2173] | 0/20 | -0.2467 | +2.287 |
| 86-contrast full task ridge score alone | -0.0026 | [-0.0108, +0.0055] | 6/20 | -0.0002 | +0.069 | +0.0016 | [-0.0076, +0.0098] | 15/20 | +0.0038 | +0.003 |
| NNLS stack: five Schaefer scales + rest block (6 inputs) | -0.0043 | [-0.0123, +0.0079] | 7/20 | -0.0031 | -0.121 | -0.0001 | [-0.0096, +0.0135] | 10/20 | +0.0013 | -0.165 |
| NNLS stack: five scales + 86-contrast score + rest block (7 inputs) | +0.0167 | [+0.0112, +0.0261] | 20/20 | +0.0245 | -0.355 | +0.0212 | [+0.0142, +0.0313] | 20/20 | +0.0293 | -0.409 |

### 2. Median stack weights per scale across outer folds

NNLS weights (non-negative) across all 200 outer folds. IQR is the 25th–75th percentile across folds. Weights are on the score scale; predictions are weight × score plus intercept. A scale has a consistent nonzero weight if its weight is > 0 in at least 90% of folds and its median weight is at least 0.01.

| Input | Stack 1 median [IQR] | Stack 1 nonzero folds | Stack 1 weight >= 0.01 | Stack 2 median [IQR] | Stack 2 nonzero folds | Stack 2 weight >= 0.01 |
| --- | --- | --- | --- | --- | --- | --- |
| Schaefer-100 task score | 0.0000 [0.0000, 0.0000] | 0/200 (0%) | 0/200 | 0.0000 [0.0000, 0.0000] | 0/200 (0%) | 0/200 |
| Schaefer-200 task score | 0.1184 [0.0329, 0.1911] | 162/200 (81%) | 162/200 | 0.0703 [0.0000, 0.1456] | 139/200 (70%) | 136/200 |
| Schaefer-400 task score | 0.0632 [0.0000, 0.1932] | 123/200 (62%) | 120/200 | 0.0999 [0.0000, 0.2094] | 145/200 (72%) | 141/200 |
| Schaefer-600 task score | 0.0000 [0.0000, 0.0000] | 37/200 (18%) | 35/200 | 0.0000 [0.0000, 0.0000] | 25/200 (12%) | 23/200 |
| Schaefer-1000 task score | 0.6643 [0.5571, 0.7458] | 200/200 (100%) | 200/200 | 0.2380 [0.1678, 0.3570] | 190/200 (95%) | 190/200 |
| Rest block | 0.2294 [0.1922, 0.2641] | 200/200 (100%) | 200/200 | 0.1146 [0.0845, 0.1471] | 200/200 (100%) | 199/200 |
| 86-contrast ridge score | — | — | — | 0.5514 [0.5276, 0.6041] | 200/200 (100%) | 200/200 |

Stack 1 intercept median -15.14 (IQR -17.17 to -13.10); sum of weights median 1.133. Stack 2 intercept median -18.03 (IQR -19.73 to -16.48); sum of weights median 1.158. Consistent nonzero scales: Stack 1 — schaefer1000_task; Stack 2 — schaefer1000_task.

Median inner-selected ridge alphas across 200 outer folds: Schaefer-100/200/400 1,000; Schaefer-600 1,000 (range 1,000–10,000); Schaefer-1000 1,000 (range 1,000–10,000); rest 100,000; 86-contrast score 10,000 (range 100–10,000).

### 3. Rebuild validation against exp11, exp14 and exp15

- **Shared design check:** Schaefer-1000 rebuilt design versus exp13 selected-7 matrix max |Δ| = 0.00000000.
- **Per-scale rebuilds versus exp11:** across all five scales and 20 split designs, max |Δr| = 0.000000, max |ΔR²| = 0.000000, max |ΔMAE| = 0.000000, max |Δalpha| = 0.000000. Rebuilt medians: Schaefer-100 0.6041, Schaefer-200 0.6391, Schaefer-400 0.6380, Schaefer-600 0.6311, Schaefer-1000 0.6444.
- **86-contrast score versus exp15 reference:** max |Δr| = 0.000000, max |ΔR²| = 0.000000, max |ΔMAE| = 0.000000, max |Δalpha| = 0.000000.
- **Rest block alpha:** max |Δalpha| versus exp14 = 0.000000; versus exp15 = 0.000000. Reference medians from exp14 parts: stack 0.6526, nested lean 0.6487.

### 4. Caveats and what remains unconfirmed

- Single cohort (HCP Young Adult, n=960). All intervals are paired split-design intervals over 20 family-batch-grouped folds of the same subjects, not subject-sampling or external-validation intervals.
- The five scale task scores are built from the same seven contrast maps at different Schaefer parcellation scales; they are highly correlated and share subjects, covariates and folds. The 86-contrast score uses all 86 contrast maps at Schaefer-1000 and includes the seven selected maps.
- NNLS weights and intercept are learned on inner-OOF scores inside each outer-training fold only; the outer-test fold never enters feature scaling, alpha tuning, stack weights or the intercept. All scores are rebuilt from raw features, not copied from published per-rep files.
- Per-scale rebuilt scores are validated against the exp11 published replicates; the 86-contrast score is validated against the exp15 reference. Exact agreement checks are reported in validation.
- Schaefer-1000 uses 998 populated parcels (labels 533 and 903 are empty in the public CBIG file); all other scales use all requested parcels.
- Scale stacking compares different atlases of the same task contrasts, not new task information. The 86-contrast score adds contrast maps but is still same-cohort task activation.
- No motion_rest was used; covariates stay age, sex and seven task motions as in exp11-15. The covariate question belongs to the other chat and was not rerun here.
- No cross-cohort or record claim on one cohort; any positive stack result needs fresh-seed and external-cohort validation before a record decision.

**Aggregate JSON:** `experiments/results/exp16_multiatlas_results.json` (also served at `/exp16_multiatlas_results.json`). Contains split-level metrics, paired split-design summaries, per-fold NNLS weights and alpha summaries only; no subject rows, subject IDs, raw data or credentials.

<!-- EXP16MA_NOTE_END -->

<!-- EXP17FS_NOTE_START -->

## Experiment 17 - Fresh-seed validation of the seven-input multi-atlas stack

**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. **Cohort:** n=960 all-7-task-complete HCP Young Adult subjects, same rows as Experiments 11–16. **Headline CV:** 20 fresh family-batch-grouped 10-fold split designs (base 20270103+1000·r; 200 outer folds). **Question:** Experiment 16 found a seven-input nested NNLS stack (five Schaefer task scales + rest block + 86-contrast ridge score) at median r = 0.6725 on the original 20 split seeds. Does it hold on 20 fresh family-batch-grouped split seeds that played no part in Experiments 11–16?

**Protocol.**

- **Fresh seeds:** base 20270103 + 1000·r (20270103–20289103), 10 folds each. Overlap with original exp11–13/15–16 seeds: 0; overlap with exp14 fresh seeds: 0. Same 960 subjects, target and covariates.
- **Base scores:** five Schaefer 7-network task ridge scores (100, 200, 400, 600, 1000 parcels; 700, 1,400, 2,800, 4,200, 6,986 features) rebuilt from exp11 raw matrices with the same row-z, covariates, outer-training residualisation and inner 4-fold alpha tuning; rest block from exp8/exp12 Glasser-360 rest FC (64,620 edges); 86-contrast score from the exp13 all-contrast Schaefer-1000 matrix (85,828 features). Same protocol as exp11–16.
- **Same-fold task baseline:** Schaefer-1000 all-7-task ridge score rebuilt from scratch on the fresh folds (exp11 baseline recipe; original-seed median r = 0.6444).
- **Nested NNLS stacks:** for each fresh outer fold, base scores give inner-OOF predictions on outer-training rows and outer-test predictions from fits on the full outer-training fold. NNLS (non-negative weights, free intercept) is learned on inner-OOF scores inside the outer-training fold only, then applied to outer-test scores. Six-input stack = five scales + rest; seven-input stack = five scales + rest + 86-contrast score (six task scores plus rest). Outer test folds never enter scaling, alpha tuning, weights or intercept.
- **Fold bootstrap:** within each of the 20 fresh split designs, resample its 10 outer folds with replacement (10 draws per design; 200 folds per draw), pool predictions and targets, compute pooled OOF Pearson r; 1,000 draws, RNG seed 20270103. Unstratified 200-fold and split-design median bootstraps are sensitivity checks.
- **No motion_rest and aggregate only:** covariates stay age, sex and seven task motions; no motion_rest was used. Results are aggregate only: split-level metrics, paired deltas, per-fold weights and bootstrap summaries; no subject rows, IDs, raw features or credentials.

### Plain answer and record decision

- **Plain answer:** On 20 new fresh family-batch-grouped split seeds (disjoint from exp11-16), the seven-input nested stack gives median r = 0.6711 [95% CI 0.6608, 0.6775], R² = 0.4494, MAE = 12.05. Against the same-fold task baseline (r = 0.6433): Δr = +0.0280 [+0.0224, +0.0321], improved 20/20, ΔR² = +0.0379, ΔMAE = -0.365. Against the same-fold five-scale + rest stack (r = 0.6497): Δr = +0.0216 [+0.0178, +0.0259], improved 20/20, ΔR² = +0.0285, ΔMAE = -0.247. Both fresh-seed paired intervals exclude zero; the fresh-seed check holds.
- **Record decision:** Record line now uses the seven-input nested stack (five Schaefer task scales + rest block + 86-contrast ridge score) on 20 fresh family-batch-grouped split seeds not used in exp11-16: median r = 0.6711 (95% CI 0.6608–0.6775); same-fold task baseline r = 0.6433 (original exp11 baseline 0.6444); paired Δr = +0.0280 [+0.0224, +0.0321], 20/20 improved; outer-fold bootstrap 95% interval 0.6630–0.6772. Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim.
- **Outer-fold bootstrap:** Outer-fold bootstrap on the fresh seven-input stack: pooled OOF r = 0.6704; 95% interval 0.6630–0.6772 (1,000 stratified draws of the 200 outer folds).
- **Stack weights:** Fresh seven-input stack weights: schaefer100_task median 0.0000, nonzero 0/200; schaefer200_task median 0.0367, nonzero 128/200; schaefer400_task median 0.1008, nonzero 141/200; schaefer600_task median 0.0000, nonzero 22/200; schaefer1000_task median 0.2328, nonzero 183/200; rest_block median 0.1124, nonzero 200/200; full86_contrast median 0.5665, nonzero 200/200. Fresh consistent nonzero scales: schaefer1000_task (exp16 original: schaefer1000_task).
- **Needs from the owner:** No new data or service is needed. The fresh-seed check held, so the record line moves from nested lean 0.649 to the fresh seven-input stack. Record wording must state that it uses one cohort (HCP Young Adult, n=960). If budget remains, an external cohort is the next validation step; no more tuning on these same-cohort scores.

### 1. Fresh scores and stacks (n=960, 20 fresh split designs)

Every model is rebuilt on all 20 fresh family-batch-grouped split designs. 95% CIs are 2.5–97.5 percentiles across the 20 fresh split designs.

| Model | Inputs | r | 95% CI | R² | MAE | Formula high/low | Empirical high/low |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Task baseline: Schaefer-1000 all-7-task ridge score (same-fold) | 1 score (6,986 features) | 0.6433 | [0.6319, 0.6501] | 0.4111 | 12.40 | 62.74% | 72.50% |
| Schaefer-100 task ridge score alone | 1 score (700 features) | 0.6027 | [0.5934, 0.6106] | 0.3625 | 12.97 | 61.80% | 69.95% |
| Schaefer-200 task ridge score alone | 1 score (1,400 features) | 0.6373 | [0.6280, 0.6435] | 0.4047 | 12.47 | 62.60% | 72.24% |
| Schaefer-400 task ridge score alone | 1 score (2,800 features) | 0.6352 | [0.6254, 0.6444] | 0.3990 | 12.50 | 62.55% | 72.45% |
| Schaefer-600 task ridge score alone | 1 score (4,200 features) | 0.6304 | [0.6178, 0.6379] | 0.3920 | 12.59 | 62.44% | 72.34% |
| Rest-block ridge score alone | 1 score (64,620 edges) | 0.4182 | [0.4030, 0.4286] | 0.1742 | 14.75 | 57.87% | 63.59% |
| 86-contrast full task ridge score alone | 1 score (85,828 features) | 0.6529 | [0.6423, 0.6600] | 0.4262 | 12.46 | 62.97% | 71.98% |
| NNLS stack: five Schaefer scales + rest block (6 inputs) | 6 inputs | 0.6497 | [0.6377, 0.6556] | 0.4210 | 12.28 | 62.90% | 72.76% |
| NNLS stack: five scales + 86-contrast score + rest block (7 inputs) | 7 inputs | 0.6711 | [0.6608, 0.6775] | 0.4494 | 12.05 | 63.42% | 73.33% |

### 2. Required fresh-seed comparisons side by side

All deltas are model minus reference over the same 20 fresh split designs; ΔMAE negative means lower error than the reference. 95% ranges are paired intervals across split designs. Improved counts split designs with higher r than the reference.

| Comparison | Reference median r | Stack median r | Δr | 95% interval | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seven-input stack vs same-fold task baseline | 0.6433 | 0.6711 | +0.0280 | [+0.0224, +0.0321] | 20/20 | +0.0379 | -0.365 |
| Seven-input stack vs five-scale + rest stack | 0.6497 | 0.6711 | +0.0216 | [+0.0178, +0.0259] | 20/20 | +0.0285 | -0.247 |
| Six-input five-scale + rest stack vs task baseline (context) | 0.6433 | 0.6497 | +0.0054 | [+0.0033, +0.0091] | 20/20 | +0.0086 | -0.100 |

**Original exp16 seeds and fresh exp17 seeds side by side.**

| Comparison | Seed set | Reference median r | Stack median r | Δr | 95% interval | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seven-input stack vs same-fold task baseline | Original exp16 seeds (20) | 0.6444 | 0.6725 | +0.0283 | [+0.0222, +0.0330] | 20/20 | +0.0387 | -0.347 |
| Seven-input stack vs same-fold task baseline | Fresh exp17 seeds (20) | 0.6433 | 0.6711 | +0.0280 | [+0.0224, +0.0321] | 20/20 | +0.0379 | -0.365 |
| Seven-input stack vs five-scale + rest stack | Original exp16 seeds (20) | 0.6512 | 0.6725 | +0.0209 | [+0.0173, +0.0256] | 20/20 | +0.0275 | -0.243 |
| Seven-input stack vs five-scale + rest stack | Fresh exp17 seeds (20) | 0.6497 | 0.6711 | +0.0216 | [+0.0178, +0.0259] | 20/20 | +0.0285 | -0.247 |

Original seed medians: task baseline 0.6444, five-scale + rest 0.6512, seven-input 0.6725. Fresh seed medians: task baseline 0.6433, five-scale + rest 0.6497, seven-input 0.6711.

### 3. Fresh seven-input stack weights per input and stability

NNLS weights across all 200 fresh outer folds. IQR is 25th–75th percentile across folds. A scale has a consistent nonzero weight if its weight is > 0 in at least 90% of folds and its median weight is at least 0.01. Exp16 original weights are shown beside the fresh weights.

| Input | Fresh median [IQR] | Fresh nonzero folds | Fresh weight >= 0.01 | Exp16 median | Exp16 nonzero folds | Median change |
| --- | --- | --- | --- | --- | --- | --- |
| Schaefer-100 task score | 0.0000 [0.0000, 0.0000] | 0/200 (0%) | 0/200 | 0.0000 | 0/200 (0%) | +0.0000 |
| Schaefer-200 task score | 0.0367 [0.0000, 0.1502] | 128/200 (64%) | 119/200 | 0.0703 | 139/200 (70%) | -0.0336 |
| Schaefer-400 task score | 0.1008 [0.0000, 0.1992] | 141/200 (70%) | 132/200 | 0.0999 | 145/200 (72%) | +0.0009 |
| Schaefer-600 task score | 0.0000 [0.0000, 0.0000] | 22/200 (11%) | 22/200 | 0.0000 | 25/200 (12%) | +0.0000 |
| Schaefer-1000 task score | 0.2328 [0.1410, 0.3889] | 183/200 (92%) | 183/200 | 0.2380 | 190/200 (95%) | -0.0052 |
| Rest block | 0.1124 [0.0793, 0.1419] | 200/200 (100%) | 199/200 | 0.1146 | 200/200 (100%) | -0.0022 |
| 86-contrast ridge score | 0.5665 [0.5296, 0.6157] | 200/200 (100%) | 200/200 | 0.5514 | 200/200 (100%) | +0.0151 |

Fresh seven-input intercept median -17.70 (IQR -19.87 to -16.16); sum of weights median 1.155. Consistent nonzero scales — fresh: schaefer1000_task; exp16 original: schaefer1000_task.

### 4. Outer-fold bootstrap and caveats

**Outer-fold bootstrap (headline stability check):** Within each of the 20 fresh split designs, resample its 10 outer folds with replacement (10 draws per design, 200 folds per draw); pool all resampled outer-fold predictions and targets and compute pooled OOF Pearson r. 1,000 draws, fixed RNG seed. Pooled OOF r on the actual 200 folds = 0.6704; bootstrap median = 0.6704; 95% interval = 0.6630–0.6772. Unstratified sensitivity: 95% interval 0.6629–0.6780. Split-design median bootstrap sensitivity: 0.6690–0.6733.

- Single cohort (HCP Young Adult, n=960). All split-design intervals are paired intervals over 20 fresh family-batch-grouped split designs of the same subjects; the outer-fold bootstrap resamples the 200 outer folds and is not an external-cohort or subject-sampling interval.
- The 20 fresh seeds are new (base 20270103 + 1000*r) and disjoint from original exp11-13/15-16 seeds and exp14 fresh seeds. They are not new subjects or new data.
- The five scale task scores are built from the same seven contrast maps at different Schaefer parcellation scales; the 86-contrast score includes those maps. The seven-input stack is still same-cohort task activation plus rest FC, not a new task or external cohort.
- NNLS weights and intercept are learned on inner-OOF scores inside each outer-training fold only; outer-test folds never enter feature scaling, alpha tuning, stack weights or the intercept. All fresh base scores were rebuilt from raw matrices on the fresh folds, not copied from exp16.
- The outer-fold bootstrap pools resampled outer folds; because the same subjects appear in different split designs, it measures fold-level stability and is not a subject-level confidence interval.
- No motion_rest was used; covariates stay age, sex and seven task motions as in exp11-16. The covariate question belongs to the other chat and was not rerun here.
- No cross-cohort claim. If the record is set, it is a within-cohort record line and states that it uses one cohort.

**Aggregate JSON:** `experiments/results/exp17_freshseeds_results.json` (also served at `/exp17_freshseeds_results.json`). Contains split-level metrics, paired split-design summaries, per-fold NNLS weights, bootstrap summaries and alpha summaries only; no subject rows, subject IDs, raw data or credentials.

<!-- EXP17FS_NOTE_END -->

## Experiment 13 - Exact S3 rest FC re-extraction on the all-7-task Schaefer-200 task stack

**Date:** 2027-01-01. **Status:** complete. **Cohort:** same 960 HCP Young Adults as Experiments 10 and 12. **Target:** CogTotalComp_AgeAdj. **Outer CV:** 20 family-batch-grouped 10-fold split designs (whole family-disjoint batches per fold), seeds 20261231 + 1000×rep. **No subject rows, matrices or credentials are committed.**

**Question.** Experiment 12 found that NNLS stacking of the task-stack score and a rest-only score improved median r by +0.0199 over the 0.6391 task-only reference, but the rest FC came from a public release with an extra 0.009–0.08 Hz bandpass. Experiment 13 re-extracts rest FC for the same 960 subjects straight from HCP S3 with the exact Experiment 11 pipeline and repeats the full Experiment 12 protocol.

**Rest extraction.** Four MSMAll ICA-FIX resting runs (`rfMRI_REST{1,2}_{LR,RL}_Atlas_MSMAll_hp2000_clean.dtseries.nii`) were streamed directly from HCP open-access S3 with HTTP Range requests over the 59,412 cortical grayordinates (about 285 MB per run instead of the 439 MB full file); raw runs were processed in chunks and discarded. Parcel means used the same cached Schaefer-200 matrix and label-0 fill as Experiment 12; each run's Pearson r was clipped to ±0.9999, Fisher-z transformed, averaged over the four runs and reduced to the upper triangle (19,900 edges). No extra bandpass filter. Run counts: 4 run(s): 960. Only one 19,900-edge vector per subject is cached outside git in `~/hcp_cache/exp13`.

**Validation.** Compared with the Experiment 12 public bandpassed release on the same 960 subjects: aggregate edge Pearson r = 0.9523, per-subject median r = 0.9550, mean |edge difference| = 0.1084; mean Fisher-z 0.2279 exact S3 vs 0.3166 public bandpassed. Streaming check against full-file nibabel extraction on 2 subjects: edge Pearson r = 1.00000000, max |edge difference| = 0.000000.

**Protocol.** Identical to Experiment 12: same 7 task activation blocks (1,400 features), same structural block (617 features), same covariates (age, sex, 7 task motion summaries), same nested alpha tuning, blend calibration and NNLS fitting inside outer-training folds only, same 20 family-batch-grouped 10-fold split designs. Three rest forms — (a) plain feature concat, (b) per-block ridge scores blended (7 task base scores + rest score, nested convex blend with slope/intercept calibration), (c) NNLS stack of task-stack score + rest-only score with intercept — plus rest-only reverse check on the same rows and one structural block on the winning form.

**Reference reproduction.** Exp 10 published all-7-task Schaefer-200 family-batch reference (n=960): median r = 0.6391; Exp 13 task-only reference on the same 960 rows: median r = 0.6391 (95% split-design range 0.6243 to 0.6431); Δr vs Exp 10 = +0.000000. Same 960-subject cohort as Experiment 12 and Experiment 10 (all 7 task families complete, finite CogTotalComp_AgeAdj, all four rest runs); task-only reference recomputed on the same rows with the Experiment 10 protocol and reproduces the published reference.

### Table 1 — Task-only reference, rest forms, reverse check and structural add-on (medians over 20 family-batch-grouped split designs)

95% range is the 2.5–97.5 percentile across the 20 split designs (split-design spread, not a subject-sampling CI). Formula high/low accuracy = 50% + arcsin(r)/π computed from each split's r; empirical high/low uses the fold-training median threshold.

| Model | Features | median r (95% split-design range) | R² | MAE | high/low formula | high/low empirical |
|---|---:|---:|---:|---:|---:|---:|
| All-7-task stack (reference, Schaefer-200 ridge concat) | 1,400 | 0.6391 (0.6243 to 0.6431) | 0.4070 | 12.46 | 62.65% | 72.50% |
| Rest-only on same 960 rows (reverse check) | 19,900 | 0.4895 (0.4826 to 0.5015) | 0.2319 | 14.20 | 59.33% | 66.72% |
| Form (a) plain feature concat: task stack + rest edges | 21,300 | 0.6024 (0.5962 to 0.6144) | 0.3628 | 12.98 | 61.79% | 70.10% |
| Form (b) per-block ridge scores blended | 21,300 | 0.6144 (0.6097 to 0.6217) | 0.3770 | 12.69 | 62.07% | 70.52% |
| Form (c) NNLS stack: task score + rest score | 21,300 | 0.6588 (0.6489 to 0.6653) | 0.4338 | 12.19 | 63.12% | 72.40% |
| Winning rest+task form + structural block | 21,917 | 0.6588 (0.6489 to 0.6653) | 0.4338 | 12.19 | 63.12% | 72.34% |

### Table 2 — Paired comparisons across the 20 split designs

Positive Δr/ΔR²/Δ high-low means the second named model is higher/better; negative ΔMAE means lower error. Paired by identical split design.

| Contrast (B − A) | paired designs | median Δr | 95% split-design interval Δr | B better | median ΔR² (95% range) | median ΔMAE (95% range) | Δ high/low formula (95% range) | Δ high/low empirical (95% range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Form (a) concat − task-only reference | 20 | -0.0345 | -0.0437 to -0.0228 | 0/20 | -0.0417 (-0.0530 to -0.0268) | +0.497 (+0.330 to +0.602) | -0.80 (-1.01 to -0.53) | -2.08 (-3.40 to -0.83) |
| Form (b) per-block blend − task-only reference | 20 | -0.0224 | -0.0279 to -0.0110 | 0/20 | -0.0273 (-0.0346 to -0.0121) | +0.214 (+0.059 to +0.303) | -0.53 (-0.65 to -0.26) | -1.77 (-3.09 to -0.52) |
| Form (c) NNLS stack − task-only reference | 20 | +0.0210 | +0.0176 to +0.0246 | 20/20 | +0.0283 (+0.0236 to +0.0333) | -0.279 (-0.332 to -0.228) | +0.50 (+0.42 to +0.58) | +0.10 (-1.10 to +1.05) |
| Rest-only − task-only reference (reverse check) | 20 | -0.1474 | -0.1563 to -0.1339 | 0/20 | -0.1725 (-0.1833 to -0.1557) | +1.731 (+1.540 to +1.820) | -3.26 (-3.46 to -2.97) | -5.78 (-7.46 to -4.42) |
| Winning form + structural − task-only reference | 20 | +0.0209 | +0.0174 to +0.0246 | 20/20 | +0.0283 (+0.0233 to +0.0333) | -0.279 (-0.332 to -0.221) | +0.50 (+0.42 to +0.58) | +0.10 (-1.15 to +1.00) |
| Winning form + structural − winning form | 20 | +0.0000 | -0.0008 to +0.0000 | 0/20 | +0.0000 (-0.0010 to +0.0000) | +0.000 (+0.000 to +0.011) | +0.00 (-0.02 to +0.00) | +0.00 (-0.10 to +0.00) |

### Table 3 — Blend and NNLS weights (mean over 200 outer folds)

- **Form (b) per-block ridge scores blended mean weights:** wm 0.459, relational 0.051, social 0.004, motor 0.003, language 0.216, emotion 0.004, gambling 0.006, rest 0.257.
- **Form (b) per-block ridge scores blended calibration (mean slope/intercept):** 1.422 / -48.250.
- **Form (c) NNLS stack: task score + rest score mean weights:** task_stack 0.797, rest 0.362.
- **Form (c) NNLS stack: task score + rest score mean intercept:** -18.140.
- **Winning rest+task form + structural block mean weights:** task_stack 0.796, rest 0.361, structural 0.002.
- **Winning rest+task form + structural block mean intercept:** -18.256.

### Plain reading

- **Did the NNLS gain survive?** NNLS gain survives on exact S3 hp2000_clean rest FC: paired delta r = +0.0210 (95% interval +0.0176 to +0.0246, 20/20 designs better) vs Exp 12 public-release +0.0199; change +0.0011.
- **Rest on top of the task stack:** Rest does not uniformly help or hurt; the result depends on how it is combined with the task stack. Form (a) concat -0.0345 r (95% interval -0.0437 to -0.0228, better in 0/20 designs); Form (b) per-block calibrated blend -0.0224 r (95% interval -0.0279 to -0.0110, better in 0/20 designs); Form (c) NNLS stack +0.0210 r (95% interval +0.0176 to +0.0246, better in 20/20 designs). All three paired intervals exclude zero. Winner form: `nnls_task_rest` (median r = 0.6588).
- **Form (a) concat vs task-only:** paired median Δr = -0.0345 (95% split-design interval -0.0437 to -0.0228); lower in 0/20 split designs; interval excludes zero; ΔR² = -0.0417, ΔMAE = +0.497, Δ high/low formula = -0.80 points, Δ high/low empirical = -2.08 points.
- **Form (b) per-block blend vs task-only:** paired median Δr = -0.0224 (95% split-design interval -0.0279 to -0.0110); lower in 0/20 split designs; interval excludes zero; ΔR² = -0.0273, ΔMAE = +0.214, Δ high/low formula = -0.53 points, Δ high/low empirical = -1.77 points.
- **Form (c) NNLS task+rest vs task-only:** paired median Δr = +0.0210 (95% split-design interval +0.0176 to +0.0246); higher in 20/20 split designs; interval excludes zero; ΔR² = +0.0283, ΔMAE = -0.279, Δ high/low formula = +0.50 points, Δ high/low empirical = +0.10 points.
- **Rest-only reverse check:** median r = 0.4895 vs task-only 0.6391; **Rest-only vs task-only:** paired median Δr = -0.1474 (95% split-design interval -0.1563 to -0.1339); lower in 0/20 split designs; interval excludes zero; ΔR² = -0.1725, ΔMAE = +1.731, Δ high/low formula = -3.26 points, Δ high/low empirical = -5.78 points.
- **Structural add-on to winning form:** winner+structural median r = 0.6588; **Winning form + structural vs winning form:** paired median Δr = +0.0000 (95% split-design interval -0.0008 to +0.0000); lower in 0/20 split designs; interval includes zero; ΔR² = +0.0000, ΔMAE = +0.000, Δ high/low formula = +0.00 points, Δ high/low empirical = +0.00 points. **Winning form + structural vs task-only:** paired median Δr = +0.0209 (95% split-design interval +0.0174 to +0.0246); higher in 20/20 split designs; interval excludes zero; ΔR² = +0.0283, ΔMAE = -0.279, Δ high/low formula = +0.50 points, Δ high/low empirical = +0.10 points.
- **Interval check:** any rest form interval excluding zero = True; per form {'concat': True, 'blend': True, 'nnls': True}. Structural add-on interval excluding zero = False.
- **Exp 12 vs Exp 13 medians:** Exp 12 public-bandpassed release medians: rest-only 0.4898, concat 0.5938, blend 0.6141, NNLS 0.6577, structural-on-winner 0.6577. Exp 13 exact-S3 medians: rest-only 0.4895, concat 0.6024, blend 0.6144, NNLS 0.6588, structural-on-winner 0.6588.
- **Hero statistic:** the 0.6444 Exp 11 primary was held until this re-extraction; the NNLS gain survived (survived = True). Concurrent Experiments 14–17 have since advanced the site record hero to 0.6711 (Exp 17 seven-input stack), so this pass keeps the higher record and adds the Exp 13 exact-S3 result as a hero stat card and section.
- **No record claim:** one HCP-YA cohort only, no external replication; results are not a record.

### What is confirmed and what is still unconfirmed

- Row set: same 960 subjects as Experiments 10 and 12 (990 all-7-task-complete in the 1,079 rest cohort; 30 excluded for fewer than four rest runs). Exp 10's subject list is not stored; the match is verified by exact reproduction of the 0.6391 task-only reference.
- Rest FC is now extracted from raw HCP S3 MSMAll ICA-FIX hp2000_clean dtseries with the exact Experiment 11 pipeline at Schaefer-200 and no extra bandpass; this removes the Experiment 12 public-release bandpass caveat. Validation against the public bandpassed release and against full-file nibabel extraction is recorded in meta.rest_source.
- Rest run counts in the exact S3 extraction are recorded in meta.rest_source.run_counts; all available runs were averaged in Fisher-z.
- One HCP Young Adult cohort only; no external replication. No record claim is made.
- Exact leave-one-family-out / twin-pair validation: HCP Pedigree_ID is restricted; the public 20 family-disjoint batches are a proxy.
- The 20 split designs share the same subjects and the same 20 family batches; the 95% ranges measure split-design spread, not sampling uncertainty across people.
- Structural block is the Experiment 8 structural recipe remapped to Schaefer-200 parcels, not the original Glasser-360 structural block; only one structural recipe was tested.
- Rest-only reverse check uses the task-stack covariate set (age, sex, 7 task motion summaries), so it isolates feature-block differences under identical covariates; it is not the Experiment 11 rest model (which used rest motion).
- All rest block edges were z-scored per subject like the task blocks, and only ridge-based models were tested; elastic net, kernel ridge, nonlinear models and diffusion blocks were not tested here.

#### Artifacts

- Scripts: `experiments/exp13_hcp_rest_s3/exp13_common.py`, `extract_exp13.py`, `run_exp13.py`, `aggregate_exp13.py`, `site_update_exp13.py`, `notebook_update_exp13.py`.
- Results JSON (aggregate only): `experiments/results/exp13_results.json`.
- Site: `site/public/index.html` (Experiment 13 section, tables and paired comparisons); JSON copy in `site/public/exp13_results.json`.
- Runtime data and matrices stay in `~/hcp_cache/exp13` outside the repository.

## Queue update after Experiment 13

- **Experiment 13 — Exact S3 rest FC re-extraction (complete).** n=960, 20 family-batch-grouped 10-fold split designs, exact Experiment 11 S3 pipeline at Schaefer-200 (no extra bandpass). Task-only reference median r = 0.6391; winner (nnls_task_rest) median r = 0.6588; NNLS Δr vs task-only = +0.0210 (95% interval +0.0176 to +0.0246, 20/20 better); concat -0.0345, blend -0.0224; rest-only r = 0.4895; structural add-on Δr vs winner = +0.0000. NNLS gain survives on exact S3 hp2000_clean rest FC: paired delta r = +0.0210 (95% interval +0.0176 to +0.0246, 20/20 designs better) vs Exp 12 public-release +0.0199; change +0.0011. Single cohort only; no record claim.

<!-- EXP18EX_NOTE_START -->
## Experiment 18 - External-cohort transfer check on ABIDE II

**Date:** 2027-01-01. **Status:** complete. **Question:** does the HCP rest-only model with the exp11 recipe transfer to an independent cohort (ABIDE II) with no refitting, and how much of the change is cohort shift? **Training cohort:** HCP Young Adult, n=996 with paired 4-run rest FC and Glasser-360 thickness (the exp11 n=1,079 rest matrix was not retained in this workspace; same exp11 recipe and target). **External cohort:** ABIDE II DCAN derivatives, n=866, 16 sites, 360 Glasser cortical parcels. **Record line:** unchanged (external check only). **Aggregate-only JSON:** `experiments/results/exp18_external_results.json`.

### Plain answer

- **Does the signal transfer?** No clear resting-signal transfer: cross-cohort z-form r = 0.0576 (subject-bootstrap 95% CI -0.0143 to 0.1296 includes zero), versus within-ABIDE site-held-out median r = 0.3330; gap -0.2754.
- **Honest comparison:** Use the Z-standardised within-cohort form for R² and MAE because HCP CogTotalComp_AgeAdj and ABIDE FIQ use different IQ scales and cohort means/SDs. Both forms give the same r = 0.0576, so the transfer answer does not depend on the form. The raw form shows poor absolute calibration (predicted mean 101.51 vs true ABIDE mean 110.61 FIQ points).
- **Record line:** Unchanged. Experiment 18 is an external transfer check and does not set or alter the hero record line.
- **Needs from the owner:** No new data or action needed for this check. The result is one external cohort with mismatched HCP vs ABIDE preprocessing; if stronger transfer is wanted, the next step is harmonised resting preprocessing or site-level calibration, not another same-cohort record claim.

### Protocol

- **HCP rest model:** Glasser MMP1.0 360 cortical parcels, 64,620 edges; target CogTotalComp_AgeAdj (mean 114.00, SD 20.22); covariates age, sex, motion_rest. Subject edge z-scoring, training-fold covariate residualisation of edges and target, training standardisation, ridge alpha tuned by inner 4-fold subject-unique CV (MSE; alphas 0.01..100000; selected alpha raw=100000, z=100000), covariate add-back. Training n=996 because the retained HCP cache has 996 subjects with complete 4-run rest FC and paired thickness.
- **ABIDE II:** public fcp-indi DCAN derivatives (no private key needed). Phenotype handling follows the earlier ABIDE pipeline: FIQ > 50, age present, baseline-preferred scan, at least 100 frames, fewer than 20 flat ROIs, motion mask available. HCP2016FreeSurferSubcortical has 379 ROIs (180 right cortical, 180 left cortical, 19 subcortical); the 360 cortical parcels were reordered by parcel name to the HCP Glasser feature order, and 19 subcortical ROIs excluded. Covariates were matched to the HCP transferable set (age, sex, mean FD proxy); autism diagnosis was not used because HCP has no diagnosis variable. HCP covariate means/SDs, feature residualisation and feature standardisation were fixed from HCP training and applied to ABIDE with no refitting.
- **Within-ABIDE reference:** same 360 cortical edges and exp11 recipe (age, sex, mean FD; no diagnosis), 20 random site-grouped 6-fold outer designs (whole sites held out) with inner 4-fold site-grouped alpha tuning. Earlier exp2 anchor 0.3902 used 379 ROIs and included autism diagnosis, so it is not the like-for-like reference here.
- **IQ forms:** quantified IQ = train HCP on raw CogTotalComp_AgeAdj and evaluate raw ABIDE FIQ in IQ points; Z within cohort = z-score target within each cohort (HCP mean/SD for training, ABIDE mean/SD for evaluation). The Z form is the honest comparison for R²/MAE; Pearson r is invariant to linear target rescaling.
- **Bootstrap:** 1,000 subject resamples of the ABIDE evaluation cohort, fixed seed 20270104; 2.5–97.5 percentile intervals for r, R² and MAE. This is subject-sampling uncertainty for the evaluation cohort, not HCP training or scanner uncertainty.

### 1. Cross-cohort HCP → ABIDE rest-only model (no refitting)

n = 866 ABIDE subjects, 16 sites. Target mean/SD: HCP 114.00/20.22; ABIDE 110.61/15.16. Predicted mean/SD on ABIDE raw scale: 101.51/4.80; calibration slope (FIQ on prediction) 0.182. The HCP model predicts a narrow HCP-scale range.

| Form | n | r | Bootstrap 95% CI r | R² | Bootstrap 95% CI R² | MAE | Bootstrap 95% CI MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Quantified IQ (raw HCP → raw ABIDE FIQ) | 866 | 0.0576 | [-0.0143, 0.1296] | -0.4244 | [-0.5401, -0.3196] | 14.73 FIQ points | [14.00 to 15.41] |
| Z-standardised within cohort (honest form) | 866 | 0.0576 | [-0.0143, 0.1296] | -0.4102 | [-0.5252, -0.3094] | 0.971 ABIDE SD | [0.923 to 1.015] |

Z-form point values: r = 0.0576, R² = -0.4102, MAE = 0.971 ABIDE SD (1 SD = 15.16 FIQ points). Raw-form MAE is in FIQ points. The cross-cohort r bootstrap interval includes zero.

### 2. Within-ABIDE reference: same features, site-held-out folds

n = 866, 16 sites, 360 cortical edges. 20 random site-grouped 6-fold designs; whole sites held out in each outer fold; inner 4-fold alpha tuning also holds out whole sites. Intervals below are 2.5–97.5 percentiles across the 20 split designs, not a subject bootstrap.

| Form | Median r [95% split interval] | R² [95% split interval] | MAE [95% split interval] |
| --- | --- | --- | --- |
| Quantified IQ (raw FIQ) | 0.3330 [0.3029, 0.3607] | 0.1007 [0.0761, 0.1253] | 11.401 [11.241, 11.547] FIQ points |
| Z-standardised within ABIDE | 0.3330 [0.3029, 0.3607] | 0.1007 [0.0761, 0.1253] | 0.752 [0.742, 0.762] ABIDE SD |

**Drop from cohort shift:** cross-cohort Z-form r = 0.0576 vs within-ABIDE median r = 0.3330 (gap -0.2754); cross-cohort Z R² = -0.4102 vs within-ABIDE Z R² = 0.1007. The same recipe works inside ABIDE (r = 0.3330), so the loss is cohort shift and preprocessing/covariate mismatch, not an absent ABIDE signal or a broken model recipe.

### 3. Overlapping HCP blocks: rest FC + cortical thickness stack

ABIDE II DCAN has resting-state ROI timeseries in the HCP2016 atlas (360 cortical Glasser parcels match the HCP rest block) and fsLR32k cortical thickness parcellated with the same 360 Glasser parcel matrix. It has no task contrast maps, diffusion connectomes, surface area, myelin or subcortical volumes. The exp12 best four-block stack (task + structural + diffusion + rest, r = 0.6478) therefore cannot be applied; rest FC + thickness is the best stack built from overlapping blocks.

HCP stack trained on n=996: rest block OOF r = 0.4144, thickness block OOF r = 0.2767; NNLS weights rest 0.9485, thickness 0.1291, intercept -8.905 (weights fitted on HCP out-of-fold block scores only; descriptive HCP OOF stack r = 0.4153, not an independent test). Final HCP block models were applied to ABIDE n=866 with no refitting.

| Model | r [bootstrap 95% CI r] | Raw FIQ R² / MAE | Z-form R² / MAE | Z r bootstrap 95% CI |
| --- | --- | --- | --- | --- |
| Rest FC alone (Glasser-360) | 0.0576 [-0.0143, 0.1296] | -0.4244 / 14.73 | -0.4102 / 0.971 | [-0.0143, 0.1296] |
| Cortical thickness alone (Glasser-360) | 0.0699 [-0.0014, 0.1398] | -0.1265 / 12.76 | -0.0816 / 0.825 | [-0.0014, 0.1398] |
| HCP NNLS stack: rest FC + thickness | 0.0625 [-0.0085, 0.1314] | -0.4175 / 14.65 | -0.4019 / 0.967 | [-0.0085, 0.1314] |

All bootstrap r intervals include zero. The stack Z-form r = 0.0625 [-0.0085, 0.1314] and thickness-only r = 0.0699 [-0.0014, 0.1398]; the stack does not rescue cross-cohort transfer.

### 4. Caveats

- HCP model trained on the 996-subject exp8 complete-4-run cohort; the exp11 n=1,079 rest matrix was not retained in this workspace. Recipe and target are the exp11 recipe; HCP rest-only CV was not rerun here.
- HCP rest features use MSMAll ICA-FIX cleaned timeseries (no GSR); ABIDE II DCAN filtered ROI timeseries use a different preprocessing stream and a motion proxy (remaining-frame mean FD at 0.5 mm), so cohort shift includes preprocessing and covariate-scale shift beyond scanner/site.
- ABIDE within-ABIDE reference excludes autism diagnosis to match the transferable HCP covariate set; earlier exp2 full-379-ROI reference with diagnosis was 0.3902.
- ABIDE II DCAN has no task contrast maps, diffusion connectomes, surface area, myelin or subcortical volumes; only resting FC (360 cortical parcels) and cortical thickness overlap the HCP blocks. The exp12 best four-block stack cannot be transferred; rest + thickness is the best transferable two-block stack.
- Thickness parcellation uses the HCP-MMP 360 cortical averaging matrix on the fsLR32k dscalar; both cohorts are single-cohort structural features and require matching HCP/ABIDE thickness preprocessing differences.
- Subject-bootstrap intervals resample ABIDE subjects and measure subject-sampling uncertainty of the cross-cohort evaluation; they do not include HCP training-sample uncertainty or scanner/site sampling uncertainty.

**Aggregate JSON:** `experiments/results/exp18_external_results.json` (also served at `/exp18_external_results.json`). Contains aggregate metrics, bootstrap intervals, block weights and protocol metadata only; no subject rows, subject IDs, raw features or credentials.

<!-- EXP18EX_NOTE_END -->

<!-- EXP19TR_NOTE_START -->
## Experiment 19 - Transfer fixes in order: harmonisation, scalar calibration, bandpassed public HCP release

**Date:** 2027-01-01. **Status:** complete. **Question:** can the exp18 HCP → ABIDE II transfer failure be fixed, in order, by (1) feature-wise site/cohort harmonisation, (2) one scalar calibration fitted on ABIDE training folds only, or (3) swapping the HCP rest source to the public bandpassed release and rerunning the same three models? **Reference:** within-ABIDE site-held-out ceiling r = 0.3330, not HCP 0.6711. **Record line:** unchanged. **Aggregate-only JSON:** `experiments/results/exp19_transfer_results.json`.

### Plain answer

- **What was found:** None of the three attempts met the predeclared operational bar (r >= 0.20 with bootstrap CI lower bound > 0). Attempt 1 harmonisation gave r = 0.0527 [-0.0185, 0.1242] (CI includes zero); attempt 2 scalar calibration gave r = -0.0766 [-0.1440, -0.0054]. Attempt 3 (bandpassed public HCP release + matched ABIDE Schaefer-200) improved rest-only to r = 0.1831 [0.1235, 0.2446], the first interval to exclude zero, but it is below the predeclared r >= 0.20 bar, its Z R² is still negative (-0.0557), and it is below the within-ABIDE ceiling 0.3330 (matched Schaefer-200 ceiling 0.2663); thickness-only r = 0.0699, rest+thickness stack r = 0.1809, calibrated rest-only r = 0.1414. So the parcel-mismatch fix recovers a modest positive ranking signal but does not reach the bar. The record is within cohort only and needs a harmonised external cohort to mean more.
- **Record line:** The hero record line is unchanged (Exp 17 seven-input nested stack on 20 fresh seeds). The record remains within cohort only; it needs a harmonised external cohort to mean more.
- **Needs from the owner:** A harmonised external cohort with resting preprocessing matched to HCP (or a genuinely matched bandpassed HCP/ABIDE feature release) is needed before an external-validity claim can be made. Also note the exp7/exp8 Glasser parcel-matrix indexing bug found during step 3: fix or regenerate Glasser-360 features generated through the exp7 parcel_matrix path (exp7/exp8/exp10 and the exp18 thickness block) if any of those results are to be built on further; exp9/exp11-13 Schaefer matrices are label-based and unaffected.

### Protocol

- **Reference ceiling:** within-ABIDE site-held-out median r = 0.3330 [0.3029, 0.3607], raw FIQ R² median 0.1007, MAE 11.40 FIQ points; Z R² 0.1007, MAE 0.752 SD. Every attempt is judged against this ceiling, not against the HCP within-cohort 0.6711.
- **Operational bar:** Clear transfer judged against the within-ABIDE 0.3330 reference: point r >= 0.20 (at least 60% of the within-ABIDE ceiling) and subject-bootstrap 95% CI lower bound > 0. This is a transparent working threshold.
- **Attempt 1 — feature harmonisation:** subject row-z (exp11 recipe), then every rest edge was centred and scaled inside each ABIDE site using that whole site's mean/SD (including the held-out site's own subjects; no target), and inside the whole HCP cohort the same way before ridge weights were learned. Age/sex/FD covariates, no ABIDE refitting.
- **Attempt 2 — scalar calibration:** one slope and intercept fitted on ABIDE training folds only, applied to the held-out site. Primary is leave-one-site-out calibration (other 15 sites). **Legitimate under site-held-out folds: yes** — held-out site targets never enter slope/intercept; it changes the question from zero-shot HCP transfer to labelled ABIDE multi-site calibration. 20 random site-grouped 6-fold designs are a sensitivity check.
- **Attempt 3 — bandpassed public HCP release:** public LLNL/UCSD bandpassed HCP-YA release (Schaefer-200, non-GSR, 0.009–0.08 Hz; 19,900 edges). ABIDE rest features were recomputed on the same Schaefer-200 parcels from the DCAN desc-filtered dense resting timeseries. Harmonisation and scalar calibration kept; rest-only, thickness-only and rest+thickness NNLS stack rerun.

### 1–3. Attempts with the within-ABIDE ceiling beside every one

| Attempt / model (Z form) | n | r [bootstrap 95% CI] | R² | MAE | Within-ABIDE ceiling r | Gap |
| --- | --- | --- | --- | --- | --- | --- |
| attempt_1_feature_harmonisation | 866 | 0.0527 [-0.0185, 0.1242] | -0.0544 | 0.818 SD | 0.3330 | -0.2803 |
| attempt_2_scalar_calibration | 866 | -0.0766 [-0.1440, -0.0054] | -0.0142 | 0.796 SD | 0.3330 | -0.4096 |
| attempt_3_bandpassed_rest_only | 866 | 0.1831 [0.1235, 0.2446] | -0.0557 | 0.810 SD | 0.3330 | -0.1500 |
| attempt_3_bandpassed_thickness_only | 866 | 0.0699 [-0.0014, 0.1398] | -0.0816 | 0.825 SD | 0.3330 | -0.2631 |
| attempt_3_bandpassed_rest_plus_thickness | 866 | 0.1809 [0.1214, 0.2449] | -0.0355 | 0.803 SD | 0.3330 | -0.1522 |

Bootstrap: 1,000 subject resamples of ABIDE, fixed seed. The Z form is the honest cross-cohort comparison for R²/MAE; raw r is the same.

**Attempt 1:** Z r = 0.0527 [-0.0185, 0.1242], R² = -0.0544 [-0.0983, -0.0155], MAE = 0.818 [0.778, 0.858] SD; raw r = 0.0527, R² = -0.0504, MAE = 12.31. Gap vs ceiling -0.2803. Works: **no**.

**Attempt 2 (LOSO calibrated):** Z r = -0.0766 [-0.1440, -0.0054], R² = -0.0142 [-0.0255, -0.0057], MAE = 0.796 [0.757, 0.834] SD; raw r = -0.0766, R² = -0.0142, MAE = 12.06. 20 site-grouped 6-fold sensitivity median r = -0.0727 [-0.1087, -0.0396]. Gap vs ceiling -0.4096. Legitimate under site-held-out folds: yes. Works: **no**.

**Attempt 3 sources:** LLNL/UCSD Derived Products from HCP-YA fMRI, Connectomes for Schaefer 200 (non-GSR), DOI 10.6075/J0C24WMW; 0.009-0.08 Hz bandpass, MSMAll ICA-FIX; per-run r clip +/-0.9999, Fisher-z, mean over runs, upper triangle 19,900 edges. ABIDE: ABIDE II DCAN task-rest_bold_desc-filtered_timeseries.dtseries.nii parcellated with the same Schaefer-2018 200-parcel matrix on the 59,412 cortical grayordinates; clip +/-0.999999, Fisher-z, upper triangle 19,900 edges.

**Bug found during step 3:** The HCP exact-S3 exp8 rest matrix used a Glasser parcel matrix that paired parcel labels with the wrong vertex columns; the ABIDE HCP2016 ptseries was correctly parcellated by the DCAN atlas. This is a feature-definition mismatch in exp18, separate from cohort shift. The public bandpassed release has correct Schaefer-200 parcels and matched ABIDE features were computed for this attempt.

**Matched within-ABIDE ceiling (Schaefer-200, 20 designs):** median r = 0.2663 [0.2435, 0.2966], R² 0.0523, raw MAE 11.75. The primary comparison remains the requested 0.3330 reference.

| Model | n | r [bootstrap 95% CI] | Z R² / MAE | Raw r / R² / MAE | Within-ABIDE ceiling r | Gap |
| --- | --- | --- | --- | --- | --- | --- |
| Rest only (bandpassed public HCP + matched ABIDE) | 866 | 0.1831 [0.1235, 0.2446] | -0.0557 / 0.810 SD | 0.1831 / -0.1550 / 12.82 | 0.3330 | -0.1500 |
| Cortical thickness only (exp18 block) | 866 | 0.0699 [-0.0014, 0.1398] | -0.0816 / 0.825 SD | 0.0699 / -0.1265 / 12.76 | 0.3330 | -0.2631 |
| Rest + thickness NNLS stack | 866 | 0.1809 [0.1214, 0.2449] | -0.0355 / 0.803 SD | 0.1809 / -0.0972 / 12.52 | 0.3330 | -0.1522 |

Step-3 calibrated rest-only Z r = 0.1414 [0.0804, 0.2040]; works: **no**. HCP NNLS weights: rest 0.7960, thickness 0.2757, intercept -8.232.

### Per-site r for the best attempt

Best attempt by Z-form point r: **attempt_3_bandpassed_public_release / bandpassed_schaefer200_rest_only** (r = 0.1831, bootstrap 95% CI [0.1235, 0.2446]). public LLNL/UCSD bandpassed HCP Schaefer-200 rest + ABIDE DCAN dense timeseries parcellated with matched Schaefer-200; subject row-z then whole-cohort/whole-site feature standardisation; ridge; no calibration. Positive sites: 15/16; among sites with n ≥ 10: 14/15 positive; UCLA_1 has n = 2 and is not interpretable.

| ABIDE site | n | r | Stable sample |
| --- | --- | --- | --- |
| ABIDEII-UCLA_1 | 2 | 1.0000 | no (n < 10) |
| ABIDEII-NYU_2 | 27 | 0.3579 | yes |
| ABIDEII-IP_1 | 20 | 0.3455 | yes |
| ABIDEII-OHSU_1 | 93 | 0.3242 | yes |
| ABIDEII-USM_1 | 27 | 0.3088 | yes |
| ABIDEII-GU_1 | 70 | 0.3029 | yes |
| ABIDEII-BNI_1 | 55 | 0.3020 | yes |
| ABIDEII-OILH_2 | 54 | 0.2254 | yes |
| ABIDEII-NYU_1 | 75 | 0.2112 | yes |
| ABIDEII-ETH_1 | 37 | 0.2003 | yes |
| ABIDEII-SDSU_1 | 56 | 0.1629 | yes |
| ABIDEII-TCD_1 | 42 | 0.1490 | yes |
| ABIDEII-KKI_1 | 210 | 0.1229 | yes |
| ABIDEII-IU_1 | 38 | 0.0882 | yes |
| ABIDEII-KUL_3 | 28 | 0.0525 | yes |
| ABIDEII-UCD_1 | 32 | -0.0412 | yes |

All ABIDE sites in step 3 share the same DCAN desc-filtered dense resting timeseries pipeline and the same Schaefer-2018 200-parcel 7-network parcellation; the only site-specific step is the feature-wise site mean/SD standardisation. Site labels are the 16 ABIDE II acquisition sites; scanner/vendor metadata was not in the cached cohort.

### Caveats

- The within-ABIDE ceiling used for comparison is the exp18 site-held-out median r = 0.3330 (360 Glasser edges, same exp11 recipe and covariates). For step 3, a matched within-ABIDE ceiling was recomputed on the same Schaefer-200 features and is reported beside it; step 3 is judged against the 0.3330 reference as requested.
- Scalar calibration is legitimate under site-held-out folds because the held-out site's targets never enter the slope or intercept; it is fitted only on the other ABIDE sites. It changes the question from zero-shot HCP transfer to labelled ABIDE multi-site calibration.
- Bug found during step 3: the exp7 parcel_matrix() used by exp8/exp10/exp18 pairs parcel labels with vertex columns in concatenated-parcel order, so the 360 Glasser HCP rest parcels were not the anatomical Glasser parcels. The ABIDE HCP2016 ptseries is correctly parcellated by the DCAN atlas and reordered by parcel name, so exp18 rest transfer compared mismatched parcel definitions. The public bandpassed release uses correct Schaefer-200 parcels and step-3 ABIDE features were computed from dense series with the correctly labelled Schaefer-200 matrix. The exp18 thickness block used the same Glasser matrix in both cohorts; step-3 thickness/stack results keep that block unchanged as a control. exp9/exp11-13 Schaefer matrices are label-based and unaffected.
- The public LLNL/UCSD bandpassed HCP release is Schaefer-200 only (no Glasser-360). ABIDE dense resting timeseries are the DCAN desc-filtered dtseries; the two pipelines are not byte-identical, so step 3 tests matched parcellation plus closer bandpass, not identical preprocessing.
- HCP training uses the 996-subject complete-4-run exp8 cohort; the exp11 n=1,079 rest matrix was not retained. Subject bootstrap resamples ABIDE subjects and covers evaluation sampling uncertainty only, not HCP training or scanner uncertainty.
- Per-site r values on very small sites (n < 10) are unstable and flagged; UCLA_1 has n=2 in the exp18 cache and its r is not interpretable.
- Aggregate-only JSON: site labels are aggregate groups; no subject IDs, subject rows, raw features or credentials are present.

<!-- EXP19TR_NOTE_END -->

<!-- EXP20RA_NOTE_START -->
## Experiment 20 - Record audit and exact-S3 rest swap

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adult, n = 960, same 960 rows, target CogTotalComp_AgeAdj and covariates as exp11-17. **Fresh seeds:** same 20 exp17 family-batch-grouped 10-fold seeds (20270103 + 1000·r). **Aggregate-only JSON:** `experiments/results/exp20_record_audit_results.json`. **Record line:** UPDATED.

### Plain answer

- **What was found:** Audit: 6 of 7 inputs were unaffected. The rest block used the broken exp7 parcel_matrix(); the function is fixed and the Glasser-360 rest block was regenerated from S3 for all 960 subjects. Part 1 rerun with the corrected rest block gave median r = 0.6718 [0.6616, 0.6783], paired Δr vs the published 0.6711 record = +0.0011 [-0.0003, +0.0025], 16/20 improved; record stands: yes. Part 2 exact-S3 rest swap (fresh-seed fold-wise exact rest score; CSV validated: r = 1.00000000, max abs diff 0.00007342): median r = 0.6802 [0.6706, 0.6853], paired Δr vs current record = +0.0090 [+0.0075, +0.0106], improved 20/20, ΔR² = +0.0126, ΔMAE = -0.135. Record set: yes. Literal fixed-CSV sensitivity: median r = 0.6795, paired Δr vs current record = +0.0085 [+0.0061, +0.0099].
- **Record line:** Record line uses the exact-S3 rest swap (five Schaefer task scales + exact-S3 Schaefer-200 rest block + 86-contrast ridge score) on the same 20 fresh exp17 seeds: median r = 0.6802 (95% CI 0.6706–0.6853); paired Δr vs previous exp17 0.6711 record = +0.0090 [+0.0075, +0.0106], 20/20 improved; outer-fold bootstrap 95% CI 0.6724–0.6863. Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim.
- **Needs from the owner:** No new service is needed. The audit and fresh-seed exact-S3 swap are complete. If the exact-S3 rest swap does not set the record, the record stays with exp17; next validation still needs an external cohort because every result is within one HCP Young Adult cohort (n=960).

### Part 1 - Audit of all seven inputs

The audit traced the five Schaefer scale task scores, the 86-contrast ridge score and the Glasser-360 rest block. Six of seven inputs are unaffected; the rest block is the sole affected input.

| Input | Label-to-vertex path | Passes parcel_matrix() | Affected |
| --- | --- | --- | --- |
| Five Schaefer scale task scores (100/200/400/600/1000) | exp11 label-based P_schaefer{res}.npz; rows = remap[labels], cols = arange(59412); extraction Ps[n] @ vals | No | No |
| 86-contrast Schaefer-1000 ridge score | exp13 label-based P_schaefer1000.npz; X[c] = P @ vals | No | No |
| Glasser-360 rest block (64,620 edges) | exp8 X_rest_fc.npy via exp7_common.parcel_matrix() | Yes | Yes |

**Bug detail:** the old `parcel_matrix()` built `rows` as parcel-grouped contiguous chunks and paired them with sorted vertex columns `cols = np.where(mapping >= 0)[0]`. Row 0 used vertices 0-830 (831 contiguous vertices, contiguous = true). After the fix, row 0 uses vertices 53-24075 (scattered, first five [53, 54, 55, 56, 57]); only 1.671% of nonzero entries keep the same row/column position, and 0 of 360 parcel rows are identical.

**Fix:** in `experiments/exp7_task/exp7_common.py`, `parcel_matrix()` now uses `cols = np.where(mapping >= 0)[0]`, `rows = mapping[cols]`, `vals = 1.0 / n_per[rows]`.

**Regenerated rest block:** re-extracted the four MSMAll ICA-FIX hp2000_clean resting runs from HCP S3 for all 960 subjects in one pass for corrected Glasser-360 (64,620 edges) and exact-S3 Schaefer-200 (19,900 edges). Old buggy vs new corrected Glasser edge profiles: mean profile r = 0.1392; sample mean per-subject profile r = 0.1014.

### Part 1 rerun and record question

| Model | Median r [95% CI across 20 seeds] | R² median | MAE median |
| --- | --- | --- | --- |
| Exp17 published record (7 inputs, old Glasser rest) | 0.6711 [0.6608, 0.6775] | 0.4494 | 12.045 |
| Part 1 corrected Glasser rest (7 inputs) | 0.6718 [0.6616, 0.6783] | 0.4504 | 12.045 |

Paired Δr vs published record = +0.0011 [-0.0003, +0.0025], improved 16/20. **Record stands: yes.** Corrected Glasser-360 rest block rerun: median r = 0.6718 [0.6616, 0.6783] vs published exp17 record 0.6711; paired delta = +0.0011 [-0.0003, +0.0025], improved 16/20. Record stands: yes (rule: corrected median r at least published 0.6711 within 0.001).

### Part 2 - Exact-S3 rest swap

The committed CSV `experiments/results/exp13_rest_only_oof_score.csv` (commit `3bb20c9`, columns Subject,rest_only_score, 960 rows) was merged from origin/main and joined on Subject: 960/960 matched, missing 0. The CSV is a single rep-0 OOF vector (seed 20261231); following its README, the exact-S3 Schaefer-200 rest block was re-extracted and rebuilt fold-wise on the fresh exp17 seeds for the primary result. Rep-0 rebuild vs CSV validation: r = 1.00000000, max abs diff = 0.00007342; rebuilt rep-0 r = 0.484083. The literal fixed-CSV stack is a leaky sensitivity check only.

| Model | Median r [95% CI across 20 seeds] | R² median | MAE median |
| --- | --- | --- | --- |
| Current exp17 record (7 inputs) | 0.6711 [0.6608, 0.6775] | 0.4494 | 12.045 |
| Exact-S3 rest swap primary (7 inputs, fold-wise) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 |
| Exact-S3 six-input (five scales + exact rest) | 0.6638 [0.6531, 0.6704] | 0.4398 | 12.121 |
| Sensitivity only: literal fixed CSV rep-0 rest (7 inputs) | 0.6795 [0.6702, 0.6837] | 0.4607 | 11.934 |

**Primary exact-S3 swap paired against current exp17 record:** median Δr = +0.0090 [+0.0075, +0.0106], improved 20/20; median ΔR² = +0.0126; median ΔMAE = -0.135. Paired interval excludes zero: **yes**. Outer-fold bootstrap 95% CI = 0.6724-0.6863 (pooled r 0.6796). Literal fixed-CSV sensitivity paired Δr vs record = +0.0085 [+0.0061, +0.0099], improved 20/20.

### New weights - exact-S3 seven-input stack (200 outer folds)

| Input | Median weight | Q25 | Q75 | Nonzero folds | Nonzero fraction |
| --- | --- | --- | --- | --- | --- |
| schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| rest_block_exact_s3_schaefer200 | 0.2407 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |

### Record decision

- **Record set:** **YES**.
- **Rule:** Set the record only if the fresh-seed paired interval of exact-S3 seven-input stack minus the current exp17 0.6711 record excludes zero (positive) AND part 1 left all seven inputs sound.
- Fresh-seed interval excludes zero: yes; positive: yes; part 1 inputs sound: yes; part 1 record stands: yes.
- **Record line after exp20:** Record line uses the exact-S3 rest swap (five Schaefer task scales + exact-S3 Schaefer-200 rest block + 86-contrast ridge score) on the same 20 fresh exp17 seeds: median r = 0.6802 (95% CI 0.6706–0.6853); paired Δr vs previous exp17 0.6711 record = +0.0090 [+0.0075, +0.0106], 20/20 improved; outer-fold bootstrap 95% CI 0.6724–0.6863. Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim.

### Caveats

- The exp13 rest-only CSV is a single rep-0 OOF score vector (seed 20261231), not a fresh-seed OOF vector; the README requires fold-wise refitting from the exact rest block for the fresh exp17 seeds. The primary part 2 result rebuilds the exact-S3 Schaefer-200 rest score fold-wise and validates its rep-0 rebuild against the CSV. The literal fixed-CSV stack is a leaky sensitivity check and is not the basis for a record claim.
- The exp7 parcel_matrix() bug affected the exp8 Glasser-360 rest FC used by exp17 and earlier Glasser-block experiments. The fix changes the parcel-to-vertex pairing; the old exp8 X_rest_fc.npy remains untouched outside git and the corrected matrix is stored only in the exp20 cache.
- Part 1 re-extraction streams the four cleaned MSMAll resting runs from HCP S3 and averages Fisher-z over runs; no bandpass beyond the released hp2000_clean filtering. Exact-S3 Schaefer-200 uses the same pipeline as exp13 with 19,900 edges.
- All intervals are paired split-design intervals over the same 20 fresh family-batch-grouped split designs of the same 960 subjects; they are not subject-sampling or external-validation intervals.
- One cohort only (HCP Young Adult, n=960); no cross-cohort or best-in-literature claim.
- Only aggregate statistics are committed; per-subject rows, subject IDs and raw features stay outside git.

<!-- EXP20RA_NOTE_END -->

<!-- EXP21BL_NOTE_START -->
## Experiment 21 - Fixed structural blocks and diffusion block score on top of 0.6802

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adult, n = 960, same 960 rows, target CogTotalComp_AgeAdj and covariates as exp11-20. **Fresh seeds:** same 20 exp17 family-batch-grouped 10-fold seeds (20270103 + 1000·r). **Aggregate-only JSON:** `experiments/results/exp21_blocks_results.json`. **Record line:** UNCHANGED at 0.6802.

### Plain answer

- **What was found:** Structure rebuild: Glasser-360 structural features rebuilt with the fixed parcel mapping for 960 subjects (thickness/myelin corrected, area/subcortical validated); individual block median r: thickness 0.3086, area 0.2980, myelin 0.2775, subcortical 0.2741; diffusion block 0.3230. Adding each block one at a time, all four structural blocks together, or all blocks together to the 0.6802 record does not beat the record with a paired fresh-seed interval excluding zero. Best structural addition: stack11_record_plus_all_four_structural_blocks median r = 0.6802, paired delta r = 0.0000 [0.0000, 0.0000], 0/20 improved, delta R2 = 0.0000, delta MAE = +0.000. Diffusion block score added alone: median r = 0.6801, paired delta r = 0.0000 [-0.0006, 0.0000], 0/20 improved; all blocks together: median r = 0.6801, paired delta r = 0.0000 [-0.0006, 0.0000]. No new block adds; the limit appears to be subjects, not features. Record stays 0.6802.
- **Structural finding:** Fixed Glasser-360 structural block scores: thickness 0.3086, area 0.2980, myelin 0.2775, subcortical 0.2741 (median r alone). Old buggy exp8 thickness/myelin profile correlations vs fixed: -0.1000 / 0.0087; area max abs diff 0.000488; subcortical max abs diff 0.000000.
- **Diffusion finding:** With a proper training-fold diffusion block score (64,620 native Glasser-360 edges; 6/960 subjects median-imputed inside training folds only), diffusion alone gives median r = 0.3230. Added as the eighth input to the 0.6802 record stack, median r = 0.6801, paired delta r = 0.0000 [-0.0006, 0.0000], 0/20 improved, delta R2 = 0.0000, delta MAE = +0.001; median diffusion weight = 0.0000 (nonzero 18/200 folds). The old raw-edge concat dilution to 0.4835 is not present with the block score; it neither adds nor badly dilutes the record stack.
- **Block-task correlations:** Block score correlations with the same-fold Schaefer-1000 task score (median across 20 seeds): thickness r = 0.4701; area r = 0.4446; myelin r = 0.4438; subcortical r = 0.4250; diffusion r = 0.4391.
- **Record line:** Record line uses the exact-S3 rest swap (five Schaefer task scales + exact-S3 Schaefer-200 rest block + 86-contrast ridge score) on the same 20 fresh exp17 seeds: median r = 0.6802 (95% CI 0.6706–0.6853); paired Δr vs previous exp17 0.6711 record = +0.0090 [+0.0075, +0.0106], 20/20 improved; outer-fold bootstrap 95% CI 0.6724–0.6863. Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim.
- **Needs from the owner:** No new external data needed. All work uses the same 960 HCP Young Adult subjects; the result is single-cohort. If the owner wants a sharper test of whether any non-task block helps, the next useful step is an independent external cohort with task and resting-state fMRI, not more blocks on this cohort. Owner decision: keep 0.6802 as the record and do not add structural or diffusion blocks to the headline stack.

### 1. Structural rebuild with the fixed parcel mapping

Re-extracted all four Glasser-360 structural blocks from HCP S3 for all 960 record subjects with the corrected exp7 `parcel_matrix()`: cortical thickness parcel means (360), surface area parcel sums from midthickness meshes (360), T1w/T2w myelin parcel means (360), and 17 aseg subcortical volumes. Shapes: thickness [960, 360], area [960, 360], myelin [960, 360], subcortical [960, 17]. All finite = true; all area positive = true; median total cortical area = 210066.4 mm².

Old exp8 vs fixed rebuild: thickness profile r = -0.1000 and myelin profile r = 0.0087 (old thickness/myelin used the broken parcel pairing); area profile r = 1.0000 (max abs diff 0.000488 mm²) and subcortical profile r = 1.0000 (max abs diff 0.000000), because exp8 area and subcortical already used label-based paths.

| New block score (learned on training folds only) | Median r [95% CI across 20 seeds] | R² median | MAE median |
| --- | --- | --- | --- |
| Cortical thickness (fixed Glasser-360) | 0.3086 [0.2965, 0.3182] | 0.0946 | 15.577 |
| Surface area (fixed Glasser-360) | 0.2980 [0.2861, 0.3107] | 0.0801 | 15.584 |
| Myelin T1w/T2w (fixed Glasser-360) | 0.2775 [0.2580, 0.2968] | 0.0740 | 15.662 |
| Subcortical volumes (17) | 0.2741 [0.2619, 0.2828] | 0.0727 | 15.758 |
| Diffusion connectome block (Glasser-360, 64,620 edges) | 0.3230 [0.3134, 0.3326] | 0.0871 | 15.582 |

### 2. Additions to the seven-input 0.6802 record stack

Record basis: five Schaefer task scales (100/200/400/600/1000) + exact-S3 Schaefer-200 rest block + 86-contrast ridge score. Each new block is added as an eighth input one at a time; all four structural blocks together form an eleven-input stack; all four structural plus diffusion form a twelve-input stack. Every block score is rebuilt inside each outer fold on training rows only with inner 4-fold alpha tuning; NNLS stack weights are learned on inner-OOF base scores in the outer-training fold only. Paired intervals compare the same 20 fresh seeds against the 0.6802 record.

| Stack | Median r [95% CI] | R² median | MAE median | Paired Δr vs 0.6802 [95% CI] | Improved | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Record baseline: 7 inputs (same 20 fresh seeds) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 | — | — | — | — |
| Record + fixed thickness (8 inputs) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 | 0.0000 [0.0000, 0.0000] | 0/20 | 0.0000 | 0.000 |
| Record + fixed area (8 inputs) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 | 0.0000 [0.0000, 0.0000] | 0/20 | 0.0000 | 0.000 |
| Record + fixed myelin (8 inputs) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 | 0.0000 [0.0000, 0.0000] | 0/20 | 0.0000 | 0.000 |
| Record + subcortical volumes (8 inputs) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 | 0.0000 [0.0000, 0.0000] | 0/20 | 0.0000 | 0.000 |
| Record + diffusion block score (8 inputs) | 0.6801 [0.6706, 0.6852] | 0.4619 | 11.916 | 0.0000 [-0.0006, 0.0000] | 0/20 | 0.0000 | +0.001 |
| Record + all four fixed structural blocks (11 inputs) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 | 0.0000 [0.0000, 0.0000] | 0/20 | 0.0000 | 0.000 |
| Record + all four structural + diffusion (12 inputs) | 0.6801 [0.6706, 0.6852] | 0.4619 | 11.916 | 0.0000 [-0.0006, 0.0000] | 0/20 | 0.0000 | +0.001 |

Baseline reproduction: exp21 record7 median r = 0.6802 [0.6706, 0.6853] vs published exp20 record 0.6802; max absolute OOF array difference across 20 reps = 0.00e+00; max per-rep r difference = 0.00e+00.

### 3. Weights (200 outer folds)

Record baseline weights and full weight tables for every candidate stack (including all original inputs):

| Stack | Input | Median weight | Q25 | Q75 | Nonzero folds | Nonzero fraction |
| --- | --- | --- | --- | --- | --- | --- |
| record7 (baseline) | schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| record7 (baseline) | schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| record7 (baseline) | schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| record7 (baseline) | schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| record7 (baseline) | schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| record7 (baseline) | exact_s3_schaefer200_rest | 0.2407 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| record7 (baseline) | full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |
| stack8_record_plus_thickness | schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack8_record_plus_thickness | schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| stack8_record_plus_thickness | schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| stack8_record_plus_thickness | schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| stack8_record_plus_thickness | schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| stack8_record_plus_thickness | exact_s3_schaefer200_rest | 0.2407 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| stack8_record_plus_thickness | full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |
| stack8_record_plus_thickness | structural_thickness | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack8_record_plus_area | schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack8_record_plus_area | schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| stack8_record_plus_area | schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| stack8_record_plus_area | schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| stack8_record_plus_area | schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| stack8_record_plus_area | exact_s3_schaefer200_rest | 0.2403 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| stack8_record_plus_area | full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |
| stack8_record_plus_area | structural_area | 0.0000 | 0.0000 | 0.0000 | 1/200 | 0.5% |
| stack8_record_plus_myelin | schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack8_record_plus_myelin | schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| stack8_record_plus_myelin | schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| stack8_record_plus_myelin | schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| stack8_record_plus_myelin | schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| stack8_record_plus_myelin | exact_s3_schaefer200_rest | 0.2407 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| stack8_record_plus_myelin | full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |
| stack8_record_plus_myelin | structural_myelin | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack8_record_plus_subcortical | schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack8_record_plus_subcortical | schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| stack8_record_plus_subcortical | schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| stack8_record_plus_subcortical | schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| stack8_record_plus_subcortical | schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| stack8_record_plus_subcortical | exact_s3_schaefer200_rest | 0.2407 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| stack8_record_plus_subcortical | full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |
| stack8_record_plus_subcortical | structural_subcortical | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack8_record_plus_diffusion | schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack8_record_plus_diffusion | schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| stack8_record_plus_diffusion | schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| stack8_record_plus_diffusion | schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| stack8_record_plus_diffusion | schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| stack8_record_plus_diffusion | exact_s3_schaefer200_rest | 0.2407 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| stack8_record_plus_diffusion | full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |
| stack8_record_plus_diffusion | diffusion_connectome | 0.0000 | 0.0000 | 0.0000 | 18/200 | 9.0% |
| stack11_record_plus_all_four_structural_blocks | schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack11_record_plus_all_four_structural_blocks | schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| stack11_record_plus_all_four_structural_blocks | schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| stack11_record_plus_all_four_structural_blocks | schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| stack11_record_plus_all_four_structural_blocks | schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| stack11_record_plus_all_four_structural_blocks | exact_s3_schaefer200_rest | 0.2403 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| stack11_record_plus_all_four_structural_blocks | full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |
| stack11_record_plus_all_four_structural_blocks | structural_thickness | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack11_record_plus_all_four_structural_blocks | structural_area | 0.0000 | 0.0000 | 0.0000 | 1/200 | 0.5% |
| stack11_record_plus_all_four_structural_blocks | structural_myelin | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack11_record_plus_all_four_structural_blocks | structural_subcortical | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | schaefer100_task | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | schaefer200_task | 0.0153 | 0.0000 | 0.1292 | 115/200 | 57.5% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | schaefer400_task | 0.1135 | 0.0000 | 0.2024 | 144/200 | 72.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | schaefer600_task | 0.0000 | 0.0000 | 0.0000 | 21/200 | 10.5% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | schaefer1000_task | 0.2202 | 0.1162 | 0.3690 | 186/200 | 93.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | exact_s3_schaefer200_rest | 0.2403 | 0.2116 | 0.2632 | 200/200 | 100.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | full86_contrast | 0.5062 | 0.4725 | 0.5616 | 200/200 | 100.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | structural_thickness | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | structural_area | 0.0000 | 0.0000 | 0.0000 | 1/200 | 0.5% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | structural_myelin | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | structural_subcortical | 0.0000 | 0.0000 | 0.0000 | 0/200 | 0.0% |
| stack12_record_plus_all_four_structural_blocks_plus_diffusion | diffusion_connectome | 0.0000 | 0.0000 | 0.0000 | 18/200 | 9.0% |

### 4. Diffusion block score vs old raw-edge dilution

With a proper training-fold diffusion block score (64,620 native Glasser-360 edges; 6/960 subjects median-imputed inside training folds only), diffusion alone gives median r = 0.3230. Added as the eighth input to the 0.6802 record stack, median r = 0.6801, paired delta r = 0.0000 [-0.0006, 0.0000], 0/20 improved, delta R2 = 0.0000, delta MAE = +0.001; median diffusion weight = 0.0000 (nonzero 18/200 folds). The old raw-edge concat dilution to 0.4835 is not present with the block score; it neither adds nor badly dilutes the record stack.

Diffusion availability: 954/960 record subjects; 6 missing. Within each outer training fold, missing diffusion subject rows are filled with per-edge medians of observed outer-training rows only; outer-test rows never enter imputation, scaling or tuning. 954-subject sensitivity (observed diffusion subjects only): paired Δr diffusion add minus record = 0.0000 [-0.0006, 0.0000], 0/20 improved.

### 5. Correlation of each new block score with the task score

Pearson correlation across the 960 out-of-fold predictions, computed separately in each of the 20 fresh seeds; median across seeds with Q25-Q75 for the primary task score. Primary task score = same-fold Schaefer-1000 task ridge score; other columns show full86, exact-S3 rest and record7 stack correlations.

| Block score | r with task baseline (median [Q25, Q75]) | r with full86 | r with exact rest | r with record7 stack |
| --- | --- | --- | --- | --- |
| Fixed thickness | 0.4701 [0.4644, 0.4759] | 0.4925 | 0.5623 | 0.5467 |
| Fixed area | 0.4446 [0.4357, 0.4508] | 0.4654 | 0.5379 | 0.5179 |
| Fixed myelin | 0.4438 [0.4398, 0.4496] | 0.4716 | 0.5383 | 0.5204 |
| Subcortical volumes | 0.4250 [0.4215, 0.4269] | 0.4507 | 0.5189 | 0.5016 |
| Diffusion block | 0.4391 [0.4360, 0.4419] | 0.4695 | 0.5384 | 0.5161 |

### Record decision

- **Record set:** **NO**.
- **Rule:** Set the record only if a candidate stack's paired fresh-seed interval of delta r vs the 0.6802 exp20 exact-S3 rest record excludes zero (positive). If nothing adds, the record stays 0.6802.
- **Positive candidate keys:** none.
- **Record line after exp21:** Record line uses the exact-S3 rest swap (five Schaefer task scales + exact-S3 Schaefer-200 rest block + 86-contrast ridge score) on the same 20 fresh exp17 seeds: median r = 0.6802 (95% CI 0.6706–0.6853); paired Δr vs previous exp17 0.6711 record = +0.0090 [+0.0075, +0.0106], 20/20 improved; outer-fold bootstrap 95% CI 0.6724–0.6863. Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim.

### Caveats

- Only 954 of 960 record subjects have a diffusion connectome; the 6 missing rows are median-imputed per edge inside each outer training fold only. A sensitivity on the 954 observed subjects is reported; the main comparison keeps all 960 rows so pairing against the 0.6802 record is exact.
- Fixed structural blocks are native Glasser-360 parcels for thickness, area and myelin and 17 aseg subcortical volumes; exp11 Schaefer structural matrices were already label-based and unaffected, but this experiment rebuilt the Glasser-360 block with the corrected parcel mapping.
- Area and subcortical features were already label-based in exp8 (max abs differences vs fixed rebuild 0.000488 mm and 0.0); thickness and myelin were scrambled by the old parcel_matrix() bug (mean profile r vs fixed -0.100 and 0.009).
- All intervals are paired split-design intervals over the same 20 fresh family-batch-grouped split designs of the same 960 subjects; they are not subject-sampling or external-validation intervals.
- All stack weights are NNLS weights learned on inner-OOF base scores inside each outer-training fold; outer-test rows never enter feature scaling, covariate residualisation, alpha tuning, imputation or stack weights.
- One cohort only (HCP Young Adult, n=960); no cross-cohort, clinical or best-in-literature claim.
- Only aggregate statistics are committed; per-subject rows, subject IDs, raw features and credentials stay outside git.
- The diffusion block uses native Glasser-360 connectomes because individual open HCP diffusion connectomes are not available at Schaefer-200/1000.

<!-- EXP21BL_NOTE_END -->

<!-- EXP22EX_NOTE_START -->
## Experiment 22 - External task + rest + IQ cohort (OpenNeuro ds004469)

**Date:** 2027-01-01. **Status:** complete. **External cohort:** OpenNeuro ds004469 (Temporal Lobe Epilepsy - UNAM; CC0), n = 42 with resting run, Sternberg working-memory run and WAIS-IV Global IQ; 23 healthy and 19 TLE patients; one site/scanner. **Fixed parcels:** Schaefer-200 and Schaefer-1000 task scores plus Schaefer-200 rest score. **Record line:** unchanged at 0.6802 (external cohort only; no HCP block hunting). **Aggregate-only JSON:** `experiments/results/exp22_external_results.json`.

### Plain answer

- OpenNeuro ds000030 is the UCLA LA5c Study, not Enhanced NKI Rockland: it has 268 rest runs and 268 SCAP working-memory runs, but no full-scale IQ column in its phenotype tables, so it does not fit. Rockland's full phenotype needs a data use agreement and HCP-Development/HCP-Aging also need an NDA data use agreement. OpenNeuro ds004469 (Temporal Lobe Epilepsy - UNAM, CC0, no DUA) has resting-state and Sternberg working-memory fMRI plus WAIS-IV Global IQ; 42 of 74 participants have the dataset's own usable flags for rest and task plus nonmissing IQ, age and sex, and all files were verified over HTTP. All 42 usable subjects are from one site/scanner (3T Philips Achieva, UNAM; 23 healthy, 19 patients with temporal lobe epilepsy), so there is one site/scanner stratum and no multi-site breakdown. In this small external cohort, the within-cohort ceiling direct ridge on Schaefer-200/1000 task and Schaefer-200 rest features gives r = 0.3698 [bootstrap 95% CI 0.0891, 0.5956]. The HCP 0.6802 stack recipe rebuilt on the cohort's own folds gives r = 0.1403 [-0.0628, 0.3646]. Base scores: Schaefer-200 task r = 0.2581 [0.0359, 0.4778], Schaefer-1000 task r = 0.3003 [0.1109, 0.4722], rest r = 0.0757 [-0.2345, 0.3550]. Ceiling minus stack median per-repeat delta r = +0.2333 [+0.0773, +0.3751], 20/20 repeats ceiling better. The HCP 0.6802 record is unchanged. The external transfer test is recipe-level, not HCP-weight zero-shot, because the HCP stack needs five task scales and 86 contrasts while ds004469 has one working-memory task and two parcel scales.
- **Record line:** unchanged at 0.6802. Experiment 22 is an external-cohort check only and does not alter the HCP within-cohort record.
- **Needs from the owner:** No action is needed on the record; it stays 0.6802. To make a stronger external claim, a larger open cohort with preprocessed MNI BOLD or fMRIPrep derivatives, resting plus working-memory task runs, full-scale IQ, and more than one site/scanner would reduce the very wide n=42 uncertainty. A cohort with the HCP seven-task battery would allow a true weight-level zero-shot test.

### Dataset audit: why OpenNeuro ds000030 did not fit

- **ds000030 identity:** OpenNeuro ds000030 is the **UCLA Consortium for Neuropsychiatric Phenomics LA5c Study**, not the Enhanced NKI Rockland Sample. Its README/title says so. Over HTTP: 272 participants; 268 with resting runs and 268 with the SCAP spatial working-memory task; two scanner serial numbers (35343 n=180, 35426 n=92); CC0.
- **No full-scale IQ in ds000030:** `phenotype/wais.tsv` has 57 raw WAIS subtest and timing columns; no FSIQ, IQ or full-scale column is present in any of the 52 phenotype TSV headers. The S3 bucket has no derivatives, and legacy derivative URLs returned HTTP 404. Raw NIfTI only; the cohort does not meet the full-scale IQ requirement.
- **Other sources:** Enhanced NKI Rockland's full phenotype requires a data use agreement (the open Lite release has no cognitive IQ); HCP-Development and HCP-Aging also require NDA data use agreements. No credentialed source was downloaded. OpenNeuro ds004469 is openly downloadable (CC0, no DUA) and has rest, working memory and WAIS-IV Global IQ.

### Chosen cohort: OpenNeuro ds004469 (Temporal Lobe Epilepsy - UNAM)

- **License / DOI:** CC0; doi:10.18112/openneuro.ds004469.v1.2.0. **Downloaded files:** resting run, one Sternberg working-memory run, events TSV, sidecar JSON and phenotype table only; 4.76 GB. No T1w images, no raw data and no subject-level rows enter git; raw BOLD was kept in the cache during feature extraction and removed afterwards.
- **Counts over HTTP:** 74 participants in `participants.tsv`; 46 with `rs_analysis_fc_conition = 1` (rest), 62 with `task_fmri_vw = 1` (task), 60 with nonmissing `IQ`; 42 have nonmissing IQ + age + sex + both dataset usability flags, and all 42 have rest/task/events/sidecar files verified over HTTP.
- **Cohort:** n = 42; Healthy 23, Patient 19; sex M 12, F 30; age mean (SD) 30.74 (11.71) y, range 17.0–57.0; WAIS-IV Global IQ mean (SD) 93.62 (12.74), range 69.0–118.0; one site and one scanner (3T Philips Achieva TX, UNAM Juriquilla (single site/scanner)).

### Features, recipe and covariates

- **Parcels:** fixed Schaefer-2018 7-network atlases at 200 and 1000 parcels (FSL MNI152 2 mm, nearest-neighbour resampled to each native EPI grid).
- **Task scores:** Sternberg working-memory run (190 volumes, TR 2.0 s, 34 slices); events Coding, Retention and Test. The task score is the **Retention > implicit baseline** beta (canonical double-gamma HRF, Coding/Retention/Test regressors plus intercept/trend/6 motion + derivatives nuisance), computed on Schaefer-200 and Schaefer-1000 parcel mean time series. Events files do not label digit load, so a load contrast cannot be built.
- **Rest score:** resting run (200 volumes, TR 2.0 s, 33 slices); nuisance OLS (intercept, linear/quadratic trend, 6 motion parameters + derivatives), 0.01–0.08 Hz Butterworth bandpass, Pearson r on 200 Schaefer parcels, Fisher z, 19,900 strict upper-triangle edges.
- **Raw-data preprocessing:** ds004469 has no shared C-PAC/fMRIPrep derivatives. Compact pipeline: affine mutual-information EPI-mean-to-MNI152NLin6Asym registration; per-volume rigid motion estimation on 2×2×2 block-averaged EPI (correlation metric, regular-step gradient descent; transform applied to full-resolution volumes); parcel means. No T1w downloaded, no WM/CSF aCompCor, no slice-timing correction, no spatial smoothing. This is simpler than HCP minimal preprocessing and UNAM's C-PAC/fMRIPrep pipelines.
- **Scaling and covariates:** each subject's feature block is z-scored across present features before ridge modelling (HCP exp11/exp18 recipe). Parcel coverage: rest Sch-200 min 199/200 (1 missing cell); task Sch-200 min 196/200 (9 missing cells); task Sch-1000 min 935/1000, mean 985.71 (600 missing cells). Missing parcels are set to 0 after within-subject row-z (neutral in standardized feature space); the one missing/flat rest parcel time series is zero, so its FC edges are 0. Covariates: age and sex; task scores add task mean FD; rest score adds rest mean FD; ceiling adds both mean FDs.

### 1. Primary tests and base scores

Protocol: 20 repeated 6-fold subject-unique outer splits (seeds 20270105 + 1000·rep); inner 4-fold subject-unique alpha tuning strictly inside each outer-training fold; alpha grid 0.01–100000, MSE selection. Primary point = each subject's mean OOF prediction over 20 repeats; 95% CI = 1,000 subject-bootstrap resamples (seed 20270106); repeat median and 2.5–97.5 percentiles across the 20 repeats are also shown. R² and MAE use raw WAIS-IV IQ points.

| Model | r [bootstrap 95% CI] | Repeat median r [2.5–97.5%] | R² | MAE (IQ pts) |
| --- | --- | --- | --- | --- |
| Within-cohort ceiling (direct ridge on 21,100 features) | 0.3698 [0.0891, 0.5956] | 0.3588 [0.2634, 0.4300] | 0.1043 | 9.707 |
| HCP 0.6802 stack recipe rebuilt on external folds (NNLS of 3 base scores) | 0.1403 [-0.0628, 0.3646] | 0.0969 [-0.0892, 0.2905] | -0.0001 | 9.878 |
| Base: Schaefer-200 task score | 0.2581 [0.0359, 0.4778] | 0.2639 [0.0760, 0.3501] | -0.1185 | 10.758 |
| Base: Schaefer-1000 task score | 0.3003 [0.1109, 0.4722] | 0.3056 [0.1130, 0.3884] | 0.0022 | 10.370 |
| Base: Schaefer-200 rest score | 0.0757 [-0.2345, 0.3550] | 0.0571 [-0.0281, 0.1813] | -0.0935 | 11.025 |

**Paired ceiling minus stack:** median per-repeat Δr = +0.2333 [+0.0773, +0.3751], 20/20 repeats ceiling better; mean-OOF Δr = +0.2295.

- **Within-cohort ceiling definition:** direct nested-CV ridge on concatenated row-z blocks (task-200 200 features + task-1000 1000 + rest-200 19,900 edges = 21,100) with age, sex, rest mean FD and task mean FD; no NNLS constraint. It is the upper reference for these available feature blocks, not a universal ceiling.
- **HCP 0.6802 stack recipe test:** Schaefer-200 task, Schaefer-1000 task and Schaefer-200 rest scores are rebuilt with the exp11/exp18 ridge recipe inside each outer-training fold; NNLS weights with free intercept are fitted on inner 4-fold OOF base scores strictly inside the outer-training fold and applied to the outer test fold. No HCP subject or HCP model weight enters. HCP weights cannot be applied unchanged because the HCP record stack uses five task scales across seven tasks plus an 86-contrast score and exact-S3 rest, while ds004469 has one working-memory task and Schaefer-200/1000 only. This is therefore recipe-level transfer (as requested: the HCP stack's recipe rebuilt on the new cohort's own folds), not weight-level zero-shot transfer.

### 2. Stack weights (outer folds)

NNLS weights are fitted on inner OOF base scores inside each of the 120 outer folds; weights are nonnegative; the intercept is free.

| Input | Median weight | Mean | Q25–Q75 | Positive fraction |
| --- | --- | --- | --- | --- |
| task200 | 0.0702 | 0.1821 | 0.0000–0.3431 | 55.0% |
| task1000 | 0.1811 | 0.2077 | 0.0000–0.3898 | 62.5% |
| rest200 | 0.0000 | 0.0819 | 0.0000–0.1053 | 31.7% |
| intercept | 51.406 | 49.235 | 36.846–61.545 | — |

### 3. Per-site / scanner and group breakdown

There is only **one site and one scanner** (UNAM Juriquilla 3T Philips Achieva), so no multi-site or multi-scanner breakdown exists; all 42 subjects are in the single stratum. Group-stratified correlations below are descriptive only and unstable (n=23 healthy, n=19 patients).

| Group | n | IQ mean (SD) | Ceiling r | HCP recipe stack r | Task-200 r | Rest r |
| --- | --- | --- | --- | --- | --- | --- |
| Healthy | 23 | 99.8 (10.5) | 0.3090 | 0.0628 | 0.1612 | 0.2418 |
| Patient | 19 | 86.1 (11.2) | 0.3342 | 0.2076 | 0.3058 | -0.1601 |

### 4. Record decision

- **Record set:** **NO**. Experiment 22 is an external-cohort check only; no block hunting on the 960 HCP subjects was done.
- **Record line:** unchanged at **0.6802** (HCP within-cohort record).
- **What was found:** OpenNeuro ds000030 is the UCLA LA5c Study, not Enhanced NKI Rockland: it has 268 rest runs and 268 SCAP working-memory runs, but no full-scale IQ column in its phenotype tables, so it does not fit. Rockland's full phenotype needs a data use agreement and HCP-Development/HCP-Aging also need an NDA data use agreement. OpenNeuro ds004469 (Temporal Lobe Epilepsy - UNAM, CC0, no DUA) has resting-state and Sternberg working-memory fMRI plus WAIS-IV Global IQ; 42 of 74 participants have the dataset's own usable flags for rest and task plus nonmissing IQ, age and sex, and all files were verified over HTTP. All 42 usable subjects are from one site/scanner (3T Philips Achieva, UNAM; 23 healthy, 19 patients with temporal lobe epilepsy), so there is one site/scanner stratum and no multi-site breakdown. In this small external cohort, the within-cohort ceiling direct ridge on Schaefer-200/1000 task and Schaefer-200 rest features gives r = 0.3698 [bootstrap 95% CI 0.0891, 0.5956]. The HCP 0.6802 stack recipe rebuilt on the cohort's own folds gives r = 0.1403 [-0.0628, 0.3646]. Base scores: Schaefer-200 task r = 0.2581 [0.0359, 0.4778], Schaefer-1000 task r = 0.3003 [0.1109, 0.4722], rest r = 0.0757 [-0.2345, 0.3550]. Ceiling minus stack median per-repeat delta r = +0.2333 [+0.0773, +0.3751], 20/20 repeats ceiling better. The HCP 0.6802 record is unchanged. The external transfer test is recipe-level, not HCP-weight zero-shot, because the HCP stack needs five task scales and 86 contrasts while ds004469 has one working-memory task and two parcel scales.
- **Needs from the owner:** No action is needed on the record; it stays 0.6802. To make a stronger external claim, a larger open cohort with preprocessed MNI BOLD or fMRIPrep derivatives, resting plus working-memory task runs, full-scale IQ, and more than one site/scanner would reduce the very wide n=42 uncertainty. A cohort with the HCP seven-task battery would allow a true weight-level zero-shot test.

### 5. Caveats

- Small external cohort (n=42), mixed 23 healthy and 19 temporal-lobe-epilepsy participants; all are from one UNAM site/scanner. Group is not a primary covariate to keep the HCP covariate recipe; by-group correlations are descriptive only and unstable with n=23/19.
- Raw ds004469 BOLD only; the compact preprocessing (affine EPI-to-MNI, rigid motion correction, parcel means, no aCompCor/WM-CSF nuisance, no slice-timing correction, no spatial smoothing) is simpler than HCP minimal preprocessing and the UNAM paper's C-PAC/fMRIPrep pipelines. External absolute levels may be lower for preprocessing reasons.
- HCP 0.6802 stack weights cannot be applied unchanged: HCP uses five Schaefer task scales across seven tasks plus an 86-contrast score plus exact-S3 Sch-200 rest; ds004469 has one working-memory task and Sch-200/1000 only. The transfer test is therefore the HCP stack recipe rebuilt on the new cohort's own folds, as requested.
- Task score uses Retention > implicit baseline beta because events files do not carry digit load; it is not the HCP 2-back > 0-back contrast.
- Native EPI slabs do not cover every cortical parcel: rest Sch-200 min 199/200 (one missing/flat parcel cell), task Sch-200 min 196/200, task Sch-1000 min 935/1000 (mean 986). Missing parcels are neutral 0 after within-subject row-z; rest edges involving the missing/flat rest parcel are set to 0. No subject was excluded for coverage.
- The within-cohort ceiling is a direct ridge on the available blocks (21,100 features) and is an upper reference for this pipeline, not an absolute ceiling; with n=42 and 21,100 features its estimate has high variance and its bootstrap CI is wide.
- No HCP subject data or weights enter this experiment; the HCP record stays 0.6802.

**Aggregate JSON:** `experiments/results/exp22_external_results.json` (also served at `/exp22_external_results.json`). Contains aggregate metrics, bootstrap intervals, weights and protocol metadata only; no subject rows, subject IDs, raw images or credentials.

<!-- EXP22EX_NOTE_END -->

<!-- EXP23LG_NOTE_START -->
## Experiment 23 - Larger-n HCP Young Adult stack (n=979)

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adult open access, n = 979 (960 original all-7-task-complete + 19 with WM and relational usable but 1-2 other tasks missing). **Stack:** five Schaefer task scales + 86-contrast score + exact-S3 Schaefer-200 rest. **Record line:** unchanged at 0.6802. **Aggregate-only JSON:** `experiments/results/exp23_largen_results.json`.

### Plain answer

- HCP Young Adult set with quantified IQ, cleaned rest and usable WM + relational tasks: n = 979 (960 all-7-task + 19 with WM and relational but 1-2 other tasks missing). Task coverage: wm 979, relational 979, social 976, motor 973, language 976, emotion 975, gambling 975. Full n=979 stack median r = 0.6799 [95% CI 0.6689, 0.6837] vs published 960-subject 0.6802; paired delta r = -0.0003 [-0.0056, +0.0041], 9/20 seeds with full 979 better. Against a resampled 960-of-979 subset, paired delta r = -0.0008 [-0.0079, +0.0054], 7/20 seeds with full 979 better; interval excludes zero: False. Learning curve stack r: n=480 0.6900, n=700 0.6799, n=960 0.6802, full n=979 0.6799. More subjects did not buy measurable accuracy here: the full 979-subject stack did not beat the published 960-subject 0.6802 result or the resampled 960-of-979 subset (both paired intervals include zero). The curve is flat from n=700 through n=979 (0.6799, 0.6802, 0.6799), while the n=480 prefix is higher (0.6900), so stack r does not rise with sample size here. Record line: unchanged at 0.6802.
- **Needs from the owner:** No action on the record. To test accuracy beyond the HCP ceiling, a larger external cohort behind a data agreement with preprocessed MNI BOLD (or fMRIPrep derivatives), resting + working-memory task, full-scale IQ, and more than one site/scanner is needed. Adding 19 HCP subjects cannot settle whether more subjects buy accuracy; only 17 otherwise usable HCP subjects lack relational and 191 of the 1,187 behavioral-target subjects lack the cleaned rest/WM/motion base.

### 1. Full cohort definition and task coverage

- **Rule:** HCP Young Adults with quantified IQ (`CogTotalComp_AgeAdj`, y_total in the exp8 cohort JSON), a cleaned resting set (four MSMAll ICA-FIX hp2000_clean runs, exact-S3 extraction) and usable task maps for at least working memory (`wm`, cope11 2BK-0BK) and relational (`relational`, cope4 REL-MATCH). No outcome-based filtering.
- **Exact n = 979:** base pool 996 subjects with IQ + cleaned rest + usable WM; 17 of those lack a usable relational task, leaving 979. Original 960 all-7-task-complete subjects are all inside this set; 19 subjects are added. Of 1,187 behavioral-target HCP subjects, 191 lack the cleaned rest/WM/motion base in the exp8 cohort.

**Task coverage counts among the 979:** wm 979/979; relational 979/979; social 976/979; motor 973/979; language 976/979; emotion 975/979; gambling 975/979.

| WM,Rel,Soc,Mot,Lan,Emo,Gam pattern | n | Missing tasks |
| --- | --- | --- |
| 1111111 | 960 | none |
| 1110111 | 5 | motor |
| 1111101 | 4 | emotion |
| 1101111 | 3 | social |
| 1111011 | 3 | language |
| 1111110 | 3 | gambling |
| 1110110 | 1 | motor, gambling |

- **Missing cells:** 20 missing subject-task cells out of 6,853 (979 x 7; 18 subjects miss one non-WM/relational task, one misses motor and gambling). Scale-1000 missing feature cells 19960; 86-contrast missing scalar cells 239520 (240 contrast rows x 998 parcels); rest edges missing 0. Missing feature cells are filled by per-feature medians of observed outer-training rows only; outer-test features and outer-fold targets never enter imputation. Missing task motion covariates are median-imputed from outer-training values by the existing prepare_outer() recipe.
- **Extraction:** 19 extra subjects; exact-S3 rest from four runs per subject (streamed; no raw images written); 86-contrast maps for the tasks each subject has (Schaefer-1000, 998 populated parcels). Validation: 960 rest row-z vs exp20 max abs 0.0; extra scale-1000 selected-7 vs 86-contrast max abs 9.5e-07.

### 2. Features, missingness and nested protocol

- **Base scores:** five Schaefer task scales (100, 200, 400, 600, 1000 parcels; seven selected task contrasts concatenated, per-subject row-z within each observed task block, training-fold covariate residualisation and standardisation, ridge with inner 4-fold subject-unique alpha tuning on the 0.01-100000 grid); the 86-contrast Schaefer-1000 ridge score; and the exact-S3 Schaefer-200 resting FC score (19,900 edges, four cleaned runs).
- **Stack:** NNLS with free intercept learned on inner-OOF base scores inside each outer-training fold only; inputs are the five scale scores + exact-S3 rest + 86-contrast score, applied to outer-test base scores. Same 20 fresh family-batch-grouped split seeds as exp17/exp20 (20270103 + 1000*r, 10 folds each), same inner 4-fold alpha tuning, same covariates (age, sex, seven task motions).
- **Training-fold-only missingness:** all missing task feature cells (scale and 86-contrast) use a per-feature median computed from observed rows in that outer-training fold; the same training medians fill outer-test missing cells before residualisation and standardisation. No outer-fold target and no outer-test feature statistic is used.
- **Learning curve subsets:** n=480 and n=700 are nested prefixes (sorted subject IDs) of the original 960 all-7-task-complete subset; n=960 is the published exp20 0.6802 result on that exact subset; full n=979 is the new larger set. Each point uses the same 20 fresh seed designs, recomputed on its sample.
- **Resampled 960 control:** one pre-specified random 960-of-979 subset without replacement (numpy default_rng seed 20270123), rerun with the same 20 seeds and missing-cell handling.

### 3. Results

| Config | n | Definition | Stack median r | 95% CI across 20 seeds | Mean r | R² median | MAE median (IQ pts) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| n480 | 480 | first 480 sorted subjects of original 960 all-7-task subset | 0.6900 | [0.6833, 0.6997] | 0.6899 | 0.4757 | 12.228 |
| n700 | 700 | first 700 sorted subjects of original 960 all-7-task subset | 0.6799 | [0.6718, 0.6850] | 0.6792 | 0.4615 | 12.340 |
| n960_published | 960 | original 960 all-7-task subset (published exp20 0.6802) | 0.6802 | [0.6706, 0.6853] | 0.6796 | 0.4619 | 11.916 |
| full979 | 979 | all 979 IQ + cleaned rest + WM & relational usable subjects | 0.6799 | [0.6689, 0.6837] | 0.6788 | 0.4617 | 11.896 |

**Full n=979 vs published 0.6802 (960):** paired seed Δr = -0.0003 [-0.0056, +0.0041] (9/20 first named config better; excludes zero: False); bootstrap median Δr 95% CI [-0.0029, 0.0015].

**Full n=979 vs resampled 960-of-979:** paired seed Δr = -0.0008 [-0.0079, +0.0054] (7/20 first named config better; excludes zero: False); bootstrap median Δr 95% CI [-0.004, 0.0003].

**Paired fresh-seed comparisons (all on the 20 shared seeds):**

Δr = first named config minus second named config.

| Comparison | Median Δr | Paired 95% interval | Seeds first better/20 | Excludes zero |
| --- | --- | --- | --- | --- |
| Full 979 minus published 960 (0.6802) | -0.0003 | [-0.0056, +0.0041] | 9 | False |
| Full 979 minus resampled 960-of-979 | -0.0008 | [-0.0079, +0.0054] | 7 | False |
| Resampled 960 minus published 960 | +0.0000 | [-0.0040, +0.0090] | 10 | False |
| Full 979 minus n=700 prefix | -0.0012 | [-0.0090, +0.0092] | 9 | False |
| Full 979 minus n=480 prefix | -0.0106 | [-0.0228, -0.0009] | 1 | True |
| Published 960 minus n=700 prefix | +0.0005 | [-0.0097, +0.0096] | 11 | False |
| n=700 prefix minus n=480 prefix | -0.0099 | [-0.0265, -0.0003] | 1 | True |

### 4. Full n=979 base scores and stack weights

| Model (full n=979) | Median r [95% CI across 20 seeds] |
| --- | --- |
| Schaefer-100 task score | 0.6059 [0.5969, 0.6125] |
| Schaefer-200 task score | 0.6380 [0.6316, 0.6476] |
| Schaefer-400 task score | 0.6372 [0.6266, 0.6478] |
| Schaefer-600 task score | 0.6260 [0.6156, 0.6350] |
| Schaefer-1000 task score | 0.6425 [0.6307, 0.6520] |
| 86-contrast Schaefer-1000 score | 0.6483 [0.6412, 0.6542] |
| Exact-S3 Schaefer-200 rest score | 0.4924 [0.4777, 0.5006] |
| Seven-input NNLS stack | 0.6799 [0.6689, 0.6837] |

| Stack input | Median weight | Mean | Q25–Q75 | Nonzero across folds |
| --- | --- | --- | --- | --- |
| schaefer100_task | 0.0000 | 0.0000 | 0.0000–0.0000 | 0.0% |
| schaefer200_task | 0.0444 | 0.0748 | 0.0000–0.1298 | 67.5% |
| schaefer400_task | 0.1066 | 0.1195 | 0.0000–0.2044 | 72.0% |
| schaefer600_task | 0.0000 | 0.0034 | 0.0000–0.0000 | 4.5% |
| schaefer1000_task | 0.2443 | 0.2506 | 0.1580–0.3527 | 92.0% |
| rest_block_exact_s3_schaefer200 | 0.2453 | 0.2430 | 0.2191–0.2690 | 100.0% |
| full86_contrast | 0.5118 | 0.5068 | 0.4673–0.5408 | 100.0% |
| intercept | -22.764 | -22.625 | — | — |

### 5. Record decision

- **Record set:** NO. Rule: Set record to full n=979 median r only if full beats BOTH the published 960-subject 0.6802 stack and a resampled 960-of-979 subset on the same 20 fresh seeds, with both paired 95% intervals above zero. Otherwise keep 0.6802.
- **Record line:** before 0.6802; after 0.6802.
- **What was found:** HCP Young Adult set with quantified IQ, cleaned rest and usable WM + relational tasks: n = 979 (960 all-7-task + 19 with WM and relational but 1-2 other tasks missing). Task coverage: wm 979, relational 979, social 976, motor 973, language 976, emotion 975, gambling 975. Full n=979 stack median r = 0.6799 [95% CI 0.6689, 0.6837] vs published 960-subject 0.6802; paired delta r = -0.0003 [-0.0056, +0.0041], 9/20 seeds with full 979 better. Against a resampled 960-of-979 subset, paired delta r = -0.0008 [-0.0079, +0.0054], 7/20 seeds with full 979 better; interval excludes zero: False. Learning curve stack r: n=480 0.6900, n=700 0.6799, n=960 0.6802, full n=979 0.6799. More subjects did not buy measurable accuracy here: the full 979-subject stack did not beat the published 960-subject 0.6802 result or the resampled 960-of-979 subset (both paired intervals include zero). The curve is flat from n=700 through n=979 (0.6799, 0.6802, 0.6799), while the n=480 prefix is higher (0.6900), so stack r does not rise with sample size here. Record line: unchanged at 0.6802.
- **Needs from the owner:** No action on the record. To test accuracy beyond the HCP ceiling, a larger external cohort behind a data agreement with preprocessed MNI BOLD (or fMRIPrep derivatives), resting + working-memory task, full-scale IQ, and more than one site/scanner is needed. Adding 19 HCP subjects cannot settle whether more subjects buy accuracy; only 17 otherwise usable HCP subjects lack relational and 191 of the 1,187 behavioral-target subjects lack the cleaned rest/WM/motion base.

### 6. Caveats

- The larger set adds only 19 subjects to the original 960 all-7-task-complete set; all 19 have WM and relational but 1-2 of the other five tasks missing (20 missing subject-task cells across 979). Missing task feature cells and motion covariates are handled by training-fold medians only; no outer-fold target is used.
- The n=480 prefix gives a higher stack r (0.6900) than n=700-979 (~0.680); this matches the cohort-composition effects seen for sorted HCP prefixes in exp10 and is not evidence that fewer subjects are better. The curve does not rise with n; it drops from 480 to 700 and then is flat.
- The 86-contrast ridge score and per-scale task ridge scores are rebuilt on the larger cohort with the added missingness; base scores for complete 960 subjects are not identical to exp20 because those 19 subjects can enter training folds and missing-cell handling changes the feature matrix for all folds where the 19 subjects are in training/test.
- Task coverage counts: social 976, motor 973, language 976, emotion 975, gambling 975 of 979; WM and relational are 979/979. One subject is missing two tasks (motor and gambling); 18 are missing one non-WM/relational task.
- The learning curve n=480/n=700 points use sorted-ID prefixes of the original 960 complete subset, not random subsets; n=960 is the published exp20 run on the same 960, and full n=979 is a different sample (adds 19 subjects and missing-cell handling). Points are descriptive; only paired fresh-seed tests are reported as intervals.
- The resampled 960 control is one pre-specified random subset (seed 20270123), not a full resampling distribution over all 960-of-979 draws; the interval covers fresh-seed pairing conditional on that subset.
- All numbers are one cohort (HCP Young Adult) with open-access data; no cross-cohort or out-of-site claim is made.

**Aggregate JSON:** `experiments/results/exp23_largen_results.json` (also served at `/exp23_largen_results.json`). Aggregate metrics, intervals, weights and protocol metadata only; no subject rows, subject IDs, raw images or credentials.

<!-- EXP23LG_NOTE_END -->

## Experiment 6 - Nonlinear models and compact interpretable features

**Date:** 2026-12-31  
**Question:** Do RBF kernel ridge, elastic net, gradient boosting or a small MLP beat the fixed ridge model on out-of-site IQ prediction on ABIDE II HCP2016 (ridge about 0.39) and ABIDE I CC200 (ridge about 0.25)? Does a compact interpretable feature set (functional network block means, node strength, global efficiency, modularity, top edge principal components) carry the signal? New owner target: median out-of-site r >= 0.50 (published record 0.46).  
**Status:** Complete. No nonlinear model beat the ridge reference on either dataset on median r. Elastic net, a linear model, edged above ridge on ABIDE I CC200 only (0.2633 vs 0.2527) but lost on ABIDE II HCP2016 (0.3407 vs 0.3906). No model reached r >= 0.50, the published record 0.46, the 65% checkpoint or the 90% goal. The compact interpretable feature set carried weaker signal than full edges.

#### Pre-registered design

- **Fixed pipeline:** the Experiment 2/3 model pipeline, unchanged. Subject-level edge z-scoring -> inside each outer-training split, linear residualisation of features and FIQ on covariates (age, sex, mean FD, autism diagnosis, intercept; missing FD uses the training median; covariates standardised on training) -> training standardisation of residualised features -> model fitted on residualised FIQ -> linear covariate part added back. This is the same pipeline as Experiments 2, 3 and 4.
- **Splits:** the first 5 random site-grouped 6-fold designs from Experiment 2 (`SEED + 1000 * rep`, reps 0-4), identical folds for every model and feature set on both datasets. Only 5 designs were used because of the compute cost of inner-CV tuning for 10 models on two datasets.
- **Honesty rules:** every scaler, covariate model, confound model, target residualisation, network assignment, PCA basis and hyperparameter is fitted on the outer-training sites only. Hyperparameters are chosen by inner 4-fold site-grouped CV on MSE inside each outer-training set. No test-site labels and no test-fold tuning.
- **Metrics:** out-of-fold Pearson r, R², MAE, high/low accuracy by formula `50% + arcsin(r)/pi` at median r and empirical high/low using the outer-training median FIQ, within ±10 and ±15 IQ points, and the count of splits with r >= 0.50. 95% CI is a subject bootstrap and a site-cluster bootstrap (2,000 resamples) on the median-r replicate's out-of-fold predictions.

#### Feature sets and models

- **Full edges:** all Fisher-z edges after the fixed pipeline (19,900 on CC200; 71,631 on HCP2016). Ridge reference: alpha grid `[0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]`. RBF kernel ridge: `K(x,x') = exp(-gamma * ||x-x'||^2)` on the standardised residualised edge vector; gamma grid `[0.25, 1, 4] * (1 / median training squared distance)`, alpha grid `[0.001, 0.01, 0.1, 1, 10, 100]`. Elastic net: all edges; `l1_ratio` in `{0.1, 0.5, 0.9}`, 8 log-spaced alphas from `alpha_max(l1_ratio)` to `1e-3 * alpha_max` computed on outer-training data.
- **Gradient boosting and MLP on the edge side:** 2-config histogram gradient boosting and a small MLP (one hidden layer of 32 ReLU units, Adam, batch 64, `max_iter` 200, L2 alpha in `{0.01, 0.1, 1.0}`) use the top 100 training-only edge PCs, not all 19,900 / 71,631 edges. Direct tree/MLP fits on 71,631 edges were not tractable on this VM (one histogram gradient boosting fit took about 160 s on 71,631 features, against about 0.4 s on 100 PCs). This is stated in every table row.
- **Compact interpretable feature set** (built inside each outer fold, training subjects only): (1) **functional network block means**: 8 data-driven networks from KMeans (`k=8, n_init=10, random_state=0`) on the rows of the outer-training mean raw Fisher-z ROI connectivity matrix, giving 36 within/between-network block means of the subject-z-scored edges; (2) **node strength**: one sum of subject-z edges per ROI (200 or 379 features); (3) **global efficiency**: unweighted efficiency of the binary graph holding the top 10% strongest edges by subject-z value, computed once per person; (4) **modularity**: weighted Newman modularity of the positive part of the subject-z edges under the training network partition; (5) **top 20 edge PCs** of the residualised standardised edge matrix (training-only basis). Non-PC graph features are residualised on covariates and standardised on outer-training only; PCs are standardised on outer-training only. Total 258 features on CC200 and 437 on HCP2016. All five model families and grids above were also run on this compact set.

#### Results

Median across the 5 random site-grouped 6-fold designs. The 95% CI columns are subject and site-cluster bootstrap intervals (2,000 resamples) on the median-r replicate's out-of-fold predictions. IQR and range show the spread across the 5 split designs. High/low formula is `50% + arcsin(r)/pi` at median r; empirical high/low uses each outer-training fold's median FIQ. The full-edge ridge row reproduces the Experiments 3/4 fixed-model reference on these same 5 splits.

**ABIDE I CC200** (n=962, 19 sites, 19,900 edges, compact features=258)

| Model | Median r | 95% CI (subject) | 95% CI (site cluster) | IQR r | Range r | R² | MAE | Within ±10 | High/low formula | High/low empirical | Splits r >= 0.50 |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Ridge (full edges) - reference | 0.2527 | 0.1930 to 0.3116 | 0.2004 to 0.3054 | 0.2475 to 0.2624 | 0.2396 to 0.2628 | 0.0632 | 11.49 | 51.35% | 54.66% | 60.40% | 0/5 |
| RBF kernel ridge (full edges) | 0.2393 | 0.1790 to 0.2992 | 0.1889 to 0.2874 | 0.2259 to 0.2504 | 0.2243 to 0.2566 | 0.0555 | 11.54 | 51.35% | 54.41% | 59.67% | 0/5 |
| Elastic net (full edges) | **0.2633** | 0.2048 to 0.3207 | 0.2160 to 0.3101 | 0.2424 to 0.2652 | 0.2407 to 0.2757 | 0.0689 | 11.43 | 51.56% | 54.86% | 60.81% | 0/5 |
| Gradient boosting (top 100 edge PCs) | 0.1561 | 0.0931 to 0.2170 | 0.1022 to 0.2198 | 0.1550 to 0.1678 | 0.1371 to 0.1871 | -0.0220 | 11.97 | 49.79% | 52.86% | 57.38% | 0/5 |
| Small MLP (top 100 edge PCs) | 0.1494 | 0.0861 to 0.2072 | 0.0887 to 0.1965 | 0.1263 to 0.1591 | 0.1120 to 0.1688 | -0.1403 | 12.69 | 45.74% | 52.73% | 56.34% | 0/5 |
| Ridge (compact features) | 0.2142 | 0.1501 to 0.2791 | 0.1602 to 0.2731 | 0.2025 to 0.2166 | 0.1984 to 0.2175 | 0.0449 | 11.59 | 51.14% | 53.94% | 58.11% | 0/5 |
| RBF kernel ridge (compact features) | 0.2046 | 0.1418 to 0.2673 | 0.1429 to 0.2679 | 0.2042 to 0.2060 | 0.1786 to 0.2102 | 0.0398 | 11.61 | 51.04% | 53.76% | 57.38% | 0/5 |
| Elastic net (compact features) | 0.2074 | 0.1448 to 0.2701 | 0.1555 to 0.2635 | 0.1982 to 0.2109 | 0.1862 to 0.2115 | 0.0415 | 11.64 | 50.31% | 53.81% | 57.07% | 0/5 |
| Gradient boosting (compact features) | 0.1809 | 0.1221 to 0.2370 | 0.1153 to 0.2271 | 0.1692 to 0.1811 | 0.1477 to 0.1874 | -0.0076 | 11.97 | 49.17% | 53.32% | 57.07% | 0/5 |
| Small MLP (compact features) | 0.1159 | 0.0538 to 0.1812 | 0.0678 to 0.1569 | 0.1060 to 0.1202 | 0.1004 to 0.1234 | -0.3779 | 13.82 | 43.66% | 52.12% | 54.57% | 0/5 |

**ABIDE II HCP2016** (n=866, 16 sites, 71,631 edges, compact features=437)

| Model | Median r | 95% CI (subject) | 95% CI (site cluster) | IQR r | Range r | R² | MAE | Within ±10 | High/low formula | High/low empirical | Splits r >= 0.50 |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Ridge (full edges) - reference | **0.3906** | 0.3336 to 0.4476 | 0.3244 to 0.4614 | 0.3898 to 0.4044 | 0.3887 to 0.4116 | 0.1453 | 11.18 | 52.66% | 57.32% | 62.12% | 0/5 |
| RBF kernel ridge (full edges) | 0.3900 | 0.3326 to 0.4474 | 0.3107 to 0.4629 | 0.3862 to 0.3982 | 0.3849 to 0.4072 | 0.1484 | 11.15 | 52.66% | 57.31% | 62.82% | 0/5 |
| Elastic net (full edges) | 0.3407 | 0.2825 to 0.3980 | 0.2656 to 0.4247 | 0.3339 to 0.3440 | 0.3287 to 0.3582 | 0.1026 | 11.45 | 50.58% | 56.34% | 60.85% | 0/5 |
| Gradient boosting (top 100 edge PCs) | 0.2805 | 0.2171 to 0.3440 | 0.2218 to 0.3313 | 0.2791 to 0.3013 | 0.2244 to 0.3022 | 0.0686 | 11.61 | 51.85% | 55.19% | 59.24% | 0/5 |
| Small MLP (top 100 edge PCs) | 0.3266 | 0.2630 to 0.3857 | 0.2383 to 0.4025 | 0.3185 to 0.3298 | 0.3083 to 0.3413 | 0.0663 | 11.63 | 51.73% | 56.07% | 61.09% | 0/5 |
| Ridge (compact features) | 0.2229 | 0.1561 to 0.2895 | 0.0931 to 0.3284 | 0.2207 to 0.2246 | 0.2051 to 0.2279 | 0.0448 | 11.76 | 50.12% | 54.10% | 60.16% | 0/5 |
| RBF kernel ridge (compact features) | 0.2197 | 0.1566 to 0.2841 | 0.0990 to 0.3208 | 0.2159 to 0.2251 | 0.1989 to 0.2258 | 0.0367 | 11.82 | 50.35% | 54.04% | 58.43% | 0/5 |
| Elastic net (compact features) | 0.2246 | 0.1605 to 0.2901 | 0.0863 to 0.3390 | 0.2238 to 0.2278 | 0.2074 to 0.2383 | 0.0456 | 11.75 | 50.81% | 54.13% | 60.05% | 0/5 |
| Gradient boosting (compact features) | 0.1939 | 0.1315 to 0.2559 | 0.0944 to 0.2698 | 0.1896 to 0.2144 | 0.1796 to 0.2176 | -0.0050 | 12.05 | 48.85% | 53.56% | 57.74% | 0/5 |
| Small MLP (compact features) | 0.1389 | 0.0750 to 0.2027 | 0.0662 to 0.2081 | 0.1285 to 0.1481 | 0.1282 to 0.1540 | -0.3771 | 13.87 | 45.61% | 52.54% | 55.66% | 0/5 |

#### What we learned

1. **Ridge on full edges reproduces the reference on both datasets and stays best on ABIDE II HCP2016.** ABIDE II HCP2016: ridge median r = 0.3906 (95% CI subject 0.3336 to 0.4476; R² = 0.1453; MAE = 11.18; high/low 57.32% formula, 62.12% empirical). ABIDE I CC200: ridge median r = 0.2527 (95% CI subject 0.1930 to 0.3116; R² = 0.0632; MAE = 11.49; high/low 54.66% formula, 60.40% empirical). These rows reproduce the Experiment 3/4 first-5-split reference values exactly (0.3906 and 0.2527). On CC200, elastic net on full edges is the only row above ridge: median r = 0.2633 vs 0.2527 (+0.0106), it beat ridge in 4/5 split designs, and its R² = 0.0689 and MAE = 11.43 are slightly better than ridge. But the paired median delta is small (+0.0023), the CIs overlap widely, and the same elastic net falls to 0.3407 vs ridge 0.3906 on HCP2016.
2. **RBF kernel ridge is close to ridge but does not beat it.** On ABIDE II HCP2016 its median r is 0.3900 (delta -0.0005 vs ridge; it beat ridge in 0/5 split designs), while R² = 0.1484 and MAE = 11.15 are essentially the same as ridge. On ABIDE I CC200 its median r is 0.2393 (delta -0.0133 vs ridge; it beat ridge in 0/5 split designs). On HCP2016 the kernel chose the smallest gamma multiplier (0.25) in 30/30 folds and the smallest alpha (0.001) in 15/30 folds, so there it sat at the smoothest corner of its pre-registered grid and behaved almost like the linear ridge. On CC200 it chose interior values (gamma multiplier 1.0 in 24/30 folds, alpha 1.0 in 25/30 folds) and still came in below ridge. So the absence of nonlinear gain is not only a grid-boundary effect. The grid was not extended after seeing results.
3. **Gradient boosting and the MLP trail ridge; elastic net is mixed.** Gradient boosting on 100 edge PCs gives median r = 0.2805 on HCP2016 and 0.1561 on CC200; the small MLP on 100 edge PCs gives 0.3266 and 0.1494. Both are clearly below ridge on both datasets and beat ridge on no split design. Elastic net gives 0.3407 on HCP2016 (below ridge 0.3906) and 0.2633 on CC200 (slightly above ridge 0.2527). Elastic net preferred `l1_ratio = 0.1` in 30/30 HCP2016 folds, while on CC200 it split between 0.1 (13/30), 0.5 (13/30) and 0.9 (4/30). The MLP chose its largest weight decay (1.0) in 29 to 30 of 30 folds for every model and dataset.
4. **The compact interpretable set carries signal, but much less than full edges.** Best compact models: Elastic net (compact features) on HCP2016, median r = 0.2246; Ridge (compact features) on CC200, median r = 0.2142. All compact rows sit well below ridge on full edges (0.3906 and 0.2527). The compact set is only 258 / 437 coarse features and uses data-driven networks fitted on training data; it summarizes the connectome but loses most of the weak edge-level signal the linear model uses.
5. **No owner target is met, and the result matches the Experiment 5 ceiling.** No model reached median r >= 0.50 or beat the published record 0.46 on either dataset. Only 0 of 100 model-split evaluations reached r >= 0.50; the best single split in any row is 0.4116. Best high/low accuracy is 57.32% by the formula and 62.82% empirically, below the 65% checkpoint and far below the 90% goal. This is what the Experiment 5 reliability calculation expects: 6-minute ABIDE scans point to an attainable r near 0.25 to 0.35, and stronger function classes do not change the limit.

#### Caveats and honesty notes

- **5 splits, not 20.** Experiment 6 uses the first 5 Experiment 2 site-grouped 6-fold designs. Medians over 5 designs are noisier than the 20-split Experiment 2 medians. The full-edge ridge reference reproduces the Experiment 3/4 first-5 reference exactly (CC200 0.2527, HCP2016 0.3906), so the comparison is on identical people, folds and tuning rules.
- **Edge input for trees and the MLP.** Gradient boosting and the MLP on the edge side use the top 100 training-only edge PCs, not all edges. RBF kernel ridge and elastic net use all edges. This is a practical compute choice stated in every table row; the compact feature set also includes 20 edge PCs.
- **KRR grid boundaries differ by dataset.** On HCP2016 RBF kernel ridge selected the smallest gamma multiplier (0.25) in 30/30 folds and alpha 0.001 in 15/30 folds, the smoothest corner of the pre-registered grid. On CC200 it selected interior values (gamma multiplier 1.0 in 24/30, alpha 1.0 in 25/30). The pre-registered grids were not extended after seeing results, so a different grid was not tested.
- **Compact feature definitions were fixed in advance.** The 8 networks come from KMeans on outer-training mean raw Fisher-z ROI profiles. Block means, node strength and modularity use subject-z-scored edges. Global efficiency uses the top 10% strongest edges per person as an unweighted binary graph. Top-20 PCs come from the training residualised standardised edge matrix. Different definitions could give different numbers.
- **No test leakage.** Feature scaling, covariate models, target residualisation, network assignment, PCA bases and all inner 4-fold CV tuning use outer-training subjects only. Test sites never enter any fit or hyperparameter choice.
- **Bootstrap CIs describe the median replicate.** The 5 split designs resample the same cohort; their range measures sensitivity to random site grouping, not independent-sample uncertainty. Subject and site-cluster bootstrap CIs (2,000 resamples) are computed on the median-r replicate's out-of-fold predictions.
- **Stochastic learners.** Gradient boosting and the MLP use fixed `random_state=0`; other seeds may move them slightly. The ablation and denoising variants from Experiments 3/4 were not re-run for these models.
- **No data, matrices or caches are committed.** The ABIDE I CC200 and ABIDE II HCP2016 files were built with `experiments/data_prepare.py` and `experiments/data_prepare_abide2.py` into `/tmp/abide_exp`; only code and result JSONs are in the repository.

#### Artifacts

- Shared helpers and pre-registered design: `experiments/exp6_common.py`
- Graph feature cache builder: `experiments/exp6_features.py`
- Fold evaluator: `experiments/exp6_nonlinear.py`
- Combiner: `experiments/exp6_combine.py`
- Site updater: `experiments/exp6_site_update.py`
- Combined results: `experiments/results/exp6_results.json`
- Per-dataset results: `experiments/results/exp6_cc200.json`, `experiments/results/exp6_abide2_hcp.json`
- Runtime: ABIDE II HCP2016 2269.5 s, ABIDE I CC200 784.6 s on the 4-core VM (4 fold workers; the CC200 run was resumed from cached folds after one runner restart).

## Queue update after Experiment 6

- **Experiment 6 complete: nonlinear and compact-feature negative.** RBF kernel ridge, gradient boosting and a small MLP did not beat the fixed linear ridge on either dataset; elastic net edged above ridge on ABIDE I CC200 only (0.2633 vs 0.2527) but lost on ABIDE II HCP2016 (0.3407 vs 0.3906). The compact interpretable feature set carried weaker signal. No model reached r >= 0.50, 65% high/low accuracy or the 90% goal.
- **Next focus remains the target and the data.** Longer or repeated scans, better IQ measurement and richer brain features are needed. Experiment 5 showed that 6-minute ABIDE reliability limits observed r to about 0.25 to 0.35; stronger model classes do not remove that limit.
- **External replication stays queued.** Recheck the best pre-registered recipe on an independent cohort with repeated scans; ABIDE II remains the strongest result and test-retest had only 18 pairs.

<!-- EXP24GT_NOTE_START -->
## Experiment 24 - Subject-similarity gating and CPM node-strength input

**Date:** 2027-01-01. **Status:** complete. **Cohort:** exact exp20/exp17 HCP Young Adult, n = 960. **Seeds:** the same 20 fresh family-batch-grouped split designs (20270103 + 1000*r; 10 folds; inner 4-fold subject-unique tuning). **Paired against:** 0.6802 seven-input stack. **Record line:** unchanged at 0.6802. **Aggregate-only JSON:** `experiments/results/exp24_gate_results.json`.

### Plain answer

- Gating local experts: median r = 0.6771 [95% CI 0.6696, 0.6835]; paired delta vs 0.6802 = -0.0026 [-0.0046, +0.0004], 1/20 seeds improved; delta R2 = -0.0074; delta MAE = +0.072. Stack8 with CPM node-strength input: median r = 0.6802 [95% CI 0.6706, 0.6853]; paired delta vs 0.6802 = +0.0000 [-0.0000, +0.0000], 0/20 seeds improved (19/20 tied; 1/20 lower by 0.00003 or less); delta R2 = +0.0000; delta MAE = +0.000. CPM score alone median r = 0.4194 [95% CI 0.3975, 0.4367]; recomputed stack7 median r = 0.6802 (exp20 published 0.6802). Gating width: chosen grid counts {'0.25': 0, '0.5': 7, '0.75': 14, '1.0': 10, '1.5': 7, '2.0': 7, '3.0': 0, '4.0': 0, '6.0': 0, '8.0': 0, '12.0': 0, '16.0': 155}; median chosen width = 16.00x median pairwise connectivity distance (Q25-Q75 16.00-16.00; h median = 11.8384); 155/200 outer folds chose the top grid value 16x, where inner MSE was nearly flat; gate effective N median 48.0. CPM input weight in stack8: median 0.0000, mean 0.0000, nonzero 0.5% of folds (1/200). Neither change helps: subject-similarity gating and the CPM node-strength input do not beat the 0.6802 record with a fresh-seed paired interval above zero; the record stays 0.6802. The honest ceiling for this HCP Young Adult dataset is about r = 0.68 with these open task, rest and 86-contrast features: the 0.6802 record (and the 0.6799 stack at n=979 in exp23) stands.
- **One-line verdict:** Neither change helps: subject-similarity gating and the CPM node-strength input do not beat the 0.6802 record with a fresh-seed paired interval above zero; the record stays 0.6802.
- **Honest ceiling:** The honest ceiling for this HCP Young Adult dataset is about r = 0.68 with these open task, rest and 86-contrast features: the 0.6802 record (and the 0.6799 stack at n=979 in exp23) stands.
- **Needs from the owner:** No action on the record. HCP Young Adult is saturated on sample size (exp23) and on these feature and model changes. To test whether accuracy above about r = 0.68 is possible, a larger external cohort behind a data agreement is needed, with preprocessed MNI BOLD or fMRIPrep derivatives, resting and working-memory task runs, full-scale IQ, and more than one site/scanner.

### 1. Data, validation and protocol

- **Cohort and splits:** exact 960-subject exp20/exp17 HCP Young Adult cohort, same features and same 20 fresh family-batch-grouped split designs as exp20. Recomputed stack7 matches the published 0.6802 result on every seed: median r = 0.6802; paired delta vs exp20 = +0.0000 [+0.0000, +0.0000] (0/20 first-named better; excludes zero: False).
- **Schaefer-400 rest extraction:** no Schaefer-400 resting FC cache existed, so exact-S3 Schaefer-200 and Schaefer-400 rest edges were streamed for all 960 subjects from four cleaned MSMAll ICA-FIX runs (raw images not kept). Extracted Schaefer-200 edges reproduce the cached exp20 matrix: raw max abs 0.0; row-z max abs 0.0; validation_ok = True (n = 960).
- **Change 1 — subject-similarity gating:** connectivity space is exact-S3 Schaefer-200 resting FC row-z (19,900 edges) with mean squared edge difference. 48 local weighted-ridge experts (free intercept, fixed ridge alpha 1.0) have centres chosen deterministically by farthest-point sampling of training subjects (training medoid first). Each expert is weighted toward training subjects near its centre with a Gaussian in connectivity distance; a test subject is predicted by the Gaussian similarity-gated average of expert predictions. Features are the seven base inputs plus the full stack7 score (8 features). Neighbourhood width is tuned from 12 values (0.25-16x median pairwise RMS edge difference) by inner 4-fold subject-unique CV inside each outer-training fold only; no outer-test target enters.
- **Change 2 — CPM-style edge selection:** resting FC at Schaefer-200 (19,900 edges) and Schaefer-400 (79,800 edges) is residualised on age, sex and seven task motions with training coefficients. In each outer-training fold, positive and negative networks are selected separately by Pearson correlation with the residualised target at two-sided p<0.01 (threshold fixed, not tuned). Node strength is the sum of selected residualised edge values incident to each parcel, separately for 200 positive, 200 negative, 400 positive and 400 negative networks (1,200 features, standardised on training rows). A nested ridge score on these features (inner 4-fold subject-unique alpha tuning) is one extra stack input (stack8). Outer-test CPM scores select edges on outer-training rows only; the outer-training OOF CPM score used to tune alpha and fit the stack re-selects edges inside each inner fold on inner-training rows only.

### 2. Results on the 20 fresh seeds

| Model | Median r [95% CI] | R² median | MAE median (IQ pts) |
| --- | --- | --- | --- |
| Recomputed stack7 (five scales + rest + 86-contrast) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 |
| Change 1: subject-similarity gated local experts | 0.6771 [0.6696, 0.6835] | 0.4537 | 11.987 |
| Change 2: CPM node-strength score alone | 0.4194 [0.3975, 0.4367] | 0.1734 | 14.751 |
| Stack8 (seven inputs + CPM node-strength input) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 |

### 3. Paired fresh-seed comparisons against 0.6802

Delta r, delta R² and delta MAE are first named config minus second named config, paired on the same 20 fresh seeds. Intervals are the 2.5th-97.5th percentiles of the 20 paired deltas. Seeds improved counts seeds where the first named config has higher r.

| Comparison | Median Δr | Paired 95% interval | Seeds improved | Excludes zero | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- |
| Gating local experts minus exp20 0.6802 | -0.0026 | [-0.0046, +0.0004] | 1/20 | no | -0.0074 | +0.072 |
| Stack8 (+CPM input) minus exp20 0.6802 | +0.0000 | [-0.0000, +0.0000] | 0/20 | no | +0.0000 | +0.000 |
| CPM score alone minus exp20 0.6802 | -0.2577 | [-0.2835, -0.2477] | 0/20 | yes | -0.2864 | +2.809 |
| Recomputed stack7 minus exp20 0.6802 (sanity) | +0.0000 | [+0.0000, +0.0000] | 0/20 | no | +0.0000 | +0.000 |
| Gating minus recomputed stack7 | -0.0026 | [-0.0046, +0.0004] | 1/20 | no | -0.0074 | +0.072 |
| Stack8 minus gating | +0.0026 | [-0.0004, +0.0046] | 19/20 | no | +0.0074 | -0.072 |

### 4. Weights, chosen width and CPM selection

**Gating expert weights** (standardised features; expert coefficient median and mean within fold, then across 200 outer folds):

| Gating feature | Median expert coef | Mean expert coef | Q25–Q75 of median | Median of mean coef |
| --- | --- | --- | --- | --- |
| schaefer100_task | 0.9551 | 0.9601 | 0.9230–1.0025 | 0.9552 |
| schaefer200_task | 1.4290 | 1.4178 | 1.3502–1.4790 | 1.4293 |
| schaefer400_task | 1.4827 | 1.4866 | 1.4433–1.5333 | 1.4840 |
| schaefer600_task | 1.4213 | 1.4245 | 1.3637–1.4859 | 1.4213 |
| schaefer1000_task | 1.6244 | 1.6335 | 1.5758–1.7045 | 1.6253 |
| rest_block_exact_s3_schaefer200 | 1.6813 | 1.6812 | 1.5788–1.7737 | 1.6813 |
| full86_contrast | 2.2609 | 2.2660 | 2.1955–2.3538 | 2.2610 |
| full_stack7_score | 2.1012 | 2.0976 | 2.0533–2.1320 | 2.1012 |
| intercept | 114.234 | 114.216 | — | — |

**Chosen neighbourhood width** (multiplier of median pairwise RMS edge difference; tuned on inner folds only):

| Width grid multiplier | Median chosen multiplier | Outer folds choosing | Share of 200 folds |
| --- | --- | --- | --- |
| 0.25× | 16.00× | 0 | 0.0% |
| 0.5× | — | 7 | 3.5% |
| 0.75× | — | 14 | 7.0% |
| 1× | — | 10 | 5.0% |
| 1.5× | — | 7 | 3.5% |
| 2× | — | 7 | 3.5% |
| 3× | — | 0 | 0.0% |
| 4× | — | 0 | 0.0% |
| 6× | — | 0 | 0.0% |
| 8× | — | 0 | 0.0% |
| 12× | — | 0 | 0.0% |
| 16× | — | 155 | 77.5% |

Chosen width summary: median 16.00x (Q25-Q75 16.00-16.00; range 0.50-16.00x); chosen h median 11.8384 (Q25-Q75 11.8384-11.8384); gate effective N median 48.0 (Q25-Q75 48.0-48.0); max gate weight median 0.021.

**Stack8 NNLS weights** (200 outer folds; CPM node strength is the new input):

| Stack8 input | Median weight | Mean | Q25–Q75 | Nonzero | ≥0.05 | ≥0.10 |
| --- | --- | --- | --- | --- | --- | --- |
| schaefer100_task | 0.0000 | 0.0000 | 0.0000–0.0000 | 0.0% | 0.0% | 0.0% |
| schaefer200_task | 0.0153 | 0.0679 | 0.0000–0.1292 | 57.5% | 41.0% | 31.5% |
| schaefer400_task | 0.1135 | 0.1288 | 0.0000–0.2024 | 72.0% | 58.0% | 53.0% |
| schaefer600_task | 0.0000 | 0.0106 | 0.0000–0.0000 | 10.5% | 7.0% | 4.5% |
| schaefer1000_task | 0.2202 | 0.2391 | 0.1162–0.3690 | 93.0% | 87.0% | 80.0% |
| rest_block_exact_s3_schaefer200 | 0.2407 | 0.2397 | 0.2116–0.2632 | 100.0% | 100.0% | 100.0% |
| full86_contrast | 0.5062 | 0.5105 | 0.4725–0.5616 | 100.0% | 100.0% | 100.0% |
| cpm_node_strength | 0.0000 | 0.0000 | 0.0000–0.0000 | 0.5% | 0.0% | 0.0% |
| intercept | -22.334 | -22.448 | — | — | — | — |

- **CPM input weight:** median 0.0000, mean 0.0000, nonzero in 0.5% of 200 outer folds; at least 0.05 in 0.0% and at least 0.10 in 0.0%.
- **CPM node-strength score:** 1200 features (200 positive, 200 negative, 400 positive, 400 negative); edge-selection two-sided p threshold 0.01; inner edge selection: each inner fold selects its own edges on inner-training rows only. Ridge alpha median 1e+04 (Q25-Q75 1e+04-1e+04).

**CPM selected edges per outer-training fold** (outer-test score edges):

| Network | Median selected edges | Mean | Q25–Q75 | Min–max |
| --- | --- | --- | --- | --- |
| schaefer200 positive | 1087 | 1089.0 | 960–1207 | 733–1550 |
| schaefer200 negative | 1326 | 1337.6 | 1171–1480 | 932–1877 |
| schaefer400 positive | 3738 | 3763.0 | 3264–4211 | 2374–5401 |
| schaefer400 negative | 4602 | 4641.5 | 3998–5175 | 3086–6737 |

### 5. Record decision and verdict

- **Record set:** NO. Rule: record changes only if a fresh-seed paired 95% interval against 0.6802 is above zero; if both qualify, higher median r is used
- **Record line:** before 0.6802; after 0.6802.
- **Intervals above zero:** gating False (excludes zero: False); stack8 False (excludes zero: False); qualifying models: []; winner: None.
- **What was found:** Gating local experts: median r = 0.6771 [95% CI 0.6696, 0.6835]; paired delta vs 0.6802 = -0.0026 [-0.0046, +0.0004], 1/20 seeds improved; delta R2 = -0.0074; delta MAE = +0.072. Stack8 with CPM node-strength input: median r = 0.6802 [95% CI 0.6706, 0.6853]; paired delta vs 0.6802 = +0.0000 [-0.0000, +0.0000], 0/20 seeds improved (19/20 tied; 1/20 lower by 0.00003 or less); delta R2 = +0.0000; delta MAE = +0.000. CPM score alone median r = 0.4194 [95% CI 0.3975, 0.4367]; recomputed stack7 median r = 0.6802 (exp20 published 0.6802). Gating width: chosen grid counts {'0.25': 0, '0.5': 7, '0.75': 14, '1.0': 10, '1.5': 7, '2.0': 7, '3.0': 0, '4.0': 0, '6.0': 0, '8.0': 0, '12.0': 0, '16.0': 155}; median chosen width = 16.00x median pairwise connectivity distance (Q25-Q75 16.00-16.00; h median = 11.8384); 155/200 outer folds chose the top grid value 16x, where inner MSE was nearly flat; gate effective N median 48.0. CPM input weight in stack8: median 0.0000, mean 0.0000, nonzero 0.5% of folds (1/200). Neither change helps: subject-similarity gating and the CPM node-strength input do not beat the 0.6802 record with a fresh-seed paired interval above zero; the record stays 0.6802. The honest ceiling for this HCP Young Adult dataset is about r = 0.68 with these open task, rest and 86-contrast features: the 0.6802 record (and the 0.6799 stack at n=979 in exp23) stands.
- **Needs from the owner:** No action on the record. HCP Young Adult is saturated on sample size (exp23) and on these feature and model changes. To test whether accuracy above about r = 0.68 is possible, a larger external cohort behind a data agreement is needed, with preprocessed MNI BOLD or fMRIPrep derivatives, resting and working-memory task runs, full-scale IQ, and more than one site/scanner.

### 6. Caveats

- One cohort only (HCP Young Adult, 960 all-7-task-complete subjects); no external or out-of-site claim.
- Gating uses exact-S3 Schaefer-200 rest connectivity as the subject-similarity space and 48 training-set local experts with fixed ridge alpha 1.0; only the neighbourhood width is tuned on inner folds. Local experts use the seven base scores plus the stack7 score as features.
- Gating width selection hit the upper edge of the pre-set grid: 155 of 200 outer folds chose 16x median pairwise connectivity distance; the other 45 folds chose 0.5-2x. Inner MSE was nearly flat across wider values, so 16x is a boundary/near-tie choice; widths above 16x were not tested. Gated predictions still fell below stack7.
- CPM stack8 input weight was zero in 199 of 200 outer folds; the single nonzero weight was 0.0045. Stack8 OOF predictions are identical to stack7 in 19 of 20 seeds; in the remaining seed one fold differs by at most 0.09 IQ points and its seed r is lower by 0.00003.
- CPM uses a pre-specified two-sided edge-selection threshold p<0.01 at both 200 and 400 scales; the threshold is not tuned. Node strength combines positive and negative networks at both scales through one ridge score, giving one extra stack input rather than one input per scale.
- Schaefer-400 exact-S3 rest edges were newly extracted for the 960 subjects; the same pipeline reproduced the cached exp20 Schaefer-200 edges (validation in prepare_validation). Node-strength features are derived from row-z resting FC residualised on age, sex and seven task motions.
- Pairwise fresh-seed intervals are percentiles over the 20 pre-specified seeds; they reflect split-design variability conditional on these 960 subjects, not subject-sampling or cross-cohort uncertainty.
- Recomputed stack7 reproduces the exp20 0.6802 result on every seed and its OOF predictions are identical to exp20 (max abs difference 0.0); paired deltas are against that same baseline.
- The honest ceiling is empirical for this dataset and feature set: about r = 0.68; it is not a universal ceiling on IQ prediction from brain measures.

**Aggregate JSON:** `experiments/results/exp24_gate_results.json` (also served at `/exp24_gate_results.json`). Aggregate metrics, intervals, weights and protocol metadata only; no subject rows, subject IDs, raw images or credentials.

<!-- EXP24GT_NOTE_END -->

<!-- EXP26POOL_NOTE_START -->
## Experiment 26 - Pooled HCP Young Adult + ABIDE II training and independent cross-checks

**Date:** 2027-01-01. **Status:** complete. **Cohorts:** public HCP Young Adult bandpassed connectomes (Schaefer-200 resting FC) + ABIDE II DCAN dense resting timeseries (matching Schaefer-200, n = 866, 16 sites). **Seeds:** 20 fresh seeds (20270126 + 1000*r), 5 outer folds; HCP folds family-batch grouped (20 batches), ABIDE folds site-grouped. **Record line:** unchanged at 0.6802. **Aggregate-only JSON:** `experiments/results/exp26_pool_results.json`, `experiments/results/exp26_pool_crosscheck_abide_struct.json`, `experiments/results/exp26_pool_crosscheck_hcp_blocks.json`, `experiments/results/exp26_pool_crosscheck_pooled_multiscale.json`.

### Plain answer

- **Pooled training does not beat HCP-only training; it hurts both cohorts.** On matched Schaefer-200 resting FC (19,900 edges, subject row-z) with age and sex covariates, HCP-only reaches mean-OOF r = 0.4781 [bootstrap 95% CI 0.4304, 0.5201] on HCP (n = 1079); ABIDE-II-only reaches r = 0.2994 [0.2367, 0.3624] on ABIDE II (n = 866). Pooled per-cohort feature z-scoring gives HCP r = 0.4631 [0.4151, 0.5044], ABIDE II r = 0.2286 [0.1689, 0.2909] and pooled z-scale r = 0.3623 [0.3237, 0.4014] (n = 1945). Paired on the same 20 seeds, pooled minus HCP-only on HCP is median delta r = -0.0168 (split 95% interval [-0.0282, -0.0037], 0/20 seeds better; subject-bootstrap delta [-0.0338, +0.0048]); pooled minus ABIDE-only on ABIDE II is median delta r = -0.0804 ([-0.1143, -0.0551], 0/20 seeds better; bootstrap [-0.1333, -0.0131]). Adding a cohort indicator to the ridge gives the same r to displayed precision (pooled delta r = +0.0000 [-0.0000, +0.0000], 12/20 seeds better, bootstrap [-0.0000, +0.0000]). The record stays 0.6802.
- **One-line verdict:** Pooled HCP + ABIDE II training does not beat HCP-only training and slightly lowers both cohorts; a cohort indicator adds nothing; the 0.6802 record is unchanged.
- **Cross-check verdict:** (1) The public resting-FC block still carries substantial weight when added to task-200 FC (stack 0.5618 vs task-200 0.4960, paired median delta r = +0.0678 [0.0474, 0.0804], 20/20 seeds better; rest-200 median weight 0.3519, nonzero 100% of folds); exact-S3 Schaefer-200 rest weights could not be re-extracted without the HCP S3 key. (2) Same-modality multi-scale stacks do not beat one scale: rest100+rest200 stack minus rest200 median delta r = -0.0026 [-0.0105, +0.0029], 6/20 seeds better; task100+task200 stack minus task200 -0.0026 [-0.0103, +0.0059], 6/20; pooled rest200+rest100 concatenated ridge minus rest200 pooled delta r = +0.0007 [-0.0040, +0.0068], 12/20; no fresh-seed paired interval excludes zero positively. (3) Cortical thickness adds nothing on ABIDE II: thickness alone r = -0.0396 [-0.1044, +0.0245]; rest-200+thickness stack 0.2719 vs rest-200 0.2891, median delta r = -0.0170 [-0.0493, -0.0019], 0/20 seeds better; thickness median NNLS weight 0.0000 (nonzero 22% of folds), rest-200 weight 0.4609 (100%).
- **Needs from the owner:** exact-S3 rest, HCP task-activation multi-scale blocks and HCP structural/diffusion blocks need HCP S3 credentials (`~/hcp-s3.txt` or equivalent) or restored cleaned caches; the exp25 cohorts (OpenNeuro ds007286, ds005237, ds004796) were not present in the shared cache or repo while exp26 ran and are therefore not pooled here. No site deployment or other experiment edits were made.

### 1. Data, validation and protocol

- **HCP Young Adult (public release):** LLNL/UCSD bandpassed non-GSR connectomes, Schaefer-2018 200-parcel resting FC (19,900 Fisher-z edges; per-run matrices clipped to +/-0.9999, averaged over available REST1/2 LR/RL runs; 1014 of 1079 subjects had 4 rest runs, the rest 1-3). Target `CogTotalComp_AgeAdj`; covariates age (band midpoint) and sex. After finite target/age/sex/rest filtering n = 1079; all 1079 appeared in the 20 Brainmarks family-batch assignments. Public motion measures were unavailable; covariates are age and sex only.
- **ABIDE II (fcp-indi DCAN):** `task-rest_bold_desc-filtered_timeseries.dtseries.nii` parcellated with the same Schaefer-2018 200-parcel atlas (19,900 edges; average Fisher-z), target FIQ from the exp18 phenotype table; n = 866 across 16 sites (all 866 have cortical thickness, 360 HCP2016 parcels). Covariates age and sex only, matching HCP; site labels are used only for site-grouped folds.
- **Pooled model:** features are row-z per subject, then per-cohort feature z-scoring fitted on outer-training rows only; target z-scored per cohort with outer-training mean/SD; features and target residualised on age/sex with per-cohort outer-training coefficients; a shared ridge (GCV alpha grid 0.01-100000 on outer-training rows only) is fitted on concatenated residualised rows. Test predictions are mapped back to raw IQ units per cohort, and harmonised z-scale predictions are used for pooled r. The second run appends a cohort indicator column to the ridge. HCP-only and ABIDE-II-only baselines use the same single-cohort pipeline and the same outer folds.
- **Public-data caveat:** the exact-S3 Schaefer-200 rest block, exact task-activation 5-scale blocks, and HCP thickness/area/myelin/subcortical/diffusion blocks from the record pipeline could not be re-extracted in this session (HCP S3 access is not available and prior clean caches are permission-protected). The cross-checks therefore use public matched rest/task FC (100 and 200 parcels) and ABIDE II cortical thickness as independent proxies, not the exact record inputs.
- **No leakage:** feature scaling, target z-scoring, covariate residualisation, alpha choice and NNLS stack weights use outer-training rows only; inner 4-fold splits (family-batch-grouped for HCP, site-grouped for ABIDE II) generate the OOF base scores used to fit stack weights. All caches and subject-level matrices remain outside git.

### 2. Primary pooled results (20 fresh seeds, 5 folds)

Mean-OOF r is the Pearson correlation of predictions averaged over seed-specific OOF predictions (bootstrap 95% CI resamples subjects within cohort/pool, 1,000 resamples). Median seed r and split 95% CI are over the 20 seeds. Pooled z-scale r concatenates within-cohort z-scored target predictions.

| Model | n HCP | HCP r [bootstrap 95% CI] | HCP median r [split CI] | n ABIDE | ABIDE r [bootstrap 95% CI] | ABIDE median r [split CI] | Pooled r [bootstrap 95% CI] | Pooled median r [split CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HCP-only | 1079 | 0.4781 [0.4304, 0.5201] | 0.4486 [0.4250, 0.4628] | - | - | - | - | - |
| ABIDE-II-only | - | - | - | 866 | 0.2994 [0.2367, 0.3624] | 0.2877 [0.2481, 0.3089] | - | - |
| Pooled, per-cohort feature z-scoring | 1079 | 0.4631 [0.4151, 0.5044] | 0.4310 [0.4116, 0.4471] | 866 | 0.2286 [0.1689, 0.2909] | 0.2049 [0.1673, 0.2309] | 1945 | 0.3623 [0.3237, 0.4014] | 0.3295 [0.3153, 0.3493] |
| Pooled, per-cohort feature z-scoring + cohort indicator | 1079 | 0.4631 [0.4151, 0.5044] | 0.4310 [0.4116, 0.4471] | 866 | 0.2286 [0.1689, 0.2909] | 0.2049 [0.1673, 0.2309] | 1945 | 0.3623 [0.3237, 0.4014] | 0.3295 [0.3153, 0.3493] |

### 3. Paired fresh-seed pooled comparisons

Delta r is first-named minus second-named on the same 20 seeds; split interval is 2.5th-97.5th percentile of the 20 paired seed deltas; bootstrap delta interval resamples subjects from the mean-OOF predictions. Positive-excluding-zero is the record-change criterion; all are false.

| Comparison | Median delta r | Paired split 95% interval | Seeds first-named better | Mean-OOF delta r | Subject-bootstrap delta 95% interval | Excludes zero (positive) |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled z minus HCP-only on HCP | -0.0168 | [-0.0282, -0.0037] | 0/20 | -0.0150 | [-0.0338, +0.0048] | no |
| Pooled z + indicator minus HCP-only on HCP | -0.0168 | [-0.0282, -0.0037] | 0/20 | -0.0150 | [-0.0338, +0.0048] | no |
| Pooled z minus ABIDE-only on ABIDE II | -0.0804 | [-0.1143, -0.0551] | 0/20 | -0.0708 | [-0.1333, -0.0131] | no |
| Pooled z + indicator minus pooled z on pooled | +0.0000 | [-0.0000, +0.0000] | 12/20 | -0.0000 | [-0.0000, +0.0000] | no |

### 4. Cross-check 1: does the rest score still carry weight?

Public HCP-YA LLNL/UCSD bandpassed rest and task FC at Schaefer-100 and -200; n = 1076 with finite rest and task features; 20 fresh seeds x 5 family-batch-grouped folds; block scores are ridge predictions from inner 4-fold OOF tuning, and NNLS weights are fitted on inner-OOF base scores inside each outer-training fold only. This is the public-FC proxy for the exact-S3 rest-score claim.

| Block or NNLS stack | Mean-OOF r [bootstrap 95% CI] | Median seed r [split CI] |
| --- | --- | --- |
| Rest-100 alone | 0.3713 [0.3180, 0.4246] | 0.3328 [0.2985, 0.3634] |
| Rest-200 alone | 0.4715 [0.4241, 0.5164] | 0.4393 [0.4247, 0.4573] |
| Task-100 alone | 0.4414 [0.3902, 0.4889] | 0.4076 [0.3759, 0.4262] |
| Task-200 alone | 0.4960 [0.4510, 0.5384] | 0.4670 [0.4511, 0.4922] |
| Rest100 + Rest200 stack | 0.4690 [0.4217, 0.5147] | 0.4382 [0.4220, 0.4531] |
| Task100 + Task200 stack | 0.4945 [0.4488, 0.5373] | 0.4653 [0.4457, 0.4908] |
| Rest200 + Task200 stack | 0.5618 [0.5208, 0.6003] | 0.5331 [0.5198, 0.5491] |
| All four blocks stack | 0.5627 [0.5214, 0.6027] | 0.5332 [0.5194, 0.5505] |

- **Rest block weight:** in Rest200+Task200 stack, median NNLS weight is 0.3519 (mean 0.3541, Q25-Q75 0.3299-0.3769, nonzero 100% of folds) for Rest200 and 0.4165 (mean 0.4213, Q25-Q75 0.3980-0.4506, nonzero 100%) for Task200. In the all-four stack, median weights are Rest100 0.0466 (nonzero 93%), Rest200 0.3098 (100%), Task100 0.1260 (99%), Task200 0.3070 (100%).
- **Add rest vs task-only:** Rest200+Task200 minus Task200 median delta r = +0.0678 [split 0.0474, 0.0804], 20/20 seeds better, bootstrap delta [0.0416, 0.0902]. All four minus Task200 delta r = +0.0661 [0.0492, 0.0808], 20/20, bootstrap [0.0415, 0.0916].
- **Verdict:** the public resting-FC block clearly carries weight alongside task FC; exact-S3 rest coefficients could not be verified without HCP S3 credentials.

### 5. Cross-check 2: does the multi-scale stack beat one scale?

| Comparison | Median delta r | Paired split 95% interval | Seeds first-named better | Mean-OOF delta r | Subject-bootstrap delta 95% interval | Excludes zero (positive) |
| --- | --- | --- | --- | --- | --- | --- |
| Rest100+Rest200 stack minus Rest200 (HCP public, n = 1076) | -0.0026 | [-0.0105, +0.0029] | 6/20 | -0.0025 | [-0.0104, +0.0064] | no |
| Task100+Task200 stack minus Task200 (HCP public, n = 1076) | -0.0026 | [-0.0103, +0.0059] | 6/20 | -0.0014 | [-0.0109, +0.0080] | no |
| Pooled rest200+rest100 concatenated ridge minus pooled rest200 (n = 1945) | +0.0007 | [-0.0040, +0.0068] | 12/20 | +0.0001 | [-0.0057, +0.0063] | no |
| Pooled multiscale minus rest200 on HCP (n = 1079) | -0.0024 | [-0.0075, +0.0025] | 5/20 | -0.0031 | [-0.0102, +0.0046] | no |
| Pooled multiscale minus rest200 on ABIDE II (n = 866) | +0.0043 | [-0.0020, +0.0135] | 16/20 | +0.0046 | [-0.0060, +0.0155] | no |

- **Pooled multi-scale model:** pooled rest100 alone r = 0.2757 [0.2303, 0.3240], pooled rest200 0.3623 [0.3237, 0.4014], pooled concatenated rest200+rest100 0.3624 [0.3227, 0.4024]; per-cohort values for multiscale: HCP 0.4601 [0.4135, 0.5021], ABIDE II 0.2332 [0.1740, 0.2973].
- **Verdict:** same-modality multi-scale stacks did not beat the single best scale on public rest or task FC or in the pooled rest model; the strong gain in the HCP five-block stack comes from adding the resting modality to task FC, not from stacking additional scales of the same modality (all-four 0.5627 vs Rest200+Task200 0.5618). Exact five-scale task-activation coefficients cannot be verified without the HCP task caches.

### 6. Cross-check 3: do structural blocks add nothing?

ABIDE II n = 866, 16 sites; rest-200 FC block and 360-parcel HCP2016 cortical thickness block; 20 fresh seeds x 5 site-grouped folds; NNLS stack weights on inner 4-fold site-grouped OOF scores.

| Block or stack | Mean-OOF r [bootstrap 95% CI] | Median seed r [split CI] |
| --- | --- | --- |
| Rest-200 alone | 0.2891 [0.2246, 0.3513] | 0.2767 [0.2342, 0.2978] |
| Cortical thickness alone | -0.0396 [-0.1044, +0.0245] | -0.0279 [-0.1182, +0.0264] |
| Rest-200 + thickness stack | 0.2719 [0.2090, 0.3312] | 0.2623 [0.1943, 0.2932] |

- **Thickness weight:** median NNLS weight 0.0000 (mean 0.0258, Q25-Q75 0.0000-0.0000, nonzero 22% of folds); rest-200 weight median 0.4609 (mean 0.4680, Q25-Q75 0.4271-0.5048, nonzero 100%).
- **Stack minus rest-200:** median delta r = -0.0170 [split -0.0493, -0.0019], 0/20 seeds better, bootstrap delta [-0.0237, -0.0111]. **Verdict:** thickness adds nothing and the stack is slightly below rest-200 alone, consistent with the published structural-blocks-add-nothing claim; HCP thickness/area/myelin/subcortical/diffusion blocks were not available to re-test directly.

### 7. Record decision and verdict

- **Record set:** NO. Rule: record changes only if a fresh-seed paired 95% interval against 0.6802 is above zero. No exp26 candidate is above zero; the record line stays before 0.6802, after 0.6802.
- **What was found:** pooled HCP+ABIDE II per-cohort harmonised ridge does not beat HCP-only on HCP (delta r -0.0168, 0/20 seeds better) or ABIDE-only on ABIDE II (delta r -0.0804, 0/20); cohort indicator adds zero (delta r +0.0000); pooled z-scale r = 0.3623 [0.3237, 0.4014] on n = 1945. Independent public-data cross-checks support the rest-block carry-weight claim (public rest200 added to task200: delta r +0.0678, 20/20), do not support a same-modality multi-scale stack gain (rest2 -0.0026, task2 -0.0026, pooled multiscale +0.0007; all intervals include zero), and support structural thickness adding nothing on ABIDE II (stack -0.0170, 0/20; thickness weight 0 in 78% of folds).
- **Needs from the owner:** (1) HCP S3 credentials (`~/hcp-s3.txt` or project secret) or restored clean caches to reproduce exact-S3 Schaefer-200 rest, the five task-activation scales and HCP structural/diffusion blocks; (2) completed exp25 feature/cache files for OpenNeuro ds007286, ds005237 and ds004796 to include those cohorts in the pool; (3) no action on the 0.6802 record; the site was not deployed.

### 8. Caveats

- Public HCP cohort n = 1079 differs from the 960-subject exp20 cohort because public bandpassed connectomes and target availability do not impose the record's all-7-task/structural/diffusion completeness filters; 1014 subjects had all four rest runs and 65 had 1-3. HCP public motion is unavailable, so covariates are age and sex only.
- ABIDE II target is FIQ from the exp18 phenotype table; HCP target is `CogTotalComp_AgeAdj`. Site, scanner, acquisition and diagnostic composition differ between cohorts; site-grouped folds prevent site leakage but cannot remove cohort shift, which is why per-cohort feature z-scoring and target z-scoring were used and why pooled training may dilute HCP-specific signal.
- Public HCP task/rest FC (LLNL/UCSD bandpassed non-GSR) and ABIDE II thickness are proxies, not the exact-S3 Schaefer-200 rest block, exact five-scale task-activation blocks or HCP structural/diffusion blocks; cross-check verdicts on the exact published inputs remain conditional on restoring those caches.
- Bootstrap intervals resample subjects within cohort or pooled sample on mean-OOF predictions; paired split intervals are percentiles over the 20 pre-specified seeds conditional on these subjects. Neither captures acquisition-site uncertainty fully; ABIDE II spans 16 sites.
- All results are aggregate-only; subject-level derivatives, raw connectomes, dense timeseries and weights stay outside git. The exp25 cohorts had no cleaned files in the shared cache or repo during exp26 and are not included.

### 9. Artifacts

- Shared loaders, harmonisation, ridge and bootstrap helpers: `experiments/exp26_pool/exp26_common.py`
- Primary pooled runner: `experiments/exp26_pool/exp26_pool_run.py` (runtime 225.7 s, 4 workers)
- Public HCP connectome extractor: `experiments/exp26_pool/exp26_prepare_hcp_public.py`
- ABIDE II dense Schaefer-200 extractor: `experiments/exp26_pool/exp26_prepare_abide_dense.py`; scale-100 companion: `experiments/exp26_pool/exp26_prepare_abide_scale.py`
- Cross-check runner: `experiments/exp26_pool/exp26_pool_crosscheck.py` (ABIDE structural 79.9 s; HCP public blocks 232.7 s; pooled multi-scale 271.0 s, 4 workers)
- Aggregate JSONs: `experiments/results/exp26_pool_results.json`, `experiments/results/exp26_pool_crosscheck_abide_struct.json`, `experiments/results/exp26_pool_crosscheck_hcp_blocks.json`, `experiments/results/exp26_pool_crosscheck_pooled_multiscale.json`

<!-- EXP26POOL_NOTE_END -->

<!-- EXP27TM_NOTE_START -->
## Experiment 27 - Target transforms and multi-task learning

**Date:** 2027-01-01. **Status:** complete. **Cohort:** exact exp20/exp17 HCP Young Adult, n = 960. **Seeds:** the same 20 fresh family-batch-grouped split designs (20270103 + 1000*r; 10 folds; inner 4-fold subject-unique tuning). **Paired against:** 0.6802 exact-S3 seven-input stack. **Record line:** unchanged at 0.6802. **Aggregate-only JSON:** `experiments/results/exp27_target_mtl_results.json`.

### Pre-registered protocol and kill rule

- **Kill rule (written before run):** For each lever, if no variant gives a fresh-seed paired 95% delta-r interval against the exp20 0.6802 baseline with its lower bound above zero, stop that lever, report it as a dead end, and say so in one line. Do not tune hyperparameters after seeing results.
- **Record rule:** A result counts as a record only if its median r point estimate is above 0.68 and its fresh-seed paired interval against the baseline is above zero. Anything at or below 0.68 is a tie or replication, not a record.
- **Lever 1 - target transforms:** rank-normalised target ridge (Blom normal scores inside each training set, inner 4-fold normal-score MSE tuning, inverse training empirical quantile map back to IQ units) and high/low logistic target (balanced median split of covariate-residual IQ; L2 kernel logistic regression with exact log loss and inner 4-fold logistic-loss tuning; training residual empirical quantile map back to IQ units). Both use the seven baseline feature blocks and the same NNLS stack recipe.
- **Lever 2 - multi-task learning:** same seven feature blocks, jointly fitted on covariate-residual IQ plus seven complete NIH Toolbox age-adjusted cognitive subtests (`PicSeq_AgeAdj`, `CardSort_AgeAdj`, `Flanker_AgeAdj`, `ListSort_AgeAdj`, `PicVocab_AgeAdj`, `ReadEng_AgeAdj`, `ProcSpeed_AgeAdj`). Within each training set all eight targets are standardised; the shared task-mean component gets ridge penalty alpha and the IQ-specific deviation gets 4*alpha (fixed coupling ratio, not tuned); alpha is tuned on inner 4-fold IQ MSE only; predictions map back to IQ units and enter the same NNLS stack.

### Plain answer and labels

- Lever 1 target transforms. Rank-normalised ridge stack: median r = 0.6796 [95% CI 0.6695, 0.6852], paired delta vs 0.6802 = -0.0007 [-0.0014, +0.0007], 4/20 seeds improved; label: tie or replication; dead end under kill rule. High/low logistic stack: median r = 0.6638 [95% CI 0.6568, 0.6688], paired delta vs 0.6802 = -0.0166 [-0.0204, -0.0104], 0/20 seeds improved; label: tie or replication; dead end under kill rule. Lever 2 multi-task stack: median r = 0.6787 [95% CI 0.6693, 0.6840], paired delta vs 0.6802 = -0.0014 [-0.0024, -0.0006], 0/20 seeds improved; label: tie or replication; dead end under kill rule. Recomputed raw stack sanity r = 0.6802 (identical to exp20 within 1e-9: True). Record rule not met: the HCP record stays 0.6802.
- **stack_rank_normal label:** tie or replication; dead end under kill rule
- **stack_high_low_logistic label:** tie or replication; dead end under kill rule
- **stack_multi_task label:** tie or replication; dead end under kill rule
- **One-line verdict:** Lever 1 (target transforms) is a dead end: neither rank-normalised ridge nor high/low logistic gives a fresh-seed paired interval above zero against 0.6802. Lever 2 (multi-task learning) is a dead end: the multi-task IQ-readout stack gives no fresh-seed paired interval above zero against 0.6802. Labels: rank-normalised = tie or replication; dead end under kill rule; high/low logistic = tie or replication; dead end under kill rule; multi-task = tie or replication; dead end under kill rule; record stays 0.6802.
- **Honest ceiling:** The honest empirical ceiling for this HCP Young Adult cohort with these open task, rest and 86-contrast features remains about r = 0.68. Target transforms and multi-task readout were fitted inside outer-training folds only and did not cross the record bar.
- **Needs from the owner:** No new service is needed for this test. The record remains 0.6802 unless a variant meets the record rule. To test accuracy above about r = 0.68, a larger external cohort behind a data agreement is needed, with preprocessed MNI BOLD or fMRIPrep derivatives, resting and working-memory task runs, full-scale IQ, and more than one site/scanner.

### 1. Results on the 20 fresh seeds

| Model | Median r [95% CI] | R² median | MAE median (IQ pts) | Label |
| --- | --- | --- | --- | --- |
| Exp20 baseline: exact-S3 seven-input stack | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 | existing record (baseline) |
| Recomputed raw-target stack7 (sanity) | 0.6802 [0.6706, 0.6853] | 0.4619 | 11.916 | sanity check |
| Lever 1a: rank-normalised target stack | 0.6796 [0.6695, 0.6852] | 0.4615 | 11.929 | tie or replication; dead end under kill rule |
| Lever 1b: high/low logistic target stack | 0.6638 [0.6568, 0.6688] | 0.4391 | 12.207 | tie or replication; dead end under kill rule |
| Lever 2: multi-task IQ-readout stack | 0.6787 [0.6693, 0.6840] | 0.4598 | 11.945 | tie or replication; dead end under kill rule |

- **Baseline check:** raw recomputation matches exp20 OOF predictions to max abs difference 0.0; identical r on 20/20 seeds.

### 2. Paired fresh-seed comparisons against 0.6802

Delta r is first named model minus the exp20 0.6802 baseline, paired on the same 20 fresh seeds. Intervals are the 2.5th-97.5th percentiles of the 20 paired deltas.

| Comparison | Median Δr | Paired 95% interval | Seeds improved | Excludes zero | Above zero | ΔR² | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rank-normalised target stack minus exp20 0.6802 | -0.0007 | [-0.0014, +0.0007] | 4/20 | no | no | -0.0006 | +0.010 |
| High/low logistic stack minus exp20 0.6802 | -0.0166 | [-0.0204, -0.0104] | 0/20 | yes | no | -0.0231 | +0.289 |
| Multi-task IQ-readout stack minus exp20 0.6802 | -0.0014 | [-0.0024, -0.0006] | 0/20 | yes | no | -0.0019 | +0.026 |
| Recomputed raw stack minus exp20 0.6802 (sanity) | +0.0000 | [+0.0000, +0.0000] | 0/20 | no | no | +0.0000 | +0.000 |
| Rank-normalised target stack minus recomputed raw stack | -0.0007 | [-0.0014, +0.0007] | 4/20 | no | no | -0.0006 | +0.010 |
| High/low logistic stack minus recomputed raw stack | -0.0166 | [-0.0204, -0.0104] | 0/20 | yes | no | -0.0231 | +0.289 |
| Multi-task IQ-readout stack minus recomputed raw stack | -0.0014 | [-0.0024, -0.0006] | 0/20 | yes | no | -0.0019 | +0.026 |

### 3. Lever decisions, kill rule and record decision

- **Lever 1 target transforms:** any paired interval above zero = False; kill rule triggered = True; lever label = dead end. Rank-normalised = tie or replication; dead end under kill rule; high/low logistic = tie or replication; dead end under kill rule.
- **Lever 2 multi-task:** any paired interval above zero = False; kill rule triggered = True; lever label = dead end. Multi-task = tie or replication; dead end under kill rule.
- **Dead end:** Lever 1 (target transforms) is a dead end: neither rank-normalised ridge nor high/low logistic gives a fresh-seed paired interval above zero against 0.6802.
- **Dead end:** Lever 2 (multi-task learning) is a dead end: the multi-task IQ-readout stack gives no fresh-seed paired interval above zero against 0.6802.
- **Record set:** NO; record before 0.6802; after 0.6802; qualifying models: none; winner: none.

### 4. Stack weights and base scores

**NNLS stack weights across 200 outer folds** (median weight; nonzero share in parentheses):

| Stack input | Rank-normalised | High/low logistic | Multi-task |
| --- | --- | --- | --- |
| schaefer100_task | 0.0000 (0.0%) | 0.0000 (0.0%) | 0.0000 (0.0%) |
| schaefer200_task | 0.0337 (57.5%) | 0.0000 (44.5%) | 0.0000 (26.0%) |
| schaefer400_task | 0.1138 (72.5%) | 0.0000 (3.5%) | 0.1152 (65.0%) |
| schaefer600_task | 0.0000 (10.5%) | 0.0000 (2.0%) | 0.0000 (10.5%) |
| schaefer1000_task | 0.2049 (94.5%) | 0.4052 (100.0%) | 0.2903 (95.5%) |
| rest_block_exact_s3_schaefer200 | 0.2348 (100.0%) | 0.1740 (100.0%) | 0.2366 (100.0%) |
| full86_contrast | 0.4836 (100.0%) | 0.4917 (100.0%) | 0.5131 (100.0%) |

**Base-score medians (20 seeds; diagnostic only):**

| Feature block | Raw ridge | Rank-normalised ridge | High/low logistic | Multi-task IQ |
| --- | --- | --- | --- | --- |
| schaefer100_task | 0.6027 [0.5934, 0.6106] | 0.6021 [0.5921, 0.6097] | 0.5750 [0.5653, 0.5813] | 0.6044 [0.5957, 0.6114] |
| schaefer200_task | 0.6373 [0.6280, 0.6435] | 0.6355 [0.6272, 0.6425] | 0.5791 [0.5693, 0.5872] | 0.6395 [0.6302, 0.6447] |
| schaefer400_task | 0.6352 [0.6254, 0.6444] | 0.6344 [0.6239, 0.6427] | 0.6254 [0.5999, 0.6314] | 0.6428 [0.6333, 0.6502] |
| schaefer600_task | 0.6304 [0.6178, 0.6379] | 0.6270 [0.6167, 0.6355] | 0.6307 [0.6235, 0.6373] | 0.6385 [0.6285, 0.6462] |
| schaefer1000_task | 0.6433 [0.6319, 0.6501] | 0.6415 [0.6300, 0.6488] | 0.6372 [0.6300, 0.6445] | 0.6487 [0.6359, 0.6556] |
| rest_block_exact_s3_schaefer200 | 0.4910 [0.4770, 0.5006] | 0.4878 [0.4731, 0.4980] | 0.4296 [0.3942, 0.4517] | 0.4907 [0.4774, 0.5004] |
| full86_contrast | 0.6529 [0.6423, 0.6600] | 0.6518 [0.6418, 0.6605] | 0.6404 [0.6236, 0.6486] | 0.6518 [0.6415, 0.6585] |

### 5. Auxiliary target correlations

| Auxiliary target | Description | n complete | Mean | SD | r with IQ |
| --- | --- | --- | --- | --- | --- |
| PicSeq_AgeAdj | Picture Sequence Memory | 960 | 105.32 | 16.51 | 0.497 |
| CardSort_AgeAdj | Dimensional Change Card Sort | 960 | 102.55 | 9.84 | 0.546 |
| Flanker_AgeAdj | Flanker Inhibitory Control and Attention | 960 | 101.96 | 9.93 | 0.507 |
| ListSort_AgeAdj | List Sorting Working Memory | 960 | 103.74 | 13.31 | 0.568 |
| PicVocab_AgeAdj | Picture Vocabulary | 960 | 109.47 | 14.96 | 0.703 |
| ReadEng_AgeAdj | Oral Reading Recognition | 960 | 107.46 | 14.74 | 0.722 |
| ProcSpeed_AgeAdj | Pattern Comparison Processing Speed | 960 | 104.19 | 19.83 | 0.540 |

### 6. Caveats

- One cohort only (HCP Young Adult, n=960); no external or cross-cohort claim.
- All intervals are fresh-seed paired percentiles over the same 20 family-batch-grouped split designs; they reflect split-design variability conditional on these 960 subjects, not subject-sampling uncertainty.
- Target transforms, labels, mappings, target standardisations, alphas and NNLS weights are fitted on outer-training rows only; outer-test targets never enter a fit or hyperparameter choice.
- Rank-normalised ridge tunes alpha on inner-fold normal-score MSE; high/low logistic tunes alpha on inner-fold logistic loss; multi-task tunes alpha on inner-fold IQ residual MSE. The same fixed alpha grid is used for all models and was not tuned after results.
- High/low labels are covariate-residual IQ median splits (not raw IQ splits) and are balanced within each training set; predicted probabilities are mapped back with the training residual empirical quantile map.
- Multi-task auxiliary targets are seven complete NIH Toolbox age-adjusted cognitive subtests (no demographic target); coupling ratio 4:1 was pre-specified and not tuned.
- Baseline comparison uses the exp20 published per-seed OOF metrics; the raw recomputation from the same Gram matrices matches exp20 OOF predictions to numerical precision.
- Aggregate-only JSON; per-subject predictions stay outside git. No subject IDs, raw images or credentials are stored in git or the site.

**Aggregate JSON:** `experiments/results/exp27_target_mtl_results.json` (also served at `/exp27_target_mtl_results.json`). Aggregate metrics, intervals, weights and protocol metadata only; no subject rows, subject IDs, raw images or credentials.

<!-- EXP27TM_NOTE_END -->
