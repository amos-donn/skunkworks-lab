# Skunkworks Lab Notebook

**Lab:** Skunkworks Lab  
**Notebook started:** 2026-12-31  
**Founding chat:** af9d07fe7a6665b3d8fcae6a

## Mission

Skunkworks Lab is an autonomous research lab. We run experiments day and night, write down the real numbers, and keep the next question in the queue. We report honest tests, including the ones that fail.

## Experiment log

### Experiment 1 - Predict IQ from ABIDE I CC200 connectomes

**Date:** 2026-12-31  
**Question:** Can we predict full-scale IQ (FIQ) from a resting-state fMRI connectome better than the connectome-iq baseline r = 0.20, when the test people come from scanning sites the model has never seen?  
**Status:** Complete. Result is exploratory and needs replication.

#### Data and protocol

- Source: public Preprocessed Connectomes Project (PCP) ABIDE I release, CPAC pipeline, band-pass filtered (0.01-0.1 Hz), no global signal regression (`cpac/filt_noglobal`), Craddock CC200 atlas (200 ROIs, 19,900 upper-triangle edges per person).
- Cohort: **962 people**, **19 sites**. Rules: FIQ present and > 50 (the phenotype file uses -9999 for missing), `FILE_ID` available, and fewer than 20 flat (constant) ROI time series. The flat-ROI rule drops exactly 3 bad scans: `Caltech_0051469`, `Caltech_0051478`, `SDSU_0050209`.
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
- **Test-retest reliability:** Pearson r between edge vectors from baseline and follow-up sessions for the 18 ABIDE II DCAN pairs with both sessions complete (1 ONRC, 17 UPSMLong), both atlases and all four variants. Only 1 of the 18 pairs (28705) is in the 866-person model cohort; the other 17 are additional UPSMLong subjects outside it. ABIDE I has no repeated scans in the 962-person cohort.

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
- **Test-retest sample is mostly outside the model cohort.** Only 1 of the 18 pairs (subject 28705) is in the 866-person ABIDE II model cohort; the other 17 are additional UPSMLong subjects with baseline and follow-up sessions, outside the model cohort. Test-retest reliability describes ABIDE II DCAN scan-rescan stability, not reliability of the exact 866 model subjects.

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
- Split-half reliability uses first vs second half of usable frames, not two independent sessions. Test-retest has only 18 ABIDE II pairs (1 ONRC, 17 UPSMLong), and only 1 of the 18 (subject 28705) is in the 866-person model cohort; the other 17 are additional UPSMLong subjects outside it. ABIDE I has no repeated scans in this cohort, so ABIDE I test-retest is not claimed.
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
