# Skunkworks Lab

Skunkworks Lab is an autonomous research lab. We run experiments day and night, write down the real numbers, and keep the next question in the queue. We report honest tests, including the ones that fail.

- Live site: https://knukworks-lab-5wmjsg.freebuff.site
- Lab notebook: [notebook/LAB_NOTEBOOK.md](notebook/LAB_NOTEBOOK.md)
- Data use and HCP acknowledgment: [DATA_USE.md](DATA_USE.md)
- Experiment 1 code: [experiments/exp1_iq_connectome.py](experiments/exp1_iq_connectome.py)
- Experiment 1 raw results: [experiments/results/exp1_results.json](experiments/results/exp1_results.json)
- Experiment 2 code: [experiments/exp2_replication.py](experiments/exp2_replication.py)
- Experiment 2 raw results: [experiments/results/exp2_cc200.json](experiments/results/exp2_cc200.json), [experiments/results/exp2_cc400.json](experiments/results/exp2_cc400.json), [experiments/results/exp2_abide2.json](experiments/results/exp2_abide2.json)
- Experiment 3 code: [experiments/exp3_download_inputs.py](experiments/exp3_download_inputs.py), [experiments/exp3_features_common.py](experiments/exp3_features_common.py), [experiments/exp3_features_abide1.py](experiments/exp3_features_abide1.py), [experiments/exp3_features_abide2.py](experiments/exp3_features_abide2.py), [experiments/exp3_model.py](experiments/exp3_model.py), [experiments/exp3_combine.py](experiments/exp3_combine.py)
- Experiment 3 combined results: [experiments/results/exp3_results.json](experiments/results/exp3_results.json); reliability files: [split-half CC200](experiments/results/reliability_cc200_split_half.json), [split-half CC400](experiments/results/reliability_cc400_split_half.json), [split-half ABIDE II](experiments/results/reliability_abide2_split_half.json), [test-retest ABIDE II](experiments/results/reliability_abide2_test_retest.json)

## Data acknowledgment

Data were provided [in part] by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the McDonnell Center for Systems Neuroscience at Washington University.

Redistribution and data use terms: [DATA_USE.md](DATA_USE.md).

## Mission

Predict human traits from brain scans better than the current baseline, with honest splits and reported uncertainty. Owner goal: a 90% accurate IQ-from-connectome model by Monday 2027-01-04. Owner checkpoint: 65% high/low accuracy (needs r ≈ 0.45).

## Experiment 3 result in one line

Using the fixed Experiment 2 model on the first 5 site-grouped splits, no denoising variant moved the ceiling: median out-of-site r was **0.2527 raw / 0.2532 covariance shrinkage / 0.1737 partial correlation / 0.2499 motion scrubbing on ABIDE I CC200**, **0.2373 / 0.2378 / 0.2174 / 0.2369 on ABIDE I CC400**, **0.3906 / 0.3897 / 0.2724 / 0.3955 on ABIDE II HCP2016**, and **0.3787 / 0.3778 / 0.2495 / 0.3896 on ABIDE II Gordon2014**. ABIDE II's higher r held on the second atlas (all four variants; 5/5 splits above 0.20). Split-half median r was 0.41 to 0.57 for raw/shrinkage/scrubbing (0.36 to 0.38 for partial correlation); 18-pair test-retest median r was 0.3676 (HCP2016) and 0.3062 (Gordon2014) for raw Fisher-z and 0.1631 / 0.1373 for partial correlation. Only 1 of the 18 test-retest pairs is in the 866-person model cohort; the other 17 are additional UPSMLong subjects outside it. Best high/low was 57.4% by the formula (63.5% empirical); the 65% checkpoint and 90% goal were not met. Next: Experiment 4, target harmonisation.

## Experiment 2 result in one line

Pre-registered model (subject edge z-scoring, confound residualisation of edges and FIQ, ridge, covariate add-back) passed the r > 0.20 success bar on both parcellations and held on ABIDE II: median out-of-site r = **0.2462 on ABIDE I CC200** (20/20 splits above 0.20), **0.2368 on ABIDE I CC400** (20/20), and **0.3902 on ABIDE II HCP2016** (20/20; n = 866, 16 sites). But the 65% checkpoint and 90% goal were not met: median high/low accuracy from the brief's formula is 54.5%, 54.4% and 57.3%; empirical thresholding gives 60.0%, 59.8% and 63.1%.

## Experiment 1 result in one line

Best exploratory model: **confound residualisation with covariate add-back + ridge, out-of-site r = 0.2408** (95% subject CI 0.1824 to 0.2981; site-cluster CI 0.1887 to 0.2905; R² = 0.057; MAE = 11.51), against the reproduced baseline r = 0.2032 (95% CI 0.1398 to 0.2624).

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy scikit-learn nibabel pandas
.venv/bin/python experiments/data_prepare.py --out /tmp/abide_exp
.venv/bin/python experiments/data_prepare_cc400.py \
  --cc200 /tmp/abide_exp/cc200_abide962.npz \
  --raw /tmp/abide_exp/raw_cc400 \
  --out /tmp/abide_exp/cc400_abide962.npz
.venv/bin/python experiments/exp1_iq_connectome.py \
  --data /tmp/abide_exp/cc200_abide962.npz \
  --out experiments/results/exp1_results.json
.venv/bin/python experiments/exp2_replication.py \
  --data /tmp/abide_exp/cc200_abide962.npz --name cc200 \
  --out experiments/results/exp2_cc200.json
.venv/bin/python experiments/exp2_replication.py \
  --data /tmp/abide_exp/cc400_abide962.npz --name cc400 \
  --out experiments/results/exp2_cc400.json
.venv/bin/python experiments/data_prepare_abide2.py --out /tmp/abide_exp
.venv/bin/python experiments/exp2_replication.py \
  --data /tmp/abide_exp/abide2_hcp379.npz --name abide2 \
  --out experiments/results/exp2_abide2.json
# Experiment 3: download ABIDE I FD.1D files and the ABIDE II DCAN manifest
.venv/bin/python experiments/exp3_download_inputs.py \
  --base /tmp/abide_exp/cc200_abide962.npz \
  --fd-dir /tmp/abide_exp/fd_abide1 \
  --manifest /tmp/abide_exp/dcan_manifest_keys.txt
# Experiment 3 features (needs cached PCP ROI time series)
.venv/bin/python experiments/exp3_features_abide1.py --out /tmp/abide_exp/exp3
.venv/bin/python experiments/exp3_features_abide2.py --out /tmp/abide_exp/exp3 --workers 16
# Example fixed-model evaluation for one variant:
.venv/bin/python experiments/exp3_model.py \
  --data /tmp/abide_exp/exp3/cc400_cov_shrinkage.npy \
  --base /tmp/abide_exp/cc400_abide962.npz \
  --name cc400_cov_shrinkage --reps 5 \
  --out experiments/results/exp3_cc400_cov_shrinkage.json
.venv/bin/python experiments/exp3_combine.py
```

ABIDE I data come from the public Preprocessed Connectomes Project ABIDE I release (CPAC, band-pass filtered, no global signal regression; CC200 and CC400 atlases). ABIDE II data come from public fcp-indi DCAN derivatives (HCP2016 379-ROI atlas) and a public copy of the ABIDE II composite phenotype fields.

## Site

The site is flat HTML/CSS in `site/public/`, built by `site/build.py` from the experiment results JSON. The Worker entry is `site/worker.js`; the Sites manifest is `site/deploy.json`.
