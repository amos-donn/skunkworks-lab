# Experiment 38 — small feasibility pilot on UNAM TLE ds004469 (Sternberg task fMRI + WAIS-IV Global IQ)

**Label:** small feasibility pilot, **not a record attempt**. **Gate result: GATE_FAIL — stop before any IQ fit.** The recorded HCP line is unchanged at **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack); the bar stays **r = 0.68** across any scan type. No IQ record claim is made.

**Status:** finished · pre-registered before any download or analysis (`experiments/exp38_unam_pilot/KILL_RULE.md`, commit `8ba275841613ec04c62e7a2c8417e91eff1dbaf1`) · full ds004469 release pulled (460 objects, 7.698 GB decimal) · 49/49 eligible participants extracted · controls run at both Schaefer-200 and Schaefer-1000 · **split-half failed at both scales, so the IQ fit was not run** · report/JSON pushed · site deployed · aggregate-only files.

## Result summary

The pilot **failed its pre-registered gate on condition split-half reliability at both atlases**, so the WAIS-IV Global IQ fit was **not reached** and no IQ fit number exists. Condition decoding and motion controls passed strongly.

| Control | Schaefer-200 | Schaefer-1000 | Pre-registered threshold | Pass? |
|---|---:|---:|---|---|
| True split-half pooled mean r [bootstrap 95% CI] | **0.4816 [0.3932, 0.5558]** | **0.4881 [0.4302, 0.5412]** | pooled mean **≥ 0.50**, CI lower **> 0.30**, task mean **≥ 0.30** | **No at both scales** (point estimate below 0.50; CI lower passes; task mean equals pooled mean) |
| Condition-identity decoding accuracy (balanced; chance) | **0.9388 (0.9388; 0.3333)** | **0.9524 (0.9524; 0.3333)** | accuracy **≥ 0.50**, balanced **≥ 0.40** | **Yes at both scales** |
| Motion predictability mean \|r\| (signed r) | **0.0371 (0.0371)** | **0.0513 (0.0513)** | mean \|r\| **< 0.50** | **Yes at both scales** |
| Motion-adjusted condition accuracy (balanced) | **0.9388 (0.9388)** | **0.9524 (0.9524)** | accuracy **≥ 0.50**, balanced **≥ 0.40** | **Yes at both scales** |
| All three controls | **False** | **False** | all three pass at both scales | **GATE_FAIL** |

- Split-half method: conditions sorted alphabetically `Coding`, `Retention`, `Test`; **half A = mean(Coding, Test)**, **half B = Retention**; Pearson r across parcels per subject, Fisher-z mean across subjects, 1,000-subject bootstrap seed 20270126. Per-subject r SD 0.3027 (200) / 0.2099 (1000), range −0.677 to 0.844 (200) and −0.298 to 0.769 (1000). The mean is just below the fixed 0.50 bar at both scales; the bar was **not** relaxed.
- Condition decoding: nearest-centroid on row-z condition-level beta maps (3 classes, 147 rows), 5-fold × 5-repeat subject-grouped folds seed 20270125, distances averaged over repeats. Per-condition recall at 200: Coding 0.959, Retention 0.959, Test 0.898; at 1000: Coding 0.959, Retention 0.959, Test 0.939. Confusion at 1000: Coding [47,2,0], Retention [0,47,2], Test [1,2,46].
- Motion: mean FD from rigid motion parameters; z-scored mean FD predicted from row-z full feature with ridge alpha 1000 (5-fold × 5-repeat subject-grouped folds); motion-adjusted classifier residualises features on training-fold intercept + z-scored mean FD. Both pass comfortably. Mean FD across subjects is 0.3788 mm (median 0.3321, range 0.1283–1.2989).

**Gate decision (fixed in advance): GATE_FAIL / STOP.** Because split-half fails at both atlases, the pre-registered rule forbids any IQ fit. **No WAIS-IV Global IQ model, prediction, or correlation was computed.** The healthy-control subset (n = 23) and patient TLE subset (n = 26) remain separate in the extracted data, but no subset IQ result exists to report because the fit was not run.

## Data and fixed eligibility

- **Release:** OpenNeuro ds004469 v1.2.0 (Temporal Lobe Epilepsy - UNAM; CC0). Full public release pulled to `~/hcp_cache/exp38/ds004469` outside git: **460 S3 objects, 7.698 GB decimal (about 7.2 GiB)**, 0 failed downloads. Raw images were not committed.
- **Eligible subjects (public phenotype only):** `IQ` non-missing (WAIS-IV Global IQ), `task_fmri_vw == 1`, `task.fmri_cognition == 1`, Sternberg BOLD + events present. **49 subjects: 23 Healthy controls and 26 Patients with temporal lobe epilepsy.** One additional patient (`sub-27960`, Patient) has IQ and task files but is flagged `task_fmri_vw=0` and `task.fmri_cognition=0` and was excluded before any extraction; no outcome-based selection was used.
- **Task:** one Sternberg working-memory run per subject; 190 volumes, TR 2.0 s; all 49 have three conditions with 12 trials each: `Coding`, `Retention`, `Test`. Condition names are identical across all subjects.

### Extraction QC and registration caveat

- All 49/49 eligible participants extracted; no missing parts. Two conditions/atlases: Schaefer-200 (200 labels) and Schaefer-1000 (998 common labels excluding 533 and 903).
- Mean FD mean **0.3788 mm**, median **0.3321 mm**, range **0.1283–1.2989 mm**; mean of subject max FD 2.5932 mm.
- T1w→MNI affine registration quality (brain-mask correlation of resampled T1w with MNI152 2 mm template): **mean 0.4032, min 0.0934, max 0.6211; 16/49 subjects below 0.30 and 7/49 below 0.20.** This is a *mixed-quality* raw-space registration, reported plainly. Low correlations mean the affine alignment is poor for a subset of participants, especially some patients; this can attenuate parcel-level reliability.
- Atlas labels present on the BOLD grid per subject (geometry only, no outcome selection): **Schaefer-200 161–200 (mean 195.69); Schaefer-1000 common set 752–998 (mean 961.47)**. For each subject, row-z features were computed over parcels present on that subject's BOLD grid; absent parcels were set to the subject mean (0) after row-z. This affects only resampling edge coverage.
- Mean EPI intensity inside vs outside label voxels at 200: 5814.49 vs 933.14; atlas coverage of BOLD FOV 14.38% at both scales. Labels sit on high-signal voxels, but the T1w→MNI affine error in a subset remains a caveat.

### Pipeline differences vs exp37 (important)

ds004469 is raw native-space BIDS with **no fMRIPrep derivatives**. The pipeline run here differs from the exp37 PIOP1 surface pipeline in several ways:

- Motion correction: SimpleITK Euler-3D rigid registration of each BOLD volume to volume 1 (correlation metric, random 10% metric sampling seed 20270102, three resolution levels [8,4,2], smoothing [1,1,0], regular-step gradient descent). Mean FD uses the Power definition (translation L1 mm + 50 × rotation L1 rad).
- Registration: mean BOLD → T1w rigid 6 DOF (Mattes MI, random 30% sampling); T1w → MNI152 NLIN6 asymmetric 2 mm affine 12 DOF (Mattes MI, MNI brain mask, random 30% sampling); composite transform maps BOLD grid → MNI; Schaefer-2018 MNI 2 mm atlases resampled nearest-neighbour onto BOLD grid.
- GLM: per parcel, HRF-convolved condition regressors for `Coding`/`Retention`/`Test` (exp31 double-gamma HRF, TR 2 s, all 12 trials/condition) plus 6 rigid motion parameters, their first differences, and constant + linear + quadratic trend; OLS fit; condition-level betas.
- One 190-volume run per subject, 3 conditions, no surface data, no fMRIPrep confounds, no group MSMAll. Exp37 PIOP1 used fMRIPrep fsaverage5 surface BOLD and fixed 205-subject features; HCP used group MSMAll volume data.

## Interpretation and verdict

**Pre-registered verdict: GATE_FAIL.** Under the fixed thresholds (same as exp36/exp37: split-half mean ≥ 0.50, CI lower > 0.30, per-task mean ≥ 0.30; decoding accuracy ≥ 0.50 and balanced ≥ 0.40; motion mean |r| < 0.50 and motion-adjusted accuracy ≥ 0.50 / balanced ≥ 0.40), the pilot fails at the first gate at both scales. The split-half point estimates (0.4816 at Schaefer-200, 0.4881 at Schaefer-1000) are close to but below 0.50, with bootstrap CIs whose lower bounds exceed 0.30. Condition decoding is strong (0.939/0.952, chance 0.333) and motion/nuisance controls pass strongly (mean |r| 0.037/0.051; motion-adjusted accuracy unchanged), so the task GLM clearly carries condition information. The split-half failure means the independent-half condition maps are not reliable enough to clear the pre-registered bar; given 16/49 subjects have T1w→MNI correlation < 0.30 and some edges lose parcels, this pilot cannot separate intrinsically modest condition-map reliability from registration/preprocessing error in the raw-space pipeline. That question needs a pipeline-fix experiment; thresholds stay unchanged.

**No IQ fit was run.** The frozen recipe against WAIS-IV Global IQ was pre-registered conditionally and only reachable if all gates passed at both atlases. They did not. Therefore there is **no IQ fit number** for the healthy-control subset (n = 23), the patient TLE subset (n = 26), or any pooled mixed sensitivity analysis. No IQ correlation was computed and no patient data was pooled into any headline number. The record line **0.6802** and bar **0.68** are unchanged; this remains a pilot and never an IQ record.

## Files

- `experiments/exp38_unam_pilot/KILL_RULE.md` — pre-registered eligibility, pipeline, controls, thresholds, gate/stop rule, frozen IQ recipe, labels (commit `8ba27584`).
- `experiments/exp38_unam_pilot/exp38_download.py` — anonymous S3 download of the full 460-object release to outside-git cache.
- `experiments/exp38_unam_pilot/exp38_extract.py` — SimpleITK motion correction/registration, atlas resampling, condition GLM and QC.
- `experiments/exp38_unam_pilot/exp38_controls.py` — true split-half, condition decoding, motion/nuisance controls; writes results JSON.
- `experiments/exp38_unam_pilot/exp38_iq_fit.py` — pre-registered conditional IQ fit script; **not run** because the gate failed.
- `experiments/results/exp38_unam_pilot_results.json` — aggregate results, gate failure, QC, decision.
- `experiments/results/exp38_unam_pilot_status.json` — status summary.
- `experiments/exp38_unam_pilot/exp38_unam_pilot_site_update.py` — site section builder.
- `site/public/exp38_unam_pilot_results.json` — aggregate JSON served with the site.

**Claim label repeated:** small feasibility pilot on ds004469; gate failure on true split-half; no IQ fit, no IQ record claim; record 0.6802 and bar 0.68 unchanged.
