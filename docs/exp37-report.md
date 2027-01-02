# Experiment 37 — true split-half reliability and identical controls in HCP and PIOP1

**Label:** feature reliability and positive-control diagnostic, no IQ target predicted and no record attempt. **Replication** under the pre-registered decision rule: **RETIRE** the HCP → PIOP1 mapping line. The HCP record line is unchanged at **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack); the bar stays **r = 0.68** across any scan type. The earlier target remains Raven raw score in the diagnostic, never an IQ record.

**Status:** finished · pre-registered before any run (`experiments/exp37_true_splithalf/KILL_RULE.md`, commit `09ac62b1715890cfa535d5eb3647bc55f909be0a`) · true split-half run in both cohorts at both atlases · report/JSON pushed · site deployed · aggregate-only files.

## Result summary

PIOP1 passes all three controls at **both** Schaefer-200 and Schaefer-1000. HCP passes task decoding and motion/nuisance controls at both atlases, **but HCP run-half split-half fails at both atlases**; this is a major benchmark caveat, reported plainly below.

- **PIOP1 true split-half passes strongly.** Condition-level betas were split into two alternating alphabetical halves (2–5 conditions/task). Pooled mean split-half r = **0.8051** at Schaefer-200 (95% CI [0.7992, 0.8114], min task emomatching 0.6320) and **0.7918** at Schaefer-1000 (95% CI [0.7862, 0.7975], min task emomatching 0.5871). Every PIOP1 task mean r ≥ 0.587 at both scales, against the pre-registered bar of pooled mean ≥ 0.50, CI lower > 0.30, every task ≥ 0.30.
- **PIOP1 task-identity positive control passes.** Nearest-centroid task decoding accuracy = **0.8348**, balanced **0.8341** at Schaefer-200 and **0.8546**, balanced **0.8539** at Schaefer-1000 (chance 0.200; pass rule accuracy ≥ 0.50, balanced ≥ 0.40).
- **PIOP1 motion/nuisance control passes.** Motion predictability mean |r| = **0.1269** (pooled −0.0407) at Schaefer-200 and **0.1614** (pooled 0.0385) at Schaefer-1000 (threshold < 0.50); motion-adjusted task accuracy = **0.8358**, balanced **0.8350** at 200 and **0.8546**, balanced **0.8539** at 1000 (threshold ≥ 0.50 / ≥ 0.40).
- **HCP comparison:** positive control passes (accuracy **0.8971** at 200, **0.9114** at 1000; balanced equal; chance 0.1429); motion/nuisance control passes (mean |r| **0.3721** at 200, **0.3044** at 1000; motion-adjusted accuracy **0.8971** / **0.9114**). **HCP split-half fails:** pooled mean r = **0.4647** at Schaefer-200 (95% CI [0.4418, 0.4869], min task gambling **−0.0042**) and **0.3880** at Schaefer-1000 (95% CI [0.3707, 0.4066], min task gambling **0.0082**). Only 50 HCP subjects are in the HCP unrelated release with run-level maps; the 960-subject HCP-YA S3 has only combined-run level-2 maps. HCP half maps are task-difference contrasts (e.g., 2BK−0BK, REL−MATCH) from unsmoothed 50-subject FSL run-level GLMs, which are noisier than PIOP1 mean-beta-vs-baseline half maps. Per the pre-registered caveat, this flags that the HCP run-level comparison/control may be invalid or that the HCPur100 run-level pipeline is poor; thresholds were **not** relaxed.

**Decision rule outcome: RETIRE; label: replication.** The rule is explicitly made on PIOP1, and PIOP1 passes all three controls at both atlases. The HCP failure is a benchmark caveat, not hidden, and does not change the pre-registered PIOP1 decision. The cohort hunt was therefore run in this turn. No cohort hunt download of large data occurred.

## Both cohorts at both atlases — one table

| Cohort / atlas | n | Tasks | Runs / halves | Split-half pooled r [95% CI] | Min task r | Split-half pass | Task decoding accuracy (balanced; chance) | Positive pass | Motion mean abs r (pooled) | Motion-adjusted accuracy (balanced) | Nuisance pass | All three |
|---|---:|---|---|---|---:|---|---|---|---:|---|---|---|
| **HCP Schaefer-200** | 50 | 7 | 2 run halves (LR vs RL); 24 condition betas | 0.4647 [0.4418, 0.4869] | −0.0042 (gambling) | **False** | 0.8971 (0.8971; 0.1429) | True | 0.3721 (−0.4094) | 0.8971 (0.8971) | True | **False** |
| **HCP Schaefer-1000** | 50 | 7 | 2 run halves (LR vs RL); 24 condition betas | 0.3880 [0.3707, 0.4066] | 0.0082 (gambling) | **False** | 0.9114 (0.9114; 0.1429) | True | 0.3044 (−0.2501) | 0.9114 (0.9114) | True | **False** |
| **PIOP1 Schaefer-200** | 205 | 5 | 1 run/task; condition halves 2–4 conditions | **0.8051 [0.7992, 0.8114]** | **0.6320** (emomatching) | **True** | **0.8348** (0.8341; 0.2000) | **True** | **0.1269** (−0.0407) | **0.8358** (0.8350) | **True** | **True** |
| **PIOP1 Schaefer-1000** | 205 | 5 | 1 run/task; condition halves 2–5 conditions | **0.7918 [0.7862, 0.7975]** | **0.5871** (emomatching) | **True** | **0.8546** (0.8539; 0.2000) | **True** | **0.1614** (0.0385) | **0.8546** (0.8539) | **True** | **True** |

Rows: HCP 50 subjects × 7 tasks = 350 usable rows. PIOP1 205 subjects × 5 tasks = 1,011 usable rows (anticipation 200, emomatching 205, faces 199, gstroop 202, workingmemory 205; same missing runs as exp34). Pass thresholds fixed in advance: split-half pooled mean ≥ 0.50, CI lower > 0.30, every task ≥ 0.30; decoding accuracy ≥ 0.50 and balanced ≥ 0.40; motion mean |r| < 0.50 and motion-adjusted accuracy ≥ 0.50, balanced ≥ 0.40.

Per-task split-half reliability (Fisher-z mean across subjects, back-transformed):

| PIOP1 task | n | Schaefer-200 r | Schaefer-1000 r |
|---|---:|---:|---:|
| anticipation | 200 | 0.7128 | 0.7035 |
| emomatching | 205 | 0.6320 | 0.5871 |
| faces | 199 | 0.7067 | 0.7007 |
| gstroop | 202 | 0.8631 | 0.8597 |
| workingmemory | 205 | 0.9403 | 0.9319 |

| HCP task | n | Schaefer-200 r | Schaefer-1000 r |
|---|---:|---:|---:|
| wm | 50 | 0.4907 | 0.3665 |
| relational | 50 | 0.3037 | 0.2402 |
| social | 50 | 0.3131 | 0.2636 |
| motor | 50 | 0.7375 | 0.6385 |
| language | 50 | 0.7266 | 0.6418 |
| emotion | 50 | 0.4514 | 0.4154 |
| gambling | 50 | −0.0042 | 0.0082 |

## Are PIOP1 contrasts built the same way as HCP contrasts?

**No.** The fair comparison is deliberately asymmetric in exactly the way the pre-registration states, and this matters for interpreting the HCP split-half failure:

- **HCP run-level maps:** HCP unrelated release (Functional Fusion HCPur100 task data, Zenodo 16903949, CC0), 50 subjects only; 24 condition beta maps per subject from FSL run-level GLMs on preprocessed HCP data **without smoothing**, MNI152 2 mm volume parcellation with CBIG Schaefer-2018 atlases. Half 1 = LR (runs 1–7), half 2 = RL (runs 8–14). Each half's task contrast is a **difference of conditions** (e.g., WM 2BK−0BK, relational REL−MATCH, social TOM−RANDOM, motor average movement−CUE, language STORY−MATH, emotion FACES−SHAPES, gambling REWARD−PUNISH). Full task feature = mean of LR and RL contrasts. Motion from HCP-YA S3 relative RMS for the same 50 subjects.
- **PIOP1 condition-level maps:** OpenNeuro ds002785 (CC0), fixed 205 subjects, fMRIPrep fsaverage5 single-subject surface BOLD, event-condition HRF-convolved GLM (each condition ≥3 trials), motion/trend nuisance, **mean beta across conditions vs implicit baseline**, one run per task, no level-2 group smoothing, acquisition seq or mb3, mean FD. Half maps = mean beta across alternating alphabetical conditions: 1-vs-1 for 2-condition tasks (emomatching, gstroop), 2-vs-1 for workingmemory, 2-vs-2 for anticipation, 3-vs-2 for faces.
- **Atlas space:** HCP uses MNI152 2 mm volume; PIOP1 uses fsaverage5 surface. Both use the same Schaefer-2018 7-network parcellation labels at 200 and 998 common columns at 1000 (labels 533 and 903 dropped in both cohorts).
- **HCP sample limitation:** n = 50 is a different, smaller HCP sample than the exp36 960-subject HCP-YA comparison and is not the record cohort. The 960-subject HCP-YA public S3 has only combined-run level-2 maps, not LR/RL run-level maps.

The HCP failure is concentrated in gambling (near zero at both scales), relational, social and WM, while motor and language are strong. That pattern is consistent with half-map differencing noise in the 50-subject run-level HCP contrasts and with the small n, not with an invalid PIOP1 result. The pre-registered check did not validate the 0.50 bar in HCP, so the benchmark caveat stands.

## Verdict and label

**Decision rule: RETIRE. Label: replication.** PIOP1 passes true split-half reliability, task-identity positive control and motion/nuisance control at both Schaefer-200 and Schaefer-1000. Under the published rule, the HCP → PIOP1 mapping line is retired and the lab moves to a cohort with full-scale/total IQ and task fMRI or repeated scans. The HCP run-half split-half failure (0.465 / 0.388) is reported as a benchmark/control-validity caveat; no threshold was changed. Record **0.6802** and bar **0.68** are unchanged; no IQ record claim.

## Cohort hunt (run because decision = RETIRE; no large download)

| Rank | Dataset | License | n / IQ availability | Task fMRI / repeats | Size | Usable or blocked — exact reason |
|---:|---|---|---|---|---|---|
| 1 | **AOMIC-ID1000** (OpenNeuro ds003097) | CC0 | 928 participants; **926 with IST_intelligence_total** | One **movie-watching task fMRI** run; no repeated scans | **90.71 GB** | **USABLE** (largest open total-IQ + task-fMRI cohort). Caveats: passive naturalistic movie task (single run, not a cognitive task battery), no repeated scans, target is IST total intelligence (not WAIS full-scale IQ). |
| 2 | **Temporal Lobe Epilepsy - UNAM** (OpenNeuro ds004469) | CC0 | 74 participant rows; 66 scanned folders; **60 with WAIS-IV Global IQ** (25 healthy, 35 patients); **49 with IQ + Sternberg task fMRI** (23 healthy, 26 patients) | Sternberg working-memory task fMRI + resting state; one session, no repeats | **7.17 GB** | **USABLE AS SMALL PILOT; BLOCKED AS PRIMARY HEALTHY COHORT.** Full-scale IQ and task fMRI are open under CC0 with a small download, but only 49 have both (23 healthy), the sample mixes 39 temporal-lobe-epilepsy patients with 35 healthy controls, and there are no repeated scans. |
| 3 | **YaleNeuroConnect** (OpenNeuro ds007286) | CC0 | 410 participants; **no full-scale/total IQ composite** in open phenotype (only WAIS-IV subtests and WASI-II Vocabulary/Matrix Reasoning T-scores) | Six task fMRI runs (card guessing, eyes, gradCPT, movie, nBack, stop-signal) + two resting runs; one session | **1.64 TB** | **BLOCKED.** Open phenotype lacks full-scale or total IQ; deriving FSIQ needs proprietary WASI-II/WAIS-IV normative materials or an author request. Full release is 1.64 TB. Usable only if validated FSIQ is obtained/derived and task runs are selectively downloaded. |

Also checked and not in the top three: **NKI-Rockland** (WASI-II and longitudinal repeats exist, but full phenotype needs a signed DUA, license CC BY-NC-SA, and open task fMRI is only checkerboard/breath-hold); **HCP-Aging / AABC Release 2** (2,878 sessions, 42 TB, repeated task fMRI, but controlled access and no full-scale IQ composite); **HCP Young Adult 960** (task fMRI two runs/task, but target is CogTotalComp_AgeAdj cognitive composite, not full-scale/total IQ; no repeated sessions); **AOMIC-PIOP1/2** (task fMRI but Raven raw score only, not full-scale/total IQ). No large dataset was downloaded; only participants/phenotype tables and S3 listings were read.

## Next job (one)

**Run a small feasibility pilot on UNAM ds004469 (CC0, 7.17 GB):** take the 60 participants with WAIS-IV Global IQ and the 49 with Sternberg task fMRI (23 healthy, 26 patients), compute condition-level Sternberg betas, and run the exp37 true split-half, task/condition positive-control and motion checks before any IQ fit. Treat it as a pilot (small, mixed clinical sample), not a record attempt; if its task maps pass the controls, it tests the full-scale-IQ pipeline while a larger cohort is sought.

## Files

- `experiments/exp37_true_splithalf/KILL_RULE.md` — pre-registered protocol, thresholds, decision and label rule (commit `09ac62b1`).
- `experiments/exp37_true_splithalf/exp37_extract_hcp.py` — extracts LR/RL task contrasts from cached HCPur100 zips; fetches motion.
- `experiments/exp37_true_splithalf/exp37_extract_piop1.py` — re-extracts condition-level PIOP1 betas for the fixed 205 subjects × 5 tasks.
- `experiments/exp37_true_splithalf/exp37_controls.py` — true split-half, task decoding, motion controls at both atlases.
- `experiments/results/exp37_true_splithalf_results.json` — aggregate results, decision, caveat, cohort hunt.
- `experiments/results/exp37_true_splithalf_status.json` — status summary.
- `experiments/exp37_true_splithalf/exp37_true_splithalf_site_update.py` — site section builder.
- `site/public/exp37_true_splithalf_results.json` — aggregate JSON served with the site.

**Claim label repeated:** feature reliability and positive-control diagnostic; no IQ target predicted, no record attempt; Raven raw-score line remains transfer-only, never an IQ record.
