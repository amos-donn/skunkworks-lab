# Experiment 31 — Task-only external transfer on AOMIC-PIOP1 (ds002785), target Raven raw score: BLOCKED AT THE HCP FIT

**Date:** 2027-01-02. **Status:** gate PASSED; PIOP1 task features extracted; **transfer test NOT run** because the HCP task features and cohort table needed for the zero-shot fit are not available in this environment. **No r values.** **No site deploy.** Bar: r = 0.68 across any scan type. Record line: **0.6802** (HCP Young Adult, n = 960), unchanged. This is an external transfer test on a **named intelligence measure**, Raven's Standard Progressive Matrices raw score (`raven_score`); it is **never called IQ** and is **not an IQ record**.

Kill rule: `experiments/exp31_external/KILL_RULE.md`, written before any BOLD download. Gate: at least **200 subjects** with 2+ usable task derivatives (fsaverage5 gifti L+R + confounds + per-subject events) and a Raven score. If the gate fails, stop and report counts. If HCP training features/target are unavailable, stop before the transfer test and report the blocker; do not substitute a different training cohort or refit on ds002785.

## 0. Bottom line

- **Record correction (done first).** OpenNeuro metadata: **ds002785 = AOMIC-PIOP1** and **ds002790 = AOMIC-PIOP2**. exp28 tested **ds002790** but its report called it "AOMIC-PIOP1". That label is fixed in `docs/exp28-report.md`; `docs/exp30-report.md` now states the mix-up plainly with both ids; `docs/exp29-report.md` label is fixed too. exp28 stays a dead end for what it actually tested, and the record line stays 0.6802. **ds002785 (AOMIC-PIOP1) was never tested before exp31.**
- **Gate numbers (metadata audit, before download):** 216 participant rows; 215 with `raven_score`; **208 subjects with 2+ usable non-rest task runs + events + Raven** (>= 200, **gate PASS**). Per-task usable with events + Raven: anticipation 202, emomatching 207, faces 202, gstroop 204, workingmemory 206; resting-state excluded from this task-only test.
- **Cheapest sufficient pair:** **emomatching + workingmemory, 5.475 GB**, **205 subjects with Raven** (198 with complete age/sex; 7 lack age/sex and stay in the test under the pre-specified HCP-mean covariate rule). Other gate-clearing pairs: anticipation+emomatching 6.066 GB (201), anticipation+workingmemory 6.556 GB (201), emomatching+gstroop 7.006 GB (204), gstroop+workingmemory 7.430 GB (202).
- **Download and extraction finished:** 205/205 subjects, 0 missing parts, 2 tasks each, Schaefer-200 and Schaefer-1000 features, TR 2.0 s, runtime 77.6 s on 6 workers; raw files streamed and deleted; per-subject parts and a per-subject log exist. Target mean 24.663 (SD 4.729, range 12–35).
- **Blocker:** the HCP task models (7-task activation contrasts at Schaefer-200 and Schaefer-1000), HCP target `CogTotalComp_AgeAdj` and covariates are not present in this VM, and HCP S3 returns **403 AccessDenied** without HCP credentials. No lab HCP feature cache or model weights exist in the workspace, git history or site. Therefore **no HCP-fitted model was built, no transfer was applied, and no r value with CI exists.** Public HCP-derived alternatives (50-subject volumetric unrelated-100 betas; 1,080-subject motor-only multi-pipeline maps) are not the surface 7-task HCP stack and were not substituted.
- **Line of work:** alive but **blocked at the HCP fit**. ds002785 passes the gate and the PIOP1 side is ready. Restoring the HCP task feature cache / cohort table (or HCP S3 access) lets the frozen HCP fit and transfer run without refitting or scaling on PIOP1.

## 1. Record correction

| Item | Before | After (2027-01-02) |
|---|---|---|
| exp28 cohort label | "AOMIC-PIOP1 (ds002790)" in `docs/exp28-report.md` | **AOMIC-PIOP2 (ds002790)**; correction note added; all exp28 results belong to ds002790 |
| exp30 report | Did not plainly state the id/name mix-up | §0 and §3 state plainly: ds002785 = AOMIC-PIOP1, ds002790 = AOMIC-PIOP2; exp28 tested ds002790; ds002785 was never tested; exp31 tests ds002785 |
| exp29 report | `ds002790` tagged AOMIC-PIOP1 | `ds002790` tagged AOMIC-PIOP2 |
| exp28 result | — | Stays a **dead end** for what it actually tested (Raven raw score transfer on ds002790: stack r = −0.1519 [−0.2634, −0.0283], n = 217) |
| Record line | 0.6802 | **0.6802 unchanged** |

## 2. Gate and cheapest pair

Source: `experiments/exp31_external/exp31_external_audit.py` (OpenNeuro S3 metadata only; no BOLD downloaded), saved in `experiments/results/exp31_external_audit.json`.

Gate rule: >= 200 subjects with 2+ usable task derivatives (fsaverage5 gifti L+R + confounds + per-subject events) and a Raven score. Age/sex completeness is reported separately; 7 gate subjects have missing age/sex, handled by the pre-specified HCP-mean covariate rule (they stay in the test).

| Item | Count / value |
|---|---|
| Participant rows | 216 |
| `raven_score` present | 215 |
| Raven + age + sex present | 208 |
| Subjects with >=2 usable task runs + events + Raven | **208** |
| Gate (>= 200) | **PASS** |
| Cheapest gate-clearing pair | **emomatching + workingmemory** |
| Pair download (gifti L+R + confounds + events) | **5.475 GB** |
| Pair n with Raven | **205** |
| Pair n with complete age/sex | 198 (7 missing age/sex) |
| All five task runs (lean, with Raven) | 19.784 GB |

Per-task metadata (usable = gifti L+R + confounds + events; target overlap uses Raven):

| Task | Usable all 4 | Usable + Raven | Download (GB, with Raven) |
|---|---|---|---|
| anticipation | 203 | 202 | 3.645 |
| emomatching | 208 | 207 | 2.512 |
| faces | 203 | 202 | 6.094 |
| gstroop | 205 | 204 | 4.531 |
| workingmemory | 207 | 206 | 3.002 |
| restingstate (excluded) | 0 with events | 0 | 9.262 |

## 3. PIOP1 task features extracted

Source: `experiments/exp31_external/exp31_external_prepare.py`. Outputs stay outside git in `~/hcp_cache/exp31_external/` (`parts/sub-XXXX.npz` per subject, `features.npz`, `assemble_meta.json`, `prepare.log`). Aggregate metadata: `experiments/results/exp31_external_features_meta.json`.

| Item | Value |
|---|---|
| Dataset | ds002785 (AOMIC-PIOP1), CC0 |
| Tasks | emomatching, workingmemory (both acq-seq) |
| Subjects extracted | **205 / 205**; 0 missing parts |
| Age/sex complete | 198; 7 missing (stay in test via HCP-mean covariate rule) |
| Features | parcel means of fMRIPrep fsaverage5 BOLD; Schaefer-2018 7-network parcels at 200 (100/hemi) and 1000 (500/hemi) |
| Task GLM | per condition with >=3 trials: canonical HRF; nuisance = 6 motion + derivatives + linear/quadratic trend; contrast = mean beta across modelled conditions (task > implicit baseline) |
| Conditions per task | emomatching 2, workingmemory 3 (every subject) |
| TR | 2.0 s (from fMRIPrep BOLD JSON) |
| Target (`raven_score`) | mean 24.663, SD 4.729, range 12–35 |
| Age (complete) | mean 22.17, SD 1.79, range 18.25–26.25 |
| Sex | 87 M, 111 F, 7 missing |
| Mean FD | emomatching 0.121, workingmemory 0.138 |
| Raw data | 5.475 GB streamed one subject at a time and deleted; no image data committed |
| Runtime | 77.6 s on 6 workers; every subject logged |

## 4. Why the transfer test did not run

The protocol is fixed in `KILL_RULE.md`: fit the HCP task models the same way as the HCP stack at Schaefer-200 and Schaefer-1000 on HCP Young Adult (`CogTotalComp_AgeAdj`; covariates age, sex, task motion; row-z features; training-fold covariate residualisation; training standardisation; inner 4-fold alpha tuning), freeze the resulting HCP means/SDs, covariate coefficients, ridge weights and HCP OOF NNLS stack weights, then apply them to ds002785 with **no refitting and no scaling fitted on PIOP1**. Because PIOP1 tasks differ from the 7 HCP tasks, the zero-shot form is a task-general HCP model per scale (HCP rows pooled across the 7 task contrasts), not a 7-task concatenated vector.

That fit cannot be computed here:

- `~/hcp-s3.txt` is absent and `hcp-openaccess.s3.amazonaws.com` returns **HTTP 403 AccessDenied** to unsigned requests.
- No HCP feature cache exists in this VM (`~/hcp_cache` has only exp22/exp25/exp28/exp31 external and PIOP1 caches). No `X_tasks_schaefer*.npy` or HCP feature matrices exist anywhere in the workspace or git objects; the repo/site hold aggregate exp10/exp11 result JSONs (metrics only), not per-parcel feature matrices or weights.
- HCP-YA 2025 is gated behind BALSA / ConnectomeDB login and Data Use Terms; web search found no anonymous source of subject-level HCP-YA task activation maps at Schaefer-200/1000.
- Public HCP-derived alternatives were checked and rejected as substitutes under the kill rule: Functional Fusion HCP unrelated 100 (45–50 subjects, 24 task conditions, **volumetric MNI 2 mm** beta maps, not the surface 7-task HCP stack; no task-motion covariate), and HCP Multi-Pipeline (1,080 subjects but **motor task only**, volumetric MNI maps).

**What is needed to finish:** the HCP Young Adult 7-task activation-contrast feature matrices at Schaefer-200 and Schaefer-1000 (or the lab's saved HCP cache/weights), plus the HCP cohort table (`CogTotalComp_AgeAdj`, age, sex, task motion), or HCP S3 credentials. Then the HCP-fitted task-general models can be applied frozen to the saved ds002785 features and the pre-specified statistics run: Pearson r against Raven, 1,000-resample bootstrap 95% CI (seed 20270126), 1,000-permutation null (seed 20270127), per-task breakdown, with the r = 0.68 bar and 0.6802 record line in the same table.

## 5. Bar, record and labels

| Row | r | Note |
|---|---|---|
| Record bar (any scan type) | **0.68** | Full-scale IQ required for any record claim |
| Record line | **0.6802** | HCP Young Adult, n = 960, within-cohort seven-input stack; unchanged |
| exp31 task-only transfer on ds002785 (Raven raw score) | **not computed — blocked at HCP fit** | Would be labelled by Raven raw score, never IQ, not an IQ record |
| exp28 task-based transfer on ds002790 (Raven raw score) | −0.1519 [−0.2634, −0.0283] | Dead end for what it actually tested; record unchanged |

No model was applied, so no r value, bootstrap CI, permutation null or per-task breakdown exists for exp31. Under the kill-rule labels, exp31 has no dead-end label yet: the test did not run.

## 6. Limits

- The gate and extraction cover the two cheapest tasks only; three further tasks (anticipation, faces, gstroop) were not downloaded (the rule says add more only if the first two pass the gate and hours allow; extraction finished quickly, but the HCP blocker stops the test before extra tasks would matter).
- The 7 subjects with missing age/sex are kept only through the pre-specified HCP-mean covariate profile; no PIOP1 covariate statistic is used.
- The HCP-fitted model, when available, will be a task-general model because PIOP1 tasks are not HCP tasks; this is a design adaptation stated in the kill rule, not the 7-task concatenated feature layout.
- Schaefer-200/1000 parcel definitions differ slightly between HCP fs_LR32k (exp11) and PIOP1 fsaverage5 (fMRIPrep); this remains a recipe-level transfer limit to note in the final result.

## Files

- `experiments/exp31_external/KILL_RULE.md` — gate, fixed protocol and stop rule.
- `experiments/exp31_external/exp31_external_audit.py` — HTTP-only S3 metadata audit.
- `experiments/results/exp31_external_audit.json` — aggregate audit counts.
- `experiments/exp31_external/exp31_external_prepare.py` — ds002785 task extraction (parts + logging).
- `experiments/results/exp31_external_features_meta.json` — aggregate feature metadata.
- `experiments/results/exp31_external_status.json` — aggregate status record.
- `docs/exp31-report.md` — this report.
