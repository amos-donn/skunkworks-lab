# Experiment 30 — Wide audit of open cohorts for a task transfer test: no eligible cohort clears the gate

**Date:** 2027-01-02. **Status:** metadata-only audit finished. **No image data downloaded.** **No model ran.** **No site deploy.**

Kill rule: `experiments/exp30_audit/KILL_RULE.md`, written before the scan. Gate: a cohort passes only if **(1)** 200+ subjects have usable derivatives on 2+ tasks (preprocessed MNI/surface BOLD + confounds + per-subject events), **(2)** a named general-intelligence total or full-scale IQ is present per subject for 200+ subjects, and **(3)** the license and access allow our use. A named total is a transfer target, never an IQ record. Bar: r = 0.68. Record line: 0.6802 (HCP Young Adult, n = 960), unchanged.

## 0. Bottom line

- **Top candidate: AOMIC-PIOP1 (OpenNeuro ds002785) — CLEARS THE GATE on counts.** It has 209 subjects with fMRIPrep derivatives on 2+ tasks (with per-subject events) and Raven scores for 208 of them; CC0; public.
- **But ds002785 is on the exp30 skip list by name ("AOMIC-PIOP1").** So it is not eligible in this audit as written.
- **ID/name correction:** OpenNeuro metadata says **ds002785 = AOMIC-PIOP1** and **ds002790 = AOMIC-PIOP2**. exp28 used **ds002790** but its report called it "AOMIC-PIOP1". That label is fixed in `docs/exp28-report.md` (2027-01-02): exp28 tested **ds002790 (AOMIC-PIOP2)** and stays a dead end for what it actually tested. **AOMIC-PIOP1 (ds002785) was never tested.** exp31 now runs the task-only test on ds002785.
- **With the skip list as written, no eligible cohort clears the gate.** The closest eligible new cohort is **ds003604**: 4 tasks, 304 subjects with raw BOLD + events on 2+ tasks, and KBIT scores for 277 of those at ses-7 — but it has **0 preprocessed MNI BOLD derivatives** (raw BOLD only, must be preprocessed). Gate: failed.
- No download was started.

## 1. What was scanned

| Source | What was checked | Result |
|---|---|---|
| OpenNeuro | All 1,992 public datasets (GraphQL catalog: license, tasks, subject counts, modality, size); `participants.tsv` fetched for 1,531 datasets; filename/metadata scans in S3 | 71 datasets with ≥200 rows; 25 multi-task finalists checked for phenotype/IQ files and derivatives; 5 deep-checked at file level (plus a raw-run check on ds004856) |
| OpenNeuro datasets with no participant table | 14 datasets with ≥180 subjects listed but no `participants.tsv`; README/root/S3 checked | Only ds005339 has ≥2 tasks; no IQ table, no derivatives. Others are structural/rest or <200 rows |
| NDA / NBDC | Access terms and public metadata (ABCD, PNC, HBN, etc.) | NDA Data Use Certification (DUC) or NBDC access application required; current credentials do not have it |
| UCL / Cambridge | UCL RDR API (blocked by AWS WAF) + web search; NSPN portal (UCL/Cambridge collaboration) | NSPN U-Change MRI is resting-state only and portal-request-gated; no UCL-hosted match |
| Zenodo | Public API, all 191 datasets with `title:fMRI` | No multi-task + IQ cohort ≥200; hits are small/single-task |
| OSF | Public API, 300 nodes with `fMRI` in the title + web search | No multi-task + IQ cohort ≥200 |
| Major lab releases | Cam-CAN, DMCC, NIMH HRVD (ds005752), ABCD/NBDC, PNC, HBN, UK Biobank/IMAGEN-type restricted releases | All fail access, full-scale IQ, task count, or size limits (see §4) |

OpenNeuro catalog counts: 1,992 datasets; 1,531 participant tables fetched; 71 with ≥200 rows; 46 with any IQ-like column name; 8 with ≥200 rows and an IQ-like column in `participants.tsv` (only 3 are real cohorts with a named total: ds003097, ds002790, ds002785; the rest are flag/example tables or ds006169). Phenotype files outside `participants.tsv` added ds003604, ds007111, ds006148, ds008579 and ds004856. Sizes below are dataset sizes from the OpenNeuro API; usable-derivative counts are from S3 filename counts.

## 2. Ranked eligible candidates (skip list applied)

Rank = closeness to the gate (limbs met, then counts). No row passes all three limbs.

| Rank | Cohort | Rows (MRI) | License | Tasks, event files and raw counts | ≥2 usable task derivatives | Intelligence target per subject | Gate result |
|---|---|---|---|---|---|---|---|
| 1 | **ds003604** Longitudinal language (ages 5/7/9) | 322 | CC0 | 4 tasks: Gram, Phon, Plaus, Sem. Raw BOLD + events 253–295 subjects/task; 304 subjects have ≥2 tasks with BOLD + events | **0** — no preprocessed BOLD; derivatives are QC/behavioural only (Eprime, func_mv_acc_rt, mriqc, dwi_mv_snr, t1w_qa) | KBIT-2 Nonverbal standard score: **294 at ses-7** (277 of them have ≥2 raw task runs + events); main `phenotype/kbit.tsv` has 163 | **FAIL** — limb 1. Size 728.7 GB |
| 2 | **ds007111** NEUROLINGUA | 725 | CC0 | 3 language runs of a localizer: Spanish 717, Basque 294, English 57; 294 subjects have ≥2 runs + events | **0** — CAT12/SPM12 structural only | KBIT composite 346 (matrices 382); only **196** with ≥2 raw task runs + events | **FAIL** — limb 1; target overlap <200. Size 252.4 GB |
| 3 | **ds004856** Dallas Lifespan Brain Study | 464 | CC0 | BOLD labels: Scenes 460, Words 464, VentralVisual 327, rest 452, Hypercapnia 229; events only for Scenes and VentralVisual; 325 subjects ≥2 tasks + events | **0** — derivatives are brain volumes, cognition xlsx, surveys | No single intelligence total; domain scores only (Raven, ETS Letter Sets, CANTAB SOC, Shipley, WAIS subtests) | **FAIL** — limbs 1 and 2. Size 227.9 GB |
| 4 | **ds006148** Negative BOLD & neurodegeneration | 266 | CC0 declared, **DUA.pdf + README requires a signed DUA by email** | 12 task fMRI tasks (AntNym, DigSym, LetCom, LetSet, LogMem, MatRes, PapFol, ParAso, PatCom, PicVoc, SynNym, WorMem); BOLD + events 229–253/task; 258 subjects ≥2 | **0** — only native-space TAU and rfMRI derivatives | WTAR 235 (premorbid IQ estimate; not full-scale IQ or a general-intelligence total) | **FAIL** — limbs 1, 2, 3. Size 2,626.6 GB |
| 5 | **ds005752** NIMH Healthy Research Volunteer | 1,859 rows; 251 MRI in summary | CC0 | MRI BOLD is **rest only** (230 subjects); the 7 task event sets (airpuff, artifact, gonogo, haririhammer, movie, oddball, sternberg) belong to MEG | **0** — no derivatives | KBIT-2 scores are **not in the release**; participants.tsv has only completion flags, referenced phenotype TSVs are absent | **FAIL** — limbs 1, 2 (and only one MRI task). Size 711.5 GB |
| 6 | **ds004169** QTIM | 1,202 | CC0 | 2 task labels (nback, rest) | **0** — FreeSurfer/mriqc only | None | **FAIL** — limbs 1 and 2. Size 147.8 GB |
| 7 | **ds004146** QTAB | 417 | CC0 | 3 task labels (rest, partlycloudy, emotionalconflict) | **0** — UNIT1_denoised, mriqc, mrtrix3, visual_qc | None | **FAIL** — limbs 1 and 2. Size 683.4 GB |
| 8 | **ds008579** GRMPY | 231 | CC0 | 3 task labels (Fractal N-Back, Resting State, Face) | **0** — FreeSurfer-post, fracback | None (CNB subtest tables only) | **FAIL** — limbs 1 and 2. Size 170.9 GB |
| 9 | **ds007857** MiND Study | 302 | CC0 | 4 task labels (motor, rest, auditory, visual) | **0** — behavioural derivatives only | MoCA only | **FAIL** — limbs 1 and 2. Size 91.0 GB |
| 10 | **ds006636** Morphological awareness / dyslexia | 204 | CC0 | 2 tasks (AM, VM); per-subject raw events only 5 and 2 (shared root event files) | fMRIPrep_25.1.4 present, but no IQ target to pair | None (`participants.tsv` has only participant_id) | **FAIL** — limb 2 (+ event coverage). Size 62.2 GB |
| 11 | **ds005896** AHDC | 262 | CC0 | 6 task labels (face, mid, rest, qreact, nback, NBack) | **0** — raw only | None | **FAIL** — limbs 1 and 2. Size 284.1 GB |
| 12 | **ds004884** Aphasia Recovery Cohort | 245 | CC0 | 2 task labels (naming40, rest) | **0** — lesion masks only | WAB-AQ only (not intelligence) | **FAIL** — limbs 1 and 2. Size 293.0 GB |
| 13 | **ds005339** Yale reading dataset | 223 | CC0 | 5 task labels (sj, story, fastloc, srtt, rest) | **0** — no derivatives directory | No participants.tsv (404) in release | **FAIL** — limbs 1 and 2. Size 55.9 GB |
| 14 | **ds006169** Early brain development language | 259 rows; 80 subjects | CC0 | No task BOLD | **0** | KBIT-2 reading subtest 239 | **FAIL** — limbs 1 and 2. Size 6.6 GB |

Other large OpenNeuro datasets screened out (no eligible target or not MRI BOLD): ds009191 Cognitive Aging (480 rows, 14 tasks, **fNIRS only**, no license field, 267.1 GB); HBN EEG releases ds005508/509/511/512/514/515/516 (257–533 rows, 8–10 EEG tasks, CC-BY-SA 4.0, no MRI BOLD); ds002345 Narratives (345 rows, 19 tasks, no IQ, no derivatives); ds004395 PEER (364 rows, 3 task labels, no IQ, no derivatives); ds007358 EEG (2,000 rows); ds004605 (583 rows, 0 task BOLD); ds000221 MPI-Leipzig (318 rows, rest only).

Small IQ datasets below the 200 gate (not feasible): ds005498 Single-pulse TMS fMRI (152 rows, 13 tasks, WASI IQ_score 147); ds002843 Cognitive Training (166 rows, 3 tasks, Shipley 166); ds003148 Network Sampling Intelligence (60 subjects, 12 tasks, CC0; processed data on figshare); ds006905 (84 rows, 6 tasks, WASI IQ 84); ds007446 (118 rows, 2 tasks, Raven 116); ds005455 (77 rows, 2 tasks); ds000115 (99 rows, 3 tasks, WAIS subtests); ds004469 (74 rows, 2 tasks).

## 3. Skip list and the AOMIC name/ID mix-up

Skip list applied: ds007286, ds005237, ds004796, ds000030, NKI-RS-wide, AOMIC-ID1000, AOMIC-PIOP1, LEMON, HCP-Aging, HCP-D. Not re-audited.

**AOMIC-PIOP1 (ds002785)** is on the skip list by name. Counts from metadata (not ranked, not downloaded):

| Item | Count |
|---|---|
| Participants rows; Raven score | 216; **215** |
| Tasks (raw BOLD subjects) | anticipation 203, emomatching 208, faces 203, gstroop 205, workingmemory 207, restingstate 210 |
| Raw events subjects per task | 205, 209, 208, 207, —, 208 |
| fMRIPrep usable subjects (MNI/gifti + confounds) | 203, 208, 203, 205, 207, 210 |
| Subjects with ≥2 usable tasks; with events | **210; 209** |
| Raven + ≥2 usable tasks; + events | **209; 208** |
| License / access | CC0 / public OpenNeuro |
| Gate | **PASS** (209 ≥ 200 usable; 208 ≥ 200 with target) |

Estimated download for ds002785 if it is un-skipped: fsaverage5 surface (gifti both hemispheres + confounds + raw events + phenotype) **19.9 GB for the 5 task runs** (29.2 GB with rest); cheapest two tasks 5.6 GB. MNI-space preprocessed BOLD is **50.2 GB for the two cheapest tasks** (all 5 tasks ≈ 177 GB; + rest ≈ 257 GB). Whole dataset ≈ 126 GB per API.

**Name/ID fact (source: OpenNeuro `dataset_description.json`):** **ds002785 = AOMIC-PIOP1**; **ds002790 = AOMIC-PIOP2**. exp28 used **ds002790** (226 rows, Raven 225, tasks restingstate/workingmemory/stopsignal/emomatching; n=217 usable). The exp28 report called ds002790 "AOMIC-PIOP1"; that mislabel is corrected in `docs/exp28-report.md` (2027-01-02). ds002790 was tested in exp28 (stack r = −0.1519, dead end) and stays a dead end for what it actually tested. **ds002785 (AOMIC-PIOP1) was never tested** and is not re-ranked here; exp31 tests it. ds003097 (AOMIC-ID1000) failed the exp29 gate (1 task, 0 subjects with ≥2 tasks).

## 4. External repositories and lab releases

| Cohort / source | What metadata says | Gate result |
|---|---|---|
| Cam-CAN | ~650 MRI; rest + movie + sensorimotor task; Cattell fluid intelligence only (no full-scale IQ total); access by proposal + online data usage agreement. Brainlife mirror: 652 subjects, CC BY 4.0, fMRIPrep, but only resting-state fMRI preprocessed (`func/task rest`) | **FAIL** — access (DUA), no full-scale IQ total; mirror has rest only |
| NSPN U-Change (UCL/Cambridge) | ~300 MRI; U-Change MRI functional data are resting-state only; WASI IQ in cognitive data; portal login/request | **FAIL** — only rest, access not current credentials |
| ABCD (NBDC/NDA) | ~11,900 youth; 3 task runs with event files (MID, SST, EN-back); minimally processed MRI; no full-scale IQ total (NIH Toolbox fluid/crystallized composites); access application | **FAIL** — access (DUC/application), no full-scale IQ total |
| PNC, HBN, other NDA collections | NDA Data Use Certification required; HBN MRI is rest + 2 movies and CC-BY-NC-SA/NDA-gated | **FAIL** — access |
| DMCC | Public releases DMCC55B (55 subjects, 4 tasks) and DMCC13benchmark (13); wider data by Data Use Request | **FAIL** — <200 in public release |
| Zenodo | All 191 `title:fMRI` datasets scanned; relevant hits are small or single-task; none has a named intelligence total for 200+ subjects with 2+ task runs | No candidate |
| OSF | 300 fMRI-title nodes scanned; no IQ-word hit except an unrelated review; web search no candidate | No candidate |
| UCL RDR | API blocked by AWS WAF; web search no open multi-task IQ cohort; NSPN checked separately | No candidate |

## 5. Decision and next lever

- **Gate verdict:** No non-skipped cohort clears the gate. The only cohort that clears it, **ds002785 AOMIC-PIOP1**, is on the skip list by name. The top eligible new candidate, **ds003604**, fails the gate because it has no preprocessed MNI BOLD derivatives (raw BOLD only; KBIT target is present for 294/277 at ses-7).
- **Download:** none started. If the owner removes ds002785 from the skip list, it is small enough to fetch: 19.9 GB lean for 5 task runs (29.2 GB with rest), or 50.2 GB for two MNI preprocessed task runs.
- **Record:** unchanged at 0.6802. No test ran, so no new r values and no site deploy. A record claim still needs full-scale IQ.
- **Next lever:** (a) resolved: the AOMIC name/ID mix-up is corrected (ds002785 = AOMIC-PIOP1, ds002790 = AOMIC-PIOP2) and exp31 (2027-01-02) tests ds002785 task-only transfer against the Raven score; (b) otherwise, the only viable open route is to preprocess raw task fMRI ourselves (ds003604 has 4 tasks + KBIT for 277 subjects at ses-7; ds006148 has 12 tasks but a DUA and only a premorbid IQ estimate), which is outside the current "preprocessed MNI BOLD" gate; (c) NDA/NBDC cohorts (ABCD, PNC, HBN) remain blocked by access and mostly lack a full-scale IQ total.

## 6. Limits

- Metadata-only: no image data downloaded or read; counts come from S3 key listings and metadata TSVs. `participants.tsv` was missing for 461 of 1,992 datasets (older/unsupported layouts); the 14 with ≥180 listed subjects were checked by root/README.
- OpenNeuro GraphQL had 14 snapshot errors; catalog counts for those datasets may be incomplete.
- IQ detection uses column/file-name keywords then manual checks; a column named without IQ-like words could be missed, though all 71 large datasets were screened at README/phenotype level.
- osf/Zenodo checks are title/metadata scans, not exhaustive downloads; restricted NDA metadata could not be inspected.
- Sizes are OpenNeuro API totals unless stated; derivative download sizes are S3 size sums.

## Files

- `experiments/exp30_audit/KILL_RULE.md` — gate rule written first.
- `experiments/exp30_audit/exp30_openneuro_catalog.py` — GraphQL catalog scan (1,992 datasets).
- `experiments/exp30_audit/exp30_openneuro_participants.py` — `participants.tsv` scan (1,531 tables).
- `experiments/exp30_audit/exp30_openneuro_finalists.py` — README/phenotype/derivative scan for 25 finalists.
- `experiments/exp30_audit/exp30_openneuro_deepcheck.py` — task/event/derivative/target counts + overlaps for 5 deep-checked datasets.
- `experiments/exp30_audit/exp30_external_scan.py` — Zenodo/OSF/NSPN/Cam-CAN/DMCC/NDA checks.
- `experiments/results/exp30_audit_summary.json` — compact aggregate summary (pushed).
- `experiments/results/exp30_openneuro_deepcheck.json`, `experiments/results/exp30_external_scan.json` — pushed.
- `experiments/results/exp30_openneuro_catalog.json` (845 KB), `exp30_openneuro_participants.json` (1.25 MB), `exp30_openneuro_finalists.json` (38 KB) — workspace-only (too large for the inline push limit).
- `docs/exp30-report.md` — this report.
