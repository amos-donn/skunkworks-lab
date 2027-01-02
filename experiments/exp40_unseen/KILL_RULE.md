# Experiment 40 kill rule — non-OpenNeuro unseen-cohort audit and conditional frozen 0.6802 transfer test

Date written: 2027-01-02. Written before any exp40 BOLD or derivative download and before any subject-level pull. The audit before this file used only public web pages, public data dictionaries, anonymous S3 listings, HTTP HEAD checks, and the public ABIDE I phenotype CSV for counts; no imaging file and no BOLD derivative was downloaded.

## Label, fixed record and fixed bar

- **Record line before this experiment:** **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack). **Bar:** **r = 0.68** across any scan type.
- No threshold is relaxed. No record claim is allowed without beating 0.68 on data the 0.6802 model was never trained on.
- The exp39 result (AOMIC-ID1000 OOF r 0.2398, pilot) is logged and does not change the record or the bar.
- Never call a candidate target full-scale IQ unless the source names it as full-scale IQ; otherwise use the source's target name.

## Part 1 — archival gate and candidate audit

A cohort is usable only if it has all four:

- **(a) Target:** a full-scale IQ or a named general-intelligence total in the public or accessible phenotype.
- **(b) Derivative:** preprocessed MNI-space BOLD (task or rest) in a derivative format that is truly reachable by HTTP/S3 (or by the documented account route). Documentation alone is not enough; record a direct URL or the exact access step.
- **(c) n:** at least **200** participants with the target and a usable BOLD derivative (report exact n and how it was counted).
- **(d) Access:** an access path a private individual can complete alone online with **no institutional email** and **no fee**. Record every account, click-through, signature, and who must sign.

**Gate:** (a), (b) and (c) are all required. (d) is required for an actually usable private-individual path. A cohort that fails any of (a)-(d) is **DEAD END** for this experiment. Report the one gate that blocks each candidate, and report any additional failing gate only as a note.

Minimum candidates to audit: SchizConnect (BSNIP-1, BSNIP-2, COBRE and the other SchizConnect sources); NKI-RS / NKI-Rockland (including longitudinal releases and the open RBC release); COINS; NITRC; PING; ABIDE I and ABIDE II derivatives mirrors (PCP/fcp-indi S3, DCAN, NITRC, COINS); LOOKit / Children Helping Science; OpenNeuro mirrors; and the HCP-Development open subset. Include any other non-OpenNeuro archive found if it could plausibly clear the gate.

For each candidate record: n, IQ instrument, scan type, derivative location, license, exact access steps and who clicks agree, whether the derivative files are truly reachable, and the single blocking gate.

## Part 2 — only if a cohort clears the Part 1 gate

### Entry prerequisites fixed before data pull

1. **Task-condition fMRI is required** for the exp37 positive control (task-identity decoding) and for the task inputs of the frozen 0.6802 stack. Rest-only data cannot supply either. If the only archival-gate clearer has no shared task fMRI with condition labels, Part 2 stops as **DEAD END before any imaging download**; no IQ fit is run.
2. **All seven frozen 0.6802 stack inputs must be available in the same parcel spaces:** the five Schaefer-2018 task scales (100, 200, 400, 600, 1000 parcels), the rest block, and the 86-contrast task score. If any input is missing or cannot be built without refitting on the new cohort, Part 2 stops as **DEAD END before download**; no substitute model is run.
3. **Data limit:** stream at most about **25 GB decimal** total, take only the files needed for the gates and transfer test, and delete raw files after extracting parcel-level features. No full release pull. Keep all subject-level files outside git.
4. **No IQ fit before all gates pass at both Schaefer-200 and Schaefer-1000.**

### Fixed gates (exp37 logic, both Schaefer-200 and Schaefer-1000)

- **Control 1 — true split-half reliability.** Use the exp37 condition-level alternating-halves rule if task condition betas exist: sort conditions alphabetically; half A = positions 0, 2, 4, …; half B = positions 1, 3, …; mean beta per half; Pearson r across parcels per subject; Fisher-z mean across subjects, back-transformed; 1,000-subject bootstrap seed 20270126. **Pass:** pooled mean r **>= 0.50**, bootstrap 95% CI lower **> 0.30**, and every task mean r **>= 0.30**. If only rest runs exist and Part 2 were otherwise eligible, the pre-registered fallback is first `floor(T/2)` volumes vs remaining volumes using the exp39 half-run OLS design; same thresholds. No threshold is relaxed.
- **Control 2 — positive control: task-identity decoding (exp37).** Row-z condition-level beta maps, nearest-centroid classifier, 5-fold x 5-repeat subject-unique grouped folds seed 20270125, distances averaged over repeats. **Pass:** overall accuracy **>= 0.50** and balanced accuracy **>= 0.40** (chance = 1 / number of task conditions). Requires at least two task conditions with usable maps. **If no task conditions exist, the positive control cannot be computed and the gate is a FAIL.** No unregistered substitute positive control is allowed.
- **Control 3 — motion / nuisance (exp37).** (i) Predict z-scored mean FD from the row-z full feature with ridge alpha **1000.0**, 5-fold x 5-repeat subject-unique grouped folds seed 20270125; **pass:** mean absolute r **< 0.50**. (ii) Motion-adjusted task decoding residualising features on training-fold intercept + z-scored mean FD; **pass:** accuracy **>= 0.50** and balanced **>= 0.40**. Both parts must pass at both atlases.
- **Gate rule.** Split-half or positive control fails at either atlas -> **GATE_FAIL / STOP / dead end**; no IQ fit and no brain-target correlation. Core controls pass but motion fails at either atlas -> **NUISANCE_TIE / STOP**; no IQ fit. All three pass at both atlases -> frozen transfer test may run.

### Frozen transfer test (run only if all gates pass)

- **No refit on the new cohort.** Apply the HCP-fitted 0.6802 seven-input stack frozen: five Schaefer task-scale scores (100, 200, 400, 600, 1000), exact-S3 Schaefer-200 rest block, and 86-contrast score, combined with the HCP-fitted stack weights and intercept. Only within-subject row-z of candidate features is applied. Any candidate-fitted scaling, weight, or calibration is forbidden.
- **Primary scale:** Schaefer-1000; report Schaefer-200 as secondary. Target is the candidate's named full-scale IQ or general-intelligence total.
- **Statistics:** Pearson r between frozen prediction and target; 1,000-resample subject bootstrap 95% CI seed 20270126; 1,000-label two-sided permutation p seed 20270127. Report n, r, CI, p, target summary, and direct comparison with 0.6802 and 0.68.

### Pre-registered numeric label rule (apply in this order)

1. **dead end:** any Part 1 or Part 2 gate failure; missing mandatory stack input; or primary transfer r <= 0 or bootstrap 95% CI lower <= 0.
2. **record:** primary transfer r **> 0.6802** AND bootstrap 95% CI lower **> 0.68** on data the model was never trained on. Only then does the record line change.
3. **replication:** primary transfer r **>= 0.68**, but the record rule is not met (bar reached; record unchanged).
4. **tie:** primary transfer r **< 0.68** and bootstrap 95% CI upper **>= 0.68** (cannot reject the bar; record unchanged).
5. **pilot:** primary transfer r **< 0.68** and bootstrap 95% CI upper **< 0.68** (clearly below the bar; record unchanged).

## Reporting, owner action and publication

- Report the full candidate audit with direct URLs/dates, exact n, IQ instrument, scan type, derivative location, license, access steps and signer, true reachability, and the single blocking gate per candidate.
- If no cohort clears, or no clearing cohort can run Part 2, say so plainly; do not pull imaging and do not run any IQ fit. State the one gate that blocks each candidate and list what the owner personally would have to do to unlock the best candidate (including whether an institutional official, notarization, personal email, institutional email, fee, or parent/guardian certificate is required).
- Push this kill rule before any imaging data pull. Push the report, results JSON and status JSON to `main`; update the lab site; deploy to production and verify served HTML/JSON and markers; keep credentials out of the repo and chat.
