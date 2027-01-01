# Experiment 29 kill rule — task-only external transfer on AOMIC-ID1000 (ds003097)

Date written: 2027-01-01, before any download.

## Target and claim type
- Cohort: OpenNeuro ds003097, AOMIC-ID1000, CC0.
- Target: `IST_intelligence_total` from `participants.tsv` (IST total intelligence score, a named intelligence total).
- This is an **external transfer test on a named intelligence total**. It is **not an IQ record**. Full-scale IQ stays required for any record claim (exp28 amended rule).
- Bar: r = 0.68 across any scan type. Record line stays 0.6802 (HCP Young Adult, n = 960). This test cannot change the record line.

## Gate (checked first, before any model or download)
The test only counts if **at least 700 subjects have usable derivatives for at least two tasks**.

- Usable for a task = fMRIPrep derivatives with `space-fsaverage5` surface BOLD for both hemispheres (`hemi-L` and `hemi-R` `.func.gii`) plus `desc-confounds_regressors.tsv` for that task, and readable event timing for a task contrast (raw BIDS events or equivalent). For the gate count, report both: subjects with the surface BOLD + confounds pair per task, and subjects with that plus events.
- If fewer than 700 subjects have usable derivatives for at least two tasks: **stop**. Do not download BOLD, do not build models, do not test. Report the counts (per task and for at least two tasks), write `docs/exp29-report.md`, push the small files, and do not deploy the site.

## If the gate passes (task-only test)
- Download only the fMRIPrep derivatives for the tasks the release includes, plus the phenotype columns needed (IST total, age, sex) and nothing else. Lean download: fsaverage5 gifti and confounds, one subject at a time, part saved per subject, progress logged per subject.
- Build task models the same way as the HCP stack at Schaefer-200 and Schaefer-1000 (Schaefer-2018 7-network fsaverage5 surface parcels; task contrast maps; features row-z within subject per task block).
- No rest model (exp28 established ds003097 has no resting-state run). Task-only stack of the available scales; within-cohort ceiling from the task features only; 20 fresh subject-unique 6-fold splits, 1,000-resample bootstrap CI, paired fresh-seed comparison to the pre-specified single-scale base (Schaefer-1000 task).
- Report r [bootstrap 95% CI] for each model against IST total, labelled as an external transfer test on a named intelligence total, never as an IQ record. Put the r = 0.68 bar and the 0.6802 record line in the same table.
- Labels: dead end if the bootstrap 95% CI includes zero; tie or replication if r <= 0.68 with CI above zero; above the r = 0.68 bar (transfer test only; not an IQ record) if r > 0.68.
