# Experiment 30 kill rule — wide audit of open cohorts for a task transfer test

Date written: 2027-01-02, before any BOLD download and before the audit scan.

## Purpose
Find an open cohort that can run a task-based external transfer test and clear the exp30 gate. This is an audit only. **No image data is downloaded during the audit.** If a cohort clears the gate and is small enough to fetch, the audit says which cohort and how many GB; the download waits until the audit is written.

## Claim type
- The target may be a named general-intelligence total or full-scale IQ. A named total is an **external transfer test on that named total**, never an IQ record.
- Full-scale IQ is required for any record claim (exp28 amended rule). Bar: r = 0.68 across any scan type. Record line stays 0.6802 (HCP Young Adult, n = 960). This audit cannot change the record line.

## Gate
A cohort passes only if all three hold:
1. **Usable derivatives on 2+ tasks:** at least **200 subjects** have usable derivatives for at least **two tasks**. Usable for a task = preprocessed BOLD derivative in MNI space (fMRIPrep `space-MNI..._desc-preproc_bold` or equivalent, or fsaverage5 surface BOLD gifti for both hemispheres) plus confound regressors for that task, **and per-subject event timing** for that task. Rest is a bonus, not required.
2. **Target per subject:** a named general-intelligence total or full-scale IQ is present as a per-subject number in the dataset metadata/phenotype table for at least 200 subjects.
3. **License and access:** the license text in the dataset metadata allows our use with our current credentials (for example CC0, CC-BY, PDDL, or an open license with no data use agreement we cannot sign). If the dataset needs a data use agreement, application, or credentials we do not have, it fails the access limb.

If a cohort fails any limb: it is **not feasible** and the audit says why (counts, sizes, missing target, license/access text). A cohort that passes all three clears the gate.

## Audit method
- Scan OpenNeuro, NDA-style public mirrors, UCL, Zenodo, OSF, and major lab releases.
- Use metadata only: S3/HTTP listings, `dataset_description.json`, `participants.tsv` / `participants.json`, BIDS `task-*` filenames, `*_events.tsv` keys, `derivatives/fmriprep` keys, license text. Do not rely on paper claims.
- Skip cohorts already audited: ds007286, ds005237, ds004796, ds000030, NKI-RS-wide, AOMIC-ID1000 (ds003097), AOMIC-PIOP1 (ds002785), LEMON, HCP-Aging, HCP-D. ds002790 (AOMIC-PIOP2) was already tested in exp28 under the PIOP1 label.
- Output: scripts in `experiments/exp30_audit/`, aggregate counts only (no subject IDs), ranked table in `docs/exp30-report.md`, small files pushed.

## Stop rule
- Do not download image data in exp30. Report the winning cohort and its estimated download size in GB.
- Start a download only after the audit is written and only for a cohort that clears the gate.
