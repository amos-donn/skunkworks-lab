# Experiment 28 kill rule (written before any download)

Date: 2027-01-01. Owner standard: new data before new methods.

An eligible external cohort must meet ALL FOUR conditions:
1. At least 200 usable subjects (with usable target, age, sex and complete rest + task BOLD).
2. Full-scale IQ as a continuous score (not a short fluid test, not a narrow raw Raven range).
3. BOLD already in MNI space or fMRIPrep-style preprocessed derivatives that can supply fixed Schaefer-200/1000 parcels.
4. Licence open to this lab (CC0 or equivalent, no data use agreement that blocks us; HCP-Aging is blocked: terms need an institutional email).

Rule: audit over HTTP first (file listings, sizes, phenotype tables). Do NOT download raw data for any cohort that fails. If no cohort meets all four, stop and report which condition each failed.

Planned checks: NKI-Rockland (OpenNeuro ds000030), NKI-RS-wide, and any OpenNeuro or other dataset with full-scale IQ and 7 or more tasks.

If one cohort passes: download only rest + task derivatives needed, run the exp25 fixed-parcel test (Schaefer-200/1000 task scores, rest score, within-cohort ceiling, stack rebuilt on the cohort's own folds, bootstrap CI, paired fresh-seed comparison to the single-scale base), report r against the r = 0.68 bar with a label: record, tie, replication or dead end. I will not test this lab's own method weights to pick a winner; the pre-specified base is the Schaefer-1000 task score.
