# Experiment 28 — External cohort audit for a zero-shot fixed-parcel test

**Date:** 2027-01-01. **Status:** closed at the audit stage. **Outcome:** no cohort passes the kill rule. **No data downloaded. No new model run.**

Kill rule (written first): an eligible cohort needs (1) at least 200 usable subjects, (2) full-scale IQ as a continuous score, (3) BOLD already in MNI space or fMRIPrep-style derivatives that can supply fixed Schaefer-200/1000 parcels, and (4) a licence open to this lab. HCP-Aging is blocked (institutional email). See `experiments/exp28_external/KILL_RULE.md`.

## Audit (HTTP only)

| Candidate | N | Full-scale IQ | Preprocessed MNI BOLD | Licence | Verdict |
|---|---|---|---|---|---|
| **ds000030** UCLA LA5c (often named NKI-Rockland) | 272 participants; 268 rest; 201 with rest + all 7 task types | **FAIL** — `phenotype/wais.tsv` has only WAIS raw subtest totals (`voc_totalraw`, `mr_totalraw`, `lns_totalraw`); no FSIQ column in participants or phenotype | **FAIL** — OpenNeuro root has no derivatives folder; only raw sub-* and phenotype; PCP preprocessed dataset is legacy openfmri, not on OpenNeuro S3 | PASS — CC0 | FAIL (2, 3) |
| **NKI-RS-wide / Enhanced Rockland** (INDI / NITRC) | 1,000+ (about 1,329 in AI2D listing) | **FAIL** — WASI-II FSIQ exists but full phenotypic release needs a data usage agreement; open neuroimaging release has age, sex and handedness only | **FAIL** — raw BIDS only; the data descriptor says only raw neuroimaging is released | **FAIL** — CC BY-NC-SA; full phenotype needs a DUA | FAIL (2, 3, 4) |
| **ds001021** NKI-sample (OpenNeuro) | 1 subject | FAIL — participants has only age, sex, handedness | FAIL — raw only | PASS — CC0 | FAIL (1, 2, 3) |
| **ds002790** AOMIC-PIOP1 | 226; CC0; fMRIPrep derivatives in MNI present | **FAIL** — `raven_score` only (Raven standard progressive matrices raw score), no full-scale IQ | PASS — derivatives/fmriprep, freesurfer, vbm | PASS — CC0 | FAIL (2) |
| **ds003097** AOMIC-ID1000 | 928 participants (926 with score); CC0; fMRIPrep derivatives in MNI present (577 GB of derivatives) | **FAIL** — `IST_intelligence_total` ("IST total intelligence") is an unstandardized IST raw sum, mean 200.63 SD 40.41, range 68–296; not full-scale IQ | PASS — derivatives/fmriprep present | PASS — CC0 | FAIL (2) |
| **ds000221** LEMON | 318 rows; participants has only gender and 5-year age bins | **FAIL** — no IQ column in participants; no full-scale IQ | Not needed | PASS — CC0 | FAIL (2) |
| **HCP-Aging / HCP-D** | Large | — | — | BLOCKED — terms need an institutional email | Not eligible per owner |

Other checks: the OpenNeuro derivatives project lists ds000030-mriqc only (no fMRIPrep for ds000030). ds004472 returned no files on OpenNeuro S3. ABIDE and similar IQ-rich sets are behind data use agreements and were not eligible.

## Why this is a stop, not a workaround

- Deriving a FSIQ from three WAIS raw subtests would be a new score, not the owner's "full-scale IQ as a continuous score". It would break the kill rule.
- Treating the AOMIC IST total as full-scale IQ would also break condition 2, and ID1000 has only three tasks, so no 86-contrast score could be built.
- The open NKI-RS neuroimaging release has no cognitive scores, and its FSIQ sits behind a DUA.
- No raw or derivative data were downloaded for any failing cohort.

## What would pass

An openly licensed cohort (CC0 or equivalent) with at least 200 subjects, a column that is full-scale IQ (WAIS/WASI FSIQ or a documented IQ-scale composite, continuous), and MNI-space preprocessed BOLD (fMRIPrep or equivalent) for rest plus as many tasks as it has. None of the audited cohorts has all four.

## Result labels

No test was run, so there is no record, tie, replication or dead end result. The r = 0.68 bar and the 0.6802 record line are unchanged.

## Files

- `experiments/exp28_external/KILL_RULE.md` — kill rule, written before the audit.
- `experiments/exp28_external/exp28_external_audit.py` — HTTP audit script (re-runnable, prints the table above).
- `experiments/results/exp28_external_audit.json` — aggregate audit record (no subject ids).
