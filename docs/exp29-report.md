# Experiment 29 — Task-only external transfer on AOMIC-ID1000 (ds003097): STOPPED AT THE GATE

**Date:** 2027-01-01. **Status:** gate failed; test not run. **No download of BOLD.** **No test result, so the site was not redeployed.** Bar: r = 0.68 across any scan type. Record line: 0.6802 (HCP Young Adult, n = 960), unchanged. This would have been an external transfer test on a named intelligence total (`IST_intelligence_total`), never an IQ record.

Kill rule: `experiments/exp29_external/KILL_RULE.md`. Written before any download. Gate: **the test only counts if at least 700 subjects have usable derivatives for at least two tasks.**

## Gate counts (OpenNeuro S3 listing audit, HTTP only; no BOLD downloaded)

| Item | Count |
|---|---|
| Participants in `participants.tsv` | 928 |
| `IST_intelligence_total` present | 926 (mean 200.63, range 68–296) |
| Age present | 928 |
| Subject folders in `derivatives/fmriprep/` | 928 |
| Subjects with any functional derivative | 881 |
| Tasks in the release (derivatives and raw) | **1: `moviewatching`** |
| Subjects with fsaverage5 BOLD both hemispheres (`hemi-L` + `hemi-R` gifti) | 881 |
| Subjects with confound regressors TSV | 881 |
| Subjects usable for `moviewatching` (gifti both hemispheres + confounds) | 881 |
| Subjects usable for **at least two tasks** | **0** |
| Raw BOLD files / subjects | 881 files, 881 subjects, all `moviewatching` |
| Per-subject raw events files | 0 (one shared `task-moviewatching_events.tsv`, 170 bytes, at dataset root) |
| **Gate: ≥ 700 subjects with ≥ 2 usable tasks** | **FAILED: 0 of 700** |

The release does not contain three tasks. Both the fMRIPrep derivatives and the raw BIDS tree contain only `task-moviewatching` (one run per subject). No other task label exists anywhere under `ds003097/`. Even a one-task model would have no event table per subject: the only events file is one shared 170-byte root file. The exp28 finding of "no rest run" is joined by "no second task", so the task-only transfer test cannot be built here.

## Decision

- Gate failed (0 subjects with at least two usable tasks, need 700). Per kill rule: **stop**.
- No BOLD download, no feature extraction, no models, no r values.
- Record and claims: not an IQ record; bar r = 0.68; record line 0.6802 unchanged.
- Site: not deployed (no test result finished).

## What this means for the next lever

The task-only transfer route needs an open cohort that actually has **at least two tasks with per-subject event timing** plus a named general-intelligence total (or full-scale IQ) and preprocessed BOLD. Candidates to audit next:
- `ds002790` AOMIC-PIOP1 already has three tasks (workingmemory, stopsignal, emomatching) and was tested in exp28 (stack r = −0.1519, dead end; Raven raw score, narrow range 13–35). It cannot be made stronger for cognition by more tasks, but it is the only open cohort with ≥2 task event tables that this lab has tested.
- Other OpenNeuro cohorts with multiple tasks and IQ: for example `ds003097` is out; check `ds000221` (blocked earlier), `ds003823`/`ds004889` only if they pass the full-scale IQ rule, or any CC0 cohort with WASI/WAIS FSIQ plus ≥2 tasks. No audited cohort passes both today.
- A record claim still needs **full-scale IQ** (not just a named total) and preprocessed MNI BOLD for rest plus tasks.

## Files

- `experiments/exp29_external/KILL_RULE.md` — gate rule written first.
- `experiments/exp29_external/exp29_external_audit.py` — HTTP-only S3 listing audit.
- `experiments/results/exp29_external_audit.json` — aggregate counts only (no subject IDs).
- `docs/exp29-report.md` — this report.
