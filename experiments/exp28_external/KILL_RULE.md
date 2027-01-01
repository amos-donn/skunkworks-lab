# Experiment 28 kill rule (amended by owner decision, 2027-01-01)

Date first written: 2027-01-01, before any download. Amended: 2027-01-01, after the HTTP audit found no eligible cohort.

## Original rule (still the record rule)
An eligible cohort for a RECORD claim needs all four:
1. At least 200 usable subjects.
2. Full-scale IQ as a continuous score.
3. BOLD already in MNI space or fMRIPrep-style derivatives that can supply fixed Schaefer-200/1000 parcels.
4. Licence open to this lab (CC0 or equivalent; HCP-Aging is blocked).

## Owner amendment
- Full-scale IQ stays required for any record claim.
- A general-intelligence total score may be used for a TRANSFER test only.
- Every result must be labelled by its own target name (for example "IST total intelligence" or "Raven raw score"). Never call it IQ.
- A transfer test asks whether the fixed-parcel models carry to new people and scanners. A named intelligence total answers that.

## Consequence
- ds003097 AOMIC-ID1000 (CC0, 928 participants, fMRIPrep derivatives in MNI, target `IST_intelligence_total`) passes the amended transfer rule: at least 200 usable subjects, continuous named intelligence total, MNI-space fMRIPrep derivatives, open licence.
- ds002790 AOMIC-PIOP1 (CC0, 226 participants, fMRIPrep derivatives in MNI, target `raven_score`) passes the amended transfer rule as a second, smaller check.
- Neither test can set the HCP record. Record claims still need full-scale IQ. Results are labelled as transfer tests on the named target and compared with the r = 0.68 bar.
- Run the same fixed-parcel models as exp25: Schaefer-200 task score, Schaefer-1000 task score, Schaefer-200 rest score, 86-contrast score where the task set allows (not applicable here: AOMIC has 3-5 tasks, not the HCP seven-task battery), within-cohort ceiling, stack rebuilt on the cohort's own folds, 20 fresh 6-fold splits, 1,000-resample bootstrap CI, paired fresh-seed comparison to the single-scale base (Schaefer-1000 task).
- Keep the download lean: only fMRIPrep BOLD derivatives and phenotype columns needed. Log progress per subject and save one part per subject so a stop does not lose work.
