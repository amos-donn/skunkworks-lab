# Experiment 41 — HCP 960-subject split-half reliability repair (LR vs RL run maps)

**Label: dead end.** The task-decoding and motion controls pass at both atlases, but the true split-half fails at both atlases. The **0.6802 line stays retired** as a record attempt. Record line remains **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack) and the bar remains **r = 0.68** across any scan type. Exp41 never assigns a record.

**Date:** 2027-01-02.

**Status:** finished · pre-registered and pushed before any cohort extraction (`experiments/exp41_hcp_split/KILL_RULE.md`, commit `ffb0cf97251c5d7be74acd3478a9e5d88bcb82df`) · pre-extraction amendment correcting fixed-effects algebra (`experiments/exp41_hcp_split/KILL_RULE_ADDENDUM.md`, commit `aa788830596db78e1ab189947fd6dd8b44b01963`) · 960 subjects × 7 tasks extracted from HCP Young Adult S3 · 4,856,960,142 bytes (4.857 GB decimal, 4.5234 GiB) streamed · raw files never saved · gate FAIL at both Schaefer-200 and Schaefer-1000 · seven-input stack rerun not run · report/results/status pushed · production site deployed and verified.

## Bottom line

- **Gate: FAIL — dead end.** The pre-registered bar required pooled split-half r ≥ 0.50, pooled 95% CI lower > 0.30, and every one of seven tasks mean r ≥ 0.50 at **both** Schaefer-200 and Schaefer-1000, plus decoding and motion controls.
  - **Schaefer-200:** pooled split-half r = **0.497841** [0.493097, 0.503147]; minimum task r = **0.021817** [0.009353, 0.035718] (**gambling**). Pooled r misses 0.50 by 0.0022; four of seven tasks are below 0.50 (relational 0.3390, social 0.3729, gambling 0.0218; wm 0.5180, motor 0.7421, language 0.7388, emotion 0.5238 are ≥ 0.50).
  - **Schaefer-1000:** pooled split-half r = **0.426862** [0.422888, 0.431380]; minimum task r = **0.021226** [0.013242, 0.029770] (**gambling**). Five of seven tasks are below 0.50 (wm 0.4215, relational 0.2697, social 0.3164, emotion 0.4919, gambling 0.0212; motor 0.6500 and language 0.6661 are ≥ 0.50).
- **Positive and nuisance controls pass at both atlases.** Task decoding accuracy / balanced accuracy is 0.9189 / 0.9189 at 200 and 0.9464 / 0.9464 at 1000 (chance 1/7 = 0.1429); motion mean |r| is 0.2898 at 200 and 0.3030 at 1000; motion-adjusted accuracy / balanced is 0.9186 / 0.9186 at 200 and 0.9467 / 0.9467 at 1000. The failure is specifically the single-run split-half reliability.
- **The failure is not a 50-subject artifact.** Exp37's HCP unrelated-release check on 50 subjects gave pooled r = 0.4647 (200) and 0.3880 (1000), minimum task r = −0.0042 and 0.0082 (gambling), decoding 0.8971 / 0.9114 and motion mean |r| 0.3721 / 0.3044. The full 960-subject HCP Young Adult repair shows the same pattern. The exp37 retirement is confirmed.
- **No seven-input stack rerun.** The kill rule forbids it on gate failure. No IQ target was predicted. **Record 0.6802 and bar 0.68 unchanged; exp41 is not a record and does not reinstate the line. Label: dead end.**

## Data and recovery

- **Release and cohort:** HCP Young Adult open-access S3 (`hcp-openaccess`, prefix `HCP_1200/`, us-east-1), 960 all-7-task-complete subjects in the same order as exp11/exp20/exp32; seven tasks `wm`, `relational`, `social`, `motor`, `language`, `emotion`, `gambling`; contrasts and cope indices match exp11/exp32 (WM cope11 2BK-0BK; relational cope4 REL-MATCH; social cope6 TOM-RANDOM; motor cope21 AVG-CUE; language cope4 STORY-MATH; emotion cope3 FACES-SHAPES; gambling cope6 REWARD-PUNISH). Credentials were read from `~/hcp-s3.txt` and never printed or committed.
- **What the bucket actually contains:** there are no literal LR/RL cope files under the run directories for any of the 960 subjects. Each combined level-2 MSMAll FEAT directory stores `pe1.dtseries.nii` (one volume) and `res4d.dtseries.nii` (two volumes) per contrast. `design.fsf` lists `feat_files(1) = tfMRI_{TASK}_RL...` and `feat_files(2) = tfMRI_{TASK}_LR...`; `design.mat` is one column of ones over two points; `fmri(mixed_yn) = 3` is FSL **fixed effects**, a weighted fixed-effects fit using lower-level variances, not unweighted OLS.
- **Run-map recovery (fixed algebra):** `pe1` is the precision-weighted mean across runs; `res4d` holds the two per-run raw residuals `run_i − pe1` (opposite signs, not necessarily zero-sum). The run maps are `run_i = pe1 + res4d[:, i]`; input order was read from every subject-task `design.fsf` (all 6,720 pairs were RL then LR; `RL_then_LR = 6,720`, `LR_then_RL = 0`). CIFTI stores the two volumes time-fastest/interleaved; the cortical region was read as one contiguous 475,296-byte range and reshaped to `(59,412, 2)`. This correction was pushed in `KILL_RULE_ADDENDUM.md` before cohort extraction; the original text had assumed unweighted OLS.
- **Streaming and budget:** only 540-byte headers, 237,648 bytes of cortical `pe1`, 475,296 bytes of cortical `res4d`, the small `design.fsf` text, and tiny motion text files were read by S3 range GET. Total: **4,856,960,142 bytes = 4.857 GB decimal = 4.5234 GiB**, below the 6 GB cap. Raw bytes were held only for the current subject; raw files were never saved and raw files were deleted after parcel means were saved. Per-subject parcel means stay outside git under `~/hcp_cache/exp41/`; only aggregate results are committed.
- **QC (required before gates):**
  - `P @ pe1` matches cached exp32 combined features `X200`/`X1000` for all 960 × 7 rows with **max abs difference 0.0** at both atlases.
  - Residual columns have opposite signs at **100% of cortical vertices** for every one of the 6,720 subject-task pairs (required ≥ 99%).
  - All reconstructed run maps and parcel means are finite; motion values match cached exp32 exactly (max abs difference 0.0).
  - Descriptive check: the exp37-style unweighted run mean `0.5*(LR+RL)` correlates 0.985338 with weighted `pe1` at 200 and 0.982963 at 1000 (mean absolute parcel difference 2.39 and 3.12). It is not required to equal `pe1`.
- **Atlases:** Schaefer-2018 7-network CBIG fslr32k dlabel on the 59,412 HCP cortical grayordinates with exact label IDs. Schaefer-200: 200 parcels, labels 1..200. Schaefer-1000: 998 populated parcels, labels 1..1000 excluding 533 and 903. Schaefer-100/400/600 were also built with exact labels from the same source for the conditional stack; they were not used because the gate failed.

## Control results

All thresholds were fixed in the kill rule and its pre-extraction amendment. Bootstrap = 1,000 subject resamples within task (task equal weight), seed 20270126. Outer folds = 5-fold × 5-repeat subject-unique grouped, seed 20270125.

| Atlas | Split-half pooled r [95% CI] | Min task r [95% CI] | Task decoding acc / balanced | Motion mean abs r | Motion-adjusted acc / balanced | Gate |
|---|---|---|---|---|---|---|
| Schaefer-200 | 0.497841 [0.493097, 0.503147] | 0.021817 [0.009353, 0.035718] (gambling) | 0.918899 / 0.918899 | 0.289808 | 0.918601 / 0.918601 | split-half FAIL; decoding PASS; motion PASS |
| Schaefer-1000 | 0.426862 [0.422888, 0.431380] | 0.021226 [0.013242, 0.029770] (gambling) | 0.946429 / 0.946429 | 0.302990 | 0.946726 / 0.946726 | split-half FAIL; decoding PASS; motion PASS |

Motion predictability details: Schaefer-200 mean abs r = 0.289808, signed mean r = 0.289808, pooled Fisher-z mean r = 0.292235; Schaefer-1000 mean abs r = 0.302990, signed mean r = 0.302990, pooled r = 0.306701. Motion-adjusted accuracy/balanced pass the fixed bar (≥ 0.50 / ≥ 0.40) at both atlases.

### Per-task true split-half (LR vs RL Pearson r across parcels, n = 960 per task)

| Task | Schaefer-200 mean r [95% CI] | Schaefer-1000 mean r [95% CI] | ≥ 0.50 both atlases |
|---|---|---|---|
| wm | 0.517982 [0.502149, 0.534205] | 0.421479 [0.406965, 0.435874] | FAIL |
| relational | 0.339048 [0.324113, 0.354120] | 0.269652 [0.258745, 0.280506] | FAIL |
| social | 0.372934 [0.359621, 0.387072] | 0.316408 [0.306151, 0.327451] | FAIL |
| motor | 0.742149 [0.733646, 0.749895] | 0.650018 [0.641957, 0.657244] | pass |
| language | 0.738841 [0.729955, 0.746894] | 0.666051 [0.657314, 0.674610] | pass |
| emotion | 0.523835 [0.510438, 0.537119] | 0.491911 [0.481640, 0.503168] | FAIL |
| gambling | 0.021817 [0.009353, 0.035718] | 0.021226 [0.013242, 0.029770] | FAIL |

### Comparison with exp37 HCP 50-subject check

| Check | Exp37 HCP 50 subjects (HCP unrelated release) | Exp41 HCP 960 subjects (HCP Young Adult, LR vs RL) |
|---|---|---|
| Pooled split-half r Schaefer-200 | 0.464723 [0.441772, 0.486876] | 0.497841 [0.493097, 0.503147] |
| Pooled split-half r Schaefer-1000 | 0.388047 [0.370677, 0.406572] | 0.426862 [0.422888, 0.431380] |
| Minimum task r Schaefer-200 | −0.004246 | 0.021817 (gambling) |
| Minimum task r Schaefer-1000 | 0.008194 | 0.021226 (gambling) |
| Task decoding accuracy 200 / 1000 | 0.897143 / 0.911429 | 0.918899 / 0.946429 |
| Motion mean abs r 200 / 1000 | 0.372078 / 0.304350 | 0.289808 / 0.302990 |

Exp41 shows the same reliability failure on the proper 960-subject cohort with a different release and reconstruction route. The gambling, relational and social single-run contrasts have low split-half reliability; the failure is not explained by the 50-subject sample.

## Decision (fixed rule)

- **Gate rule:** all three controls must pass at both Schaefer-200 and Schaefer-1000. The split-half control fails at both atlases (pooled r below 0.50 at both; minimum task r far below 0.50 at both), so the gate fails.
- **Label:** **dead end**. The 0.6802 line **stays retired**; a fail keeps it retired. The line is not reinstated as a replication and is never assigned as a record by exp41.
- **Stack rerun:** not run, per the kill rule ("Do not run the seven-input stack" on fail). No substitution or tuning was done.
- **Record line and bar:** record 0.6802 (HCP Young Adult, n = 960, within-cohort seven-input stack) and bar r = 0.68 are unchanged across any scan type. No IQ target enters exp41; no IQ fit was run.
- **Honest note on the bar:** the pre-registered owner bar required every task mean r ≥ 0.50. Even if exp37's weaker 0.30 per-task floor were used, gambling (0.0218 at 200, 0.0212 at 1000) would still fail, and pooled r would still fail 0.50 at both atlases. No threshold was relaxed after seeing results.

## Caveats

- **Run maps are recovered, not literal per-run files.** The bucket does not contain separate LR/RL cope maps; recovery uses the exact fixed-effects identity `run_i = pe1 + res4d_i` from the combined level-2 MSMAll FEAT. The amendment documenting this and the corrected QC was pushed before cohort extraction. All original thresholds and labels were unchanged.
- **Fixed-effects weighting.** `pe1` is a weighted mean, not the unweighted mean of LR and RL. Control full features follow exp37 and use the unweighted run mean `0.5*(LR+RL)`; this choice was fixed in the amendment.
- **Single-run reliability is the failure point.** Decoding and motion controls pass strongly, so the failure is specific to split-half reliability of single-run HCP task contrasts.
- **No stack inputs were rebuilt.** Because the gate failed, the conditional stack was not attempted; the missing outside-git rest/86-contrast caches and the 6 GB cap are therefore moot for exp41.
- **Aggregate only.** No subject rows, subject IDs, raw files or credentials are in the repository or site JSON; per-subject parts and run-level arrays stay outside git.

## Files and verification

- Pre-registration: `experiments/exp41_hcp_split/KILL_RULE.md` (commit `ffb0cf97251c5d7be74acd3478a9e5d88bcb82df`), `experiments/exp41_hcp_split/KILL_RULE_ADDENDUM.md` (commit `aa788830596db78e1ab189947fd6dd8b44b01963`).
- Code: `experiments/exp41_hcp_split/exp41_extract.py`, `exp41_controls.py`, `exp41_site_update.py`, `exp41_notebook_update.py`.
- Results: `experiments/results/exp41_hcp_split_results.json` (aggregate-only), `experiments/results/exp41_hcp_split_status.json`.
- Site: section `<!-- EXP41HCP_LOG_START -->` added to `site/public/index.html` and served at `https://knukworks-lab-5wmjsg.freebuff.site`; aggregate JSON served at `/exp41_hcp_split_results.json`.
- Production deploy: request id `exp41-production-20270102a`, completed `2027-01-02T08:18:12.378Z`. Served HTML returned HTTP 200 (747,813 bytes) with the exp41 markers and numbers; served JSON returned HTTP 200 (24,846 bytes) with label `dead end`, gate false, stack not run.
- Notebook: exp41 entry appended to `notebook/LAB_NOTEBOOK.md` (local workspace).

**Claim label repeated:** dead end; in-cohort HCP Young Adult only; 0.6802 line stays retired as a record attempt; not reinstated; no seven-input stack rerun; record 0.6802 and bar 0.68 unchanged; never a record.

**Owner needs:** none for this result. The 0.6802 line stays retired; reviving it would need a new pre-registered test with independently reliable run-level features, not a re-analysis of these maps.
