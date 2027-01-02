# Experiment 40 — non-OpenNeuro unseen-cohort audit and conditional frozen 0.6802 transfer check

**Label: dead end.** No non-OpenNeuro cohort can run the frozen 0.6802 transfer test. The record line stays **0.6802** (HCP Young Adult, n = 960, within-cohort seven-input stack) and the bar stays **r = 0.68** across any scan type.

**Audit date:** 2027-01-02 (public pages, dictionaries, anonymous S3 listings and HTTP HEAD checks only).

**Status:** finished · pre-registered and pushed before any imaging pull (`experiments/exp40_unseen/KILL_RULE.md`, commit `95bb22b7ecdf5d1ced914ead45987c7944091c42`, blob `c20356462dbca0e52fb83cb09167a04a2624e5c3`) · 16 candidate/platform rows audited · ABIDE I and ABIDE II clear only the archival gate · Part 2 stops as a dead end before download · **0 imaging files pulled, no IQ fit, no transfer r** · report/status/JSON pushed · production site deployed and verified.

## Bottom line

- **No cohort can run the Part 2 transfer test.** ABIDE I and ABIDE II pass the archival gate (a)-(d): full-scale `FIQ`, preprocessed MNI BOLD on public S3, n > 200, and no-institution/no-fee access. But both are **resting-state only**. The pre-registered exp37 task-identity positive control cannot be computed, so the gate is a mandatory FAIL; and the five Schaefer task scales plus 86-contrast score needed for the frozen 0.6802 stack do not exist in ABIDE. A resting-only download would not change that. ABIDE I/II were already used in exp1-9 and exp18.
- **All other candidates fail at least one archival gate.** The most common blocker is **(d)**: BSNIP-1/BSNIP-2, NKI-RS, the NKI longitudinal releases, PING and HCP-Development all require an institutional official, notarized DUA or NDA Signing Official. COBRE fails **(c)** with 198 subjects in SchizConnect/COINS (147 in INDI). fBIRN fails **(b)** (raw NIfTI only). MCICShare and the other SchizConnect sources fail **(a)** (no full-scale IQ). LOOKit fails **(b)** (no MRI/BOLD). COINS and NITRC are platforms, not cohorts; OpenNeuro mirrors add no new cohort.
- **No imaging was pulled and no IQ fit was run.** The pre-registered rule forbids an IQ correlation before the gates pass. Label: **dead end**. Record and bar unchanged.

## Archival gate used

A cohort is usable only if it has **(a)** a full-scale IQ or named general-intelligence total, **(b)** preprocessed MNI BOLD (task or rest) truly reachable by HTTP/S3 or its documented account route, **(c)** at least 200 participants with the target and a usable derivative, and **(d)** an access path a private individual can complete alone online with no institutional email and no fee. (a), (b) and (c) are all required; (d) is required for an actually usable path. Any failure is **DEAD END**. The gate and the conditional Part 2 protocol were pushed before any imaging pull.

## Candidate audit

| Candidate | n | IQ / general-intelligence instrument | Scan type | Derivative location | License | Derivatives truly reachable? | Blocking gate |
|---|---|---|---|---|---|---|---|
| **BSNIP-1** | 2,415 shared (NDA 2274); ~1,098 with image records | BACS composite + WRAT-4; **no FSIQ/WASI found** | Rest, T1w, DTI; no task | NDA 2274; no public HTTP/S3 | NDA DUC | No | **(d)** |
| **BSNIP-2** | 1,206 imaging + clinical; 1,732 shared (NDA 2165) | BACS composite + WRAT-4; **no FSIQ/WASI found** | Rest, T1w, DTI; no task | NDA 2165; no public HTTP/S3 | NDA DUC | No | **(d)** |
| **COBRE** (SchizConnect/COINS) | **198** SchizConnect/COINS; **147** INDI | **WASI Sum IQ** (CNP_22; Verbal IQ, Performance IQ) | Rest, T1w; no task | SchizConnect DICOM package; preprocessed MNI not documented; separate figshare set ~146 | SchizConnect + COBRE DUA | After free account/DUA; not anonymous | **(c)** |
| **fBIRN Phase II** | 255 enrolled / 251 imaging; 172 in BDR release | IQ > 75 eligibility; **no FSIQ variable found** | Task (Sternberg, oddball, sensorimotor, breath-hold) + rest; T1w | BDR unprocessed NIfTI only; no MNI derivatives | BIRN DUA | Raw only | **(b)** |
| **MCICShare** | 212 | WRAT-3 Reading only; no FSIQ | Rest, T1w, DTI | SchizConnect/COINS DICOM | SchizConnect + MCIC DUA | After account/DUA | **(a)** |
| **NUSDAST / NMorphCH / REWARD** | NUSDAST 368 imaging; others not counted | None found in public dictionaries | Structural (NUSDAST/NMorphCH); task (REWARD) | XNAT Central / NUNDA / source | Source DUAs | Source-dependent | **(a)** |
| **NKI-RS / Rockland Sample I** | **1,500** (2011-2020); open RBC release 1,329 | **WASI-II FSIQ-4** in full phenotype; **none in open release** | Rest, checkerboard, breath-hold; T1w, DTI | Open RBC C-PAC/fMRIPrep/XCP-D MNI; legacy C-PAC S3; IQ gated | CC BY-NC 4.0; RBC open CC BY-NC-SA 4.0; DUA | Imaging yes; **IQ no** | **(d)** |
| **NKI-Rockland longitudinal** (CLG, MIVAC) | CLG 369 recruited / 326 baseline; MIVAC 348 baseline / 219 ×3 timepoints | WASI-II | Rest, checkerboard, breath-hold | RBC preprocessed MNI; IQ gated | CC BY-NC 4.0; DUA | Imaging yes; **IQ no** | **(d)** |
| **COINS** | Platform; ABIDE pre-approved; COBRE 198; NKI separate DUA | Study-specific | Study-specific | Study download center after request | Study-specific DUA | ABIDE/COBRE after DUA; NKI IQ no | **platform** |
| **NITRC** | Platform; no cohort of its own | Study-specific | Study-specific | Registry / links / NITRC-IR | Study-specific | No cohort | **platform** |
| **PING** | 1,493 shared; 1,239 acceptable imaging | NIH Toolbox eight subtests/raw scores; **no FSIQ**; no named total confirmed | Rest, T1/T2, DWI; no task | NDA 2607; no documented preprocessed MNI BOLD | NDA DUC | No | **(d)** |
| **ABIDE I** | 1,112 released; **965** with FIQ>50 + usable FILE_ID; 19 sites | **FIQ full IQ standard score**, mixed instruments (WASI 507 etc.) | Rest, T1w; **no task** | **PCP public S3** MNI152 3 mm `func_preproc`; ROI CC200/CC400 | CC BY-NC-SA 3.0 | **Yes, anonymous** | **Part 2: no task positive control / no stack task inputs** |
| **ABIDE II** | 1,114 released; 1,007 rows read; **908** fiq>50; **732** fMRIPrep subjects | **fiq full IQ standard score**, mixed instruments | Rest, T1w, DWI subset; **no task** | **fMRIPrep public S3** MNI152NLin2009cAsym BOLD; DCAN CIFTI/ROI | CC BY-NC-SA | **Yes, anonymous** | **Part 2: no task positive control / no stack task inputs** |
| **LOOKit / Children Helping Science** | Webcam studies; not a fixed cohort | None | **No MRI/BOLD** | Video/behavioral data only | Platform terms | No BOLD derivative exists | **(b)** |
| **OpenNeuro mirrors** | Same OpenNeuro snapshots; no new cohort | OpenNeuro only | OpenNeuro only | s3://openneuro.org; datasets.datalad.org | OpenNeuro snapshot | Only OpenNeuro | **mirror only** |
| **HCP-Development** | 652 released (Lifespan 2.0) | **No FSIQ**; Matrix Reasoning subtest; NIH Toolbox Total Cognition Composite (cogcomp01) is a composite, not IQ | Rest + task; recommended fMRI **CIFTI only** | NDA 2846, ABCD/CCF group; gated S3 manifest | NDA DUC | No | **(d)** |

### Access steps, signer and reachability detail

- **BSNIP-1 (NDA 2274) and BSNIP-2 (NDA 2165):** create an NDA account (Login.gov), open Data Permissions, request the collection, and complete a Data Access Request / Data Use Certification. The applicant signs, and an authorized institutional Signing Official signs. NDA criteria require an eRA Commons **PI-role** account, institutional email, an NIH-recognized institution with an active FWA, and permanent employment; DAC review and annual renewal follow. No NDA fee. **Who agrees:** applicant + institutional Signing Official. **Reachable:** no public derivative; not verified as preprocessed MNI. Both also lack a full-scale IQ (BACS/WRAT only).
- **COBRE (SchizConnect/COINS):** create a free SchizConnect account (Auth0 email signup), log in, query, click the SchizConnect DUA and COBRE DUA, and request download; the data-source administrator reviews and files the DUA, and files are staged in 10 GB segments. COINS alternative: create an account with any email and click the study DUA. **Who agrees:** requester; no institutional signature in the COBRE DUA. **Reachable:** after free account/DUA; not anonymous. SchizConnect packages COBRE as DICOM; preprocessed MNI derivatives are not documented there. **Gate (c): 198 (SchizConnect/COINS) or 147 (INDI), below 200.** A separate figshare preprocessed resting-state set has ~146 subjects, not the full cohort.
- **fBIRN Phase II:** BDR uses a valid email login and the BIRN Data Usage Agreement; SchizConnect uses the free account and click-through DUA. **Who agrees:** requester (email login / click-through); no institutional signature documented. **Reachable:** BDR states all imaging is unprocessed NIfTI and the repository provides no derived data or processing pipelines. No preprocessed MNI derivative was found. The BDR shared release is 172 subjects; 255 were enrolled / 251 had imaging. **Gate (b).**
- **MCICShare:** free SchizConnect account and click-through SchizConnect + MCIC DUAs, or COINS account and click-through. **Who agrees:** requester; no institutional signature documented. **Reachable:** after account/DUA; DICOM packaging. Public dictionary has only WRAT-3 Reading, no FSIQ. **Gate (a).**
- **Other SchizConnect sources:** NUSDAST (368 with imaging, structural only), NMorphCH and REWARD (no qualifying IQ in public dictionaries). Access is via SchizConnect/X-NAT/NUNDA after source DUAs; **gate (a)** fails before derivative reachability matters.
- **NKI-RS / Rockland Sample I:** open imaging is on `s3://fcp-indi/data/Projects/RocklandSample/RawDataBIDSLatest` without an account, and RBC open NKI derivatives are via DataLad/GitHub without a DUA; the public RBC participant dictionary has **no IQ**. Full phenotype/IQ: download the NKI-RS DUA, complete recipient/PI and institution, have a designated institutional representative **sign and notarize** the DUA, and email it to `RocklandSample.Enduser@nki.rfmh.org` with scope of work and PI CV/biosketch; after NKI approval, request a LORIS or COINS account by email. No dataset fee was found; notarization cost is external. **Who agrees:** designated institutional official signs and notarizes; PI/recipient signs; NKI staff approve. **Reachable:** open imaging derivatives yes; IQ no without the DUA. RBC warns of a wrong TR in NIfTI headers (correct TR in JSON) and temporarily removed downstream connectivity/ALFF/ReHo derivatives. **Gate (d).**
- **NKI-Rockland longitudinal (CLG, MIVAC):** same NKI DUA; institutional official signature and notarization required; IQ in the DUA-gated phenotype; open RBC imaging derivatives. **Gate (d).**
- **NKI open RBC release:** n = 1,329, 2,306 sessions, open processed MNI imaging, **no IQ in public participant table**. **Gate (a)** for the open release; it cannot test IQ.
- **COINS:** anyone with an email can create a free account and click a study DUA; ABIDE is pre-approved for instant sharing, COBRE is click-through, and NKI full phenotype still needs the separate NKI DUA. **Reachable:** study-specific. No single COINS cohort clears all gates and can run Part 2.
- **NITRC:** free account; personal email accepted; organization, address, phone and ORCID are optional. INDI access request asks for name, institution, research level, email and expertise; an INDI team member approves manually. **Who agrees:** requester; no institutional signature documented for NITRC/INDI itself. NITRC is a registry and does not bypass NKI's DUA or NDA for PING/HCP-D.
- **PING:** NDA collection 2607. Create NDA account, request access, complete DAR/DUC, applicant e-signs, authorized institutional Signing Official signs, DAC reviews; annual renewal. NDA criteria require eRA Commons PI role, institutional email, active FWA and permanent employment. **Reachable:** no anonymous derivative; no documented preprocessed MNI BOLD release (historical PING-IN-A-BOX disks held raw data; now NDA). No FSIQ documented. **Gate (d)** (also a, b).
- **ABIDE I:** public S3/HTTPS requires no account and no click-through; phenotype CSV loads directly; PCP `func_preproc` is MNI152 3 mm and objects such as `KKI_0050779_func_preproc.nii.gz` (96,021,714 bytes) and `OHSU_0050147_func_preproc.nii.gz` (49,491,933 bytes) returned HTTP 200. Official ABIDE/NITRC route: free NITRC account (personal email accepted; organization optional) plus INDI access request; manual INDI approval; no institutional sign-off documented. **Who agrees:** none on S3; INDI team approves the official route. **License:** CC BY-NC-SA 3.0, non-commercial research. **Gate:** archival **PASS** (965 with FIQ>50 and usable FILE_ID; 77 `no_filename`, 72 missing FIQ); **Part 2 dead end** because shared data are resting-state only.
- **ABIDE II:** public fcp-indi S3; fMRIPrep MNI152NLin2009cAsym BOLD is anonymously reachable (for example `sub-29006/ses-1/.../sub-29006_ses-1_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz`, 416,754,046 bytes); per-site `participants.tsv` files include `fiq`; 732 fMRIPrep subject prefixes listed. Official route: free NITRC/INDI; ABIDE II composite phenotype via NITRC download 9108. **License:** CC BY-NC-SA. **Gate:** archival **PASS** (908 fiq>50 among 1,007 rows read; published FIQ working set 892); **Part 2 dead end** because shared data are resting-state only.
- **LOOKit / Children Helping Science:** researcher account and platform terms; webcam video and behavioral responses; **no MRI/BOLD** and no full-scale IQ. **Gate (b)** (also a).
- **OpenNeuro mirrors:** AWS Open Data `s3://openneuro.org`, DataLad and AWS Marketplace mirror OpenNeuro snapshots only; they add no non-OpenNeuro cohort. ABIDE's fcp-indi S3 mirror is separate and covered under ABIDE. **No new cohort.**
- **HCP-Development:** NDA collection 2846 under the ABCD/CCF permission group. NDA account, DAR/DUC, applicant e-signature, authorized institutional Signing Official, eRA Commons PI role, institutional email, active FWA, annual renewal. No open subset without institutional sign-off. The recommended 1.6 TB `HCPDevelopmentRec` package has fMRI in **CIFTI only**, not MNI 4D NIfTI. No FSIQ; Matrix Reasoning subtests only, plus the named NIH Toolbox Total Cognition Composite. **Gate (d)** (also a, b).

## Part 2 — no transfer test, no IQ fit

The kill rule pre-registered the exp37 true split-half, task-decoding positive control and motion gates at Schaefer-200 and Schaefer-1000 before any download, and fixed the frozen seven-input stack and numeric labels. **No gate was run because no valid task-condition dataset exists on which the mandatory positive control could be computed.**

- The only archival clearers are ABIDE I and ABIDE II. Their shared data are resting-state fMRI only (no task conditions and no task contrasts). The exp37 positive control is task-identity decoding. With no task conditions it cannot be computed; the pre-registered rule treats that as a mandatory gate failure. No unregistered substitute control was invented.
- The HCP-fitted 0.6802 stack requires the five Schaefer task-scale scores (100, 200, 400, 600, 1000), the exact-S3 Schaefer-200 rest block, and the 86-contrast task score. ABIDE has no task scales and no 86-contrast score; the stack cannot be formed without changing the model. That is also a dead end.
- **Data pulled:** 0 bytes of imaging/BOLD; **IQ fit:** not run; **transfer r:** none; **label:** dead end. Record **0.6802** and bar **0.68** unchanged.
- ABIDE I/II were already used in exp1-9 (FIQ/rest connectome work) and exp18 (HCP rest-only model applied to ABIDE II), so they are not a fresh route for the seven-input stack either.

## What the owner must do to unlock the best candidate

**Best blocked candidate: NKI-RS / Rockland Sample I** — n = 1,500, WASI-II FSIQ-4, resting plus checkerboard/breath-hold fMRI, and open processed MNI imaging derivatives. Its single blocker is **(d)**: the IQ-bearing full phenotype needs an institutional DUA.

1. You cannot do this alone with a personal email. NKI-RS requires an institutional affiliation and a designated institutional official.
2. Have an authorized institutional representative **sign and notarize** the NKI-RS DUA. This is not an online click-through; the DUA defines the recipient PI and institution and asks for a scope of work and PI CV/biosketch.
3. Email the signed DUA to `RocklandSample.Enduser@nki.rfmh.org`; NKI staff review and approve.
4. After approval, request a LORIS or COINS account by email and download the full phenotype plus imaging. No dataset fee was found; notarization cost is external. No parent/guardian certificate is involved for NKI-RS because the Rockland Sample I participants are adults; an institutional official and notarization are the requirements.

**Important limit:** NKI task fMRI is checkerboard/breath-hold, not the HCP seven-task battery. Even unlocked, NKI-RS **cannot** supply the five Schaefer task scales and 86-contrast score for the exact 0.6802 seven-input stack. It could support a frozen HCP rest-block test or a new pre-registered model. The NDA alternatives (BSNIP-1/2, HCP-D) need an eRA Commons PI account, institutional email, active FWA and institutional Signing Official; BSNIP has no FSIQ and rest only, and HCP-D has no FSIQ and CIFTI-only fMRI. None is a better unlock for this transfer test. No available non-OpenNeuro cohort has both a full-scale IQ and the HCP seven-task battery.

## Limits of this audit

- Audit evidence is public documentation, data dictionaries, anonymous S3 listings, HTTP HEAD checks and the public ABIDE I phenotype CSV. Gated files were not downloaded and no account was created. Where a derivative is behind a DUA/NDA, "reachable" means the documented path exists after approval, not that the file was fetched.
- The ABIDE n counts are counts of public tables at the access date: ABIDE I 1,112 rows with 965 FIQ>50 + usable `FILE_ID`; ABIDE II 1,007 rows in per-site TSVs read with 908 `fiq`>50 and 732 fMRIPrep subject prefixes. Missing FIQ and unreadable site TSVs are reported, not imputed.
- Targets are named by source: ABIDE `FIQ`/`fiq` (mixed full-IQ instruments), COBRE WASI Sum IQ, NKI WASI-II FSIQ-4. No target is upgraded to "WAIS full-scale IQ" without source support.

## Files

- `experiments/exp40_unseen/KILL_RULE.md` — archival gate, candidate list, conditional Part 2 gates, frozen stack rule, label rule (commit `95bb22b7`).
- `experiments/exp40_unseen/exp40_unseen_audit.py` — aggregate audit table and JSON writer (no imaging pull).
- `experiments/results/exp40_unseen_results.json` — full candidate audit and decision.
- `experiments/results/exp40_unseen_status.json` — status summary.
- `experiments/exp40_unseen/exp40_unseen_site_update.py` — site section builder.
- `site/public/exp40_unseen_results.json` — aggregate JSON served with the site.

## Audit date and direct sources

All pages and endpoints below were checked on **2027-01-02**. Direct per-candidate URL arrays are also stored in `experiments/results/exp40_unseen_results.json` under `candidates[].urls`.

- BSNIP-1: https://nda.nih.gov/edit_collection.html?id=2274 · https://nda.nih.gov/nda/access-data-info · https://pmc.ncbi.nlm.nih.gov/articles/PMC5314430/
- BSNIP-2: https://nda.nih.gov/edit_collection.html?id=2165 · https://pmc.ncbi.nlm.nih.gov/articles/PMC11908281/ · https://pmc.ncbi.nlm.nih.gov/articles/PMC8781330/
- COBRE: https://schizconnect.org/documentation/data-usage-agreements · https://schizconnect.org/uploads/data-dictionaries/COBRE_Data_Dictionary.xlsx · https://pmc.ncbi.nlm.nih.gov/articles/PMC4682903/
- fBIRN: https://pmc.ncbi.nlm.nih.gov/articles/PMC4651841/ · https://schizconnect.org/documentation/by-project
- MCICShare: https://schizconnect.org/uploads/data-dictionaries/MCIC_Data_Dictionary.xlsx · https://schizconnect.org/documentation/data-usage-agreements
- Other SchizConnect sources: https://schizconnect.org/documentation/by-project · https://schizconnect.org/uploads/data-dictionaries/NUSDAST_data_dictionary_181009.csv · https://schizconnect.org/uploads/data-dictionaries/NMorphCH_data_dictionary_181009.csv · https://schizconnect.org/uploads/data-dictionaries/REWARD_data_dictionaries_final.csv
- NKI-RS: https://rocklandsample.org/for-researchers/step-2-data-usage-agreement · https://rocklandsample.org/phenotypic-data · https://rocklandsample.org/wp-content/uploads/2023/03/DUA.pdf · https://reprobrainchart.github.io/docs/datasets/
- NKI longitudinal: https://www.nature.com/articles/s41597-022-01329-y · https://pmc.ncbi.nlm.nih.gov/articles/PMC13424306 · https://rocklandsample.org/phenotypic-data
- COINS: https://coins.trendscenter.org/ · https://pmc.ncbi.nlm.nih.gov/articles/PMC4651833/
- NITRC: https://www.nitrc.org/account/register.php · http://fcon_1000.projects.nitrc.org/indi/req_access.html · https://www.nitrc.org/xnat/index.php
- PING: https://www.nitrc.org/projects/ping · https://pmc.ncbi.nlm.nih.gov/articles/PMC4628902/ · https://nda.nih.gov/nda/access-data-info
- ABIDE I: http://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html · http://preprocessed-connectomes-project.org/abide/download.html · https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Phenotypic_V1_0b_preprocessed1.csv · https://registry.opendata.aws/fcp-indi/
- ABIDE II: http://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html · https://fcon_1000.projects.nitrc.org/indi/abide/ABIDEII_Data_Legend.pdf · https://fcp-indi.s3.amazonaws.com/?list-type=2&prefix=data/Projects/ABIDE2/Outputs/fmriprep/fmriprep/&delimiter=/
- LOOKit / Children Helping Science: https://childrenhelpingscience.com/termsofuse · https://lookit.mit.edu/faq
- OpenNeuro mirrors: https://registry.opendata.aws/openneuro/ · https://lens.elifesciences.org/71774
- HCP-Development: https://www.humanconnectome.org/study/hcp-lifespan-development/data-releases · https://www.humanconnectome.org/storage/app/media/documentation/LS2.0/LS_Release_2.0_Access_Instructions_June2022.pdf · https://nda.nih.gov/nda/access-data-info

**Claim label repeated:** non-OpenNeuro audit dead end; no cohort can run the frozen 0.6802 transfer test; no imaging pull, no IQ fit; record 0.6802 and bar 0.68 unchanged.
