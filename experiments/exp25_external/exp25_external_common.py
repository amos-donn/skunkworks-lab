"""Shared definitions for Experiment 25: three external-cohort feasibility audit
and fixed-parcel external test on the feasible cohort.

All new files use the ``exp25_external_*`` prefix.

Cohorts audited over HTTP (OpenNeuro S3, CC0, no data use agreement):
  * ds007286 YaleNeuroConnect: 410 adults, 2 resting runs + 6 task runs,
    phenotype WAIS-IV subtests and WASI-II T-scores.  Raw BOLD 1,801.9 GB
    (rest alone 450.1 GB; rest + nBack 675.7 GB).  Derivatives are Shen-268 /
    Shen-368 connectivity matrices and mean ROI time courses, not Schaefer.
    Not feasible for the fixed Schaefer-200/1000 recipe in this environment.
  * ds005237 Transdiagnostic Connectome Project: 241 adults, 4 resting runs +
    3 task runs (2 Stroop, 1 Faces/Shapes), broad cognitive battery (Test My
    Brain Matrix Reasoning, Stroop accuracy, ...).  Raw BOLD 999.8 GB.
    Shared parcellated derivatives use a 434-region atlas, not Schaefer.
    Not feasible for the fixed Schaefer-200/1000 recipe in this environment.
  * ds004796 PEARL-Neuro: 79 second-phase healthy middle-aged adults, of whom
    69 have fMRI (2 resting runs dir-AP/PA, 2 Sternberg runs, 2 MSIT runs;
    176.4 GB BOLD) and Raven's Progressive Matrices (RPM) total score.
    Feasible; streamed run-by-run and processed with the compact exp22 pipeline.

Only aggregate results go to git.  Raw images and subject-level arrays stay in
~/hcp_cache/exp25_external and are not committed.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in ["exp22_external", "exp18_external", "exp13_contrasts", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

EXP25_DIR = os.path.expanduser("~/hcp_cache/exp25_external")
PARTS_DIR = os.path.join(EXP25_DIR, "parts")
TEMPLATE_DIR = os.path.join(EXP25_DIR, "templates")
RAW_TMP = os.path.join(EXP25_DIR, "raw_tmp")
for _d in [EXP25_DIR, PARTS_DIR, TEMPLATE_DIR, RAW_TMP]:
    os.makedirs(_d, exist_ok=True)

S3 = "https://s3.amazonaws.com/openneuro.org/"
DATASET = "ds004796"
DATASET_NAME = "PEARL-Neuro Database (Polish Electroencephalography, Alzheimer's Risk-genes, Lifestyle and Neuroimaging)"
DATASET_LICENSE = "CC0"
DATASET_DOI = "doi:10.18112/openneuro.ds004796.v1.1.0"
TARGET_NAME = "RPM"
TARGET_DESC = "Raven's Progressive Matrices (RPM, standard/classic version) total score; participants.tsv column RPM"
TARGET_UNITS = "raw RPM points"
N_SITES = 1
N_SCANNERS = 1
SCANNER = "3T Siemens Magnetom Prisma Fit, single site (PEARL-Neuro, Poland)"

SEED_CV = 20270125
SEED_BOOT = 20270126
N_BOOT = 1000
N_REPS = 20
N_FOLDS = 6
INNER = 4
ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])

# ds004796 runs: two phase-encoding directions per task/rest.
RUN_SPECS = [
    ("rest_AP", "rest", "AP"),
    ("rest_PA", "rest", "PA"),
    ("sternberg_AP", "sternberg", "AP"),
    ("sternberg_PA", "sternberg", "PA"),
    ("msit_AP", "msit", "AP"),
    ("msit_PA", "msit", "PA"),
]
# Event conditions used by the task GLM (stimulus events, exact event_type text).
MSIT_CONDS = ["S  4", "S  5"]          # FS condition vs 00 condition
MSIT_CONTRAST = ("S  4", "S  5")       # FS > 00
MSIT_CONTRAST_DESC = "MSIT FS > 00 (interference condition minus congruent condition)"
STERN_CONDS = ["S  3", "S  4", "S 11", "S 12"]  # low/high encoding, retention, probe
STERN_CONTRAST = ("S  4", "S  3")      # high > low demanding
STERN_CONTRAST_DESC = "Sternberg high-demand > low-demand encoding trials"
TASK_CONTRAST_NAMES = ["msit_fs_minus_00", "sternberg_high_minus_low"]
TASK_CONTRAST_DESCS = [MSIT_CONTRAST_DESC, STERN_CONTRAST_DESC]

TR = 0.8
REST_BAND = [0.01, 0.08]
N_PARCELS_SCH200 = 200
N_PARCELS_SCH1000 = 1000
N_EDGES = N_PARCELS_SCH200 * (N_PARCELS_SCH200 - 1) // 2

MNI_URL = (
    "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/"
    "tpl-MNI152NLin6Asym_res-02_T1w.nii.gz"
)
MNI_MASK_URL = (
    "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/"
    "tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz"
)
SCHAEFER_URL = {
    200: (
        "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
        "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
        "Parcellations/MNI/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
    ),
    1000: (
        "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
        "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
        "Parcellations/MNI/Schaefer2018_1000Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
    ),
}

COHORT_AUDIT = {
    "ds007286": {
        "name": "YaleNeuroConnect",
        "license": "CC0",
        "doi": "doi:10.18112/openneuro.ds007286.v1.0.8",
        "n_participants": 410,
        "task_score": "WAIS-IV subtest scaled scores (Symbol Search, Coding, Letter-Number Sequencing, Cancellation; population mean 10, SD 3; 4-subtest mean composite, n=403 complete) and WASI-II Vocabulary/Matrix Reasoning T-scores (mean 50, SD 10; n=410). No full-scale IQ column exists in the phenotype tables.",
        "n_usable_fixed_parcel": 403,
        "rest_coverage": "409/410 have 2 resting runs (819 bold files, 450.1 GB); 1 has 1 rest run.",
        "task_coverage": "6 tasks (card, eyes, gradCPT, movies, nBack, SST): 407/410 have all 8 runs; nBack 410/410.",
        "raw_size_needed_gb": {"rest_only": 442.4, "rest_plus_nback": 664.1, "all_8_runs": 1770.9},
        "derivatives": "Shen-268/Shen-368 connectivity matrices and mean ROI time courses (not Schaefer-200/1000).",
        "feasible_fixed_parcel": False,
        "feasibility_note": "Not feasible: fixed Schaefer-200/1000 parcels require raw BOLD; rest alone is 442 GB (819 runs) and rest + nBack is 664 GB (1,208 runs), about 3-4 h download at measured ~45 MB/s plus per-run registration and motion correction for 403 subjects.",
    },
    "ds005237": {
        "name": "Transdiagnostic Connectome Project",
        "license": "CC0",
        "doi": "doi:10.18112/openneuro.ds005237.v1.1.3",
        "n_participants": 241,
        "task_score": "Test My Brain (TMB) Matrix Reasoning total score (tmb_matrix_score; fluid intelligence, raw 4-34; two test versions v1 n=89 mean 25.4 and v3 n=118 mean 20.0); Stroop percent accuracy available for 216; broad battery also includes CRT, TMB word/RT/choice/gradCPT.",
        "n_usable_fixed_parcel": 196,
        "rest_coverage": "4 resting runs (AP/PA run-01/02): 230/241 have all 4, 6 have 3, 5 have 2.",
        "task_coverage": "3 task runs: 2 Stroop (AP/PA; 220/241 have both) and 1 Faces/Shapes (hammerAP; 219/241 have it); 207/241 have all 7 runs.",
        "raw_size_needed_gb": {"usable_196_rest_plus_task": 837.5, "all_241_rest_plus_task": 999.8},
        "derivatives": "Clean denoised GSR parcellated time series at a 434-region atlas (2.79 GB, 241 subjects, 1,630 runs), not Schaefer-200/1000.",
        "feasible_fixed_parcel": False,
        "feasibility_note": "Not feasible: fixed Schaefer-200/1000 parcels require raw BOLD; 999.8 GB total (837.5 GB for 196 usable subjects), about 5.5-6 h download at measured ~45 MB/s plus extraction for 1,349 runs. The 2.79 GB parcellated derivatives use a 434-region atlas, so they cannot supply Schaefer-200/1000 scores.",
    },
    "ds004796": {
        "name": "PEARL-Neuro Database",
        "license": "CC0",
        "doi": DATASET_DOI,
        "n_participants": 192,
        "n_second_phase": 79,
        "n_with_fmri": 69,
        "task_score": TARGET_DESC,
        "n_usable_fixed_parcel": 69,
        "rest_coverage": "2 resting runs per subject (dir-AP and dir-PA): 69/69 have both (138 runs, 70.2 GB).",
        "task_coverage": "Sternberg (2 runs dir-AP/PA, 69/69, 64.8 GB) and MSIT (2 runs dir-AP/PA, 69/69, 41.4 GB); events for every task run.",
        "raw_size_needed_gb": {"rest": 70.2, "sternberg": 64.8, "msit": 41.4, "all_6_runs": 176.4},
        "derivatives": "None (raw NIfTI only).",
        "feasible_fixed_parcel": True,
        "feasibility_note": "Feasible: 69 subjects x 6 runs = 176.4 GB streamed one run at a time (~1 h at ~50 MB/s) and processed with the compact registration + motion + parcel pipeline (~4-6 min/subject on 4 workers, ~1.5-2 h total).",
    },
}


def fetch(url: str, timeout: int = 120, retries: int = 3) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/exp25"})
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0 + k)
    raise last  # type: ignore[misc]


def head_ok(url: str) -> tuple[bool, int]:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "skunkworks-lab/exp25"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            return True, int(resp.headers.get("Content-Length", "0"))
    except Exception:  # noqa: BLE001
        return False, 0


def download_file(url: str, dest: str, expected_size: int | None = None) -> None:
    if os.path.exists(dest) and (expected_size is None or os.path.getsize(dest) == expected_size):
        return
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/exp25"})
    with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    if expected_size is not None and os.path.getsize(tmp) != expected_size:
        raise RuntimeError(f"size mismatch for {url}: got {os.path.getsize(tmp)} expected {expected_size}")
    os.replace(tmp, dest)


def ensure_templates() -> dict:
    paths = {
        "mni_t1": os.path.join(TEMPLATE_DIR, "mni152nlin6asym_res02_T1w.nii.gz"),
        "mni_mask": os.path.join(TEMPLATE_DIR, "mni152nlin6asym_res02_brain_mask.nii.gz"),
        "schaefer200": os.path.join(TEMPLATE_DIR, "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"),
        "schaefer1000": os.path.join(TEMPLATE_DIR, "Schaefer2018_1000Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"),
    }
    urls = {
        "mni_t1": MNI_URL,
        "mni_mask": MNI_MASK_URL,
        "schaefer200": SCHAEFER_URL[200],
        "schaefer1000": SCHAEFER_URL[1000],
    }
    for k, p in paths.items():
        if not os.path.exists(p):
            download_file(urls[k], p)
    return paths


def load_participants() -> list[dict]:
    p = os.path.join(EXP25_DIR, "participants.tsv")
    if not os.path.exists(p):
        download_file(S3 + DATASET + "/participants.tsv", p)
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _isnum(v: str) -> bool:
    try:
        x = float(v)
        return bool(np.isfinite(x))
    except Exception:  # noqa: BLE001
        return False


def run_key(sub: str, task: str, direction: str) -> str:
    return f"{DATASET}/{sub}/func/{sub}_task-{task}_dir-{direction}_bold.nii.gz"


def run_url(sub: str, task: str, direction: str) -> str:
    return S3 + run_key(sub, task, direction)


def events_url(sub: str, task: str, direction: str) -> str:
    return S3 + f"{DATASET}/{sub}/func/{sub}_task-{task}_dir-{direction}_events.tsv"


def select_usable_cohort() -> tuple[list[dict], dict]:
    """Second-phase participants with all six fMRI runs and nonmissing RPM/age/sex.

    File existence and size are verified over HTTP HEAD before selection; no
    subject IDs enter any committed file.
    """
    rows = load_participants()
    audit = {
        "n_participants_tsv": len(rows),
        "n_second_phase_1": sum(str(r.get("second_phase", "")).strip() == "1" for r in rows),
        "n_rpm_nonmissing": sum(_isnum(r.get("RPM", "")) for r in rows),
        "n_age_nonmissing": sum(_isnum(r.get("age", "")) for r in rows),
        "n_sex_nonmissing": sum(str(r.get("sex", "")).strip() in ("0", "1") for r in rows),
    }
    usable = []
    n_missing_runs = 0
    n_missing_putative = 0
    for r in rows:
        if str(r.get("second_phase", "")).strip() != "1":
            continue
        if not (_isnum(r.get("RPM", "")) and _isnum(r.get("age", "")) and str(r.get("sex", "")).strip() in ("0", "1")):
            n_missing_putative += 1
            continue
        sub = r["participant_id"]
        rec = {
            "subject": sub,
            "y": float(r["RPM"]),
            "age": float(r["age"]),
            "sex": float(r["sex"]),
            "runs": {},
        }
        ok = True
        for rname, task, direction in RUN_SPECS:
            key = run_key(sub, task, direction)
            ok_b, size = head_ok(S3 + key)
            if not ok_b:
                ok = False
                break
            rec["runs"][rname] = {"key": key, "size": int(size), "task": task, "dir": direction}
            if task != "rest":
                ev_key = f"{DATASET}/{sub}/func/{sub}_task-{task}_dir-{direction}_events.tsv"
                ok_e, ev_size = head_ok(S3 + ev_key)
                if not ok_e:
                    ok = False
                    break
                rec["runs"][rname]["events_key"] = ev_key
                rec["runs"][rname]["events_size"] = int(ev_size)
        if not ok:
            n_missing_runs += 1
            continue
        usable.append(rec)
    audit["n_second_phase_missing_target_or_demo"] = int(n_missing_putative)
    audit["n_second_phase_missing_any_run"] = int(n_missing_runs)
    audit["n_usable"] = len(usable)
    audit["raw_size_needed_gb"] = round(sum(v["size"] for rec in usable for v in rec["runs"].values()) / 1e9, 2)
    audit["n_runs"] = int(sum(len(rec["runs"]) for rec in usable))
    return usable, audit


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
