"""Shared definitions for Experiment 22: external task + rest + IQ cohort.

All new files use the ``exp22_external_*`` prefix.

Dataset audit result: OpenNeuro ds000030 is the UCLA Consortium for
Neuropsychiatric Phenomics LA5c Study (not Enhanced NKI Rockland).  It has
268 resting runs and 268 SCAP working-memory runs, but no full-scale IQ field
in its phenotype tables (WAIS raw subtest columns only).  Enhanced NKI
Rockland full phenotype needs a data use agreement; HCP-Development and
HCP-Aging need NDA data use agreements.  The openly downloadable cohort used
here is OpenNeuro ds004469 (Temporal Lobe Epilepsy - UNAM; CC0): 74
participants, 42 with resting run, Sternberg working-memory run, and WAIS-IV
Global IQ.  Raw BOLD only, one site/scanner (3T Philips Achieva, UNAM).

Only aggregate results go to git.  Raw images and subject-level arrays stay in
~/hcp_cache/exp22_external.
"""
from __future__ import annotations

import csv
import hashlib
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
for _sub in [
    "exp18_external", "exp13_contrasts", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

EXP22_DIR = os.path.expanduser("~/hcp_cache/exp22_external")
PYLIBS = os.path.join(EXP22_DIR, "pylibs")
if PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)
PARTS_DIR = os.path.join(EXP22_DIR, "parts")
TEMPLATE_DIR = os.path.join(EXP22_DIR, "templates")
for _d in [EXP22_DIR, PARTS_DIR, TEMPLATE_DIR]:
    os.makedirs(_d, exist_ok=True)

S3 = "https://s3.amazonaws.com/openneuro.org/"
DATASET = "ds004469"
DATASET_NAME = "Temporal Lobe Epilepsy - UNAM"
DATASET_LICENSE = "CC0"
DATASET_DOI = "doi:10.18112/openneuro.ds004469.v1.2.0"
TARGET_NAME = "IQ"
TARGET_DESC = "WAIS-IV Global IQ (global IQ; participants.tsv column IQ)"
SCANNER = "3T Philips Achieva TX, UNAM Juriquilla (single site/scanner)"
N_SITES = 1
N_SCANNERS = 1

SEED_EXP22 = 20270105
SEED_BOOT = 20270106
N_BOOT = 1000
N_REPS = 20
N_FOLDS = 6
INNER = 4
ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
TASKS_EXTERNAL = ["sternberg"]
TASK_CONTRAST_NAME = "Retention > implicit baseline"
TASK_CONTRAST_NOTE = (
    "Sternberg working-memory run with Coding (4 s), Retention (10 s) and "
    "Test (4 s) events.  The task score uses the retention-phase beta "
    "(Retention > implicit baseline, canonical double-gamma HRF), matching "
    "the UNAM paper's working-memory retention analysis.  Events files do "
    "not label digit load, so a load contrast cannot be built."
)
REST_BAND = [0.01, 0.08]
TR = 2.0
N_PARCELS_SCH200 = 200
N_PARCELS_SCH1000 = 1000
N_EDGES_SCH200 = N_PARCELS_SCH200 * (N_PARCELS_SCH200 - 1) // 2
N_EDGES = N_EDGES_SCH200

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
        "Parcellations/MNI/"
        "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
    ),
    1000: (
        "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
        "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
        "Parcellations/MNI/"
        "Schaefer2018_1000Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
    ),
}

NO_DUA_SOURCES_CHECKED = {
    "ds000030": {
        "true_name": "UCLA Consortium for Neuropsychiatric Phenomics LA5c Study",
        "is_enhanced_nki_rockland": False,
        "rest_available": 268,
        "scap_workmem_available": 268,
        "fsiq_available": False,
        "fsiq_note": (
            "phenotype/wais.tsv has 57 columns of WAIS raw subtest/timing "
            "fields; no FSIQ, IQ or full-scale column exists in any of the "
            "52 phenotype TSV headers.  No derivatives in the S3 bucket."
        ),
    },
    "nki_rockland": {
        "enhanced_open_dua_required": True,
        "open_lite_release_has_cognitive_iq": False,
        "open_ds001021": (
            "metadata listing indicates a tiny release; full Rockland "
            "phenotype requires a data use agreement, so it was not streamed."
        ),
    },
    "hcp_development_aging": {
        "open_downloadable_without_agreement": False,
        "note": "Both require an NDA data use agreement; stop rule applied.",
    },
}


def fetch(url: str, timeout: int = 120, retries: int = 3) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/exp22"})
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0 + k)
    raise last  # type: ignore[misc]


def head_ok(url: str) -> tuple[bool, int]:
    try:
        req = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "skunkworks-lab/exp22"}
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            return True, int(resp.headers.get("Content-Length", "0"))
    except Exception:  # noqa: BLE001
        return False, 0


def download_file(url: str, dest: str, expected_size: int | None = None) -> None:
    if os.path.exists(dest) and (expected_size is None or os.path.getsize(dest) == expected_size):
        return
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/exp22"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    if expected_size is not None and os.path.getsize(tmp) != expected_size:
        raise RuntimeError(f"size mismatch for {url}: got {os.path.getsize(tmp)} expected {expected_size}")
    os.replace(tmp, dest)


def list_prefix(prefix: str, max_keys: int = 1000) -> list[tuple[str, int]]:
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    out: list[tuple[str, int]] = []
    token = None
    while True:
        url = (
            "https://s3.amazonaws.com/openneuro.org?list-type=2&prefix="
            + urllib.parse.quote(prefix, safe="/")
            + f"&max-keys={max_keys}"
        )
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        root = ET.fromstring(fetch(url, timeout=60))
        for c in root.findall("s3:Contents", ns):
            out.append((c.find("s3:Key", ns).text, int(c.find("s3:Size", ns).text)))
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is None or trunc.text == "false":
            break
        token = root.find("s3:NextContinuationToken", ns).text
    return out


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
    p = os.path.join(EXP22_DIR, "participants.tsv")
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


def select_usable_cohort() -> tuple[list[dict], dict]:
    """Select author-flagged usable rest + sternberg + IQ subjects.

    Flags rs_analysis_fc_conition == 1 and task_fmri_vw == 1 are the
    dataset's own inclusion flags for the resting and task working-memory
    analyses.  File existence is checked over HTTP before selection.
    """
    rows = load_participants()
    audit = {
        "n_participants_tsv": len(rows),
        "n_iq_nonmissing": sum(_isnum(r.get("IQ", "")) for r in rows),
        "n_rest_flag_1": sum(str(r.get("rs_analysis_fc_conition", "")).strip() == "1" for r in rows),
        "n_task_flag_1": sum(str(r.get("task_fmri_vw", "")).strip() == "1" for r in rows),
        "n_iq_rest_flag": sum(_isnum(r.get("IQ", "")) and str(r.get("rs_analysis_fc_conition", "")).strip() == "1" for r in rows),
        "n_iq_task_flag": sum(_isnum(r.get("IQ", "")) and str(r.get("task_fmri_vw", "")).strip() == "1" for r in rows),
        "n_flagged_all3": 0,
        "n_missing_http_files": 0,
    }
    flagged = [
        r for r in rows
        if _isnum(r.get("IQ", ""))
        and _isnum(r.get("age", ""))
        and str(r.get("gender", "")).strip() in ("F", "M")
        and str(r.get("rs_analysis_fc_conition", "")).strip() == "1"
        and str(r.get("task_fmri_vw", "")).strip() == "1"
    ]
    audit["n_flagged_all3"] = len(flagged)
    usable = []
    total_bytes = 0
    for r in flagged:
        sub = str(r["participant_id"]).strip()
        base = f"{DATASET}/{sub}/func/{sub}_"
        keys = {
            "rest_bold": base + "task-resting_bold.nii.gz",
            "rest_json": base + "task-resting_bold.json",
            "task_bold": base + "task-sternberg_bold.nii.gz",
            "task_json": base + "task-sternberg_bold.json",
            "events": base + "task-sternberg_events.tsv",
        }
        sizes = {}
        ok_all = True
        for k, key in keys.items():
            ok, size = head_ok(S3 + key)
            if not ok:
                ok_all = False
                break
            sizes[k] = size
        if not ok_all:
            audit["n_missing_http_files"] += 1
            continue
        total_bytes += sizes["rest_bold"] + sizes["task_bold"] + sizes["rest_json"] + sizes["task_json"] + sizes["events"]
        usable.append({
            "subject": sub,
            "age": float(r["age"]),
            "sex": 1.0 if str(r["gender"]).strip() == "M" else 0.0,
            "sex_text": str(r["gender"]).strip(),
            "y": float(r["IQ"]),
            "group": str(r.get("Group", "")).strip(),
            "tle_side": str(r.get("TLEside", "")).strip(),
            "keys": keys,
            "sizes": sizes,
        })
    audit["n_usable_http_verified"] = len(usable)
    audit["download_bytes_needed_rest_task_pheno"] = int(total_bytes + os.path.getsize(os.path.join(EXP22_DIR, "participants.tsv")))
    audit["download_gb_needed_rest_task_pheno"] = round(audit["download_bytes_needed_rest_task_pheno"] / 1e9, 3)
    return usable, audit


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def save_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    os.replace(tmp, path)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
