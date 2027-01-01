"""Shared definitions and extraction helpers for Experiment 12.

Experiment 12 asks whether resting-state FC adds information on top of the
all-7-task Schaefer-200 concatenated task stack from Experiment 10.

Data sources
------------
- Task activation: HCP-YA level-2 MSMAll cope maps for the seven task families,
  reduced to Schaefer-200 cortical parcels exactly as in Experiment 10.
- Task motion: mean relative RMS of the LR and RL task runs.
- Rest FC: HCP-YA resting-state connectomes, Schaefer-200 cortical parcels,
  four runs averaged in Fisher-z (same edge treatment as Experiment 11:
  clip +/-0.9999, Fisher-z, mean over runs, upper triangle).  The source is the
  public LLNL/UCSD Derived Products from HCP-YA fMRI release (Schaefer 200
  connectomes, non-GSR), because re-downloading 1.6 TB of raw dtseries is not
  practical here.  Preprocessing of that release adds a 0.009-0.08 Hz bandpass
  filter; this is recorded as a limitation in the experiment metadata.
- Structural MRI: Schaefer-200 cortical thickness, midthickness surface area,
  T1w/T2w myelin and 17 FreeSurfer aseg subcortical volumes (Exp 8 recipe
  mapped from Glasser-360 to Schaefer-200 parcels).

Only small per-subject vectors/matrices stay in ~/hcp_cache/exp12 (outside git).
No credentials or subject rows are written to the repository.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.sparse as sp
from nibabel.nifti2 import Nifti2Header

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in ["exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp8_common import (  # noqa: E402
    BUCKET,
    N_CORT,
    _gifti_mesh,
    _gifti_roi,
    dscalar_values,
    parse_aseg_subcortical,
    struct_key,
)
from exp9_common import N_SCHAEFER, SCHAFER_URL, cope_raw  # noqa: E402
from exp10_common import TASKS, task_cope_key, task_motion_keys  # noqa: E402

CACHE = os.path.expanduser("~/hcp_cache/exp12")
EXP10_CACHE = os.path.expanduser("~/hcp_cache/exp10")
REST_SOURCE_ARCHIVE = "/tmp/ucsd/connectomes200.tbz2"
REST_ARCHIVE_URL = "https://library.ucsd.edu/dc/object/bb59818382/_2_1.tbz2/download"
N_TASKS = len(TASKS)
TRI_I, TRI_J = np.triu_indices(N_SCHAEFER, k=1)
N_REST_EDGES = len(TRI_I)
STRUCT_BLOCKS = [
    ("thickness", 0, 200),
    ("area", 200, 400),
    ("myelin", 400, 600),
    ("subcortical", 600, 617),
]
N_STRUCT = 617


def ensure_cache() -> None:
    for sub in ["logs", "per_subject_task", "per_subject_struct", "rest_netmats"]:
        os.makedirs(os.path.join(CACHE, sub), exist_ok=True)


def make_s3(max_pool: int = 8):
    import boto3
    from botocore.config import Config

    txt = open(os.path.expanduser("~/hcp-s3.txt")).read()
    import re

    ak = re.search(r"Access Key:\s*(\S+)", txt).group(1)
    sk = re.search(r"Secret Access Key:\s*(\S+)", txt).group(1)
    return boto3.client(
        "s3",
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        region_name="us-east-1",
        config=Config(max_pool_connections=max_pool, retries={"max_attempts": 5}),
    )


def load_rest_meta():
    """1,079 sorted HCP-YA subjects with cached Experiment 11 rest matrices.

    Age follows the Experiment 7/8 public behavioral-band midpoint rule
    (22-25 -> 23.5, 26-30 -> 28.0, 31-35 -> 33.0, 36+ -> 38.0).  The copied
    pheno_all.csv stores 37.0 for the 36+ band, so ages are recomputed from
    the public Age strings here to match the Experiment 10 reference exactly.
    """
    import csv
    import re

    m = np.load(os.path.join(EXP10_CACHE, "meta.npz"), allow_pickle=True)
    subjects = np.asarray([str(s) for s in m["subject"]], dtype=str)
    age = np.asarray(m["age"], dtype=np.float64).copy()
    age_by_sub = {}
    with open(os.path.join(EXP10_CACHE, "pheno_all.csv"), newline="") as f:
        for row in csv.DictReader(f):
            v = str(row.get("Age", ""))
            mm = re.search(r"(\d+)\D+(\d+)", v)
            if mm:
                age_by_sub[str(row["Subject"])] = (float(mm.group(1)) + float(mm.group(2))) / 2.0
            else:
                mm = re.search(r"(\d+)\s*\+", v)
                age_by_sub[str(row["Subject"])] = (
                    float(mm.group(1)) + 2.0 if mm else np.nan
                )
    age = np.asarray([age_by_sub.get(s, a) for s, a in zip(subjects, age)], dtype=np.float64)
    return {
        "subject": subjects,
        "y_total": np.asarray(m["y_total"], dtype=np.float64),
        "age": age,
        "sex": np.asarray(m["sex"], dtype=np.float64),
        "motion_rest": np.asarray(m["motion_rest"], dtype=np.float64),
        "icv": np.asarray(m["icv"], dtype=np.float64),
        "n_runs": np.asarray(m["n_runs"], dtype=np.int32),
    }


def load_family_batches() -> dict[str, str]:
    raw = json.load(open(os.path.join(EXP10_CACHE, "family_batches.json")))
    out = {}
    for batch, subs in raw.items():
        for s in subs:
            out[str(s)] = str(batch)
    return out


def schaefer200_labels_and_matrix():
    """Return (P_schaefer [200 x 59412], labels [59412]) cached in exp12."""
    ensure_cache()
    cache = os.path.join(CACHE, "P_schaefer200.npz")
    meta_path = os.path.join(CACHE, "schaefer200_meta.json")
    if os.path.exists(cache) and os.path.exists(meta_path):
        P = sp.load_npz(cache)
        meta = json.load(open(meta_path))
        labels = np.asarray(meta["labels"], dtype=np.int16)
        return P, labels

    import urllib.request
    from scipy.spatial import cKDTree

    raw_dlabel = urllib.request.urlopen(SCHAFER_URL, timeout=120).read()
    with tempfile.NamedTemporaryFile(suffix=".dlabel.nii", delete=False) as f:
        f.write(raw_dlabel)
        p = f.name
    try:
        with open(p, "rb") as fh:
            hdr = Nifti2Header.from_fileobj(fh, check=False)
        with open(p, "rb") as fh:
            fh.seek(int(hdr["vox_offset"]))
            arr = np.fromfile(fh, dtype=hdr.get_data_dtype()).astype(np.int32)
    finally:
        os.unlink(p)
    if arr.size != 2 * 32492:
        raise RuntimeError(f"unexpected Schaefer dlabel length {arr.size}")
    labL, labR = arr[:32492], arr[32492:]

    # To match Experiment 10 exactly, the label-0 cortical vertices must be
    # filled with the same public reference subject used by Experiment 9.
    # That cache is not available here, so pass the reference subject via
    # environment variable when building the atlas cache; its ID is not stored
    # in the repository.  Normal runs load the cached P_schaefer200.npz.
    ref_subject = os.environ.get("EXP12_SCHAFER_REF_SUBJECT", "").strip()
    if not ref_subject:
        raise SystemExit(
            "Set EXP12_SCHAFER_REF_SUBJECT to the public HCP reference subject used for "
            "the Experiment 9 Schaefer-200 label-0 fill, or provide the cached "
            f"{cache} file."
        )
    c = make_s3(max_pool=8)
    out_lab = []
    for hemi, lab in [("L", labL), ("R", labR)]:
        roi = _gifti_roi(c.get_object(Bucket=BUCKET, Key=struct_key(ref_subject, f"roi_{hemi}"))["Body"].read())
        coords, _ = _gifti_mesh(c.get_object(Bucket=BUCKET, Key=struct_key(ref_subject, f"mid_{hemi}"))["Body"].read())
        if roi.size != 32492 or coords.shape[0] != 32492:
            raise RuntimeError(f"unexpected {hemi} surface size")
        xyz = coords[roi]
        l = lab[roi].astype(np.int32)
        nz = l > 0
        if not nz.any():
            raise RuntimeError(f"no parcels on {hemi}")
        if (~nz).any():
            tree = cKDTree(xyz[nz])
            _, nn = tree.query(xyz[~nz])
            l[~nz] = l[nz][nn]
        out_lab.append(l)
    labels = np.concatenate(out_lab).astype(np.int16)
    if labels.size != N_CORT:
        raise RuntimeError(f"Schaefer cortical label length {labels.size}")
    u = np.unique(labels)
    if not np.array_equal(u, np.arange(1, N_SCHAEFER + 1)):
        raise RuntimeError(f"unexpected Schaefer labels: {u[:5]}..{u[-5:]}")
    cols = np.arange(N_CORT)
    counts = np.bincount(labels, minlength=N_SCHAEFER + 1)[1:].astype(float)
    rows = (labels - 1).astype(np.int32)
    P = sp.csr_matrix((1.0 / counts[rows], (rows, cols)), shape=(N_SCHAEFER, N_CORT))
    sp.save_npz(cache, P)
    with open(meta_path, "w") as f:
        json.dump(
            {
                "labels": labels.tolist(),
                "parcel_counts": counts.tolist(),
                "atlas": "Schaefer2018_200Parcels_7Networks_order.dlabel.nii (CBIG fslr32k); label-0 cortex vertices filled by same-hemisphere nearest labelled vertex using the same public HCP reference subject as Experiment 9 (ID not stored)",
                "n_features": N_SCHAEFER,
            },
            f,
        )
    return P, labels


def task_path(subj: str) -> str:
    return os.path.join(CACHE, "per_subject_task", f"{subj}.npz")


def struct_path(subj: str) -> str:
    return os.path.join(CACHE, "per_subject_struct", f"{subj}.npz")


def rest_path(subj: str) -> str:
    return os.path.join(CACHE, "rest_netmats", f"{subj}.npz")


def parse_task_subject(subj: str, P_sch, s3) -> dict:
    out = task_path(subj)
    if os.path.exists(out):
        return {"subject": subj, "skipped": True}
    X = np.zeros((N_TASKS, N_SCHAEFER), dtype=np.float32)
    ok = np.zeros(N_TASKS, dtype=bool)
    motion = np.full(N_TASKS, np.nan, dtype=np.float32)
    for ti, task in enumerate(TASKS):
        try:
            vals = cope_raw(s3, task_cope_key(subj, task))
            p = (P_sch @ vals[:N_CORT]).astype(np.float32)
            if not np.isfinite(p).all():
                raise RuntimeError("non-finite parcel values")
            raw_runs = [
                s3.get_object(Bucket=BUCKET, Key=k)["Body"].read().decode().strip()
                for k in task_motion_keys(subj, task)
            ]
            m = float(np.mean([float(x) for x in raw_runs]))
            if not np.isfinite(m):
                raise RuntimeError("non-finite motion")
            X[ti] = p
            motion[ti] = m
            ok[ti] = True
        except Exception:
            ok[ti] = False
    d = {"X": X, "ok": ok, "motion": motion}
    tmp = out + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, out)
    return {"subject": subj, "skipped": False, "n_ok": int(ok.sum())}


def surface_area_schaefer(
    mid_L_raw: bytes,
    mid_R_raw: bytes,
    roi_L_raw: bytes,
    roi_R_raw: bytes,
    labels: np.ndarray,
) -> np.ndarray:
    coords_L, faces_L = _gifti_mesh(mid_L_raw)
    coords_R, faces_R = _gifti_mesh(mid_R_raw)
    roi_L = _gifti_roi(roi_L_raw)
    roi_R = _gifti_roi(roi_R_raw)
    nL, nR = int(roi_L.sum()), int(roi_R.sum())
    if nL + nR != N_CORT:
        raise RuntimeError(f"atlasroi vertex counts {nL}+{nR} != {N_CORT}")
    out = np.zeros(N_SCHAEFER, dtype=np.float64)
    for coords, faces, roi, l in [
        (coords_L, faces_L, roi_L, labels[:nL]),
        (coords_R, faces_R, roi_R, labels[nL:]),
    ]:
        v0 = coords[faces[:, 0]]
        v1 = coords[faces[:, 1]]
        v2 = coords[faces[:, 2]]
        fareas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        varea = np.zeros(len(coords), dtype=np.float64)
        for j in range(3):
            np.add.at(varea, faces[:, j], fareas / 3.0)
        out += np.bincount(l.astype(np.int32) - 1, weights=varea[roi], minlength=N_SCHAEFER)
    if not np.isfinite(out).all() or (out <= 0).any():
        raise RuntimeError("invalid parcel surface areas")
    return out.astype(np.float32)


def parse_struct_subject(subj: str, P_sch, labels: np.ndarray, s3) -> dict:
    out = struct_path(subj)
    if os.path.exists(out):
        return {"subject": subj, "skipped": True}
    raw = lambda kind: s3.get_object(Bucket=BUCKET, Key=struct_key(subj, kind))["Body"].read()
    thick = np.asarray(P_sch @ dscalar_values(raw("thickness")), dtype=np.float32)
    myelin = np.asarray(P_sch @ dscalar_values(raw("myelin")), dtype=np.float32)
    area = surface_area_schaefer(
        raw("mid_L"), raw("mid_R"), raw("roi_L"), raw("roi_R"), labels
    )
    subcort = parse_aseg_subcortical(raw("aseg"))
    vec = np.concatenate([thick, area, myelin, subcort]).astype(np.float32)
    if vec.size != N_STRUCT or not np.isfinite(vec).all():
        raise RuntimeError(f"invalid structural vector {vec.shape}")
    tmp = out + ".tmp.npz"
    np.savez(tmp, struct=vec)
    os.replace(tmp, out)
    return {"subject": subj, "skipped": False}
