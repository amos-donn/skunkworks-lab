"""Shared helpers for Experiment 9.

New data:
  - SOCIAL task TOM-RANDOM contrast (contrast 6, cope6) at Glasser-360 parcels
  - WM task activation at Schaefer-200 parcels (CBIG fslr32k 7-network atlas)
  - Public family-disjoint batch split from MedARC Brainmarks (MIT license),
    derived from HCP restricted Pedigree_ID; used as family-grouped folds.

Only small per-subject vectors and aggregate results are kept outside git.
No credentials or subject IDs are stored in the repository.
"""
from __future__ import annotations

import io
import json
import os
import sys
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.sparse as sp
from nibabel.nifti2 import Nifti2Header

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "exp7_task"))
sys.path.insert(0, str(_HERE.parent / "exp8_hcp"))

from exp8_common import (  # noqa: E402
    BUCKET,
    N_CORT,
    N_PARCELS,
    N_VERTS,
    PREFIX,
    _gifti_mesh,
    _gifti_roi,
    _full_parcel_matrix,
    make_client,
    motion_key,
    parcel_matrix,
    parse_nifti_header,
    struct_key,
    wm_cope_key,
)

EXP8_DIR = os.path.expanduser("~/hcp_cache/exp8")
EXP9_DIR = os.path.expanduser("~/hcp_cache/exp9")
N_SCHAEFER = 200

FAMILY_SPLITS_URL = (
    "https://raw.githubusercontent.com/MedARC-AI/Brainmarks/"
    "02c2fbdfbd699afa90a48c3335b0e2a90f0d098d/datasets/HCP-YA/metadata/"
    "hcpya_subject_batch_splits.json"
)
FAMILY_SPLITS_COMMIT = "02c2fbdfbd699afa90a48c3335b0e2a90f0d098d"
SCHAFER_URL = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
    "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
    "Parcellations/HCP/fslr32k/cifti/"
    "Schaefer2018_200Parcels_7Networks_order.dlabel.nii"
)


def social_cope_key(subj: str) -> str:
    """SOCIAL TOM-RANDOM (contrast 6) level-2 MSMAll cope."""
    return (
        f"{PREFIX}/{subj}/MNINonLinear/Results/tfMRI_SOCIAL/"
        "tfMRI_SOCIAL_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/"
        "cope6.feat/cope1.dtseries.nii"
    )


def social_motion_keys(subj: str) -> list[str]:
    return [
        motion_key(subj, "tfMRI_SOCIAL_LR"),
        motion_key(subj, "tfMRI_SOCIAL_RL"),
    ]


def cope_raw(client, key: str) -> np.ndarray:
    """Download a small level-2 cope dtseries (~1 MB) and return scalar map values."""
    raw = client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    vox_offset, _ = parse_nifti_header(raw[:1024])
    if len(raw) < vox_offset + N_VERTS * 4:
        raise RuntimeError(f"short cope payload for {key}")
    vals = np.frombuffer(raw, dtype="<f4", offset=vox_offset, count=N_VERTS).astype(np.float32)
    if not np.isfinite(vals).all():
        raise RuntimeError(f"non-finite cope values for {key}")
    return vals


def schaefer200_average(raw_dlabel: bytes):
    """Return (P_schaefer [200 x 59412], labels [59412]) from a CBIG dlabel.

    The dlabel contains 32,492 vertices per hemisphere (left then right,
    including medial wall). HCP grayordinate cortical order keeps only the
    atlasroi vertices in original vertex order, left then right. The few
    cortical vertices with label 0 inside atlasroi are assigned the label of
    the nearest labelled vertex on the same hemisphere using midthickness
    coordinates of one reference subject.
    """
    import tempfile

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

    # Reference subject midthickness surfaces + atlasroi masks (small files).
    c = make_client(max_pool=16)
    cache = os.path.join(EXP9_DIR, "P_schaefer200.npz")
    meta_path = os.path.join(EXP9_DIR, "schaefer200_meta.json")
    if os.path.exists(cache) and os.path.exists(meta_path):
        P = sp.load_npz(cache)
        meta = json.load(open(meta_path))
        labels = np.asarray(meta["labels"], dtype=np.int16)
        return P, labels

    from scipy.spatial import cKDTree

    # Use a public reference subject from the cached Exp 8 cohort (ID not stored in repo).
    ref_subject = str(json.load(open(os.path.join(EXP8_DIR, "cohort.json")))["subjects"][0]["subject"])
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
    # Average matrix over labelled vertices; every parcel has vertices.
    cols = np.arange(N_CORT)
    counts = np.bincount(labels, minlength=N_SCHAEFER + 1)[1:].astype(float)
    rows = (labels - 1).astype(np.int32)
    P = sp.csr_matrix((1.0 / counts[rows], (rows, cols)), shape=(N_SCHAEFER, N_CORT))
    os.makedirs(EXP9_DIR, exist_ok=True)
    sp.save_npz(cache, P)
    meta = {
        "labels": labels.tolist(),
        "parcel_counts": counts.tolist(),
        "atlas": "Schaefer2018_200Parcels_7Networks_order.dlabel.nii (CBIG fslr32k)",
        "n_features": N_SCHAEFER,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    return P, labels


def load_family_batches(exp9_dir: str = EXP9_DIR) -> dict[str, str]:
    """Return subject -> family-disjoint batch label (20 batches)."""
    p = os.path.join(exp9_dir, "family_batches.json")
    raw = json.load(open(p))
    out = {}
    for batch, subs in raw.items():
        for s in subs:
            out[str(s)] = str(batch)
    return out


def make_family_folds(subjects: np.ndarray, batch_map: dict[str, str], seed: int, n_folds: int = 10):
    """Balanced random folds of family-disjoint batches (whole batches per fold)."""
    batches = {}
    for i, s in enumerate(subjects):
        b = batch_map.get(str(s), f"unknown-{s}")
        batches.setdefault(b, []).append(i)
    labels = sorted(batches)
    if len(labels) < n_folds:
        raise RuntimeError(f"only {len(labels)} family batches for {n_folds} folds")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(labels))
    folds = [[] for _ in range(n_folds)]
    sizes = [0] * n_folds
    # Greedy balancing of batch sizes across folds while keeping random order.
    for b in perm:
        j = int(np.argmin(sizes))
        folds[j].extend(batches[b])
        sizes[j] += len(batches[b])
    return [np.sort(np.asarray(f, dtype=int)) for f in folds]


def make_lobo_folds(subjects: np.ndarray, batch_map: dict[str, str]):
    """Leave-one-family-batch-out folds (one deterministic design)."""
    batches = {}
    for i, s in enumerate(subjects):
        b = batch_map.get(str(s), f"unknown-{s}")
        batches.setdefault(b, []).append(i)
    folds = [np.sort(np.asarray(batches[b], dtype=int)) for b in sorted(batches)]
    return folds


def family_batch_summary(subjects: np.ndarray, batch_map: dict[str, str]) -> dict:
    sizes = {}
    for s in subjects:
        b = batch_map.get(str(s), "missing")
        sizes[b] = sizes.get(b, 0) + 1
    vals = sorted(sizes.values())
    return {
        "n_batches": len(sizes),
        "batch_size_min": int(vals[0]),
        "batch_size_max": int(vals[-1]),
        "batch_size_median": float(np.median(vals)),
        "n_subjects_mapped": int(sum(vals)),
    }
