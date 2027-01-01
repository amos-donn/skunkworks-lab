"""Shared helpers for Experiment 8: full-cohort scaling, structural MRI and task stacking.

Reuses the Experiment 7 S3/streaming/model helpers and adds:
  - Glasser-360 cortical structural features: thickness, surface area, myelin (T1w/T2w)
  - FreeSurfer aseg subcortical volumes (17 bilateral/brainstem structures)
  - Relational task activation contrast REL-MATCH (cope4) at Glasser-360 parcels

Only small per-subject vectors are kept outside the repository. No credentials
are stored here; S3 keys are read from ~/hcp-s3.txt (or HCP_S3_KEY_FILE).
"""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.gifti import GiftiImage

# Reuse the tested Experiment 7 core.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "exp7_task"))

from exp7_common import (  # noqa: E402
    ALPHAS,
    BUCKET,
    N_INNER,
    N_PARCELS,
    N_VERTS,
    PREFIX,
    REGION,
    REST_RUNS,
    SEED,
    TASK_RUNS,
    cope_parcels,
    fetch_motion,
    load_behavioral,
    load_mmp,
    make_client,
    make_subject_folds,
    metrics_from_oof,
    motion_key,
    parcel_matrix,
    parse_nifti_header,
    pearson,
    rest_key,
    stat_block,
    stream_parcel_timeseries,
    subject_z,
    summarize_reps,
    task_key,
    wm_cope_key,
    zcorr_edges,
)

N_CORT = 59412
N_STRUCT_SUB = 17

# Subcortical structures from FreeSurfer aseg.stats (left/right pairs + brainstem).
SUBCORT_NAMES = [
    "Left-Thalamus-Proper",
    "Right-Thalamus-Proper",
    "Left-Caudate",
    "Right-Caudate",
    "Left-Putamen",
    "Right-Putamen",
    "Left-Pallidum",
    "Right-Pallidum",
    "Left-Hippocampus",
    "Right-Hippocampus",
    "Left-Amygdala",
    "Right-Amygdala",
    "Left-Accumbens-area",
    "Right-Accumbens-area",
    "Left-VentralDC",
    "Right-VentralDC",
    "Brain-Stem",
]

# Structural feature layout inside the 1097-column structural block.
STRUCT_BLOCKS = [
    ("thickness", 0, 360),
    ("area", 360, 720),
    ("myelin", 720, 1080),
    ("subcortical", 1080, 1097),
]


def load_structural_setup():
    """Return (P_cort [360 x 59412], map_all [91282], labels, cort_ids).

    P_cort averages the 59,412 cortical grayordinates (which are the first 59,412
    columns of the Experiment 7 parcel matrix) onto the 360 Glasser parcels.
    """
    P, names = parcel_matrix()
    if P.shape[1] != N_VERTS:
        raise RuntimeError(f"unexpected parcel matrix shape {P.shape}")
    P_cort = P[:, :N_CORT].tocsr()
    map_all, labels = load_mmp()
    cort = [i for i in range(1, len(labels)) if labels[i].startswith(("L_", "R_"))]
    if len(cort) != N_PARCELS:
        raise RuntimeError(f"expected 360 cortical parcels, got {len(cort)}")
    if not np.all(map_all[:N_CORT] > 0):
        raise RuntimeError("non-cortical labels inside first 59412 grayordinates")
    # Verify cortical columns of the sparse matrix are the first 59412.
    if int((P[:, :N_CORT] > 0).sum()) != N_CORT:
        raise RuntimeError("unexpected cortical column layout")
    return P_cort, map_all, labels, cort


def struct_key(subj: str, kind: str) -> str:
    base = f"{PREFIX}/{subj}/MNINonLinear/fsaverage_LR32k/"
    if kind == "thickness":
        return base + f"{subj}.thickness_MSMAll.32k_fs_LR.dscalar.nii"
    if kind == "myelin":
        return base + f"{subj}.MyelinMap_BC_MSMAll.32k_fs_LR.dscalar.nii"
    if kind == "mid_L":
        return base + f"{subj}.L.midthickness_MSMAll.32k_fs_LR.surf.gii"
    if kind == "mid_R":
        return base + f"{subj}.R.midthickness_MSMAll.32k_fs_LR.surf.gii"
    if kind == "roi_L":
        return base + f"{subj}.L.atlasroi.32k_fs_LR.shape.gii"
    if kind == "roi_R":
        return base + f"{subj}.R.atlasroi.32k_fs_LR.shape.gii"
    if kind == "aseg":
        return f"{PREFIX}/{subj}/T1w/{subj}/stats/aseg.stats"
    raise KeyError(kind)


def rel_cope_key(subj: str) -> str:
    """Relational task activation contrast REL-MATCH (contrast 4)."""
    return (
        f"{PREFIX}/{subj}/MNINonLinear/Results/tfMRI_RELATIONAL/"
        "tfMRI_RELATIONAL_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/"
        "cope4.feat/cope1.dtseries.nii"
    )


def rel_motion_keys(subj: str) -> list[str]:
    return [
        motion_key(subj, "tfMRI_RELATIONAL_LR"),
        motion_key(subj, "tfMRI_RELATIONAL_RL"),
    ]


def dscalar_values(raw: bytes) -> np.ndarray:
    """Read the 59,412 cortical values from an HCP 32k_fs_LR dscalar CIFTI."""
    vox_offset, _ = parse_nifti_header(raw[:1024])
    if (len(raw) - vox_offset) % 4 != 0:
        raise RuntimeError(f"unaligned dscalar payload: {len(raw)} - {vox_offset}")
    vals = np.frombuffer(raw, dtype="<f4", offset=vox_offset).astype(np.float32)
    if vals.size != N_CORT:
        raise RuntimeError(f"unexpected dscalar length {vals.size}")
    return vals


def parcel_dscalar(raw: bytes, P_cort) -> np.ndarray:
    vals = dscalar_values(raw)
    if not np.isfinite(vals).all():
        raise RuntimeError("non-finite structural dscalar values")
    out = P_cort @ vals
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite parcel means")
    return np.asarray(out, dtype=np.float32)


def _gifti_mesh(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    g = GiftiImage.from_bytes(raw)
    arrs = [np.asarray(d.data) for d in g.darrays]
    coords = next(a for a in arrs if a.ndim == 2 and a.shape[0] == 32492 and a.shape[1] == 3)
    faces = next(a for a in arrs if a.ndim == 2 and a.shape[0] != 32492 and a.shape[1] == 3)
    return coords.astype(np.float64), faces.astype(np.int64)


def _gifti_roi(raw: bytes) -> np.ndarray:
    g = GiftiImage.from_bytes(raw)
    return np.asarray(g.darrays[0].data).astype(bool)


_PARCEL_LUT = None


def _parcel_lut() -> np.ndarray:
    global _PARCEL_LUT
    if _PARCEL_LUT is None:
        labels = np.asarray(load_mmp()[1]).astype(str)
        cort = np.array([i for i in range(1, len(labels)) if labels[i].startswith(("L_", "R_"))])
        lut = -np.ones(len(labels), dtype=np.int32)
        lut[cort] = np.arange(len(cort), dtype=np.int32)
        _PARCEL_LUT = lut
    return _PARCEL_LUT


def surface_area_parcels(
    mid_L_raw: bytes,
    mid_R_raw: bytes,
    roi_L_raw: bytes,
    roi_R_raw: bytes,
    map_all: np.ndarray,
) -> np.ndarray:
    """Glasser-360 surface area (mm^2) from the MSMAll 32k midthickness meshes.

    Vertex areas are one third of adjacent triangle areas (mid-thickness surface).
    Vertices outside the atlas ROI are ignored; parcel assignment uses the MMP
    label of each cortical grayordinate in left/right CIFTI order.
    """
    coords_L, faces_L = _gifti_mesh(mid_L_raw)
    coords_R, faces_R = _gifti_mesh(mid_R_raw)
    roi_L = _gifti_roi(roi_L_raw)
    roi_R = _gifti_roi(roi_R_raw)
    nL, nR = int(roi_L.sum()), int(roi_R.sum())
    if nL + nR != N_CORT:
        raise RuntimeError(f"atlasroi vertex counts {nL}+{nR} != {N_CORT}")
    # map_all label ids -> 0..359 column ids, same order as parcel_matrix().
    lut = _parcel_lut()

    out = np.zeros(N_PARCELS, dtype=np.float64)
    for coords, faces, roi, offset in [
        (coords_L, faces_L, roi_L, 0),
        (coords_R, faces_R, roi_R, nL),
    ]:
        vcol = np.full(len(coords), -1, dtype=np.int32)
        vcol[roi] = lut[map_all[offset : offset + len(coords[roi])]]
        valid = vcol >= 0
        if not valid.any():
            raise RuntimeError("no valid cortical vertices on surface")
        v0 = coords[faces[:, 0]]
        v1 = coords[faces[:, 1]]
        v2 = coords[faces[:, 2]]
        fareas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        varea = np.zeros(len(coords), dtype=np.float64)
        for j in range(3):
            np.add.at(varea, faces[:, j], fareas / 3.0)
        out += np.bincount(vcol[valid], weights=varea[valid], minlength=N_PARCELS)
    if not np.isfinite(out).all() or (out <= 0).any():
        raise RuntimeError("invalid parcel surface areas")
    return out.astype(np.float32)


def parse_aseg_subcortical(raw: bytes) -> np.ndarray:
    """Extract the 17 subcortical volumes (mm^3) from a FreeSurfer aseg.stats."""
    txt = raw.decode(errors="replace")
    lookup = {name: i for i, name in enumerate(SUBCORT_NAMES)}
    vals = np.full(len(SUBCORT_NAMES), np.nan, dtype=np.float64)
    for line in txt.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 5 and parts[4] in lookup:
            try:
                vals[lookup[parts[4]]] = float(parts[3])
            except ValueError:
                pass
    if not np.isfinite(vals).all():
        missing = [SUBCORT_NAMES[i] for i in np.where(~np.isfinite(vals))[0]]
        raise RuntimeError(f"missing aseg structures: {missing}")
    return vals.astype(np.float32)


def extract_extra_subject(subj: str, P_cort, map_all) -> dict:
    """Download and reduce one subject's structural MRI and relational activation."""
    client = make_client(max_pool=6)
    raw = lambda k: client.get_object(Bucket=BUCKET, Key=k)["Body"].read()
    thick = parcel_dscalar(raw(struct_key(subj, "thickness")), P_cort)
    myelin = parcel_dscalar(raw(struct_key(subj, "myelin")), P_cort)
    area = surface_area_parcels(
        raw(struct_key(subj, "mid_L")),
        raw(struct_key(subj, "mid_R")),
        raw(struct_key(subj, "roi_L")),
        raw(struct_key(subj, "roi_R")),
        map_all,
    )
    subcort = parse_aseg_subcortical(raw(struct_key(subj, "aseg")))

    # Relational task activation; may be absent for a small number of subjects.
    rel_ok = True
    try:
        rel = cope_parcels(rel_cope_key(subj), _full_parcel_matrix(), client)
        if not np.isfinite(rel).all():
            rel_ok = False
    except Exception:
        rel = np.full(N_PARCELS, np.nan, dtype=np.float32)
        rel_ok = False
    motion_rel = np.nan
    if rel_ok:
        try:
            motion_rel = float(np.mean([float(raw(k).decode().strip()) for k in rel_motion_keys(subj)]))
        except Exception:
            motion_rel = np.nan
    return {
        "thickness": thick,
        "area": area,
        "myelin": myelin,
        "subcortical": subcort,
        "rel_activation": rel.astype(np.float32),
        "rel_ok": np.bool_(rel_ok),
        "motion_rel": np.float32(motion_rel),
    }


_P_FULL = None


def _full_parcel_matrix():
    global _P_FULL
    if _P_FULL is None:
        _P_FULL, _ = parcel_matrix()
    return _P_FULL


def struct_blocks_from_matrix(X_struct: np.ndarray) -> list[np.ndarray]:
    """Split the 1097-column structural matrix into its four measurement blocks."""
    return [X_struct[:, a:b] for _, a, b in STRUCT_BLOCKS]
