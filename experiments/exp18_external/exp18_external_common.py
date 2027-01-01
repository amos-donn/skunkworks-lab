"""Shared definitions for Experiment 18: external-cohort transfer check.

The ABIDE II DCAN derivatives are public on the fcp-indi S3 bucket.  Resting
features use the HCP2016FreeSurferSubcortical atlas (379 ROIs = 360 cortical
Glasser parcels + 19 subcortical regions).  Only the 360 cortical parcels are
used, reordered by parcel name to match the HCP Glasser-360 rest-FC feature
order (left hemisphere first, then right).  Cortical thickness is read from
the fsLR32k dscalar and parcellated with the same 360-parcel HCP-MMP matrix.

Only aggregate results go to git; subject-level the cache stays under
~/hcp_cache/exp18_external.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp7_common import ALPHAS, N_INNER, SEED, load_mmp, parcel_matrix, pearson, subject_z  # noqa: E402

EXP18_DIR = os.path.expanduser("~/hcp_cache/exp18_external")
PARTS_DIR = os.path.join(EXP18_DIR, "parts")
HCP_CACHE = os.path.expanduser("~/hcp_cache/exp8")
HCP_REST = os.path.join(HCP_CACHE, "X_rest_fc.npy")
HCP_STRUCT = os.path.join(HCP_CACHE, "X_struct.npy")
HCP_COHORT = os.path.join(HCP_CACHE, "cohort.json")

S3 = "https://s3.amazonaws.com/fcp-indi/"
DCAN = "data/Projects/ABIDE2/Derivatives/DCAN/"
PHENO_URL = (
    "https://raw.githubusercontent.com/Bhagya11/"
    "ABIDE2_DataAcess_MultimodalDataPreparation/main/abide2_label.csv"
)
N_ROIS_FULL = 379
N_CORT = 360
N_EDGES = N_CORT * (N_CORT - 1) // 2
N_VERTS = 59412  # cortical grayordinates in the HCP fsLR32k CIFTI layout
MIN_FRAMES = 100
MAX_FLAT = 20

ABIDE_COV_NAMES = ["age", "sex", "mean_fd_proxy"]
HCP_COV_NAMES = ["age", "sex", "motion_rest"]

TARGET_HCP = "CogTotalComp_AgeAdj"
TARGET_ABIDE = "FIQ"
SEED_EXP18 = 20270104
N_BOOT = 1000
N_REPS_WITHIN = 20
N_FOLDS_WITHIN = 6


def hcp_parcel_labels() -> list[str]:
    """Return the 360 Glasser cortical parcel labels in HCP feature order."""
    return hcp_parcel_matrix()[1]


def hcp_parcel_matrix():
    """Return the sparse 360 x 59412 cortical averaging matrix and labels."""
    P, names = parcel_matrix()
    Pc = P[:, :N_VERTS].tocsr()
    if Pc.shape != (N_CORT, N_VERTS):
        raise RuntimeError(f"unexpected cortical parcel matrix shape {Pc.shape}")
    if int((Pc > 0).sum()) != N_VERTS:
        raise RuntimeError("unexpected cortical averaging matrix coverage")
    return Pc, [str(x) for x in names]


def load_hcp_rest_struct():
    """Load the 996-subject HCP cohort with 4-run rest FC and Glasser struct.

    Returns (X_rest, X_thickness, y, cov, subjects, rows).
    Order is the Experiment 8 cohort order.  X_thickness is the first 360
    columns of X_struct (cortical thickness in Glasser parcels).
    """
    import json

    cohort = json.load(open(HCP_COHORT))
    rows = cohort["subjects"]
    subjects = np.array([str(r["subject"]) for r in rows], dtype=str)
    y = np.array([float(r["y_total"]) for r in rows], dtype=np.float64)
    cov = np.array(
        [[float(r["age"]), float(r["sex"]), float(r["motion_rest"])] for r in rows],
        dtype=np.float64,
    )
    X_rest = np.load(HCP_REST, mmap_mode="r")
    X_struct = np.load(HCP_STRUCT, mmap_mode="r")
    if X_rest.shape != (len(rows), N_EDGES):
        raise RuntimeError(f"HCP rest shape {X_rest.shape} does not match cohort {len(rows)}")
    if X_struct.shape[0] != len(rows) or X_struct.shape[1] < N_CORT:
        raise RuntimeError(f"HCP struct shape {X_struct.shape} does not match cohort {len(rows)}")
    # X_struct columns 0:360 are cortical thickness (Exp 8 STRUCT_BLOCKS).
    X_thick = np.asarray(X_struct[:, :N_CORT], dtype=np.float32)
    return np.asarray(X_rest, dtype=np.float32), X_thick, y, cov, subjects, rows


def load_abide_cache():
    """Load the extracted ABIDE II aggregate feature cache."""
    p = os.path.join(EXP18_DIR, "abide2_hcp360_thickness.npz")
    d = np.load(p, allow_pickle=True)
    return d


def pearson_boot_metrics(y_true, y_pred, n_boot=N_BOOT, seed=SEED_EXP18):
    """Subject-bootstrap metrics with a fixed RNG seed.

    Returns point metrics and 2.5/97.5 percentile intervals for r, R2 and MAE.
    R2 uses the resampled sample's own variance around its mean.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = len(y_true)
    if n < 3:
        raise ValueError("need at least 3 subjects")
    point = metrics(y_true, y_pred)
    rng = np.random.default_rng(seed)
    vals = {"r": [], "r2": [], "mae": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        if yt.std() == 0 or yp.std() == 0:
            continue
        vals["r"].append(pearson(yt, yp))
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        vals["r2"].append(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
        vals["mae"].append(float(np.mean(np.abs(yt - yp))))
    out = {"n_boot": n_boot, "seed": seed, "point": point}
    for k, v in vals.items():
        a = np.asarray(v, dtype=np.float64)
        out[k] = {
            "median": round(float(np.median(a)), 6),
            "ci95_low": round(float(np.percentile(a, 2.5)), 6),
            "ci95_high": round(float(np.percentile(a, 97.5)), 6),
        }
    return out


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    r = pearson(y_true, y_pred)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {
        "r": round(float(r), 6),
        "r2": round(float(r2), 6),
        "mae": round(float(mae), 6),
        "n": int(len(y_true)),
        "pred_mean": round(float(y_pred.mean()), 4),
        "pred_sd": round(float(y_pred.std()), 4),
        "target_mean": round(float(y_true.mean()), 4),
        "target_sd": round(float(y_true.std()), 4),
    }


def zscore_vec(v):
    v = np.asarray(v, dtype=np.float64)
    sd = float(v.std())
    if sd < 1e-12:
        return v - v.mean()
    return (v - v.mean()) / sd


def zscore_rows(X):
    X = np.array(X, dtype=np.float32, copy=True)
    rm = X.mean(1, keepdims=True)
    rs = X.std(1, keepdims=True)
    rs[rs < 1e-10] = 1.0
    X -= rm
    X /= rs
    return X
