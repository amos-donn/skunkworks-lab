"""Shared definitions for Experiment 11.

Experiment 11 extends Experiment 10:
  - Schaefer 7-network parcellations at 100, 200, 400, 600 and 1000 parcels,
    all on the same 7 HCP task cope maps.
  - Glasser-360 feature-count matching (200 parcels per task) and identical
    alpha grid checks.
  - Structural MRI blocks (thickness, area, myelin, subcortical volumes) and a
    diffusion streamline-count connectivity block at the best atlas.
  - 20 random n=500 subject subsets reported beside the full-cohort numbers.

Only aggregate or per-subject feature vectors stay in ~/hcp_cache/exp11
(outside git). No subject IDs, raw data or credentials are stored in git.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp8_common import SEED, make_subject_folds  # noqa: E402
from exp9_common import family_batch_summary, load_family_batches, make_family_folds  # noqa: E402
from exp10_common import CONTRASTS, TASKS, TASK_PREFIX, task_cope_key, task_motion_keys  # noqa: E402

EXP8_DIR = os.path.expanduser("~/hcp_cache/exp8")
EXP9_DIR = os.path.expanduser("~/hcp_cache/exp9")
EXP10_DIR = os.path.expanduser("~/hcp_cache/exp10")
EXP11_DIR = os.path.expanduser("~/hcp_cache/exp11")
RES = _REPO / "experiments" / "results"

RESOLUTIONS = [100, 200, 400, 600, 1000]
ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
INNER = 4
FAMILY_SOURCE = (
    "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit "
    "02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; 20 family-disjoint batches "
    "built from HCP restricted Pedigree_ID)"
)


def load_cohort():
    cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
    rows = cohort["subjects"]
    return rows


def load_task_base():
    rows = load_cohort()
    subjects = np.array([r["subject"] for r in rows], dtype=str)
    y = np.array([r["y_total"] for r in rows], dtype=np.float64)
    age = np.array([r["age"] for r in rows], dtype=np.float64)
    sex = np.array([r["sex"] for r in rows], dtype=np.float64)
    ok = np.load(os.path.join(EXP10_DIR, "task_ok.npy")).astype(bool)
    motion = np.load(os.path.join(EXP10_DIR, "motion_tasks.npy")).astype(np.float64)
    return rows, subjects, y, age, sex, ok, motion


def load_schaefer_tasks(res: int):
    """Return (X [n,7,res] float32, meta dict)."""
    p = os.path.join(EXP11_DIR, f"X_tasks_schaefer{res}.npy")
    X = np.load(p)
    meta = json.load(open(os.path.join(EXP11_DIR, "tasks.json")))
    if int(meta["resolutions"][str(res)]["n_features"]) != X.shape[2]:
        raise RuntimeError(f"resolution metadata mismatch for {res}")
    return X, meta


def load_struct(res: int):
    """Return thickness, area, myelin, subcortical arrays for one resolution."""
    d = np.load(os.path.join(EXP11_DIR, f"X_struct_schaefer{res}.npz"))
    return (
        d["thickness"].astype(np.float32),
        d["area"].astype(np.float32),
        d["myelin"].astype(np.float32),
        d["subcortical"].astype(np.float32),
    )


def all_task_rows(ok, diffusion_ok=None):
    idx = np.where(np.all(ok, axis=1))[0]
    if diffusion_ok is not None:
        # Keep the same 960 all-task rows; diffusion coverage is reported and
        # missing diffusion rows are median-imputed inside training folds only.
        pass
    return idx
