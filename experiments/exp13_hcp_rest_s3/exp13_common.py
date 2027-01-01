"""Shared definitions for Experiment 13: exact S3 rest FC re-extraction.

Experiment 13 repeats Experiment 12 on resting-state FC extracted straight from
HCP open-access S3 with the Experiment 11 pipeline: four MSMAll ICA-FIX
hp2000_clean resting runs, parcel means at Schaefer-200, Pearson correlation,
clip +/-0.9999, Fisher-z, average Fisher-z over the four runs, upper triangle
(19,900 edges). No extra 0.009-0.08 Hz bandpass is applied.

Only small aggregate/per-subject edge vectors stay outside git in
~/hcp_cache/exp13; scripts and aggregate JSON are the only things committed.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in ["exp13_hcp_rest_s3", "exp12_hcp_rest_stack", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp12_common import (  # noqa: E402
    BUCKET,
    EXP10_CACHE,
    N_REST_EDGES,
    N_SCHAEFER,
    N_STRUCT,
    N_TASKS,
    STRUCT_BLOCKS,
    TASKS,
    TRI_I,
    TRI_J,
    load_family_batches,
    load_rest_meta,
    make_s3,
    schaefer200_labels_and_matrix,
)

CACHE = os.path.expanduser("~/hcp_cache/exp13")
EXP12_CACHE = os.path.expanduser("~/hcp_cache/exp12")
RUNS = ["rfMRI_REST1_LR", "rfMRI_REST1_RL", "rfMRI_REST2_LR", "rfMRI_REST2_RL"]
N_VERTS = 91282
N_CORT = 59412


def ensure_cache() -> None:
    for sub in ["logs", "rest_netmats", "results_parts", "tmp"]:
        os.makedirs(os.path.join(CACHE, sub), exist_ok=True)


def rest_path(subj: str) -> str:
    return os.path.join(CACHE, "rest_netmats", f"{subj}.npz")


def target_subjects() -> np.ndarray:
    """The same 960 subjects selected in Experiment 12, in sorted meta order."""
    meta = load_rest_meta()
    subs_all = np.asarray(meta["subject"], dtype=str)
    ok = np.load(os.path.join(EXP12_CACHE, "task_ok.npy")).astype(bool)
    y = np.asarray(meta["y_total"], dtype=np.float64)
    keep = np.all(ok, axis=1) & np.isfinite(y) & (np.asarray(meta["n_runs"]) == 4)
    return subs_all[keep]


def selection_meta() -> dict:
    meta = load_rest_meta()
    subs_all = np.asarray(meta["subject"], dtype=str)
    ok = np.load(os.path.join(EXP12_CACHE, "task_ok.npy")).astype(bool)
    y = np.asarray(meta["y_total"], dtype=np.float64)
    all_task = np.all(ok, axis=1) & np.isfinite(y)
    keep = all_task & (np.asarray(meta["n_runs"]) == 4)
    return {
        "n_rest_cohort": int(len(subs_all)),
        "n_all_task_complete": int(all_task.sum()),
        "n_task_complete_with_four_rest_runs": int(keep.sum()),
        "n_task_complete_excluded_fewer_than_four_rest_runs": int(all_task.sum() - keep.sum()),
        "rule": "same 960-subject Exp 12 cohort: all 7 task families complete, finite CogTotalComp_AgeAdj, and all four rest runs available",
    }
