"""Combine per-subject fMRI features into matrices outside the repository.

Checks that all cohort subjects have per-subject npz files first. Writes
X_task_activation.npy, X_rest_fc.npy, X_task_fc.npy and features_meta.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from exp8_common import N_PARCELS, parcel_matrix

N_EDGES = N_PARCELS * (N_PARCELS - 1) // 2


def main() -> None:
    work_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/hcp_cache/exp8")
    per_dir = os.path.join(work_dir, "per_subject")
    cohort = json.load(open(os.path.join(work_dir, "cohort.json")))
    rows = cohort["subjects"]
    missing = [r["subject"] for r in rows if not os.path.exists(os.path.join(per_dir, f"{r['subject']}.npz"))]
    if missing:
        raise SystemExit(f"{len(missing)} subjects missing fMRI features: {missing[:10]}")
    n = len(rows)
    X_task = np.zeros((n, N_PARCELS), dtype=np.float32)
    X_rest = np.zeros((n, N_EDGES), dtype=np.float32)
    X_tfc = np.zeros((n, N_EDGES), dtype=np.float32)
    rest_rc = np.zeros(n, dtype=np.float32)
    task_rc = np.zeros(n, dtype=np.float32)
    subs = []
    for i, r in enumerate(rows):
        s = r["subject"]
        d = np.load(os.path.join(per_dir, f"{s}.npz"))
        X_task[i] = d["task_activation"]
        X_rest[i] = d["rest_fc"]
        X_tfc[i] = d["task_fc"]
        rest_rc[i] = float(d["rest_run_corr"])
        task_rc[i] = float(d["task_run_corr"])
        subs.append(s)
    np.save(os.path.join(work_dir, "X_task_activation.npy"), X_task)
    np.save(os.path.join(work_dir, "X_rest_fc.npy"), X_rest)
    np.save(os.path.join(work_dir, "X_task_fc.npy"), X_tfc)
    _, parcel_names = parcel_matrix()
    meta = {
        "n": n,
        "subjects": subs,
        "task_activation": "WM 2-back minus 0-back level-2 cope11 MSMAll, mean over 360 Glasser cortical parcels",
        "rest_fc": "mean Fisher-z Pearson FC over 4 cleaned MSMAll rest runs, 360 Glasser cortical parcels, 64620 edges",
        "task_fc": "mean Fisher-z Pearson FC over 2 MSMAll WM task runs, 360 Glasser cortical parcels, 64620 edges",
        "parcel_names": parcel_names,
        "rest_run_corr_median": round(float(np.median(rest_rc)), 4),
        "task_run_corr_median": round(float(np.median(task_rc)), 4),
        "parcel_averaging": "cortical grayordinates only (59412 of 91282; subcortical/cerebellar/brainstem excluded)",
        "extraction": "S3 HTTP Range streaming, grayordinate-major chunks of 6000; raw files never saved",
    }
    with open(os.path.join(work_dir, "features_meta.json"), "w") as f:
        json.dump(meta, f)
    print(f"combined fMRI matrices: n={n}, task={X_task.shape}, rest={X_rest.shape}, task_fc={X_tfc.shape}")
    print(f"run-to-run edge r median: rest={meta['rest_run_corr_median']}, task={meta['task_run_corr_median']}")
    print("finite checks:", bool(np.isfinite(X_task).all()), bool(np.isfinite(X_rest).all()), bool(np.isfinite(X_tfc).all()))


if __name__ == "__main__":
    main()
