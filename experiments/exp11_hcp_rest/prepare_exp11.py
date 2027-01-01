#!/usr/bin/env python3
"""Prepare the Experiment 11 rest-FC cache from the extracted HCP-YA matrices.

All subject-level files stay outside the repository in ~/hcp_cache/exp10.
Outputs:
  X_rest_fc.npy  float32 [n x 64620] Fisher-z edges, sorted by subject ID
  meta.npz       subject, y_total (CogTotalComp_AgeAdj), age, sex,
                 motion_rest (mean relative RMS), icv (FS_IntraCranial_Vol),
                 n_runs
  cohort_stats.json (aggregate counts only)
No subject IDs are written to the repository.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

CACHE = os.path.expanduser("~/hcp_cache/exp10")
NET_DIR = os.path.join(CACHE, "netmats")
PHENO = os.path.join(CACHE, "pheno_all.csv")
FAMILY = os.path.join(CACHE, "family_batches.json")


def main() -> None:
    subs = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(NET_DIR, "*.npz")))
    ph = pd.read_csv(PHENO, dtype={"Subject": str}).set_index("Subject")
    rows = ph.loc[subs]
    missing_target = rows["CogTotalComp_AgeAdj"].isna().sum()
    if missing_target:
        raise SystemExit(f"{missing_target} subjects missing CogTotalComp_AgeAdj")
    for col in ["age_mid", "sex_male", "FS_IntraCranial_Vol"]:
        if rows[col].isna().any():
            raise SystemExit(f"{col} has missing values in the {len(subs)}-subject cohort")

    edges = []
    motion, n_runs = [], []
    for s in subs:
        z = np.load(os.path.join(NET_DIR, f"{s}.npz"), allow_pickle=True)
        edges.append(z["edges"].astype(np.float32))
        motion.append(float(z["rel_rms"]))
        n_runs.append(int(z["n_runs"]))
    X = np.stack(edges).astype(np.float32)
    motion = np.asarray(motion, dtype=np.float64)
    n_runs = np.asarray(n_runs, dtype=np.int32)
    if not np.isfinite(X).all() or not np.isfinite(motion).all():
        raise SystemExit("non-finite feature or motion values")

    y = rows["CogTotalComp_AgeAdj"].values.astype(np.float64)
    age = rows["age_mid"].values.astype(np.float64)
    sex = rows["sex_male"].values.astype(np.float64)
    icv = rows["FS_IntraCranial_Vol"].values.astype(np.float64)

    raw = json.load(open(FAMILY))
    batch_map = {str(s): str(b) for b, ss in raw.items() for s in ss}
    missing_batches = [s for s in subs if s not in batch_map]
    if missing_batches:
        raise SystemExit(f"{len(missing_batches)} subjects missing from public family-batch split")

    np.save(os.path.join(CACHE, "X_rest_fc.npy"), X)
    np.savez(
        os.path.join(CACHE, "meta.npz"),
        subject=np.array(subs, dtype=str),
        y_total=y,
        age=age,
        sex=sex,
        motion_rest=motion,
        icv=icv,
        n_runs=n_runs,
    )
    sizes = {}
    for s in subs:
        b = batch_map[s]
        sizes[b] = sizes.get(b, 0) + 1
    vals = sorted(sizes.values())
    run_counts = {str(int(k)): int((n_runs == k).sum()) for k in sorted(set(n_runs.tolist()))}
    stats = {
        "n": int(len(subs)),
        "n_features": int(X.shape[1]),
        "target": "CogTotalComp_AgeAdj",
        "target_mean": round(float(y.mean()), 4),
        "target_sd": round(float(y.std()), 4),
        "age_mean": round(float(age.mean()), 3),
        "male_fraction": round(float(sex.mean()), 4),
        "motion_rest_mean": round(float(motion.mean()), 5),
        "icv_mean": round(float(icv.mean()), 2),
        "run_counts": run_counts,
        "family_batches_n": len(sizes),
        "family_batch_size_min": int(vals[0]),
        "family_batch_size_max": int(vals[-1]),
        "family_batch_size_median": float(np.median(vals)),
        "family_batch_note": "MedARC Brainmarks HCP-YA family-disjoint batches (20), derived from restricted Pedigree_ID; whole batches held out in family-grouped folds.",
        "source": "1,079 HCP-YA subjects with resting-state matrices extracted from s3://hcp-openaccess/HCP_1200/ (all available runs averaged in Fisher-z); target/covariates from public HCP S1200 behavioral table; public family-disjoint batch split.",
    }
    with open(os.path.join(CACHE, "cohort_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
