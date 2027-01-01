"""Combine exp20 per-subject rest edges and validate against the exp13 CSV."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from exp20_common import (  # noqa: E402
    CACHE, CSV_PATH, EXACT_CACHE, GLASSER_CACHE, load_exact_rest,
    load_exp13_cohort, load_family_batches, load_rest_csv,
    make_family_folds, prep_flat, prepare_outer, fit_gram_single, metrics_from_oof,
    pearson,
)
from exp11_common import load_task_base  # noqa: E402
from exp8_common import SEED  # noqa: E402

BOTH_DIR = os.path.join(CACHE, "rest_both")


def main():
    os.makedirs(CACHE, exist_ok=True)
    cohort = load_exp13_cohort()
    subjects = np.asarray(cohort["subjects"], dtype=str)
    subject_ids = [str(s) for s in subjects]
    n = len(subjects)
    eg = np.zeros((n, 64620), dtype=np.float32)
    es = np.zeros((n, 19900), dtype=np.float32)
    n_runs = np.zeros(n, dtype=np.int32)
    missing = []
    bad_runs = []
    for i, s in enumerate(subject_ids):
        p = os.path.join(BOTH_DIR, f"{s}.npz")
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = np.load(p)
        eg[i] = d["gla"]
        es[i] = d["sch"]
        n_runs[i] = int(d["n_runs"])
        if n_runs[i] != 4:
            bad_runs.append((s, int(n_runs[i])))
    t0 = time.time()
    print(f"found {n-len(missing)}/{n} subjects; missing={len(missing)}", flush=True)
    if missing:
        raise RuntimeError(f"missing rest extraction for {len(missing)} subjects")
    if bad_runs:
        raise RuntimeError(f"subjects without four rest runs: {bad_runs[:5]} (n={len(bad_runs)})")

    # Compare with the old buggy Glasser rest block for audit evidence.
    old = np.load(os.path.expanduser("~/hcp_cache/exp8/X_rest_fc.npy"), mmap_mode="r")
    idx = cohort["idx"]
    old960 = np.asarray(old[idx], dtype=np.float64)
    new960 = np.asarray(eg, dtype=np.float64)
    # correlation between mean edge profiles and per-subject old/new correlations
    mean_old = old960.mean(0)
    mean_new = new960.mean(0)
    r_mean_profiles = float(np.corrcoef(mean_old, mean_new)[0, 1])
    per_subj_r = []
    for i in range(0, n, 10):
        per_subj_r.append(float(np.corrcoef(old960[i], new960[i])[0, 1]))
    old_z = (old960 - old960.mean(1, keepdims=True)) / np.maximum(old960.std(1, keepdims=True), 1e-8)
    new_z = (new960 - new960.mean(1, keepdims=True)) / np.maximum(new960.std(1, keepdims=True), 1e-8)
    profile_r = np.mean(np.sum(old_z * new_z, axis=1) / new_z.shape[1])

    np.save(GLASSER_CACHE, eg)
    np.save(EXACT_CACHE, es)
    print(f"saved {GLASSER_CACHE} {eg.shape}, {EXACT_CACHE} {es.shape}", flush=True)

    # Validate exact-S3 Schaefer-200 block by rebuilding the rep-0 rest-only
    # OOF score exactly as exp13 and comparing with the committed CSV.
    t1 = time.time()
    rest = load_exact_rest(rowz=True)
    y = cohort["y"]
    cov = cohort["cov"]
    batch_map = load_family_batches()
    splits = make_family_folds(subjects, batch_map, int(SEED), 10)
    csv_score, _ = load_rest_csv(subject_ids)
    oof = np.full(n, np.nan)
    thresholds = np.zeros(n)
    alphas = []
    for te in splits:
        te = np.asarray(te, dtype=int)
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_tr_part = Dtr @ by
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)
        Rtr, Rte = prep_flat(rest, tr, te, pinv, Dtr32, Dte32)
        G = (Rtr @ Rtr.T).astype(np.float64)
        K = (Rte @ Rtr.T).astype(np.float64)
        fit = fit_gram_single(G, K, yres, inner)
        oof[te] = fit["te_centered"] + cov_te_part
        alphas.append(float(fit["best_alpha"]))
        thresholds[te] = float(np.median(y[tr]))
    mm = metrics_from_oof(oof, y, thresholds)
    r_csv = float(pearson(oof, csv_score))
    max_abs = float(np.max(np.abs(oof - csv_score)))
    meta = {
        "n_subjects": n,
        "extraction_runs_per_subject": {str(k): int(v) for k, v in zip(*np.unique(n_runs, return_counts=True))},
        "glasser_shape": list(eg.shape),
        "exact_s3_schaefer200_shape": list(es.shape),
        "glasser_corrected_cache": GLASSER_CACHE,
        "exact_s3_schaefer200_cache": EXACT_CACHE,
        "glasser_vs_old_buggy_rest": {
            "mean_edge_profile_pearson": round(r_mean_profiles, 6),
            "per_subject_edge_profile_pearson_mean_sampled": round(float(np.mean(per_subj_r)), 6),
            "mean_rowz_dot_sampled": round(float(profile_r), 6),
        },
        "exact_s3_rest_score_rep0_vs_csv": {
            "rebuilt_metrics": mm,
            "pearson_vs_csv": round(r_csv, 8),
            "max_abs_diff_vs_csv": round(max_abs, 8),
            "alphas": sorted(set(alphas)),
        },
        "combine_runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(CACHE, "combine_validation.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
