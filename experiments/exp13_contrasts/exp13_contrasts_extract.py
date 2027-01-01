"""Extract all 86 HCP task contrast (cope) maps for the Exp13 960-row cohort.

Downloads only the cortical grayordinate values (first N_CORT=59,412 values)
from each level-2 cope1.dtseries.nii via S3 range requests, averages into the
Schaefer-1000 parcels (998 populated parcels), and stores raw parcel means in
~/hcp_cache/exp13_contrasts. The derived row-z-scored matrix (each contrast map
z-scored across parcels within each subject) is saved separately for modelling.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "exp8_hcp"))
sys.path.insert(0, os.path.join(_HERE, "..", "exp9_hcp"))
sys.path.insert(0, os.path.join(_HERE, "..", "exp7_task"))
sys.path.insert(0, os.path.join(_HERE, "..", "exp11_hcp"))

from exp8_common import BUCKET, N_CORT, parse_nifti_header  # noqa: E402
from exp9_common import make_client  # noqa: E402
from exp13_contrasts_common import (  # noqa: E402
    ALL_CONTRASTS, EXP13_CACHE, N_CONTRASTS, N_PARCELS, N_FEATURES, SELECTED_7,
    TASKS, contrast_index, cope_key, load_exp13_cohort, load_feature_matrix,
)

_TL = threading.local()


def _client():
    if not hasattr(_TL, "c"):
        _TL.c = make_client(max_pool=4)
    return _TL.c


def _fetch_cope_cortical(key: str) -> np.ndarray:
    """Fetch cortical values only from one cope1.dtseries.nii (range requests)."""
    c = _client()
    last = None
    for attempt in range(4):
        try:
            hdr = c.get_object(Bucket=BUCKET, Key=key, Range="bytes=0-1023")["Body"].read()
            vo, _ = parse_nifti_header(hdr)
            nbytes = N_CORT * 4
            data = c.get_object(
                Bucket=BUCKET, Key=key, Range=f"bytes={vo}-{vo + nbytes - 1}"
            )["Body"].read()
            if len(data) != nbytes:
                raise RuntimeError(f"short payload {len(data)} != {nbytes}")
            vals = np.frombuffer(data, dtype="<f4", count=N_CORT).astype(np.float32)
            if not np.isfinite(vals).all():
                raise RuntimeError("non-finite cope values")
            return vals
        except Exception as e:  # retry transient S3/network errors
            last = e
            time.sleep(0.3 * (attempt + 1))
    # Fallback: full object via cope_raw-style read; still take first N_CORT.
    try:
        raw = c.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        vo, _ = parse_nifti_header(raw[:1024])
        vals = np.frombuffer(raw, dtype="<f4", offset=vo, count=N_CORT).astype(np.float32)
        if not np.isfinite(vals).all():
            raise RuntimeError("non-finite cope values (full read)")
        return vals
    except Exception:
        raise RuntimeError(f"{type(last).__name__}: {last}")


def process_one(subj: str, P) -> dict:
    out_path = os.path.join(EXP13_CACHE, "per_subject", f"{subj}.npz")
    if os.path.exists(out_path):
        d = np.load(out_path)
        if d["X"].shape == (N_CONTRASTS, N_PARCELS):
            return {"subject": subj, "ok_count": int(d["ok"].sum()), "missing": int((~d["ok"]).sum()), "cached": True}
    X = np.full((N_CONTRASTS, N_PARCELS), np.nan, dtype=np.float32)
    ok = np.zeros(N_CONTRASTS, dtype=bool)
    for c in ALL_CONTRASTS:
        try:
            vals = _fetch_cope_cortical(cope_key(subj, c["task"], c["cope"]))
            X[c["index"]] = (P @ vals).astype(np.float32)
            ok[c["index"]] = True
        except Exception as e:
            print(f"ERROR {subj} {c['label']}: {type(e).__name__}: {e}", flush=True)
    np.savez_compressed(out_path, X=X, ok=ok)
    return {"subject": subj, "ok_count": int(ok.sum()), "missing": int((~ok).sum()), "cached": False}


def combine(cohort):
    n = cohort["n"]
    subjects = cohort["subjects"]
    X = np.empty((n, N_CONTRASTS, N_PARCELS), dtype=np.float32)
    ok_all = np.zeros((n, N_CONTRASTS), dtype=bool)
    missing_by_subject = 0
    missing_rows = []
    for i, s in enumerate(subjects):
        p = os.path.join(EXP13_CACHE, "per_subject", f"{s}.npz")
        if not os.path.exists(p):
            raise RuntimeError(f"missing per-subject file for row {i}")
        d = np.load(p)
        X[i] = d["X"]
        ok_all[i] = d["ok"]
        if not np.all(d["ok"]):
            missing_by_subject += 1
            missing_rows.append(i)
    missing_per_contrast = (~ok_all).sum(0).astype(int).tolist()
    total_missing = int((~ok_all).sum())
    raw_path = os.path.join(EXP13_CACHE, "X_all_schaefer1000_raw.npy")
    np.save(raw_path, X)
    # Per-contrast row z-score across the 998 parcels within each subject,
    # mirroring Experiment 11's one task block row z-score.
    Xz = X.copy()
    mu = Xz.mean(axis=2, keepdims=True)
    sd = Xz.std(axis=2, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xz = (Xz - mu) / sd
    # For missing maps leave NaN (modelling would need imputation; report first).
    z_path = os.path.join(EXP13_CACHE, "X_all_schaefer1000.npy")
    np.save(z_path, Xz.astype(np.float32))
    # Validate selected 7 contrasts against Experiment 11's raw parcel features.
    exp11_all = np.load(os.path.join(os.path.expanduser("~/hcp_cache/exp11"), "X_tasks_schaefer1000.npy"))
    exp11_raw = exp11_all[cohort["idx"]]
    checks = {}
    maxd = 0.0
    for ti, t in enumerate(TASKS):
        ci = contrast_index(t, SELECTED_7[t])
        d = float(np.max(np.abs(X[:, ci, :] - exp11_raw[:, ti, :])))
        checks[f"{t}_cope{SELECTED_7[t]}_max_abs_diff_vs_exp11_raw"] = d
        maxd = max(maxd, d)
    checks["max_abs_diff_vs_exp11_raw_all7"] = maxd
    checks["selected7_rowz_max_abs_diff_vs_exp11_zscore"] = float(
        np.max(np.abs(Xz[:, [contrast_index(t, SELECTED_7[t]) for t in TASKS], :]
                       - _zscore_tasks(exp11_raw)))
    )
    meta = {
        "n_rows": n,
        "n_parcels": N_PARCELS,
        "n_contrasts": N_CONTRASTS,
        "n_features": N_FEATURES,
        "feature_layout": "86 contrasts (task order wm, relational, social, motor, language, emotion, gambling; cope ascending) x 998 Schaefer-1000 parcels; row-z-scored per subject per contrast",
        "task_cope_counts": {t: int(sum(1 for c in ALL_CONTRASTS if c["task"] == t)) for t in TASKS},
        "selected_7_reference": {t: SELECTED_7[t] for t in TASKS},
        "missing": {
            "subjects_with_any_missing_contrast": int(missing_by_subject),
            "total_missing_subject_contrast_maps": total_missing,
            "per_contrast_missing_subjects": {
                c["label"]: int(missing_per_contrast[c["index"]]) for c in ALL_CONTRASTS
            },
        },
        "validation_vs_exp11": checks,
        "source": "HCP Open Access level-2 MSMAll cope maps: tfMRI_<TASK>_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/cope<c>.feat/cope1.dtseries.nii; cortical grayordinates first 59412 values; parcel mean via exp11 Schaefer-1000 P matrix.",
        "contrasts": ALL_CONTRASTS,
    }
    with open(os.path.join(EXP13_CACHE, "contrasts.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"combined exp13: X shape={X.shape} raw={raw_path} rowz={z_path}", flush=True)
    print(f"missing: subjects={missing_by_subject} maps={total_missing}", flush=True)
    print(f"validation maxdiff selected7 raw={maxd} rowz={checks['selected7_rowz_max_abs_diff_vs_exp11_zscore']}", flush=True)
    if total_missing:
        raise SystemExit("missing maps detected; inspect contrasts.json before modelling")


def _zscore_tasks(X):
    out = np.empty_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            x = X[i, j].astype(np.float64)
            sd = x.std()
            out[i, j] = (x - x.mean()) / (sd if sd >= 1e-8 else 1.0)
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="debug: process only first N subjects")
    ap.add_argument("--combine-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(EXP13_CACHE, "per_subject"), exist_ok=True)
    cohort = load_exp13_cohort()
    if args.combine_only:
        combine(cohort)
        return
    P = sp.load_npz(os.path.join(os.path.expanduser("~/hcp_cache/exp11"), "P_schaefer1000.npz"))
    subjects = cohort["subjects"].tolist()
    if args.limit:
        subjects = subjects[: args.limit]
    todo = [s for s in subjects if not os.path.exists(os.path.join(EXP13_CACHE, "per_subject", f"{s}.npz"))]
    print(f"exp13 contrast extraction: {len(todo)} subjects to process (of {len(subjects)}), workers={args.workers}", flush=True)
    t0 = time.time()
    done = 0
    missing_total = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, s, P) for s in todo]
        for fut in futs:
            r = fut.result()
            done += 1
            missing_total += r["missing"]
            if done % 25 == 0 or done == len(todo):
                print(f"exp13 extract [{done}/{len(todo)}] elapsed {(time.time()-t0)/60:.1f}m missing_maps={missing_total}", flush=True)
    if args.limit == 0:
        combine(cohort)


if __name__ == "__main__":
    main()
