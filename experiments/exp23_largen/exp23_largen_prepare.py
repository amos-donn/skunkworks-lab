"""Prepare Experiment 23 larger-n HCP Young Adult feature cache.

Streams only the missing feature cells for the 19 subjects who have WM and
relational task runs but lack one or two of the other five tasks:
  - exact-S3 Schaefer-200 resting FC from four MSMAll ICA-FIX clean runs;
  - 86-contrast Schaefer-1000 task maps for the tasks the subject has.

Existing 960-subject arrays from exp11/exp13/exp20 are reused.  No raw images
are written; only small reduced feature vectors stay in ~/hcp_cache/exp23_largen.
Only aggregate metadata is written to features_meta.json (no subject IDs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task", "exp23_largen",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))
sys.path.insert(0, str(_HERE))

import exp13_contrasts_common as e13  # noqa: E402
import exp13_contrasts_extract as e13x  # noqa: E402
import exp20_prepare as e20p  # noqa: E402
from exp20_common import load_exact_rest  # noqa: E402
from exp11_common import load_task_base  # noqa: E402
from exp23_largen_common import (  # noqa: E402
    CACHE, FRESH17_SEED_BASE, N_CONTRASTS, N_PARCELS, REST_RAW_CACHE,
    REST_ROWZ_CACHE, SCALE_CACHE, SCALES, TASK_CONTRAST_COLS, TASKS_LOWER,
    X86_ROWZ_CACHE, coverage_patterns, load_cohort_979, original_960_in_979,
    save_json,
)

REST_EXTRA_DIR = os.path.join(CACHE, "rest_extra")
CONTRAST_EXTRA_DIR = os.path.join(CACHE, "per_subject_extra")
os.makedirs(REST_EXTRA_DIR, exist_ok=True)
os.makedirs(CONTRAST_EXTRA_DIR, exist_ok=True)


def _subjects_extra_19(cohort):
    idx960, subj960 = original_960_in_979(cohort)
    set960 = set(subj960)
    extra = [str(s) for s in cohort["subjects"].tolist() if str(s) not in set960]
    if len(extra) != 19:
        raise RuntimeError(f"expected 19 extra subjects, got {len(extra)}")
    return extra


def _task_ok_for(subj, cohort):
    rows = cohort["subjects"].tolist()
    i = rows.index(str(subj))
    return cohort["ok"][i]


def extract_one_rest(args):
    subj, Pboth = args
    out = os.path.join(REST_EXTRA_DIR, f"{subj}.npz")
    if os.path.exists(out):
        d = np.load(out)
        if d["sch"].shape == (19900,):
            return subj, "cached", 0.0, int(d.get("n_runs", 0))
    t0 = time.time()
    fz_s = []
    used = []
    for run in e20p.REST_RUNS:
        try:
            tsg, tss = e20p.stream_both(subj, run, Pboth)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] extra rest {subj} {run} failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        fz_s.append(e20p.edges_from_ts(tss, clip=0.9999))
        used.append(run)
        del tsg, tss
    if len(fz_s) != 4:
        raise RuntimeError(f"extra rest subject has {len(fz_s)}/4 runs (not a complete cleaned rest set)")
    ms = np.mean(np.stack(fz_s, axis=0), axis=0)
    tri = e20p.TRI_S
    es = ms[tri[0], tri[1]].astype(np.float32)
    if es.size != 19900 or not np.isfinite(es).all():
        raise RuntimeError("bad extra rest edges")
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, sch=es, n_runs=np.int32(len(fz_s)), runs=",".join(used))
    os.replace(tmp, out)
    return subj, "ok:4", time.time() - t0, len(fz_s)


def extract_rest(workers=8):
    Psch = sp.load_npz(os.path.expanduser("~/hcp_cache/exp11/P_schaefer200.npz")).tocsr()
    if Psch.shape != (200, 59412):
        raise RuntimeError(f"bad P_schaefer200 {Psch.shape}")
    Pboth = sp.vstack(
        [sp.csr_matrix((360, 59412), dtype=np.float32), Psch], format="csr"
    )
    cohort = load_cohort_979()
    extra = _subjects_extra_19(cohort)
    todo = [s for s in extra if not os.path.exists(os.path.join(REST_EXTRA_DIR, f"{s}.npz"))]
    print(f"rest extraction: {len(todo)} extra subjects to process (of {len(extra)}), workers={workers}", flush=True)
    t0 = time.time()
    done = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(extract_one_rest, (s, Pboth)) for s in todo]
        for fut in futs:
            try:
                s, status, dt, nr = fut.result()
                done += 1
                if done <= 3 or done == len(todo) or done % 5 == 0:
                    print(f"rest extra [{done}/{len(todo)}] elapsed {time.time()-t0:.0f}s last={s} {status} {dt:.1f}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                done += 1
                print(f"ERROR extra rest: {type(exc).__name__}: {exc}", flush=True)
    if errors:
        raise RuntimeError(f"{errors} extra rest extraction errors")


def _zscore_rows_per_contrast(Xraw, ok):
    Xz = np.full_like(Xraw, np.nan, dtype=np.float32)
    for j in range(Xraw.shape[0]):
        if not ok[j]:
            continue
        v = Xraw[j].astype(np.float64)
        sd = float(v.std())
        if sd < 1e-8:
            raise RuntimeError("flat 86-contrast map")
        Xz[j] = ((v - v.mean()) / sd).astype(np.float32)
    return Xz


def extract_one_contrasts(args):
    subj, P, ok_tasks = args
    out = os.path.join(CONTRAST_EXTRA_DIR, f"{subj}.npz")
    if os.path.exists(out):
        d = np.load(out)
        if d["X"].shape == (N_CONTRASTS, N_PARCELS):
            return subj, "cached", 0, 0
    t0 = time.time()
    raw = np.full((N_CONTRASTS, N_PARCELS), np.nan, dtype=np.float32)
    ok = np.zeros(N_CONTRASTS, dtype=bool)
    missing_present = []
    for c in e13.ALL_CONTRASTS:
        ti = TASKS_LOWER.index(c["task"])
        if not bool(ok_tasks[ti]):
            continue
        try:
            vals = e13x._fetch_cope_cortical(e13.cope_key(subj, c["task"], c["cope"]))
            raw[c["index"]] = (P @ vals).astype(np.float32)
            ok[c["index"]] = True
        except Exception as exc:  # noqa: BLE001
            missing_present.append(f"{c['label']}: {type(exc).__name__}: {exc}")
    Xz = _zscore_rows_per_contrast(raw, ok)
    np.savez_compressed(
        out, X=Xz, ok=ok, missing_present=np.array(missing_present, dtype=str),
    )
    return subj, "ok" if not missing_present else f"missing:{len(missing_present)}", len(missing_present), time.time() - t0


def extract_contrasts(workers=8):
    P = sp.load_npz(os.path.expanduser("~/hcp_cache/exp11/P_schaefer1000.npz")).tocsr()
    cohort = load_cohort_979()
    extra = _subjects_extra_19(cohort)
    jobs = []
    for s in extra:
        ok_tasks = _task_ok_for(s, cohort)
        if not os.path.exists(os.path.join(CONTRAST_EXTRA_DIR, f"{s}.npz")):
            jobs.append((s, P, ok_tasks))
    print(f"86-contrast extraction: {len(jobs)} extra subjects to process (of {len(extra)}), workers={workers}", flush=True)
    t0 = time.time()
    done = 0
    errors = 0
    missing_present_total = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(extract_one_contrasts, job) for job in jobs]
        for fut in futs:
            try:
                s, status, nmiss, dt = fut.result()
                done += 1
                missing_present_total += int(nmiss)
                print(f"contrast extra [{done}/{len(jobs)}] elapsed {time.time()-t0:.0f}s last={s} {status} {dt:.1f}s", flush=True)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                done += 1
                print(f"ERROR extra contrasts: {type(exc).__name__}: {exc}", flush=True)
    if errors:
        raise RuntimeError(f"{errors} extra contrast extraction errors")
    if missing_present_total:
        raise RuntimeError(f"{missing_present_total} contrast maps missing for tasks marked usable")


def rowz(a):
    a = np.asarray(a, dtype=np.float32)
    mu = a.mean(axis=1, keepdims=True)
    sd = a.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = ((a - mu) / sd).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite row-z matrix")
    return out


def combine():
    cohort = load_cohort_979()
    idx960, subj960 = original_960_in_979(cohort)
    pos960 = {str(s): j for j, s in enumerate(subj960)}
    subjects = [str(s) for s in cohort["subjects"].tolist()]
    n = 979
    ok979 = cohort["ok"]

    # ---- 86-contrast matrix ----
    base86 = np.load(os.path.join(os.path.expanduser("~/hcp_cache/exp13_contrasts"), "X_all_schaefer1000.npy"))
    if base86.shape != (960, N_CONTRASTS, N_PARCELS):
        raise RuntimeError(f"bad exp13 base86 {base86.shape}")
    X86 = np.empty((n, N_CONTRASTS, N_PARCELS), dtype=np.float32)
    missing_present_maps = 0
    extra_rows = 0
    for i, s in enumerate(subjects):
        if s in pos960:
            X86[i] = base86[pos960[s]]
        else:
            extra_rows += 1
            d = np.load(os.path.join(CONTRAST_EXTRA_DIR, f"{s}.npz"), allow_pickle=True)
            X = d["X"]
            okc = np.asarray(d["ok"], dtype=bool)
            missing_present_maps += int(len(d["missing_present"]))
            X86[i] = X
            expected = np.zeros(N_CONTRASTS, dtype=bool)
            for ti, t in enumerate(TASKS_LOWER):
                if ok979[i, ti]:
                    expected[TASK_CONTRAST_COLS[t]] = True
            if not np.array_equal(okc, expected):
                raise RuntimeError(f"extra subject contrast mask mismatch row {i}")
    # Validate NaN mask is exactly the missing-task contrast cells.
    expected_nan = np.zeros((n, N_CONTRASTS), dtype=bool)
    for ti, t in enumerate(TASKS_LOWER):
        miss_rows = ~ok979[:, ti]
        if miss_rows.any():
            expected_nan[np.ix_(miss_rows, TASK_CONTRAST_COLS[t])] = True
    nan_mask = np.isnan(X86)
    if not np.array_equal(nan_mask, np.broadcast_to(expected_nan[:, :, None], X86.shape)):
        raise RuntimeError("86-contrast NaN mask does not match missing task mask")
    if missing_present_maps:
        raise RuntimeError(f"{missing_present_maps} present contrast maps missing")
    np.save(X86_ROWZ_CACHE, X86)

    # ---- exact-S3 Schaefer-200 rest ----
    base_rest = np.load(os.path.join(os.path.expanduser("~/hcp_cache/exp20"), "X_rest_exact_schaefer200.npy")).astype(np.float32)
    if base_rest.shape != (960, 19900):
        raise RuntimeError(f"bad exp20 exact rest {base_rest.shape}")
    rest = np.empty((n, 19900), dtype=np.float32)
    runs_extra = []
    for i, s in enumerate(subjects):
        if s in pos960:
            rest[i] = base_rest[pos960[s]]
        else:
            d = np.load(os.path.join(REST_EXTRA_DIR, f"{s}.npz"))
            rest[i] = d["sch"]
            runs_extra.append(int(d["n_runs"]))
    if not np.isfinite(rest).all():
        raise RuntimeError("non-finite rest matrix")
    if len(runs_extra) != 19 or set(runs_extra) != {4}:
        raise RuntimeError(f"unexpected extra rest run counts: {sorted(set(runs_extra))} n={len(runs_extra)}")
    np.save(REST_RAW_CACHE, rest)
    rest_z = rowz(rest)
    np.save(REST_ROWZ_CACHE, rest_z)

    # Validate 960-row rest row-z against exp20 loader.
    old_z = load_exact_rest(rowz=True)
    rest_check = float(np.max(np.abs(rest_z[idx960] - old_z)))

    # ---- per-scale task designs ----
    scale_meta = {}
    for res in SCALES:
        P = 998 if res == 1000 else res
        raw_all = np.load(os.path.join(os.path.expanduser("~/hcp_cache/exp11"), f"X_tasks_schaefer{res}.npy"), mmap_mode="r")
        if raw_all.shape != (996, 7, P):
            raise RuntimeError(f"bad exp11 scale {res} shape {raw_all.shape}")
        raw = np.array(raw_all[cohort["idx"]], dtype=np.float32)
        out = np.full((n, 7 * P), np.nan, dtype=np.float32)
        for ti, t in enumerate(TASKS_LOWER):
            rows_t = np.where(ok979[:, ti])[0]
            blk = raw[rows_t, ti, :].copy()
            rm = blk.mean(1, keepdims=True)
            rs = blk.std(1, keepdims=True)
            rs[rs < 1e-10] = 1.0
            blk = ((blk - rm) / rs).astype(np.float32)
            if not np.isfinite(blk).all():
                raise RuntimeError(f"non-finite scale {res} task {t}")
            out[rows_t, ti * P : (ti + 1) * P] = blk
        expected_nan_cols = np.zeros((n, 7 * P), dtype=bool)
        for ti, t in enumerate(TASKS_LOWER):
            miss_rows = ~ok979[:, ti]
            if miss_rows.any():
                expected_nan_cols[np.ix_(miss_rows, np.arange(ti * P, (ti + 1) * P))] = True
        if not np.array_equal(np.isnan(out), expected_nan_cols):
            raise RuntimeError(f"scale {res} NaN mask mismatch")
        np.save(SCALE_CACHE[res], out)
        scale_meta[str(res)] = {
            "shape": [int(out.shape[0]), int(out.shape[1])],
            "present_subject_task_cells": int(ok979.sum()),
            "missing_subject_task_cells": int((~ok979).sum()),
            "missing_feature_cells": int(np.isnan(out).sum()),
        }
        del raw, out, expected_nan_cols

    # Cross-check: extra-subject scale-1000 selected-7 blocks equal their
    # available 86-contrast selected7 rows.
    sel7 = np.array([e13.contrast_index(t, e13.SELECTED_7[t]) for t in TASKS_LOWER], dtype=int)
    s1000 = np.load(SCALE_CACHE[1000], mmap_mode="r")
    extra_idx = np.setdiff1d(np.arange(n), idx960)
    max_cross = 0.0
    compared = 0
    for i in extra_idx:
        for ti, t in enumerate(TASKS_LOWER):
            if not ok979[i, ti]:
                continue
            a = np.asarray(s1000[i, ti * 998 : (ti + 1) * 998], dtype=np.float32)
            b = np.asarray(X86[i, sel7[ti]], dtype=np.float32)
            d = float(np.max(np.abs(a - b)))
            max_cross = max(max_cross, d)
            compared += 1
    if compared != int(ok979[extra_idx].sum()):
        raise RuntimeError("extra selected7 comparison count mismatch")

    meta = {
        "experiment": "Experiment 23 - larger-n HCP Young Adult stack",
        "cohort_rule": "HCP Young Adults with quantified IQ (CogTotalComp_AgeAdj), cleaned MSMAll ICA-FIX resting runs (four runs), usable WM (cope11 2BK-0BK) and relational (cope4 REL-MATCH) task maps; missing other task cells handled inside outer-training folds only.",
        "n": 979,
        "n_original_960_all7": 960,
        "n_added_19": 19,
        "cohort_source": "Exp8/exp10 open HCP coalesce of 996 subjects with behavioral target and WM; exp11 task matrices; exp13 86-contrast; exp20 exact-S3 Schaefer-200 rest.",
        "target": "CogTotalComp_AgeAdj (y_total in Exp8 cohort JSON)",
        "covariates": cohort["cov_names"],
        "task_coverage": coverage_patterns(ok979),
        "missing_cells": {
            "subject_task_cells_total": int(ok979.size),
            "subject_task_cells_missing": int((~ok979).sum()),
            "scale_100_feature_cells_missing": int(np.isnan(np.load(SCALE_CACHE[100], mmap_mode="r")).sum()),
            "scale_200_feature_cells_missing": int(np.isnan(np.load(SCALE_CACHE[200], mmap_mode="r")).sum()),
            "scale_400_feature_cells_missing": int(np.isnan(np.load(SCALE_CACHE[400], mmap_mode="r")).sum()),
            "scale_600_feature_cells_missing": int(np.isnan(np.load(SCALE_CACHE[600], mmap_mode="r")).sum()),
            "scale_1000_feature_cells_missing": int(np.isnan(np.load(SCALE_CACHE[1000], mmap_mode="r")).sum()),
            "contrast_86_feature_rows_missing": int(expected_nan.sum()),
            "contrast_86_scalar_cells_missing": int(expected_nan.sum() * N_PARCELS),
            "rest_edges_missing": 0,
            "imputation": "Per-feature training-fold median from observed outer-training rows only; applied to outer-training and outer-test missing cells. Outer-test features and outer-fold targets never enter the imputation.",
        },
        "rest_extraction": {
            "extra_subjects": 19,
            "extra_runs_per_subject": 4,
            "recipe": "exp20 stream_both of four MSMAll ICA-FIX hp2000_clean resting runs; per-run Pearson r clipped +-0.9999 -> Fisher z -> mean over runs -> Schaefer-200 19,900 upper-triangle edges -> subject row-z.",
        },
        "contrast_extraction": {
            "extra_subjects": 19,
            "source": "HCP Open Access level-2 MSMAll cope1.dtseries.nii, cortical 59,412 grayordinates, Schaefer-1000 998-parcel means, per-contrast row-z across parcels; missing task contrasts kept NaN.",
        },
        "validations": {
            "rest_960_rowz_vs_exp20_max_abs": round(rest_check, 8),
            "extra_scale1000_selected7_vs_86_rowz_max_abs": round(max_cross, 8),
            "extra_scale1000_selected7_blocks_compared": int(compared),
        },
    }
    save_json(os.path.join(CACHE, "features_meta.json"), meta)
    print("features meta:", json.dumps({
        "n": meta["n"], "cohort_counts": meta["task_coverage"]["counts_by_task"],
        "missing_task_cells": meta["missing_cells"]["subject_task_cells_missing"],
        "validations": meta["validations"],
    }, indent=2), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-rest", action="store_true")
    ap.add_argument("--only-contrasts", action="store_true")
    ap.add_argument("--combine-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    if args.combine_only:
        combine()
        return
    if not args.only_contrasts:
        extract_rest(args.workers)
    if not args.only_rest:
        extract_contrasts(args.workers)
    if not args.only_rest and not args.only_contrasts:
        combine()


if __name__ == "__main__":
    main()
