"""Experiment 9 extraction: SOCIAL activation and WM Schaefer-200 activation.

Per subject downloads two small level-2 cope maps (~1 MB each):
  - WM cope11 (2-back minus 0-back) -> Schaefer-200 parcel means
  - SOCIAL cope6 (TOM minus RANDOM) -> Glasser-360 parcel means
and the two SOCIAL relative-RMS motion files. Raw files are never saved.
Combined matrices and metadata stay in ~/hcp_cache/exp9 (outside git).
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

from exp9_common import (
    EXP8_DIR,
    EXP9_DIR,
    N_PARCELS,
    N_SCHAEFER,
    _full_parcel_matrix,
    cope_raw,
    make_client,
    social_cope_key,
    social_motion_keys,
    wm_cope_key,
)

_TL = threading.local()


def client():
    if not hasattr(_TL, "c"):
        _TL.c = make_client(max_pool=4)
    return _TL.c


def process_one(subj: str, P_sch: sp.csr_matrix, P_full: sp.csr_matrix, ref_wm: np.ndarray | None = None) -> dict:
    out = os.path.join(EXP9_DIR, "per_subject", f"{subj}_exp9.npz")
    if os.path.exists(out):
        return {"subject": subj, "skipped": True}
    t0 = time.time()
    c = client()
    for attempt in range(3):
        try:
            # WM activation at Schaefer-200, plus Glasser check from the same map.
            wm_vals = cope_raw(c, wm_cope_key(subj))
            sch = (P_sch @ wm_vals[: P_sch.shape[1]]).astype(np.float32)
            gl = (P_full @ wm_vals).astype(np.float32)
            if not np.isfinite(sch).all():
                raise RuntimeError("non-finite Schaefer features")
            diff = float(np.max(np.abs(gl - ref_wm))) if ref_wm is not None else 0.0

            # SOCIAL TOM-RANDOM (contrast 6).
            social_ok = True
            try:
                soc_vals = cope_raw(c, social_cope_key(subj))
                soc = (P_full @ soc_vals).astype(np.float32)
                if not np.isfinite(soc).all():
                    social_ok = False
            except Exception:
                soc = np.full(N_PARCELS, np.nan, dtype=np.float32)
                social_ok = False

            motion_social = np.nan
            if social_ok:
                try:
                    raw_runs = [
                        c.get_object(Bucket="hcp-openaccess", Key=k)["Body"].read().decode().strip()
                        for k in social_motion_keys(subj)
                    ]
                    motion_social = float(np.mean([float(x) for x in raw_runs]))
                except Exception:
                    social_ok = False

            d = {
                "task_schaefer200": sch,
                "social_activation": soc.astype(np.float32),
                "social_ok": np.bool_(social_ok),
                "motion_social": np.float32(motion_social),
                "wm_glasser_maxdiff": np.float32(diff),
            }
            tmp = out + ".tmp.npz"
            np.savez(tmp, **d)
            os.replace(tmp, out)
            return {
                "subject": subj,
                "skipped": False,
                "sec": time.time() - t0,
                "social_ok": bool(social_ok),
                "wm_diff": diff,
            }
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"subject": subj, "error": f"{type(exc).__name__}: {exc}"}
            time.sleep(2 + 2 * attempt)
    return {"subject": subj, "error": "unreachable"}


def combine(rows: list[dict]) -> None:
    n = len(rows)
    subs = [r["subject"] for r in rows]
    X_sch = np.zeros((n, N_SCHAEFER), dtype=np.float32)
    X_soc = np.zeros((n, N_PARCELS), dtype=np.float32)
    soc_ok = np.zeros(n, dtype=bool)
    motion_soc = np.full(n, np.nan, dtype=np.float32)
    wm_diff = np.zeros(n, dtype=np.float32)
    missing = []
    for i, s in enumerate(subs):
        p = os.path.join(EXP9_DIR, "per_subject", f"{s}_exp9.npz")
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = np.load(p)
        X_sch[i] = d["task_schaefer200"]
        ok = bool(d["social_ok"])
        soc_ok[i] = ok
        if ok:
            X_soc[i] = d["social_activation"]
            motion_soc[i] = float(d["motion_social"])
        wm_diff[i] = float(d["wm_glasser_maxdiff"])
    if missing:
        print(f"missing exp9 features for {len(missing)} subjects: {missing[:8]}", flush=True)
    np.save(os.path.join(EXP9_DIR, "X_task_schaefer200.npy"), X_sch)
    np.save(os.path.join(EXP9_DIR, "X_social_activation.npy"), X_soc)
    np.save(os.path.join(EXP9_DIR, "social_ok.npy"), soc_ok)
    np.save(os.path.join(EXP9_DIR, "motion_social.npy"), motion_soc)
    meta = {
        "n": n,
        "task_schaefer200": "WM 2-back minus 0-back level-2 cope11 MSMAll, mean over 200 Schaefer-7Network parcels",
        "social_activation": "SOCIAL TOM minus RANDOM (contrast 6, cope6) level-2 MSMAll, mean over 360 Glasser parcels",
        "social_available": int(soc_ok.sum()),
        "social_missing": int(n - int(soc_ok.sum())),
        "motion_social": "mean relative RMS of tfMRI_SOCIAL_LR and _RL runs",
        "wm_schaefer_shape": [n, N_SCHAEFER],
        "wm_glasser_check_max_abs_diff": float(wm_diff.max()),
    }
    with open(os.path.join(EXP9_DIR, "extract_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(
        f"combined exp9: Schaefer X={X_sch.shape}, SOCIAL X={X_soc.shape}, "
        f"social_available={int(soc_ok.sum())}/{n}, WM Glasser check max diff={wm_diff.max():.6g}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.join(EXP9_DIR, "per_subject"), exist_ok=True)
    cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
    rows = cohort["subjects"]
    if args.limit:
        rows = rows[: args.limit]
    ref_wm_all = np.load(os.path.join(EXP8_DIR, "X_task_activation.npy"))
    P_sch = sp.load_npz(os.path.join(EXP9_DIR, "P_schaefer200.npz"))
    P_full = _full_parcel_matrix()
    todo = [r["subject"] for r in rows if not os.path.exists(os.path.join(EXP9_DIR, "per_subject", f"{r['subject']}_exp9.npz"))]
    print(f"exp9 extraction: {len(todo)} subjects to process (of {len(rows)})", flush=True)
    t0 = time.time()
    done = 0
    errs = 0
    ref_idx = {r["subject"]: i for i, r in enumerate(rows)}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for s in todo:
            idx = ref_idx[s] if s in ref_idx else None
            ref = ref_wm_all[idx] if idx is not None else None
            futs.append(ex.submit(process_one, s, P_sch, P_full, ref))
        for fut in futs:
            r = fut.result()
            done += 1
            if "error" in r:
                errs += 1
                print(f"ERROR {r['subject']}: {r['error']}", flush=True)
            if done % 25 == 0 or done == len(todo):
                print(f"exp9 extract [{done}/{len(todo)}] elapsed {(time.time()-t0)/60:.1f}m errors={errs}", flush=True)
    combine(rows)


if __name__ == "__main__":
    main()
