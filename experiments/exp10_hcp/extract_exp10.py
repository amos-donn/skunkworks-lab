"""Experiment 10 extraction: 7 HCP task families at Glasser-360 and Schaefer-200.

For every cohort subject and task family, stream one level-2 MSMAll cope map
(~1 MB) and the two relative-RMS motion files. Raw files are never saved.
Combined arrays and metadata stay in ~/hcp_cache/exp10 (outside git).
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

from exp10_common import (
    CONTRASTS,
    EXP10_DIR,
    EXP8_DIR,
    EXP9_DIR,
    TASKS,
    cope_raw,
    make_client,
    task_cope_key,
    task_motion_keys,
)

_TL = threading.local()


def client():
    if not hasattr(_TL, "c"):
        _TL.c = make_client(max_pool=4)
    return _TL.c


def process_one(subj: str, P_sch: sp.csr_matrix, P_full: sp.csr_matrix) -> dict:
    out = os.path.join(EXP10_DIR, "per_subject", f"{subj}_exp10.npz")
    if os.path.exists(out):
        return {"subject": subj, "skipped": True}
    t0 = time.time()
    c = client()
    for attempt in range(3):
        try:
            Xg = np.zeros((len(TASKS), P_full.shape[0]), dtype=np.float32)
            Xs = np.zeros((len(TASKS), P_sch.shape[0]), dtype=np.float32)
            ok = np.zeros(len(TASKS), dtype=bool)
            motion = np.full(len(TASKS), np.nan, dtype=np.float32)
            for ti, task in enumerate(TASKS):
                try:
                    vals = cope_raw(c, task_cope_key(subj, task))
                    g = (P_full @ vals).astype(np.float32)
                    s = (P_sch @ vals[: P_sch.shape[1]]).astype(np.float32)
                    if not (np.isfinite(g).all() and np.isfinite(s).all()):
                        raise RuntimeError("non-finite parcel values")
                    raw_runs = [
                        c.get_object(Bucket="hcp-openaccess", Key=k)["Body"].read().decode().strip()
                        for k in task_motion_keys(subj, task)
                    ]
                    m = float(np.mean([float(x) for x in raw_runs]))
                    if not np.isfinite(m):
                        raise RuntimeError("non-finite motion")
                    Xg[ti] = g
                    Xs[ti] = s
                    motion[ti] = m
                    ok[ti] = True
                except Exception:
                    ok[ti] = False
            d = {"X_glasser": Xg, "X_schaefer": Xs, "ok": ok, "motion": motion}
            tmp = out + ".tmp.npz"
            np.savez(tmp, **d)
            os.replace(tmp, out)
            return {
                "subject": subj,
                "skipped": False,
                "sec": time.time() - t0,
                "ok": ok.copy(),
            }
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"subject": subj, "error": f"{type(exc).__name__}: {exc}"}
            time.sleep(2 + 2 * attempt)
    return {"subject": subj, "error": "unreachable"}


def combine(rows: list[dict]) -> None:
    n = len(rows)
    subs = [r["subject"] for r in rows]
    Xg_all = np.zeros((n, len(TASKS), 360), dtype=np.float32)
    Xs_all = np.zeros((n, len(TASKS), 200), dtype=np.float32)
    ok_all = np.zeros((n, len(TASKS)), dtype=bool)
    mot_all = np.full((n, len(TASKS)), np.nan, dtype=np.float32)
    missing = []
    for i, s in enumerate(subs):
        p = os.path.join(EXP10_DIR, "per_subject", f"{s}_exp10.npz")
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = np.load(p)
        Xg_all[i] = d["X_glasser"]
        Xs_all[i] = d["X_schaefer"]
        ok_all[i] = d["ok"].astype(bool)
        mot_all[i] = d["motion"]
    if missing:
        print(f"missing exp10 features for {len(missing)} subjects: {missing[:8]}", flush=True)

    # Consistency checks against Experiment 8/9 Glasser values for overlapping tasks.
    checks = {}
    try:
        ref = {
            "wm": np.load(os.path.join(EXP8_DIR, "X_task_activation.npy")),
            "relational": np.load(os.path.join(EXP8_DIR, "X_rel_activation.npy")),
            "social": np.load(os.path.join(EXP9_DIR, "X_social_activation.npy")),
        }
        for task, R in ref.items():
            R = R[:n]
            ti = TASKS.index(task)
            if task == "social":
                ok = ok_all[:, ti] & np.load(os.path.join(EXP9_DIR, "social_ok.npy")).astype(bool)[:n]
            elif task == "relational":
                ok = ok_all[:, ti] & np.load(os.path.join(EXP8_DIR, "rel_ok.npy")).astype(bool)[:n]
            else:
                ok = ok_all[:, ti]
            if ok.any():
                checks[f"{task}_glasser_max_abs_diff"] = float(np.max(np.abs(Xg_all[ok, ti] - R[ok])))
        Rsch = np.load(os.path.join(EXP9_DIR, "X_task_schaefer200.npy"))[:n]
        ti = TASKS.index("wm")
        checks["wm_schaefer_max_abs_diff"] = float(np.max(np.abs(Xs_all[:, ti] - Rsch)))
        # motion check against exp8/exp9 for overlapping tasks
        cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
        mt = np.array([r["motion_task"] for r in cohort["subjects"]], dtype=float)[:n]
        checks["wm_motion_max_abs_diff"] = float(np.max(np.abs(mot_all[:, TASKS.index("wm")] - mt)))
    except Exception as exc:  # noqa: BLE001
        checks["error"] = f"{type(exc).__name__}: {exc}"

    np.save(os.path.join(EXP10_DIR, "X_tasks_glasser.npy"), Xg_all)
    np.save(os.path.join(EXP10_DIR, "X_tasks_schaefer.npy"), Xs_all)
    np.save(os.path.join(EXP10_DIR, "task_ok.npy"), ok_all)
    np.save(os.path.join(EXP10_DIR, "motion_tasks.npy"), mot_all)

    avail = {}
    for ti, task in enumerate(TASKS):
        avail[task] = int(ok_all[:, ti].sum())
    meta = {
        "n": n,
        "tasks": TASKS,
        "task_prefixes": {t: CONTRASTS[t] for t in TASKS},
        "contrasts": CONTRASTS,
        "task_order": TASKS,
        "atlases": {
            "glasser": "Glasser 2016 360 cortical parcels (HCP MMP MSMAll)",
            "schaefer": "Schaefer 2018 200 parcels, 7 networks (CBIG fslr32k, 803 label-0 cortex vertices filled by same-hemisphere nearest labelled vertex using a public HCP reference subject; ID not stored)",
        },
        "motion": "mean relative RMS of the two task runs (_LR and _RL)",
        "available": avail,
        "available_fraction": {k: round(v / n, 4) for k, v in avail.items()},
        "all_task_common_complete": int(np.all(ok_all, axis=1).sum()),
        "checks": checks,
    }
    with open(os.path.join(EXP10_DIR, "tasks.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"combined exp10: Xg={Xg_all.shape} Xs={Xs_all.shape} available={avail} all_common={meta['all_task_common_complete']} checks={checks}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.join(EXP10_DIR, "per_subject"), exist_ok=True)
    cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
    rows = cohort["subjects"]
    if args.limit:
        rows = rows[: args.limit]
    P_sch = sp.load_npz(os.path.join(EXP9_DIR, "P_schaefer200.npz"))
    from exp8_common import _full_parcel_matrix

    P_full = _full_parcel_matrix()
    todo = [r["subject"] for r in rows if not os.path.exists(os.path.join(EXP10_DIR, "per_subject", f"{r['subject']}_exp10.npz"))]
    print(f"exp10 extraction: {len(todo)} subjects to process (of {len(rows)}); tasks={TASKS}", flush=True)
    t0 = time.time()
    done = 0
    errs = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, s, P_sch, P_full) for s in todo]
        for fut in futs:
            r = fut.result()
            done += 1
            if "error" in r:
                errs += 1
                print(f"ERROR {r['subject']}: {r['error']}", flush=True)
            if done % 50 == 0 or done == len(todo):
                print(f"exp10 extract [{done}/{len(todo)}] elapsed {(time.time()-t0)/60:.1f}m errors={errs}", flush=True)
    combine(rows)


if __name__ == "__main__":
    main()
