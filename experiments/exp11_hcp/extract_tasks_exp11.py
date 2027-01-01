"""Experiment 11 task extraction at Schaefer-100/200/400/600/1000.

Streams each of the 7 level-2 MSMAll cope maps once per subject and reduces it
onto all five Schaefer 7-network parcellations. No raw files are saved. Only
per-subject feature arrays stay in ~/hcp_cache/exp11 (outside git).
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

from exp11_common import EXP10_DIR, EXP11_DIR, RESOLUTIONS, TASKS, load_task_base
from exp10_common import task_cope_key
from exp9_common import cope_raw, make_client

_TL = threading.local()


def client():
    if not hasattr(_TL, "c"):
        _TL.c = make_client(max_pool=4)
    return _TL.c


def process_one(subj: str, Ps: dict[int, sp.csr_matrix], exp10_idx: int, exp10_ok: np.ndarray) -> dict:
    out = os.path.join(EXP11_DIR, "task_per_subject", f"{subj}.npz")
    if os.path.exists(out):
        return {"subject": subj, "skipped": True}
    t0 = time.time()
    c = client()
    for attempt in range(3):
        try:
            arrays = {n: np.zeros((len(TASKS), Ps[n].shape[0]), dtype=np.float32) for n in RESOLUTIONS}
            ok = exp10_ok.copy()
            for ti, task in enumerate(TASKS):
                if not ok[ti]:
                    continue
                vals = cope_raw(c, task_cope_key(subj, task))
                for n in RESOLUTIONS:
                    v = (Ps[n] @ vals[: Ps[n].shape[1]]).astype(np.float32)
                    if not np.isfinite(v).all():
                        raise RuntimeError(f"non-finite parcel values {task} res {n}")
                    arrays[n][ti] = v
            d = {f"X_{n}": arrays[n] for n in RESOLUTIONS}
            d["ok"] = ok
            tmp = out + ".tmp.npz"
            np.savez(tmp, **d)
            os.replace(tmp, out)
            return {"subject": subj, "skipped": False, "sec": time.time() - t0}
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"subject": subj, "error": f"{type(exc).__name__}: {exc}"}
            time.sleep(2 + 2 * attempt)
    return {"subject": subj, "error": "unreachable"}


def combine() -> None:
    rows, subjects, y, age, sex, ok, motion = load_task_base()
    n = len(subjects)
    Xs = {r: np.zeros((n, len(TASKS), load_P_shape(r)), dtype=np.float32) for r in RESOLUTIONS}
    ok_all = np.zeros((n, len(TASKS)), dtype=bool)
    missing = []
    for i, s in enumerate(subjects):
        p = os.path.join(EXP11_DIR, "task_per_subject", f"{s}.npz")
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = np.load(p)
        for r in RESOLUTIONS:
            Xs[r][i] = d[f"X_{r}"]
        ok_all[i] = d["ok"].astype(bool)
    if missing:
        print(f"missing task features for {len(missing)} subjects: {missing[:8]}", flush=True)
    if not np.array_equal(ok_all, ok):
        raise RuntimeError("task availability differs from Experiment 10")
    # Exact continuity check at Schaefer-200 against Experiment 10.
    X200_old = np.load(os.path.join(EXP10_DIR, "X_tasks_schaefer.npy"))
    checks = {
        "schaefer200_max_abs_diff_vs_exp10": float(np.max(np.abs(Xs[200] - X200_old))),
        "availability_matches_exp10": True,
        "all_task_common_complete": int(np.all(ok_all, axis=1).sum()),
    }
    if checks["schaefer200_max_abs_diff_vs_exp10"] != 0.0:
        raise RuntimeError(f"Schaefer-200 extraction differs from Experiment 10: {checks}")
    for r in RESOLUTIONS:
        np.save(os.path.join(EXP11_DIR, f"X_tasks_schaefer{r}.npy"), Xs[r])
    np.save(os.path.join(EXP11_DIR, "task_ok.npy"), ok_all)
    atlas_meta = json.load(open(os.path.join(EXP11_DIR, "schaefer_atlases.json")))
    avail = {t: int(ok_all[:, ti].sum()) for ti, t in enumerate(TASKS)}
    meta = {
        "n": n,
        "tasks": TASKS,
        "task_contrasts": json.load(open(os.path.join(EXP10_DIR, "tasks.json")))["contrasts"],
        "task_order": TASKS,
        "resolutions": {
            str(r): {
                "n_features": int(Xs[r].shape[2]),
                "n_requested_parcels": int(atlas_meta["resolutions"][str(r)]["n_requested_parcels"]),
                "missing_parcel_labels": atlas_meta["resolutions"][str(r)]["missing_parcel_labels"],
                "atlas": atlas_meta["resolutions"][str(r)]["atlas"],
            }
            for r in RESOLUTIONS
        },
        "available": avail,
        "available_fraction": {k: round(v / n, 4) for k, v in avail.items()},
        "all_task_common_complete": int(np.all(ok_all, axis=1).sum()),
        "checks": checks,
        "note": (
            "All five Schaefer matrices come from the same raw cope map per task. "
            "Schaefer-200 reuses the Experiment 9 matrix and matches Experiment 10 features exactly. "
            "The downloaded CBIG Schaefer-1000 7-network file has 998 non-empty labels (533 and 903 are empty)."
        ),
    }
    with open(os.path.join(EXP11_DIR, "tasks.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"combined exp11 tasks: sizes={ {r: Xs[r].shape for r in RESOLUTIONS} } checks={checks}", flush=True)


def load_P_shape(r: int) -> int:
    return int(sp.load_npz(os.path.join(EXP11_DIR, f"P_schaefer{r}.npz")).shape[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(os.path.join(EXP11_DIR, "task_per_subject"), exist_ok=True)
    rows, subjects, y, age, sex, ok, motion = load_task_base()
    Ps = {r: sp.load_npz(os.path.join(EXP11_DIR, f"P_schaefer{r}.npz")) for r in RESOLUTIONS}
    todo = []
    for i, s in enumerate(subjects):
        if not os.path.exists(os.path.join(EXP11_DIR, "task_per_subject", f"{s}.npz")):
            todo.append((s, i))
    print(f"exp11 task extraction: {len(todo)} subjects to process (of {len(subjects)}); resolutions={RESOLUTIONS}", flush=True)
    t0 = time.time()
    done = errs = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, s, Ps, i, ok[i]) for s, i in todo]
        for fut in futs:
            r = fut.result()
            done += 1
            if "error" in r:
                errs += 1
                print(f"ERROR {r['subject']}: {r['error']}", flush=True)
            if done % 50 == 0 or done == len(todo):
                print(f"exp11 extract [{done}/{len(todo)}] elapsed {(time.time()-t0)/60:.1f}m errors={errs}", flush=True)
    if errs:
        raise SystemExit(f"{errs} subjects failed; re-run to retry")
    combine()


if __name__ == "__main__":
    main()
