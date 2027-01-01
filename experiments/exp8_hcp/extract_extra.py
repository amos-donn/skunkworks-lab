"""Experiment 8: extract structural MRI features and relational task activation.

Per subject, streams only small structural derivatives (thickness and myelin
dscalar maps, midthickness surfaces, atlasroi masks, aseg.stats) and one ~1 MB
relational level-2 cope map. Raw files are never saved. Output is one small npz
per subject in the work directory (outside git), plus combined matrices.

Usage:
  python experiments/exp8_hcp/extract_extra.py --work-dir ~/hcp_cache/exp8 \
      --workers 8 [--limit 5] [--shard 0/1]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from exp8_common import (
    N_PARCELS,
    N_STRUCT_SUB,
    load_structural_setup,
    extract_extra_subject,
    struct_blocks_from_matrix,
)

STRUCT_DIM = 3 * N_PARCELS + N_STRUCT_SUB


def process_one(subj: str, P_cort, map_all, out_dir: str) -> dict:
    out = os.path.join(out_dir, f"{subj}_extra.npz")
    if os.path.exists(out):
        return {"subject": subj, "skipped": True}
    t0 = time.time()
    for attempt in range(3):
        try:
            d = extract_extra_subject(subj, P_cort, map_all)
            tmp = out + ".tmp.npz"
            np.savez(tmp, **d)
            os.replace(tmp, out)
            return {"subject": subj, "skipped": False, "sec": time.time() - t0, "rel_ok": bool(d["rel_ok"])}
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"subject": subj, "skipped": False, "error": f"{type(exc).__name__}: {exc}"}
            time.sleep(2 + 2 * attempt)
    return {"subject": subj, "error": "unreachable"}


def combine(work_dir: str, rows: list[dict]) -> None:
    per_dir = os.path.join(work_dir, "per_subject")
    n = len(rows)
    subs = [r["subject"] for r in rows]
    X_struct = np.zeros((n, STRUCT_DIM), dtype=np.float32)
    X_rel = np.zeros((n, N_PARCELS), dtype=np.float32)
    rel_ok = np.zeros(n, dtype=bool)
    motion_rel = np.full(n, np.nan, dtype=np.float32)
    missing = []
    for i, s in enumerate(subs):
        p = os.path.join(per_dir, f"{s}_extra.npz")
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = np.load(p)
        X_struct[i] = np.concatenate([d["thickness"], d["area"], d["myelin"], d["subcortical"]])
        ok = bool(d["rel_ok"])
        rel_ok[i] = ok
        if ok:
            X_rel[i] = d["rel_activation"]
            motion_rel[i] = float(d["motion_rel"])
    if missing:
        print(f"missing extra features for {len(missing)} subjects: {missing[:8]}", flush=True)
    np.save(os.path.join(work_dir, "X_struct.npy"), X_struct)
    np.save(os.path.join(work_dir, "X_rel_activation.npy"), X_rel)
    np.save(os.path.join(work_dir, "rel_ok.npy"), rel_ok)
    np.save(os.path.join(work_dir, "motion_rel.npy"), motion_rel)
    meta = {
        "n": n,
        "subjects": subs,
        "structural_dim": STRUCT_DIM,
        "structural_blocks": [
            ["thickness", 0, 360],
            ["area", 360, 720],
            ["myelin", 720, 1080],
            ["subcortical", 1080, 1097],
        ],
        "subcortical_names": __import__("exp8_common").SUBCORT_NAMES,
        "thickness": "MSMAll 32k_fs_LR dscalar, mean over 360 Glasser cortical parcels (mm)",
        "area": "midthickness_MSMAll 32k_fs_LR surface triangle area, summed per Glasser parcel (mm^2)",
        "myelin": "MyelinMap_BC_MSMAll 32k_fs_LR dscalar (T1w/T2w myelin), mean over 360 Glasser parcels",
        "subcortical": "FreeSurfer aseg.stats volume_mm3 for 8 bilateral pairs + brainstem (17 volumes)",
        "rel_activation": "tfMRI_RELATIONAL level-2 MSMAll cope4 (REL-MATCH), mean over 360 Glasser parcels",
        "rel_available": int(rel_ok.sum()),
        "rel_missing": [subs[i] for i in np.where(~rel_ok)[0]],
        "motion_rel": "mean relative RMS of tfMRI_RELATIONAL_LR and _RL runs",
    }
    with open(os.path.join(work_dir, "extra_meta.json"), "w") as f:
        json.dump(meta, f)
    print(f"combined structural X={X_struct.shape}, rel X={X_rel.shape}, rel_available={int(rel_ok.sum())}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.expanduser("~/hcp_cache/exp8"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    per_dir = os.path.join(args.work_dir, "per_subject")
    os.makedirs(per_dir, exist_ok=True)
    cohort = json.load(open(os.path.join(args.work_dir, "cohort.json")))
    rows = cohort["subjects"]
    if args.limit:
        rows = rows[: args.limit]
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    todo_rows = [r for k, r in enumerate(rows) if k % shard_n == shard_i]
    # Skip subjects already done in this shard.
    todo = [r["subject"] for r in todo_rows if not os.path.exists(os.path.join(per_dir, f"{r['subject']}_extra.npz"))]
    print(f"shard {args.shard}: {len(todo)} subjects to process (of {len(todo_rows)} in shard, {len(rows)} cohort)", flush=True)
    P_cort, map_all, _, _ = load_structural_setup()
    t0 = time.time()
    done = 0
    errs = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, s, P_cort, map_all, per_dir) for s in todo]
        for fut in futs:
            r = fut.result()
            done += 1
            if "error" in r:
                errs += 1
                print(f"ERROR {r['subject']}: {r['error']}", flush=True)
            if done % 10 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"shard {args.shard} [{done}/{len(todo)}] elapsed {el/60:.1f}m errors={errs}", flush=True)
    if args.shard == "0/1":
        combine(args.work_dir, rows)


if __name__ == "__main__":
    main()
