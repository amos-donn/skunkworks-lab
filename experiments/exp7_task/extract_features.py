"""Experiment 7: stream HCP task and rest fMRI, extract Glasser-360 features.

Per subject:
  - WM 2-back vs 0-back level-2 cope11 contrast (MSMAll), mean per cortical parcel
    (360 features).
  - Task connectivity: WM run 1 + run 2 (MSMAll dtseries), parcel time series,
    Fisher-z Pearson correlation, averaged over the 2 runs (64,620 edges).
  - Rest connectivity: 4 cleaned MSMAll resting-state runs (REST1/2 LR/RL),
    parcel time series, Fisher-z Pearson correlation, averaged over 4 runs
    (64,620 edges).

Raw dtseries files are read with S3 HTTP Range requests in parallel chunks,
reduced on the fly to 360 parcel time series, and never saved. Only small
per-subject feature vectors are kept in the work directory (outside git).

Usage:
  python experiments/exp7_task/extract_features.py --work-dir ~/hcp_cache/exp7 \
      --workers 12 --shard 0/2 [--limit 3] [--no-combine]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from exp7_common import (
    N_PARCELS,
    REST_RUNS,
    TASK_RUNS,
    cope_parcels,
    make_client,
    parcel_matrix,
    rest_key,
    stream_parcel_timeseries,
    task_key,
    wm_cope_key,
    zcorr_edges,
)

N_EDGES = N_PARCELS * (N_PARCELS - 1) // 2


def run_corr(z_list: list[np.ndarray]) -> float:
    if len(z_list) < 2:
        return float("nan")
    rs = []
    for i in range(len(z_list)):
        for j in range(i + 1, len(z_list)):
            rs.append(float(np.corrcoef(z_list[i], z_list[j])[0, 1]))
    return float(np.mean(rs))


def extract_subject(subj: str, P, workers: int, per_dir: str) -> None:
    client = make_client(max_pool=workers * 2)
    # 1) Task activation contrast (2-back vs 0-back), 360 parcels
    task_act = cope_parcels(wm_cope_key(subj), P, client)
    # 2) Rest connectivity, mean Fisher-z over four runs
    rest_z = []
    for run in REST_RUNS:
        ts = stream_parcel_timeseries(rest_key(subj, run), P, workers=workers)
        rest_z.append(zcorr_edges(ts))
    rest_fc = np.mean(np.stack(rest_z, axis=0), axis=0).astype(np.float32)
    # 3) Task connectivity, mean Fisher-z over two WM runs
    task_z = []
    for run in TASK_RUNS:
        ts = stream_parcel_timeseries(task_key(subj, run), P, workers=workers)
        task_z.append(zcorr_edges(ts))
    task_fc = np.mean(np.stack(task_z, axis=0), axis=0).astype(np.float32)
    if not (np.isfinite(task_act).all() and np.isfinite(rest_fc).all() and np.isfinite(task_fc).all()):
        raise RuntimeError(f"non-finite features for {subj}")
    out = os.path.join(per_dir, f"{subj}.npz")
    tmp = out + ".tmp.npz"
    np.savez(
        tmp,
        task_activation=task_act.astype(np.float32),
        rest_fc=rest_fc,
        task_fc=task_fc,
        rest_run_corr=np.float32(run_corr(rest_z)),
        task_run_corr=np.float32(run_corr(task_z)),
    )
    os.replace(tmp, out)


def combine(args, rows, per_dir, parcel_names) -> None:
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
    np.save(os.path.join(args.work_dir, "X_task_activation.npy"), X_task)
    np.save(os.path.join(args.work_dir, "X_rest_fc.npy"), X_rest)
    np.save(os.path.join(args.work_dir, "X_task_fc.npy"), X_tfc)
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
    }
    with open(os.path.join(args.work_dir, "features_meta.json"), "w") as f:
        json.dump(meta, f)
    print(f"wrote combined matrices n={n}", flush=True)
    print(f"median run-to-run edge correlation: rest {meta['rest_run_corr_median']}, task {meta['task_run_corr_median']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.expanduser("~/hcp_cache/exp7"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only process first N subjects (testing)")
    ap.add_argument("--shard", default="0/1", help="i/n: process cohort positions k with k %% n == i")
    ap.add_argument("--no-combine", action="store_true")
    args = ap.parse_args()
    per_dir = os.path.join(args.work_dir, "per_subject")
    os.makedirs(per_dir, exist_ok=True)
    cohort = json.load(open(os.path.join(args.work_dir, "cohort.json")))
    rows = cohort["subjects"]
    if args.limit:
        rows = rows[: args.limit]
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    P, parcel_names = parcel_matrix()
    with open(os.path.join(args.work_dir, "parcel_names.json"), "w") as f:
        json.dump(parcel_names, f)

    t0 = time.time()
    all_todo = [
        r["subject"]
        for k, r in enumerate(rows)
        if k % shard_n == shard_i and not os.path.exists(os.path.join(per_dir, f"{r['subject']}.npz"))
    ]
    print(f"shard {args.shard}: subjects to process: {len(all_todo)} (of {len(rows)})", flush=True)
    done = 0
    for i, subj in enumerate(all_todo):
        ts = time.time()
        for attempt in range(3):
            try:
                extract_subject(subj, P, args.workers, per_dir)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  {subj} attempt {attempt+1} failed: {type(exc).__name__}: {exc}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(2 + attempt * 3)
        done += 1
        el = time.time() - t0
        rate = el / done
        eta = rate * (len(all_todo) - done)
        print(
            f"shard {args.shard} [{i+1}/{len(all_todo)}] {subj} {time.time()-ts:.1f}s elapsed {el/60:.1f}m ETA {eta/60:.1f}m",
            flush=True,
        )

    if args.no_combine:
        return
    missing = [r["subject"] for r in rows if not os.path.exists(os.path.join(per_dir, f"{r['subject']}.npz"))]
    if missing:
        print(f"not all subjects extracted yet ({len(missing)} missing); skipping combined matrices", flush=True)
        return
    combine(args, rows, per_dir, parcel_names)


if __name__ == "__main__":
    main()
