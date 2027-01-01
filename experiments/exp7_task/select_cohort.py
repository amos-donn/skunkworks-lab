"""Experiment 7: select the first ~200 HCP Young Adult subjects with complete
WM task fMRI (2-back/0-back), four resting-state runs, and NIH Toolbox cognition.

Checks S3 key availability with HEAD requests only; nothing large is downloaded.
Writes ``cohort.json`` into the work directory (outside the repository).

Usage:
  python experiments/exp7_task/select_cohort.py --n 200 --work-dir ~/hcp_cache/exp7
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from exp7_common import (
    BUCKET,
    REST_RUNS,
    TASK_RUNS,
    fetch_motion,
    load_behavioral,
    make_client,
    rest_key,
    task_key,
    wm_cope_key,
)


def check_subject(subj: str) -> dict:
    client = make_client(max_pool=4)
    keys = [wm_cope_key(subj)]
    keys += [rest_key(subj, r) for r in REST_RUNS]
    keys += [task_key(subj, r) for r in TASK_RUNS]
    found = {}
    for k in keys:
        try:
            client.head_object(Bucket=BUCKET, Key=k)
            found[k] = True
        except Exception:  # noqa: BLE001
            found[k] = False
    ok = all(found.values())
    motion = None
    if ok:
        try:
            motion = fetch_motion(client, subj)
        except Exception:  # noqa: BLE001
            ok = False
    return {"subject": subj, "ok": bool(ok), "motion": motion}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--work-dir", default=os.path.expanduser("~/hcp_cache/exp7"))
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)

    t0 = time.time()
    df = load_behavioral()
    cols = ["CogTotalComp_AgeAdj", "CogFluidComp_AgeAdj", "CogCrystalComp_AgeAdj", "age_mid", "sex_m", "WM_Task_Acc", "WM_Task_2bk_Acc", "WM_Task_0bk_Acc"]
    d = df[df["CogTotalComp_AgeAdj"].notna()].copy()
    print(f"behavioral rows with CogTotalComp_AgeAdj: {len(d)} (of {len(df)})", flush=True)
    subs = sorted(d.index.astype(str).tolist())

    results = []
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        for i, r in enumerate(ex.map(check_subject, subs)):
            results.append(r)
            if (i + 1) % 100 == 0:
                print(f"checked {i+1}/{len(subs)} ({time.time()-t0:.0f}s), complete {sum(x['ok'] for x in results)}", flush=True)
    complete = [r for r in results if r["ok"]]
    print(f"complete subjects (WM cope11 + 4 rest + 2 task dtseries + 6 motion): {len(complete)} / {len(subs)}", flush=True)
    # availability breakdown
    print(f"elapsed {time.time()-t0:.0f}s", flush=True)

    complete.sort(key=lambda r: r["subject"])
    chosen = complete[: args.n]
    if len(chosen) < args.n:
        raise SystemExit(f"only {len(chosen)} complete subjects, wanted {args.n}")

    rows = []
    for r in chosen:
        s = r["subject"]
        rows.append(
            {
                "subject": s,
                "y_total": float(d.loc[s, "CogTotalComp_AgeAdj"]),
                "y_fluid": None if np.isnan(d.loc[s, "CogFluidComp_AgeAdj"]) else float(d.loc[s, "CogFluidComp_AgeAdj"]),
                "y_crystal": None if np.isnan(d.loc[s, "CogCrystalComp_AgeAdj"]) else float(d.loc[s, "CogCrystalComp_AgeAdj"]),
                "age": float(d.loc[s, "age_mid"]),
                "sex": float(d.loc[s, "sex_m"]),
                "wm_acc": None if np.isnan(d.loc[s, "WM_Task_Acc"]) else float(d.loc[s, "WM_Task_Acc"]),
                "wm_2bk_acc": None if np.isnan(d.loc[s, "WM_Task_2bk_Acc"]) else float(d.loc[s, "WM_Task_2bk_Acc"]),
                "wm_0bk_acc": None if np.isnan(d.loc[s, "WM_Task_0bk_Acc"]) else float(d.loc[s, "WM_Task_0bk_Acc"]),
                **{k: float(v) for k, v in r["motion"].items()},
            }
        )
    out = {
        "n_requested": args.n,
        "n_selected": len(rows),
        "n_behavioral_with_cognition": len(subs),
        "n_complete_imaging_motion": len(complete),
        "selection_rule": "sorted by HCP subject id; first N with WM cope11, 4 cleaned MSMAll rest runs, 2 MSMAll WM task runs and 6 motion files, plus CogTotalComp_AgeAdj",
        "elapsed_s": round(time.time() - t0, 1),
        "subjects": rows,
    }
    p = os.path.join(args.work_dir, "cohort.json")
    with open(p, "w") as f:
        json.dump(out, f)
    print(f"wrote {p}: n={len(rows)}", flush=True)
    y = np.array([r["y_total"] for r in rows])
    print(f"y_total mean={y.mean():.2f} sd={y.std():.2f} min={y.min():.2f} max={y.max():.2f}", flush=True)
    print(f"age mean={np.mean([r['age'] for r in rows]):.1f}; male={np.mean([r['sex'] for r in rows]):.2f}", flush=True)
    print(f"motion task mean={np.mean([r['motion_task'] for r in rows]):.4f}; rest mean={np.mean([r['motion_rest'] for r in rows]):.4f}", flush=True)
    print("first 10 subjects:", [r["subject"] for r in rows[:10]], flush=True)


if __name__ == "__main__":
    main()
