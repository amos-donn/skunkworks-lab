#!/usr/bin/env python3
"""Experiment 12 extraction: task activation, rest FC, structural MRI.

Stages
------
prepare : build the Schaefer-200 parcel matrix and reference labels
tasks   : 7 task families x 1,079 rest subjects (level-2 MSMAll cope maps + task motion)
struct  : structural MRI for the all-7-task-complete subjects (Schaefer-200 recipe)
rest    : parse the public LLNL/UCSD HCP-YA Schaefer-200 resting-state connectomes
          (four runs), apply Experiment 11 edge treatment (clip +/-0.9999, Fisher-z,
          average Fisher-z across runs, upper triangle), for the task-complete set
exact_sample : optional validation: exact S3 dtseries extraction for a few subjects

Raw files are streamed and discarded. Only small per-subject arrays remain in
~/hcp_cache/exp12 (outside git).
"""
from __future__ import annotations

import argparse
import bz2
import json
import os
import re
import tarfile
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np

from exp12_common import (
    BUCKET,
    CACHE,
    EXP10_CACHE,
    N_REST_EDGES,
    N_SCHAEFER,
    N_STRUCT,
    N_TASKS,
    REST_ARCHIVE_URL,
    REST_SOURCE_ARCHIVE,
    STRUCT_BLOCKS,
    TASKS,
    TRI_I,
    TRI_J,
    ensure_cache,
    load_rest_meta,
    make_s3,
    parse_struct_subject,
    parse_task_subject,
    rest_path,
    schaefer200_labels_and_matrix,
    struct_path,
    task_path,
)

_TL = threading.local()
RUN_NAMES = ["REST1_LR", "REST1_RL", "REST2_LR", "REST2_RL"]


def tls3():
    if not hasattr(_TL, "s3"):
        _TL.s3 = make_s3(max_pool=4)
    return _TL.s3


def stages_prepare():
    ensure_cache()
    P, labels = schaefer200_labels_and_matrix()
    meta = load_rest_meta()
    print(f"prepare: P_schaefer={P.shape} labels={labels.shape} rest_subjects={len(meta['subject'])}", flush=True)


def run_tasks(workers: int = 24):
    ensure_cache()
    P, _ = schaefer200_labels_and_matrix()
    meta = load_rest_meta()
    subs = [str(s) for s in meta["subject"]]
    todo = [s for s in subs if not os.path.exists(task_path(s))]
    print(f"tasks: total {len(subs)} todo {len(todo)} workers {workers}", flush=True)

    def work(subj):
        try:
            r = parse_task_subject(subj, P, tls3())
            return subj, "skip" if r.get("skipped") else f"ok:{r.get('n_ok')}"
        except Exception as e:  # noqa: BLE001
            return subj, f"error:{type(e).__name__}:{e}"

    t0 = time.time()
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (subj, status) in enumerate(ex.map(work, todo), 1):
                if status.startswith("error"):
                    print(f"TASK ERROR {subj}: {status}", flush=True)
                if i % 100 == 0 or i == len(todo):
                    print(f"tasks [{i}/{len(todo)}] {time.time()-t0:.1f}s", flush=True)

    X = np.zeros((len(subs), N_TASKS, N_SCHAEFER), dtype=np.float32)
    ok = np.zeros((len(subs), N_TASKS), dtype=bool)
    motion = np.full((len(subs), N_TASKS), np.nan, dtype=np.float32)
    missing = []
    for i, s in enumerate(subs):
        p = task_path(s)
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = np.load(p)
        X[i] = d["X"]
        ok[i] = d["ok"].astype(bool)
        motion[i] = d["motion"]
    np.save(os.path.join(CACHE, "X_tasks_schaefer.npy"), X)
    np.save(os.path.join(CACHE, "task_ok.npy"), ok)
    np.save(os.path.join(CACHE, "motion_tasks.npy"), motion)
    complete = np.all(ok, axis=1)
    info = {
        "rest_subjects": int(len(subs)),
        "complete_tasks": TASKS,
        "available": {t: int(ok[:, i].sum()) for i, t in enumerate(TASKS)},
        "all_task_complete_n": int(complete.sum()),
        "all_task_complete_subjects": [str(s) for s in np.asarray(subs)[complete]],
        "complete_rest_subject_set": int(np.all([s in set(meta["subject"].tolist()) for s in np.asarray(subs)[complete]])),
        "missing_task_files": len(missing),
        "task_motion_source": "mean relative RMS over LR and RL task runs",
    }
    with open(os.path.join(CACHE, "tasks.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"tasks combined: {X.shape} available={info['available']} complete={info['all_task_complete_n']} missing_files={len(missing)}", flush=True)


def run_struct(workers: int = 24):
    ensure_cache()
    P, labels = schaefer200_labels_and_matrix()
    meta = load_rest_meta()
    subs = [str(s) for s in meta["subject"]]
    info = json.load(open(os.path.join(CACHE, "tasks.json")))
    complete_set = set(info["all_task_complete_subjects"])
    target = [s for s in subs if s in complete_set]
    todo = [s for s in target if not os.path.exists(struct_path(s))]
    print(f"struct: target {len(target)} todo {len(todo)} workers {workers}", flush=True)

    def work(subj):
        try:
            r = parse_struct_subject(subj, P, labels, tls3())
            return subj, "skip" if r.get("skipped") else "ok"
        except Exception as e:  # noqa: BLE001
            return subj, f"error:{type(e).__name__}:{e}"

    t0 = time.time()
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (subj, status) in enumerate(ex.map(work, todo), 1):
                if status.startswith("error"):
                    print(f"STRUCT ERROR {subj}: {status}", flush=True)
                if i % 100 == 0 or i == len(todo):
                    print(f"struct [{i}/{len(todo)}] {time.time()-t0:.1f}s", flush=True)

    X = np.zeros((len(target), N_STRUCT), dtype=np.float32)
    missing = []
    for i, s in enumerate(target):
        p = struct_path(s)
        if not os.path.exists(p):
            missing.append(s)
            continue
        X[i] = np.load(p)["struct"]
    np.save(os.path.join(CACHE, "X_struct_schaefer.npy"), X)
    with open(os.path.join(CACHE, "struct.json"), "w") as f:
        json.dump(
            {
                "n_target": len(target),
                "n_complete": int(len(target) - len(missing)),
                "missing": len(missing),
                "subjects": target,
                "n_features": N_STRUCT,
                "blocks": [{"name": n, "start": a, "end": b} for n, a, b in STRUCT_BLOCKS],
                "recipe": "Schaefer-200 cortical thickness + midthickness surface area + T1w/T2w myelin (3 x 200) + 17 FreeSurfer aseg subcortical volumes; Exp 8 structural recipe remapped to Schaefer-200 parcels",
                "source": "HCP-YA MSMAll 32k_fs_LR dscalar/surface and T1w aseg.stats",
            },
            f,
            indent=2,
        )
    print(f"struct combined: {X.shape} missing={len(missing)}", flush=True)


def _parse_rest_matrix(txt: str) -> np.ndarray:
    arr = np.fromstring(txt, dtype=np.float32, sep=" ")
    if arr.size != 214 * 214:
        raise RuntimeError(f"unexpected connectome size {arr.size} values")
    return arr.reshape(214, 214)


def run_rest(workers: int = 4, archive: str = REST_SOURCE_ARCHIVE):
    ensure_cache()
    meta = load_rest_meta()
    info = json.load(open(os.path.join(CACHE, "tasks.json")))
    target = set(info["all_task_complete_subjects"])
    print(f"rest: target {len(target)} archive {archive} exists={os.path.exists(archive)}", flush=True)
    if not os.path.exists(archive):
        raise SystemExit(
            f"Missing rest archive {archive}. Download from {REST_ARCHIVE_URL} (2.5 GB) first."
        )
    # accumulator per subject: sum of Fisher-z matrices and run count
    acc = {}
    runs_seen = {}
    pat = re.compile(r"^connectomes_200/(\d+)/(\d+)_(rfMRI_REST[12]_(?:LR|RL))_200$")
    t0 = time.time()
    n_files = 0
    n_target_files = 0
    skipped_files = 0
    # Stream the compressed archive; parse only rest files for target subjects.
    with bz2.open(archive, "rb") as bz:
        with tarfile.open(fileobj=bz, mode="r|") as tf:
            for member in tf:
                m = pat.match(member.name)
                if not m:
                    continue
                subj = m.group(2)
                run = m.group(3)
                if subj not in target:
                    skipped_files += 1
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                txt = f.read().decode("utf-8", errors="replace")
                try:
                    arr = _parse_rest_matrix(txt)
                except Exception as e:  # noqa: BLE001
                    print(f"REST ERROR {subj} {run}: {e}", flush=True)
                    continue
                n_files += 1
                n_target_files += 1
                # First 200 parcels are cortical Schaefer-200; last 14 are subcortical.
                r = arr[:N_SCHAEFER, :N_SCHAEFER].astype(np.float32)
                if not np.isfinite(r).all():
                    print(f"REST ERROR {subj} {run}: non-finite", flush=True)
                    continue
                r = np.clip(r, -0.9999, 0.9999)
                fz = np.arctanh(r).astype(np.float32)
                if subj not in acc:
                    acc[subj] = fz.copy()
                    runs_seen[subj] = [run]
                else:
                    acc[subj] += fz
                    runs_seen[subj].append(run)
                if n_target_files % 200 == 0:
                    print(f"rest [{n_target_files}] subjects={len(acc)} {time.time()-t0:.1f}s", flush=True)
    print(f"rest stream done: target_rest_files={n_target_files} subjects={len(acc)} skipped_non_target_rest={skipped_files} {time.time()-t0:.1f}s", flush=True)
    if len(acc) != len(target):
        missing = sorted(target - set(acc))
        raise RuntimeError(f"missing rest matrices for {len(missing)} target subjects: {missing[:5]}")
    # Average Fisher-z over all available runs and save per-subject upper triangle.
    summary = {}
    n_runs_list = []
    for i, subj in enumerate(sorted(target)):
        runs = runs_seen[subj]
        mean_fz = acc[subj] / float(len(runs))
        edges = mean_fz[TRI_I, TRI_J].astype(np.float32)
        if edges.size != N_REST_EDGES:
            raise RuntimeError("edge size mismatch")
        np.savez_compressed(rest_path(subj), edges=edges, n_runs=np.int32(len(runs)), runs=",".join(sorted(runs)))
        summary[subj] = {"n_runs": len(runs), "runs": sorted(runs)}
        n_runs_list.append(len(runs))
    with open(os.path.join(CACHE, "rest_extract_meta.json"), "w") as f:
        json.dump(
            {
                "source": "LLNL/UCSD Derived Products from HCP-YA fMRI: Connectomes for Schaefer parcellation 200 resolution (non-GSR), https://doi.org/10.6075/J0C24WMW",
                "archive": os.path.basename(archive),
                "archive_url": REST_ARCHIVE_URL,
                "parcellation": "Schaefer-200 cortical parcels (first 200 rows/cols of the 214x214 release matrix; last 14 are subcortical regions and are not used)",
                "edge_treatment": "per-run Pearson r clipped to +/-0.9999, Fisher-z arctanh, average Fisher-z over available runs, upper triangle 19,900 edges; same post-correlation edge treatment as Experiment 11",
                "preprocessing_caveat": "The public release adds a 0.009-0.08 Hz bandpass filter and uses HCP MSMAll ICA-FIX resting-state data; Experiment 11 used HCP MSMAll ICA-FIX hp2000_clean without an extra bandpass filter. This difference is reported as a limitation.",
                "n_subjects": len(acc),
                "run_counts": {str(k): int(sum(x == k for x in n_runs_list)) for k in sorted(set(n_runs_list))},
                "per_subject": summary,
            },
            f,
            indent=2,
        )
    print(f"rest saved: {len(acc)} subjects, run counts { {k: sum(x==k for x in n_runs_list) for k in sorted(set(n_runs_list))} }", flush=True)


def combine_rest():
    meta = load_rest_meta()
    subs = [str(s) for s in meta["subject"]]
    info = json.load(open(os.path.join(CACHE, "tasks.json")))
    target = [s for s in subs if s in set(info["all_task_complete_subjects"])]
    X = np.zeros((len(target), N_REST_EDGES), dtype=np.float32)
    nr = np.zeros(len(target), dtype=np.int32)
    for i, s in enumerate(target):
        d = np.load(rest_path(s))
        X[i] = d["edges"]
        nr[i] = int(d["n_runs"])
    np.save(os.path.join(CACHE, "X_rest_fc.npy"), X)
    np.save(os.path.join(CACHE, "rest_n_runs.npy"), nr)
    with open(os.path.join(CACHE, "rest_subjects.json"), "w") as f:
        json.dump({"subjects": target, "n": len(target), "n_runs": nr.tolist()}, f)
    print(f"rest combined: X={X.shape} run_counts={np.unique(nr, return_counts=True)}", flush=True)


def exact_sample(subjects: list[str], workers: int = 2):
    """Validation only: exact S3 MSMAll hp2000_clean extraction at Schaefer-200."""
    P, _ = schaefer200_labels_and_matrix()
    os.makedirs(os.path.join(CACHE, "exact_sample"), exist_ok=True)
    runs = ["rfMRI_REST1_LR", "rfMRI_REST1_RL", "rfMRI_REST2_LR", "rfMRI_REST2_RL"]
    tmp_root = os.path.join(CACHE, "tmp_rest")
    os.makedirs(tmp_root, exist_ok=True)

    def one(subj):
        t0 = time.time()
        s3 = make_s3(max_pool=4)
        fzs = []
        tmpdir = tempfile.mkdtemp(prefix=f"exact_{subj}_", dir=tmp_root)
        try:
            for run in runs:
                key = f"HCP_1200/{subj}/MNINonLinear/Results/{run}/{run}_Atlas_MSMAll_hp2000_clean.dtseries.nii"
                local = os.path.join(tmpdir, "run.dtseries.nii")
                try:
                    body = s3.get_object(Bucket=BUCKET, Key=key)["Body"]
                    with open(local, "wb") as fh:
                        while True:
                            chunk = body.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            fh.write(chunk)
                except Exception as e:  # noqa: BLE001
                    print(f"exact {subj} {run} missing: {e}", flush=True)
                    continue
                img = nib.load(local)
                data = np.asanyarray(img.dataobj)
                cort = data[:, :59412]
                ts = np.asarray(P @ cort.T).T  # (time, 200)
                ts -= ts.mean(axis=0, keepdims=True)
                ts /= np.maximum(ts.std(axis=0, keepdims=True), 1e-8)
                r = np.corrcoef(ts.T)
                r = np.clip(r, -0.9999, 0.9999)
                fzs.append(np.arctanh(r).astype(np.float32))
                del data, img, cort, ts
                if os.path.exists(local):
                    os.remove(local)
            if not fzs:
                return subj, "no_runs"
            mfz = np.mean(np.stack(fzs), axis=0)
            edges = mfz[TRI_I, TRI_J].astype(np.float32)
            np.savez_compressed(
                os.path.join(CACHE, "exact_sample", f"{subj}.npz"),
                edges=edges,
                n_runs=np.int32(len(fzs)),
            )
            return subj, f"ok:{len(fzs)} {time.time()-t0:.1f}s"
        finally:
            for f in os.listdir(tmpdir):
                os.remove(os.path.join(tmpdir, f))
            os.rmdir(tmpdir)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for subj, status in ex.map(one, subjects):
            print(f"exact sample {subj}: {status}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prepare", "tasks", "struct", "rest", "combine_rest", "exact_sample", "all"])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--subjects", default="", help="comma-separated subjects for exact_sample")
    ap.add_argument("--archive", default=REST_SOURCE_ARCHIVE)
    args = ap.parse_args()
    if args.stage in ("prepare", "all"):
        stages_prepare()
    if args.stage in ("tasks", "all"):
        run_tasks(args.workers)
    if args.stage in ("struct", "all"):
        run_struct(args.workers)
    if args.stage in ("rest", "all"):
        run_rest(workers=4, archive=args.archive)
        combine_rest()
    if args.stage == "combine_rest":
        combine_rest()
    if args.stage == "exact_sample":
        exact_sample([s.strip() for s in args.subjects.split(",") if s.strip()])


if __name__ == "__main__":
    main()
