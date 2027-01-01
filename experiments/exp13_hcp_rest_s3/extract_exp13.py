#!/usr/bin/env python3
"""Experiment 13 extraction: exact S3 MSMAll hp2000_clean resting-state FC.

For each of the 960 Experiment 12 subjects and each of four resting runs:
  - read only the first 59,412 (cortical) grayordinates from the 438 MB
    Atlas_MSMAll_hp2000_clean.dtseries.nii via S3 HTTP Range requests
  - average the cortical time series inside each of the 200 Schaefer parcels
    using the cached Experiment 9/10/12 parcel matrix (same medial-wall fill)
  - Pearson correlation, clip +/-0.9999, Fisher-z
  - average Fisher-z over available runs, keep the 19,900 upper-triangle edges
  - discard raw time series; save only the edge vector and run count
This is the same recipe as Experiment 11, at the Schaefer-200 parcellation
used by Experiment 12, with no extra bandpass filter.

Stages
------
rest        : stream and save exact per-subject rest edge vectors (resumable)
combine     : stack saved edge vectors into X_rest_fc.npy for the 960 subjects
validate    : compare saved vectors with Experiment 12 exact-sample vectors
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from nibabel.nifti2 import Nifti2Header

from exp13_common import (
    BUCKET,
    CACHE,
    EXP12_CACHE,
    N_CORT,
    N_REST_EDGES,
    N_SCHAEFER,
    N_VERTS,
    RUNS,
    TRI_I,
    TRI_J,
    ensure_cache,
    make_s3,
    rest_path,
    schaefer200_labels_and_matrix,
    target_subjects,
)

_S3_LOCK = threading.Lock()
_S3 = None
CHUNK_ROWS = 6000


def tls3():
    global _S3
    if _S3 is None:
        with _S3_LOCK:
            if _S3 is None:
                import boto3
                from botocore.config import Config
                txt = open(os.path.expanduser("~/hcp-s3.txt")).read()
                ak = re.search(r"Access Key:\s*(\S+)", txt).group(1)
                sk = re.search(r"Secret Access Key:\s*(\S+)", txt).group(1)
                _S3 = boto3.client(
                    "s3",
                    aws_access_key_id=ak,
                    aws_secret_access_key=sk,
                    region_name="us-east-1",
                    config=Config(
                        max_pool_connections=64,
                        connect_timeout=10,
                        read_timeout=45,
                        retries={"max_attempts": 4, "mode": "standard"},
                    ),
                )
    return _S3


def parse_header(raw: bytes) -> int:
    if len(raw) < 540:
        raise RuntimeError("short NIfTI header")
    buf = bytearray(raw[:540])
    dt = Nifti2Header.template_dtype
    pix_off = dt.fields["pixdim"][1]
    for i in range(1, 8):
        struct.pack_into("<f", buf, pix_off + 4 * i, 1.0)
    hdr = Nifti2Header.from_fileobj(io.BytesIO(bytes(buf)), check=False)
    return int(hdr["vox_offset"])


def rest_key(subj: str, run: str) -> str:
    base = f"HCP_1200/{subj}/MNINonLinear/Results/{run}"
    return f"{base}/{run}_Atlas_MSMAll_hp2000_clean.dtseries.nii"


def run_header(subj: str, run: str):
    s3 = tls3()
    key = rest_key(subj, run)
    h = s3.head_object(Bucket=BUCKET, Key=key)
    size = int(h["ContentLength"])
    raw = s3.get_object(Bucket=BUCKET, Key=key, Range="bytes=0-1023")["Body"].read()
    vox_offset = parse_header(raw)
    n_data = size - vox_offset
    if n_data <= 0 or n_data % (N_VERTS * 4) != 0:
        raise RuntimeError(f"unexpected CIFTI data size {size} - {vox_offset}")
    T = n_data // (N_VERTS * 4)
    return key, vox_offset, T


def stream_parcel_ts(subj: str, run: str, P):
    """Return (T, 200) float64 parcel-mean time series using cortical Range reads."""
    key, vox_offset, T = run_header(subj, run)
    row_bytes = T * 4
    n_chunks = (N_CORT + CHUNK_ROWS - 1) // CHUNK_ROWS
    jobs = []
    for i in range(n_chunks):
        v0 = i * CHUNK_ROWS
        v1 = min(v0 + CHUNK_ROWS, N_CORT)
        s = vox_offset + v0 * row_bytes
        e = vox_offset + v1 * row_bytes - 1
        jobs.append((i, v0, v1, s, e))

    def get_chunk(job):
        i, v0, v1, s, e = job
        s3 = tls3()
        last = None
        for attempt in range(4):
            try:
                body = s3.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={s}-{e}")["Body"]
                d = body.read()
                if len(d) != (v1 - v0) * row_bytes:
                    raise RuntimeError(f"short range read {len(d)} != {(v1 - v0) * row_bytes}")
                return i, v0, v1, d
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"S3 range read failed for {subj} {run}: {last}")

    ts = np.zeros((N_SCHAEFER, T), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, v0, v1, d in ex.map(get_chunk, jobs):
            arr = np.frombuffer(d, dtype="<f4").reshape(v1 - v0, T)
            ts += np.asarray(P[:, v0:v1] @ arr, dtype=np.float64)
    ts = ts.T
    if not np.isfinite(ts).all():
        raise RuntimeError(f"non-finite parcel time series for {subj} {run}")
    return ts


def process_subject(subj: str, P) -> tuple[str, str, float]:
    out_path = rest_path(subj)
    if os.path.exists(out_path):
        return subj, "skip", 0.0
    t0 = time.time()
    fzs = []
    used = []
    for run in RUNS:
        try:
            ts = stream_parcel_ts(subj, run, P)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {subj} {run} failed/skipped: {type(exc).__name__}: {exc}", flush=True)
            continue
        ts -= ts.mean(axis=0, keepdims=True)
        ts /= np.maximum(ts.std(axis=0, keepdims=True), 1e-8)
        r = np.corrcoef(ts.T)
        r = np.clip(r, -0.9999, 0.9999)
        fzs.append(np.arctanh(r).astype(np.float32))
        used.append(run)
        del ts
    if not fzs:
        return subj, "no_runs", time.time() - t0
    mfz = np.mean(np.stack(fzs, axis=0), axis=0)
    edges = mfz[TRI_I, TRI_J].astype(np.float32)
    if edges.size != N_REST_EDGES:
        raise RuntimeError(f"edge size mismatch: {edges.size}")
    if not np.isfinite(edges).all():
        raise RuntimeError(f"non-finite edges for {subj}")
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        edges=edges,
        n_runs=np.int32(len(fzs)),
        runs=",".join(used),
    )
    os.replace(tmp, out_path)
    return subj, f"ok:{len(fzs)}", time.time() - t0


def stage_rest(workers: int = 8, limit: int = 0, subjects_arg: str = ""):
    ensure_cache()
    P, _ = schaefer200_labels_and_matrix()
    if subjects_arg:
        subs = [s.strip() for s in subjects_arg.split(",") if s.strip()]
    else:
        subs = [str(s) for s in target_subjects()]
        if limit:
            subs = subs[:limit]
    todo = [s for s in subs if not os.path.exists(rest_path(s))]
    print(f"rest exact S3: target {len(subs)} todo {len(todo)} workers {workers}", flush=True)
    if not todo:
        print("rest exact S3: all target subjects already extracted", flush=True)
        return
    t0 = time.time()
    done = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_subject, s, P): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                subj, status, dt = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors += 1
                print(f"REST ERROR {s}: {type(exc).__name__}: {exc}", flush=True)
                continue
            done += 1
            if status.startswith("error") or status == "no_runs":
                errors += 1
            if done % 10 == 0 or done == len(todo):
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (len(todo) - done) / rate if rate > 0 else 0.0
                print(
                    f"rest [{done}/{len(todo)}] {elapsed:.0f}s {rate:.2f} subj/s eta {eta/60:.1f}min "
                    f"last={subj} {status} {dt:.1f}s errors={errors}",
                    flush=True,
                )


def stage_combine():
    ensure_cache()
    subs = [str(s) for s in target_subjects()]
    X = np.zeros((len(subs), N_REST_EDGES), dtype=np.float32)
    nr = np.zeros(len(subs), dtype=np.int32)
    missing = []
    for i, s in enumerate(subs):
        p = rest_path(s)
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = np.load(p)
        edges = d["edges"].astype(np.float32)
        if edges.size != N_REST_EDGES:
            raise RuntimeError(f"edge size mismatch for {s}: {edges.shape}")
        X[i] = edges
        nr[i] = int(d["n_runs"])
    if missing:
        raise RuntimeError(f"missing {len(missing)} target rest files, e.g. {missing[:3]}")
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite rest matrix")
    np.save(os.path.join(CACHE, "X_rest_fc.npy"), X)
    np.save(os.path.join(CACHE, "rest_n_runs.npy"), nr)
    with open(os.path.join(CACHE, "rest_subjects.json"), "w") as f:
        json.dump(
            {
                "subjects": subs,
                "n": len(subs),
                "n_runs": nr.tolist(),
                "selection": "same 960 subjects as Experiment 12",
            },
            f,
        )
    counts = {str(int(k)): int((nr == k).sum()) for k in sorted(set(nr.tolist()))}
    meta = {
        "source": "HCP-YA open-access S3 (hcp-openaccess/HCP_1200), MNINonLinear/Results/rfMRI_REST{1,2}_{LR,RL}/*_Atlas_MSMAll_hp2000_clean.dtseries.nii",
        "pipeline": "four cleaned MSMAll hp2000 runs; cortical parcel means at Schaefer-200 using the cached Experiment 9/10/12 parcel matrix; per-run Pearson correlation clipped to +/-0.9999; Fisher-z; mean Fisher-z across available runs; upper triangle 19,900 edges",
        "bandpass": "none beyond HCP MSMAll ICA-FIX hp2000_clean; no extra 0.009-0.08 Hz bandpass",
        "parcellation": "Schaefer-200 cortical parcels; same P matrix and label-0 fill as Experiment 12",
        "n_subjects": len(subs),
        "n_edges": N_REST_EDGES,
        "run_counts": counts,
        "per_subject": {
            s: {
                "n_runs": int(np.load(rest_path(s))["n_runs"]),
                "runs": str(np.load(rest_path(s))["runs"]),
            }
            for s in subs
        },
    }
    with open(os.path.join(CACHE, "rest_extract_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"combined exact S3 rest: X={X.shape} run_counts={counts}", flush=True)


def stage_validate():
    ensure_cache()
    rows = []
    for p in sorted(Path(os.path.join(EXP12_CACHE, "exact_sample")).glob("*.npz")):
        sub = p.stem
        q = rest_path(sub)
        if not os.path.exists(q):
            continue
        a = np.load(p)["edges"].astype(float)
        b = np.load(q)["edges"].astype(float)
        if a.size != b.size:
            continue
        rows.append(
            {
                "subject": sub,
                "edge_pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 8),
                "max_abs_diff": round(float(np.max(np.abs(a - b))), 8),
                "mean_abs_diff": round(float(np.mean(np.abs(a - b))), 8),
                "mean_edge_exact_sample": round(float(a.mean()), 6),
                "mean_edge_exp13": round(float(b.mean()), 6),
                "n_runs": int(np.load(q)["n_runs"]),
            }
        )
    print(json.dumps(rows, indent=2), flush=True)
    with open(os.path.join(CACHE, "validation_vs_exp12_exact_sample.json"), "w") as f:
        json.dump(rows, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["rest", "combine", "validate", "all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subjects", default="", help="comma-separated subject override for validation")
    args = ap.parse_args()
    if args.stage in ("rest", "all"):
        stage_rest(workers=args.workers, limit=args.limit, subjects_arg=args.subjects)
    if args.stage in ("combine", "all"):
        stage_combine()
    if args.stage in ("validate", "all"):
        stage_validate()


if __name__ == "__main__":
    main()
