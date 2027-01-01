"""Prepare corrected Glasser-360 and exact-S3 Schaefer-200 rest features.

Experiment 20, extraction stage.  For each of the 960 all-7-task-complete HCP
subjects, stream the four MSMAll ICA-FIX hp2000_clean resting runs from HCP
open-access S3 once, and reduce the cortical grayordinates to two parcellations
in the same pass:
  - Glasser MMP 1.0 360 parcels via the corrected exp7 parcel_matrix();
  - Schaefer-2018 200 parcels via the cached label-based exp11/13 matrix.
Both use the exp11/12 post-correlation recipe: per-run Pearson r clipped to
+-0.9999, Fisher-z, mean over the four runs, upper triangle.  Only small edge
vectors stay outside git under ~/hcp_cache/exp20/rest_both/.

Usage:
  python experiments/exp20_record_audit/exp20_prepare.py --workers 8
  python experiments/exp20_record_audit/exp20_prepare.py --limit 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import numpy as np
import scipy.sparse as sp
from botocore.config import Config

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in ["exp13_contrasts", "exp13_hcp_rest_s3", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp11_common import EXP11_DIR  # noqa: E402
from exp13_contrasts_common import load_exp13_cohort  # noqa: E402
from exp7_common import (  # noqa: E402
    BUCKET,
    N_VERTS,
    REGION,
    REST_RUNS,
    parse_nifti_header,
    parcel_matrix,
    rest_key,
    s3_credentials,
)

CACHE = os.path.expanduser("~/hcp_cache/exp20")
BOTH_DIR = os.path.join(CACHE, "rest_both")
N_CORT = 59412
N_SCH = 200
TRI_G = np.triu_indices(360, 1)
TRI_S = np.triu_indices(N_SCH, 1)
CHUNK_ROWS = 6000
CHUNK_THREADS = 4
_S3_LOCK = threading.Lock()
_S3 = None


def tls3():
    global _S3
    if _S3 is None:
        with _S3_LOCK:
            if _S3 is None:
                ak, sk = s3_credentials()
                _S3 = boto3.client(
                    "s3",
                    region_name=REGION,
                    aws_access_key_id=ak,
                    aws_secret_access_key=sk,
                    config=Config(
                        retries={"max_attempts": 4, "mode": "standard"},
                        read_timeout=90,
                        connect_timeout=15,
                        max_pool_connections=96,
                    ),
                )
    return _S3


def build_parcel_matrices():
    Pg_full, names = parcel_matrix()
    Pg = Pg_full[:, :N_CORT].tocsr()
    if Pg.shape != (360, N_CORT):
        raise RuntimeError(f"bad corrected Glasser matrix {Pg.shape}")
    # Verify the fixed path: each row must hold the atlas-labelled vertices,
    # not a contiguous block.
    if not np.array_equal(Pg.getrow(0).indices, Pg.getrow(0).indices[np.argsort(Pg.getrow(0).indices)]):
        raise RuntimeError("row indices not sorted")
    Ps = sp.load_npz(os.path.join(EXP11_DIR, "P_schaefer200.npz")).tocsr()
    if Ps.shape != (N_SCH, N_CORT):
        raise RuntimeError(f"bad Schaefer-200 matrix {Ps.shape}")
    Pboth = sp.vstack([Pg, Ps], format="csr")
    return Pg, Ps, Pboth, names


def run_header(subj: str, run: str):
    key = rest_key(subj, run)
    s3 = tls3()
    h = s3.head_object(Bucket=BUCKET, Key=key)
    size = int(h["ContentLength"])
    raw = s3.get_object(Bucket=BUCKET, Key=key, Range="bytes=0-1023")["Body"].read()
    vox_offset = parse_nifti_header(raw)[0]
    n_data = size - vox_offset
    if n_data <= 0 or n_data % (N_VERTS * 4) != 0:
        raise RuntimeError(f"unexpected CIFTI data size {key}: {size} - {vox_offset}")
    return key, vox_offset, n_data // (N_VERTS * 4)


def stream_both(subj: str, run: str, Pboth):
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
                d = s3.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={s}-{e}")["Body"].read()
                if len(d) != (v1 - v0) * row_bytes:
                    raise RuntimeError(f"short range read {len(d)} != {(v1 - v0) * row_bytes}")
                return i, v0, v1, d
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"S3 range read failed for {subj} {run}: {last}")

    ts = np.zeros((560, T), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=CHUNK_THREADS) as ex:
        for i, v0, v1, d in ex.map(get_chunk, jobs):
            arr = np.frombuffer(d, dtype="<f4").reshape(v1 - v0, T)
            ts += np.asarray(Pboth[:, v0:v1] @ arr, dtype=np.float64)
    if not np.isfinite(ts).all():
        raise RuntimeError(f"non-finite parcel time series for {subj} {run}")
    return ts[:360].T.astype(np.float64), ts[360:].T.astype(np.float64)


def edges_from_ts(ts, clip=0.9999):
    ts = np.asarray(ts, dtype=np.float64)
    ts = ts - ts.mean(axis=0, keepdims=True)
    ts /= np.maximum(ts.std(axis=0, keepdims=True), 1e-8)
    r = np.corrcoef(ts.T)
    r = np.clip(r, -clip, clip)
    return np.arctanh(r).astype(np.float32)


def process_subject(subj: str, Pboth):
    out = os.path.join(BOTH_DIR, f"{subj}.npz")
    if os.path.exists(out):
        return subj, "skip", 0.0, 4
    t0 = time.time()
    fz_g, fz_s = [], []
    used = []
    for run in REST_RUNS:
        try:
            tsg, tss = stream_both(subj, run, Pboth)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {subj} {run} skipped: {type(exc).__name__}: {exc}", flush=True)
            continue
        # exp8 rest recipe (clip 0.999999) and exp13 recipe (clip 0.9999)
        fz_g.append(edges_from_ts(tsg, clip=0.999999))
        fz_s.append(edges_from_ts(tss, clip=0.9999))
        used.append(run)
        del tsg, tss
    if not fz_g:
        return subj, "no_runs", time.time() - t0, 0
    mg = np.mean(np.stack(fz_g, axis=0), axis=0)
    ms = np.mean(np.stack(fz_s, axis=0), axis=0)
    eg = mg[TRI_G[0], TRI_G[1]].astype(np.float32)
    es = ms[TRI_S[0], TRI_S[1]].astype(np.float32)
    if eg.size != 64620 or es.size != 19900 or not (np.isfinite(eg).all() and np.isfinite(es).all()):
        raise RuntimeError(f"bad edges for {subj}")
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, gla=eg, sch=es, n_runs=np.int32(len(fz_g)), runs=",".join(used))
    os.replace(tmp, out)
    return subj, f"ok:{len(fz_g)}", time.time() - t0, len(fz_g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(BOTH_DIR, exist_ok=True)
    Pg, Ps, Pboth, names = build_parcel_matrices()
    cohort = load_exp13_cohort()
    subs = [str(s) for s in cohort["subjects"]]
    if args.limit:
        subs = subs[: args.limit]
    todo = [s for s in subs if not os.path.exists(os.path.join(BOTH_DIR, f"{s}.npz"))]
    print(f"exp20 rest extraction: target {len(subs)} todo {len(todo)} workers {args.workers}", flush=True)
    t0 = time.time()
    done = 0
    errs = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_subject, s, Pboth): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                subj, status, dt, nr = fut.result()
            except Exception as exc:  # noqa: BLE001
                errs += 1
                done += 1
                print(f"ERROR {s}: {type(exc).__name__}: {exc}", flush=True)
                continue
            done += 1
            if status == "no_runs":
                errs += 1
            if done % 10 == 0 or done == len(todo) or done <= 4:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed else 0.0
                eta = (len(todo) - done) / rate if rate else 0.0
                print(
                    f"rest [{done}/{len(todo)}] {elapsed:.0f}s {rate:.2f} subj/s eta {eta/60:.1f}min "
                    f"last={subj} {status} {dt:.1f}s errors={errs}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
