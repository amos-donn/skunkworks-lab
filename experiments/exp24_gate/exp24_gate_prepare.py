"""Prepare Experiment 24 resting-state edges at Schaefer-400 (and validate 200).

Streams the four cleaned MSMAll ICA-FIX resting runs from HCP open-access S3
once per subject and keeps only small reduced edge vectors:
  - Schaefer-200 upper triangle (19,900 edges) for validation against exp20;
  - Schaefer-400 upper triangle (79,800 edges) for the CPM builder.
No raw images or time series are written to disk.  Output metadata contains
aggregate counts and validation differences only (no subject IDs).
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

import numpy as np
import scipy.sparse as sp

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task", "exp24_gate",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))
sys.path.insert(0, str(_HERE))

import exp20_prepare as e20p  # noqa: E402
from exp11_common import EXP11_DIR  # noqa: E402
from exp13_contrasts_common import load_exp13_cohort  # noqa: E402
from exp20_common import load_exact_rest  # noqa: E402

CACHE = os.path.expanduser("~/hcp_cache/exp24_gate")
SUBJ_DIR = os.path.join(CACHE, "rest_subject")
RAW400 = os.path.join(CACHE, "X_rest_exact_schaefer400_raw.npy")
ROWZ400 = os.path.join(CACHE, "X_rest_exact_schaefer400_rowz.npy")
META = os.path.join(CACHE, "prepare_meta.json")
N_CORT = 59412
N200 = 200
N400 = 400
N_EDGES200 = N200 * (N200 - 1) // 2
N_EDGES400 = N400 * (N400 - 1) // 2
TRI200 = np.triu_indices(N200, 1)
TRI400 = np.triu_indices(N400, 1)
CHUNK_ROWS = 6000
CHUNK_THREADS = 4
_RUNS = list(e20p.REST_RUNS)


def rowz(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    mu = a.mean(axis=1, keepdims=True)
    sd = a.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = ((a - mu) / sd).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite row-z matrix")
    return out


def stream_p(subj: str, run: str, Pboth):
    """Stream cortical grayordinates once and reduce to 200+400 parcel series."""
    key, vox_offset, T = e20p.run_header(subj, run)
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
        s3 = e20p.tls3()
        last = None
        for attempt in range(4):
            try:
                d = s3.get_object(Bucket=e20p.BUCKET, Key=key, Range=f"bytes={s}-{e}")["Body"].read()
                if len(d) != (v1 - v0) * row_bytes:
                    raise RuntimeError(f"short range read {len(d)} != {(v1 - v0) * row_bytes}")
                return i, v0, v1, d
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"S3 range read failed for {subj} {run}: {last}")

    ts = np.zeros((Pboth.shape[0], T), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=CHUNK_THREADS) as ex:
        for i, v0, v1, d in ex.map(get_chunk, jobs):
            arr = np.frombuffer(d, dtype="<f4").reshape(v1 - v0, T)
            ts += np.asarray(Pboth[:, v0:v1] @ arr, dtype=np.float64)
    if not np.isfinite(ts).all():
        raise RuntimeError(f"non-finite parcel time series for {subj} {run}")
    return ts[:N200].T.astype(np.float64), ts[N200:].T.astype(np.float64)


def process_subject(subj: str, Pboth):
    out = os.path.join(SUBJ_DIR, f"{subj}.npz")
    if os.path.exists(out):
        return subj, "skip", 0.0, 4
    t0 = time.time()
    fz200, fz400, used = [], [], []
    for run in _RUNS:
        try:
            ts200, ts400 = stream_p(subj, run, Pboth)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {subj} {run} failed/skipped: {type(exc).__name__}: {exc}", flush=True)
            continue
        fz200.append(e20p.edges_from_ts(ts200, clip=0.9999))
        fz400.append(e20p.edges_from_ts(ts400, clip=0.9999))
        used.append(run)
        del ts200, ts400
    if len(fz200) != len(_RUNS):
        raise RuntimeError(f"subject has {len(fz200)}/{len(_RUNS)} cleaned rest runs")
    m200 = np.mean(np.stack(fz200, axis=0), axis=0)
    m400 = np.mean(np.stack(fz400, axis=0), axis=0)
    e200 = m200[TRI200[0], TRI200[1]].astype(np.float32)
    e400 = m400[TRI400[0], TRI400[1]].astype(np.float32)
    if e200.size != N_EDGES200 or e400.size != N_EDGES400:
        raise RuntimeError("bad edge vector sizes")
    if not (np.isfinite(e200).all() and np.isfinite(e400).all()):
        raise RuntimeError(f"non-finite edges for {subj}")
    tmp = out + ".tmp.npz"
    np.savez_compressed(
        tmp, sch200=e200, sch400=e400, n_runs=np.int32(len(fz200)),
        runs=",".join(used),
    )
    os.replace(tmp, out)
    return subj, f"ok:{len(fz200)}", time.time() - t0, len(fz200)


def extract(workers: int, limit: int = 0):
    os.makedirs(SUBJ_DIR, exist_ok=True)
    P200 = sp.load_npz(os.path.join(EXP11_DIR, "P_schaefer200.npz")).tocsr()
    P400 = sp.load_npz(os.path.join(EXP11_DIR, "P_schaefer400.npz")).tocsr()
    if P200.shape != (N200, N_CORT) or P400.shape != (N400, N_CORT):
        raise RuntimeError("bad parcel matrices")
    Pboth = sp.vstack([P200, P400], format="csr")
    cohort = load_exp13_cohort()
    subs = [str(s) for s in cohort["subjects"]]
    if limit:
        subs = subs[:limit]
    todo = [s for s in subs if not os.path.exists(os.path.join(SUBJ_DIR, f"{s}.npz"))]
    print(f"exp24 rest extract: target {len(subs)} todo {len(todo)} workers {workers}", flush=True)
    if not todo:
        print("all subject rest files exist", flush=True)
        return
    t0 = time.time()
    done = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_subject, s, Pboth): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                subj, status, dt, nr = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors += 1
                done += 1
                print(f"ERROR {s}: {type(exc).__name__}: {exc}", flush=True)
                continue
            done += 1
            if done <= 3 or done == len(todo) or done % 10 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (len(todo) - done) / rate if rate > 0 else 0.0
                print(
                    f"rest [{done}/{len(todo)}] {elapsed:.0f}s {rate:.2f} subj/s "
                    f"eta {eta/60:.1f}min last={subj} {status} {dt:.1f}s errors={errors}",
                    flush=True,
                )
    if errors:
        raise RuntimeError(f"{errors} subject extraction errors; rerun to resume")


def combine(limit: int = 0):
    cohort = load_exp13_cohort()
    subs = [str(s) for s in cohort["subjects"]]
    if limit:
        subs = subs[:limit]
    raw400 = np.empty((len(subs), N_EDGES400), dtype=np.float32)
    raw200 = np.empty((len(subs), N_EDGES200), dtype=np.float32)
    runs = []
    for i, s in enumerate(subs):
        p = os.path.join(SUBJ_DIR, f"{s}.npz")
        if not os.path.exists(p):
            raise RuntimeError(f"missing subject rest file at row {i}; run extract first")
        d = np.load(p)
        if d["sch400"].shape != (N_EDGES400,) or d["sch200"].shape != (N_EDGES200,):
            raise RuntimeError("bad cached rest vector shape")
        raw400[i] = d["sch400"]
        raw200[i] = d["sch200"]
        runs.append(int(d["n_runs"]))
    if not np.isfinite(raw400).all() or not np.isfinite(raw200).all():
        raise RuntimeError("non-finite combined rest matrix")
    if set(runs) != {4}:
        raise RuntimeError(f"unexpected rest run counts {sorted(set(runs))}")
    old200_raw = np.load(os.path.join(os.path.expanduser("~/hcp_cache/exp20"), "X_rest_exact_schaefer200.npy"))
    old200_rowz = load_exact_rest(rowz=True)
    full_validation = bool(len(subs) == len(old200_raw) and len(subs) == 960)
    if full_validation:
        v_raw = float(np.max(np.abs(raw200 - old200_raw)))
        v_rowz = float(np.max(np.abs(rowz(raw200) - old200_rowz)))
    else:
        v_raw = None
        v_rowz = None
    z400 = rowz(raw400)
    np.save(RAW400, raw400)
    np.save(ROWZ400, z400)
    meta = {
        "n": len(subs),
        "edges_200": N_EDGES200,
        "edges_400": N_EDGES400,
        "runs_per_subject": 4,
        "extraction": "four MSMAll ICA-FIX hp2000_clean resting runs streamed once; per-run Pearson r clipped +-0.9999, Fisher z, mean over 4 runs, upper triangle; 400-scale row-z across edges",
        "validation_200_raw_vs_exp20_max_abs": v_raw,
        "validation_200_rowz_vs_exp20_max_abs": v_rowz,
        "validation_full_960": full_validation,
        "validation_ok": bool(full_validation and v_raw < 1e-4 and v_rowz < 1e-4),
        "saved_raw": RAW400,
        "saved_rowz": ROWZ400,
    }
    os.makedirs(CACHE, exist_ok=True)
    tmp = META + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, META)
    print(json.dumps(meta, indent=2), flush=True)
    if not meta["validation_ok"]:
        raise RuntimeError("rest extraction validation failed against exp20 200 edges")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["extract", "combine", "all"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.stage in ("extract", "all"):
        extract(args.workers, args.limit)
    if args.stage in ("combine", "all"):
        combine(args.limit)


if __name__ == "__main__":
    main()
