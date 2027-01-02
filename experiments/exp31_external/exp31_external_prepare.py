"""Experiment 31 external transfer test on OpenNeuro ds002785 (AOMIC-PIOP1).

Target: Raven's Standard Progressive Matrices raw score (`raven_score`, continuous,
named intelligence total; NOT full-scale IQ, so this is a transfer test only).

Task-only. Cheapest gate-clearing pair from the metadata audit:
emomatching + workingmemory (both acq-seq). fMRIPrep fsaverage5 surface BOLD
(gifti L+R) + confounds TSV + raw BIDS events TSV.

Per subject:
  * parcel time series on Schaefer-2018 7-network surface parcels at 200 and
    1000 (fsaverage5 annotations from CBIG), left+right hemispheres
  * task runs: HRF-convolved event-condition GLM + motion/trend nuisance on
    parcel time series; contrast = mean beta across all modelled event
    conditions with >=3 trials (task > implicit baseline); mean FD; ncond
Parts are saved per subject (parts/sub-XXXX.npz) so a stop loses nothing.
Age/sex missing (7 subjects in the pair) are stored as NaN and handled later
with the pre-specified HCP-mean covariate rule.
"""
from __future__ import annotations

import csv
import io
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import gamma

import nibabel as nib

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent

S3 = "https://s3.amazonaws.com/openneuro.org/"
DS = "ds002785"
DS_NAME = "AOMIC-PIOP1"
TARGET_COL = "raven_score"
TARGET_DESC = "Raven's Standard Progressive Matrices raw score (raven_score; named intelligence total, not full-scale IQ)"
EXP31_DIR = os.path.expanduser("~/hcp_cache/exp31_external")
TEMPLATE_DIR = os.path.expanduser("~/hcp_cache/exp28_external/templates")
PARTS_DIR = os.path.join(EXP31_DIR, "parts")
RAW_TMP = os.path.join(EXP31_DIR, "raw_tmp")
for _d in [EXP31_DIR, PARTS_DIR, RAW_TMP]:
    os.makedirs(_d, exist_ok=True)

TASKS = ["emomatching", "workingmemory"]
ACQ = {"emomatching": "seq", "workingmemory": "seq"}
TR_FALLBACK = 2.0
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def fetch(url: str, timeout: int = 120, retries: int = 3) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/exp31"})
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.5 + k)
    raise last  # type: ignore[misc]


def download_file(url: str, dest: str, timeout: int = 600) -> None:
    out = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/exp31"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(out, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(out, dest)


def _s3_list(prefix: str):
    out = []
    token = None
    while True:
        url = "https://s3.amazonaws.com/openneuro.org/?list-type=2&prefix=" + urllib.parse.quote(prefix)
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        x = ET.fromstring(fetch(url, timeout=90))
        for c in x.findall("s3:Contents", NS):
            out.append(c.find("s3:Key", NS).text)
        t = x.find("s3:IsTruncated", NS)
        if t is not None and t.text == "true":
            token = x.find("s3:NextContinuationToken", NS).text
        else:
            break
    return out


def load_participants() -> list[dict]:
    p = os.path.join(EXP31_DIR, "participants.tsv")
    if not os.path.exists(p):
        open(p, "wb").write(fetch(S3 + DS + "/participants.tsv"))
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _num(v: str):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except Exception:  # noqa: BLE001
        return None


def build_manifest() -> tuple[list[dict], dict]:
    """List S3 once and build per-subject run manifests (no image downloads)."""
    keys = _s3_list(f"{DS}/derivatives/fmriprep/")
    idx = {k: True for k in keys if "/func/" in k}
    part_rows = load_participants()
    subjects = sorted({r["participant_id"] for r in part_rows})

    ev_keys = [f"{DS}/{s}/func/{s}_task-{t}_acq-{ACQ[t]}_events.tsv" for s in subjects for t in TASKS]

    def _head(k: str) -> bool:
        try:
            req = urllib.request.Request(S3 + k, method="HEAD", headers={"User-Agent": "skunkworks-lab/exp31"})
            urllib.request.urlopen(req, timeout=30).read()
            return True
        except Exception:  # noqa: BLE001
            return False

    raw_events: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=16) as tex:
        for k, ok in zip(ev_keys, tex.map(_head, ev_keys)):
            raw_events[k] = ok

    usable, skipped = [], {}
    for sub in subjects:
        r = next(x for x in part_rows if x["participant_id"] == sub)
        y = _num(r.get(TARGET_COL, ""))
        if y is None:
            skipped[sub] = "no_raven"
            continue
        age = _num(r.get("age", ""))
        sex_raw = str(r.get("sex", "")).strip().lower()
        sex = 1.0 if sex_raw in ("m", "male", "1") else (0.0 if sex_raw in ("f", "female", "0") else None)
        runs = {}
        ok = True
        for task in TASKS:
            base = f"{DS}/derivatives/fmriprep/{sub}/func/{sub}_task-{task}_acq-{ACQ[task]}"
            gl = base + "_space-fsaverage5_hemi-L.func.gii"
            gr = base + "_space-fsaverage5_hemi-R.func.gii"
            cf = base + "_desc-confounds_regressors.tsv"
            ev_key = f"{DS}/{sub}/func/{sub}_task-{task}_acq-{ACQ[task]}_events.tsv"
            if gl not in idx or gr not in idx or cf not in idx or not raw_events.get(ev_key, False):
                ok = False
                break
            runs[task] = {"gifti_l": gl, "gifti_r": gr, "confounds": cf, "events": ev_key}
        if not ok:
            skipped[sub] = "missing_run_or_events"
            continue
        usable.append({"subject": sub, "y": y, "age": age, "sex": sex, "runs": runs})
    return usable, skipped


def get_tr() -> float:
    p = os.path.join(EXP31_DIR, "tr.json")
    if os.path.exists(p):
        return float(json.load(open(p))["TR"])
    tr = TR_FALLBACK
    try:
        raw = json.loads(fetch(S3 + f"{DS}/sub-0001/func/sub-0001_task-emomatching_acq-seq_bold.json"))
        tr = float(raw.get("RepetitionTime", TR_FALLBACK))
    except Exception:  # noqa: BLE001
        pass
    json.dump({"TR": tr}, open(p, "w"))
    return tr


def parcel_matrix(n_parcels: int):
    """Sparse (n_parcels x 20484) parcel-mean matrix from fsaverage5 annotations."""
    mats, counts = [], []
    nh = n_parcels // 2
    for hi, hemi in enumerate(["lh", "rh"]):
        fn = os.path.join(TEMPLATE_DIR, f"{hemi}.Schaefer2018_{n_parcels}Parcels_7Networks_order.annot")
        labels, _, _ = nib.freesurfer.io.read_annot(fn)
        labels = np.asarray(labels)
        m = sparse.lil_matrix((n_parcels, labels.size), dtype=np.float32)
        for p in range(1, nh + 1):
            idxs = np.where(labels == p)[0]
            if idxs.size == 0:
                continue
            m[hi * nh + (p - 1), idxs] = 1.0 / idxs.size
        mats.append(m.tocsr())
        counts.append(int((labels > 0).sum()))
    return sparse.hstack(mats, format="csr"), np.array(counts)


def _load_gifti(path: str) -> np.ndarray:
    img = nib.load(path)
    return np.asarray([d.data for d in img.darrays], dtype=np.float32)


def _mot(cf_path: str):
    rows = list(csv.DictReader(open(cf_path), delimiter="\t"))
    n = len(rows)
    cols = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
    X = np.zeros((n, 6), dtype=np.float64)
    for j, c in enumerate(cols):
        X[:, j] = np.array([_num(r.get(c, "")) or 0.0 for r in rows], dtype=np.float64)
    dX = np.zeros_like(X)
    dX[1:] = X[1:] - X[:-1]
    fd = np.array([_num(r.get("framewise_displacement", "")) or 0.0 for r in rows], dtype=np.float64)
    t = np.arange(n, dtype=np.float64)
    trend = np.column_stack([np.ones(n), t, t * t])
    return np.column_stack([X, dX, trend]), float(np.nanmean(fd)), n


def _hrf(tr: float, length_s: float = 32.0) -> np.ndarray:
    t = np.arange(0, length_s, tr)
    h = gamma.pdf(t, 6.0, scale=1.0) - gamma.pdf(t, 16.0, scale=1.0) / 6.0
    s = h.sum()
    return h / s if s != 0 else h


def _design(events_rows, n_time: int, tr: float):
    conds: dict[str, list] = {}
    for r in events_rows:
        tt = str(r.get("trial_type", "")).strip()
        if not tt:
            continue
        conds.setdefault(tt, []).append((float(r["onset"]), float(r.get("duration", 0) or 0)))
    use = {k: v for k, v in conds.items() if len(v) >= 3}
    if not use:
        return None, []
    h = _hrf(tr)
    T = n_time
    cols, names = [], []
    for tt in sorted(use):
        box = np.zeros(T, dtype=np.float64)
        for onset, dur in use[tt]:
            i0 = int(round(onset / tr))
            i1 = max(i0 + 1, int(round((onset + max(dur, 0.1)) / tr)))
            i0 = min(max(i0, 0), T - 1)
            i1 = min(max(i1, i0 + 1), T)
            box[i0:i1] += 1.0
        col = np.convolve(box, h)[:T]
        if col.std() > 1e-8:
            cols.append(col)
            names.append(tt)
    if not cols:
        return None, []
    return np.column_stack(cols), names


def process_subject(idx: int, rec: dict, M200, M1000, tr: float):
    sub = rec["subject"]
    part_path = os.path.join(PARTS_DIR, sub + ".npz")
    if os.path.exists(part_path):
        return idx, sub, "cached", {}
    t0 = time.time()
    tmp = os.path.join(RAW_TMP, sub)
    os.makedirs(tmp, exist_ok=True)
    try:
        out = {
            "y": rec["y"],
            "age": rec["age"] if rec["age"] is not None else np.nan,
            "sex": rec["sex"] if rec["sex"] is not None else np.nan,
            "demo_complete": float(rec["age"] is not None and rec["sex"] is not None),
        }
        for task in TASKS:
            rr = rec["runs"][task]
            fl = os.path.join(tmp, task + "_l.gii")
            fr = os.path.join(tmp, task + "_r.gii")
            fc = os.path.join(tmp, task + "_conf.tsv")
            fe = os.path.join(tmp, task + "_events.tsv")
            download_file(S3 + rr["gifti_l"], fl)
            download_file(S3 + rr["gifti_r"], fr)
            download_file(S3 + rr["confounds"], fc)
            download_file(S3 + rr["events"], fe)
            XL = _load_gifti(fl)
            XR = _load_gifti(fr)
            X = np.concatenate([XL, XR], axis=1)
            Cnuis, fd, T = _mot(fc)
            if X.shape[0] != T:
                raise RuntimeError(f"time mismatch {X.shape[0]} vs {T}")
            ts200 = (X @ M200.T).astype(np.float64)
            ts1000 = (X @ M1000.T).astype(np.float64)
            ev_rows = list(csv.DictReader(open(fe), delimiter="\t"))
            C, names = _design(ev_rows, T, tr)
            if C is None:
                raise RuntimeError(f"no usable conditions for {task}")
            D = np.column_stack([C, Cnuis])
            for key, Y in [(f"task200_{task}", ts200), (f"task1000_{task}", ts1000)]:
                B = np.linalg.lstsq(D, Y, rcond=None)[0]
                ncon = C.shape[1]
                out[key] = B[:ncon].mean(axis=0).astype(np.float32)
            out[f"fd_{task}"] = fd
            out[f"ncond_{task}"] = len(names)
            for f in [fl, fr, fc, fe]:
                if os.path.exists(f):
                    os.remove(f)
        os.rmdir(tmp)
        np.savez_compressed(part_path, **out)
        return idx, sub, "ok", {"runtime_s": round(time.time() - t0, 1)}
    except Exception as exc:  # noqa: BLE001
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        return idx, sub, "error", {"error": str(exc)[:200], "runtime_s": round(time.time() - t0, 1)}


def assemble(usable: list[dict], tr_value: float) -> dict:
    rows, missing, errored = [], [], []
    for rec in usable:
        p = os.path.join(PARTS_DIR, rec["subject"] + ".npz")
        if not os.path.exists(p):
            missing.append(rec["subject"])
            continue
        rows.append(np.load(p, allow_pickle=False))
    n = len(rows)
    if n == 0:
        raise RuntimeError("no parts")
    arr = {
        "y": np.array([float(r["y"]) for r in rows]),
        "age": np.array([float(r["age"]) for r in rows]),
        "sex": np.array([float(r["sex"]) for r in rows]),
        "demo_complete": np.array([bool(r["demo_complete"]) for r in rows]),
        "task200": np.stack([np.stack([r[f"task200_{t}"] for t in TASKS]) for r in rows]).astype(np.float32),
        "task1000": np.stack([np.stack([r[f"task1000_{t}"] for t in TASKS]) for r in rows]).astype(np.float32),
    }
    for t in TASKS:
        arr[f"fd_{t}"] = np.array([float(r[f"fd_{t}"]) for r in rows])
        arr[f"ncond_{t}"] = np.array([int(r[f"ncond_{t}"]) for r in rows])
    np.savez_compressed(os.path.join(EXP31_DIR, "features.npz"), **arr)
    meta = {
        "dataset": DS, "dataset_name": DS_NAME, "license": "CC0",
        "n_usable": int(n), "n_requested": int(len(usable)), "n_missing_parts": int(len(missing)),
        "n_demo_complete": int(arr["demo_complete"].sum()),
        "n_demo_missing": int((~arr["demo_complete"]).sum()),
        "target": TARGET_DESC, "target_col": TARGET_COL,
        "target_mean": round(float(arr["y"].mean()), 3), "target_sd": round(float(arr["y"].std()), 3),
        "target_range": [float(arr["y"].min()), float(arr["y"].max())],
        "age_mean_sd": [round(float(np.nanmean(arr["age"])), 2), round(float(np.nanstd(arr["age"])), 2)],
        "age_range": [float(np.nanmin(arr["age"])), float(np.nanmax(arr["age"]))],
        "sex_counts": {"M": int((arr["sex"] == 1).sum()), "F": int((arr["sex"] == 0).sum()), "missing": int(np.isnan(arr["sex"]).sum())},
        "fd_task_mean": {t: round(float(arr[f"fd_{t}"].mean()), 3) for t in TASKS},
        "n_conditions_mean": {t: round(float(arr[f"ncond_{t}"].mean()), 2) for t in TASKS},
        "parcel_atlas": "Schaefer-2018 7-network fsaverage5 surface parcels (200: 100 per hemisphere; 1000: 500 per hemisphere); left+right parcel means",
        "tasks": TASKS, "tr_s": tr_value,
        "preprocessing": "fMRIPrep fsaverage5 surface BOLD (gifti) + confounds TSV; raw BIDS events TSV",
        "notes": "Task-only (no resting-state). Raven raw score is a named intelligence total, not full-scale IQ. Transfer test only; no IQ record claim. Missing age/sex handled by HCP-mean covariate profile at model application.",
    }
    with open(os.path.join(EXP31_DIR, "assemble_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta


if __name__ == "__main__":
    t_start = time.time()
    tr_value = get_tr()
    print("TR", tr_value, flush=True)
    usable, skipped = build_manifest()
    from collections import Counter
    print("manifest:", len(usable), "usable with both tasks+events+Raven; skipped", len(skipped), dict(Counter(skipped.values())), flush=True)
    M200, c200 = parcel_matrix(200)
    M1000, c1000 = parcel_matrix(1000)
    print("parcel matrices", M200.shape, M1000.shape, "nonzero", M200.nnz, M1000.nnz, flush=True)
    todo = [(i, rec) for i, rec in enumerate(usable) if not os.path.exists(os.path.join(PARTS_DIR, rec["subject"] + ".npz"))]
    print("to extract", len(todo), "of", len(usable), flush=True)
    if len(usable) < 200:
        print("GATE_FAIL after manifest", len(usable), flush=True)
        raise SystemExit(2)
    if todo:
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(process_subject, i, rec, M200, M1000, tr_value) for i, rec in todo]
            done = 0
            for fut in as_completed(futs):
                idx, sub, status, info = fut.result()
                done += 1
                print(f"PART [{done}/{len(todo)}] {sub} {status} {info.get('runtime_s','')} {info.get('error','')}", flush=True)
    meta = assemble(usable, tr_value)
    print("ASSEMBLED", meta["n_usable"], "missing", meta["n_missing_parts"], "demo_complete", meta["n_demo_complete"], "runtime_s", round(time.time() - t_start, 1), flush=True)
