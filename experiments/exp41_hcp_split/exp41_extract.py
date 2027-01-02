"""Experiment 41: stream HCP-YA run-level LR/RL task maps for 960 task-complete subjects.

Source: HCP YA open-access S3 (hcp-openaccess/HCP_1200), combined level-2 MSMAll
FEAT fixed-effects outputs.  Each combined level-2 cope directory stores
`pe1.dtseries.nii` (weighted fixed-effects mean) and 2-volume
`res4d.dtseries.nii` (per-run residuals run_i - pe1, CIFTI time-fastest).  The
two run maps are recovered as run_i = pe1 + res_i, with input order parsed from
each subject-task design.fsf (RL and LR).

Only cortical grayordinates (first 59,412 values) are range-read.  Raw bytes are
held in memory for one subject and discarded after parcel means are saved.
Parts stay outside git under ~/hcp_cache/exp41/parts.  Aggregate metadata only
goes to the cache; no credentials, subject rows or raw files are saved.

Pre-registered in experiments/exp41_hcp_split/KILL_RULE.md (commit ffb0cf97)
and KILL_RULE_ADDENDUM.md (commit aa788830), both pushed before cohort extraction.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from nibabel.nifti2 import Nifti2Header

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
sys.path.insert(0, str(_REPO / "experiments" / "exp32_external"))
import exp32_hcp_fit as E  # noqa: E402

HOME = Path.home()
CACHE = HOME / "hcp_cache" / "exp41"
PARTS = CACHE / "parts"
ATLAS41 = CACHE / "atlases"
CACHE.mkdir(parents=True, exist_ok=True)
PARTS.mkdir(parents=True, exist_ok=True)
ATLAS41.mkdir(parents=True, exist_ok=True)
KEY_FILE = HOME / "hcp-s3.txt"

BUCKET = "hcp-openaccess"
PREFIX = "HCP_1200"
TASKS = ["wm", "relational", "social", "motor", "language", "emotion", "gambling"]
TASK_PREFIX = {
    "wm": "WM", "relational": "RELATIONAL", "social": "SOCIAL", "motor": "MOTOR",
    "language": "LANGUAGE", "emotion": "EMOTION", "gambling": "GAMBLING",
}
COPE = {"wm": 11, "relational": 4, "social": 6, "motor": 21,
        "language": 4, "emotion": 3, "gambling": 6}
CONTRAST_NAMES = {"wm": "2BK-0BK", "relational": "REL-MATCH", "social": "TOM-RANDOM",
                  "motor": "AVG-CUE", "language": "STORY-MATH", "emotion": "FACES-SHAPES",
                  "gambling": "REWARD-PUNISH"}
N_CORT = 59412
N_VERTS = 91282
SCALES = [100, 200, 400, 600, 1000]
HALF_LABELS = ["RL", "LR"]
HEADER_BYTES = 540
BYTES_PE = N_CORT * 4
BYTES_RES = 2 * N_CORT * 4
BUDGET_BYTES = 6_000_000_000
EXPECTED_BYTES_PER_SUBJ_TASK = HEADER_BYTES + BYTES_PE + HEADER_BYTES + BYTES_RES
_REQ_RE = re.compile(r'^\s*set\s+feat_files\((\d+)\)\s+"([^"]+)"', re.M)
_RUN_RE = re.compile(r'_(RL|LR)(?:/|$|_)')

_TL = threading.local()


def client():
    if not hasattr(_TL, "c"):
        _TL.c = E.make_client(max_pool=8)
    return _TL.c


def s3_get(key: str, byte_range: str | None = None) -> bytes:
    last = None
    c = client()
    for attempt in range(5):
        try:
            kw = {"Bucket": BUCKET, "Key": key}
            if byte_range is not None:
                kw["Range"] = byte_range
            raw = c.get_object(**kw)["Body"].read()
            return raw
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"S3 GET failed {key} [{byte_range}]: {type(last).__name__}: {last}")


def parse_header(raw: bytes) -> tuple[int, list[int]]:
    hdr = Nifti2Header.from_fileobj(io.BytesIO(raw), check=False)
    dims = [int(x) for x in hdr["dim"]]
    vox = E.parse_vox_offset(raw)
    return vox, dims


def build_atlases(ref_subject: str):
    """Return dict scale -> (P, labels, meta) with exact CBIG label IDs."""
    # 200 and 1000 are the existing exp32 cached atlases (exact labels used by exp32).
    P200, labels200, meta200 = E.build_atlas(200, ref_subject)
    P1000, labels1000, meta1000 = E.build_atlas(1000, ref_subject)
    out = {200: (P200, labels200, meta200), 1000: (P1000, labels1000, meta1000)}
    ref_cache = E.ATLAS_DIR / "ref_surface.npz"
    if not ref_cache.exists():
        E.reference_surfaces(ref_subject)
    if not (ATLAS41 / "ref_surface.npz").exists():
        shutil.copy2(ref_cache, ATLAS41 / "ref_surface.npz")
    old_dir = E.ATLAS_DIR
    E.ATLAS_DIR = ATLAS41
    try:
        for n in (100, 400, 600):
            P, labels, meta = E.build_atlas(n, ref_subject)
            meta["labels_present"] = [int(x) for x in labels]
            out[n] = (P, labels, meta)
    finally:
        E.ATLAS_DIR = old_dir
    for n, (P, labels, meta) in out.items():
        expected = list(range(1, n + 1))
        if n == 1000:
            expected = [x for x in expected if x not in (533, 903)]
        if [int(x) for x in labels] != expected or P.shape != (len(expected), N_CORT):
            raise RuntimeError(f"atlas labels mismatch for scale {n}: shape={P.shape}")
    return out


def read_design_order(sid: str, ti: int, task: str) -> tuple[list[str], bytes]:
    p = TASK_PREFIX[task]
    base = f"{PREFIX}/{sid}/MNINonLinear/Results/tfMRI_{p}/tfMRI_{p}_hp200_s2_level2_MSMAll.feat/"
    raw = s3_get(base + "design.fsf")
    txt = raw.decode("utf-8", "replace")
    matches = _REQ_RE.findall(txt)
    by_idx = {}
    for idx, path in matches:
        by_idx[int(idx)] = path
    if sorted(by_idx) != [1, 2]:
        raise RuntimeError(f"design.fsf inputs not [1,2] for {sid} {task}: {sorted(by_idx)}")
    labels = []
    for i in (1, 2):
        m = _RUN_RE.search(by_idx[i])
        if not m:
            raise RuntimeError(f"cannot parse run label from {by_idx[i]} for {sid} {task}")
        labels.append(m.group(1))
    if sorted(labels) != ["LR", "RL"]:
        raise RuntimeError(f"design.fsf inputs not one RL and one LR for {sid} {task}: {labels}")
    return labels, raw


def fetch_maps(sid: str, task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, list[str]]:
    """Return pe, res (N_CORT,2), run canonical [RL, LR], bytes, design order."""
    p = TASK_PREFIX[task]
    c = COPE[task]
    copedir = (
        f"{PREFIX}/{sid}/MNINonLinear/Results/tfMRI_{p}/tfMRI_{p}_hp200_s2_level2_MSMAll.feat/"
        f"GrayordinatesStats/cope{c}.feat/"
    )
    design_order, fsf_raw = read_design_order(sid, TASKS.index(task), task)
    nbytes = len(fsf_raw)

    pe_key = copedir + "pe1.dtseries.nii"
    hdr = s3_get(pe_key, f"bytes=0-{HEADER_BYTES - 1}")
    if len(hdr) != HEADER_BYTES:
        raise RuntimeError(f"short pe1 header {len(hdr)}")
    nbytes += len(hdr)
    vo, dims = parse_header(hdr)
    if dims[5] != 1 or dims[6] != N_VERTS:
        raise RuntimeError(f"unexpected pe1 dims {dims} for {sid} {task}")
    raw = s3_get(pe_key, f"bytes={vo}-{vo + BYTES_PE - 1}")
    if len(raw) != BYTES_PE:
        raise RuntimeError(f"short pe1 payload {len(raw)}")
    nbytes += len(raw)
    pe = np.frombuffer(raw, dtype="<f4").astype(np.float32)

    res_key = copedir + "res4d.dtseries.nii"
    hdr = s3_get(res_key, f"bytes=0-{HEADER_BYTES - 1}")
    if len(hdr) != HEADER_BYTES:
        raise RuntimeError(f"short res4d header {len(hdr)}")
    nbytes += len(hdr)
    vo, dims = parse_header(hdr)
    if dims[5] != 2 or dims[6] != N_VERTS:
        raise RuntimeError(f"unexpected res4d dims {dims} for {sid} {task}")
    raw = s3_get(res_key, f"bytes={vo}-{vo + BYTES_RES - 1}")
    if len(raw) != BYTES_RES:
        raise RuntimeError(f"short res4d payload {len(raw)}")
    nbytes += len(raw)
    res = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(N_CORT, 2)
    if not (np.isfinite(pe).all() and np.isfinite(res).all()):
        raise RuntimeError(f"non-finite values {sid} {task}")
    opp = float(np.mean(res[:, 0] * res[:, 1] <= 0.0))
    if opp < 0.99:
        raise RuntimeError(f"residual sign QC failed {sid} {task}: {opp:.4f}")
    cols = {design_order[0]: res[:, 0], design_order[1]: res[:, 1]}
    run_rl = (pe + cols["RL"]).astype(np.float32)
    run_lr = (pe + cols["LR"]).astype(np.float32)
    return pe.astype(np.float32), res, np.stack([run_rl, run_lr], axis=1), nbytes, design_order


def process_subject(sid: str, si: int, atlases: dict, cached_X200: np.ndarray, cached_X1000: np.ndarray) -> dict:
    out_path = PARTS / f"{sid}.npz"
    if out_path.exists():
        d = np.load(out_path, allow_pickle=False)
        if "half1000" in d and d["half1000"].shape == (len(TASKS), 2, 998):
            return {
                "sid": sid, "status": "cached",
                "bytes": int(d["bytes_downloaded"]) if "bytes_downloaded" in d else 0,
                "opp_min": float(d["opp_frac"].min()) if "opp_frac" in d else None,
            }
    t0 = time.time()
    try:
        by_scale = {n: np.zeros((len(TASKS), 2, atlases[n][0].shape[0]), dtype=np.float32) for n in SCALES}
        pe200 = np.zeros((len(TASKS), atlases[200][0].shape[0]), dtype=np.float32)
        pe1000 = np.zeros((len(TASKS), atlases[1000][0].shape[0]), dtype=np.float32)
        opp_frac = np.zeros(len(TASKS), dtype=np.float64)
        order_code = np.zeros(len(TASKS), dtype=np.int8)  # 0 = RL,L,R order? 0 = [RL, LR], 1 = [LR, RL]
        bytes_used = 0
        for ti, task in enumerate(TASKS):
            pe, res, runs, nb, order = fetch_maps(sid, task)
            bytes_used += nb
            opp_frac[ti] = float(np.mean(res[:, 0] * res[:, 1] <= 0.0))
            order_code[ti] = 0 if order == ["RL", "LR"] else 1
            for n in SCALES:
                P = atlases[n][0]
                by_scale[n][ti, 0] = np.asarray(P @ runs[:, 0], dtype=np.float32)  # RL
                by_scale[n][ti, 1] = np.asarray(P @ runs[:, 1], dtype=np.float32)  # LR
            pe200[ti] = np.asarray(atlases[200][0] @ pe, dtype=np.float32)
            pe1000[ti] = np.asarray(atlases[1000][0] @ pe, dtype=np.float32)
            d200 = float(np.max(np.abs(pe200[ti] - cached_X200[si, ti])))
            d1000 = float(np.max(np.abs(pe1000[ti] - cached_X1000[si, ti])))
            if d200 > 1e-4 or d1000 > 1e-4:
                raise RuntimeError(f"pe1 QC vs cached exp32 failed {sid} {task}: d200={d200} d1000={d1000}")
        tmp = PARTS / f"{sid}.tmp.npz"
        np.savez_compressed(
            tmp,
            half100=by_scale[100], half200=by_scale[200], half400=by_scale[400],
            half600=by_scale[600], half1000=by_scale[1000],
            pe200=pe200, pe1000=pe1000,
            opp_frac=opp_frac, order_code=order_code,
            bytes_downloaded=np.int64(bytes_used),
        )
        os.replace(tmp, out_path)
        return {
            "sid": sid, "status": "ok", "bytes": bytes_used, "opp_min": float(opp_frac.min()),
            "sec": round(time.time() - t0, 1),
        }
    except Exception as exc:  # noqa: BLE001
        return {"sid": sid, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def fetch_motion_all(subjects: list[str], cached_motion: np.ndarray) -> tuple[np.ndarray, int, float]:
    def one(sid: str) -> tuple[np.ndarray, int]:
        arr = np.zeros((len(TASKS),), dtype=np.float64)
        nb = 0
        for ti, task in enumerate(TASKS):
            p = TASK_PREFIX[task]
            vals = []
            for run in ("LR", "RL"):
                key = f"{PREFIX}/{sid}/MNINonLinear/Results/tfMRI_{p}_{run}/Movement_RelativeRMS_mean.txt"
                raw = s3_get(key)
                nb += len(raw)
                vals.append(float(raw.decode().strip()))
            arr[ti] = float(np.mean(vals))
        return arr, nb

    motion = np.zeros((len(subjects), len(TASKS)), dtype=np.float64)
    total_bytes = 0
    errors = []
    with ThreadPoolExecutor(max_workers=32) as ex:
        futs = {ex.submit(one, s): i for i, s in enumerate(subjects)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                arr, nb = fut.result()
                motion[i] = arr
                total_bytes += nb
            except Exception as exc:  # noqa: BLE001
                errors.append((subjects[i], f"{type(exc).__name__}: {exc}"))
    if errors:
        raise RuntimeError(f"motion fetch errors: {errors[:3]}")
    max_diff = float(np.max(np.abs(motion - cached_motion)))
    if max_diff > 1e-6:
        raise RuntimeError(f"motion mismatch vs cached exp32: {max_diff}")
    return motion, total_bytes, max_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()

    feats = np.load(HOME / "hcp_cache" / "exp32" / "hcp_features.npz", allow_pickle=False)
    subjects = [str(s) for s in feats["subjects"]]
    tasks = [str(t) for t in feats["tasks"]]
    if tasks != TASKS or len(subjects) != 960:
        raise RuntimeError(f"unexpected exp32 feature cohort: {len(subjects)} tasks={tasks}")
    cached_X200 = np.asarray(feats["X200"], dtype=np.float32)
    cached_X1000 = np.asarray(feats["X1000"], dtype=np.float32)
    cached_motion = np.asarray(feats["motion"], dtype=np.float64)
    atlases = build_atlases(subjects[0])
    print("atlases:", {n: atlases[n][0].shape for n in SCALES}, flush=True)
    for n in SCALES:
        labels = [int(x) for x in atlases[n][1]]
        print(f"  scale {n}: n={len(labels)} first={labels[:3]} last={labels[-3:]}", flush=True)

    todo = list(enumerate(subjects))
    if args.limit:
        todo = todo[: args.limit]
    projected = len(todo) * len(TASKS) * EXPECTED_BYTES_PER_SUBJ_TASK
    print(f"extraction: {len(todo)} subjects, {len(TASKS)} tasks, projected core bytes {projected/1e9:.3f} GB", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(process_subject, s, si, atlases, cached_X200, cached_X1000): s
            for si, s in todo
        }
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done += 1
            if r["status"] == "error":
                print("ERROR", r, flush=True)
            if done % 25 == 0 or done == len(todo):
                ok = sum(1 for x in results if x["status"] != "error")
                print(f"[{done}/{len(todo)}] ok={ok} elapsed={time.time()-t0:.0f}s", flush=True)

    errors = [r for r in results if r["status"] == "error"]
    if errors:
        raise RuntimeError(f"{len(errors)} subject extraction errors; first={errors[0]}")
    if args.limit:
        print("limit set; not assembling cohort", flush=True)
        return

    # Assemble cohort arrays from parts.
    missing = [s for s in subjects if not (PARTS / f"{s}.npz").exists()]
    if missing:
        raise RuntimeError(f"missing parts: {missing[:5]} ({len(missing)})")
    n, nt = len(subjects), len(tasks)
    halves = {k: np.zeros((n, nt, 2, atlases[k][0].shape[0]), dtype=np.float32) for k in SCALES}
    pe200_all = np.zeros((n, nt, atlases[200][0].shape[0]), dtype=np.float32)
    pe1000_all = np.zeros((n, nt, atlases[1000][0].shape[0]), dtype=np.float32)
    opp_all = np.zeros((n, nt), dtype=np.float64)
    order_all = np.zeros((n, nt), dtype=np.int8)
    part_bytes = 0
    for i, s in enumerate(subjects):
        d = np.load(PARTS / f"{s}.npz", allow_pickle=False)
        for k in SCALES:
            halves[k][i] = d[f"half{k}"]
        pe200_all[i] = d["pe200"]
        pe1000_all[i] = d["pe1000"]
        opp_all[i] = d["opp_frac"]
        order_all[i] = d["order_code"]
        part_bytes += int(d["bytes_downloaded"])

    # QC 1/2: pe1 matches cached exp32 combined features; residual signs.
    qc_pe200 = float(np.max(np.abs(pe200_all - cached_X200)))
    qc_pe1000 = float(np.max(np.abs(pe1000_all - cached_X1000)))
    qc_opp_min = float(opp_all.min())
    qc_opp_mean = float(opp_all.mean())
    if qc_pe200 > 1e-4 or qc_pe1000 > 1e-4 or qc_opp_min < 0.99:
        raise RuntimeError(
            f"QC failed: pe200={qc_pe200} pe1000={qc_pe1000} opp_min={qc_opp_min}"
        )
    if not all(np.isfinite(halves[k]).all() for k in SCALES):
        raise RuntimeError("non-finite half values")

    # Descriptive: unweighted run mean vs weighted pe1/cached combined map.
    full200 = 0.5 * (halves[200][:, :, 0, :] + halves[200][:, :, 1, :])
    full1000 = 0.5 * (halves[1000][:, :, 0, :] + halves[1000][:, :, 1, :])
    desc = {}
    for scale, full, pe in ((200, full200, pe200_all), (1000, full1000, pe1000_all)):
        a = full.reshape(-1)
        b = pe.reshape(-1)
        r = float(np.corrcoef(a, b)[0, 1])
        desc[str(scale)] = {
            "corr_full_unweighted_vs_pe1": round(r, 6),
            "mean_abs_parcel_diff": round(float(np.mean(np.abs(full - pe))), 6),
            "max_abs_parcel_diff": round(float(np.max(np.abs(full - pe))), 6),
        }

    print("fetching motion relative RMS from S3 for 960 subjects x 7 tasks", flush=True)
    motion, motion_bytes, motion_maxdiff = fetch_motion_all(subjects, cached_motion)

    total_bytes = part_bytes + motion_bytes
    if total_bytes > BUDGET_BYTES:
        raise RuntimeError(f"download budget exceeded: {total_bytes} > {BUDGET_BYTES}")

    out = CACHE / "hcp_runlevel.npz"
    np.savez_compressed(
        out,
        subjects=np.asarray(subjects), tasks=np.asarray(tasks),
        half_labels=np.asarray(HALF_LABELS),
        half100=halves[100], half200=halves[200], half400=halves[400],
        half600=halves[600], half1000=halves[1000],
        pe200=pe200_all, pe1000=pe1000_all, motion=motion,
        labels200=np.asarray([int(x) for x in atlases[200][1]], dtype=np.int32),
        labels1000=np.asarray([int(x) for x in atlases[1000][1]], dtype=np.int32),
        labels100=np.asarray([int(x) for x in atlases[100][1]], dtype=np.int32),
        labels400=np.asarray([int(x) for x in atlases[400][1]], dtype=np.int32),
        labels600=np.asarray([int(x) for x in atlases[600][1]], dtype=np.int32),
        opp_frac=opp_all, order_code=order_all,
    )
    meta = {
        "experiment": "exp41_hcp_split_extract",
        "source_bucket": BUCKET,
        "source_prefix": PREFIX,
        "n_subjects": n,
        "n_tasks": nt,
        "tasks": tasks,
        "contrasts": {t: {"cope": COPE[t], "name": CONTRAST_NAMES[t]} for t in TASKS},
        "half_labels": HALF_LABELS,
        "shapes": {str(k): list(halves[k].shape) for k in SCALES},
        "atlas_labels": {
            "200": {"n": 200, "missing": []},
            "1000": {"n": 998, "missing": [533, 903]},
            "100": {"n": 100, "missing": []},
            "400": {"n": 400, "missing": []},
            "600": {"n": 600, "missing": []},
        },
        "recovery": "FSL fixed effects (mixed_yn=3), design [1,1]: pe1 = precision-weighted combine; res4d 2 volumes = per-input residuals; run_i = pe1 + res_i; canonical order [RL, LR] from design.fsf",
        "data_layout": "CIFTI time-fastest; res4d cortical region read as one 475,296-byte range and reshaped (59412, 2)",
        "bytes": {
            "subject_task_parts_bytes": int(part_bytes),
            "motion_bytes": int(motion_bytes),
            "total_bytes_decimal": int(total_bytes),
            "total_gib": round(total_bytes / (1024 ** 3), 4),
            "budget_bytes": BUDGET_BYTES,
            "projected_per_subject_task_bytes": EXPECTED_BYTES_PER_SUBJ_TASK,
            "under_budget": bool(total_bytes <= BUDGET_BYTES),
        },
        "raw_files_saved": False,
        "raw_files_deleted_after_parcel_means": True,
        "qc": {
            "pe200_vs_exp32_cached_max_abs": qc_pe200,
            "pe1000_vs_exp32_cached_max_abs": qc_pe1000,
            "residual_opposite_sign_min_frac": qc_opp_min,
            "residual_opposite_sign_mean_frac": qc_opp_mean,
            "all_finite": True,
            "design_order_counts": {
                "RL_then_LR": int(np.sum(order_all == 0)),
                "LR_then_RL": int(np.sum(order_all == 1)),
            },
            "motion_vs_exp32_cached_max_abs": motion_maxdiff,
        },
        "descriptive_full_unweighted_vs_pe1": desc,
        "runtime_s": round(time.time() - t0, 1),
    }
    (CACHE / "extract_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["qc"], indent=2), flush=True)
    print(f"WROTE {out} bytes={total_bytes/1e9:.3f} GB runtime={meta['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()
