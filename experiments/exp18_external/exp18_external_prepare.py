"""Stream ABIDE II cortical resting features and thickness for Experiment 18.

Public fcp-indi DCAN derivatives only; no credentials needed.  Cohort and
phenotype handling follow the earlier ABIDE II preparation:
  - composite phenotype table from the public ABIDE II copy
  - FIQ > 50, age present, DCAN subject present, one baseline-preferred scan
  - at least 100 frames, fewer than 20 flat ROIs, motion mask available
Rest features are the 360 Glasser cortical parcels from the HCP2016 atlas,
reordered to the HCP Glasser-360 feature order.  Thickness is the fsLR32k
dscalar parcellated into the same 360 HCP-MMP parcels.

Usage:
  python experiments/exp18_external/exp18_external_prepare.py --workers 20
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import scipy.io as sio

from exp18_external_common import (
    DCAN,
    EXP18_DIR,
    MAX_FLAT,
    MIN_FRAMES,
    N_CORT,
    N_EDGES,
    N_ROIS_FULL,
    N_VERTS,
    PARTS_DIR,
    PHENO_URL,
    S3,
    hcp_parcel_labels,
    hcp_parcel_matrix,
)

NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
IU = np.triu_indices(N_CORT, 1)


def fetch(url: str, retries: int = 3, timeout: int = 90) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/1.0"})
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.0 + k)
    raise last  # type: ignore[misc]


def list_delim(prefix: str) -> list[str]:
    out, tok = [], None
    while True:
        url = (
            "https://s3.amazonaws.com/fcp-indi?list-type=2&prefix="
            + urllib.parse.quote(prefix)
            + "&delimiter=/&max-keys=1000"
        )
        if tok:
            url += "&continuation-token=" + urllib.parse.quote(tok)
        root = ET.fromstring(fetch(url, timeout=45))
        out += [e.text for e in root.findall(".//s:Prefix", NS)]
        trunc = root.find("s:IsTruncated", NS)
        if trunc is not None and trunc.text == "true":
            tok = root.find("s:NextContinuationToken", NS).text
        else:
            break
    return out


def list_prefix(prefix: str) -> list[str]:
    out, tok = [], None
    while True:
        url = (
            "https://s3.amazonaws.com/fcp-indi?list-type=2&prefix="
            + urllib.parse.quote(prefix)
            + "&max-keys=1000"
        )
        if tok:
            url += "&continuation-token=" + urllib.parse.quote(tok)
        root = ET.fromstring(fetch(url, timeout=45))
        out += [e.text for e in root.findall(".//s:Key", NS)]
        trunc = root.find("s:IsTruncated", NS)
        if trunc is not None and trunc.text == "true":
            tok = root.find("s:NextContinuationToken", NS).text
        else:
            break
    return out


def _num(v):
    while isinstance(v, np.ndarray) and v.size == 1:
        v = v.ravel()[0]
    return float(v)


def parse_motion(mat_bytes: bytes) -> float:
    with tempfile.NamedTemporaryFile(suffix=".mat") as f:
        f.write(mat_bytes)
        f.flush()
        m = sio.loadmat(f.name)["motion_data"]
    best = np.nan
    for rec in m[0]:
        r = rec[0] if isinstance(rec, np.ndarray) and rec.dtype.names else rec
        thr = _num(r["FD_threshold"])
        if abs(thr - 0.5) < 1e-6:
            best = _num(r["remaining_frame_mean_FD"])
    return best


def nifti_array(raw: bytes):
    with tempfile.NamedTemporaryFile(suffix=".nii", delete=False) as f:
        f.write(raw)
        p = f.name
    try:
        im = nib.load(p)
        return np.asarray(im.dataobj, dtype=np.float32), im
    finally:
        os.remove(p)


def process_subject(row: dict, hcp_labels: list[str], P_cort):
    sub = row["sub"]
    pfx = DCAN + f"sub-{sub}/"
    try:
        keys = list_prefix(pfx)
    except Exception:  # noqa: BLE001
        return None
    hcp = [
        k
        for k in keys
        if "atlas-HCP2016FreeSurferSubcortical_desc-filtered_timeseries.ptseries.nii" in k
        and "task-rest" in k
    ]
    mot = [k for k in keys if "task-rest_desc-filtered_motion_mask.mat" in k]
    thick_keys = [k for k in keys if "space-fsLR32k_thickness.dscalar.nii" in k]
    if not hcp or not mot:
        return None

    def rank(k: str) -> tuple[int, str]:
        return (0 if "baseline" in k else 1, k)

    hcp_key = sorted(hcp, key=rank)[0]
    session = hcp_key.split("/func/")[0] + "/"
    mm = [k for k in mot if k.startswith(session)] or mot
    tk = [k for k in thick_keys if k.startswith(session)]
    if not tk:
        tk = thick_keys
    thick_key = sorted(tk, key=rank)[0] if tk else None
    try:
        raw = fetch(S3 + hcp_key)
        ts, im = nifti_array(raw)
        if ts.ndim != 2 or ts.shape[1] != N_ROIS_FULL or ts.shape[0] < MIN_FRAMES:
            return None
        n_flat = int((ts.std(0) < 1e-8).sum())
        if n_flat >= MAX_FLAT:
            return None
        ax = im.header.get_axis(1)
        if len(ax) != N_ROIS_FULL:
            return None
        names = [str(ax[i][0]).replace("_ROI", "") for i in range(len(ax))]
        idx = {n: i for i, n in enumerate(names)}
        if any(n not in idx for n in hcp_labels):
            return None
        order = [idx[n] for n in hcp_labels]
        tsc = ts[:, order].astype(np.float64)
        if not np.isfinite(tsc).all():
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(tsc.T)
        C = np.nan_to_num(C, nan=0.0)
        C = np.clip(C, -0.999999, 0.999999)
        edges = np.arctanh(C)[IU].astype(np.float32)
        if edges.shape != (N_EDGES,) or not np.isfinite(edges).all():
            return None
        fd = parse_motion(fetch(S3 + mm[0]))
    except Exception:  # noqa: BLE001
        return None

    # Thickness is optional for the resting-only check, but downloaded now.
    thick = np.full(N_CORT, np.nan, dtype=np.float32)
    thick_ok = False
    if thick_key is not None:
        try:
            th_raw = fetch(S3 + thick_key)
            vals, _ = nifti_array(th_raw)
            vals = vals.ravel().astype(np.float64)
            if vals.size == N_VERTS and np.isfinite(vals).all():
                pv = P_cort @ vals
                if pv.shape == (N_CORT,) and np.isfinite(pv).all():
                    thick = pv.astype(np.float32)
                    thick_ok = True
        except Exception:  # noqa: BLE001
            pass

    return {
        "sub": sub,
        "site": row["site"],
        "y": float(row["fiq"]),
        "cov": np.array([row["age"], row["sex"], fd, row["dx"]], dtype=np.float64),
        "edges": edges,
        "thickness": thick,
        "thickness_ok": bool(thick_ok),
        "n_frames": int(ts.shape[0]),
        "n_flat": int(n_flat),
    }


def _worker(args):
    i, row, hcp_labels, P_cort = args
    try:
        res = process_subject(row, hcp_labels, P_cort)
    except Exception:  # noqa: BLE001
        res = None
    return i, row["sub"], res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(PARTS_DIR, exist_ok=True)
    t0 = time.time()

    pheno_path = os.path.join(EXP18_DIR, "abide2_label.csv")
    if not os.path.exists(pheno_path):
        open(pheno_path, "wb").write(fetch(PHENO_URL))
    rows = list(csv.DictReader(open(pheno_path)))
    valid = []
    for r in rows:
        try:
            fiq = float(r["FIQ"])
            age = float(r["AGE_AT_SCAN "])
        except Exception:  # noqa: BLE001
            continue
        if fiq <= 50 or not np.isfinite(age):
            continue
        site, sub = r["Path"].rsplit("_", 1)
        sex_txt = r["SEX"].strip().lower()
        valid.append(
            {
                "site": site,
                "sub": sub,
                "fiq": fiq,
                "age": age,
                "sex": 1.0 if sex_txt == "male" else 0.0,
                "dx": 1.0 if r["Target"].strip() == "1" else 0.0,
            }
        )
    subs = {
        s.rstrip("/").split("/")[-1].replace("sub-", "")
        for s in list_delim(DCAN)
        if "sub-" in s
    }
    cand = [r for r in valid if r["sub"] in subs]
    if args.limit:
        cand = cand[: args.limit]
    print(f"phenotype FIQ>50: {len(valid)}, present in DCAN: {len(cand)}", flush=True)

    hcp_labels = hcp_parcel_labels()
    P_cort, _ = hcp_parcel_matrix()
    todo = []
    for i, r in enumerate(cand):
        p = os.path.join(PARTS_DIR, f"{r['sub']}.npz")
        if os.path.exists(p):
            continue
        todo.append((i, r, hcp_labels, P_cort))
    print(f"todo {len(todo)} of {len(cand)}", flush=True)

    results = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, sub, res in ex.map(_worker, todo):
            done += 1
            if res is not None:
                p = os.path.join(PARTS_DIR, f"{sub}.npz")
                tmp = p + ".tmp.npz"
                np.savez_compressed(tmp, **res)
                os.replace(tmp, p)
                results.append(res)
            if done % 25 == 0 or done == len(todo):
                print(
                    f"{done}/{len(todo)} done, {len(results)} new usable, "
                    f"{time.time()-t0:.0f}s",
                    flush=True,
                )

    # Assemble in phenotype-table order from the cache.
    X, TH, y, cov, sites, ids, frames, flat, thick_ok = [], [], [], [], [], [], [], [], []
    for r in cand:
        p = os.path.join(PARTS_DIR, f"{r['sub']}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        X.append(d["edges"].astype(np.float32))
        TH.append(d["thickness"].astype(np.float32))
        y.append(float(d["y"]))
        cov.append(d["cov"].astype(np.float64))
        sites.append(str(d["site"]))
        ids.append("ABIDEII_" + str(d["sub"]))
        frames.append(int(d["n_frames"]))
        flat.append(int(d["n_flat"]))
        thick_ok.append(bool(d["thickness_ok"]))
    if len(y) < 100:
        raise SystemExit(f"too few usable subjects: {len(y)}")
    X = np.stack(X)
    TH = np.stack(TH)
    y = np.asarray(y, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    out = os.path.join(EXP18_DIR, "abide2_hcp360_thickness.npz")
    np.savez_compressed(
        out,
        X_rest=X,
        X_thickness=TH,
        y=y,
        cov=cov,
        cov_names=np.array(["age", "sex", "mean_fd_proxy", "dx_autism"]),
        sites=np.asarray(sites),
        ids=np.asarray(ids),
        n_frames=np.asarray(frames, dtype=np.int32),
        n_flat=np.asarray(flat, dtype=np.int32),
        thickness_ok=np.asarray(thick_ok, dtype=bool),
    )
    meta = {
        "n_rest": int(len(y)),
        "n_thickness": int(sum(thick_ok)),
        "n_sites": int(len(set(sites))),
        "n_edges": int(X.shape[1]),
        "n_parcels": int(N_CORT),
        "target_mean": round(float(y.mean()), 3),
        "target_sd": round(float(y.std()), 3),
        "age_mean": round(float(cov[:, 0].mean()), 2),
        "male_fraction": round(float(cov[:, 1].mean()), 3),
        "fd_median": round(float(np.nanmedian(cov[:, 2])), 4),
        "dx_fraction": round(float(cov[:, 3].mean()), 3),
        "frames_median": int(np.median(frames)),
        "runtime_s": round(time.time() - t0, 1),
    }
    import json

    with open(os.path.join(EXP18_DIR, "prepare_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("saved", out, meta, flush=True)


if __name__ == "__main__":
    main()
