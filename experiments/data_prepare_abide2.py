"""Prepare an open ABIDE II external cohort for Skunkworks Lab.

Phenotype: public label table (age, sex, FIQ, diagnosis target, site/subject path)
from the Bhagya11/ABIDE2_DataAcess_MultimodalDataPreparation repository, a copy
of the ABIDE II composite phenotype fields.

Connectivity: public fcp-indi DCAN derivative, HCP2016FreeSurferSubcortical
atlas (379 ROIs -> 71,631 edges), filtered ROI time series, Fisher-z Pearson
edges. Motion covariate: remaining-frame mean FD at the 0.5 mm FD threshold
from the DCAN motion mask (closest available summary to ABIDE I mean FD).

Cohort rules mirror ABIDE I: FIQ present and > 50, age and sex present, fewer
than 20 flat ROI time series, at least 100 frames in the atlas time series.
One scan per person (baseline session preferred).

Usage:
  python experiments/data_prepare_abide2.py --out /tmp/abide_exp
"""
from __future__ import annotations

import argparse
import csv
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

PHENO_URL = (
    "https://raw.githubusercontent.com/Bhagya11/"
    "ABIDE2_DataAcess_MultimodalDataPreparation/main/abide2_label.csv"
)
S3 = "https://s3.amazonaws.com/fcp-indi/"
DCAN = "data/Projects/ABIDE2/Derivatives/DCAN/"
ATLAS = "HCP2016FreeSurferSubcortical"
N_ROIS = 379
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def fetch(url: str, retries: int = 3) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/1.0"})
            return urllib.request.urlopen(req, timeout=90).read()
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
        root = ET.fromstring(fetch(url))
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
        root = ET.fromstring(fetch(url))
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


def process_subject(row: dict) -> dict | None:
    sub = row["sub"]
    prefix = DCAN + f"sub-{sub}/"
    try:
        keys = list_prefix(prefix)
    except Exception:  # noqa: BLE001
        return None
    hcp = [k for k in keys if f"atlas-{ATLAS}_desc-filtered_timeseries.ptseries.nii" in k and "task-rest" in k]
    mot = [k for k in keys if "task-rest_desc-filtered_motion_mask.mat" in k]
    if not hcp or not mot:
        return None
    # Prefer baseline sessions if a subject has more than one scan.
    def rank(k: str) -> tuple[int, str]:
        return (0 if "baseline" in k else 1, k)
    hcp_key = sorted(hcp, key=rank)[0]
    # Match the motion mask to the same session.
    session = hcp_key.split("/func/")[0] + "/"
    mm = [k for k in mot if k.startswith(session)] or mot
    try:
        raw = fetch(S3 + hcp_key)
        with tempfile.NamedTemporaryFile(suffix=".nii") as f:
            f.write(raw)
            f.flush()
            ts = np.asarray(nib.load(f.name).dataobj, dtype=np.float32)
        if ts.ndim != 2 or ts.shape[1] != N_ROIS or ts.shape[0] < 100:
            return None
        n_flat = int((ts.std(0) < 1e-8).sum())
        if n_flat >= 20:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(ts.T)
        C = np.nan_to_num(C, nan=0.0)
        C = np.clip(C, -0.999999, 0.999999)
        iu = np.triu_indices(N_ROIS, 1)
        edges = np.arctanh(C)[iu].astype(np.float32)
        fd = parse_motion(fetch(S3 + mm[0]))
    except Exception:  # noqa: BLE001
        return None
    return {
        "sub": sub,
        "site": row["site"],
        "edges": edges,
        "y": row["fiq"],
        "cov": [row["age"], row["sex"], fd, row["dx"]],
        "n_frames": int(ts.shape[0]),
        "n_flat": n_flat,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/abide_exp")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    pheno_path = os.path.join(args.out, "abide2_label.csv")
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
        valid.append(
            {
                "site": site,
                "sub": sub,
                "fiq": fiq,
                "age": age,
                "sex": 1.0 if r["SEX"].strip().lower() == "male" else 0.0,
                "dx": 1.0 if r["Target"].strip() == "1" else 0.0,
            }
        )

    # Only subjects that exist in the public DCAN derivative.
    subs = {
        s.rstrip("/").split("/")[-1].replace("sub-", "")
        for s in list_delim(DCAN)
        if "sub-" in s
    }
    cand = [r for r in valid if r["sub"] in subs]
    print(f"phenotype FIQ>50: {len(valid)}, present in DCAN: {len(cand)}", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(process_subject, cand)):
            if res is not None:
                results.append(res)
            if (i + 1) % 25 == 0:
                print(
                    f"{i+1}/{len(cand)} listed, {len(results)} usable, {time.time()-t0:.0f}s",
                    flush=True,
                )
    if len(results) < 100:
        raise SystemExit(f"too few usable subjects: {len(results)}")
    order = {r["sub"]: i for i, r in enumerate(cand)}
    results.sort(key=lambda r: order[r["sub"]])
    X = np.vstack([r["edges"] for r in results])
    y = np.asarray([r["y"] for r in results], dtype=np.float64)
    sites = np.asarray([r["site"] for r in results])
    ids = np.asarray(["ABIDEII_" + r["sub"] for r in results])
    cov = np.asarray([r["cov"] for r in results], dtype=np.float64)
    frames = np.asarray([r["n_frames"] for r in results], dtype=np.int32)
    n_flat = np.asarray([r["n_flat"] for r in results], dtype=np.int32)
    out = os.path.join(args.out, "abide2_hcp379.npz")
    np.savez_compressed(
        out,
        X=X,
        y=y,
        sites=sites,
        ids=ids,
        cov=cov,
        cov_names=np.array(["age", "sex", "mean_fd_proxy", "dx_autism"]),
        n_frames=frames,
        n_flat=n_flat,
    )
    print(
        f"saved {out}: n={len(y)}, sites={len(set(sites))}, edges={X.shape[1]}, "
        f"mean FIQ={y.mean():.2f}, sd={y.std():.2f}, {time.time()-t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
