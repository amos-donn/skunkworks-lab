"""Prepare the ABIDE I CC200 dataset used by Skunkworks Lab.

Source: Preprocessed Connectomes Project (PCP), open ABIDE I data.
Pipeline: CPAC, band-pass filtered (0.01-0.1 Hz), no global signal regression.
Atlas: Craddock CC200 (200 ROIs -> 19,900 edges).

Cohort (962 people, 19 sites):
  * FIQ is present and > 50 (the phenotype file uses -9999 for missing).
  * FILE_ID is available.
  * Fewer than 20 flat (constant) ROI time series (drops 3 bad scans).

Usage:
  python experiments/data_prepare.py --out /tmp/abide_exp
"""
from __future__ import annotations

import argparse
import csv
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np

S3 = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative"
PREFIX = "data/Projects/ABIDE_Initiative/Outputs/cpac/filt_noglobal/rois_cc200/"
PHENO_URL = f"{S3}/Phenotypic_V1_0b_preprocessed1.csv"
N_ROIS = 200


def list_keys(prefix: str) -> list[str]:
    base = "https://s3.amazonaws.com/fcp-indi?list-type=2&prefix=" + prefix
    keys, token = [], None
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        url = base if token is None else base + "&continuation-token=" + urllib.parse.quote(token)
        root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
        keys += [e.text for e in root.findall(".//s:Key", ns)]
        trunc = root.find("s:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            token = root.find("s:NextContinuationToken", ns).text
        else:
            break
    return keys


def download(url: str, dst: str) -> None:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)


def graph_features(X: np.ndarray) -> np.ndarray:
    """Low-dimensional graph summaries for each 200-ROI connectome."""
    iu = np.triu_indices(N_ROIS, 1)
    feats = []
    for row in X:
        M = np.zeros((N_ROIS, N_ROIS), dtype=np.float64)
        M[iu] = row
        M = M + M.T
        strength = M.sum(1)
        abs_strength = np.abs(M).sum(1)
        pos_strength = np.clip(M, 0, None).sum(1)
        neg_strength = np.clip(-M, 0, None).sum(1)
        degree = (np.abs(M) > 0.5).sum(1)
        ev = np.linalg.eigvalsh(M)[-10:][::-1]
        q = np.quantile(row, [0.1, 0.25, 0.5, 0.75, 0.9])
        feats.append(
            np.concatenate(
                [
                    strength,
                    abs_strength,
                    pos_strength,
                    neg_strength,
                    degree,
                    ev,
                    np.array([row.mean(), row.std(), np.abs(row).mean()]),
                    q,
                ]
            )
        )
    return np.asarray(feats, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/abide_exp")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, "raw_cc200")
    os.makedirs(cache, exist_ok=True)

    pheno_path = os.path.join(out, "pheno.csv")
    if not os.path.exists(pheno_path):
        urllib.request.urlretrieve(PHENO_URL, pheno_path)
    rows = list(csv.DictReader(open(pheno_path)))

    # Candidate cohort from the phenotype table.
    cand = []
    for r in rows:
        try:
            fiq = float(r["FIQ"])
        except ValueError:
            continue
        if fiq <= 50 or r["FILE_ID"] == "no_filename":
            continue
        cand.append(r)
    wanted = {r["FILE_ID"] for r in cand}

    keys = list_keys(PREFIX)
    selected = [k for k in keys if k.split("/")[-1].replace("_rois_cc200.1D", "") in wanted]
    urls = [("https://s3.amazonaws.com/fcp-indi/" + k, os.path.join(cache, os.path.basename(k))) for k in selected]

    with ThreadPoolExecutor(max_workers=24) as ex:
        list(ex.map(lambda u_d: download(*u_d), urls))

    iu = np.triu_indices(N_ROIS, 1)
    ids, X, y, sites = [], [], [], []
    cov_rows, flat_roi = [], []
    by_file = {r["FILE_ID"]: r for r in cand}
    for _, path in urls:
        fid = os.path.basename(path).replace("_rois_cc200.1D", "")
        ts = np.loadtxt(path)
        if ts.ndim != 2 or ts.shape[1] != N_ROIS:
            continue
        n_flat = int((ts.std(0) < 1e-8).sum())
        if n_flat >= 20:
            continue
        r = by_file[fid]
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(ts.T)
        C = np.nan_to_num(C, nan=0.0)
        C = np.clip(C, -0.999999, 0.999999)
        ids.append(fid)
        X.append(np.arctanh(C)[iu])
        y.append(float(r["FIQ"]))
        sites.append(r["SITE_ID"])
        flat_roi.append(n_flat)
        fd = r["func_mean_fd"]
        cov_rows.append(
            [
                float(r["AGE_AT_SCAN"]),
                1.0 if r["SEX"] == "1" else 0.0,
                float(fd) if fd not in ("", "NA", "NaN") else np.nan,
                1.0 if r["DX_GROUP"] == "1" else 0.0,
            ]
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64)
    sites = np.asarray(sites)
    ids = np.asarray(ids)
    cov = np.asarray(cov_rows, dtype=np.float64)

    # Keep the phenotype-table order (matches the connectome-iq baseline order).
    order = {r["FILE_ID"]: i for i, r in enumerate(rows)}
    idx = np.argsort([order[i] for i in ids])
    X, y, sites, ids, cov = X[idx], y[idx], sites[idx], ids[idx], cov[idx]
    G = graph_features(X)

    np.savez_compressed(
        os.path.join(out, "cc200_abide962.npz"),
        X=X, y=y, sites=sites, ids=ids, cov=cov, G=G,
        cov_names=np.array(["age", "sex", "mean_fd", "dx_autism"]),
    )
    print(f"saved {len(y)} subjects, {len(set(sites))} sites, X={X.shape}, G={G.shape}")
    print("mean FIQ", float(y.mean()), "sd", float(y.std(ddof=0)))


if __name__ == "__main__":
    main()
