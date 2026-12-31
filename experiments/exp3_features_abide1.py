"""Build Experiment 3 denoising variants for ABIDE I CC200 and CC400.

Raw Fisher-z edges are already in the cached CC200/CC400 npz files. This
script builds partial correlation, Ledoit-Wolf covariance shrinkage and
FD > 0.5 mm motion-scrubbed Fisher-z edges from the cached PCP ROI time series,
and measures split-half reliability for all four variants and both parcellations.

Usage:
  python experiments/exp3_features_abide1.py --out /tmp/abide_exp/exp3
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from exp3_features_common import (
    make_scrub_mask,
    pearson,
    raw_edges,
    shrink_and_partial_edges,
    split_half_reliability,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/tmp/abide_exp/cc200_abide962.npz")
    ap.add_argument("--cc400", default="/tmp/abide_exp/cc400_abide962.npz")
    ap.add_argument("--rawdir", default="/tmp/abide_exp")
    ap.add_argument("--fddir", default="/tmp/abide_exp/fd_abide1")
    ap.add_argument("--out", default="/tmp/abide_exp/exp3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    base = np.load(args.base, allow_pickle=True)
    ids = base["ids"].astype(str)
    n = len(ids)
    rel = {
        "cc200": {v: [] for v in ["raw_fisher", "cov_shrinkage", "partial_corr", "motion_scrub"]},
        "cc400": {v: [] for v in ["raw_fisher", "cov_shrinkage", "partial_corr", "motion_scrub"]},
    }

    for ds, rawsub in [("cc200", "raw_cc200"), ("cc400", "raw_cc400")]:
        d = base if ds == "cc200" else np.load(args.cc400, allow_pickle=True)
        ids_ds = d["ids"].astype(str)
        if not np.array_equal(ids_ds, ids):
            raise SystemExit("id order mismatch")
        raw_ts0 = np.loadtxt(os.path.join(args.rawdir, rawsub, f"{ids[0]}_rois_{ds}.1D"))
        p_edges = raw_ts0.shape[1] * (raw_ts0.shape[1] - 1) // 2
        paths = {
            "partial_corr": os.path.join(args.out, f"{ds}_partial_corr.npy"),
            "cov_shrinkage": os.path.join(args.out, f"{ds}_cov_shrinkage.npy"),
            "motion_scrub": os.path.join(args.out, f"{ds}_motion_scrub.npy"),
        }
        mats = {
            k: np.lib.format.open_memmap(v, mode="w+", dtype=np.float32, shape=(n, p_edges))
            for k, v in paths.items()
        }
        mismatch = 0
        fallback = 0
        for i, fid in enumerate(ids):
            ts = np.loadtxt(os.path.join(args.rawdir, rawsub, f"{fid}_rois_{ds}.1D"))
            if ts.ndim != 2 or ts.shape[1] * (ts.shape[1] - 1) // 2 != p_edges:
                raise RuntimeError(f"bad shape {fid} {ds} {ts.shape}")
            fd = np.atleast_1d(
                np.loadtxt(os.path.join(args.fddir, f"{fid}.1D"))
            ).astype(float).ravel()
            if len(fd) != ts.shape[0]:
                mismatch += 1
            n_fd = min(len(fd), ts.shape[0])
            if int((fd[:n_fd] <= 0.5).sum()) < 50:
                fallback += 1
            keep = make_scrub_mask(fd, ts.shape[0])
            shrink, partial = shrink_and_partial_edges(ts)
            mats["cov_shrinkage"][i] = shrink
            mats["partial_corr"][i] = partial
            mats["motion_scrub"][i] = raw_edges(ts[: len(keep)][keep])
            for v in rel[ds]:
                rel[ds][v].append(split_half_reliability(ts, v, keep))
            if (i + 1) % 100 == 0:
                print(
                    f"{ds}: {i+1}/{n}, fd mismatches={mismatch}, "
                    f"scrub fallback={fallback}, {time.time()-t0:.0f}s",
                    flush=True,
                )
        for m in mats.values():
            m.flush()
            del m
        rel_summary = {}
        for v, vals in rel[ds].items():
            arr = np.asarray(vals, dtype=float)
            rel_summary[v] = {
                "median": round(float(np.nanmedian(arr)), 4),
                "q25": round(float(np.nanpercentile(arr, 25)), 4),
                "q75": round(float(np.nanpercentile(arr, 75)), 4),
                "mean": round(float(np.nanmean(arr)), 4),
                "n": int(np.isfinite(arr).sum()),
            }
        with open(os.path.join(args.out, f"reliability_{ds}_split_half.json"), "w") as f:
            json.dump(
                {"dataset": ds, "n": n, "fd_mismatches": mismatch, "scrub_fallback": fallback, "split_half": rel_summary},
                f,
                indent=2,
            )
        print(ds, "split-half median:", {k: v["median"] for k, v in rel_summary.items()}, flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
