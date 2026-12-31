"""Prepare the ABIDE I CC400 feature matrix aligned to the CC200 cohort.

Reads the 962 cohort IDs from the cached CC200 npz, loads the PCP CPAC
filt_noglobal CC400 ROI time series from /tmp/abide_exp/raw_cc400, and saves
Fisher-z upper-triangle edges. The PCP CC400 ROI files have 392 non-empty
columns, so there are 76,636 edges per person. Row order matches CC200.

Usage:
  python experiments/data_prepare_cc400.py \
      --cc200 /tmp/abide_exp/cc200_abide962.npz \
      --raw /tmp/abide_exp/raw_cc400 \
      --out /tmp/abide_exp/cc400_abide962.npz
"""
from __future__ import annotations

import argparse
import os

import numpy as np

N_ROIS = 392


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc200", default="/tmp/abide_exp/cc200_abide962.npz")
    ap.add_argument("--raw", default="/tmp/abide_exp/raw_cc400")
    ap.add_argument("--out", default="/tmp/abide_exp/cc400_abide962.npz")
    args = ap.parse_args()

    z = np.load(args.cc200, allow_pickle=True)
    ids = z["ids"].astype(str)
    iu = np.triu_indices(N_ROIS, 1)
    X = np.empty((len(ids), len(iu[0])), dtype=np.float32)
    missing = []
    for i, fid in enumerate(ids):
        path = os.path.join(args.raw, f"{fid}_rois_cc400.1D")
        if not os.path.exists(path):
            missing.append(fid)
            continue
        ts = np.loadtxt(path)
        if ts.ndim != 2 or ts.shape[1] != N_ROIS:
            raise RuntimeError(f"bad shape for {fid}: {ts.shape}")
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(ts.T)
        C = np.nan_to_num(C, nan=0.0)
        C = np.clip(C, -0.999999, 0.999999)
        X[i] = np.arctanh(C)[iu].astype(np.float32)
        if (i + 1) % 100 == 0:
            print(f"processed {i+1}/{len(ids)}", flush=True)
    if missing:
        raise SystemExit(f"missing {len(missing)} CC400 files: {missing[:5]}")
    np.savez_compressed(
        args.out,
        X=X,
        y=z["y"],
        sites=z["sites"],
        ids=z["ids"],
        cov=z["cov"],
        cov_names=z["cov_names"],
    )
    print(f"saved {X.shape} to {args.out}")


if __name__ == "__main__":
    main()
