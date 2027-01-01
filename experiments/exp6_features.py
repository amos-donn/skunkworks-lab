"""Precompute fixed per-person graph measures for Experiment 6.

Computes, from subject-z-scored Fisher-z edges (the fixed preprocessing of
Experiments 2/3):
  * node strength: sum of subject-z edges per ROI,
  * positive node strength: sum of positive subject-z edges per ROI,
  * global efficiency: unweighted efficiency of the binary graph holding the
    top 10% strongest edges by subject-z value (unreachable pairs count 0).

Writes a local cache outside the repo; no data are committed.

Usage:
  python experiments/exp6_features.py --base /tmp/abide_exp/cc200_abide962.npz \
      --name cc200 --out /tmp/abide_exp/exp6
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from exp2_replication import subject_z
from exp6_common import build_graph_precomp, n_rois_from_edges


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="/tmp/abide_exp/exp6")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    d = np.load(args.base, allow_pickle=True)
    X = d["X"].astype(np.float32, copy=True)
    n_rois = n_rois_from_edges(X.shape[1])
    Xz = subject_z(X)
    pre = build_graph_precomp(Xz, n_rois)
    out = os.path.join(args.out, f"features_{args.name}.npz")
    np.savez_compressed(
        out,
        strength=pre["strength"],
        pos_strength=pre["pos_strength"],
        efficiency=pre["efficiency"],
        n_rois=n_rois,
    )
    print(
        f"{args.name}: n={X.shape[0]}, rois={n_rois}, edges={X.shape[1]}, "
        f"efficiency mean={pre['efficiency'].mean():.4f} sd={pre['efficiency'].std():.4f}; "
        f"wrote {out} ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
