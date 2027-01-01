"""Experiment 11 diffusion connectivity block at a chosen Schaefer resolution.

Data source: Rosen & Halgren (2021) individual whole-cortex probabilistic
diffusion tractography connectomes, Zenodo record 4060485, file
individualConnectivity_rawStreamlineCount.mat (CC BY 4.0; 1,065 HCP-YA
subjects, 360 x 360 Glasser/HCP-MMP1.0 raw streamline counts). The official
HCP open-access S3 bucket does not contain tractography connectivity matrices.

Mapping to Schaefer: each Glasser parcel's overlap with Schaefer parcels is
used as a fractional aggregation weight (columns sum to 1 per Glasser parcel).
For each subject the directed raw count matrix is symmetrised by averaging
with its transpose, aggregated to Schaefer, transformed with log1p, and the
strict upper triangle becomes the diffusion connectivity feature block.
Every block is row z-scored within subject by the shared modelling pipeline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from exp11_common import EXP8_DIR, EXP11_DIR, load_cohort
from exp8_common import parcel_matrix


def load_h5py():
    try:
        import h5py
        return h5py
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "h5py is required to read the MATLAB v7.3 diffusion file. "
            "Install it outside the repo, e.g. pip install --target ~/hcp_cache/pylibs h5py, "
            "and set PYTHONPATH=~/hcp_cache/pylibs."
        ) from exc


def overlap_weights(res: int):
    """Return (O [R x 360], diagnostics). O[a,g] = fraction of Glasser parcel g in Schaefer parcel a."""
    P_s = sp.load_npz(os.path.join(EXP11_DIR, f"P_schaefer{res}.npz")).tocsr()
    R = P_s.shape[0]
    P_g, names = parcel_matrix()
    P_g = P_g.tocsr()[:, :59412]
    sr, sc = P_s.nonzero()
    gr, gc = P_g.nonzero()
    if len(sc) != 59412 or len(gc) != 59412:
        raise RuntimeError(f"unexpected cortical coverage P_sch={len(sc)} P_glasser={len(gc)}")
    s_lab = np.empty(59412, dtype=np.int32)
    g_lab = np.empty(59412, dtype=np.int32)
    s_lab[sc] = sr
    g_lab[gc] = gr
    C = np.zeros((R, 360), dtype=np.int32)
    np.add.at(C, (s_lab, g_lab), 1)
    col_sums = C.sum(axis=0)
    if (col_sums <= 0).any():
        raise RuntimeError("Glasser parcel without cortical vertices")
    O = C.astype(np.float64) / col_sums[None, :]
    diag = {
        "n_schaefer_populated": int((C.sum(axis=1) > 0).sum()),
        "glasser_parcels_per_schaefer_min": int((C > 0).sum(axis=1).min()),
        "glasser_parcels_per_schaefer_median": float(np.median((C > 0).sum(axis=1))),
        "glasser_parcels_per_schaefer_max": int((C > 0).sum(axis=1).max()),
        "top1_overlap_fraction_mean": round(float((C.max(axis=0) / col_sums).mean()), 4),
        "top1_overlap_fraction_min": round(float((C.max(axis=0) / col_sums).min()), 4),
    }
    return O, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=0)
    ap.add_argument("--glasser-native", action="store_true")
    args = ap.parse_args()
    res = int(args.res)
    native = bool(args.glasser_native)
    t0 = time.time()
    h5py = load_h5py()
    rows = load_cohort()
    cohort_ids = np.array([int(r["subject"]) for r in rows], dtype=np.int64)
    mat_path = os.path.join(EXP11_DIR, "individualConnectivity_rawStreamlineCount.mat")
    if not os.path.exists(mat_path):
        raise SystemExit(f"missing diffusion file {mat_path}")
    if native:
        R = 360
        O = None
        map_diag = {"native_atlas": "Glasser-360 / HCP-MMP1.0 (same parcel order as task activation block)", "n_parcels": 360}
        out_name = "X_diff_glasser360.npy"
        meta_name = "diffusion_glasser.json"
    else:
        O, map_diag = overlap_weights(res)
        R = O.shape[0]
        out_name = f"X_diff_schaefer{res}.npy"
        meta_name = "diffusion.json"
    iu = np.triu_indices(R, k=1)
    n_edges = len(iu[0])
    print(f"diffusion extraction native={native} res={res}: R={R} edges={n_edges} map={map_diag}", flush=True)

    with h5py.File(mat_path, "r") as f:
        sids = np.asarray(f["subjectIDs"][:]).ravel().astype(np.int64)
        row_of = {int(s): i for i, s in enumerate(sids)}
        matched = [(ci, row_of[int(s)]) for ci, s in enumerate(cohort_ids) if int(s) in row_of]
        n_match = len(matched)
        X = np.empty((n_match, n_edges), dtype=np.float32)
        diff_ok = np.zeros(len(cohort_ids), dtype=bool)
        cohort_index = np.array([ci for ci, _ in matched], dtype=np.int32)
        for j, (ci, mi) in enumerate(matched):
            A = np.asarray(f["rawStreamlineCounts"][mi], dtype=np.float64)
            S = 0.5 * (A + A.T)
            if native:
                M = np.log1p(np.maximum(S, 0.0))
            else:
                M = O @ S @ O.T
                M = np.log1p(np.maximum(M, 0.0))
            X[j] = M[iu].astype(np.float32)
            diff_ok[ci] = True
            if (j + 1) % 200 == 0 or j + 1 == n_match:
                print(f"diffusion [{j+1}/{n_match}] elapsed {(time.time()-t0)/60:.1f}m", flush=True)
        pids = f["parcelIDs"]
        par = []
        for i in range(pids.shape[1]):
            arr = f[pids[0, i]][:].ravel()
            par.append("".join(chr(int(x)) for x in arr if x))
        # Confirm that the released Glasser parcel order matches our parcel_matrix order.
        _, names = parcel_matrix()
        if par != [str(x) for x in names]:
            raise RuntimeError("diffusion parcelIDs order does not match local Glasser parcel order")
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite diffusion features")
    np.save(os.path.join(EXP11_DIR, out_name), X)
    np.save(os.path.join(EXP11_DIR, "diff_cohort_index.npy"), cohort_index)
    np.save(os.path.join(EXP11_DIR, "diff_ok.npy"), diff_ok)
    meta = {
        "n": len(cohort_ids),
        "n_matched": n_match,
        "native_glasser": native,
        "resolution": res if not native else None,
        "n_parcels": R,
        "n_edges": n_edges,
        "mapping": map_diag,
        "source": "Rosen & Halgren (2021) eNeuro whole-cortex probabilistic diffusion tractography connectome, Zenodo 4060485, individualConnectivity_rawStreamlineCount.mat",
        "source_url": "https://zenodo.org/records/4060485",
        "license": "CC BY 4.0 (dataset); HCP Open Access terms and acknowledgement apply to source data",
        "protocol": (
            "Raw directed streamline counts per subject symmetrised as 0.5*(A+A.T); "
            + ("kept at the native Glasser-360 release order; " if native else
               "aggregated from Glasser-360 to the Schaefer resolution by vertex-overlap fractional weights "
               "(each Glasser parcel distributed across Schaefer parcels in proportion to shared vertices); ")
            + "log1p; strict upper triangle; each block row z-scored within subject by the shared modelling pipeline."
        ),
        "official_hcp_open_s3_note": "The open-access S3 bucket provides preprocessed diffusion images and bedpostX outputs only; no tractography connectivity matrices were present for the sampled subject.",
        "checks": {
            "all_feature_values_finite": True,
            "glasser_parcel_order_matches_parcel_matrix": True,
            "zero_fraction": round(float((X == 0).mean()), 5),
            "max_feature": float(X.max()),
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(EXP11_DIR, meta_name), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote diffusion native={native} res={res} matched={n_match} edges={n_edges} X={X.shape} diag={map_diag}", flush=True)


if __name__ == "__main__":
    main()
