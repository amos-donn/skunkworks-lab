"""Experiment 11 structural extraction at all Schaefer resolutions.

For every cohort subject, streams the same four structural measurements used
in Experiment 8 (cortical thickness, midthickness surface area, T1w/T2w
myelin, 17 FreeSurfer aseg subcortical volumes) and reduces the three cortical
maps onto Schaefer 100/200/400/600/1000. Raw files are never saved; only
per-subject feature vectors stay in ~/hcp_cache/exp11 (outside git).
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

from exp11_common import EXP11_DIR, RESOLUTIONS, load_cohort
from exp8_common import (
    BUCKET,
    N_CORT,
    _full_parcel_matrix,
    _gifti_mesh,
    _gifti_roi,
    dscalar_values,
    make_client,
    parse_aseg_subcortical,
    struct_key,
)

_TL = threading.local()


def client():
    if not hasattr(_TL, "c"):
        _TL.c = make_client(max_pool=6)
    return _TL.c


def vertex_areas(mid_L_raw, mid_R_raw, roi_L_raw, roi_R_raw):
    """Return 59,412 cortical vertex areas in HCP grayordinate order."""
    coords_L, faces_L = _gifti_mesh(mid_L_raw)
    coords_R, faces_R = _gifti_mesh(mid_R_raw)
    roi_L = _gifti_roi(roi_L_raw)
    roi_R = _gifti_roi(roi_R_raw)
    nL, nR = int(roi_L.sum()), int(roi_R.sum())
    if nL + nR != N_CORT:
        raise RuntimeError(f"atlasroi vertex counts {nL}+{nR} != {N_CORT}")
    parts = []
    for coords, faces, roi in [(coords_L, faces_L, roi_L), (coords_R, faces_R, roi_R)]:
        v0 = coords[faces[:, 0]]
        v1 = coords[faces[:, 1]]
        v2 = coords[faces[:, 2]]
        fareas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        varea = np.zeros(len(coords), dtype=np.float64)
        for j in range(3):
            np.add.at(varea, faces[:, j], fareas / 3.0)
        parts.append(varea[roi])
    return np.concatenate(parts).astype(np.float32)


def process_one(subj: str, Ps: dict[int, sp.csr_matrix], counts: dict[int, np.ndarray]) -> dict:
    out = os.path.join(EXP11_DIR, "struct_per_subject", f"{subj}.npz")
    if os.path.exists(out):
        return {"subject": subj, "skipped": True}
    t0 = time.time()
    c = client()
    for attempt in range(3):
        try:
            raw = lambda k: c.get_object(Bucket=BUCKET, Key=k)["Body"].read()
            thick_v = dscalar_values(raw(struct_key(subj, "thickness")))
            myelin_v = dscalar_values(raw(struct_key(subj, "myelin")))
            varea = vertex_areas(
                raw(struct_key(subj, "mid_L")),
                raw(struct_key(subj, "mid_R")),
                raw(struct_key(subj, "roi_L")),
                raw(struct_key(subj, "roi_R")),
            )
            subcort = parse_aseg_subcortical(raw(struct_key(subj, "aseg")))
            d = {"subcortical": subcort}
            for r in RESOLUTIONS:
                P = Ps[r]
                thick = (P @ thick_v).astype(np.float32)
                myelin = (P @ myelin_v).astype(np.float32)
                # Area is total parcel surface area, not mean vertex area.
                area = ((P @ varea) * counts[r]).astype(np.float32)
                if not (np.isfinite(thick).all() and np.isfinite(myelin).all() and np.isfinite(area).all()):
                    raise RuntimeError(f"non-finite structural values at res {r}")
                if (area <= 0).any():
                    raise RuntimeError(f"non-positive parcel area at res {r}")
                d[f"thickness_{r}"] = thick
                d[f"area_{r}"] = area
                d[f"myelin_{r}"] = myelin
            tmp = out + ".tmp.npz"
            np.savez(tmp, **d)
            os.replace(tmp, out)
            return {"subject": subj, "skipped": False, "sec": time.time() - t0}
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                return {"subject": subj, "error": f"{type(exc).__name__}: {exc}"}
            time.sleep(2 + 2 * attempt)
    return {"subject": subj, "error": "unreachable"}


def combine() -> None:
    rows = load_cohort()
    subjects = np.array([r["subject"] for r in rows], dtype=str)
    n = len(subjects)
    shapes = {r: int(sp.load_npz(os.path.join(EXP11_DIR, f"P_schaefer{r}.npz")).shape[0]) for r in RESOLUTIONS}
    out = {
        r: {
            "thickness": np.zeros((n, shapes[r]), dtype=np.float32),
            "area": np.zeros((n, shapes[r]), dtype=np.float32),
            "myelin": np.zeros((n, shapes[r]), dtype=np.float32),
            "subcortical": np.zeros((n, 17), dtype=np.float32),
        }
        for r in RESOLUTIONS
    }
    missing = []
    for i, s in enumerate(subjects):
        p = os.path.join(EXP11_DIR, "struct_per_subject", f"{s}.npz")
        if not os.path.exists(p):
            missing.append(s)
            continue
        d = np.load(p)
        for r in RESOLUTIONS:
            out[r]["thickness"][i] = d[f"thickness_{r}"]
            out[r]["area"][i] = d[f"area_{r}"]
            out[r]["myelin"][i] = d[f"myelin_{r}"]
            out[r]["subcortical"][i] = d["subcortical"]
    if missing:
        print(f"missing structural features for {len(missing)} subjects: {missing[:8]}", flush=True)
    X8 = np.load(os.path.expanduser("~/hcp_cache/exp8/X_struct.npy"))
    sub_diff = float(np.max(np.abs(out[200]["subcortical"] - X8[:, 1080:1097])))
    area_sums = {}
    for r in RESOLUTIONS:
        sums = out[r]["area"].sum(axis=1)
        area_sums[str(r)] = float(np.median(sums))
        np.savez(
            os.path.join(EXP11_DIR, f"X_struct_schaefer{r}.npz"),
            thickness=out[r]["thickness"],
            area=out[r]["area"],
            myelin=out[r]["myelin"],
            subcortical=out[r]["subcortical"],
        )
    # Total cortical surface area per subject must be nearly identical across
    # resolutions (same mesh, same cortical vertices, different grouping).
    ref = out[200]["area"].sum(axis=1)
    max_rel = 0.0
    for r in RESOLUTIONS:
        rel = np.max(np.abs(out[r]["area"].sum(axis=1) - ref) / ref)
        max_rel = max(max_rel, float(rel))
    checks = {
        "subcortical_max_abs_diff_vs_exp8": sub_diff,
        "area_total_median_mm2_by_resolution": area_sums,
        "area_total_max_relative_diff_across_resolutions": max_rel,
        "n_subjects": n,
        "n_missing": len(missing),
    }
    meta = {
        "n": n,
        "resolutions": {str(r): shapes[r] for r in RESOLUTIONS},
        "structural_blocks": ["thickness", "area", "myelin", "subcortical"],
        "subcortical_names": [
            "Left-Thalamus-Proper", "Right-Thalamus-Proper", "Left-Caudate", "Right-Caudate",
            "Left-Putamen", "Right-Putamen", "Left-Pallidum", "Right-Pallidum",
            "Left-Hippocampus", "Right-Hippocampus", "Left-Amygdala", "Right-Amygdala",
            "Left-Accumbens-area", "Right-Accumbens-area", "Left-VentralDC", "Right-VentralDC",
            "Brain-Stem",
        ],
        "source": "HCP open release MSMAll 32k_fs_LR thickness and MyelinMap_BC dscalars, MSMAll midthickness meshes and atlasroi masks, FreeSurfer aseg.stats; same inputs as Experiment 8.",
        "checks": checks,
    }
    if sub_diff != 0.0:
        raise RuntimeError(f"subcortical volumes differ from Experiment 8: {sub_diff}")
    with open(os.path.join(EXP11_DIR, "struct.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"combined exp11 structural: shapes={shapes} checks={checks}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(os.path.join(EXP11_DIR, "struct_per_subject"), exist_ok=True)
    rows = load_cohort()
    subjects = [r["subject"] for r in rows]
    Ps = {r: sp.load_npz(os.path.join(EXP11_DIR, f"P_schaefer{r}.npz")) for r in RESOLUTIONS}
    # Number of cortical vertices per parcel (P rows hold 1/count, so P.sum is 1).
    counts = {r: np.asarray((Ps[r] != 0).sum(axis=1)).ravel().astype(np.float64) for r in RESOLUTIONS}
    todo = [s for s in subjects if not os.path.exists(os.path.join(EXP11_DIR, "struct_per_subject", f"{s}.npz"))]
    print(f"exp11 structural extraction: {len(todo)} subjects to process (of {len(subjects)}); resolutions={RESOLUTIONS}", flush=True)
    t0 = time.time()
    done = errs = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, s, Ps, counts) for s in todo]
        for fut in futs:
            r = fut.result()
            done += 1
            if "error" in r:
                errs += 1
                print(f"ERROR {r['subject']}: {r['error']}", flush=True)
            if done % 50 == 0 or done == len(todo):
                print(f"exp11 struct [{done}/{len(todo)}] elapsed {(time.time()-t0)/60:.1f}m errors={errs}", flush=True)
    if errs:
        raise SystemExit(f"{errs} subjects failed; re-run to retry")
    combine()


if __name__ == "__main__":
    main()
