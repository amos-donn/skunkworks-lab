"""Rebuild Glasser-360 structural features with the fixed parcel mapping.

Experiment 21.  For each of the 960 exp20 record subjects, read the small HCP
structural derivatives (thickness and MyelinMap_BC dscalars, midthickness
surfaces and atlasroi masks, FreeSurfer aseg.stats) from the HCP open S3
bucket, average cortical thickness and myelin inside the fixed Glasser-360
parcels, sum midthickness vertex areas inside each fixed parcel, and keep the
17 aseg subcortical volumes.  The fixed exp7 parcel_matrix() is used; the old
exp8 Glasser thickness/myelin block used the buggy pairing.

Features stay outside git under ~/hcp_cache/exp21_blocks/.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in ["exp13_contrasts", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp13_contrasts_common import load_exp13_cohort  # noqa: E402
from exp7_common import BUCKET, N_VERTS, parcel_matrix  # noqa: E402
from exp8_common import (  # noqa: E402
    N_CORT,
    N_PARCELS,
    _gifti_mesh,
    _gifti_roi,
    dscalar_values,
    make_client,
    parse_aseg_subcortical,
    struct_key,
)

CACHE = os.path.expanduser("~/hcp_cache/exp21_blocks")
PER_DIR = os.path.join(CACHE, "struct_per_subject")
_LOCK = threading.Lock()
_CLIENT = None


def client():
    global _CLIENT
    if _CLIENT is None:
        with _LOCK:
            if _CLIENT is None:
                _CLIENT = make_client(max_pool=96)
    return _CLIENT


def vertex_areas(mid_L_raw, mid_R_raw, roi_L_raw, roi_R_raw):
    coords_L, faces_L = _gifti_mesh(mid_L_raw)
    coords_R, faces_R = _gifti_mesh(mid_R_raw)
    roi_L = _gifti_roi(roi_L_raw)
    roi_R = _gifti_roi(roi_R_raw)
    if int(roi_L.sum()) + int(roi_R.sum()) != N_CORT:
        raise RuntimeError("atlasroi vertex count mismatch")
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


def process_one(subj: str, Pc, n_per):
    out = os.path.join(PER_DIR, f"{subj}.npz")
    if os.path.exists(out):
        return subj, "skip", 0.0
    t0 = time.time()
    c = client()
    for attempt in range(4):
        try:
            def raw(kind):
                k = struct_key(subj, kind)
                return c.get_object(Bucket=BUCKET, Key=k)["Body"].read()

            thick_v = dscalar_values(raw("thickness"))
            myelin_v = dscalar_values(raw("myelin"))
            varea = vertex_areas(raw("mid_L"), raw("mid_R"), raw("roi_L"), raw("roi_R"))
            subcort = parse_aseg_subcortical(raw("aseg"))
            thick = np.asarray(Pc @ thick_v, dtype=np.float32)
            myelin = np.asarray(Pc @ myelin_v, dtype=np.float32)
            area = np.asarray((Pc @ varea) * n_per, dtype=np.float32)
            if not (np.isfinite(thick).all() and np.isfinite(myelin).all() and np.isfinite(area).all() and np.isfinite(subcort).all()):
                raise RuntimeError("non-finite structural feature")
            if (area <= 0).any():
                raise RuntimeError("non-positive parcel area")
            tmp = out + ".tmp.npz"
            np.savez(tmp, thickness=thick, area=area, myelin=myelin, subcortical=subcort.astype(np.float32))
            os.replace(tmp, out)
            return subj, "ok", time.time() - t0
        except Exception as exc:  # noqa: BLE001
            if attempt == 3:
                return subj, f"error:{type(exc).__name__}:{exc}", time.time() - t0
            time.sleep(1.0 + attempt)
    return subj, "unreachable", time.time() - t0


def main():
    os.makedirs(PER_DIR, exist_ok=True)
    P, names = parcel_matrix()
    Pc = P[:, :N_CORT].tocsr()
    if Pc.shape != (N_PARCELS, N_CORT):
        raise RuntimeError(f"bad fixed parcel matrix {Pc.shape}")
    n_per = np.asarray((Pc != 0).sum(axis=1)).ravel().astype(np.float64)
    row_sums = np.asarray(Pc.sum(axis=1)).ravel()
    if not np.allclose(row_sums, 1.0) or int((Pc != 0).sum()) != N_CORT:
        raise RuntimeError("fixed parcel matrix coverage check failed")
    cohort = load_exp13_cohort()
    subjects = [str(s) for s in cohort["subjects"]]
    if len(subjects) != 960:
        raise RuntimeError(f"expected 960 subjects, got {len(subjects)}")
    todo = [s for s in subjects if not os.path.exists(os.path.join(PER_DIR, f"{s}.npz"))]
    print(f"exp21 structural extraction: target={len(subjects)} todo={len(todo)}", flush=True)
    t0 = time.time()
    done = 0
    errors = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_one, s, Pc, n_per): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                subj, status, dt = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors.append((s, f"{type(exc).__name__}: {exc}"))
                continue
            done += 1
            if status.startswith("error") or status == "unreachable":
                errors.append((subj, status))
            if done % 100 == 0 or done == len(todo) or done <= 3:
                print(f"struct [{done}/{len(todo)}] elapsed={(time.time()-t0)/60:.1f}m errors={len(errors)} last={subj} {status}", flush=True)
    if errors:
        raise RuntimeError(f"structural extraction errors: {errors[:5]}")

    # Combine aligned to the 960 record subjects.
    n = len(subjects)
    thick = np.zeros((n, N_PARCELS), dtype=np.float32)
    area = np.zeros((n, N_PARCELS), dtype=np.float32)
    myelin = np.zeros((n, N_PARCELS), dtype=np.float32)
    subcort = np.zeros((n, 17), dtype=np.float32)
    for i, s in enumerate(subjects):
        d = np.load(os.path.join(PER_DIR, f"{s}.npz"))
        thick[i] = d["thickness"]
        area[i] = d["area"]
        myelin[i] = d["myelin"]
        subcort[i] = d["subcortical"]

    old = np.load(os.path.expanduser("~/hcp_cache/exp8/X_struct.npy"), mmap_mode="r")
    idx = cohort["idx"]
    old960 = np.asarray(old[idx], dtype=np.float32)
    # Old exp8 area and subcortical were label-based; thickness/myelin used the buggy P.
    area_max_diff = float(np.max(np.abs(area - old960[:, 360:720])))
    subcort_max_diff = float(np.max(np.abs(subcort - old960[:, 1080:1097])))
    def profile_r(a, b):
        rs = []
        for i in range(0, n, 10):
            rs.append(float(np.corrcoef(a[i], b[i])[0, 1]))
        return float(np.mean(rs))
    val = {
        "n": n,
        "shape_thickness": list(thick.shape),
        "shape_area": list(area.shape),
        "shape_myelin": list(myelin.shape),
        "shape_subcortical": list(subcort.shape),
        "method": "fixed exp7 parcel_matrix (label-to-vertex) applied to MSMAll 32k dscalars and midthickness vertex areas; edges of cortical blocks are Glasser-360 parcels; subcortical 17 volume block unchanged.",
        "old_exp8_comparison": {
            "area_max_abs_diff_old_vs_fixed": area_max_diff,
            "subcortical_max_abs_diff_old_vs_fixed": subcort_max_diff,
            "thickness_profile_pearson_sampled_mean_old_buggy_vs_fixed": round(profile_r(old960[:, :360], thick), 6),
            "myelin_profile_pearson_sampled_mean_old_buggy_vs_fixed": round(profile_r(old960[:, 720:1080], myelin), 6),
            "area_profile_pearson_sampled_mean_old_vs_fixed": round(profile_r(old960[:, 360:720], area), 6),
            "subcortical_profile_pearson_sampled_mean_old_vs_fixed": round(profile_r(old960[:, 1080:1097], subcort), 6),
        },
        "area_total_median_mm2": round(float(np.median(area.sum(axis=1))), 4),
        "all_finite": bool(np.isfinite(thick).all() and np.isfinite(area).all() and np.isfinite(myelin).all() and np.isfinite(subcort).all()),
        "all_area_positive": bool((area > 0).all()),
        "runtime_s": round(time.time() - t0, 1),
    }
    out_path = os.path.join(CACHE, "X_struct_glasser360_corrected.npz")
    np.savez(
        out_path,
        thickness=thick, area=area, myelin=myelin, subcortical=subcort,
    )
    with open(os.path.join(CACHE, "structural_rebuild_validation.json"), "w") as f:
        json.dump(val, f, indent=2)
    print(json.dumps(val, indent=2), flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
