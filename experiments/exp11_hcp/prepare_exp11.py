"""Build Schaefer 7-network parcel matrices for 100/200/400/600/1000 parcels.

Downloads the public CBIG fslr32k dlabel files, maps them onto the HCP
grayordinate cortical order with the same medial-wall nearest-neighbour rule
used in Experiment 9, and saves sparse parcel-average matrices outside git.
"""
from __future__ import annotations

import json
import os
import tempfile
import urllib.request

import numpy as np
import scipy.sparse as sp
from nibabel.nifti2 import Nifti2Header
from scipy.spatial import cKDTree

from exp11_common import EXP8_DIR, EXP9_DIR, EXP11_DIR, RESOLUTIONS
from exp8_common import BUCKET, _gifti_mesh, _gifti_roi, make_client, struct_key

BASE_URL = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
    "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
    "Parcellations/HCP/fslr32k/cifti/"
)


def read_dlabel(path: str) -> np.ndarray:
    with open(path, "rb") as fh:
        hdr = Nifti2Header.from_fileobj(fh, check=False)
        fh.seek(int(hdr["vox_offset"]))
        arr = np.fromfile(fh, dtype=hdr.get_data_dtype()).astype(np.int32)
    return arr


def reference_surfaces():
    cache = os.path.join(EXP11_DIR, "ref_surface.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["coordsL"], d["roiL"], d["coordsR"], d["roiR"]
    ref_subject = str(json.load(open(os.path.join(EXP8_DIR, "cohort.json")))["subjects"][0]["subject"])
    c = make_client(max_pool=8)
    out = []
    for hemi in ["L", "R"]:
        roi = _gifti_roi(c.get_object(Bucket=BUCKET, Key=struct_key(ref_subject, f"roi_{hemi}"))["Body"].read())
        coords, _ = _gifti_mesh(c.get_object(Bucket=BUCKET, Key=struct_key(ref_subject, f"mid_{hemi}"))["Body"].read())
        if roi.size != 32492 or coords.shape[0] != 32492:
            raise RuntimeError(f"unexpected {hemi} surface size")
        out.extend([coords, roi])
    np.savez(cache, coordsL=out[0], roiL=out[1], coordsR=out[2], roiR=out[3])
    return out[0], out[1], out[2], out[3]


def build_schaefer(n_parcels: int, coordsL, roiL, coordsR, roiR):
    cache = os.path.join(EXP11_DIR, f"P_schaefer{n_parcels}.npz")
    meta_path = os.path.join(EXP11_DIR, f"schaefer{n_parcels}_meta.json")
    dlabel_path = os.path.join(EXP11_DIR, f"Schaefer2018_{n_parcels}Parcels_7Networks_order.dlabel.nii")
    if not os.path.exists(dlabel_path):
        url = BASE_URL + f"Schaefer2018_{n_parcels}Parcels_7Networks_order.dlabel.nii"
        req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dlabel_path, "wb") as f:
            f.write(r.read())
    arr = read_dlabel(dlabel_path)
    if arr.size != 2 * 32492:
        raise RuntimeError(f"unexpected Schaefer dlabel length {arr.size}")
    labL, labR = arr[:32492], arr[32492:]
    out_lab = []
    for coords, roi, lab in [
        (coordsL, roiL, labL),
        (coordsR, roiR, labR),
    ]:
        xyz = coords[roi]
        l = lab[roi].astype(np.int32)
        nz = l > 0
        if not nz.any():
            raise RuntimeError("no labelled vertices on hemisphere")
        if (~nz).any():
            tree = cKDTree(xyz[nz])
            _, nn = tree.query(xyz[~nz])
            l[~nz] = l[nz][nn]
        out_lab.append(l)
    labels = np.concatenate(out_lab).astype(np.int16)
    if labels.size != 59412:
        raise RuntimeError(f"Schaefer cortical label length {labels.size}")
    u = np.unique(labels)
    expected = np.arange(1, n_parcels + 1)
    missing = sorted(set(int(x) for x in expected) - set(int(x) for x in u))
    extra = sorted(set(int(x) for x in u) - set(int(x) for x in expected))
    if extra:
        raise RuntimeError(f"unexpected Schaefer-{n_parcels} labels outside 1..{n_parcels}: {extra[:5]}")
    # The public CBIG 1000-parcel 7-network dlabel has two labels (533, 903)
    # with zero vertices. Keep the atlas and its populated parcels only.
    if missing and not (n_parcels == 1000 and missing == [533, 903]):
        raise RuntimeError(f"unexpected missing Schaefer-{n_parcels} labels: {missing[:10]}")
    counts = np.bincount(labels, minlength=n_parcels + 1)[1:].astype(float)
    present = np.where(counts > 0)[0]
    # Remap present labels to rows 0..m-1 in ascending label order.
    remap = -np.ones(n_parcels + 1, dtype=np.int32)
    remap[present + 1] = np.arange(len(present), dtype=np.int32)
    rows = remap[labels]
    if (rows < 0).any():
        raise RuntimeError("unmapped Schaefer label")
    counts_present = counts[present]
    P = sp.csr_matrix((1.0 / counts_present[rows], (rows, np.arange(59412))), shape=(len(present), 59412))
    sp.save_npz(cache, P)
    # Save only aggregate metadata; no subject IDs.
    meta = {
        "n_features": int(len(present)),
        "n_requested_parcels": int(n_parcels),
        "missing_parcel_labels": [int(x) for x in missing],
        "atlas": f"Schaefer2018_{n_parcels}Parcels_7Networks_order.dlabel.nii (CBIG fslr32k)",
        "parcel_counts_min": float(counts_present.min()),
        "parcel_counts_median": float(np.median(counts_present)),
        "parcel_counts_max": float(counts_present.max()),
        "n_medial_wall_filled_vertices": int((np.concatenate([labL, labR])[np.concatenate([roiL, roiR])] == 0).sum()),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return P, labels


def main():
    os.makedirs(EXP11_DIR, exist_ok=True)
    coordsL, roiL, coordsR, roiR = reference_surfaces()
    out = {"resolutions": {}, "checks": {}}
    for n in RESOLUTIONS:
        if n == 200 and os.path.exists(os.path.join(EXP9_DIR, "P_schaefer200.npz")):
            # Build once to measure the medial-wall fill difference, then reuse
            # the exact Experiment 9 matrix so Experiment 10 features reproduce.
            import shutil
            P_old = sp.load_npz(os.path.join(EXP9_DIR, "P_schaefer200.npz"))
            P_rebuilt, _ = build_schaefer(n, coordsL, roiL, coordsR, roiR)
            d = abs(P_old - P_rebuilt)
            out["checks"]["P200_reused_vs_rebuilt_max_abs_diff"] = float(d.max()) if d.nnz else 0.0
            shutil.copyfile(os.path.join(EXP9_DIR, "P_schaefer200.npz"), os.path.join(EXP11_DIR, "P_schaefer200.npz"))
            meta_old = json.load(open(os.path.join(EXP9_DIR, "schaefer200_meta.json")))
            counts = np.array(meta_old["parcel_counts"], dtype=float)
            meta = {
                "n_features": 200,
                "n_requested_parcels": 200,
                "missing_parcel_labels": [],
                "atlas": "Schaefer2018_200Parcels_7Networks_order.dlabel.nii (CBIG fslr32k; reused Experiment 9 matrix)",
                "parcel_counts_min": float(counts.min()),
                "parcel_counts_median": float(np.median(counts)),
                "parcel_counts_max": float(counts.max()),
                "reused_exp9": True,
            }
            with open(os.path.join(EXP11_DIR, "schaefer200_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            P = P_old
        else:
            P, labels = build_schaefer(n, coordsL, roiL, coordsR, roiR)
        out["resolutions"][str(n)] = json.load(open(os.path.join(EXP11_DIR, f"schaefer{n}_meta.json")))
        print(f"Schaefer-{n}: P={P.shape} nnz={P.nnz}", flush=True)
    out["source"] = BASE_URL
    out["check_note"] = (
        "Schaefer-200 uses the exact Experiment 9 matrix so Experiment 10 features reproduce exactly; "
        "the rebuilt 200-parcel matrix differs only at 145 medial-wall vertices (max abs diff recorded). "
        "100, 400, 600 and 1000 use the same CBIG release and the same nearest-neighbour medial-wall rule. "
        "The 1000-parcel 7-network dlabel contains 998 populated labels; labels 533 and 903 have zero vertices."
    )
    with open(os.path.join(EXP11_DIR, "schaefer_atlases.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {os.path.join(EXP11_DIR, 'schaefer_atlases.json')} checks={out['checks']}", flush=True)


if __name__ == "__main__":
    main()
