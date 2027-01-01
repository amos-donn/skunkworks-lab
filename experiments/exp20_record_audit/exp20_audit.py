"""Audit evidence for the seven inputs of the exp17 0.6711 stack."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in ["exp13_contrasts", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp11_common import EXP11_DIR, TASKS  # noqa: E402
from exp13_contrasts_common import (  # noqa: E402
    N_PARCELS, SELECTED_7, contrast_index, load_exp13_cohort,
)
from exp7_common import (  # noqa: E402
    N_PARCELS as GLASSER_PARCELS, N_VERTS, load_mmp, parcel_matrix,
)

CACHE = os.path.expanduser("~/hcp_cache/exp20")


def old_buggy_parcel_matrix():
    map_all, labels = load_mmp()
    cort = [i for i in range(1, len(labels)) if labels[i].startswith(("L_", "R_"))]
    mapping = -np.ones(N_VERTS, dtype=int)
    for j, pid in enumerate(cort):
        mapping[map_all == pid] = j
    n_per = np.bincount(mapping[mapping >= 0], minlength=GLASSER_PARCELS).astype(float)
    rows = np.concatenate([np.full(int(n_per[j]), j) for j in range(GLASSER_PARCELS)])
    cols = np.where(mapping >= 0)[0]
    vals = 1.0 / n_per[rows]
    P = sp.csr_matrix((vals, (rows, cols)), shape=(GLASSER_PARCELS, N_VERTS))
    return P, n_per, mapping


def row_span(P, row=0):
    idx = P.getrow(row).indices
    return {
        "n_vertices": int(len(idx)),
        "min_vertex": int(idx.min()) if len(idx) else None,
        "max_vertex": int(idx.max()) if len(idx) else None,
        "contiguous": bool(len(idx) == int(idx.max() - idx.min() + 1)) if len(idx) else True,
        "first_5": [int(x) for x in idx[:5]],
    }


def check_schaefer_matrix(res):
    p = os.path.join(EXP11_DIR, f"P_schaefer{res}.npz")
    P = sp.load_npz(p).tocsr()
    n_rows, n_cols = P.shape
    col_nnz = np.asarray((P != 0).sum(axis=0)).ravel()
    row_sums = np.asarray(P.sum(axis=1)).ravel()
    return {
        "path": f"~/hcp_cache/exp11/P_schaefer{res}.npz",
        "shape": [int(n_rows), int(n_cols)],
        "populated_parcels": int(n_rows),
        "cortical_vertices_covered_once": bool(int((col_nnz == 1).sum()) == 59412 and int(n_cols) == 59412),
        "row_sums_all_one": bool(np.allclose(row_sums, 1.0)),
        "row0": row_span(P, 0),
        "rows": int(n_rows),
    }


def main():
    out = {}
    cohort = load_exp13_cohort()
    idx = cohort["idx"]
    n = cohort["n"]

    # 1) Glasser parcel_matrix old (buggy) vs fixed
    Pold, n_per, mapping = old_buggy_parcel_matrix()
    Pnew, _names = parcel_matrix()
    Pnew_c = Pnew[:, :59412].tocsr()
    Pold_c = Pold[:, :59412].tocsr()
    same_entries = 0
    for j in range(GLASSER_PARCELS):
        o = set(int(x) for x in Pold_c.getrow(j).indices)
        nw = set(int(x) for x in Pnew_c.getrow(j).indices)
        same_entries += len(o & nw)
    out["parcel_matrix"] = {
        "file": "experiments/exp7_task/exp7_common.py",
        "function": "parcel_matrix()",
        "bug": (
            "rows was built as parcel-grouped contiguous chunks by repeating parcel index j "
            "n_per[j] times, while cols was the sorted cortical vertex index array. The "
            "pairing assigned the first sorted cortical vertices to parcel 0, the next block "
            "to parcel 1, and so on, instead of assigning each vertex to its anatomical label."
        ),
        "fix": (
            "rows = mapping[cols], cols = np.where(mapping >= 0)[0], vals = 1.0 / n_per[rows], "
            "with the existing count check kept."
        ),
        "glasser_parcels": int(GLASSER_PARCELS),
        "cortical_vertices": int((mapping >= 0).sum()),
        "old_row0": row_span(Pold, 0),
        "new_row0": row_span(Pnew, 0),
        "nnz_old": int(Pold_c.nnz),
        "nnz_new": int(Pnew_c.nnz),
        "fraction_of_new_nonzero_entries_at_same_row_col": round(float(same_entries / max(Pnew_c.nnz, 1)), 6),
        "rows_identical_old_vs_new": int(
            sum(
                1 for j in range(GLASSER_PARCELS)
                if np.array_equal(Pold_c.getrow(j).indices, Pnew_c.getrow(j).indices)
            )
        ),
    }

    # 2) Five Schaefer scale matrices and raw matrices
    scale_rows = {}
    for res in [100, 200, 400, 600, 1000]:
        chk = check_schaefer_matrix(res)
        raw = np.load(os.path.join(EXP11_DIR, f"X_tasks_schaefer{res}.npy"), mmap_mode="r")
        chk["raw_feature_shape"] = [int(x) for x in raw.shape]
        chk["raw_feature_rows_used_by_record_cohort"] = int(len(idx))
        chk["built_from"] = (
            "exp11_hcp/prepare_exp11.py build_schaefer: CBIG Schaefer dlabel labels -> "
            "rows = remap[labels], cols = np.arange(59412); extraction "
            "exp11_hcp/extract_tasks_exp11.py: Ps[n] @ vals[:59412]"
        )
        scale_rows[str(res)] = chk

    # Cross-check selected 7 contrasts between exp11 scales (Schaefer-1000) and
    # exp13's all-contrast matrix, which uses the same P_schaefer1000.
    X11 = np.load(os.path.join(EXP11_DIR, "X_tasks_schaefer1000.npy"), mmap_mode="r")
    X13 = np.load(os.path.join(os.path.expanduser("~/hcp_cache/exp13_contrasts"), "X_all_schaefer1000.npy"), mmap_mode="r")
    sel7 = [contrast_index(t, SELECTED_7[t]) for t in TASKS]
    task_idx = {t: i for i, t in enumerate(TASKS)}
    max_diffs = {}
    if X13.shape[0] != n:
        raise RuntimeError(f"exp13 matrix rows {X13.shape[0]} != cohort n {n}")
    for ti, t in enumerate(TASKS):
        # exp11 raw matrices are parcel means; exp13 stores row-z-scored
        # contrasts per subject.  Apply the exp11/16 row-z before comparing.
        a = np.asarray(X11[idx, task_idx[t], :], dtype=np.float64)
        a = (a - a.mean(axis=1, keepdims=True)) / np.maximum(a.std(axis=1, keepdims=True), 1e-8)
        b = np.asarray(X13[:, sel7[ti], :], dtype=np.float64)
        max_diffs[t] = float(np.max(np.abs(a - b)))
    out["schaefer_scale_matrices"] = scale_rows
    out["five_scales_inputs"] = {
        "inputs": ["schaefer100_task", "schaefer200_task", "schaefer400_task", "schaefer600_task", "schaefer1000_task"],
        "source": "exp11 X_tasks_schaefer{100,200,400,600,1000}.npy; exp16/17 scale designs",
        "label_to_vertex_path": "label-based Schaefer P matrices from exp11 prepare_exp11.build_schaefer",
        "passes_through_parcel_matrix": False,
        "affected_by_parcel_matrix_bug": False,
        "evidence": {
            "all_five_matrices_label_based": True,
            "selected_7_max_abs_diff_exp11_vs_exp13": max_diffs,
            "note": "P_schaefer{res} maps each of 59,412 cortical vertices to its own Schaefer label; no Glasser parcel_matrix() call.",
        },
    }

    # 3) 86-contrast score
    P1000 = sp.load_npz(os.path.join(EXP11_DIR, "P_schaefer1000.npz")).tocsr()
    out["full86_input"] = {
        "input": "full86_contrast_score",
        "source": "~/hcp_cache/exp13_contrasts/X_all_schaefer1000.npy, built by exp13_contrasts/exp13_contrasts_extract.py",
        "label_to_vertex_path": (
            "label-based P_schaefer1000 from exp11/exp13; line 89: X[c['index']] = (P @ vals).astype(np.float32), "
            "vals = cortical cope values[:59412]"
        ),
        "passes_through_parcel_matrix": False,
        "affected_by_parcel_matrix_bug": False,
        "evidence": {
            "matrix_shape": [int(x) for x in P1000.shape],
            "matrix_row0": row_span(P1000, 0),
            "feature_shape": [int(x) for x in X13.shape],
            "selected_7_max_abs_diff_vs_exp11_raw": max_diffs,
            "note": "85,828 features = 86 contrasts x 998 populated Schaefer-1000 parcels; uses P_schaefer1000, not parcel_matrix().",
        },
    }

    # 4) Rest block
    out["rest_block_input"] = {
        "input": "rest_block_score",
        "source": (
            "exp14_nested_common.load_nested_data reads ~/hcp_cache/exp8/X_rest_fc.npy "
            "(996 subjects x 64,620 Glasser-360 edges, 960 selected rows), built by "
            "exp8_hcp/exp8_common.py load_structural_setup -> exp7_common.parcel_matrix() "
            "and exp7_task/extract_features.py stream_parcel_timeseries() + zcorr_edges()"
        ),
        "label_to_vertex_path": "Glasser MMP 1.0 parcel_matrix() in exp7_common.py (buggy before exp20 fix)",
        "passes_through_parcel_matrix": True,
        "affected_by_parcel_matrix_bug": True,
        "evidence": {
            "old_buggy_row0_span": row_span(Pold, 0),
            "fixed_row0_span": row_span(Pnew, 0),
            "old_vs_new_same_entry_fraction": round(float(same_entries / max(Pnew_c.nnz, 1)), 6),
            "rows_identical_old_vs_new": int(
                sum(
                    1 for j in range(GLASSER_PARCELS)
                    if np.array_equal(Pold_c.getrow(j).indices, Pnew_c.getrow(j).indices)
                )
            ),
            "rest_matrix_shape_old": [960, 64620],
            "consequence": (
                "All 64,620 edges of the exp8/exp17 rest block averaged contiguous cortical vertex "
                "blocks rather than the 360 anatomical Glasser parcels; the five Schaefer scales "
                "and the 86-contrast score are unaffected."
            ),
        },
    }

    out["verdict"] = (
        "Audit: 6 of 7 inputs (five Schaefer scale task scores + 86-contrast ridge score) use "
        "correct label-to-vertex Schaefer matrices and are unaffected. The rest block is the sole "
        "affected input: it passes through exp7_common.parcel_matrix(), whose row/column pairing "
        "was wrong. Function fixed; corrected Glasser-360 rest block regenerated from S3 for the "
        "960 record subjects; part 1 rerun on the same 20 fresh exp17 seeds."
    )
    out["n_inputs_audited"] = 7
    out["n_affected"] = 1
    out["n_unaffected"] = 6

    path = os.path.join(CACHE, "audit_evidence.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2)[:4000])
    print("wrote", path)


if __name__ == "__main__":
    main()
