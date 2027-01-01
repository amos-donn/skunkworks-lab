"""Shared definitions for Experiment 21: structural and diffusion blocks.

All new files use the ``exp21_blocks_*`` prefix.

Record baseline: Experiment 20 exact-S3 rest swap seven-input stack
(five Schaefer task scales + exact-S3 Schaefer-200 rest block + 86-contrast
ridge score), median r = 0.6802 on the same 20 fresh exp17 seeds.

New blocks:
  - fixed Glasser-360 structural blocks rebuilt from HCP S3 with the corrected
    parcel_matrix(): thickness, surface area, T1w/T2w myelin and 17 aseg
    subcortical volumes;
  - diffusion connectome block: Rosen & Halgren (2021) individual raw
    streamline counts, native Glasser-360 order, 64,620 log1p symmetric edges.
    Six of the 960 record subjects lack a diffusion connectome; their rows are
    median-imputed inside each outer training fold only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp13_contrasts_common import (  # noqa: E402
    fit_gram_single, fit_nnls_stack, metrics_from_oof, paired_compare,
    prep_flat, prepare_outer, summarize_model,
)
from exp14_nested_common import load_family_batches, make_family_folds  # noqa: E402
from exp17_freshseeds_common import (  # noqa: E402
    FRESH17_SEEDS, REPS, build_fresh17_splits,
)
from exp20_common import (  # noqa: E402
    BASELINE_KEY, FULL86_KEY, REST_EXACT_KEY, SCALES, SCALE_SCORE_KEYS,
    load_exact_rest, load_exp20_design,
)

CACHE = os.path.expanduser("~/hcp_cache/exp21_blocks")
PARTS_DIR = os.path.join(CACHE, "parts")
OOF_DIR = os.path.join(CACHE, "oof")
os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

STRUCT_PATH = os.path.join(CACHE, "X_struct_glasser360_corrected.npz")
STRUCT_VALIDATION = os.path.join(CACHE, "structural_rebuild_validation.json")
DIFF_PATH = os.path.expanduser("~/hcp_cache/exp11/X_diff_glasser360.npy")
DIFF_INDEX_PATH = os.path.expanduser("~/hcp_cache/exp11/diff_cohort_index.npy")

STRUCT_BLOCKS = ["thickness", "area", "myelin", "subcortical"]
STRUCT_KEYS = {b: f"structural_{b}_score" for b in STRUCT_BLOCKS}
DIFF_KEY = "diffusion_connectome_score"
NEW_BLOCK_KEYS = [STRUCT_KEYS[b] for b in STRUCT_BLOCKS] + [DIFF_KEY]

RECORD_KEY = "record7_exact_s3_rest_stack"
ADD_KEYS = {
    "thickness": "stack8_record_plus_thickness",
    "area": "stack8_record_plus_area",
    "myelin": "stack8_record_plus_myelin",
    "subcortical": "stack8_record_plus_subcortical",
    "diffusion": "stack8_record_plus_diffusion",
}
STRUCT_ALL_KEY = "stack11_record_plus_all_four_structural_blocks"
ALL_KEY = "stack12_record_plus_all_four_structural_blocks_plus_diffusion"
CANDIDATE_KEYS = list(ADD_KEYS.values()) + [STRUCT_ALL_KEY, ALL_KEY]
MODEL_NAMES = [
    *[SCALE_SCORE_KEYS[r] for r in SCALES],
    REST_EXACT_KEY, FULL86_KEY, *NEW_BLOCK_KEYS,
    RECORD_KEY, *CANDIDATE_KEYS,
]

RECORD_INPUTS = [f"schaefer{r}_task" for r in SCALES] + ["exact_s3_schaefer200_rest", "full86_contrast"]
STRUCT_INPUTS = {b: f"structural_{b}" for b in STRUCT_BLOCKS}
DIFF_INPUT = "diffusion_connectome"
STACK_INPUTS = {
    RECORD_KEY: RECORD_INPUTS,
    ADD_KEYS["thickness"]: RECORD_INPUTS + [STRUCT_INPUTS["thickness"]],
    ADD_KEYS["area"]: RECORD_INPUTS + [STRUCT_INPUTS["area"]],
    ADD_KEYS["myelin"]: RECORD_INPUTS + [STRUCT_INPUTS["myelin"]],
    ADD_KEYS["subcortical"]: RECORD_INPUTS + [STRUCT_INPUTS["subcortical"]],
    ADD_KEYS["diffusion"]: RECORD_INPUTS + [DIFF_INPUT],
    STRUCT_ALL_KEY: RECORD_INPUTS + [STRUCT_INPUTS[b] for b in STRUCT_BLOCKS],
    ALL_KEY: RECORD_INPUTS + [STRUCT_INPUTS[b] for b in STRUCT_BLOCKS] + [DIFF_INPUT],
}


def _rowz(a):
    a = np.asarray(a, dtype=np.float32)
    mu = a.mean(axis=1, keepdims=True)
    sd = a.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = ((a - mu) / sd).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite row-z matrix")
    return out


def prep_nan_block(X: np.ndarray, valid: np.ndarray, tr, te, pinv, Dtr32, Dte32):
    """Training-fold median imputation for missing diffusion rows, then prep.

    Missing subject rows are filled with per-edge medians computed from the
    observed outer-training rows only.  Outer-test rows never enter the median
    or any scaling statistic.
    """
    Xtr = np.array(X[tr], dtype=np.float32, copy=True)
    Xte = np.array(X[te], dtype=np.float32, copy=True)
    vtr = valid[tr]
    vte = valid[te]
    if not vtr.any():
        raise RuntimeError("no observed diffusion rows in training fold")
    if (~vtr).any() or (~vte).any():
        med = np.median(X[tr[vtr]], axis=0).astype(np.float32)
        if (~vtr).any():
            Xtr[~vtr] = med
        if (~vte).any():
            Xte[~vte] = med
    if not (np.isfinite(Xtr).all() and np.isfinite(Xte).all()):
        raise RuntimeError("non-finite diffusion matrix after imputation")
    Bc = pinv @ Xtr
    Xtr -= Dtr32 @ Bc
    Xte -= Dte32 @ Bc
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr -= mu
    Xtr /= sd
    Xte -= mu
    Xte /= sd
    return Xtr, Xte


def fit_block_features(X, tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part,
                       valid=None):
    if valid is None:
        Xtr, Xte = prep_flat(X, tr, te, pinv, Dtr32, Dte32)
    else:
        Xtr, Xte = prep_nan_block(X, valid, tr, te, pinv, Dtr32, Dte32)
    G = (Xtr @ Xtr.T).astype(np.float64)
    K = (Xte @ Xtr.T).astype(np.float64)
    del Xtr, Xte
    fit = fit_gram_single(G, K, yres, inner)
    del G, K
    return (
        fit["inner_pred"] + cov_tr_part,
        fit["te_centered"] + cov_te_part,
        float(fit["best_alpha"]),
    )


def load_diffusion_aligned():
    """Return (X 960x64620 float32 with NaN missing rows, valid bool mask)."""
    Xall = np.load(DIFF_PATH, mmap_mode="r")
    ci = np.load(DIFF_INDEX_PATH)
    if Xall.shape[1] != 64620 or len(ci) != Xall.shape[0]:
        raise RuntimeError(f"bad diffusion cache {Xall.shape} {ci.shape}")
    pos = {int(c): j for j, c in enumerate(ci)}
    # cohort idx is defined by exp13 clinical order; load below via design
    return Xall, pos


def load_exp21_design():
    design20 = load_exp20_design()
    cohort = design20["cohort"]
    idx = cohort["idx"]
    subjects = cohort["subjects"]
    n = cohort["n"]
    if n != 960:
        raise RuntimeError(f"expected 960 rows, got {n}")
    rest_exact = load_exact_rest(rowz=True)

    if not os.path.exists(STRUCT_PATH):
        raise RuntimeError(f"missing structural rebuild {STRUCT_PATH}")
    ds = np.load(STRUCT_PATH)
    structural = {}
    for b in STRUCT_BLOCKS:
        if b not in ds.files:
            raise RuntimeError(f"missing structural block {b}")
        arr = np.array(ds[b], dtype=np.float32, copy=True)
        if arr.shape[0] != n:
            raise RuntimeError(f"structural block {b} has rows {arr.shape[0]}")
        structural[b] = _rowz(arr)
        del arr
    ds.close()

    Xall = np.load(DIFF_PATH, mmap_mode="r")
    ci = np.load(DIFF_INDEX_PATH)
    if Xall.shape != (990, 64620) or len(ci) != 990:
        raise RuntimeError(f"bad diffusion cache {Xall.shape} {ci.shape}")
    pos = {int(c): j for j, c in enumerate(ci)}
    diff = np.full((n, 64620), np.nan, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    for i, ci_row in enumerate(idx):
        j = pos.get(int(ci_row))
        if j is not None:
            row = np.asarray(Xall[j], dtype=np.float32)
            mu = float(row.mean())
            sd = float(row.std())
            if sd < 1e-8:
                sd = 1.0
            diff[i] = (row - mu) / sd
            valid[i] = True
    if int(valid.sum()) != 954:
        raise RuntimeError(f"expected 954 diffusion-available record subjects, got {int(valid.sum())}")
    if not np.isfinite(diff[valid]).all():
        raise RuntimeError("non-finite observed diffusion features")
    return {
        "design20": design20,
        "cohort": cohort,
        "n": n,
        "idx": idx,
        "subjects": subjects,
        "scale_designs": design20["scale_designs"],
        "X": design20["X"],
        "rest_exact": rest_exact,
        "structural": structural,
        "diffusion": diff,
        "diffusion_valid": valid,
        "diffusion_missing_subjects": int((~valid).sum()),
        "design_check_schaefer1000_vs_exp13_selected7_max_abs": design20["design_check_schaefer1000_vs_exp13_selected7_max_abs"],
    }


def load_exp21_parts():
    parts = []
    for r in range(REPS):
        p = os.path.join(PARTS_DIR, f"rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp21 part {p}")
        parts.append(json_load(p))
    parts.sort(key=lambda x: x["rep"])
    return parts


def json_load(path):
    import json
    with open(path) as f:
        return json.load(f)
