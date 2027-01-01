"""Shared definitions for Experiment 20: record audit and exact-S3 rest swap.

All new files use the ``exp20_*`` prefix (or live under
experiments/exp20_record_audit/ with exp20_ names).

Part 1: audit the seven inputs of the exp17 0.6711 stack.  The five Schaefer
task scales and the 86-contrast ridge score pass through exp11's label-based
Schaefer matrices.  The rest block passes through the exp7 Glasser
parcel_matrix(), which was buggy: it paired parcel-grouped row counts with
sorted vertex columns.  After fixing parcel_matrix(), the Glasser-360 rest FC
is re-extracted from the exact HCP S3 resting runs and the seven-input stack
is rerun on the 20 fresh exp17 seeds.

Part 2: exact-S3 rest swap.  The exp13 Schaefer-200 exact-S3 rest-only OOF
score CSV is joined on Subject (and checked against the freshly extracted
exact-S3 rest block).  Because the CSV is one rep-0 OOF vector, the fresh-seed
comparison rebuilds the exact same rest score fold-wise from the extracted
exact-S3 rest block (as the CSV README requires); a literal fixed-CSV variant
is also saved as a sensitivity check.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp17_freshseeds", "exp16_multiatlas", "exp14_nested", "exp13_contrasts",
    "exp12_block_stack", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp11_common import EXP11_DIR, RESOLUTIONS, TASKS  # noqa: E402
from exp13_contrasts_common import (  # noqa: E402
    N_CONTRASTS, N_FEATURES, N_PARCELS, fit_gram_single, fit_nnls_stack,
    load_exp13_cohort, metrics_from_oof, paired_compare, prep_flat,
    prepare_outer, summarize_model,
)
from exp8_common import pearson  # noqa: E402
from exp14_nested_common import load_family_batches, make_family_folds  # noqa: E402
from exp17_freshseeds_common import (  # noqa: E402
    FRESH17_SEEDS, REPS, build_fresh17_splits,
)
from run_model_exp8 import build_design  # noqa: E402

CACHE = os.path.expanduser("~/hcp_cache/exp20")
PARTS_DIR = os.path.join(CACHE, "parts")
OOF_DIR = os.path.join(CACHE, "oof")
os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

SCALES = [100, 200, 400, 600, 1000]
SCALE_SCORE_KEYS = {res: f"scale{res}_task_score" for res in SCALES}
REST_GLA_KEY = "rest_block_glasser_corrected_score"
REST_EXACT_KEY = "rest_block_exact_s3_schaefer200_score"
REST_CSV_KEY = "rest_block_csv_score"
FULL86_KEY = "full86_contrast_score"
BASELINE_KEY = SCALE_SCORE_KEYS[1000]
STACK6_GLA = "part1_nnls_five_scales_plus_corrected_rest"
STACK7_GLA = "part1_nnls_five_scales_plus_corrected_rest_plus_full86"
STACK6_EXACT = "part2_nnls_five_scales_plus_exact_s3_rest"
STACK7_EXACT = "part2_nnls_five_scales_plus_exact_s3_rest_plus_full86"
STACK6_CSV = "part2_sens_nnls_five_scales_plus_fixed_csv_rest"
STACK7_CSV = "part2_sens_nnls_five_scales_plus_fixed_csv_rest_plus_full86"
STACK7_EXP17 = "nnls_five_scales_plus_full86_plus_rest"
MODEL_NAMES = [
    *[SCALE_SCORE_KEYS[r] for r in SCALES],
    REST_GLA_KEY, REST_EXACT_KEY, REST_CSV_KEY, FULL86_KEY,
    STACK6_GLA, STACK7_GLA, STACK6_EXACT, STACK7_EXACT, STACK6_CSV, STACK7_CSV,
]
STACK_INPUTS = {
    "gla6": [f"schaefer{r}_task" for r in SCALES] + ["rest_block_corrected_glasser"],
    "gla7": [f"schaefer{r}_task" for r in SCALES] + ["rest_block_corrected_glasser", "full86_contrast"],
    "exact6": [f"schaefer{r}_task" for r in SCALES] + ["rest_block_exact_s3_schaefer200"],
    "exact7": [f"schaefer{r}_task" for r in SCALES] + ["rest_block_exact_s3_schaefer200", "full86_contrast"],
    "csv6": [f"schaefer{r}_task" for r in SCALES] + ["rest_block_fixed_csv_rep0"],
    "csv7": [f"schaefer{r}_task" for r in SCALES] + ["rest_block_fixed_csv_rep0", "full86_contrast"],
}

CSV_PATH = _REPO / "experiments" / "results" / "exp13_rest_only_oof_score.csv"
GLASSER_CACHE = os.path.join(CACHE, "X_rest_glasser_corrected.npy")
EXACT_CACHE = os.path.join(CACHE, "X_rest_exact_schaefer200.npy")


def load_exp20_design():
    """Load the 960-row cohort, exp11 scale designs and exp13 full86 matrix."""
    cohort = load_exp13_cohort()
    if cohort["n"] != 960:
        raise RuntimeError(f"expected 960 cohort rows, got {cohort['n']}")
    n = cohort["n"]
    idx = cohort["idx"]
    X = np.load(os.path.join(os.path.expanduser("~/hcp_cache/exp13_contrasts"), "X_all_schaefer1000.npy"))
    if X.shape != (n, N_CONTRASTS, N_PARCELS):
        raise RuntimeError(f"bad exp13 X shape {X.shape}")
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite exp13 contrasts")
    Xflat = np.ascontiguousarray(X.reshape(n, N_FEATURES), dtype=np.float32)
    scale_designs = {}
    shapes = {}
    for res in SCALES:
        p = os.path.join(EXP11_DIR, f"X_tasks_schaefer{res}.npy")
        raw = np.load(p, mmap_mode="r")
        if raw.ndim != 3 or raw.shape[1] != len(TASKS):
            raise RuntimeError(f"bad exp11 scale {res} shape {raw.shape}")
        Xs = np.array(raw[idx], dtype=np.float32)
        blocks = [Xs[:, ti, :].copy() for ti in range(len(TASKS))]
        Xz = build_design(blocks)
        if not np.isfinite(Xz).all():
            raise RuntimeError(f"non-finite features for scale {res}")
        scale_designs[res] = Xz
        shapes[str(res)] = [int(Xz.shape[0]), int(Xz.shape[1])]
        del Xs, blocks, Xz
    X3 = X.reshape(n, N_CONTRASTS, N_PARCELS)
    X_sel7 = np.asarray(X3[:, cohort["sel7"], :], dtype=np.float32) if "sel7" in cohort else None
    if X_sel7 is None:
        from exp13_contrasts_common import contrast_index, SELECTED_7
        sel7 = [contrast_index(t, SELECTED_7[t]) for t in TASKS]
        X_sel7 = np.asarray(X3[:, sel7, :], dtype=np.float32)
    design_check = float(np.max(np.abs(scale_designs[1000] - X_sel7.reshape(n, -1))))
    return {
        "cohort": cohort,
        "X": Xflat,
        "scale_designs": scale_designs,
        "scale_design_shapes": shapes,
        "design_check_schaefer1000_vs_exp13_selected7_max_abs": design_check,
        "idx": idx,
    }


def _rowz(a):
    mu = a.mean(axis=1, keepdims=True)
    sd = a.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = ((a - mu) / sd).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite row-z matrix")
    return out


def load_edges_matrix(path, edges):
    if not os.path.exists(path):
        raise RuntimeError(f"missing rest matrix cache: {path}")
    X = np.load(path, mmap_mode="r")
    if X.shape != (960, edges):
        raise RuntimeError(f"bad rest matrix shape {X.shape}")
    return _rowz(np.array(X, dtype=np.float32, copy=True))


def load_glasser_rest(rowz=True):
    X = np.load(GLASSER_CACHE, mmap_mode="r")
    if X.shape != (960, 64620):
        raise RuntimeError(f"bad corrected Glasser rest shape {X.shape}")
    out = np.array(X, dtype=np.float32, copy=True)
    return _rowz(out) if rowz else out


def load_exact_rest(rowz=True):
    X = np.load(EXACT_CACHE, mmap_mode="r")
    if X.shape != (960, 19900):
        raise RuntimeError(f"bad exact-S3 rest shape {X.shape}")
    out = np.array(X, dtype=np.float32, copy=True)
    return _rowz(out) if rowz else out


def load_rest_csv(subjects):
    score = {}
    with open(CSV_PATH, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["Subject", "rest_only_score"]:
            raise RuntimeError(f"unexpected CSV columns {reader.fieldnames}")
        for row in reader:
            s = str(row["Subject"]).strip()
            if s in score:
                raise RuntimeError(f"duplicate subject in CSV: {s}")
            score[s] = float(row["rest_only_score"])
    if len(score) != 960:
        raise RuntimeError(f"expected 960 CSV rows, got {len(score)}")
    subs = [str(s) for s in subjects]
    missing = [s for s in subs if s not in score]
    if missing:
        raise RuntimeError(f"CSV missing {len(missing)} cohort subjects")
    v = np.array([score[s] for s in subs], dtype=np.float64)
    if not np.isfinite(v).all():
        raise RuntimeError("non-finite CSV rest score")
    return v, score


def load_exp17_record_parts():
    parts_dir = os.path.expanduser("~/hcp_cache/exp17_freshseeds/parts")
    parts = []
    for r in range(REPS):
        p = os.path.join(parts_dir, f"rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp17 part {p}")
        parts.append(json.loads(Path(p).read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def summarize_models(parts, model_keys):
    out = {}
    for m in model_keys:
        reps = [p["metrics"][m] for p in parts]
        out[m] = summarize_model(reps, 960, 0, REPS, sum(p.get("runtime_s", 0.0) for p in parts))
    return out
