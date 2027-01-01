"""Shared definitions for Experiment 16: stacking Schaefer atlas scales.

All new files use the ``exp16_multiatlas_*`` prefix.

Question: the five Schaefer 7-network task scales (100, 200, 400, 600, 1000
parcels) each give a task ridge score around r = 0.60-0.644 on the same 960
subjects and family-batch-grouped folds. Does an NNLS stack of the five scale
scores plus the rest block beat the exp14 task + rest stack (r = 0.6526) or the
nested lean task score (r = 0.6487)? Does adding the 86-contrast ridge score to
the stack add anything on top of the five scales?

Protocol:
  - Rebuild every per-scale task score exactly as in Experiment 11: same 960
    all-7-task-complete rows, per-subject row-z of each task block across
    parcels, same covariates (age, sex, seven task motions), outer-training
    residualisation and column standardisation, inner 4-fold subject-unique
    cross-validation for ridge alpha (grid 0.01..100000), same 20 original
    family-batch-grouped split seeds (SEED + 1000*rep).
  - Rest block score: exp8/exp12 Glasser-360 rest FC block (64,620 edges),
    row-z per subject, same outer folds/covariates/inner alpha tuning.
  - 86-contrast ridge score: exp13 all-contrast matrix (85,828 features),
    same outer folds/covariates/inner alpha tuning.
  - NNLS stacks use a free intercept and non-negative weights learned on
    inner-OOF base scores inside each outer-training fold only. Outer-test
    rows are scored with weights fit on the outer-training rows.

Only aggregate results go into git; features and per-rep parts stay in
~/hcp_cache/exp16_multiatlas.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp14_nested", "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp11_common import EXP11_DIR, RESOLUTIONS, TASKS  # noqa: E402
from exp13_contrasts_common import (  # noqa: E402
    ALPHAS, INNER, N_CONTRASTS, N_FEATURES, N_PARCELS, fit_gram_single,
    fit_nnls_stack, load_exp13_cohort, metrics_from_oof, paired_compare,
    prep_flat, prepare_outer, summarize_model,
)
from exp8_common import pearson  # noqa: E402
from exp14_nested_common import (  # noqa: E402
    EXP14_CACHE, OLD_SEED_BASE, REPS, REST_EDGES, SEED, load_family_batches,
    load_nested_data, make_seed_splits,
)
from run_model_exp8 import build_design  # noqa: E402

EXP16_CACHE = os.path.expanduser("~/hcp_cache/exp16_multiatlas")
os.makedirs(EXP16_CACHE, exist_ok=True)
PARTS_DIR = os.path.join(EXP16_CACHE, "parts")
os.makedirs(PARTS_DIR, exist_ok=True)

SCALES = [100, 200, 400, 600, 1000]
SCALE_SCORE_KEYS = {res: f"scale{res}_task_score" for res in SCALES}
REST_SCORE_KEY = "rest_block_score"
FULL86_SCORE_KEY = "full86_contrast_score"
MODEL_SCALES_REST = "nnls_five_scales_plus_rest"
MODEL_SCALES_FULL86_REST = "nnls_five_scales_plus_full86_plus_rest"
MODEL_NAMES = [SCALE_SCORE_KEYS[r] for r in SCALES] + [
    REST_SCORE_KEY, FULL86_SCORE_KEY, MODEL_SCALES_REST, MODEL_SCALES_FULL86_REST,
]
STACK_A_INPUTS = [f"schaefer{r}_task" for r in SCALES] + ["rest_block"]
STACK_B_INPUTS = [f"schaefer{r}_task" for r in SCALES] + ["rest_block", "full86_contrast"]
TARGET_MODEL = "nnls_nested_lean_plus_rest"
LEAN_MODEL = "nested_lean"


def load_exp16_design():
    """Load the 960-row data and rebuild the five per-scale designs."""
    data = load_nested_data()
    cohort = data["cohort"]
    idx = cohort["idx"]
    if len(idx) != 960:
        raise RuntimeError(f"expected 960 rows, got {len(idx)}")
    scale_designs = {}
    shapes = {}
    for res in SCALES:
        p = os.path.join(EXP11_DIR, f"X_tasks_schaefer{res}.npy")
        raw = np.load(p, mmap_mode="r")
        if raw.ndim != 3 or raw.shape[1] != len(TASKS):
            raise RuntimeError(f"bad exp11 scale {res} shape {raw.shape}")
        X = np.array(raw[idx], dtype=np.float32)
        blocks = [X[:, ti, :].copy() for ti in range(len(TASKS))]
        Xz = build_design(blocks)
        if not np.isfinite(Xz).all():
            raise RuntimeError(f"non-finite features for scale {res}")
        scale_designs[res] = Xz
        shapes[str(res)] = [int(Xz.shape[0]), int(Xz.shape[1])]
    # Scale-1000 design should be the same 7 selected contrast blocks as the
    # exp13 matrix (which stores the same 7 contrasts within the 86-contrast file).
    X3 = data["X"].reshape(cohort["n"], N_CONTRASTS, N_PARCELS)
    X_sel7 = np.asarray(X3[:, data["sel7"], :], dtype=np.float32)
    design_check = float(np.max(np.abs(scale_designs[1000] - X_sel7.reshape(cohort["n"], -1))))
    return {
        "data": data,
        "scale_designs": scale_designs,
        "scale_design_shapes": shapes,
        "design_check_schaefer1000_vs_exp13_selected7_max_abs": design_check,
    }


def load_exp14_original_parts():
    parts = []
    for r in range(REPS):
        p = os.path.join(EXP14_CACHE, "parts", f"original_rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp14 part {p}")
        import json
        parts.append(json.loads(Path(p).read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def load_exp15_original_parts():
    parts = []
    for r in range(REPS):
        p = os.path.expanduser(f"~/hcp_cache/exp15_nonlinear/parts/rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp15 part {p}")
        import json
        parts.append(json.loads(Path(p).read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def load_exp16_design_and_splits():
    design = load_exp16_design()
    subjects = design["data"]["cohort"]["subjects"]
    batch_map = load_family_batches()
    seed_info = make_seed_splits(subjects, batch_map)
    return design, seed_info["old_splits"], seed_info["old_seeds"], load_exp14_original_parts(), load_exp15_original_parts()
