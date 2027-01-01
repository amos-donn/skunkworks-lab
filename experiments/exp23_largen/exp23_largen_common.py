"""Shared definitions for Experiment 23: larger-n HCP Young Adult stack.

All new files use the ``exp23_largen_*`` prefix.

Primary question: does the HCP Young Adult stack improve when the usable sample
is expanded from the 960 all-7-task-complete subjects to every subject with
quantified IQ, cleaned resting-state runs and usable working-memory and
relational task runs?

Cohort rule:
  - Exp8/Exp10 base cohort of 996 HCP Young Adults with CogTotalComp_AgeAdj,
    cleaned MSMAll ICA-FIX rest (four runs), usable WM cope11 and both task
    motion runs;
  - require usable task maps for at least WM (cope11 2BK-0BK) and relational
    (cope4 REL-MATCH): n = 979;
  - no outcome-based filtering.

Features:
  - five Schaefer task scales (100/200/400/600/1000 parcels) from exp11;
    missing task cells are NaN and are imputed by training-fold medians only;
  - 86-contrast Schaefer-1000 matrix (998 populated parcels); missing task
    contrast blocks are NaN and are imputed by training-fold medians only;
  - exact-S3 Schaefer-200 rest FC (19,900 edges) from the four cleaned MSMAll
    resting runs.
  - Base score recipe and stack protocol exactly mirror exp17/exp20: outer
    training-fold residualisation and standardisation, inner 4-fold
    subject-unique alpha tuning, NNLS stack with free intercept learned on
    inner-OOF base scores inside the outer-training fold only.

Fresh seeds are the same exp17/exp20 family-batch-grouped split seeds
20270103 + 1000*r (r = 0..19), 10 folds each.  Only aggregate results and the
required scripts/site/notebook files are committed; subject-level arrays and
OOF predictions stay in ~/hcp_cache/exp23_largen.
"""
from __future__ import annotations

import json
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
sys.path.insert(0, str(_HERE))

from exp11_common import load_task_base  # noqa: E402
from exp10_common import TASKS  # noqa: E402
from exp13_contrasts_common import (  # noqa: E402
    ALL_CONTRASTS, ALPHAS, INNER, N_CONTRASTS, N_PARCELS, N_FEATURES,
    SELECTED_7, contrast_index, fit_gram_single, fit_nnls_stack,
    load_exp13_cohort, metrics_from_oof, paired_compare, prepare_outer,
    summarize_model,
)
from exp9_common import load_family_batches, make_family_folds  # noqa: E402

CACHE = os.path.expanduser("~/hcp_cache/exp23_largen")
PARTS_DIR = os.path.join(CACHE, "parts")
OOF_DIR = os.path.join(CACHE, "oof")
os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

SCALES = [100, 200, 400, 600, 1000]
SCALE_SCORE_KEYS = {res: f"scale{res}_task_score" for res in SCALES}
REST_SCORE_KEY = "rest_block_exact_s3_schaefer200_score"
FULL86_SCORE_KEY = "full86_contrast_score"
STACK7_KEY = "nnls_five_scales_plus_full86_plus_exact_s3_rest"
MODEL_KEYS = [SCALE_SCORE_KEYS[r] for r in SCALES] + [REST_SCORE_KEY, FULL86_SCORE_KEY, STACK7_KEY]
STACK_INPUTS = [f"schaefer{r}_task" for r in SCALES] + [
    "rest_block_exact_s3_schaefer200", "full86_contrast",
]

# Published exp20 0.6802 stack key in exp20 parts.
EXP20_STACK7_KEY = "part2_nnls_five_scales_plus_exact_s3_rest_plus_full86"

FRESH17_SEED_BASE = 20270103
REPS = 20
N_FOLDS = 10
FRESH17_SEEDS = [FRESH17_SEED_BASE + 1000 * r for r in range(REPS)]
RECORD_BEFORE = 0.6802
RESAMPLED_960_SEED = 20270123

TASKS_LOWER = list(TASKS)
TASK_WM_INDEX = TASKS_LOWER.index("wm")
TASK_REL_INDEX = TASKS_LOWER.index("relational")
# Columns in the 86-contrast feature matrix belonging to each task.
TASK_CONTRAST_COLS = {
    t: np.array([c["index"] for c in ALL_CONTRASTS if c["task"] == t], dtype=int)
    for t in TASKS_LOWER
}

# Feature cache paths (outside git).
REST_RAW_CACHE = os.path.join(CACHE, "X_rest_exact_schaefer200_979_raw.npy")
REST_ROWZ_CACHE = os.path.join(CACHE, "X_rest_exact_schaefer200_979_rowz.npy")
X86_ROWZ_CACHE = os.path.join(CACHE, "X_all86_979_rowz.npy")
SCALE_CACHE = {res: os.path.join(CACHE, f"scale_design_979_{res}.npy") for res in SCALES}
FEATURES_META = os.path.join(CACHE, "features_meta.json")


def load_cohort_979():
    """Return the 979-row cohort and aligned target, covariates and task mask."""
    rows, subjects, y, age, sex, ok, motion = load_task_base()
    mask = ok[:, TASK_WM_INDEX] & ok[:, TASK_REL_INDEX]
    idx = np.where(mask)[0]
    if len(idx) != 979:
        raise RuntimeError(f"expected 979 WM+relational usable subjects, got {len(idx)}")
    subj = np.asarray(subjects[idx], dtype=str)
    if len(subj) != 979:
        raise RuntimeError("bad subject vector")
    ok979 = np.asarray(ok[idx], dtype=bool)
    motion979 = np.asarray(motion[idx], dtype=np.float64)
    cov = np.column_stack(
        [age[idx], sex[idx]]
        + [motion979[:, TASKS_LOWER.index(t)] for t in TASKS_LOWER]
    )
    return {
        "rows": [rows[i] for i in idx],
        "subjects": subj,
        "y": np.asarray(y[idx], dtype=np.float64),
        "age": np.asarray(age[idx], dtype=np.float64),
        "sex": np.asarray(sex[idx], dtype=np.float64),
        "ok": ok979,
        "motion": motion979,
        "cov": cov,
        "cov_names": ["age", "sex"] + [f"motion_{t}" for t in TASKS_LOWER],
        "idx": idx,
        "n": int(len(idx)),
    }


def coverage_patterns(ok):
    """Aggregate task-coverage patterns (no subject IDs)."""
    patterns = {}
    for row in np.asarray(ok, dtype=bool):
        key = "".join("1" if x else "0" for x in row)
        patterns[key] = patterns.get(key, 0) + 1
    rows = []
    for key, count in sorted(patterns.items(), key=lambda kv: (-kv[1], kv[0])):
        missing = [TASKS_LOWER[j] for j, v in enumerate(key) if v == "0"]
        rows.append({
            "pattern_wm_rel_social_motor_language_emotion_gambling": key,
            "n": int(count),
            "missing_tasks": missing,
        })
    return {
        "counts_by_task": {t: int(ok[:, TASKS_LOWER.index(t)].sum()) for t in TASKS_LOWER},
        "patterns": rows,
    }


def original_960_in_979(cohort):
    """Indices (into the 979 vector) of the original 960 all-7-task subjects."""
    c960 = load_exp13_cohort()
    subj960 = [str(s) for s in c960["subjects"]]
    pos = {str(s): i for i, s in enumerate(cohort["subjects"].tolist())}
    missing = [s for s in subj960 if s not in pos]
    if missing:
        raise RuntimeError(f"{len(missing)} original 960 subjects missing from 979 cohort")
    idx = np.array([pos[s] for s in subj960], dtype=int)
    if len(idx) != 960 or len(set(idx.tolist())) != 960:
        raise RuntimeError("bad original-960 mapping")
    return idx, subj960


def make_subset(cohort, indices, name):
    """Make a cohort-like dict restricted to indices, preserving order."""
    indices = np.asarray(indices, dtype=int)
    sub = {
        "name": name,
        "indices_in_979": indices,
        "subjects": cohort["subjects"][indices],
        "y": cohort["y"][indices],
        "age": cohort["age"][indices],
        "sex": cohort["sex"][indices],
        "ok": cohort["ok"][indices],
        "motion": cohort["motion"][indices],
        "cov": cohort["cov"][indices],
        "cov_names": list(cohort["cov_names"]),
        "n": int(len(indices)),
    }
    return sub


def resampled_960_indices(cohort, seed=RESAMPLED_960_SEED):
    """One pre-specified random 960-of-979 subset, drawn without replacement."""
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(cohort["n"], size=960, replace=False))
    return idx


def build_splits(subjects, seeds=None):
    batch_map = load_family_batches()
    seeds = list(FRESH17_SEEDS if seeds is None else seeds)
    missing = [str(s) for s in subjects if str(s) not in batch_map]
    if missing:
        raise RuntimeError(f"{len(missing)} subjects lack family-batch labels")
    return [make_family_folds(np.asarray(subjects, dtype=str), batch_map, int(s), N_FOLDS) for s in seeds]


def load_features_979():
    """Load aligned cached feature matrices for the 979 cohort."""
    for p in [REST_ROWZ_CACHE, X86_ROWZ_CACHE] + [SCALE_CACHE[r] for r in SCALES]:
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp23 feature cache {p}; run exp23_largen_prepare.py first")
    rest = np.load(REST_ROWZ_CACHE, mmap_mode="r")
    x86 = np.load(X86_ROWZ_CACHE, mmap_mode="r")
    scales = {r: np.load(SCALE_CACHE[r], mmap_mode="r") for r in SCALES}
    if rest.shape != (979, 19900):
        raise RuntimeError(f"bad rest shape {rest.shape}")
    if x86.shape != (979, N_CONTRASTS, N_PARCELS):
        raise RuntimeError(f"bad 86-contrast shape {x86.shape}")
    for r in SCALES:
        expected = 7 * (998 if r == 1000 else r)
        if scales[r].shape != (979, expected):
            raise RuntimeError(f"bad scale {r} shape {scales[r].shape}")
    return {
        "rest": rest,
        "x86_flat": np.ascontiguousarray(x86.reshape(979, N_CONTRASTS * N_PARCELS), dtype=np.float32),
        "x86_3d": x86,
        "scales": scales,
    }


def prep_flat_missing(X_flat, tr, te, pinv, Dtr32, Dte32):
    """Training-fold median imputation of missing cells, then exp11/exp13 prep.

    Missing feature cells (NaN) in outer-training rows and outer-test rows are
    filled with per-feature medians computed ONLY from observed outer-training
    rows.  Outer-test feature values and outer-fold targets never enter the
    median, residualisation or standardisation statistics.
    """
    Xtr = np.array(X_flat[tr], dtype=np.float32, copy=True)
    Xte = np.array(X_flat[te], dtype=np.float32, copy=True)
    nan_tr = np.isnan(Xtr)
    nan_te = np.isnan(Xte)
    if nan_tr.any() or nan_te.any():
        cols = np.where(nan_tr.any(0) | nan_te.any(0))[0]
        A = Xtr[:, cols]
        med = np.nanmedian(A, axis=0)
        med = np.asarray(med, dtype=np.float32)
        if not np.isfinite(med).all():
            bad = cols[~np.isfinite(med)]
            raise RuntimeError(f"no observed training rows for {len(bad)} missing feature columns")
        bad_a = np.isnan(A)
        if bad_a.any():
            A[bad_a] = np.take(med, np.where(bad_a)[1])
            Xtr[:, cols] = A
        B = Xte[:, cols]
        bad_b = np.isnan(B)
        if bad_b.any():
            B[bad_b] = np.take(med, np.where(bad_b)[1])
            Xte[:, cols] = B
    if not (np.isfinite(Xtr).all() and np.isfinite(Xte).all()):
        raise RuntimeError("non-finite feature matrix after training-fold imputation")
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


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
