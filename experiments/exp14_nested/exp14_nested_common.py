"""Shared definitions for Experiment 14: nested validation of the lean contrast set.

All new files use the ``exp14_nested_*`` prefix.
Cohort: the same 960 all-7-task HCP Young Adult subjects as Experiments 11-13.
Data: exp13's 86-contrast x 998-parcel Schaefer-1000 row-z feature matrix and
the exp8/exp12-block-stack Glasser-360 rest FC block (64,620 edges, row-z-scored
per subject), aligned to the same 960 subjects.
Target: CogTotalComp_AgeAdj (y_total).
Only aggregate results go into git; features and per-rep intermediates stay in
~/hcp_cache/exp14_nested.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh as scipy_eigh

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp13_contrasts_common import (  # noqa: E402
    ALL_CONTRASTS, ALPHAS, EXP13_CACHE, FAMILY_SOURCE, INNER, N_CONTRASTS, N_FEATURES,
    N_PARCELS, RES, SELECTED_7, TASKS, TASK_LONG, alpha_counts, contrast_index,
    family_batch_summary, fit_gram_single, fit_nnls_stack, gram_sum_blocks,
    load_exp13_cohort, load_family_batches, make_family_folds, metrics_from_oof,
    paired_compare, prep_flat, prepare_outer, summarize_model,
)
from exp8_common import SEED, pearson  # noqa: E402

EXP14_CACHE = os.path.expanduser("~/hcp_cache/exp14_nested")
os.makedirs(EXP14_CACHE, exist_ok=True)

# Original split seeds are the exp13/exp11 family10 seeds (SEED + 1000*rep).
OLD_SEED_BASE = int(SEED)
# Fresh seeds play no part in exp11-13. Difference from OLD_SEED_BASE is 870 mod 1000
# for the same rep index, so the two 20-seed sets cannot overlap.
FRESH_SEED_BASE = 20270101
REPS = 20

# The 31 contrasts that exp13's leave-one-contrast-out point rule selected.
EXP13_CARRIERS = [
    # task, cope, name
    ("wm", 1, "2BK_BODY"), ("wm", 2, "2BK_FACE"), ("wm", 4, "2BK_TOOL"),
    ("wm", 5, "0BK_BODY"), ("wm", 7, "0BK_PLACE"), ("wm", 9, "2BK"),
    ("wm", 11, "2BK-0BK"), ("wm", 12, "neg_2BK"), ("wm", 14, "0BK-2BK"),
    ("wm", 19, "BODY-AVG"), ("wm", 20, "FACE-AVG"), ("wm", 21, "PLACE-AVG"),
    ("wm", 27, "AVG-BODY"), ("wm", 28, "AVG-FACE"), ("wm", 29, "AVG-PLACE"),
    ("relational", 2, "REL"), ("relational", 3, "MATCH-REL"),
    ("relational", 4, "REL-MATCH"), ("relational", 6, "neg_REL"),
    ("social", 2, "TOM"), ("social", 5, "neg_TOM"),
    ("motor", 8, "CUE-AVG"), ("motor", 11, "RF-AVG"),
    ("motor", 21, "AVG-CUE"), ("motor", 24, "AVG-RF"),
    ("language", 1, "MATH"), ("language", 2, "STORY"),
    ("language", 3, "MATH-STORY"), ("language", 4, "STORY-MATH"),
    ("language", 5, "neg_MATH"), ("language", 6, "neg_STORY"),
]
EXP13_CARRIER_INDICES = [contrast_index(t, c) for t, c, _ in EXP13_CARRIERS]
REST_EDGES = 64620


def load_nested_data():
    cohort = load_exp13_cohort()
    X = np.load(os.path.join(EXP13_CACHE, "X_all_schaefer1000.npy"), mmap_mode=None)
    if X.shape != (cohort["n"], N_CONTRASTS, N_PARCELS):
        raise RuntimeError(f"bad exp13 X shape {X.shape}")
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite exp13 contrasts")
    Xflat = X.reshape(cohort["n"], N_FEATURES)
    idx = cohort["idx"]
    rest_path = os.path.join(os.path.expanduser("~/hcp_cache/exp8"), "X_rest_fc.npy")
    rest_all = np.load(rest_path, mmap_mode="r")
    if rest_all.shape[1] != REST_EDGES:
        raise RuntimeError(f"unexpected rest width {rest_all.shape}")
    rest = np.array(rest_all[idx], dtype=np.float32, copy=True)
    # Same per-subject row z-score as exp12 block stack.
    mu = rest.mean(axis=1, keepdims=True)
    sd = rest.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    rest = (rest - mu) / sd
    if not np.isfinite(rest).all():
        raise RuntimeError("non-finite rest features")
    sel7 = [contrast_index(t, SELECTED_7[t]) for t in TASKS]
    return {
        "cohort": cohort, "X": Xflat, "rest": rest.astype(np.float32),
        "n": cohort["n"], "p": N_FEATURES, "rest_edges": REST_EDGES,
        "sel7": sel7,
    }


def make_seed_splits(subjects, batch_map):
    old_seeds = [OLD_SEED_BASE + 1000 * r for r in range(REPS)]
    fresh_seeds = [FRESH_SEED_BASE + 1000 * r for r in range(REPS)]
    if set(old_seeds) & set(fresh_seeds):
        raise RuntimeError("old and fresh split seeds overlap")
    if len(set(old_seeds)) != REPS or len(set(fresh_seeds)) != REPS:
        raise RuntimeError("duplicate seeds within a split set")
    old_splits = [make_family_folds(subjects, batch_map, s, 10) for s in old_seeds]
    fresh_splits = [make_family_folds(subjects, batch_map, s, 10) for s in fresh_seeds]
    return {
        "old_seeds": old_seeds, "fresh_seeds": fresh_seeds,
        "old_splits": old_splits, "fresh_splits": fresh_splits,
    }


def fit_inner_single(G, yres, inner):
    """Inner-OOF predictions and chosen alpha for one Gram (no outer test needed).

    Matches the inner loop of fit_gram_single exactly; used for the nested
    leave-one-contrast-out carrier rule inside each outer-training fold.
    """
    G = 0.5 * (G + G.T)
    n = len(yres)
    na = len(ALPHAS)
    inner_centered = np.zeros((n, na), dtype=np.float64)
    inner_offset = np.zeros(n, dtype=np.float64)
    for itr, ite in inner:
        G_II = G[np.ix_(itr, itr)]
        G_JI = G[np.ix_(ite, itr)]
        GramA = G_II - G_II.mean(0)[None, :] - G_II.mean(1)[:, None] + G_II.mean()
        GramA = 0.5 * (GramA + GramA.T)
        Cross = G_JI - G_JI.mean(0)[None, :] - G_JI.mean(1)[:, None] + G_JI.mean()
        b = yres[itr]
        ym = float(b.mean())
        bc = b - ym
        lam, V = scipy_eigh(GramA, driver="evd", check_finite=False, overwrite_a=True)
        lam = np.maximum(lam, 0.0)
        proj = V.T @ bc
        C = Cross @ V
        inner_centered[ite, :] = C @ (proj[:, None] / (lam[:, None] + ALPHAS[None, :]))
        inner_offset[ite] = ym
    mses = np.mean((inner_centered + inner_offset[:, None] - yres[:, None]) ** 2, axis=0)
    best_j = int(np.argmin(mses))
    return {
        "inner_pred": inner_centered[:, best_j] + inner_offset,
        "best_j": best_j,
        "best_alpha": float(ALPHAS[best_j]),
        "inner_mse": mses,
    }
