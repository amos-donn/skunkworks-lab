"""Shared definitions for Experiment 24: gating and CPM input on the 0.6802 stack.

All new files use the ``exp24_gate_*`` prefix.

Protocol:
  - exact 960-subject exp20/exp17 cohort, features and 20 fresh family-batch-
    grouped split designs (seeds 20270103 + 1000*r, 10 folds each);
  - base scores exactly as exp20: five Schaefer task scales, exact-S3
    Schaefer-200 rest score, 86-contrast Schaefer-1000 score; NNLS seven-input
    stack fitted on inner-OOF base scores inside each outer-training fold.
  - Change 1 (subject-similarity gating): local weighted ridge experts centred
    on training subjects spread through exact-S3 Schaefer-200 rest connectivity
    space; features are the seven base scores plus the full stack7 score;
    neighbourhood width selected by inner 4-fold subject-unique CV only.
  - Change 2 (CPM-style edge selection): separate positive and negative edge
    networks selected by correlation with the residualised target inside each
    outer-training fold at p<0.01 (two-sided), at Schaefer-200 and Schaefer-400
    resting FC; per-subject positive/negative node-strength vectors are the
    features; a nested ridge score (inner 4-fold alpha tuning) is one extra
    input to the stack (stack8).
  - Record changes only if a fresh-seed paired 95% interval against 0.6802 is
    above zero.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task", "exp24_gate",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))
sys.path.insert(0, str(_HERE))

import exp20_common as e20c  # noqa: E402
from exp13_contrasts_common import (  # noqa: E402
    ALPHAS, fit_gram_single, fit_nnls_stack, metrics_from_oof, prep_flat, prepare_outer,
)
from exp14_nested_common import load_family_batches  # noqa: E402
from exp17_freshseeds_common import (  # noqa: E402
    FRESH17_SEED_BASE, FRESH17_SEEDS, REPS, build_fresh17_splits,
)

CACHE = os.path.expanduser("~/hcp_cache/exp24_gate")
PARTS_DIR = os.path.join(CACHE, "parts")
OOF_DIR = os.path.join(CACHE, "oof")
os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)
REST400_ROWZ = os.environ.get("EXP24_REST400_ROWZ", os.path.join(CACHE, "X_rest_exact_schaefer400_rowz.npy"))
REST400_RAW = os.path.join(CACHE, "X_rest_exact_schaefer400_raw.npy")
PREPARE_META = os.path.join(CACHE, "prepare_meta.json")

N_FOLDS = 10
N_INNER = 4
SCALES = [100, 200, 400, 600, 1000]
SCALE_SCORE_KEYS = {r: f"scale{r}_task_score" for r in SCALES}
REST_SCORE_KEY = "rest_block_exact_s3_schaefer200_score"
FULL86_SCORE_KEY = "full86_contrast_score"
STACK7_KEY = "stack7_exp20_recipe"
GATING_KEY = "gating_local_experts"
CPM_KEY = "cpm_node_strength_score"
STACK8_KEY = "stack8_five_scales_rest_full86_cpm"
EXP20_RECORD_KEY = e20c.STACK7_EXACT
RECORD_BEFORE = 0.6802

BASE_KEYS = [SCALE_SCORE_KEYS[r] for r in SCALES] + [REST_SCORE_KEY, FULL86_SCORE_KEY]
MODEL_KEYS = BASE_KEYS + [STACK7_KEY, GATING_KEY, CPM_KEY, STACK8_KEY]
STACK7_INPUTS = [f"schaefer{r}_task" for r in SCALES] + [
    "rest_block_exact_s3_schaefer200", "full86_contrast",
]
STACK8_INPUTS = STACK7_INPUTS + ["cpm_node_strength"]
GATING_FEATURES = list(STACK7_INPUTS) + ["full_stack7_score"]

N200, N400 = 200, 400
TRI200 = np.triu_indices(N200, 1)
TRI400 = np.triu_indices(N400, 1)
N_EDGES200, N_EDGES400 = len(TRI200[0]), len(TRI400[0])
GATING_EXPERTS = 48
GATING_RIDGE_ALPHA = 1.0
GATING_WIDTH_MULTS = np.array(
    [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0],
    dtype=float,
)
CPM_EDGE_P = 0.01
CPM_FEATURE_NAMES = (
    [f"s200_pos_{i}" for i in range(N200)]
    + [f"s200_neg_{i}" for i in range(N200)]
    + [f"s400_pos_{i}" for i in range(N400)]
    + [f"s400_neg_{i}" for i in range(N400)]
)


def load_baseline_parts():
    parts = []
    for r in range(REPS):
        p = os.path.join(os.path.expanduser("~/hcp_cache/exp20/parts"), f"rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp20 part {p}")
        d = json.loads(Path(p).read_text())
        if int(d["rep"]) != r or int(d["seed"]) != FRESH17_SEEDS[r]:
            raise RuntimeError(f"bad exp20 rep/seed in {p}")
        parts.append(d)
    return parts


def load_design():
    """Load the exact exp20 960-subject design, features, rest 200/400 and splits."""
    design = e20c.load_exp20_design()
    cohort = design["cohort"]
    if cohort["n"] != 960:
        raise RuntimeError(f"expected 960 cohort rows, got {cohort['n']}")
    rest200 = e20c.load_exact_rest(rowz=True)
    if rest200.shape != (960, N_EDGES200):
        raise RuntimeError(f"bad rest200 shape {rest200.shape}")
    if not os.path.exists(REST400_ROWZ):
        raise RuntimeError(f"missing rest400 row-z cache {REST400_ROWZ}; run exp24_gate_prepare.py")
    rest400 = np.array(np.load(REST400_ROWZ, mmap_mode="r"), dtype=np.float32, copy=True)
    if rest400.shape != (960, N_EDGES400):
        raise RuntimeError(f"bad rest400 shape {rest400.shape}")
    if not (np.isfinite(rest200).all() and np.isfinite(rest400).all()):
        raise RuntimeError("non-finite rest matrix")
    splits, seed_check = build_fresh17_splits(cohort["subjects"], load_family_batches())
    if len(splits) != REPS:
        raise RuntimeError("bad number of fresh split designs")
    return {
        "design": design,
        "cohort": cohort,
        "rest200": rest200,
        "rest400": rest400,
        "splits": splits,
        "seed_check": seed_check,
        "baseline_parts": load_baseline_parts(),
    }


def connectivity_dist2(rest200: np.ndarray):
    """Mean squared edge difference between subjects; width units in edge SD."""
    a = np.asarray(rest200, dtype=np.float32)
    n = a.shape[0]
    norms = np.einsum("ij,ij->i", a, a).astype(np.float64)
    gram = (a @ a.T).astype(np.float64)
    d2 = (norms[:, None] + norms[None, :] - 2.0 * gram) / float(a.shape[1])
    d2 = np.maximum(d2, 0.0).astype(np.float32)
    np.fill_diagonal(d2, 0.0)
    med_d = float(np.sqrt(np.median(d2[np.triu_indices(n, 1)])))
    if not np.isfinite(med_d) or med_d <= 0:
        raise RuntimeError("bad connectivity distance scale")
    return d2, med_d


def select_centers(train_global: np.ndarray, n_experts: int, dist2: np.ndarray):
    """Deterministic farthest-point training subjects in connectivity space."""
    train_global = np.asarray(train_global, dtype=int)
    sub = dist2[np.ix_(train_global, train_global)].astype(np.float64)
    c0 = int(np.argmin(sub.sum(axis=1)))
    centers = [c0]
    min_d = sub[c0].copy()
    for _ in range(int(n_experts) - 1):
        nxt = int(np.argmax(min_d))
        centers.append(nxt)
        np.minimum(min_d, sub[nxt], out=min_d)
    return train_global[np.array(centers, dtype=int)]


def fit_local_experts(Z: np.ndarray, y: np.ndarray, d2_cn: np.ndarray, h: float):
    """Weighted ridge local experts, each centred on a training neighbourhood."""
    p = Z.shape[1]
    W = np.exp(-0.5 * d2_cn.astype(np.float64) / (float(h) * float(h)))
    wsum = W.sum(axis=1)
    W = W / np.maximum(wsum[:, None], 1e-300)
    zbar = W @ Z
    ybar = W @ y
    Zc = Z[None, :, :] - zbar[:, None, :]
    WZ = W[:, :, None] * Zc
    A = np.einsum("kni,knj->kij", WZ, Zc)
    A[:, np.arange(p), np.arange(p)] += float(GATING_RIDGE_ALPHA)
    yc = y[None, :] - ybar[:, None]
    rhs = np.einsum("kn,knp->kp", W * yc, Zc)
    beta = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
    intercept = ybar - np.einsum("kp,kp->k", zbar, beta)
    return beta, intercept


def predict_local_experts(Znew: np.ndarray, beta: np.ndarray, intercept: np.ndarray,
                          d2_new_centers: np.ndarray, h: float):
    g = np.exp(-0.5 * d2_new_centers.astype(np.float64) / (float(h) * float(h)))
    gsum = g.sum(axis=1)
    g = g / np.maximum(gsum[:, None], 1e-300)
    pred_experts = Znew @ beta.T + intercept[None, :]
    pred = np.sum(g * pred_experts, axis=1)
    eff_n = 1.0 / np.maximum(np.sum(g * g, axis=1), 1e-300)
    max_gate = np.max(g, axis=1)
    return pred, float(np.median(eff_n)), float(np.median(max_gate))


def _standardize_cols(A, mu=None, sd=None):
    A = np.asarray(A, dtype=np.float64)
    if mu is None:
        mu = A.mean(axis=0)
    if sd is None:
        sd = A.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
    return (A - mu) / sd, mu, sd


def tune_and_fit_gating(Ztr: np.ndarray, Zte: np.ndarray, ytr: np.ndarray,
                        tr_global: np.ndarray, te_global: np.ndarray,
                        dist2: np.ndarray, med_d: float, inner,
                        n_experts: int = GATING_EXPERTS):
    """Tune width on inner folds only, then fit experts on the outer training set."""
    grid = GATING_WIDTH_MULTS * float(med_d)
    sse = np.zeros(len(grid), dtype=np.float64)
    n_val = 0
    for itr, ite in inner:
        itr = np.asarray(itr, dtype=int)
        ite = np.asarray(ite, dtype=int)
        tr_i = tr_global[itr]
        te_i = tr_global[ite]
        Zi, mu_i, sd_i = _standardize_cols(Ztr[itr])
        Zv = (np.asarray(Ztr[ite], dtype=np.float64) - mu_i) / sd_i
        centers_i = select_centers(tr_i, min(n_experts, len(tr_i)), dist2)
        d2_ct = dist2[np.ix_(centers_i, tr_i)]
        d2_vc = dist2[np.ix_(te_i, centers_i)]
        for hi, h in enumerate(grid):
            beta, intercept = fit_local_experts(Zi, ytr[itr], d2_ct, float(h))
            pred, _, _ = predict_local_experts(Zv, beta, intercept, d2_vc, float(h))
            sse[hi] += float(np.sum((pred - ytr[ite]) ** 2))
        n_val += len(ite)
    inner_mse = sse / max(n_val, 1)
    best = int(np.argmin(inner_mse))
    chosen_h = float(grid[best])
    chosen_mult = float(GATING_WIDTH_MULTS[best])

    Ztr_std, mu, sd = _standardize_cols(Ztr)
    Zte_std = (np.asarray(Zte, dtype=np.float64) - mu) / sd
    centers = select_centers(tr_global, min(n_experts, len(tr_global)), dist2)
    d2_ct = dist2[np.ix_(centers, tr_global)]
    d2_tc = dist2[np.ix_(te_global, centers)]
    beta, intercept = fit_local_experts(Ztr_std, ytr, d2_ct, chosen_h)
    pred, eff_n, max_gate = predict_local_experts(Zte_std, beta, intercept, d2_tc, chosen_h)
    coef_med = np.median(beta, axis=0)
    coef_mean = np.mean(beta, axis=0)
    info = {
        "n_experts": int(len(centers)),
        "feature_names": list(GATING_FEATURES),
        "width_grid_multipliers": [float(x) for x in GATING_WIDTH_MULTS],
        "width_grid_h": [float(x) for x in grid],
        "inner_mse_by_width": [float(x) for x in inner_mse],
        "chosen_width_multiplier": chosen_mult,
        "chosen_width_h": chosen_h,
        "median_pairwise_distance_scale": float(med_d),
        "ridge_alpha": float(GATING_RIDGE_ALPHA),
        "expert_coef_median": [float(x) for x in coef_med],
        "expert_coef_mean": [float(x) for x in coef_mean],
        "expert_intercept_median": float(np.median(intercept)),
        "gate_effective_n_test_median": float(eff_n),
        "gate_max_weight_test_median": float(max_gate),
        "n_train": int(len(tr_global)),
        "n_test": int(len(te_global)),
    }
    return pred, info


def _node_strength(Xtr_sel: np.ndarray, Xte_sel: np.ndarray, sel_idx: np.ndarray,
                   n_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray):
    m = len(sel_idx)
    if m == 0:
        return (
            np.zeros((Xtr_sel.shape[0], n_nodes), dtype=np.float32),
            np.zeros((Xte_sel.shape[0], n_nodes), dtype=np.float32),
        )
    rows = np.concatenate([np.arange(m, dtype=np.int32), np.arange(m, dtype=np.int32)])
    cols = np.concatenate([edge_u[sel_idx].astype(np.int32), edge_v[sel_idx].astype(np.int32)])
    inc = sp.csr_matrix(
        (np.ones(2 * m, dtype=np.float32), (rows, cols)), shape=(m, n_nodes),
    )
    Str = np.asarray((inc.T @ Xtr_sel.T).T, dtype=np.float32)
    Ste = np.asarray((inc.T @ Xte_sel.T).T, dtype=np.float32)
    return Str, Ste


def _select_and_strength(rest_edges: np.ndarray, tr: np.ndarray, te: np.ndarray,
                         pinv, Dtr32, Dte32, yres: np.ndarray,
                         n_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray,
                         rcrit: float):
    """Residualise edges, select pos/neg networks, return node-strength blocks."""
    Xtr = np.array(rest_edges[tr], dtype=np.float32, copy=True)
    Xte = np.array(rest_edges[te], dtype=np.float32, copy=True)
    Bc = (pinv @ Xtr).astype(np.float32)
    Xtr -= (Dtr32 @ Bc).astype(np.float32)
    Xte -= (Dte32 @ Bc).astype(np.float32)
    mu_e = Xtr.mean(axis=0)
    Xtr -= mu_e
    Xte -= mu_e
    yc = yres - yres.mean()
    denom_y = float(np.sqrt(np.sum(yc * yc)))
    num = (Xtr.T @ yc.astype(np.float32)).astype(np.float64)
    ssx = np.einsum("ij,ij->j", Xtr, Xtr).astype(np.float64)
    denom = np.sqrt(np.maximum(ssx, 1e-30) * max(denom_y * denom_y, 1e-30))
    r = num / denom
    pos = r > rcrit
    neg = r < -rcrit
    pos_idx = np.where(pos)[0]
    neg_idx = np.where(neg)[0]
    Sp_tr, Sp_te = _node_strength(Xtr[:, pos_idx], Xte[:, pos_idx], pos_idx,
                                  n_nodes, edge_u, edge_v)
    Sn_tr, Sn_te = _node_strength(Xtr[:, neg_idx], Xte[:, neg_idx], neg_idx,
                                  n_nodes, edge_u, edge_v)
    counts = {
        "n_edges": int(rest_edges.shape[1]),
        "n_positive": int(len(pos_idx)),
        "n_negative": int(len(neg_idx)),
        "r_threshold_abs": float(rcrit),
    }
    return Sp_tr, Sn_tr, Sp_te, Sn_te, counts


def _rcrit_for_n(n_train: int) -> float:
    df = max(int(n_train) - 2, 1)
    tcrit = float(student_t.ppf(1.0 - CPM_EDGE_P / 2.0, df))
    return tcrit / float(np.sqrt(tcrit * tcrit + df))


def _cpm_build_features(rest200, rest400, tr, te, cov, y, subjects):
    """Build CPM node-strength features using only the supplied training rows."""
    tr = np.asarray(tr, dtype=int)
    te = np.asarray(te, dtype=int)
    Dtr, Dte, by, yres, _ = prepare_outer(cov, y, subjects, tr, te)
    cov_tr_part = Dtr @ by
    cov_te_part = Dte @ by
    pinv = np.linalg.pinv(Dtr).astype(np.float32)
    Dtr32 = Dtr.astype(np.float32)
    Dte32 = Dte.astype(np.float32)
    rcrit = _rcrit_for_n(len(tr))
    Sp200_tr, Sn200_tr, Sp200_te, Sn200_te, c200 = _select_and_strength(
        rest200, tr, te, pinv, Dtr32, Dte32, yres, N200, TRI200[0], TRI200[1], rcrit,
    )
    Sp400_tr, Sn400_tr, Sp400_te, Sn400_te, c400 = _select_and_strength(
        rest400, tr, te, pinv, Dtr32, Dte32, yres, N400, TRI400[0], TRI400[1], rcrit,
    )
    Ftr = np.column_stack([Sp200_tr, Sn200_tr, Sp400_tr, Sn400_tr]).astype(np.float32)
    Fte = np.column_stack([Sp200_te, Sn200_te, Sp400_te, Sn400_te]).astype(np.float32)
    return Ftr, Fte, yres, cov_tr_part, cov_te_part, {"schaefer200": c200, "schaefer400": c400}, rcrit


def _ridge_inner_predictions(Ftr: np.ndarray, Fte: np.ndarray, yres: np.ndarray):
    """Predict yres on held-out rows for every alpha in the fixed grid."""
    mu = Ftr.mean(axis=0)
    sd = Ftr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    A = (Ftr - mu) / sd
    B = (Fte - mu) / sd
    G = (A @ A.T).astype(np.float64)
    K = (B @ A.T).astype(np.float64)
    del A, B
    G = 0.5 * (G + G.T)
    GramA = G - G.mean(0)[None, :] - G.mean(1)[:, None] + G.mean()
    GramA = 0.5 * (GramA + GramA.T)
    Cross = K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()
    b = np.asarray(yres, dtype=np.float64)
    ym = float(b.mean())
    bc = b - ym
    lam, V = np.linalg.eigh(GramA)
    lam = np.maximum(lam, 0.0)
    proj = V.T @ bc
    C = Cross @ V
    alphas = np.asarray(ALPHAS, dtype=np.float64)
    pred_centered = C @ (proj[:, None] / (lam[:, None] + alphas[None, :]))
    return pred_centered + ym


def cpm_fold(rest200: np.ndarray, rest400: np.ndarray, tr: np.ndarray, te: np.ndarray,
             cov, y: np.ndarray, subjects, inner):
    """Nested CPM-style edge selection at 200+400 with node-strength ridge score.

    Inner folds select their own edges on inner-training rows only when producing
    the outer-training OOF CPM score used to tune alpha and fit the stack.  The
    outer-test CPM score uses edges selected on the full outer-training fold.
    """
    tr = np.asarray(tr, dtype=int)
    te = np.asarray(te, dtype=int)
    alphas = np.asarray(ALPHAS, dtype=np.float64)
    sse = np.zeros(len(alphas), dtype=np.float64)
    pred_all = np.zeros((len(tr), len(alphas)), dtype=np.float64)
    for itr, ite in inner:
        itr = np.asarray(itr, dtype=int)
        ite = np.asarray(ite, dtype=int)
        tr_i, te_i = tr[itr], tr[ite]
        Ftr_i, Fte_i, yres_i, cov_tr_i, cov_te_i, _, _ = _cpm_build_features(
            rest200, rest400, tr_i, te_i, cov, y, subjects,
        )
        pred_resid = _ridge_inner_predictions(Ftr_i, Fte_i, yres_i)
        pred_y = pred_resid + cov_te_i[:, None]
        sse += np.sum((pred_y - y[te_i][:, None]) ** 2, axis=0)
        pred_all[ite, :] = pred_y
        del Ftr_i, Fte_i, pred_resid, pred_y
    inner_mse = sse / max(len(tr), 1)
    best_j = int(np.argmin(inner_mse))
    best_alpha = float(alphas[best_j])
    cpm_in = pred_all[:, best_j]

    # Outer fit: edges selected on the full outer-training fold, alpha fixed
    # from inner folds; ordinary kernel-ridge solve with the selected alpha.
    Ftr, Fte, yres, cov_tr_part, cov_te_part, counts, rcrit = _cpm_build_features(
        rest200, rest400, tr, te, cov, y, subjects,
    )
    mu = Ftr.mean(axis=0)
    sd = Ftr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Ftr = (Ftr - mu) / sd
    Fte = (Fte - mu) / sd
    G = (Ftr @ Ftr.T).astype(np.float64)
    K = (Fte @ Ftr.T).astype(np.float64)
    G = 0.5 * (G + G.T)
    coef = np.linalg.solve(G + best_alpha * np.eye(len(tr)), yres)
    cpm_te = (K @ coef) + cov_te_part
    del G, K, Ftr, Fte, coef, pred_all
    info = {
        "edge_p_threshold_two_sided": float(CPM_EDGE_P),
        "r_threshold_abs_outer": float(rcrit),
        "selection_outer": counts,
        "n_node_strength_features": int(2 * N200 + 2 * N400),
        "node_strength_feature_order": "200 pos, 200 neg, 400 pos, 400 neg",
        "ridge_alpha": float(best_alpha),
        "inner_mse_min": float(np.min(inner_mse)),
        "inner_edge_selection": "re-run inside each inner fold on inner-training rows only",
    }
    return cpm_in, cpm_te, info


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
