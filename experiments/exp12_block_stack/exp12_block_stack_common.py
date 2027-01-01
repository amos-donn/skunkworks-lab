"""Shared definitions for Experiment 12 (block-weighted stacking and task forms).

All new files for this experiment use the ``exp12_block_stack_*`` prefix so
they cannot collide with another chat's Experiment 12 files.
The target is CogTotalComp_AgeAdj (stored as ``y_total`` in the cohort JSON).
Only aggregate results (split-level metrics, alpha/weight summaries) are
written to git. Subject IDs, subject rows and feature matrices stay in
~/hcp_cache.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp11_common import ALPHAS, EXP8_DIR, EXP10_DIR, EXP11_DIR, FAMILY_SOURCE, INNER, RES, TASKS, load_task_base  # noqa: E402
from exp8_common import SEED, make_subject_folds, metrics_from_oof, summarize_reps  # noqa: E402
from exp9_common import family_batch_summary, load_family_batches, make_family_folds  # noqa: E402
from run_model_exp8 import zscore_inplace  # noqa: E402
from scipy.optimize import nnls  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

EXP12_CACHE = os.path.expanduser("~/hcp_cache/exp12_block_stack")
os.makedirs(EXP12_CACHE, exist_ok=True)


def prepare_outer(cov, y, subjects, tr, te):
    cov_tr = cov[tr].copy()
    cov_te = cov[te].copy()
    for j in range(cov_tr.shape[1]):
        med = np.nanmedian(cov_tr[:, j])
        if not np.isfinite(med):
            med = 0.0
        cov_tr[np.isnan(cov_tr[:, j]), j] = med
        cov_te[np.isnan(cov_te[:, j]), j] = med
    mu_c = cov_tr.mean(0)
    sd_c = cov_tr.std(0)
    sd_c[sd_c < 1e-10] = 1.0
    Dtr = np.column_stack([np.ones(len(tr)), (cov_tr - mu_c) / sd_c])
    Dte = np.column_stack([np.ones(len(te)), (cov_te - mu_c) / sd_c])
    ytr = y[tr]
    by = np.linalg.lstsq(Dtr, ytr, rcond=None)[0]
    yres = ytr - Dtr @ by
    inner = list(GroupKFold(n_splits=INNER).split(np.zeros(len(tr)), yres, groups=subjects[tr]))
    return Dtr, Dte, by, yres, inner


def block_prep(Xz, tr, te, pinv, Dtr32, Dte32, standardise=True):
    """Residualise on training covariates and (optionally) standardise columns."""
    Xtr = np.array(Xz[tr], dtype=np.float32, copy=True)
    Xte = np.array(Xz[te], dtype=np.float32, copy=True)
    B = pinv @ Xtr
    Xtr -= Dtr32 @ B
    Xte -= Dte32 @ B
    if standardise:
        mu = Xtr.mean(0)
        sd = Xtr.std(0)
        sd[sd < 1e-8] = 1.0
        Xtr -= mu
        Xtr /= sd
        Xte -= mu
        Xte /= sd
    return Xtr, Xte


def block_gram(Xz, tr, te, pinv, Dtr32, Dte32):
    Xtr, Xte = block_prep(Xz, tr, te, pinv, Dtr32, Dte32, standardise=True)
    G = (Xtr @ Xtr.T).astype(np.float64)
    K = (Xte @ Xtr.T).astype(np.float64)
    return G, K


def fit_gram_all(G, K, yres, inner):
    """Exact inner-OOF and outer-test residual predictions for all alphas.

    Follows the Experiment 10/11 shared-Gram ridge solver. Returns centred
    residual predictions so block-specific alpha ensembles can add an intercept
    once. For the usual single-model prediction:
        inner = inner_centered[:, j] + inner_offset + cov_train_part
        test  = te_centered[:, j] + cov_test_part
    """
    G = 0.5 * (G + G.T)
    n = len(yres)
    n_te = K.shape[0]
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
        lam, V = np.linalg.eigh(GramA)
        lam = np.maximum(lam, 0.0)
        proj = V.T @ bc
        C = Cross @ V
        inner_centered[ite, :] = C @ (proj[:, None] / (lam[:, None] + ALPHAS[None, :]))
        inner_offset[ite] = ym
    mses = np.mean((inner_centered + inner_offset[:, None] - yres[:, None]) ** 2, axis=0)
    best_j = int(np.argmin(mses))
    # Outer-test residual prediction for every alpha from one eigendecomposition.
    lam_g, V_g = np.linalg.eigh(G)
    lam_g = np.maximum(lam_g, 0.0)
    yt = V_g.T @ yres
    KV = K @ V_g
    te_centered = KV @ (yt[:, None] / (lam_g[:, None] + ALPHAS[None, :]))
    return {
        "inner_centered": inner_centered,
        "inner_offset": inner_offset,
        "te_centered": te_centered,
        "inner_mse": mses,
        "best_j": best_j,
        "best_alpha": float(ALPHAS[best_j]),
    }


def choose_block_alphas(centered_list, offset, yres):
    """Choose one alpha per block by exact grid search on inner OOF predictions."""
    B = len(centered_list)
    n = len(yres)
    shape = (n,) + (len(ALPHAS),) * B
    combo = offset.reshape((n,) + (1,) * B)
    for b in range(B):
        sh = [n] + [1] * B
        sh[1 + b] = len(ALPHAS)
        combo = combo + centered_list[b].reshape(sh)
    diff = combo - yres.reshape((n,) + (1,) * B)
    mse = np.mean(diff * diff, axis=0)
    idx = np.unravel_index(int(np.argmin(mse)), mse.shape)
    return tuple(int(i) for i in idx), float(np.min(mse))


def fit_stack_linear(P_in, y_in, P_te):
    """Unconstrained least-squares weights plus intercept on inner-OOF scores."""
    A = np.column_stack([P_in, np.ones(len(P_in))])
    A_te = np.column_stack([P_te, np.ones(len(P_te))])
    coef = np.linalg.lstsq(A, y_in, rcond=None)[0]
    return A_te @ coef, coef[:-1].astype(float), float(coef[-1])


def fit_stack_nnls(P_in, y_in, P_te):
    """Non-negative least-squares weights plus free intercept (Exp 10 convention)."""
    pbar = P_in.mean(0)
    ybar = float(y_in.mean())
    w, _ = nnls(P_in - pbar, y_in - ybar)
    b = ybar - float(pbar @ w)
    return P_te @ w + b, w.astype(float), float(b)


def stat_summary(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return {}
    return {
        "n": int(len(v)),
        "median": round(float(np.median(v)), 6),
        "mean": round(float(v.mean()), 6),
        "min": round(float(v.min()), 6),
        "max": round(float(v.max()), 6),
        "q25": round(float(np.percentile(v, 25)), 6),
        "q75": round(float(np.percentile(v, 75)), 6),
    }


def summarize_model(rep_metrics, n, n_features, reps, runtime_s):
    summary = summarize_reps(rep_metrics, n, n_features, reps)
    rvals = np.array([m["r"] for m in rep_metrics], dtype=float)
    summary["r"]["ci95_low"] = round(float(np.percentile(rvals, 2.5)), 6)
    summary["r"]["ci95_high"] = round(float(np.percentile(rvals, 97.5)), 6)
    summary["runtime_s"] = round(float(runtime_s), 1)
    return summary


def paired_compare(a, b, label):
    ra = a.get("replicates", [])
    rb = b.get("replicates", [])
    by_a = {int(r["rep"]): r for r in ra if "rep" in r}
    by_b = {int(r["rep"]): r for r in rb if "rep" in r}
    common = sorted(set(by_a) & set(by_b))
    if not common:
        return None
    dr = np.array([by_b[i]["r"] - by_a[i]["r"] for i in common], dtype=float)
    dr2 = np.array([by_b[i]["r2"] - by_a[i]["r2"] for i in common], dtype=float)
    dmae = np.array([by_b[i]["mae"] - by_a[i]["mae"] for i in common], dtype=float)
    return {
        "label": label,
        "n_paired_reps": len(common),
        "median_r_a": round(float(np.median([by_a[i]["r"] for i in common])), 4),
        "median_r_b": round(float(np.median([by_b[i]["r"] for i in common])), 4),
        "median_delta_r_b_minus_a": round(float(np.median(dr)), 4),
        "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
        "n_reps_b_better_r": int(np.sum(dr > 0)),
        "median_delta_r2_b_minus_a": round(float(np.median(dr2)), 4),
        "median_delta_mae_b_minus_a": round(float(np.median(dmae)), 3),
    }
