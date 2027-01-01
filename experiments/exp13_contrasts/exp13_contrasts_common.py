"""Shared definitions for Experiment 13: all HCP task contrast (cope) maps.

All new files use the ``exp13_contrasts_*`` prefix.
Cohort: the same 960 all-7-task-complete subjects as Experiment 11 (Schaefer-1000,
998 populated parcels; 998 x 86 = 85,828 features).
Target: CogTotalComp_AgeAdj (y_total in the Exp8 cohort JSON).
Only aggregate results (split-level metrics, paired summaries, tuning
summaries, contrast metadata) go into git. Feature arrays stay in
~/hcp_cache/exp13_contrasts.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from sklearn.model_selection import GroupKFold

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp11_common import ALPHAS, EXP11_DIR, FAMILY_SOURCE, INNER, RES, TASKS, load_task_base  # noqa: E402
from exp8_common import SEED, metrics_from_oof, summarize_reps  # noqa: E402
from exp9_common import family_batch_summary, load_family_batches, make_family_folds  # noqa: E402
from run_model_exp8 import zscore_inplace  # noqa: E402

EXP13_CACHE = os.path.expanduser("~/hcp_cache/exp13_contrasts")
os.makedirs(EXP13_CACHE, exist_ok=True)

# HCP task contrast (cope) names, in cope-number order, exactly as listed in
# each task's level-2 Contrasts.txt (line c = cope c). Verified from the S3
# release for HCP subject 100307; filenames are
# tfMRI_<TASK>_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/cope<c>.feat/cope1.dtseries.nii
CONTRASTS_BY_TASK = {
    "wm": [
        (1, "2BK_BODY"), (2, "2BK_FACE"), (3, "2BK_PLACE"), (4, "2BK_TOOL"),
        (5, "0BK_BODY"), (6, "0BK_FACE"), (7, "0BK_PLACE"), (8, "0BK_TOOL"),
        (9, "2BK"), (10, "0BK"), (11, "2BK-0BK"), (12, "neg_2BK"),
        (13, "neg_0BK"), (14, "0BK-2BK"), (15, "BODY"), (16, "FACE"),
        (17, "PLACE"), (18, "TOOL"), (19, "BODY-AVG"), (20, "FACE-AVG"),
        (21, "PLACE-AVG"), (22, "TOOL-AVG"), (23, "neg_BODY"), (24, "neg_FACE"),
        (25, "neg_PLACE"), (26, "neg_TOOL"), (27, "AVG-BODY"), (28, "AVG-FACE"),
        (29, "AVG-PLACE"), (30, "AVG-TOOL"),
    ],
    "relational": [
        (1, "MATCH"), (2, "REL"), (3, "MATCH-REL"), (4, "REL-MATCH"),
        (5, "neg_MATCH"), (6, "neg_REL"),
    ],
    "social": [
        (1, "RANDOM"), (2, "TOM"), (3, "RANDOM-TOM"), (4, "neg_RANDOM"),
        (5, "neg_TOM"), (6, "TOM-RANDOM"),
    ],
    "motor": [
        (1, "CUE"), (2, "LF"), (3, "LH"), (4, "RF"), (5, "RH"), (6, "T"),
        (7, "AVG"), (8, "CUE-AVG"), (9, "LF-AVG"), (10, "LH-AVG"),
        (11, "RF-AVG"), (12, "RH-AVG"), (13, "T-AVG"), (14, "neg_CUE"),
        (15, "neg_LF"), (16, "neg_LH"), (17, "neg_RF"), (18, "neg_RH"),
        (19, "neg_T"), (20, "neg_AVG"), (21, "AVG-CUE"), (22, "AVG-LF"),
        (23, "AVG-LH"), (24, "AVG-RF"), (25, "AVG-RH"), (26, "AVG-T"),
    ],
    "language": [
        (1, "MATH"), (2, "STORY"), (3, "MATH-STORY"), (4, "STORY-MATH"),
        (5, "neg_MATH"), (6, "neg_STORY"),
    ],
    "emotion": [
        (1, "FACES"), (2, "SHAPES"), (3, "FACES-SHAPES"), (4, "neg_FACES"),
        (5, "neg_SHAPES"), (6, "SHAPES-FACES"),
    ],
    "gambling": [
        (1, "PUNISH"), (2, "REWARD"), (3, "PUNISH-REWARD"), (4, "neg_PUNISH"),
        (5, "neg_REWARD"), (6, "REWARD-PUNISH"),
    ],
}
TASK_PREFIX = {
    "wm": "WM", "relational": "RELATIONAL", "social": "SOCIAL", "motor": "MOTOR",
    "language": "LANGUAGE", "emotion": "EMOTION", "gambling": "GAMBLING",
}
TASK_LONG = {
    "wm": "Working memory", "relational": "Relational", "social": "Social",
    "motor": "Motor", "language": "Language", "emotion": "Emotion", "gambling": "Gambling",
}
# Experiment 11's one-contrast-per-family reference set.
SELECTED_7 = {
    "wm": 11, "relational": 4, "social": 6, "motor": 21,
    "language": 4, "emotion": 3, "gambling": 6,
}

ALL_CONTRASTS = []
for _task in TASKS:
    for _cope, _name in CONTRASTS_BY_TASK[_task]:
        ALL_CONTRASTS.append({
            "index": len(ALL_CONTRASTS),
            "task": _task,
            "cope": int(_cope),
            "name": _name,
            "label": f"{_task} cope{_cope} {_name}",
        })
N_CONTRASTS = len(ALL_CONTRASTS)
N_PARCELS = 998
N_FEATURES = N_CONTRASTS * N_PARCELS


def cope_key(subj: str, task: str, cope: int) -> str:
    p = TASK_PREFIX[task]
    return (
        f"HCP_1200/{subj}/MNINonLinear/Results/tfMRI_{p}/"
        f"tfMRI_{p}_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/"
        f"cope{cope}.feat/cope1.dtseries.nii"
    )


def contrast_index(task: str, cope: int) -> int:
    for c in ALL_CONTRASTS:
        if c["task"] == task and c["cope"] == int(cope):
            return int(c["index"])
    raise KeyError((task, cope))


def load_exp13_cohort():
    rows, subjects, y, age, sex, ok, motion = load_task_base()
    idx = np.where(np.all(ok, axis=1))[0]
    if len(idx) != 960:
        raise RuntimeError(f"expected 960 all-task subjects, got {len(idx)}")
    subj = subjects[idx]
    yy = y[idx]
    cov = np.column_stack([age[idx], sex[idx]] + [motion[idx, TASKS.index(t)] for t in TASKS])
    cov_names = ["age", "sex"] + [f"motion_{t}" for t in TASKS]
    return {
        "rows": rows, "idx": idx, "subjects": subj, "y": yy, "cov": cov,
        "cov_names": cov_names, "n": len(idx),
    }


def load_feature_matrix(rowz: bool = True):
    p = os.path.join(EXP13_CACHE, "X_all_schaefer1000" + ("" if rowz else "_raw") + ".npy")
    X = np.load(p, mmap_mode="r")
    if X.shape != (960, N_CONTRASTS, N_PARCELS):
        raise RuntimeError(f"unexpected exp13 feature shape {X.shape}")
    return X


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


def prep_flat(X_flat, tr, te, pinv, Dtr32, Dte32):
    Xtr = np.array(X_flat[tr], dtype=np.float32, copy=True)
    Xte = np.array(X_flat[te], dtype=np.float32, copy=True)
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


def block_grams_from_prepped(Xtr, Xte, n_contrasts: int, n_parcels: int = N_PARCELS):
    """Return per-contrast G/K lists and their sums for prepped feature matrix."""
    p = n_contrasts * n_parcels
    if Xtr.shape[1] != p:
        raise RuntimeError("feature width mismatch")
    Xtr3 = Xtr.reshape(len(Xtr), n_contrasts, n_parcels)
    Xte3 = Xte.reshape(len(Xte), n_contrasts, n_parcels)
    Gs = []
    Ks = []
    for j in range(n_contrasts):
        a = Xtr3[:, j, :]
        b = Xte3[:, j, :]
        Gs.append((a @ a.T).astype(np.float64))
        Ks.append((b @ a.T).astype(np.float64))
    return Gs, Ks


def gram_sum_blocks(Xtr, Xte, idxs, n_contrasts: int = N_CONTRASTS, n_parcels: int = N_PARCELS):
    """Sum Gram/cross matrices over selected contrast blocks without keeping per-contrast copies."""
    n = len(Xtr)
    if len(idxs) == n_contrasts:
        return (Xtr @ Xtr.T).astype(np.float64), (Xte @ Xtr.T).astype(np.float64)
    G = np.zeros((n, n), dtype=np.float64)
    K = np.zeros((len(Xte), n), dtype=np.float64)
    Xtr3 = Xtr.reshape(n, n_contrasts, n_parcels)
    Xte3 = Xte.reshape(len(Xte), n_contrasts, n_parcels)
    for j in idxs:
        a = Xtr3[:, j, :]
        G += (a @ a.T).astype(np.float64)
        K += (Xte3[:, j, :] @ a.T).astype(np.float64)
    return G, K


def fit_gram_single(G, K, yres, inner):
    """Exact inner-OOF alpha tuning then outer prediction at the selected alpha.

    Uses one eigendecomposition per inner fold and one linear solve at the
    chosen alpha; mathematically identical to the Experiment 10/11 solver.
    Returns centred residual predictions (add covariate parts separately).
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
        lam, V = np.linalg.eigh(GramA)
        lam = np.maximum(lam, 0.0)
        proj = V.T @ bc
        C = Cross @ V
        inner_centered[ite, :] = C @ (proj[:, None] / (lam[:, None] + ALPHAS[None, :]))
        inner_offset[ite] = ym
    mses = np.mean((inner_centered + inner_offset[:, None] - yres[:, None]) ** 2, axis=0)
    best_j = int(np.argmin(mses))
    alpha = float(ALPHAS[best_j])
    coef = np.linalg.solve(G + alpha * np.eye(n), yres)
    te_centered = K @ coef
    return {
        "inner_centered": inner_centered,
        "inner_offset": inner_offset,
        "inner_mse": mses,
        "best_j": best_j,
        "best_alpha": alpha,
        "te_centered": te_centered,
        "inner_pred": inner_centered[:, best_j] + inner_offset,
    }


def fit_nnls_stack(P_in, y_in, P_te):
    pbar = P_in.mean(0)
    ybar = float(y_in.mean())
    w, _ = nnls(P_in - pbar, y_in - ybar)
    b = ybar - float(pbar @ w)
    return P_te @ w + b, w.astype(float), float(b)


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


def alpha_counts(vals):
    from collections import Counter
    counts = Counter(float(v) for v in vals)
    mode_val, mode_n = counts.most_common(1)[0]
    return {
        "n_folds": len(vals),
        "median": round(float(np.median(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
        "most_common": mode_val,
        "most_common_fraction": round(mode_n / len(vals), 3),
        "counts": {str(k): int(counts[k]) for k in sorted(counts)},
    }
