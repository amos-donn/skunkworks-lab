"""Ridge, NNLS stack and bootstrap helpers for Experiment 25.

Adapted from the lab's exp18/exp22 external-cohort helpers so exp25 does not
depend on HCP-specific imports.  The ridge recipe is the exp11/exp18 recipe:
subject row-z features, outer-training covariate residualisation of features
and target, training standardisation, linear ridge with inner 4-fold
subject-unique alpha tuning, covariate add-back.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.model_selection import GroupKFold

import exp25_external_common as C


def _impute_cov(cov_tr, cov_te):
    cov_tr = np.array(cov_tr, dtype=np.float64, copy=True)
    cov_te = np.array(cov_te, dtype=np.float64, copy=True)
    med = np.zeros(cov_tr.shape[1], dtype=np.float64)
    for j in range(cov_tr.shape[1]):
        m = np.nanmedian(cov_tr[:, j])
        if not np.isfinite(m):
            m = 0.0
        med[j] = m
        cov_tr[np.isnan(cov_tr[:, j]), j] = m
        cov_te[np.isnan(cov_te[:, j]), j] = m
    return cov_tr, cov_te, med


def _inner_alpha(G, yres, inner, alphas=C.ALPHAS):
    n = len(yres)
    preds = np.zeros((n, len(alphas)), dtype=np.float64)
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
        Cm = Cross @ V
        preds[ite, :] = ym + Cm @ (proj[:, None] / (lam[:, None] + alphas[None, :]))
    mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
    j = int(np.argmin(mses))
    return int(j), preds[:, j], mses


def fit_ridge_full(Xz, y, cov, inner_groups=None, alphas=C.ALPHAS):
    y = np.asarray(y, dtype=np.float64)
    Xz = np.asarray(Xz, dtype=np.float32)
    n = len(y)
    cov_tr, _, med = _impute_cov(cov, cov)
    mu_c = cov_tr.mean(0)
    sd_c = cov_tr.std(0)
    sd_c[sd_c < 1e-10] = 1.0
    D = np.column_stack([np.ones(n), (cov_tr - mu_c) / sd_c])
    by = np.linalg.lstsq(D, y, rcond=None)[0]
    yres = y - D @ by

    pinv = np.linalg.pinv(D).astype(np.float32)
    D32 = D.astype(np.float32)
    Xtr = np.array(Xz, dtype=np.float32, copy=True)
    B = pinv @ Xtr
    Xtr -= D32 @ B
    mu_x = Xtr.mean(0)
    sd_x = Xtr.std(0)
    sd_x[sd_x < 1e-8] = 1.0
    Xtr -= mu_x
    Xtr /= sd_x
    G = (Xtr @ Xtr.T).astype(np.float64)
    G = 0.5 * (G + G.T)
    if inner_groups is None:
        inner_groups = np.arange(n)
    inner = list(GroupKFold(n_splits=C.INNER).split(np.zeros(n), yres, groups=np.asarray(inner_groups)))
    j, inner_pred, _ = _inner_alpha(G, yres, inner, alphas=alphas)
    best_a = float(alphas[j])
    coef = np.linalg.solve(G + best_a * np.eye(n), yres)
    w = (Xtr.T @ coef).astype(np.float64)
    return {
        "w": w,
        "B": B.astype(np.float32),
        "mu_x": mu_x.astype(np.float32),
        "sd_x": sd_x.astype(np.float32),
        "mu_c": mu_c,
        "sd_c": sd_c,
        "cov_median": med,
        "by": by,
        "alpha": best_a,
        "inner_r": float(np.corrcoef(inner_pred, yres)[0, 1]) if yres.std() > 0 else 0.0,
        "n_train": n,
    }


def predict_ridge(model, Xz_test, cov_test):
    X = np.asarray(Xz_test, dtype=np.float32)
    cov_te = np.array(cov_test, dtype=np.float64, copy=True)
    for j, m in enumerate(model["cov_median"]):
        cov_te[np.isnan(cov_te[:, j]), j] = m
    Dte = np.column_stack([np.ones(len(X)), (cov_te - model["mu_c"]) / model["sd_c"]])
    Xres = X - Dte.astype(np.float32) @ model["B"]
    Xstd = (Xres - model["mu_x"]) / model["sd_x"]
    return Xstd.astype(np.float32) @ model["w"].astype(np.float32) + Dte @ model["by"]


def fit_nnls_stack(scores_in, y_in):
    P = np.asarray(scores_in, dtype=np.float64)
    y = np.asarray(y_in, dtype=np.float64)
    pbar = P.mean(0)
    ybar = float(y.mean())
    w, _ = nnls(P - pbar, y - ybar)
    b = ybar - float(pbar @ w)
    return w.astype(float), float(b)


def apply_nnls_stack(scores_te, w, b):
    return np.asarray(scores_te, dtype=np.float64) @ w + b


def r2_mae(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    mae = float(np.mean(np.abs(y - p)))
    r = float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else float("nan")
    return r, r2, mae


def _boot(vals, seed, n_boot=C.N_BOOT):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "median": round(float(np.median(a)), 6),
        "mean": round(float(np.mean(a)), 6),
        "ci95_low": round(float(np.percentile(a, 2.5)), 6),
        "ci95_high": round(float(np.percentile(a, 97.5)), 6),
    }


def bootstrap_metrics(y, p, n_boot=C.N_BOOT, seed=C.SEED_BOOT):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    r, r2, mae = r2_mae(y, p)
    rng = np.random.default_rng(seed)
    rs, r2s, maes = [], [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, pt = y[idx], p[idx]
        if yt.std() == 0 or pt.std() == 0:
            continue
        rr, rr2, mm = r2_mae(yt, pt)
        rs.append(rr); r2s.append(rr2); maes.append(mm)
    return {
        "n": int(n),
        "r": round(float(r), 6),
        "r2": round(float(r2), 6),
        "mae": round(float(mae), 6),
        "pred_mean": round(float(p.mean()), 4),
        "pred_sd": round(float(p.std()), 4),
        "target_mean": round(float(y.mean()), 4),
        "target_sd": round(float(y.std()), 4),
        "bootstrap": {
            "n_boot": int(n_boot), "seed": int(seed),
            "r": _boot(rs, seed), "r2": _boot(r2s, seed), "mae": _boot(maes, seed),
        },
    }


def repeat_summary(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "median": round(float(np.median(a)), 6),
        "mean": round(float(np.mean(a)), 6),
        "q25": round(float(np.percentile(a, 25)), 6),
        "q75": round(float(np.percentile(a, 75)), 6),
        "min": round(float(np.min(a)), 6),
        "max": round(float(np.max(a)), 6),
        "ci95_low": round(float(np.percentile(a, 2.5)), 6),
        "ci95_high": round(float(np.percentile(a, 97.5)), 6),
    }
