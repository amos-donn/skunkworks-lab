"""Ridge/block-stack fitting helpers for Experiment 18.

Implements the exp11 rest-FC recipe (subject edge z-scoring, outer-training
covariate residualisation of edges and target, training standardisation,
linear ridge with inner 4-fold alpha tuning, covariate add-back) and a
two-block NNLS stack (rest + thickness).  All fitting functions operate on
one cohort; the external test cohort is only passed to ``predict`` methods.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from sklearn.model_selection import GroupKFold

from exp18_external_common import (
    ALPHAS,
    HCP_COV_NAMES,
    N_INNER,
    SEED,
    zscore_rows,
)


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


def _inner_alpha(G, yres, inner):
    """Exact inner-OOF predictions for all alphas from the shared Gram."""
    n = len(yres)
    preds = np.zeros((n, len(ALPHAS)), dtype=np.float64)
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
        preds[ite, :] = ym + C @ (proj[:, None] / (lam[:, None] + ALPHAS[None, :]))
    mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
    j = int(np.argmin(mses))
    return int(j), preds[:, j], mses


def fit_ridge_full(Xz, y, cov, inner_groups=None, alphas=ALPHAS):
    """Fit the exp11 recipe on all rows of one training cohort.

    Parameters
    ----------
    Xz : [n, p] subject z-scored features (already row-z-scored).
    y : [n] target.
    cov : [n, d] covariates.
    inner_groups : optional group labels for inner 4-fold alpha tuning.
        Defaults to one unique group per subject (subject-unique CV).
    """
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
    inner = list(
        GroupKFold(n_splits=N_INNER).split(np.zeros(n), yres, groups=np.asarray(inner_groups))
    )
    j, inner_pred, inner_mse = _inner_alpha(G, yres, inner)
    best_a = float(alphas[j])
    coef = np.linalg.solve(G + best_a * np.eye(n), yres)
    w = (Xtr.T @ coef).astype(np.float64)
    model = {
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
    return model


def predict_ridge(model, Xz_test, cov_test):
    """Apply a fitted ridge model to a new cohort with no refitting."""
    X = np.asarray(Xz_test, dtype=np.float32)
    cov_te = np.array(cov_test, dtype=np.float64, copy=True)
    for j, m in enumerate(model["cov_median"]):
        cov_te[np.isnan(cov_te[:, j]), j] = m
    Dte = np.column_stack(
        [np.ones(len(X)), (cov_te - model["mu_c"]) / model["sd_c"]]
    )
    Xres = X - Dte.astype(np.float32) @ model["B"]
    Xstd = (Xres - model["mu_x"]) / model["sd_x"]
    return Xstd.astype(np.float32) @ model["w"].astype(np.float32) + Dte @ model["by"]


def oof_block_predictions(Xz, y, cov, subjects, n_splits=4):
    """Out-of-fold block scores on HCP for learning stack weights.

    Whole subject folds are used; each fold fits the exp11 ridge recipe on its
    training rows and predicts the held-out rows.  No test-cohort data enters.
    """
    y = np.asarray(y, dtype=np.float64)
    subjects = np.asarray(subjects)
    inner = list(
        GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups=subjects)
    )
    oof = np.full(len(y), np.nan, dtype=np.float64)
    alphas = []
    for tr, te in inner:
        if len(tr) < 8 or len(te) < 2:
            continue
        m = fit_ridge_full(Xz[tr], y[tr], cov[tr], inner_groups=subjects[tr])
        oof[te] = predict_ridge(m, Xz[te], cov[te])
        alphas.append(m["alpha"])
    if not np.isfinite(oof).all():
        raise RuntimeError("incomplete OOF block predictions")
    return oof, alphas


def fit_nnls_stack(scores_in, y_in):
    """NNLS weights on held-out HCP block scores, with free intercept."""
    P = np.asarray(scores_in, dtype=np.float64)
    y = np.asarray(y_in, dtype=np.float64)
    pbar = P.mean(0)
    ybar = float(y.mean())
    w, _ = nnls(P - pbar, y - ybar)
    b = ybar - float(pbar @ w)
    return w.astype(float), float(b)


def apply_nnls_stack(scores_te, w, b):
    return np.asarray(scores_te, dtype=np.float64) @ w + b


def make_site_folds(sites, seed, n_folds=6):
    """Random site-grouped folds balanced by subject count (same as exp2)."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(np.asarray(sites).tolist())))
    counts = {s: int((np.asarray(sites) == s).sum()) for s in uniq}
    fold_sites = [[] for _ in range(n_folds)]
    fold_sizes = np.zeros(n_folds, dtype=int)
    for s in rng.permutation(uniq):
        j = int(np.argmin(fold_sizes))
        fold_sites[j].append(str(s))
        fold_sizes[j] += counts[s]
    folds = []
    for ss in fold_sites:
        folds.append(np.where(np.isin(np.asarray(sites), ss))[0])
    return folds


def within_cohort_oof(Xz, y, cov, subjects, sites, n_reps=20, n_folds=6,
                      seed=SEED):
    """Site-held-out OOF predictions for the ABIDE reference.

    Outer folds hold out whole sites.  Inner 4-fold alpha tuning also holds
    out whole sites inside each outer-training set.  Returns one OOF vector
    per outer split design and per-replicate metrics are computed by caller.
    """
    y = np.asarray(y, dtype=np.float64)
    subjects = np.asarray(subjects)
    sites = np.asarray(sites)
    n = len(y)
    oofs = []
    for rep in range(n_reps):
        folds = make_site_folds(sites, seed + 1000 * rep, n_folds=n_folds)
        oof = np.full(n, np.nan, dtype=np.float64)
        for te in folds:
            tr = np.setdiff1d(np.arange(n), te)
            # inner site-grouped folds inside outer train
            m = fit_ridge_full(
                Xz[tr], y[tr], cov[tr], inner_groups=sites[tr]
            )
            oof[te] = predict_ridge(m, Xz[te], cov[te])
        if not np.isfinite(oof).all():
            raise RuntimeError(f"incomplete OOF in within-ABIDE rep {rep}")
        oofs.append(oof)
    return oofs
