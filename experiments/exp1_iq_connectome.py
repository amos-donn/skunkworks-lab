"""Skunkworks Lab - Experiment 1: predict IQ from ABIDE I CC200 connectomes.

Honest protocol:
  * 6 outer folds grouped by scanning site (the same folds as connectome-iq).
  * Every preprocessing step, hyperparameter and stack weight is fitted on the
    outer-training sites only. The outer test sites never enter any fit.
  * Primary metric: out-of-fold Pearson r between predicted and real FIQ.
  * We also report R^2, MAE, per-fold r, subject bootstrap 95% CI and a
    site-cluster bootstrap 95% CI.

Usage:
  python experiments/exp1_iq_connectome.py \
      --data /tmp/abide_exp/cc200_abide962.npz \
      --out experiments/results/exp1_results.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.optimize import nnls
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVR

FOLDS = [
    {"fold": 0, "sites": ["NYU"], "baseline_alpha": 10000.0},
    {"fold": 1, "sites": ["CMU", "SDSU", "UM_1"], "baseline_alpha": 0.1},
    {"fold": 2, "sites": ["OLIN", "SBL", "STANFORD", "UCLA_1"], "baseline_alpha": 10000.0},
    {"fold": 3, "sites": ["LEUVEN_1", "TRINITY", "USM"], "baseline_alpha": 0.1},
    {"fold": 4, "sites": ["KKI", "PITT", "UCLA_2", "UM_2"], "baseline_alpha": 10000.0},
    {"fold": 5, "sites": ["CALTECH", "MAX_MUN", "OHSU", "YALE"], "baseline_alpha": 10000.0},
]

ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
TOPK_KS = [50, 100, 200, 500, 1000]
TOPK_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
PLS_COMPONENTS = [1, 2, 3, 5, 8, 12, 16]
SVR_CS = [0.5, 2.0, 10.0]
SITE_K = [1, 3, 5]


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def mse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.mean((a - b) ** 2))


def group_inner_folds(sites_tr: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    gkf = GroupKFold(n_splits=4)
    return [(itr, ite) for itr, ite in gkf.split(np.zeros(len(sites_tr)), groups=sites_tr)]


def svd_standard(X: np.ndarray, tr: np.ndarray, te: np.ndarray):
    """Standardise edges on training subjects, then SVD to a small basis."""
    Xtr = np.asarray(X[tr], dtype=np.float64)
    Xte = np.asarray(X[te], dtype=np.float64)
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-10] = 1.0
    A = (Xtr - mu) / sd
    B = (Xte - mu) / sd
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    keep = S > 1e-7 * max(S[0], 1.0)
    Ztr = U[:, keep] * S[keep]
    Zte = B @ Vt[keep].T
    return Ztr, Zte, Vt[keep], S[keep]


def ridge_inner_oof(Ztr, y, folds, alpha):
    pred = np.zeros(len(y))
    for itr, ite in folds:
        m = Ridge(alpha=alpha).fit(Ztr[itr], y[itr])
        pred[ite] = m.predict(Ztr[ite])
    return pred


def ridge_tuned(Ztr, Zte, y, folds, alphas=ALPHAS):
    # Hyperparameter choice uses inner-CV mean squared error (calibrated predictions).
    best_a, best_s, best_oof = None, np.inf, None
    for a in alphas:
        oof = ridge_inner_oof(Ztr, y, folds, a)
        sc = mse(oof, y)
        if sc < best_s:
            best_a, best_s, best_oof = float(a), sc, oof
    m = Ridge(alpha=best_a).fit(Ztr, y)
    return best_a, m.predict(Zte), best_oof


def pls_tuned(Ztr, Zte, y, folds):
    best_c, best_r, best_oof = None, np.inf, None
    for nc in PLS_COMPONENTS:
        oof = np.zeros(len(y))
        for itr, ite in folds:
            m = PLSRegression(n_components=nc, scale=False).fit(Ztr[itr], y[itr])
            oof[ite] = m.predict(Ztr[ite]).ravel()
        sc = mse(oof, y)
        if sc < best_r:
            best_c, best_r, best_oof = nc, sc, oof
    m = PLSRegression(n_components=best_c, scale=False).fit(Ztr, y)
    return best_c, m.predict(Zte).ravel(), best_oof


def svr_tuned(Ztr, Zte, y, folds):
    # Use the first 100 principal components, each scaled to unit variance on train.
    k = min(100, Ztr.shape[1])
    Ptr = Ztr[:, :k]
    Pte = Zte[:, :k]
    sd = Ptr.std(0)
    sd[sd < 1e-10] = 1.0
    Ptr = Ptr / sd
    Pte = Pte / sd
    best_c, best_r, best_oof = None, np.inf, None
    for c in SVR_CS:
        oof = np.zeros(len(y))
        for itr, ite in folds:
            m = SVR(C=c, gamma="scale", epsilon=1.0).fit(Ptr[itr], y[itr])
            oof[ite] = m.predict(Ptr[ite])
        sc = mse(oof, y)
        if sc < best_r:
            best_c, best_r, best_oof = float(c), sc, oof
    m = SVR(C=best_c, gamma="scale", epsilon=1.0).fit(Ptr, y)
    return best_c, m.predict(Pte), best_oof


def topk_ridge_tuned(Ztr, Zte, y, folds, Vt):
    """Select the top-k edges by training correlation, then ridge. k tuned inside train."""
    n = len(y)
    # Inner CV for every (k, alpha) on the same inner folds.
    pmat = {k: np.zeros(n) for k in TOPK_KS}
    scores = {}
    for itr, ite in folds:
        yc = y[itr] - y[itr].mean()
        c_edge = Vt.T @ (Ztr[itr].T @ yc)
        order = np.argsort(-np.abs(c_edge))
        for k in TOPK_KS:
            idx = order[:k]
            Ftr = Ztr[itr] @ Vt[:, idx]
            Fte = Ztr[ite] @ Vt[:, idx]
            for a in TOPK_ALPHAS:
                m = Ridge(alpha=a).fit(Ftr, y[itr])
                pmat[k][ite] += 0.0  # placeholder to keep key structure clear
                p = m.predict(Fte)
                key = (k, a)
                if key not in scores:
                    scores[key] = np.zeros(n)
                scores[key][ite] = p
    best_key, best_r, best_oof = None, np.inf, None
    for key, oof in scores.items():
        sc = mse(oof, y)
        if sc < best_r:
            best_key, best_r, best_oof = key, sc, oof
    k, a = best_key
    yc = y - y.mean()
    c_edge = Vt.T @ (Ztr.T @ yc)
    idx = np.argsort(-np.abs(c_edge))[:k]
    Ftr = Ztr @ Vt[:, idx]
    Fte = Zte @ Vt[:, idx]
    m = Ridge(alpha=a).fit(Ftr, y)
    return [int(k), float(a)], m.predict(Fte), best_oof


def make_cov(cov: np.ndarray, tr: np.ndarray):
    c = cov.copy()
    med = np.nanmedian(c[tr, 2])
    c[np.isnan(c[:, 2]), 2] = med
    mu = c[tr].mean(0)
    sd = c[tr].std(0)
    sd[sd < 1e-10] = 1.0
    return (c - mu) / sd


def site_subspace_projections(Ztr, Zte, sites_tr, ks=SITE_K):
    """Remove directions spanned by training-site means (unsupervised domain invariance)."""
    site_names = sorted(set(sites_tr))
    Zm = np.vstack([Ztr[sites_tr == s].mean(0) for s in site_names])
    # The site-mean subspace in the SVD-Z coordinates is spanned by the right
    # singular vectors of Zm (Ztr = A Vt.T, and Vt Vt.T = I).
    _, _, Wt = np.linalg.svd(Zm, full_matrices=False)
    out = {}
    for k in ks:
        kk = min(k, Wt.shape[0])
        Wk = Wt[:kk].T  # r x k
        P = np.eye(Ztr.shape[1]) - Wk @ Wk.T
        out[k] = (Ztr @ P, Zte @ P)
    return out


def bootstrap_cis(pred, y, sites, rng, n_boot=2000):
    n = len(y)
    rs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        rs[b] = pearson(pred[idx], y[idx])
    ci_subject = [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]
    uniq = sorted(set(sites.tolist()))
    rs2 = np.empty(n_boot)
    site_idx = [np.where(sites == s)[0] for s in uniq]
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([site_idx[p] for p in pick])
        rs2[b] = pearson(pred[idx], y[idx])
    ci_site = [float(np.percentile(rs2, 2.5)), float(np.percentile(rs2, 97.5))]
    return ci_subject, ci_site


def evaluate(name, pred, y, sites, rng, extra=None):
    r = pearson(pred, y)
    r2 = float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    mae = float(np.mean(np.abs(y - pred)))
    ci_subject, ci_site = bootstrap_cis(pred, y, sites, rng)
    fold_r = {}
    for f in FOLDS:
        mask = np.isin(sites, f["sites"])
        fold_r[str(f["fold"])] = round(pearson(pred[mask], y[mask]), 6)
    rec = {
        "r": round(r, 6),
        "r2": round(r2, 6),
        "mae": round(mae, 6),
        "ci_subject": [round(v, 6) for v in ci_subject],
        "ci_site_cluster": [round(v, 6) for v in ci_site],
        "pred_mean": round(float(pred.mean()), 4),
        "pred_sd": round(float(pred.std()), 4),
        "fold_r": fold_r,
    }
    if extra:
        rec.update(extra)
    print(f"[{name}] r={r:.4f} r2={r2:.4f} mae={mae:.2f} folds={[round(v,3) for v in fold_r.values()]}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/abide_exp/cc200_abide962.npz")
    ap.add_argument("--out", default="experiments/results/exp1_results.json")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.time()

    d = np.load(args.data, allow_pickle=True)
    X = d["X"].astype(np.zeros(1).dtype) if False else d["X"]
    y = d["y"].astype(np.float64)
    sites = d["sites"]
    G = d["G"].astype(np.float64)
    cov = d["cov"].astype(np.float64)
    ids = d["ids"]
    n = len(y)
    print(f"data: n={n}, sites={len(set(sites))}, edges={X.shape[1]}, graph={G.shape[1]}", flush=True)

    rng = np.random.default_rng(20261231)
    oof = {}
    extras = {name: {"alphas": [], "pick": []} for name in [
        "baseline_ridge_reproduced", "ridge_edges_tuned", "ridge_confound_removed",
        "ridge_confound_xy", "ridge_subject_z", "ridge_subject_center",
        "ridge_site_subspace_k1", "ridge_site_subspace_k3", "ridge_site_subspace_k5",
        "pls_edges", "svr_pca100", "topk_ridge", "ridge_graph", "ridge_covariates",
        "stack",
    ]}

    def put(key, fold, pred, extra_name=None, extra_val=None):
        if key not in oof:
            oof[key] = np.full(n, np.nan)
        oof[key][fold["_te"]] = pred
        if extra_name:
            extras[extra_name]["alphas"].append(extra_val)

    for fold in FOLDS:
        tf = time.time()
        te = np.isin(sites, fold["sites"])
        tr = ~te
        ytr = y[tr]
        sites_tr = sites[tr]
        inner = group_inner_folds(sites_tr)
        fmeta = {"_te": te}

        C = make_cov(cov, tr)
        Dtr = np.column_stack([np.ones(tr.sum()), C[tr]])
        Dte = np.column_stack([np.ones(te.sum()), C[te]])

        # ---------- raw Fisher-z edges (baseline feature set) ----------
        Ztr, Zte, Vt, S = svd_standard(X, tr, te)
        m = Ridge(alpha=fold["baseline_alpha"]).fit(Ztr, ytr)
        put("baseline_ridge_reproduced", fmeta, m.predict(Zte), "baseline_ridge_reproduced", fold["baseline_alpha"])

        a, p_te, oof_te = ridge_tuned(Ztr, Zte, ytr, inner)
        put("ridge_edges_tuned", fmeta, p_te, "ridge_edges_tuned", a)
        base_inner = {"ridge_edges_tuned": oof_te}
        base_outer = {"ridge_edges_tuned": p_te}

        # ---------- PLS ----------
        c, p_te, oof_te = pls_tuned(Ztr, Zte, ytr, inner)
        put("pls_edges", fmeta, p_te, "pls_edges", c)
        base_inner["pls_edges"] = oof_te
        base_outer["pls_edges"] = p_te

        # ---------- SVR on 100 PCs ----------
        c, p_te, oof_te = svr_tuned(Ztr, Zte, ytr, inner)
        put("svr_pca100", fmeta, p_te, "svr_pca100", c)
        base_inner["svr_pca100"] = oof_te
        base_outer["svr_pca100"] = p_te

        # ---------- top-k edge selection + ridge ----------
        pick, p_te, oof_te = topk_ridge_tuned(Ztr, Zte, ytr, inner, Vt)
        put("topk_ridge", fmeta, p_te, "topk_ridge", pick)
        base_inner["topk_ridge"] = oof_te
        base_outer["topk_ridge"] = p_te

        # ---------- graph features ----------
        mu_g = G[tr].mean(0)
        sd_g = G[tr].std(0)
        sd_g[sd_g < 1e-10] = 1.0
        Zg_tr = (G[tr] - mu_g) / sd_g
        Zg_te = (G[te] - mu_g) / sd_g
        a, p_te, oof_te = ridge_tuned(Zg_tr, Zg_te, ytr, inner)
        put("ridge_graph", fmeta, p_te, "ridge_graph", a)
        base_inner["ridge_graph"] = oof_te
        base_outer["ridge_graph"] = p_te

        # ---------- covariates only ----------
        a, p_te, oof_te = ridge_tuned(C[tr], C[te], ytr, inner)
        put("ridge_covariates", fmeta, p_te, "ridge_covariates", a)
        base_inner["ridge_covariates"] = oof_te
        base_outer["ridge_covariates"] = p_te

        # ---------- site-subspace harmonisation (honest: training sites only) ----------
        proj = site_subspace_projections(Ztr, Zte, sites_tr, SITE_K)
        for k in SITE_K:
            Atr, Ate = proj[k]
            a, p_te, oof_te = ridge_tuned(Atr, Ate, ytr, inner)
            key = f"ridge_site_subspace_k{k}"
            put(key, fmeta, p_te, key, a)
            if k == 1:
                base_inner[key] = oof_te
                base_outer[key] = p_te

        # ---------- subject-level standardisation (harmonisation, no site labels) ----------
        Xraw = X.astype(np.float64)
        rm = Xraw.mean(1, keepdims=True)
        rs = Xraw.std(1, keepdims=True)
        rs[rs < 1e-10] = 1.0
        Xz = (Xraw - rm) / rs
        Atr, Ate, _, _ = svd_standard(Xz, tr, te)
        a, p_te, oof_te = ridge_tuned(Atr, Ate, ytr, inner)
        put("ridge_subject_z", fmeta, p_te, "ridge_subject_z", a)
        base_inner["ridge_subject_z"] = oof_te
        base_outer["ridge_subject_z"] = p_te

        Xc = Xraw - rm
        Atr, Ate, _, _ = svd_standard(Xc, tr, te)
        a, p_te, oof_te = ridge_tuned(Atr, Ate, ytr, inner)
        put("ridge_subject_center", fmeta, p_te, "ridge_subject_center", a)
        base_inner["ridge_subject_center"] = oof_te
        base_outer["ridge_subject_center"] = p_te

        # ---------- confound removal (fit on training sites only) ----------
        Xtr_raw = Xraw[tr]
        Xte_raw = Xraw[te]
        B = np.linalg.lstsq(Dtr, Xtr_raw, rcond=None)[0]  # 5 x 19900
        Xtr_res = Xtr_raw - Dtr @ B
        Xte_res = Xte_raw - Dte @ B
        Xres = np.zeros_like(Xraw)
        Xres[tr] = Xtr_res
        Xres[te] = Xte_res
        Atr, Ate, _, _ = svd_standard(Xres, tr, te)
        a, p_te, oof_te = ridge_tuned(Atr, Ate, ytr, inner)
        put("ridge_confound_removed", fmeta, p_te, "ridge_confound_removed", a)
        base_inner["ridge_confound_removed"] = oof_te
        base_outer["ridge_confound_removed"] = p_te

        by = np.linalg.lstsq(Dtr, ytr, rcond=None)[0]
        ytr_res = ytr - Dtr @ by
        a, p_res, oof_res = ridge_tuned(Atr, Ate, ytr_res, inner)
        p_xy = p_res + Dte @ by
        oof_xy = oof_res + Dtr @ by
        put("ridge_confound_xy", fmeta, p_xy, "ridge_confound_xy", a)
        base_inner["ridge_confound_xy"] = oof_xy
        base_outer["ridge_confound_xy"] = p_xy

        # ---------- stacking (non-negative weights on inner OOF predictions) ----------
        names = list(base_inner)
        P = np.column_stack([base_inner[nm] for nm in names])
        Q = np.column_stack([base_outer[nm] for nm in names])
        pmean = P.mean(0)
        Pc = P - pmean
        yc = ytr - ytr.mean()
        w, _ = nnls(Pc, yc)
        stack_outer = ytr.mean() + (Q - pmean) @ w
        stack_inner = ytr.mean() + Pc @ w
        put("stack", fmeta, stack_outer, "stack", [round(float(x), 4) for x in w])

        print(f"fold {fold['fold']} done in {time.time()-tf:.1f}s", flush=True)

    results = {}
    meta = {
        "experiment": "Exp 1 - IQ from ABIDE I CC200 connectomes",
        "n": int(n),
        "n_sites": int(len(set(sites))),
        "n_edges": int(X.shape[1]),
        "cohort": "ABIDE I PCP CPAC filt_noglobal CC200, FIQ>50, <20 flat ROIs",
        "cv": "6 outer folds grouped by scanning site; all tuning inside outer train",
        "baseline_reference_r": 0.203249,
        "runtime_s": None,
    }
    for name, pred in oof.items():
        extra = {"per_fold_choice": extras.get(name, {}).get("alphas", [])}
        results[name] = evaluate(name, pred, y, sites, np.random.default_rng(12345 + len(name)), extra)
    meta["runtime_s"] = round(time.time() - t0, 1)
    out = {"meta": meta, "folds": FOLDS, "models": results}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
