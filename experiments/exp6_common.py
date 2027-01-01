"""Shared code for Experiment 6 - nonlinear models and compact interpretable features.

Pre-registered design (written before any outer test scores were seen):

Datasets
  * ABIDE I CC200: 962 people, 19 sites, 200 ROIs, 19,900 edges.
  * ABIDE II HCP2016: 866 people, 16 sites, 379 ROIs, 71,631 edges.
  * Target: raw FIQ (the best target in Experiment 4).

Splits and tuning
  * First 5 random site-grouped 6-fold designs from Experiment 2
    (seed 20261231 + 1000 * rep, reps 0..4). Every model and feature set uses
    the identical folds.
  * All preprocessing, network detection, PCA basis and target residualisation
    are fitted on the outer-training subjects only.
  * Every hyperparameter is chosen by inner 4-fold site-grouped CV on MSE
    inside the outer-training set. Outer test sites never enter any fit.

Preprocessing (the fixed Experiment 2/3 model pipeline)
  1. Subject-level edge z-scoring (fixed per-person transform, no fitted stats).
  2. Within each outer-training split, residualise edge features and FIQ on
     covariates (age, sex, mean FD, autism diagnosis, intercept). Covariates
     are standardised with training mean/SD; missing FD uses training median.
  3. Standardise residualised features per column with training mean/SD.
  4. Fit each model on residualised FIQ, then add the linear covariate part
     back to the prediction.

Feature set "edges"
  * Full Fisher-z edge matrix after the pipeline above.
  * ridge: linear ridge, alpha grid [0.01 .. 100000], inner site-grouped CV.
  * KRR RBF: exp(-gamma * squared Euclidean distance) on the standardised
    residualised edge vector; gamma grid = [0.25, 1, 4] * (1 / median
    training squared distance); alpha grid [0.001 .. 100]; both by inner CV.
  * elastic net: full edges; l1_ratio in {0.1, 0.5, 0.9}; 8 log-spaced alphas
    from alpha_max(l1_ratio) to 1e-3 * alpha_max on outer-training data;
    inner CV picks (l1_ratio, alpha).
  * gradient boosting and MLP: top 100 training-set PCs of the residualised
    standardised edges (a dense training-only basis; direct tree/MLP fits on
    71,631 edges are not tractable on this VM). GBM grid has 2 configs;
    small MLP = one hidden layer of 32 ReLU units, Adam, batch 64, max_iter
    200, alpha in {0.01, 0.1, 1.0}. Both tuned by inner CV.

Feature set "compact" (interpretable, computed inside each outer fold)
  * Functional network block means: 8 data-driven networks from KMeans on the
    rows of the outer-training mean raw Fisher-z connectivity matrix; 36
    block means (within and between networks) of the subject-z-scored edges.
  * Node strength: 200 or 379 sums of subject-z-scored edges (one per ROI).
  * Global efficiency: unweighted efficiency of the binary graph holding the
    top 10% strongest edges by subject-z value (fixed per-person measure).
  * Modularity: weighted Newman modularity of the positive part of the
    subject-z-scored edges under the training network partition.
  * Top 20 principal components of the residualised standardised edges
    (training-only basis).
  * Non-PC graph features are residualised on covariates and standardised on
    outer-training only; PCs are standardised on outer-training only.
  * Same five model families and grids as on the edges: ridge, KRR RBF,
    elastic net, gradient boosting, small MLP.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, enet_path
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor

from exp2_replication import N_FOLDS, N_INNER, SEED, make_site_folds, pearson, subject_z
from exp3_model import tune_alpha_fast

ALPHAS_RIDGE = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
RBF_GAMMA_MULTS = (0.25, 1.0, 4.0)
RBF_ALPHAS = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])
ENET_L1_RATIOS = (0.1, 0.5, 0.9)
ENET_N_ALPHAS = 8
ENET_EPS = 1e-3
ENET_MAX_ITER = 2000
ENET_TOL = 1e-3
N_PCS_EDGE_MODELS = 100
N_PCS_COMPACT = 20
N_NETWORKS = 8
EFF_DENSITY = 0.10

GBM_CONFIGS = [
    {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 7, "min_samples_leaf": 20, "l2_regularization": 1.0},
    {"max_iter": 300, "learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 10, "l2_regularization": 10.0},
]
MLP_HIDDEN = (32,)
MLP_ALPHAS = (0.01, 0.1, 1.0)
MLP_MAX_ITER = 200

MODEL_NAMES = [
    "ridge_edges",
    "krr_edges",
    "enet_edges",
    "gbm_edges",
    "mlp_edges",
    "ridge_compact",
    "krr_compact",
    "enet_compact",
    "gbm_compact",
    "mlp_compact",
]


# ---------------------------------------------------------------------------
# Data and preprocessing helpers


def n_rois_from_edges(p: int) -> int:
    n = int(round((1.0 + np.sqrt(1.0 + 8.0 * p)) / 2.0))
    if n * (n - 1) // 2 != p:
        raise ValueError(f"edge count {p} is not a complete ROI upper triangle")
    return n


def prepare_covariates(cov: np.ndarray, tr: np.ndarray, te: np.ndarray):
    """Training-only covariate standardisation with training-median FD impute."""
    cov_tr = cov[tr].copy()
    cov_te = cov[te].copy()
    med = np.nanmedian(cov_tr[:, 2])
    if not np.isfinite(med):
        med = 0.0
    for c in (cov_tr, cov_te):
        c[np.isnan(c[:, 2]), 2] = med
    mu_c = cov_tr.mean(0)
    sd_c = cov_tr.std(0)
    sd_c[sd_c < 1e-10] = 1.0
    Dtr = np.column_stack([np.ones(len(tr)), (cov_tr - mu_c) / sd_c])
    Dte = np.column_stack([np.ones(len(te)), (cov_te - mu_c) / sd_c])
    return Dtr, Dte


def confound_target(y: np.ndarray, Dtr: np.ndarray):
    """Residualise the training target on training covariates; return (by, yres)."""
    ytr = y.copy()
    by = np.linalg.lstsq(Dtr, ytr, rcond=None)[0]
    yres = ytr - Dtr @ by
    return by, yres


def residualized_std_features(Xz, Dtr, Dte, tr, te):
    """Exp 2/3 fixed pipeline: residualise edges, then standardise on training.

    Returns float32 standardised residualised train/test matrices plus the
    float64 Gram (train x train) and cross-Gram (test x train), exactly as in
    Experiment 3's fast fixed-model path.
    """
    pinv = np.linalg.pinv(Dtr).astype(np.float32)
    Dtr32 = Dtr.astype(np.float32)
    Dte32 = Dte.astype(np.float32)
    Xtr = np.asarray(Xz[tr], dtype=np.float32).copy()
    Xte = np.asarray(Xz[te], dtype=np.float32).copy()
    B = pinv @ Xtr
    Xtr -= Dtr32 @ B
    Xte -= Dte32 @ B
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr -= mu
    Xtr /= sd
    Xte -= mu
    Xte /= sd
    G = (Xtr @ Xtr.T).astype(np.float64)
    K = (Xte @ Xtr.T).astype(np.float64)
    return Xtr, Xte, G, K


def residualize_standardize_matrix(Ftr, Fte, Dtr, Dte):
    """Residualise a small feature matrix on covariates and standardise on train."""
    pinv = np.linalg.pinv(Dtr)
    B = pinv @ Ftr
    Rtr = Ftr - Dtr @ B
    Rte = Fte - Dte @ B
    mu = Rtr.mean(0)
    sd = Rtr.std(0)
    sd[sd < 1e-8] = 1.0
    return (Rtr - mu) / sd, (Rte - mu) / sd


def eig_scores(G: np.ndarray, K: np.ndarray):
    """Eigenfeatures of the train Gram matrix, as in Experiment 3."""
    G = 0.5 * (G + G.T)
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    w, U = w[order], U[:, order]
    smax = np.sqrt(max(w[0], 1.0))
    keep = w > (1e-7 * smax) ** 2
    w, U = w[keep], U[:, keep]
    s = np.sqrt(w)
    Ztr = U * s
    Zte = K @ (U / s)
    return Ztr, Zte, w, U


def top_pcs(Ztr: np.ndarray, Zte: np.ndarray, k: int):
    """Top-k eigenfeatures standardised to unit variance on the training set."""
    k = min(k, Ztr.shape[1])
    Ptr = np.asarray(Ztr[:, :k], dtype=np.float64)
    Pte = np.asarray(Zte[:, :k], dtype=np.float64)
    mu = Ptr.mean(0)
    sd = Ptr.std(0)
    sd[sd < 1e-10] = 1.0
    return (Ptr - mu) / sd, (Pte - mu) / sd


def inner_site_folds(train_idx: np.ndarray, sites: np.ndarray):
    """Inner 4-fold site-grouped CV splits within an outer-training set."""
    g = sites[train_idx]
    n_groups = len(set(g.tolist()))
    n_splits = min(N_INNER, n_groups)
    if n_splits < 2:
        raise ValueError("need at least 2 training sites for inner site-grouped CV")
    dummy = np.zeros(len(train_idx))
    return list(GroupKFold(n_splits=n_splits).split(dummy, dummy, groups=g))


# ---------------------------------------------------------------------------
# Model fitting on residualised targets


def fit_predict_ridge_scores(Ztr, Zte, yres, inner):
    alpha, _ = tune_alpha_fast(Ztr, yres, inner)
    m = Ridge(alpha=float(alpha)).fit(Ztr, yres)
    return m.predict(Zte), {"alpha": float(alpha)}


def fit_predict_ridge_features(Atr, Ate, yres, inner):
    G = (Atr @ Atr.T).astype(np.float64)
    K = (Ate @ Atr.T).astype(np.float64)
    Ztr, Zte, _, _ = eig_scores(G, K)
    return fit_predict_ridge_scores(Ztr, Zte, yres, inner)


def _krr_from_distances(d2_tr: np.ndarray, d2_te: np.ndarray, yres: np.ndarray, inner):
    n = len(yres)
    tri = np.triu_indices(n, 1)
    med = float(np.median(d2_tr[tri]))
    if not np.isfinite(med) or med <= 0:
        med = 1.0
    gamma_base = 1.0 / med
    d2_tr = np.maximum(d2_tr, 0.0)
    d2_te = np.maximum(d2_te, 0.0)
    best_mse = np.inf
    best = None
    for mult in RBF_GAMMA_MULTS:
        gamma = gamma_base * mult
        Ktr = np.exp(-gamma * d2_tr)
        np.fill_diagonal(Ktr, 1.0)
        Kte = np.exp(-gamma * d2_te)
        preds = np.zeros((n, len(RBF_ALPHAS)))
        for itr, ite in inner:
            A = Ktr[np.ix_(itr, itr)]
            b = yres[itr]
            bm = float(b.mean())
            w, U = np.linalg.eigh(A)
            w = np.maximum(w, 0.0)
            proj = U.T @ (b - bm)
            factors = proj[:, None] / (w[:, None] + RBF_ALPHAS[None, :])
            coef = U @ factors
            preds[ite] = Ktr[np.ix_(ite, itr)] @ coef + bm
        mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
        j = int(np.argmin(mses))
        if float(mses[j]) < best_mse:
            best_mse = float(mses[j])
            best = (mult, gamma, float(RBF_ALPHAS[j]), Ktr, Kte)
    mult, gamma, alpha, Ktr, Kte = best
    bm = float(yres.mean())
    w, U = np.linalg.eigh(Ktr)
    w = np.maximum(w, 0.0)
    coef = U @ ((U.T @ (yres - bm)) / (w + alpha))
    pred = Kte @ coef + bm
    return pred, {
        "gamma_mult": float(mult),
        "gamma": float(gamma),
        "alpha": float(alpha),
        "gamma_base": float(gamma_base),
        "median_d2": float(med),
    }


def fit_predict_krr_rbf_from_edges(G, K, Ate, yres, inner):
    """RBF kernel ridge on full edge features using the existing Grams."""
    dg_tr = np.diag(G)
    dg_te = np.einsum("ij,ij->i", Ate, Ate, dtype=np.float64)
    d2_tr = dg_tr[:, None] + dg_tr[None, :] - 2.0 * G
    d2_te = dg_te[:, None] + dg_tr[None, :] - 2.0 * K
    return _krr_from_distances(d2_tr, d2_te, yres, inner)


def fit_predict_krr_rbf_features(Atr, Ate, yres, inner):
    Atr64 = np.asarray(Atr, dtype=np.float64)
    Ate64 = np.asarray(Ate, dtype=np.float64)
    dg_tr = np.einsum("ij,ij->i", Atr64, Atr64)
    dg_te = np.einsum("ij,ij->i", Ate64, Ate64)
    d2_tr = dg_tr[:, None] + dg_tr[None, :] - 2.0 * (Atr64 @ Atr64.T)
    d2_te = dg_te[:, None] + dg_tr[None, :] - 2.0 * (Ate64 @ Atr64.T)
    return _krr_from_distances(d2_tr, d2_te, yres, inner)


def fit_predict_enet(Atr, Ate, yres, inner):
    """Elastic net on standardised features with inner site-grouped CV."""
    n = len(yres)
    ym_full = float(yres.mean())
    yc_full = yres - ym_full
    best_mse = np.inf
    best_l1 = None
    best_alpha = None
    # Outer-training alpha_max is computed once per l1_ratio from the outer
    # training data only. Atr columns are training-standardised (mean ~ 0).
    Xty = Atr.T @ yc_full if Atr.shape[1] <= 100000 else None
    for l1 in ENET_L1_RATIOS:
        if Xty is None:  # pragma: no cover
            Xty = Atr.T @ yc_full
        amax = float(np.max(np.abs(Xty)) / (n * l1))
        if not np.isfinite(amax) or amax <= 0:
            continue
        alphas = amax * np.logspace(0.0, np.log10(ENET_EPS), ENET_N_ALPHAS)
        preds = np.zeros((n, len(alphas)))
        for itr, ite in inner:
            Xc = np.array(Atr[itr], dtype=np.float32, copy=True)
            mu_in = Xc.mean(0)
            Xc -= mu_in
            b = yres[itr]
            ym_in = float(b.mean())
            yc = b - ym_in
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, coefs, _ = enet_path(
                    Xc,
                    yc,
                    l1_ratio=l1,
                    alphas=alphas,
                    max_iter=ENET_MAX_ITER,
                    tol=ENET_TOL,
                )
            Xv = np.array(Atr[ite], dtype=np.float32, copy=True)
            Xv -= mu_in
            preds[ite] = Xv @ coefs + ym_in
        mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
        j = int(np.argmin(mses))
        if float(mses[j]) < best_mse:
            best_mse = float(mses[j])
            best_l1 = float(l1)
            best_alpha = float(alphas[j])
    if best_l1 is None:
        return np.zeros(len(Ate)), {"l1_ratio": None, "alpha": None}
    Xc = np.array(Atr, dtype=np.float32, copy=True)
    mu = Xc.mean(0)
    Xc -= mu
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, coefs, _ = enet_path(
            Xc,
            yc_full,
            l1_ratio=best_l1,
            alphas=np.array([best_alpha]),
            max_iter=ENET_MAX_ITER,
            tol=ENET_TOL,
        )
    coef = coefs[:, 0]
    Xv = np.array(Ate, dtype=np.float32, copy=True)
    Xv -= mu
    pred = Xv @ coef + ym_full
    return pred, {"l1_ratio": best_l1, "alpha": best_alpha}


def fit_predict_gbm(Atr, Ate, yres, inner):
    Atr64 = np.asarray(Atr, dtype=np.float64)
    Ate64 = np.asarray(Ate, dtype=np.float64)
    best_mse = np.inf
    best_cfg = None
    for cfg in GBM_CONFIGS:
        preds = np.zeros(len(yres))
        for itr, ite in inner:
            m = HistGradientBoostingRegressor(
                **cfg, early_stopping=False, max_bins=255, random_state=0
            ).fit(Atr64[itr], yres[itr])
            preds[ite] = m.predict(Atr64[ite])
        mse = float(np.mean((preds - yres) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_cfg = cfg
    m = HistGradientBoostingRegressor(
        **best_cfg, early_stopping=False, max_bins=255, random_state=0
    ).fit(Atr64, yres)
    return m.predict(Ate64), {k: (float(v) if isinstance(v, float) else int(v)) for k, v in best_cfg.items()}


def fit_predict_mlp(Atr, Ate, yres, inner):
    Atr64 = np.asarray(Atr, dtype=np.float64)
    Ate64 = np.asarray(Ate, dtype=np.float64)
    best_mse = np.inf
    best_alpha = None
    for alpha in MLP_ALPHAS:
        preds = np.zeros(len(yres))
        for itr, ite in inner:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = MLPRegressor(
                    hidden_layer_sizes=MLP_HIDDEN,
                    activation="relu",
                    solver="adam",
                    alpha=float(alpha),
                    batch_size=64,
                    learning_rate_init=0.001,
                    max_iter=MLP_MAX_ITER,
                    tol=1e-4,
                    n_iter_no_change=20,
                    early_stopping=False,
                    random_state=0,
                ).fit(Atr64[itr], yres[itr])
            preds[ite] = m.predict(Atr64[ite])
        mse = float(np.mean((preds - yres) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MLPRegressor(
            hidden_layer_sizes=MLP_HIDDEN,
            activation="relu",
            solver="adam",
            alpha=best_alpha,
            batch_size=64,
            learning_rate_init=0.001,
            max_iter=MLP_MAX_ITER,
            tol=1e-4,
            n_iter_no_change=20,
            early_stopping=False,
            random_state=0,
        ).fit(Atr64, yres)
    return m.predict(Ate64), {"alpha": best_alpha, "hidden_layer_sizes": list(MLP_HIDDEN)}


# ---------------------------------------------------------------------------
# Compact interpretable graph features


def build_graph_precomp(Xz: np.ndarray, n_rois: int) -> dict:
    """Fixed per-person graph measures from subject-z-scored edges.

    Returns node strength (sum of subject-z edges per ROI), positive node
    strength (sum of positive subject-z edges), and global efficiency of the
    binary graph holding the top 10% strongest edges (unweighted shortest
    paths, mean of 1/d over all ordered ROI pairs, unreachable = 0).
    """
    from scipy.sparse.csgraph import shortest_path

    iu = np.triu_indices(n_rois, 1)
    p = len(iu[0])
    n = Xz.shape[0]
    rows = np.repeat(np.arange(p), 2)
    cols = np.empty(2 * p, dtype=np.int64)
    cols[0::2] = iu[0]
    cols[1::2] = iu[1]
    S = csr_matrix((np.ones(2 * p, dtype=np.float32), (rows, cols)), shape=(p, n_rois))

    strength = np.asarray((S.T @ Xz.T).T, dtype=np.float32)
    pos_strength = np.empty((n, n_rois), dtype=np.float32)
    chunk = 256
    for s in range(0, n, chunk):
        pos = np.maximum(Xz[s : s + chunk], 0.0)
        pos_strength[s : s + chunk] = (S.T @ pos.T).T

    efficiency = np.empty(n, dtype=np.float64)
    k = int(round(EFF_DENSITY * p))
    for i in range(n):
        idx = np.argpartition(Xz[i], -k)[-k:]
        r = iu[0][idx]
        c = iu[1][idx]
        A = csr_matrix((np.ones(k, dtype=np.float32), (r, c)), shape=(n_rois, n_rois))
        A = A + A.T
        D = shortest_path(A, directed=False, unweighted=True)
        np.fill_diagonal(D, np.inf)
        with np.errstate(divide="ignore"):
            inv = np.where(np.isfinite(D), 1.0 / D, 0.0)
        efficiency[i] = float(inv.sum() / (n_rois * (n_rois - 1)))
    return {
        "strength": strength,
        "pos_strength": pos_strength,
        "efficiency": efficiency,
        "n_rois": int(n_rois),
    }


def network_labels_from_mean(Xraw: np.ndarray, tr: np.ndarray, n_rois: int, iu) -> np.ndarray:
    """Data-driven functional networks: KMeans on training mean ROI profiles."""
    mean_e = Xraw[tr].mean(0, dtype=np.float64)
    M = np.zeros((n_rois, n_rois), dtype=np.float64)
    M[iu] = mean_e
    M = M + M.T
    km = KMeans(n_clusters=N_NETWORKS, n_init=10, random_state=0).fit(M)
    return km.labels_.astype(int)


def _pair_ids(labels: np.ndarray, iu, k: int):
    ci = labels[iu[0]]
    cj = labels[iu[1]]
    a = np.minimum(ci, cj)
    b = np.maximum(ci, cj)
    pair_id = a * k - a * (a - 1) // 2 + (b - a)
    return pair_id, ci, cj


def _aggregate_edges(Xz: np.ndarray, idx: np.ndarray, B: csr_matrix, chunk: int = 256) -> np.ndarray:
    out = np.empty((len(idx), B.shape[1]), dtype=np.float32)
    for s in range(0, len(idx), chunk):
        sub = np.asarray(Xz[idx[s : s + chunk]], dtype=np.float32)
        out[s : s + chunk] = (B.T @ sub.T).T
    return out


def compact_compact_features(
    Xraw: np.ndarray,
    Xz: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    Dtr: np.ndarray,
    Dte: np.ndarray,
    precomp: dict,
    n_rois: int,
    iu,
    Ztr_edge,
    Zte_edge,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build the compact interpretable feature matrices for one outer fold.

    Network labels are derived from outer-training raw connectivity only; the
    edge-PC basis comes from the outer-training residualised standardised
    edge matrix (Ztr_edge/Zte_edge columns). Everything is fitted on training
    subjects only.
    """
    k = N_NETWORKS
    npairs = k * (k + 1) // 2
    labels = network_labels_from_mean(Xraw, tr, n_rois, iu)
    pair_id, ci, cj = _pair_ids(labels, iu, k)
    p = len(iu[0])
    counts = np.bincount(pair_id, minlength=npairs).astype(np.float64)
    counts[counts == 0] = 1.0
    Bmean = csr_matrix(
        ((1.0 / counts[pair_id]).astype(np.float32), (np.arange(p), pair_id)),
        shape=(p, npairs),
    )
    # Within-network positive edge sums for modularity.
    same = ci == cj
    Bwithin = csr_matrix(
        (np.ones(int(same.sum()), dtype=np.float32), (np.where(same)[0], ci[same])),
        shape=(p, k),
    )
    OH = np.zeros((n_rois, k), dtype=np.float32)
    OH[np.arange(n_rois), labels] = 1.0
    pos_strength = precomp["pos_strength"]

    def graph_features(idx: np.ndarray) -> np.ndarray:
        block_means = _aggregate_edges(Xz, idx, Bmean)
        strength = precomp["strength"][idx]
        eff = precomp["efficiency"][idx][:, None].astype(np.float32)
        mod = np.empty(len(idx), dtype=np.float32)
        chunk = 256
        for s in range(0, len(idx), chunk):
            sub_idx = idx[s : s + chunk]
            pos = np.maximum(np.asarray(Xz[sub_idx], dtype=np.float32), 0.0)
            within = (Bwithin.T @ pos.T).T  # (chunk, k) unordered within-community weight
            Kc = pos_strength[sub_idx] @ OH
            tot = pos_strength[sub_idx].sum(1)
            tot_safe = np.where(tot > 1e-12, tot, 1.0)
            q = np.sum(
                2.0 * within / tot_safe[:, None] - (Kc / tot_safe[:, None]) ** 2,
                axis=1,
            )
            mod[s : s + len(sub_idx)] = q
        return np.column_stack(
            [block_means, strength, eff, mod[:, None]]
        ).astype(np.float64)

    Ftr = graph_features(tr)
    Fte = graph_features(te)
    Ftr_std, Fte_std = residualize_standardize_matrix(Ftr, Fte, Dtr, Dte)
    Ptr, Pte = top_pcs(Ztr_edge, Zte_edge, N_PCS_COMPACT)
    Atr = np.hstack([Ftr_std, Ptr]).astype(np.float32)
    Ate = np.hstack([Fte_std, Pte]).astype(np.float32)
    info = {
        "n_networks": k,
        "n_block_means": npairs,
        "n_node_strength": n_rois,
        "n_global_efficiency": 1,
        "n_modularity": 1,
        "n_edge_pcs": int(Ptr.shape[1]),
        "n_features": int(Atr.shape[1]),
        "network_sizes": [int((labels == c).sum()) for c in range(k)],
        "block_counts_min": int(counts.min()),
        "block_counts_max": int(counts.max()),
    }
    return Atr, Ate, info


# ---------------------------------------------------------------------------
# Metrics and summaries


def metrics_from_oof(oof: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> dict:
    r = pearson(oof, y)
    r2 = float(1.0 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
    mae = float(np.mean(np.abs(y - oof)))
    hi_formula = 50.0 + np.degrees(np.arcsin(np.clip(r, -1.0, 1.0))) / np.pi
    hi_emp = 100.0 * float(np.mean((oof > thresholds) == (y > thresholds)))
    return {
        "r": round(float(r), 6),
        "r2": round(r2, 6),
        "mae": round(mae, 6),
        "hi_lo_formula": round(float(hi_formula), 4),
        "hi_lo_empirical": round(float(hi_emp), 4),
        "within_10": round(100.0 * float(np.mean(np.abs(y - oof) <= 10.0)), 4),
        "within_15": round(100.0 * float(np.mean(np.abs(y - oof) <= 15.0)), 4),
        "pred_sd": round(float(oof.std()), 4),
    }


def bootstrap_cis(pred, y, sites, rng, n_boot: int = 2000):
    n = len(y)
    rs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        rs[b] = pearson(pred[idx], y[idx])
    ci_subject = [round(float(np.percentile(rs, 2.5)), 6), round(float(np.percentile(rs, 97.5)), 6)]
    uniq = sorted(set(sites.tolist()))
    rs2 = np.empty(n_boot)
    site_idx = [np.where(sites == s)[0] for s in uniq]
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([site_idx[p] for p in pick])
        rs2[b] = pearson(pred[idx], y[idx])
    ci_site = [round(float(np.percentile(rs2, 2.5)), 6), round(float(np.percentile(rs2, 97.5)), 6)]
    return ci_subject, ci_site


def stat_block(vals) -> dict:
    v = np.asarray(vals, dtype=float)
    return {
        "median": round(float(np.median(v)), 6),
        "q25": round(float(np.percentile(v, 25)), 6),
        "q75": round(float(np.percentile(v, 75)), 6),
        "min": round(float(v.min()), 6),
        "max": round(float(v.max()), 6),
        "mean": round(float(v.mean()), 6),
    }


def summarize_reps(reps: list[dict], n: int, n_sites: int, n_edges: int, n_features: int) -> dict:
    rvals = np.asarray([m["r"] for m in reps], dtype=float)
    return {
        "n": n,
        "n_sites": n_sites,
        "n_edges": n_edges,
        "n_features": n_features,
        "n_reps": len(reps),
        "r": stat_block([m["r"] for m in reps]),
        "r2": stat_block([m["r2"] for m in reps]),
        "mae": stat_block([m["mae"] for m in reps]),
        "hi_lo_formula": stat_block([m["hi_lo_formula"] for m in reps]),
        "hi_lo_empirical": stat_block([m["hi_lo_empirical"] for m in reps]),
        "within_10": stat_block([m["within_10"] for m in reps]),
        "within_15": stat_block([m["within_15"] for m in reps]),
        "n_splits_r_gt_020": int((rvals > 0.20).sum()),
        "n_splits_r_gt_000": int((rvals > 0.0).sum()),
        "n_splits_r_ge_050": int((rvals >= 0.50).sum()),
    }
