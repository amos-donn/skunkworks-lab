"""Skunkworks Lab - Experiment 3: fixed-model evaluation for denoising variants.

Uses the pre-registered Experiment 2 model unchanged:
  subject edge z-score -> confound residualisation of edges and FIQ with
  covariate add-back -> ridge, alpha tuned by inner 4-fold site-grouped CV
  (MSE) inside each outer-training set; N random site-grouped 6-fold splits
  (default 20; Experiment 3 used the first 5 designs).

The only change is a faster mathematically equivalent inner-CV solver: one SVD
per inner fold gives Ridge predictions for all 8 alphas at once. The model,
splits, scaling, confound model and alpha grid are identical to Experiment 2.

Usage:
  python experiments/exp3_model.py --data X.npy --base /tmp/abide_exp/cc200_abide962.npz \
      --name cc200_partial --out experiments/results/exp3_cc200_partial.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from exp2_replication import (
    ALPHAS,
    N_FOLDS,
    N_INNER,
    SEED,
    make_site_folds,
    pearson,
    subject_z,
)



def tune_alpha_fast(Ztr: np.ndarray, yres: np.ndarray, inner):
    """Exact Ridge inner-OOF for all alphas using one SVD per inner fold."""
    preds = np.zeros((len(yres), len(ALPHAS)))
    for itr, ite in inner:
        A = Ztr[itr]
        b = yres[itr]
        mu = A.mean(0)
        ym = float(b.mean())
        U, S, Vt = np.linalg.svd(A - mu, full_matrices=False)
        proj = U.T @ (b - ym)
        factors = (S[:, None] / (S[:, None] ** 2 + ALPHAS[None, :])) * proj[:, None]
        coef = Vt.T @ factors
        preds[ite, :] = ym + (Ztr[ite] - mu) @ coef
    mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
    j = int(np.argmin(mses))
    return float(ALPHAS[j]), preds[:, j]


def residualized_features_fast(Xz, Dtr, Dte, tr, te):
    """Same Gram/cross-Gram as exp2.residualized_features, in float32.

    Residualisation, per-edge scaling and kernels are the same; only the
    numeric precision of the matrix products is float32, with one full-matrix
    pass instead of feature chunks.
    """
    ntr, nte = len(tr), len(te)
    pinv = np.linalg.pinv(Dtr).astype(np.float32)
    Dtr32 = Dtr.astype(np.float32)
    Dte32 = Dte.astype(np.float32)
    Xtr = np.asarray(Xz[tr], dtype=np.float32)
    Xte = np.asarray(Xz[te], dtype=np.float32)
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
    return G, K


def fit_predict_fold(Xz, y, cov, sites, tr, te):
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

    ytr = y[tr]
    by = np.linalg.lstsq(Dtr, ytr, rcond=None)[0]
    yres = ytr - Dtr @ by

    G, K = residualized_features_fast(Xz, Dtr, Dte, tr, te)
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

    inner = list(GroupKFold(n_splits=N_INNER).split(Ztr, yres, groups=sites[tr]))
    best_a, _ = tune_alpha_fast(Ztr, yres, inner)
    m = Ridge(alpha=best_a).fit(Ztr, yres)
    return m.predict(Zte) + Dte @ by, best_a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="npy feature matrix or npz with X")
    ap.add_argument("--base", required=True, help="npz with y, sites, cov, ids")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    if args.data.endswith(".npz"):
        d = np.load(args.data, allow_pickle=True)
        Xz = d["X"].astype(np.float32, copy=True)
    else:
        Xz = np.load(args.data, mmap_mode="r").astype(np.float32)
    b = np.load(args.base, allow_pickle=True)
    y = b["y"].astype(np.float64)
    sites = b["sites"].astype(str)
    cov = b["cov"].astype(np.float64)
    ids = b["ids"].astype(str)
    n = len(y)
    if Xz.shape[0] != n:
        raise SystemExit(f"row mismatch: X {Xz.shape[0]} vs base {n}")
    Xz = subject_z(Xz)
    p = Xz.shape[1]
    print(f"data {args.name}: n={n}, sites={len(set(sites))}, edges={p}", flush=True)

    reps = []
    for rep in range(args.reps):
        tr0 = time.time()
        folds = make_site_folds(sites, SEED + 1000 * rep)
        oof = np.full(n, np.nan)
        thresholds = np.zeros(n)
        alphas = []
        fold_r = []
        for te in folds:
            mask = np.zeros(n, dtype=bool)
            mask[te] = True
            tr = np.where(~mask)[0]
            pred, alpha = fit_predict_fold(Xz, y, cov, sites, tr, te)
            oof[te] = pred
            thresholds[te] = float(np.median(y[tr]))
            alphas.append(alpha)
            fold_r.append(round(pearson(pred, y[te]), 6))
        r = pearson(oof, y)
        r2 = float(1.0 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
        mae = float(np.mean(np.abs(y - oof)))
        hi_formula = 50.0 + np.degrees(np.arcsin(np.clip(r, -1.0, 1.0))) / np.pi
        hi_emp = 100.0 * float(np.mean((oof > thresholds) == (y > thresholds)))
        m = {
            "rep": rep,
            "r": round(r, 6),
            "r2": round(r2, 6),
            "mae": round(mae, 6),
            "hi_lo_formula": round(float(hi_formula), 4),
            "hi_lo_empirical": round(float(hi_emp), 4),
            "within_10": round(100.0 * float(np.mean(np.abs(y - oof) <= 10.0)), 4),
            "within_15": round(100.0 * float(np.mean(np.abs(y - oof) <= 15.0)), 4),
            "pred_sd": round(float(oof.std()), 4),
            "fold_r": fold_r,
            "alphas": alphas,
        }
        reps.append(m)
        print(
            f"rep {rep+1:02d}/{args.reps}: r={r:.4f} r2={r2:.4f} mae={mae:.2f} "
            f"hi/lo={hi_formula:.1f}% folds={[round(v,3) for v in fold_r]} ({time.time()-tr0:.1f}s)",
            flush=True,
        )

    def stat(key):
        v = np.array([m[key] for m in reps], dtype=float)
        return {
            "median": round(float(np.median(v)), 6),
            "q25": round(float(np.percentile(v, 25)), 6),
            "q75": round(float(np.percentile(v, 75)), 6),
            "min": round(float(v.min()), 6),
            "max": round(float(v.max()), 6),
            "mean": round(float(v.mean()), 6),
        }

    rvals = np.array([m["r"] for m in reps])
    summary = {
        "n": n,
        "n_sites": int(len(set(sites))),
        "n_edges": int(p),
        "n_reps": args.reps,
        "r": stat("r"),
        "r2": stat("r2"),
        "mae": stat("mae"),
        "hi_lo_formula": stat("hi_lo_formula"),
        "hi_lo_empirical": stat("hi_lo_empirical"),
        "within_10": stat("within_10"),
        "within_15": stat("within_15"),
        "n_splits_r_gt_020": int((rvals > 0.20).sum()),
        "n_splits_r_gt_000": int((rvals > 0.0).sum()),
    }
    out = {
        "meta": {
            "experiment": "Exp 3 - denoising ceiling and reliability",
            "name": args.name,
            "model": "Exp 2 pre-registered fixed model",
            "outer_cv": f"{args.reps} random site-grouped {N_FOLDS}-fold partitions",
            "seed": SEED,
            "runtime_s": round(time.time() - t0, 1),
        },
        "summary": summary,
        "replicates": reps,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"SUMMARY {args.name}: median r={summary['r']['median']:.4f} "
        f"[{summary['r']['q25']:.4f},{summary['r']['q75']:.4f}] "
        f"range {summary['r']['min']:.4f}..{summary['r']['max']:.4f} "
        f"hi/lo formula={summary['hi_lo_formula']['median']:.2f}% "
        f"empirical={summary['hi_lo_empirical']['median']:.2f}% "
        f"splits>0.20={summary['n_splits_r_gt_020']}/{args.reps} "
        f"runtime={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
