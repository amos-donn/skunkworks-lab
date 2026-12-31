"""Skunkworks Lab - Experiment 2: pre-registered replication.

Pre-registered primary model (one model, no variant search):
  1. Subject-level edge z-scoring: for each person, subtract the mean over
     edges and divide by the SD over edges.
  2. Inside each outer-training split, residualise both the z-scored edges and
     FIQ on the covariates (age, sex, mean FD, autism diagnosis) with an
     intercept, fit ridge on the residualised edges and residualised FIQ, then
     add the linear covariate part back to the prediction.
  3. Ridge alpha is chosen by inner 4-fold site-grouped CV inside the outer
     training set, using mean squared error.
  4. Feature scaling (mean/SD per edge) and the confound model are fitted on
     the outer-training subjects only. Test sites never enter any fit.

Primary test: 20 random site-grouped 6-fold partitions of the 19 ABIDE I sites,
on both CC200 and CC400. Median out-of-site r > 0.20 on both parcellations is
the success bar. Then run the same recipe on the open ABIDE II cohort (HCP2016
379-ROI atlas) to check whether it holds on new people and scanners.

Usage:
  python experiments/exp2_replication.py \
      --data /tmp/abide_exp/cc200_abide962.npz --name cc200 --out results.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
SEED = 20261231
N_REPS = 20
N_FOLDS = 6
N_INNER = 4
CHUNK = 4000


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def make_site_folds(sites: np.ndarray, seed: int, n_folds: int = N_FOLDS) -> list[np.ndarray]:
    """Random site-grouped partitions, balanced by subject count."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(sites.tolist())))
    counts = {s: int((sites == s).sum()) for s in uniq}
    fold_sites: list[list[str]] = [[] for _ in range(n_folds)]
    fold_sizes = np.zeros(n_folds, dtype=int)
    for s in rng.permutation(uniq):
        j = int(np.argmin(fold_sizes))
        fold_sites[j].append(str(s))
        fold_sizes[j] += counts[s]
    folds = []
    for ss in fold_sites:
        folds.append(np.where(np.isin(sites, ss))[0])
    return folds


def subject_z(X: np.ndarray) -> np.ndarray:
    rm = X.mean(1, keepdims=True)
    rs = X.std(1, keepdims=True)
    rs[rs < 1e-10] = 1.0
    X -= rm
    X /= rs
    return X


def residualized_features(Xz, Dtr, Dte, tr, te):
    """Return Gram of standardized residualised train features and train-test cross-Gram."""
    ntr, nte = len(tr), len(te)
    p = Xz.shape[1]
    G = np.zeros((ntr, ntr), dtype=np.float64)
    K = np.zeros((nte, ntr), dtype=np.float64)
    pinv = np.linalg.pinv(Dtr)
    for a in range(0, p, CHUNK):
        b = min(a + CHUNK, p)
        Xtr = Xz[tr, a:b].astype(np.float64)
        Xte = Xz[te, a:b].astype(np.float64)
        B = pinv @ Xtr
        Rtr = Xtr - Dtr @ B
        Rte = Xte - Dte @ B
        mu = Rtr.mean(0)
        sd = Rtr.std(0)
        sd[sd < 1e-10] = 1.0
        A = (Rtr - mu) / sd
        Bte = (Rte - mu) / sd
        G += A @ A.T
        K += Bte @ A.T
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

    G, K = residualized_features(Xz, Dtr, Dte, tr, te)
    G = 0.5 * (G + G.T)
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    w = w[order]
    U = U[:, order]
    smax = np.sqrt(max(w[0], 1.0))
    keep = w > (1e-7 * smax) ** 2
    w = w[keep]
    U = U[:, keep]
    s = np.sqrt(w)
    Ztr = U * s
    Zte = K @ (U / s)

    inner = list(GroupKFold(n_splits=N_INNER).split(Ztr, yres, groups=sites[tr]))
    best_a, best_s, = None, np.inf
    for a in ALPHAS:
        oof = np.zeros(len(yres))
        for itr, ite in inner:
            m = Ridge(alpha=float(a)).fit(Ztr[itr], yres[itr])
            oof[ite] = m.predict(Ztr[ite])
        sc = float(np.mean((oof - yres) ** 2))
        if sc < best_s:
            best_s, best_a = sc, float(a)
    m = Ridge(alpha=best_a).fit(Ztr, yres)
    pred = m.predict(Zte) + Dte @ by
    return pred, best_a


def summarize(rep_metrics: list[dict], n: int, n_sites: int, n_edges: int) -> dict:
    def stat(key):
        vals = np.array([m[key] for m in rep_metrics], dtype=float)
        return {
            "median": round(float(np.median(vals)), 6),
            "mean": round(float(vals.mean()), 6),
            "sd": round(float(vals.std(ddof=1)), 6),
            "q25": round(float(np.percentile(vals, 25)), 6),
            "q75": round(float(np.percentile(vals, 75)), 6),
            "min": round(float(vals.min()), 6),
            "max": round(float(vals.max()), 6),
        }
    r_vals = np.array([m["r"] for m in rep_metrics])
    return {
        "n": n,
        "n_sites": n_sites,
        "n_edges": n_edges,
        "n_reps": len(rep_metrics),
        "r": stat("r"),
        "r2": stat("r2"),
        "mae": stat("mae"),
        "hi_lo_formula": stat("hi_lo_formula"),
        "hi_lo_empirical": stat("hi_lo_empirical"),
        "within_10": stat("within_10"),
        "within_15": stat("within_15"),
        "n_splits_r_gt_020": int((r_vals > 0.20).sum()),
        "n_splits_r_gt_000": int((r_vals > 0.0).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/abide_exp/cc200_abide962.npz")
    ap.add_argument("--name", default="cc200")
    ap.add_argument("--out", default="experiments/results/exp2_cc200.json")
    ap.add_argument("--reps", type=int, default=N_REPS)
    args = ap.parse_args()
    t0 = time.time()
    d = np.load(args.data, allow_pickle=True)
    Xz = d["X"].astype(np.float32, copy=True)
    y = d["y"].astype(np.float64)
    sites = d["sites"].astype(str)
    cov = d["cov"].astype(np.float64)
    ids = d["ids"].astype(str)
    n = len(y)
    Xz = subject_z(Xz)
    p = Xz.shape[1]
    print(f"data {args.name}: n={n}, sites={len(set(sites))}, edges={p}", flush=True)

    rep_metrics = []
    rep_details = []
    for rep in range(args.reps):
        tr0 = time.time()
        folds = make_site_folds(sites, SEED + 1000 * rep)
        oof = np.full(n, np.nan)
        thresholds = np.zeros(n)  # training-fold median FIQ for each test person
        alphas = []
        fold_r = []
        for k, te in enumerate(folds):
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
        hi_lo_formula = 50.0 + np.degrees(np.arcsin(np.clip(r, -1.0, 1.0))) / np.pi
        pred_hi = oof > thresholds
        true_hi = y > thresholds
        hi_lo_empirical = 100.0 * float(np.mean(pred_hi == true_hi))
        within_10 = 100.0 * float(np.mean(np.abs(y - oof) <= 10.0))
        within_15 = 100.0 * float(np.mean(np.abs(y - oof) <= 15.0))
        m = {
            "rep": rep,
            "r": round(r, 6),
            "r2": round(r2, 6),
            "mae": round(mae, 6),
            "hi_lo_formula": round(float(hi_lo_formula), 4),
            "hi_lo_empirical": round(hi_lo_empirical, 4),
            "within_10": round(within_10, 4),
            "within_15": round(within_15, 4),
            "pred_sd": round(float(oof.std()), 4),
            "fold_r": fold_r,
            "alphas": alphas,
        }
        rep_metrics.append(m)
        # Store per-person OOF for the median replicate later if needed.
        rep_details.append({"rep": rep, "oof": oof, "thresholds": thresholds})
        print(
            f"rep {rep+1:02d}/{args.reps}: r={r:.4f} r2={r2:.4f} mae={mae:.2f} "
            f"hi/lo={hi_lo_formula:.1f}% +/-10={within_10:.1f}% "
            f"folds={[round(v,3) for v in fold_r]} ({time.time()-tr0:.1f}s)",
            flush=True,
        )

    summary = summarize(rep_metrics, n, int(len(set(sites))), int(p))
    out = {
        "meta": {
            "experiment": "Exp 2 - pre-registered replication",
            "dataset": args.name,
            "model": "subject edge z-score -> confound residualise (X and FIQ) -> ridge -> add back covariates",
            "alpha_tuning": "inner 4-fold site-grouped CV, MSE, alphas 0.01..100000",
            "outer_cv": f"{args.reps} random site-grouped {N_FOLDS}-fold partitions",
            "seed": SEED,
            "runtime_s": round(time.time() - t0, 1),
        },
        "summary": summary,
        "replicates": rep_metrics,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    # Save median-replicate OOF predictions for error checks.
    med_rep = int(np.argsort([m["r"] for m in rep_metrics])[len(rep_metrics) // 2])
    rd = rep_details[med_rep]
    np.savez_compressed(
        args.out.replace(".json", "_median_oof.npz"),
        oof=rd["oof"],
        thresholds=rd["thresholds"],
        y=y,
        sites=sites,
        ids=ids,
    )
    print(
        f"SUMMARY {args.name}: median r={summary['r']['median']:.4f} "
        f"[{summary['r']['q25']:.4f}, {summary['r']['q75']:.4f}], "
        f"range {summary['r']['min']:.4f}..{summary['r']['max']:.4f}, "
        f"splits >0.20: {summary['n_splits_r_gt_020']}/{args.reps}, "
        f"hi/lo median={summary['hi_lo_formula']['median']:.2f}%, "
        f"+/-10 median={summary['within_10']['median']:.2f}%, "
        f"runtime={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
