"""Skunkworks Lab - Experiment 4: target harmonisation in the fixed model.

Fixed Experiment 2 model, with only the FIQ target changed:
  raw      : raw FIQ (reference).
  type_z   : FIQ standardised inside FIQ test-type family using outer-training
             subjects only; test predictions mapped back with training family
             mean/SD (global training mean/SD for families absent from training).
  site_z   : FIQ standardised inside scanning site using outer-training subjects
             only (sites with fewer than 5 training subjects use global training
             stats); held-out sites have no site stats, so test predictions map
             back with global training mean/SD.

All feature kernels are computed once per outer fold and shared by the target
modes. Feature standardisation, confound models, target statistics, ridge alpha
tuning (inner site-grouped CV) and covariate add-back use training data only.
Outer splits are the first N site-grouped 6-fold designs from Experiment 2.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from exp2_replication import N_FOLDS, N_INNER, SEED, make_site_folds, subject_z
from exp3_model import residualized_features_fast, tune_alpha_fast
from exp4_common import (
    load_types,
    metrics_from_oof,
    pearson,
    summarize_reps,
    target_for_fold,
    type_metadata,
)


def prepare_covariates(cov: np.ndarray, tr: np.ndarray, te: np.ndarray):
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


def fold_kernels(Xz: np.ndarray, cov: np.ndarray, tr: np.ndarray, te: np.ndarray):
    """Return Dtr, Dte, Ztr, Zte for one outer fold (same as Exp 2/3)."""
    Dtr, Dte = prepare_covariates(cov, tr, te)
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
    return Dtr, Dte, Ztr, Zte


def inner_folds(Ztr: np.ndarray, y_dummy: np.ndarray, groups: np.ndarray):
    n_groups = len(set(groups.tolist()))
    n_splits = min(N_INNER, n_groups)
    if n_splits < 2:
        raise ValueError("need at least 2 training sites for inner site-grouped CV")
    return list(GroupKFold(n_splits=n_splits).split(Ztr, y_dummy, groups=groups))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="npz with y, sites, cov, ids (and X unless --features)")
    ap.add_argument("--features", default=None, help="optional .npy or .npz feature matrix overriding base X")
    ap.add_argument("--cohort", required=True, choices=["abide1", "abide2"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--modes", default="raw,type_z,site_z")
    args = ap.parse_args()
    t0 = time.time()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    b = np.load(args.base, allow_pickle=True)
    y = b["y"].astype(np.float64)
    sites = b["sites"].astype(str)
    cov = b["cov"].astype(np.float64)
    ids = b["ids"].astype(str)
    n = len(y)
    if args.features is None:
        X = b["X"]
    elif args.features.endswith(".npz"):
        X = np.load(args.features, allow_pickle=True)["X"]
    else:
        X = np.load(args.features, mmap_mode="r")
    Xz = np.asarray(X, dtype=np.float32).copy()
    if Xz.shape[0] != n:
        raise SystemExit(f"row mismatch: features {Xz.shape[0]} vs base {n}")
    p = int(Xz.shape[1])
    Xz = subject_z(Xz)

    raw_types, families = load_types(args.cohort, ids)
    tmeta = type_metadata(ids, raw_types, families)
    print(f"data {args.name}: n={n}, sites={len(set(sites))}, edges={p}, modes={modes}", flush=True)
    print("family counts:", tmeta["family_counts"], flush=True)

    reps_by_mode = {m: [] for m in modes}
    for rep in range(args.reps):
        tr0 = time.time()
        folds = make_site_folds(sites, SEED + 1000 * rep)
        oof = {m: np.full(n, np.nan) for m in modes}
        pred_harm = {m: np.full(n, np.nan) for m in modes}
        target_harm = {m: np.full(n, np.nan) for m in modes}
        thresholds = np.zeros(n)
        alphas = {m: [] for m in modes}
        fold_r = {m: [] for m in modes}
        fallback_counts = {m: [] for m in modes}
        for te in folds:
            mask = np.zeros(n, dtype=bool)
            mask[te] = True
            tr = np.where(~mask)[0]
            Dtr, Dte, Ztr, Zte = fold_kernels(Xz, cov, tr, te)
            inner = inner_folds(Ztr, y[tr], sites[tr])
            thresholds[te] = float(np.median(y[tr]))
            for mode in modes:
                y_fit, mu_te, sd_te, info = target_for_fold(
                    mode, y, tr, te, sites, families
                )
                by = np.linalg.lstsq(Dtr, y_fit, rcond=None)[0]
                yres = y_fit - Dtr @ by
                best_a, _ = tune_alpha_fast(Ztr, yres, inner)
                model = Ridge(alpha=best_a).fit(Ztr, yres)
                pred_t = model.predict(Zte) + Dte @ by
                pred_raw = mu_te + sd_te * pred_t
                oof[mode][te] = pred_raw
                pred_harm[mode][te] = pred_t
                target_harm[mode][te] = (y[te] - mu_te) / sd_te
                alphas[mode].append(best_a)
                fold_r[mode].append(round(pearson(pred_raw, y[te]), 6))
                fallback_counts[mode].append(
                    info.get("family_fallback_train", 0)
                    + info.get("family_fallback_test", 0)
                    + info.get("site_fallback_train", 0)
                )
        for mode in modes:
            met = metrics_from_oof(oof[mode], y, thresholds)
            # Predictions and targets in the per-fold harmonised target scale
            # ((y - mu_test)/sd_test, where mu/sd come from training data only).
            # For type_z this removes between-test-type mean/SD differences; for
            # raw and site_z the transform is a single affine map, so r is unchanged.
            r_harm = pearson(pred_harm[mode], target_harm[mode])
            hi_f_harm = 50.0 + np.degrees(np.arcsin(np.clip(r_harm, -1.0, 1.0))) / np.pi
            met.update(
                {
                    "rep": rep,
                    "r_harmonized": round(float(r_harm), 6),
                    "hi_lo_formula_harmonized": round(float(hi_f_harm), 4),
                    "fold_r": fold_r[mode],
                    "alphas": alphas[mode],
                    "fallback_events": fallback_counts[mode],
                }
            )
            reps_by_mode[mode].append(met)
        summary_parts = " | ".join(
            f"{m}: r={reps_by_mode[m][-1]['r']:.4f} hi={reps_by_mode[m][-1]['hi_lo_formula']:.1f}%"
            for m in modes
        )
        print(f"rep {rep+1:02d}/{args.reps} {summary_parts} ({time.time()-tr0:.1f}s)", flush=True)

    results = {}
    for mode in modes:
        s = summarize_reps(reps_by_mode[mode], n, len(set(sites)), p)
        results[mode] = {"summary": s, "replicates": reps_by_mode[mode]}
        print(
            f"SUMMARY {args.name} {mode}: median r={s['r']['median']:.4f} "
            f"[{s['r']['q25']:.4f},{s['r']['q75']:.4f}] "
            f"hi/lo={s['hi_lo_formula']['median']:.2f}% "
            f"emp={s['hi_lo_empirical']['median']:.2f}% "
            f"harm_r={s['r_harmonized']['median']:.4f} "
            f"splits>=0.50={s['n_splits_r_ge_050']}/{args.reps}",
            flush=True,
        )

    out = {
        "meta": {
            "experiment": "Exp 4 - target harmonisation",
            "name": args.name,
            "cohort": args.cohort,
            "model": "Exp 2 fixed model; target transform only",
            "outer_cv": f"{args.reps} site-grouped {N_FOLDS}-fold designs (first Exp 2 splits)",
            "seed": SEED,
            "n": n,
            "n_sites": int(len(set(sites))),
            "n_edges": p,
            "modes": modes,
            "target_definitions": {
                "raw": "raw FIQ",
                "type_z": "FIQ z-scored inside FIQ test-type family using outer-training stats only; test mapped back with training family stats or global training stats",
                "site_z": "FIQ z-scored inside scanning site using outer-training stats only (min 5 training subjects per site, otherwise global); held-out sites mapped back with global training stats",
            },
            "runtime_s": round(time.time() - t0, 1),
        },
        "test_types": tmeta,
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
