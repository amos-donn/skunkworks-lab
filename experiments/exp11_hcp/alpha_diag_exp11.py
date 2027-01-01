"""Experiment 11 regularisation diagnostic: fixed-alpha curves on the same grid.

For four all-7-task models (Glasser-360, Glasser matched to 200 parcels,
Schaefer-200, Schaefer-1000 best), evaluate outer OOF predictions for every
fixed alpha on the shared grid 0.01..100000 using the same 20 family-grouped
10-fold splits (seeds SEED + 1000*rep). This directly tests whether the
Schaefer-200/1000 vs Glasser gap comes from alpha tuning or the grid.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from exp11_common import ALPHAS, EXP10_DIR, EXP11_DIR, FAMILY_SOURCE, RES, SEED, TASKS, load_task_base
from exp8_common import make_subject_folds, metrics_from_oof, summarize_reps
from exp9_common import family_batch_summary, load_family_batches, make_family_folds
from run_model_exp8 import residualized_gram, zscore_inplace


def prep_model(name: str):
    rows, subjects_all, y_all, age_all, sex_all, ok, motion = load_task_base()
    idx = np.where(np.all(ok, axis=1))[0]
    subjects = subjects_all[idx]
    y = y_all[idx]
    cov = np.column_stack([age_all[idx], sex_all[idx]] + [motion[idx, TASKS.index(t)] for t in TASKS])
    blocks = []
    if name in ("glasser360", "glasser_matched200"):
        X = np.load(os.path.join(EXP10_DIR, "X_tasks_glasser.npy"))
        if name == "glasser_matched200":
            rng = np.random.default_rng(SEED)
            parcels = np.sort(rng.choice(360, size=200, replace=False))
            for ti in range(len(TASKS)):
                b = np.array(X[idx, ti, :][:, parcels], dtype=np.float32)
                zscore_inplace(b)
                blocks.append(b)
        else:
            for ti in range(len(TASKS)):
                b = np.array(X[idx, ti, :], dtype=np.float32)
                zscore_inplace(b)
                blocks.append(b)
    elif name == "schaefer200":
        X = np.load(os.path.join(EXP11_DIR, "X_tasks_schaefer200.npy"))
        for ti in range(len(TASKS)):
            b = np.array(X[idx, ti, :], dtype=np.float32)
            zscore_inplace(b)
            blocks.append(b)
    elif name == "schaefer1000":
        X = np.load(os.path.join(EXP11_DIR, "X_tasks_schaefer1000.npy"))
        for ti in range(len(TASKS)):
            b = np.array(X[idx, ti, :], dtype=np.float32)
            zscore_inplace(b)
            blocks.append(b)
    else:
        raise ValueError(name)
    Xz = np.concatenate(blocks, axis=1)
    return subjects, y, cov, Xz


def main() -> None:
    t0 = time.time()
    batch_map = load_family_batches()
    names = ["glasser360", "glasser_matched200", "schaefer200", "schaefer1000"]
    out = {
        "meta": {
            "experiment": "Exp 11 fixed-alpha regularisation diagnostic",
            "alphas": [float(a) for a in ALPHAS],
            "outer_cv": "family_batch_grouped_10fold",
            "outer_cv_description": "20 random family-batch-grouped 10-fold partitions, same seeds as headline models",
            "n": 960,
            "alpha_selection": "fixed alpha in {0.01,0.1,1,10,100,1000,10000,100000}, no inner tuning",
            "note": "All four models use the identical alpha grid and identical outer fold seeds. Fixed-alpha OOF predictions test whether regularisation explains the atlas gap.",
            "family_grouping_source": FAMILY_SOURCE,
        },
        "models": {},
    }
    for name in names:
        subjects, y, cov, Xz = prep_model(name)
        n = len(y)
        splits = [make_family_folds(subjects, batch_map, SEED + 1000 * rep, 10) for rep in range(20)]
        oof_r = {k: [] for k in range(len(ALPHAS))}
        rep_metrics = {k: [] for k in range(len(ALPHAS))}
        for rep in range(20):
            oof = np.full((len(ALPHAS), n), np.nan)
            thresholds = np.zeros(n)
            for te in splits[rep]:
                mask = np.zeros(n, dtype=bool)
                mask[te] = True
                tr = np.where(~mask)[0]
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
                G, K = residualized_gram(Xz, Dtr, Dte, tr, te)
                G = 0.5 * (G + G.T)
                lam, V = np.linalg.eigh(G)
                lam = np.maximum(lam, 0.0)
                proj = V.T @ yres
                for ai, alpha in enumerate(ALPHAS):
                    coef = V @ (proj / (lam + float(alpha)))
                    oof[ai, te] = K @ coef + Dte @ by
                thresholds[te] = float(np.median(y[tr]))
            for ai in range(len(ALPHAS)):
                mm = metrics_from_oof(oof[ai], y, thresholds)
                mm["rep"] = rep
                rep_metrics[ai].append(mm)
        fixed = []
        for ai, alpha in enumerate(ALPHAS):
            summary = summarize_reps(rep_metrics[ai], n, Xz.shape[1], 20)
            rvals = np.array([m["r"] for m in rep_metrics[ai]])
            summary["r"]["ci95_low"] = round(float(np.percentile(rvals, 2.5)), 6)
            summary["r"]["ci95_high"] = round(float(np.percentile(rvals, 97.5)), 6)
            fixed.append({
                "alpha": float(alpha),
                "r_median": summary["r"]["median"],
                "r_ci95": [summary["r"]["ci95_low"], summary["r"]["ci95_high"]],
                "r2_median": summary["r2"]["median"],
                "mae_median": summary["mae"]["median"],
                "r_reps": [m["r"] for m in rep_metrics[ai]],
            })
        best = max(fixed, key=lambda x: x["r_median"])
        out["models"][name] = {
            "n": n,
            "n_features": int(Xz.shape[1]),
            "fixed_alpha": fixed,
            "best_fixed_alpha": best["alpha"],
            "best_fixed_r_median": best["r_median"],
        }
        print(f"alpha diag {name}: best fixed alpha={best['alpha']} r={best['r_median']:.4f} "
              f"curve={[(f['alpha'], round(f['r_median'],4)) for f in fixed]}", flush=True)
    out["meta"]["runtime_s"] = round(time.time() - t0, 1)
    p = os.path.join(RES, "exp11_alpha_diag.json")
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, p)
    print(f"wrote {p}", flush=True)


if __name__ == "__main__":
    main()
