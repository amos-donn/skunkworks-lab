"""Experiment 13 core models: baseline, full all-contrast ridge and family NNLS stack.

Same 960-row cohort, target, covariates, family-batch-grouped 10-fold outer CV
and 20 split seeds as Experiment 11 (20261231 + 1000*rep). Features are the 86
HCP task cope parcel maps (Schaefer-1000, 998 parcels), row-z-scored within each
subject per contrast.

Writes aggregate-only results to experiments/results/exp13_contrasts_core.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np

import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from exp13_contrasts_common import (  # noqa: E402
    ALL_CONTRASTS, ALPHAS, EXP13_CACHE, FAMILY_SOURCE, INNER, N_CONTRASTS, N_FEATURES,
    N_PARCELS, RES, SEED, SELECTED_7, TASKS, TASK_LONG, alpha_counts, gram_sum_blocks,
    contrast_index, family_batch_summary, fit_gram_single, fit_nnls_stack, load_exp13_cohort,
    load_family_batches, load_feature_matrix, make_family_folds, metrics_from_oof, paired_compare,
    prep_flat, prepare_outer, summarize_model,
)

_G = {}


def load_core_data():
    cohort = load_exp13_cohort()
    X = np.load(os.path.join(EXP13_CACHE, "X_all_schaefer1000.npy"), mmap_mode=None)
    if X.shape != (cohort["n"], N_CONTRASTS, N_PARCELS):
        raise RuntimeError(f"bad X shape {X.shape}")
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite exp13 features")
    Xflat = X.reshape(cohort["n"], N_FEATURES)
    sel = [contrast_index(t, SELECTED_7[t]) for t in TASKS]
    fam = {t: [c["index"] for c in ALL_CONTRASTS if c["task"] == t] for t in TASKS}
    return {
        "cohort": cohort, "X": Xflat, "sel": sel, "fam": fam,
        "n": cohort["n"], "p": N_FEATURES,
    }


def run_one_rep_core(rep: int):
    data = _G["data"]
    folds = _G["splits"][rep]
    n = data["n"]
    y = data["cohort"]["y"]
    subjects = data["cohort"]["subjects"]
    cov = data["cohort"]["cov"]
    Xflat = data["X"]
    sel = data["sel"]
    fam = data["fam"]
    oof_base = np.full(n, np.nan)
    oof_full = np.full(n, np.nan)
    oof_stack = np.full(n, np.nan)
    alpha_base, alpha_full = [], []
    base_alphas_stack, weights_stack, intercept_stack = [], [], []
    thresholds = np.zeros(n)
    t0 = time.time()
    for te in folds:
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_tr_part = Dtr @ by
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)
        Xtr, Xte = prep_flat(Xflat, tr, te, pinv, Dtr32, Dte32)

        # Reference: exp11's 7 selected contrasts (one per family).
        G, K = gram_sum_blocks(Xtr, Xte, sel)
        fb = fit_gram_single(G, K, yres, inner)
        oof_base[te] = fb["te_centered"] + cov_te_part
        alpha_base.append(fb["best_alpha"])

        # Full all-contrast set: all 86 contrasts x 998 parcels.
        Gtot, Ktot = gram_sum_blocks(Xtr, Xte, list(range(N_CONTRASTS)))
        ff = fit_gram_single(Gtot, Ktot, yres, inner)
        oof_full[te] = ff["te_centered"] + cov_te_part
        alpha_full.append(ff["best_alpha"])

        # Family-wise: one ridge per family using all contrasts in that family;
        # NNLS stack learned on inner-OOF family scores.
        P_in_cols, P_te_cols = [], []
        alphas_f = {}
        for t in TASKS:
            Gt, Kt = gram_sum_blocks(Xtr, Xte, fam[t])
            ft = fit_gram_single(Gt, Kt, yres, inner)
            P_in_cols.append(ft["inner_pred"] + cov_tr_part)
            P_te_cols.append(ft["te_centered"] + cov_te_part)
            alphas_f[t] = ft["best_alpha"]
        del Xtr, Xte
        P_in = np.column_stack(P_in_cols)
        P_te = np.column_stack(P_te_cols)
        pred_stack, w, b0 = fit_nnls_stack(P_in, y[tr], P_te)
        oof_stack[te] = pred_stack
        base_alphas_stack.append(alphas_f)
        weights_stack.append([float(v) for v in w])
        intercept_stack.append(float(b0))
        thresholds[te] = float(np.median(y[tr]))

    metrics = {}
    for name, oof in [("baseline_exp11_7", oof_base), ("full_all_contrasts", oof_full), ("family_nnls_stack", oof_stack)]:
        if np.isnan(oof).any():
            raise RuntimeError(f"NaN OOF for {name}")
        mm = metrics_from_oof(oof, y, thresholds)
        mm["rep"] = rep
        metrics[name] = mm
    print(
        f"[core] rep {rep+1:02d}/{len(_G['splits'])} base={metrics['baseline_exp11_7']['r']:.4f} "
        f"full={metrics['full_all_contrasts']['r']:.4f} stack={metrics['family_nnls_stack']['r']:.4f} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "rep": rep, "metrics": metrics,
        "alpha_base": alpha_base, "alpha_full": alpha_full,
        "stack_base_alphas": base_alphas_stack,
        "stack_weights": weights_stack, "stack_intercepts": intercept_stack,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run-one-rep", action="store_true")
    args = ap.parse_args()
    data = load_core_data()
    batch_map = load_family_batches()
    splits = [make_family_folds(data["cohort"]["subjects"], batch_map, SEED + 1000 * r, 10) for r in range(args.reps)]
    _G["data"] = data
    _G["splits"] = splits
    print(f"core n={data['n']} p={data['p']} reps={args.reps} workers={args.workers}", flush=True)
    t0 = time.time()
    if args.dry_run_one_rep:
        results = [run_one_rep_core(0)]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = []
            for r in pool.imap_unordered(run_one_rep_core, list(range(args.reps))):
                results.append(r)
                print(f"  collected core rep {r['rep']+1}/{args.reps} ({time.time()-t0:.1f}s elapsed)", flush=True)
    results.sort(key=lambda x: x["rep"])
    n_reps = len(results)
    models = {}
    model_info = {
        "baseline_exp11_7": (7, 7 * N_PARCELS, "Seven selected contrasts from Experiment 11 (one per family), row-z-scored per task; recomputed here on the same folds as a paired reference."),
        "full_all_contrasts": (86, N_FEATURES, "All 86 HCP task contrast cope maps x 998 Schaefer-1000 parcels = 85,828 features; per-subject per-contrast row z-score; concatenated ridge."),
        "family_nnls_stack": (86, N_FEATURES, "One ridge per task family over all 86 family contrasts (7 family scores), then non-negative least-squares stack with free intercept learned on inner-OOF scores inside each outer fold."),
    }
    for name, (n_contrasts, p, desc) in model_info.items():
        reps_m = [r["metrics"][name] for r in results]
        entry = {
            "meta": {
                "model": name, "description": desc, "atlas": "schaefer1000",
                "n_contrasts": n_contrasts, "n_features": p,
            },
            "summary": summarize_model(reps_m, data["n"], p, n_reps, time.time() - t0),
            "replicates": reps_m,
        }
        models[name] = entry
    models["baseline_exp11_7"]["alpha_summary"] = alpha_counts(
        [v for r in results for v in r["alpha_base"]]
    )
    models["full_all_contrasts"]["alpha_summary"] = alpha_counts(
        [v for r in results for v in r["alpha_full"]]
    )
    stack_alphas = {t: [r["stack_base_alphas"][i][t] for r in results for i in range(len(r["stack_base_alphas"]))] for t in TASKS}
    wmat = np.array([w for r in results for w in r["stack_weights"]], dtype=float)
    bvec = np.array([b for r in results for b in r["stack_intercepts"]], dtype=float)
    models["family_nnls_stack"]["base_alpha_summary"] = {t: alpha_counts(stack_alphas[t]) for t in TASKS}
    models["family_nnls_stack"]["stack_weights_order"] = list(TASKS)
    models["family_nnls_stack"]["stack_weights_summary"] = {
        t: {
            "mean": round(float(wmat[:, j].mean()), 4),
            "median": round(float(np.median(wmat[:, j])), 4),
            "min": round(float(wmat[:, j].min()), 4),
            "max": round(float(wmat[:, j].max()), 4),
            "frac_nonzero": round(float((wmat[:, j] > 1e-8).mean()), 3),
        }
        for j, t in enumerate(TASKS)
    }
    models["family_nnls_stack"]["stack_intercept_summary"] = {
        "median": round(float(np.median(bvec)), 3),
        "mean": round(float(bvec.mean()), 3),
    }

    baseline = models["baseline_exp11_7"]
    paired = {}
    for name in ["full_all_contrasts", "family_nnls_stack"]:
        paired[name] = paired_compare(baseline, models[name], f"{name} - baseline_exp11_7")
    out = {
        "meta": {
            "experiment": "Experiment 13 - all HCP task contrast (cope) maps at Schaefer-1000",
            "atlas": "schaefer1000 (998 populated parcels)",
            "cv": "family10",
            "outer_cv": "family_batch_grouped_10fold",
            "outer_cv_description": f"{n_reps} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)",
            "seed": SEED,
            "n": data["n"],
            "n_reps": n_reps,
            "target": "CogTotalComp_AgeAdj",
            "subset": "all_task_common",
            "subset_rule": "Same 960 subjects complete across all 7 task families as Experiment 11 all-task Schaefer-1000 model.",
            "row_count": data["n"],
            "covariates": data["cohort"]["cov_names"],
            "n_contrasts": N_CONTRASTS,
            "n_parcels": N_PARCELS,
            "n_features": N_FEATURES,
            "alphas": [float(a) for a in ALPHAS],
            "alpha_tuning": "inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000; same grid as Exp 11",
            "preprocessing": "Each contrast map is averaged into Schaefer-1000 parcels and z-scored across parcels within each subject (row-z per contrast), matching Exp11's per-task row z-score; outer-training residualisation on age, sex and 7 task motion covariates, then outer-training column standardisation; ridge.",
            "family_grouping_source": FAMILY_SOURCE,
            "family_batch_summary": family_batch_summary(data["cohort"]["subjects"], batch_map),
            "reference_baseline_family10_r": 0.6444,
            "paired_vs_baseline": paired,
            "runtime_s": round(time.time() - t0, 1),
            "note": "Aggregate-only JSON: split-level metrics, paired split-design deltas, alpha/weight summaries; no subject rows or subject IDs.",
        },
        "models": models,
    }
    out_path = str(RES / "exp13_contrasts_core.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    print(f"wrote {out_path} in {out['meta']['runtime_s']}s", flush=True)
    for name in ["baseline_exp11_7", "full_all_contrasts", "family_nnls_stack"]:
        s = models[name]["summary"]
        pc = paired.get(name)
        d = f" delta={pc['median_delta_r_b_minus_a']:+.4f} [{pc['delta_r_ci95'][0]:+.4f},{pc['delta_r_ci95'][1]:+.4f}] {pc['n_reps_b_better_r']}/20 dR2={pc['median_delta_r2_b_minus_a']:+.4f} dMAE={pc['median_delta_mae_b_minus_a']:+.3f}" if pc else ""
        print(f"SUMMARY {name}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} hi/lo={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}%{d}", flush=True)


if __name__ == "__main__":
    main()
