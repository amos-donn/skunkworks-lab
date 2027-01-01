"""Experiment 12 part 2: task activation forms at Schaefer-1000.

Cohort: n=960 all-7-task-complete subjects; family-batch-grouped 10-fold outer
CV, 20 split designs with the same seeds as Experiment 11 (20261231+1000*rep).

Modes:
  forms:
    - raw_contrast_means_current: pre-registered form (raw cope parcel means,
      per-subject per-task row z-score, outer-fold covariate residualisation,
      training-fold column standardisation, ridge with inner alpha tuning).
    - raw_contrast_means_no_row_z: raw parcel means without subject row z;
      outer-fold residualisation and training-fold column standardisation.
    - per_task_standardised: raw parcel means standardised column-wise across
      outer-training subjects separately per task before covariate
      residualisation.
    - pca_per_task_k10/k25/k50/k100/k200: SVD per task block inside each
      outer-training fold; first K PCs per task (scaled to unit training
      variance), concatenated across 7 tasks; ridge alpha tuned inner.
    - pca_per_task_tuned: K chosen jointly with alpha on inner folds.
  enet:
    - edge_level_shrinkage: feature-level (edge-level) elastic-net shrinkage
      on the 7 task activation blocks: top 2,000 features by absolute
      correlation with the outer-training residual target; ElasticNetCV with
      l1_ratio 0.1/0.5/0.9 and a 10-point alpha grid from 0.005*alpha_max to
      0.8*alpha_max, tuned by inner 4-fold subject-unique CV (same recipe as
      Experiment 11 rest elastic net).

Only aggregate split-level metrics and tuning summaries are written to git.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold

from exp12_block_stack_common import (
    ALPHAS,
    EXP11_DIR,
    INNER,
    RES,
    SEED,
    TASKS,
    block_prep,
    fit_gram_all,
    family_batch_summary,
    load_family_batches,
    load_task_base,
    make_family_folds,
    metrics_from_oof,
    paired_compare,
    prepare_outer,
    stat_summary,
    summarize_model,
    zscore_inplace,
)

PCA_KS = [10, 25, 50, 100, 200]
ENET_K = 2000
ENET_L1_RATIOS = (0.1, 0.5, 0.9)
FORMS_BASELINE = "raw_contrast_means_current"
FORMS_MODELS = [
    "raw_contrast_means_current",
    "raw_contrast_means_no_row_z",
    "per_task_standardised",
    "pca_per_task_k10",
    "pca_per_task_k25",
    "pca_per_task_k50",
    "pca_per_task_k100",
    "pca_per_task_k200",
    "pca_per_task_tuned",
]
PCA_FIXED = {f"pca_per_task_k{k}": k for k in PCA_KS}
FORM_DESCRIPTIONS = {
    "raw_contrast_means_current": "Raw cope contrast parcel means, per-subject per-task row z-score, outer-fold covariate residualisation, training-fold column standardisation, ridge (current pre-registered form; .6444 reference)",
    "raw_contrast_means_no_row_z": "Raw cope contrast parcel means without per-subject row z-score; outer-fold covariate residualisation and training-fold column standardisation, ridge",
    "per_task_standardised": "Raw cope contrast parcel means standardised column-wise across outer-training subjects separately for each task before covariate residualisation; ridge",
    "pca_per_task_k10": "Per-task PCA: first 10 PCs from each task block (SVD fitted inside outer-training fold, PCs scaled to unit training variance), concatenated; ridge alpha tuned inner",
    "pca_per_task_k25": "Per-task PCA: first 25 PCs per task block; ridge alpha tuned inner",
    "pca_per_task_k50": "Per-task PCA: first 50 PCs per task block; ridge alpha tuned inner",
    "pca_per_task_k100": "Per-task PCA: first 100 PCs per task block; ridge alpha tuned inner",
    "pca_per_task_k200": "Per-task PCA: first 200 PCs per task block; ridge alpha tuned inner",
    "pca_per_task_tuned": "Per-task PCA with number of PCs K in {10,25,50,100,200} and ridge alpha chosen jointly on inner 4-fold CV inside each outer-training fold",
    "edge_level_shrinkage": "Feature/edge-level elastic-net shrinkage: top 2,000 task features by absolute correlation with the outer-training residual target; ElasticNetCV l1_ratio 0.1/0.5/0.9, 10 alpha values 0.005..0.8*alpha_max, inner 4-fold subject-unique CV",
}

_G = {}


def load_forms_data():
    rows, subjects, y, age, sex, ok, motion = load_task_base()
    idx = np.where(np.all(ok, axis=1))[0]
    n = len(idx)
    if n != 960:
        raise RuntimeError(f"expected n=960 all-task cohort, got {n}")
    subj = subjects[idx]
    yy = y[idx]
    cov = np.column_stack([age[idx], sex[idx]] + [motion[idx, TASKS.index(t)] for t in TASKS])
    cov_names = ["age", "sex"] + [f"motion_{t}" for t in TASKS]
    Xtask = np.load(os.path.join(EXP11_DIR, "X_tasks_schaefer1000.npy"))
    raw_blocks = []
    rowz_blocks = []
    for ti, t in enumerate(TASKS):
        raw = np.array(Xtask[idx, ti, :], dtype=np.float32, copy=True)
        rowz = raw.copy()
        zscore_inplace(rowz)
        raw_blocks.append(raw)
        rowz_blocks.append(rowz)
    X_raw = np.concatenate(raw_blocks, axis=1)
    X_rowz = np.concatenate(rowz_blocks, axis=1)
    if not np.isfinite(X_raw).all() or not np.isfinite(X_rowz).all():
        raise RuntimeError("non-finite task features")
    return {
        "rows": rows,
        "idx": idx,
        "subjects": subj,
        "y": yy,
        "cov": cov,
        "cov_names": cov_names,
        "raw_blocks": raw_blocks,
        "rowz_blocks": rowz_blocks,
        "X_raw": X_raw,
        "X_rowz": X_rowz,
        "n": n,
        "p": int(X_rowz.shape[1]),
        "p_per_task": int(raw_blocks[0].shape[1]),
    }


def prepare_standardised_first(raw_block, tr, te, pinv, Dtr32, Dte32):
    """Per-task column z-score on outer-training subjects, then residualise."""
    Xtr = np.array(raw_block[tr], dtype=np.float32, copy=True)
    Xte = np.array(raw_block[te], dtype=np.float32, copy=True)
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr -= mu
    Xtr /= sd
    Xte -= mu
    Xte /= sd
    B = pinv @ Xtr
    Xtr -= Dtr32 @ B
    Xte -= Dte32 @ B
    return Xtr, Xte


def run_one_rep_forms(rep: int):
    data = _G["data"]
    folds = _G["splits"][rep]
    n = data["n"]
    subjects = data["subjects"]
    y = data["y"]
    cov = data["cov"]
    rowz_blocks = data["rowz_blocks"]
    raw_blocks = data["raw_blocks"]
    X_rowz = data["X_rowz"]
    X_raw = data["X_raw"]
    oof = {m: np.full(n, np.nan) for m in FORMS_MODELS}
    alpha_folds = {m: [] for m in FORMS_MODELS}
    selected_k_folds = []
    selected_k_alpha_folds = []
    var_explained = {k: [] for k in PCA_KS}
    thresholds = np.zeros(n)
    t0 = time.time()
    for te in folds:
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)

        # 1) Raw contrast means, current recipe.
        Xtr, Xte = block_prep(X_rowz, tr, te, pinv, Dtr32, Dte32, standardise=True)
        G = (Xtr @ Xtr.T).astype(np.float64)
        K = (Xte @ Xtr.T).astype(np.float64)
        fit = fit_gram_all(G, K, yres, inner)
        oof[FORMS_BASELINE][te] = fit["te_centered"][:, fit["best_j"]] + cov_te_part
        alpha_folds[FORMS_BASELINE].append(fit["best_alpha"])

        # 2) Raw contrast means, no subject row z-score.
        Xtr, Xte = block_prep(X_raw, tr, te, pinv, Dtr32, Dte32, standardise=True)
        G = (Xtr @ Xtr.T).astype(np.float64)
        K = (Xte @ Xtr.T).astype(np.float64)
        fit = fit_gram_all(G, K, yres, inner)
        oof["raw_contrast_means_no_row_z"][te] = fit["te_centered"][:, fit["best_j"]] + cov_te_part
        alpha_folds["raw_contrast_means_no_row_z"].append(fit["best_alpha"])

        # 3) Per-task standardised features: column z before residualisation.
        Gsum = np.zeros((len(tr), len(tr)), dtype=np.float64)
        Ksum = np.zeros((len(te), len(tr)), dtype=np.float64)
        for raw_b in raw_blocks:
            Xtr_t, Xte_t = prepare_standardised_first(raw_b, tr, te, pinv, Dtr32, Dte32)
            Gsum += (Xtr_t @ Xtr_t.T).astype(np.float64)
            Ksum += (Xte_t @ Xtr_t.T).astype(np.float64)
        fit = fit_gram_all(Gsum, Ksum, yres, inner)
        oof["per_task_standardised"][te] = fit["te_centered"][:, fit["best_j"]] + cov_te_part
        alpha_folds["per_task_standardised"].append(fit["best_alpha"])

        # 4) Per-task PCA compression fitted inside outer-training fold only.
        n_tr = len(tr)
        sqrt_n = np.sqrt(float(n_tr))
        kmax = max(PCA_KS)
        Ztr_list = []
        Zte_list = []
        for b in rowz_blocks:
            Xtr_b, Xte_b = block_prep(b, tr, te, pinv, Dtr32, Dte32, standardise=True)
            U, S, Vt = np.linalg.svd(Xtr_b, full_matrices=False)
            # PC scores standardised to unit training variance: U * sqrt(n).
            Ztr = (U[:, :kmax] * sqrt_n).astype(np.float64)
            Zte = ((Xte_b @ Vt[:kmax].T) * (sqrt_n / S[:kmax])).astype(np.float64)
            Ztr_list.append(Ztr)
            Zte_list.append(Zte)
            total_var = float(np.sum(S * S))
            for k in PCA_KS:
                var_explained[k].append(float(np.sum(S[:k] ** 2) / total_var))
        fits_k = {}
        for k in PCA_KS:
            Gk = np.zeros((n_tr, n_tr), dtype=np.float64)
            Kk = np.zeros((len(te), n_tr), dtype=np.float64)
            for Ztr, Zte in zip(Ztr_list, Zte_list):
                Gk += Ztr[:, :k] @ Ztr[:, :k].T
                Kk += Zte[:, :k] @ Ztr[:, :k].T
            fit_k = fit_gram_all(Gk, Kk, yres, inner)
            fits_k[k] = fit_k
            name = f"pca_per_task_k{k}"
            oof[name][te] = fit_k["te_centered"][:, fit_k["best_j"]] + cov_te_part
            alpha_folds[name].append(fit_k["best_alpha"])
        # Joint inner selection of K and alpha for the tuned PCA model.
        best = None
        for k in PCA_KS:
            fit_k = fits_k[k]
            j = fit_k["best_j"]
            mse = float(fit_k["inner_mse"][j])
            if best is None or mse < best[0]:
                best = (mse, k, j)
        _, k_sel, j_sel = best
        fit_sel = fits_k[k_sel]
        oof["pca_per_task_tuned"][te] = fit_sel["te_centered"][:, j_sel] + cov_te_part
        alpha_folds["pca_per_task_tuned"].append(float(ALPHAS[j_sel]))
        selected_k_folds.append(int(k_sel))
        selected_k_alpha_folds.append(float(ALPHAS[j_sel]))

        thresholds[te] = float(np.median(y[tr]))

    metrics = {}
    for m in FORMS_MODELS:
        if np.isnan(oof[m]).any():
            raise RuntimeError(f"NaN OOF for {m}")
        mm = metrics_from_oof(oof[m], y, thresholds)
        mm["rep"] = rep
        metrics[m] = mm
    print(
        f"[forms] rep {rep+1:02d}/{len(_G['splits'])} raw={metrics[FORMS_BASELINE]['r']:.4f} "
        f"pca_tuned={metrics['pca_per_task_tuned']['r']:.4f} Ksel_med={int(np.median(selected_k_folds))} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "rep": rep,
        "metrics": metrics,
        "alpha_folds": alpha_folds,
        "selected_k_folds": selected_k_folds,
        "selected_k_alpha_folds": selected_k_alpha_folds,
        "var_explained": {str(k): float(np.mean(var_explained[k])) for k in PCA_KS},
    }


def _alpha_summary_from_lists(vals):
    if not vals:
        return {}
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


def run_forms(args):
    data = load_forms_data()
    batch_map = load_family_batches()
    splits = [make_family_folds(data["subjects"], batch_map, SEED + 1000 * r, 10) for r in range(args.reps)]
    _G["data"] = data
    _G["splits"] = splits
    print(f"forms n={data['n']} p={data['p']} tasks={len(data['rowz_blocks'])} reps={args.reps} workers={args.workers}", flush=True)
    t0 = time.time()
    if args.dry_run_one_rep:
        results = [run_one_rep_forms(0)]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = []
            for r in pool.imap_unordered(run_one_rep_forms, list(range(args.reps))):
                results.append(r)
                print(f"  collected rep {r['rep']+1}/{args.reps} ({time.time()-t0:.1f}s elapsed)", flush=True)
    results.sort(key=lambda x: x["rep"])
    n_reps = len(results)

    models_out = {}
    for m in FORMS_MODELS:
        reps_m = [r["metrics"][m] for r in results]
        p = data["p"] if m in ("raw_contrast_means_current", "raw_contrast_means_no_row_z", "per_task_standardised") else (
            None if m == "pca_per_task_tuned" else 7 * PCA_FIXED[m]
        )
        summary = summarize_model(reps_m, data["n"], p if p is not None else 0, n_reps, time.time() - t0)
        if p is None:
            summary["n_features"] = None
        meta = {
            "model": m,
            "description": FORM_DESCRIPTIONS[m],
            "atlas": "schaefer1000",
            "task_blocks": 7,
            "features_per_task": data["p_per_task"],
            "n_features": p,
            "method": (
                "ridge_concat" if m in ("raw_contrast_means_current", "raw_contrast_means_no_row_z", "per_task_standardised")
                else "ridge_pca_per_task" if m.startswith("pca_")
                else "elastic_net_feature_shrinkage"
            ),
        }
        entry = {"meta": meta, "summary": summary, "replicates": reps_m}
        if m == "pca_per_task_tuned":
            entry["selected_k_summary"] = {
                "counts": {str(k): int(v) for k, v in sorted(Counter(
                    k for r in results for k in r["selected_k_folds"]
                ).items())},
                "median": float(np.median([k for r in results for k in r["selected_k_folds"]])),
            }
            entry["alpha_summary"] = _alpha_summary_from_lists(
                [v for r in results for v in r["selected_k_alpha_folds"]]
            )
        else:
            entry["alpha_summary"] = _alpha_summary_from_lists(
                [v for r in results for v in r["alpha_folds"][m]]
            )
        models_out[m] = entry

    baseline = models_out[FORMS_BASELINE]
    paired = {}
    for m in FORMS_MODELS:
        if m == FORMS_BASELINE:
            continue
        c = paired_compare(baseline, models_out[m], f"{m} - {FORMS_BASELINE}")
        if c:
            paired[m] = c

    mean_var = {str(k): round(float(np.mean([r["var_explained"][str(k)] for r in results])), 4) for k in PCA_KS}
    meta = {
        "experiment": "Experiment 12 part 2 - task activation forms at Schaefer-1000",
        "atlas": "schaefer1000",
        "cv": "family10",
        "outer_cv": "family_batch_grouped_10fold",
        "outer_cv_description": f"{n_reps} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)",
        "seed": SEED,
        "n": data["n"],
        "n_reps": n_reps,
        "target": "CogTotalComp_AgeAdj",
        "subset": "all_task_common",
        "subset_rule": "All 960 subjects complete across all 7 task families (same cohort as Experiment 11 all-task Schaefer-1000 model).",
        "covariates": data["cov_names"],
        "n_features_current": data["p"],
        "n_features_per_task": data["p_per_task"],
        "alphas": [float(a) for a in ALPHAS],
        "alpha_tuning": "inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000; PCA tuned K also selected on the same inner folds",
        "pca_note": "For each task block, SVD is fitted on the outer-training residualised/column-standardised matrix only; the first K left singular vectors scaled by sqrt(n_train) give unit-variance training PC scores; test scores use the same training basis and singular values. Outer-test subjects never enter PCA, scaling or tuning.",
        "pca_variance_explained_mean": mean_var,
        "standardisation_note": "raw_contrast_means_current reproduces the pre-registered .6444 pipeline (raw cope means + per-subject task row-z + outer-fold residualisation + training-fold column standardisation + ridge). raw_contrast_means_no_row_z removes the subject row z-score; per_task_standardised instead z-scores each task-parcel column across outer-training subjects before residualisation.",
        "feature_type_note": "The task features are parcel activation contrast means, not connectivity edges. The edge-level shrinkage model is the project-convention elastic-net feature-level shrinkage with training-fold top-2,000 screening.",
        "family_grouping_source": "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; 20 family-disjoint batches)",
        "family_batch_summary": family_batch_summary(data["subjects"], batch_map),
        "reference_baseline_family10_r": 0.6444,
        "paired_vs_baseline": paired,
        "runtime_s": round(time.time() - t0, 1),
    }
    out = {"meta": meta, "models": models_out}
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    print(f"wrote {args.out} in {meta['runtime_s']}s", flush=True)
    for m in FORMS_MODELS:
        s = models_out[m]["summary"]
        pc = paired.get(m)
        d = f" delta={pc['median_delta_r_b_minus_a']:+.4f} [{pc['delta_r_ci95'][0]:+.4f},{pc['delta_r_ci95'][1]:+.4f}] {pc['n_reps_b_better_r']}/20" if pc else ""
        print(f"SUMMARY {m}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f}{d}", flush=True)


def run_one_rep_enet(rep: int):
    data = _G["data"]
    folds = _G["splits"][rep]
    n = data["n"]
    subjects = data["subjects"]
    y = data["y"]
    cov = data["cov"]
    X_rowz = data["X_rowz"]
    oof = np.full(n, np.nan)
    thresholds = np.zeros(n)
    fold_params = []
    t0 = time.time()
    for fi, te in enumerate(folds):
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)
        Xtr, Xte = block_prep(X_rowz, tr, te, pinv, Dtr32, Dte32, standardise=True)
        # Univariate screening on outer-training rows only.
        yc = yres - yres.mean()
        ynorm = float(np.sqrt((yc ** 2).sum())) + 1e-12
        X64 = Xtr.astype(np.float64)
        xnorm = np.sqrt((X64 ** 2).sum(0)) + 1e-12
        corr = np.abs(X64.T @ yc) / (xnorm * ynorm)
        k = min(ENET_K, Xtr.shape[1])
        idx = np.argpartition(corr, -k)[-k:]
        Xs_tr = Xtr[:, idx]
        Xs_te = Xte[:, idx]
        alpha_max = float(np.max(np.abs(Xs_tr.T @ yres)) / len(yres)) + 1e-12
        alphas = np.geomspace(alpha_max * 0.005, alpha_max * 0.8, 10)
        model = ElasticNetCV(
            l1_ratio=list(ENET_L1_RATIOS),
            alphas=alphas,
            cv=inner,
            max_iter=4000,
            tol=1e-2,
            precompute=True,
            n_jobs=1,
            random_state=SEED + 100 * rep + fi,
            selection="cyclic",
        )
        model.fit(Xs_tr, yres)
        oof[te] = model.predict(Xs_te) + cov_te_part
        coef = model.coef_
        fold_params.append({
            "alpha": float(model.alpha_),
            "l1_ratio": float(model.l1_ratio_),
            "screen_top_k": int(k),
            "n_nonzero": int(np.sum(np.abs(coef) > 1e-8)),
            "coef_l2": round(float(np.linalg.norm(coef)), 6),
            "coef_max_abs": round(float(np.max(np.abs(coef))), 6),
            "alpha_max": round(alpha_max, 6),
        })
        thresholds[te] = float(np.median(y[tr]))
    if np.isnan(oof).any():
        raise RuntimeError("NaN OOF for edge_level_shrinkage")
    mm = metrics_from_oof(oof, y, thresholds)
    mm["rep"] = rep
    print(
        f"[enet] rep {rep+1:02d}/{len(_G['splits'])} r={mm['r']:.4f} med_alpha={np.median([p['alpha'] for p in fold_params]):.5g} "
        f"med_nnz={np.median([p['n_nonzero'] for p in fold_params]):.0f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {"rep": rep, "metrics": mm, "fold_params": fold_params}


def run_enet(args):
    data = load_forms_data()
    batch_map = load_family_batches()
    splits = [make_family_folds(data["subjects"], batch_map, SEED + 1000 * r, 10) for r in range(args.reps)]
    _G["data"] = data
    _G["splits"] = splits
    print(f"enet n={data['n']} p={data['p']} screen={ENET_K} reps={args.reps} workers={args.workers}", flush=True)
    t0 = time.time()
    if args.dry_run_one_rep:
        results = [run_one_rep_enet(0)]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = []
            for r in pool.imap_unordered(run_one_rep_enet, list(range(args.reps))):
                results.append(r)
                print(f"  collected enet rep {r['rep']+1}/{args.reps} ({time.time()-t0:.1f}s elapsed)", flush=True)
    results.sort(key=lambda x: x["rep"])
    n_reps = len(results)
    reps_m = [r["metrics"] for r in results]
    summary = summarize_model(reps_m, data["n"], data["p"], n_reps, time.time() - t0)
    all_params = [p for r in results for p in r["fold_params"]]
    entry = {
        "meta": {
            "model": "edge_level_shrinkage",
            "description": FORM_DESCRIPTIONS["edge_level_shrinkage"],
            "atlas": "schaefer1000",
            "task_blocks": 7,
            "n_features": data["p"],
            "screen_top_k": ENET_K,
            "l1_ratios": list(ENET_L1_RATIOS),
            "method": "elastic_net_feature_shrinkage",
        },
        "summary": summary,
        "replicates": reps_m,
        "alpha_summary": _alpha_summary_from_lists([p["alpha"] for p in all_params]),
        "l1_ratio_summary": {
            "counts": {str(k): int(v) for k, v in sorted(Counter(p["l1_ratio"] for p in all_params).items())},
            "median": round(float(np.median([p["l1_ratio"] for p in all_params])), 3),
        },
        "selected_nonzero_summary": stat_summary([p["n_nonzero"] for p in all_params]),
        "coef_l2_summary": stat_summary([p["coef_l2"] for p in all_params]),
        "coef_max_abs_summary": stat_summary([p["coef_max_abs"] for p in all_params]),
        "screen_top_k_summary": stat_summary([p["screen_top_k"] for p in all_params]),
    }
    meta = {
        "experiment": "Experiment 12 part 2 - edge-level elastic-net shrinkage at Schaefer-1000",
        "atlas": "schaefer1000",
        "cv": "family10",
        "outer_cv": "family_batch_grouped_10fold",
        "outer_cv_description": f"{n_reps} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)",
        "seed": SEED,
        "n": data["n"],
        "n_reps": n_reps,
        "target": "CogTotalComp_AgeAdj",
        "subset": "all_task_common",
        "subset_rule": "All 960 subjects complete across all 7 task families (same cohort as Experiment 11 all-task Schaefer-1000 model).",
        "covariates": data["cov_names"],
        "n_features": data["p"],
        "alpha_grid": "10 geomspace values from 0.005*alpha_max to 0.8*alpha_max, alpha_max from outer-training data only",
        "l1_ratios": list(ENET_L1_RATIOS),
        "screen_top_k": ENET_K,
        "screening": "top 2,000 features by absolute correlation with the outer-training residual target; screening and all tuning fitted inside outer-training folds only",
        "inner_cv": "inner 4-fold subject-unique CV inside each outer-training fold, MSE",
        "leakage_note": "Outer-test subjects never enter screening, alpha_max, ElasticNetCV tuning or scaling.",
        "note": "Task features are parcel activation contrast means, not connectivity edges; edge-level here means feature-level shrinkage of individual task features with the project-convention elastic net.",
        "runtime_s": round(time.time() - t0, 1),
    }
    out = {"meta": meta, "models": {"edge_level_shrinkage": entry}}
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    print(f"wrote {args.out} in {meta['runtime_s']}s", flush=True)
    s = entry["summary"]
    print(
        f"SUMMARY edge_level_shrinkage: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] "
        f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["forms", "enet"], required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run-one-rep", action="store_true")
    args = ap.parse_args()
    if args.mode == "forms":
        args.out = str(RES / "exp12_block_stack_forms.json")
        run_forms(args)
    else:
        args.out = str(RES / "exp12_block_stack_forms_enet.json")
        run_enet(args)


if __name__ == "__main__":
    main()
