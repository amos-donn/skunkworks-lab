"""Experiment 6 - Nonlinear models and compact interpretable features.

Evaluates five model families (linear ridge reference, RBF kernel ridge,
elastic net, histogram gradient boosting, small MLP) on two feature sets
(full edges and a compact interpretable feature set) on one dataset.

Pre-registered design: see exp6_common.py. Splits are the first 5 random
site-grouped 6-fold designs from Experiment 2. All preprocessing, network
detection, PCA bases and hyperparameter tuning use outer-training subjects
only; inner 4-fold site-grouped CV tunes every hyperparameter on MSE.

Usage:
  python experiments/exp6_nonlinear.py --base /tmp/abide_exp/cc200_abide962.npz \
      --precomp /tmp/abide_exp/exp6/features_cc200.npz \
      --name cc200 --label "ABIDE I CC200" --reps 5 --workers 4 \
      --out experiments/results/exp6_cc200.json
"""
from __future__ import annotations

import os

# Keep each worker single-threaded so 4 fold workers do not oversubscribe.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from exp2_replication import N_FOLDS, N_INNER, SEED, make_site_folds, pearson, subject_z
from exp6_common import (
    GBM_CONFIGS,
    MODEL_NAMES,
    N_PCS_COMPACT,
    N_PCS_EDGE_MODELS,
    bootstrap_cis,
    compact_compact_features,
    confound_target,
    eig_scores,
    fit_predict_enet,
    fit_predict_gbm,
    fit_predict_krr_rbf_features,
    fit_predict_krr_rbf_from_edges,
    fit_predict_mlp,
    fit_predict_ridge_features,
    fit_predict_ridge_scores,
    inner_site_folds,
    metrics_from_oof,
    n_rois_from_edges,
    prepare_covariates,
    residualized_std_features,
    summarize_reps,
    top_pcs,
)

_W: dict = {}


def _init_worker(base_path: str, precomp_path: str) -> None:
    d = np.load(base_path, allow_pickle=True)
    Xraw = d["X"].astype(np.float32, copy=True)
    y = d["y"].astype(np.float64)
    sites = d["sites"].astype(str)
    cov = d["cov"].astype(np.float64)
    ids = d["ids"].astype(str)
    Xz = subject_z(Xraw.copy())
    p = d["X"].shape[1]
    n_rois = n_rois_from_edges(p)
    iu = np.triu_indices(n_rois, 1)
    pre = np.load(precomp_path, allow_pickle=True)
    precomp = {
        "strength": pre["strength"].astype(np.float32),
        "pos_strength": pre["pos_strength"].astype(np.float32),
        "efficiency": pre["efficiency"].astype(np.float64),
        "n_rois": int(pre["n_rois"]),
    }
    if precomp["strength"].shape[0] != len(y):
        raise ValueError("precomp row mismatch")
    _W.clear()
    _W.update(
        Xraw=Xraw,
        Xz=Xz,
        y=y,
        sites=sites,
        cov=cov,
        ids=ids,
        n_rois=n_rois,
        iu=iu,
        precomp=precomp,
        n_edges=int(p),
    )


def run_fold(rep: int, fold_idx: int) -> dict:
    t0 = time.time()
    Xraw = _W["Xraw"]
    Xz = _W["Xz"]
    y = _W["y"]
    sites = _W["sites"]
    cov = _W["cov"]
    n_rois = _W["n_rois"]
    iu = _W["iu"]
    precomp = _W["precomp"]
    n_edges = _W["n_edges"]

    folds = make_site_folds(sites, SEED + 1000 * rep)
    te = folds[fold_idx]
    mask = np.zeros(len(y), dtype=bool)
    mask[te] = True
    tr = np.where(~mask)[0]

    Dtr, Dte = prepare_covariates(cov, tr, te)
    by, yres = confound_target(y[tr], Dtr)
    inner = inner_site_folds(tr, sites)
    addback = Dte @ by

    timings = {}
    preds: dict[str, list[float]] = {}
    hyper: dict[str, dict] = {}

    # ---- Full-edge feature set -------------------------------------------
    t = time.time()
    Atr, Ate, G, K = residualized_std_features(Xz, Dtr, Dte, tr, te)
    Ztr, Zte, w, U = eig_scores(G, K)
    timings["edges_features"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_ridge_scores(Ztr, Zte, yres, inner)
    preds["ridge_edges"] = (p + addback).tolist()
    hyper["ridge_edges"] = h
    timings["ridge_edges"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_krr_rbf_from_edges(G, K, Ate, yres, inner)
    preds["krr_edges"] = (p + addback).tolist()
    hyper["krr_edges"] = h
    timings["krr_edges"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_enet(Atr, Ate, yres, inner)
    preds["enet_edges"] = (p + addback).tolist()
    hyper["enet_edges"] = h
    timings["enet_edges"] = round(time.time() - t, 2)

    t = time.time()
    PCtr, PCte = top_pcs(Ztr, Zte, N_PCS_EDGE_MODELS)
    timings["edge_pcs"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_gbm(PCtr, PCte, yres, inner)
    preds["gbm_edges"] = (p + addback).tolist()
    hyper["gbm_edges"] = h
    timings["gbm_edges"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_mlp(PCtr, PCte, yres, inner)
    preds["mlp_edges"] = (p + addback).tolist()
    hyper["mlp_edges"] = h
    timings["mlp_edges"] = round(time.time() - t, 2)

    # Free the large edge matrices before building compact features.
    del Atr, Ate, G, K, PCtr, PCte

    # ---- Compact interpretable feature set --------------------------------
    t = time.time()
    Atr_c, Ate_c, cinfo = compact_compact_features(
        Xraw, Xz, tr, te, Dtr, Dte, precomp, n_rois, iu, Ztr, Zte
    )
    timings["compact_features"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_ridge_features(Atr_c, Ate_c, yres, inner)
    preds["ridge_compact"] = (p + addback).tolist()
    hyper["ridge_compact"] = h
    timings["ridge_compact"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_krr_rbf_features(Atr_c, Ate_c, yres, inner)
    preds["krr_compact"] = (p + addback).tolist()
    hyper["krr_compact"] = h
    timings["krr_compact"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_enet(Atr_c, Ate_c, yres, inner)
    preds["enet_compact"] = (p + addback).tolist()
    hyper["enet_compact"] = h
    timings["enet_compact"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_gbm(Atr_c, Ate_c, yres, inner)
    preds["gbm_compact"] = (p + addback).tolist()
    hyper["gbm_compact"] = h
    timings["gbm_compact"] = round(time.time() - t, 2)

    t = time.time()
    p, h = fit_predict_mlp(Atr_c, Ate_c, yres, inner)
    preds["mlp_compact"] = (p + addback).tolist()
    hyper["mlp_compact"] = h
    timings["mlp_compact"] = round(time.time() - t, 2)

    out = {
        "rep": rep,
        "fold": fold_idx,
        "te": te.tolist(),
        "preds": preds,
        "thresholds": float(np.median(y[tr])),
        "hyper": hyper,
        "compact_info": cinfo,
        "timings": timings,
        "total_s": round(time.time() - t0, 1),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--precomp", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--parts", default=None, help="optional local cache dir for completed folds")
    args = ap.parse_args()
    t_start = time.time()

    d = np.load(args.base, allow_pickle=True)
    y = d["y"].astype(np.float64)
    sites = d["sites"].astype(str)
    ids = d["ids"].astype(str)
    n = len(y)
    n_edges = int(d["X"].shape[1])
    n_rois = n_rois_from_edges(n_edges)
    n_compact = 36 + n_rois + 1 + 1 + N_PCS_COMPACT
    if args.parts:
        os.makedirs(args.parts, exist_ok=True)

    tasks = [(rep, k) for rep in range(args.reps) for k in range(N_FOLDS)]
    results: dict[tuple[int, int], dict] = {}
    todo = []
    for task in tasks:
        path = os.path.join(args.parts, f"rep{task[0]}_fold{task[1]}.pkl") if args.parts else None
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                results[task] = pickle.load(f)
            print(f"cached rep {task[0]} fold {task[1]}", flush=True)
        else:
            todo.append(task)

    print(
        f"exp6 {args.name}: n={n}, sites={len(set(sites))}, edges={n_edges}, "
        f"compact_features={n_compact}, tasks={len(tasks)} (cached {len(tasks)-len(todo)}, todo {len(todo)})",
        flush=True,
    )
    if todo:
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(args.base, args.precomp)
        ) as ex:
            futs = {ex.submit(run_fold, rep, k): (rep, k) for rep, k in todo}
            done = 0
            for fut in as_completed(futs):
                rep, k = futs[fut]
                res = fut.result()
                results[(rep, k)] = res
                done += 1
                if args.parts:
                    path = os.path.join(args.parts, f"rep{rep}_fold{k}.pkl")
                    tmp = path + ".tmp"
                    with open(tmp, "wb") as f:
                        pickle.dump(res, f)
                    os.replace(tmp, path)
                print(
                    f"  done {done}/{len(todo)} rep {rep} fold {k} "
                    f"({res['total_s']:.0f}s; ridge_edges r="
                    f"{pearson(np.array(res['preds']['ridge_edges']), y[res['te']]):.3f})",
                    flush=True,
                )

    # Assemble per-replicate OOF predictions and metrics.
    models_out = {}
    for m in MODEL_NAMES:
        reps = []
        oof_by_rep = []
        thr_by_rep = []
        for rep in range(args.reps):
            folds = make_site_folds(sites, SEED + 1000 * rep)
            oof = np.full(n, np.nan)
            thresholds = np.full(n, np.nan)
            hyp_list = []
            for k in range(N_FOLDS):
                res = results[(rep, k)]
                te = np.asarray(res["te"], dtype=int)
                oof[te] = np.asarray(res["preds"][m], dtype=np.float64)
                thresholds[te] = float(res["thresholds"])
                hyp_list.append(res["hyper"][m])
            if np.isnan(oof).any():
                raise RuntimeError(f"missing OOF values for {m} rep {rep}")
            met = metrics_from_oof(oof, y, thresholds)
            fold_r = [round(pearson(oof[te], y[te]), 6) for te in folds]
            met.update(
                {
                    "rep": rep,
                    "fold_r": fold_r,
                    "hyperparams": hyp_list,
                }
            )
            reps.append(met)
            oof_by_rep.append(oof)
            thr_by_rep.append(thresholds)

        nfeat = n_edges if m.endswith("_edges") and not (m.startswith("gbm") or m.startswith("mlp")) else (
            N_PCS_EDGE_MODELS if m.endswith("_edges") else n_compact
        )
        summary = summarize_reps(reps, n, int(len(set(sites))), n_edges, int(nfeat))
        summary["input_space"] = (
            "full_edges"
            if m in ("ridge_edges", "krr_edges", "enet_edges")
            else ("edge_pcs_100" if m.endswith("_edges") else "compact")
        )
        rvals = np.asarray([r["r"] for r in reps], dtype=float)
        med_rep = int(np.argsort(rvals)[len(rvals) // 2])
        rng = np.random.default_rng(SEED + 7000 + MODEL_NAMES.index(m))
        ci_sub, ci_site = bootstrap_cis(oof_by_rep[med_rep], y, sites, rng)
        summary["median_rep"] = med_rep
        summary["ci_subject_95_median_rep"] = ci_sub
        summary["ci_site_cluster_95_median_rep"] = ci_site
        models_out[m] = {"summary": summary, "replicates": reps}
        print(
            f"{args.name} {m:14s}: median r={summary['r']['median']:.4f} "
            f"[{summary['r']['q25']:.4f},{summary['r']['q75']:.4f}] "
            f"R2={summary['r2']['median']:.4f} MAE={summary['mae']['median']:.2f} "
            f"hi/lo={summary['hi_lo_formula']['median']:.2f}%/{summary['hi_lo_empirical']['median']:.2f}% "
            f"CI(sub)={ci_sub} CI(site)={ci_site}",
            flush=True,
        )

    cinfo0 = results[(0, 0)]["compact_info"]
    out = {
        "meta": {
            "experiment": "Experiment 6 - Nonlinear models and compact interpretable features",
            "dataset": args.name,
            "label": args.label or args.name,
            "n": n,
            "n_sites": int(len(set(sites))),
            "n_edges": n_edges,
            "n_rois": n_rois,
            "n_compact_features": n_compact,
            "n_reps": args.reps,
            "outer_cv": f"first {args.reps} random site-grouped {N_FOLDS}-fold designs from Experiment 2",
            "inner_cv": f"inner {N_INNER}-fold site-grouped CV on MSE",
            "seed": SEED,
            "target": "raw FIQ",
            "preprocessing": "subject edge z-score -> outer-training covariate residualisation of features and FIQ -> training standardisation -> model on residualised FIQ -> linear covariate add-back",
            "edge_models": {
                "ridge_edges": "linear ridge on full edges; alpha grid [0.01..100000]",
                "krr_edges": "RBF kernel ridge on full standardised residualised edges; gamma=[0.25,1,4]*(1/median train squared distance), alpha grid [0.001..100]",
                "enet_edges": "elastic net on full edges; l1_ratio in {0.1,0.5,0.9}, 8 log-spaced alphas from alpha_max(l1) to 1e-3*alpha_max",
                "gbm_edges": "HistGradientBoosting on top 100 training-only edge PCs; 2-config inner-CV grid",
                "mlp_edges": "small MLP (one hidden layer, 32 ReLU units, Adam, batch 64, max_iter 200) on top 100 training-only edge PCs; L2 alpha in {0.01,0.1,1.0}",
            },
            "compact_features": {
                "description": "8-network functional block means + node strength + global efficiency + modularity + top 20 edge PCs",
                "network_assignment": "KMeans(k=8, n_init=10, random_state=0) on rows of outer-training mean raw Fisher-z connectivity matrix",
                "block_means": 36,
                "node_strength": n_rois,
                "global_efficiency": "unweighted efficiency of binary graph with top 10% strongest subject-z edges",
                "modularity": "weighted Newman modularity of positive subject-z edges under training network partition",
                "edge_pcs": N_PCS_COMPACT,
                "example_fold_info": cinfo0,
            },
            "gbm_configs": GBM_CONFIGS,
            "bootstrap": "subject and site-cluster bootstrap, 2000 resamples, on the median-r replicate's out-of-fold predictions",
            "runtime_s": round(time.time() - t_start, 1),
        },
        "models": models_out,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
