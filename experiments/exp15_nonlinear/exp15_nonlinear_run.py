"""Experiment 15 runner: nonlinear models on exp14 base scores.

Runs the 20 original exp14 family-batch-grouped split designs (10 folds each).
For each outer fold it:
  1. Rebuilds the exp14 nested-lean task score, rest-block ridge score, and
     exp14 NNLS stack prediction using exp14's stored fold selection, alphas
     and stack weights (validated against exp14 parts).
  2. Builds the 86-contrast full ridge score (inner alpha tuning inside the
     outer-training fold).
  3. Fits kernel ridge (RBF), gradient boosting and a small two-hidden-layer
     MLP on (a) the concatenated base scores [nested-lean task score,
     rest-block ridge score] and (b) the 86-contrast ridge score alone.
     All hyperparameter tuning/early stopping uses inner folds of the
     outer-training rows only. The outer test fold is never used for tuning,
     scaling or early stopping.

Saves aggregate part JSON per rep in ~/hcp_cache/exp15_nonlinear/parts.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from exp15_nonlinear_common import (  # noqa: E402
    EXP15_CACHE, NONLINEAR_MODEL_NAMES, OLD_SEED_BASE, PARTS_DIR, REFERENCE_MODEL_NAMES,
    REPS, TARGET_MODEL, fit_gbm_single, fit_kernel_rbf_single, fit_mlp_single,
    fit_gram_single, gram_sum_blocks, load_exp15_design, metrics_from_oof,
    prep_flat, prepare_outer,
)

_G = {}


def run_one_rep(job, dry_folds=None):
    rep, seed = job
    data = _G["data"]
    folds = _G["splits"][rep]
    p14 = _G["parts14"][rep]
    if dry_folds:
        folds = folds[:dry_folds]
    n = data["n"]
    y = data["cohort"]["y"]
    subjects = data["cohort"]["subjects"]
    cov = data["cohort"]["cov"]
    Xflat = data["X"]
    rest_all = data["rest"]
    oof = {m: np.full(n, np.nan) for m in REFERENCE_MODEL_NAMES + NONLINEAR_MODEL_NAMES}
    thresholds = np.zeros(n)
    fold_infos = []
    t0 = time.time()
    for fi, te in enumerate(folds):
        te = np.asarray(te, dtype=int)
        info14 = p14["folds"][fi]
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

        selected = info14["selected_indices"]
        if selected:
            Gsel, Ksel = gram_sum_blocks(Xtr, Xte, selected)
            flean = fit_gram_single(Gsel, Ksel, yres, inner)
            lean_in = flean["inner_pred"] + cov_tr_part
            lean_te = flean["te_centered"] + cov_te_part
            alpha_lean = float(flean["best_alpha"])
        else:
            lean_in = cov_tr_part.copy()
            lean_te = cov_te_part.copy()
            alpha_lean = None

        # 86-contrast full ridge score (all 85,828 features).
        G86 = (Xtr @ Xtr.T).astype(np.float64)
        K86 = (Xte @ Xtr.T).astype(np.float64)
        ffull = fit_gram_single(G86, K86, yres, inner)
        full_in = ffull["inner_pred"] + cov_tr_part
        full_te = ffull["te_centered"] + cov_te_part
        del Xtr, Xte, G86, K86

        # Rest-block ridge score (same block and preprocessing as exp14).
        Rtr, Rte = prep_flat(rest_all, tr, te, pinv, Dtr32, Dte32)
        Gr = (Rtr @ Rtr.T).astype(np.float64)
        Kr = (Rte @ Rtr.T).astype(np.float64)
        del Rtr, Rte
        frest = fit_gram_single(Gr, Kr, yres, inner)
        rest_in = frest["inner_pred"] + cov_tr_part
        rest_te = frest["te_centered"] + cov_te_part
        alpha_rest = float(frest["best_alpha"])

        w0, w1 = info14["stack_weights"]
        b0 = float(info14["stack_intercept"])
        stack_te = w0 * lean_te + w1 * rest_te + b0
        oof["exp14_stack_reconstructed"][te] = stack_te
        oof["nested_lean_score_linear"][te] = lean_te
        oof["full86_ridge_score_linear"][te] = full_te

        Xbase_in = np.column_stack([lean_in, rest_in])
        Xbase_te = np.column_stack([lean_te, rest_te])
        X86_in = full_in[:, None]
        X86_te = full_te[:, None]
        ytr = y[tr]
        model_info = {}

        pred, mi = fit_kernel_rbf_single(Xbase_in, ytr, inner, Xbase_te)
        oof["kernel_ridge_rbf_task_rest"][te] = pred
        model_info["kernel_ridge_rbf_task_rest"] = mi
        pred, mi = fit_gbm_single(Xbase_in, ytr, inner, Xbase_te)
        oof["gradient_boosting_task_rest"][te] = pred
        model_info["gradient_boosting_task_rest"] = mi
        pred, mi = fit_mlp_single(Xbase_in, ytr, inner, Xbase_te)
        oof["mlp_task_rest"][te] = pred
        model_info["mlp_task_rest"] = mi

        pred, mi = fit_kernel_rbf_single(X86_in, ytr, inner, X86_te)
        oof["kernel_ridge_rbf_full86"][te] = pred
        model_info["kernel_ridge_rbf_full86"] = mi
        pred, mi = fit_gbm_single(X86_in, ytr, inner, X86_te)
        oof["gradient_boosting_full86"][te] = pred
        model_info["gradient_boosting_full86"] = mi
        pred, mi = fit_mlp_single(X86_in, ytr, inner, X86_te)
        oof["mlp_full86"][te] = pred
        model_info["mlp_full86"] = mi

        thresholds[te] = float(np.median(ytr))
        fold_infos.append({
            "fold": fi,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "n_selected_contrasts": int(len(selected)),
            "alpha_lean": alpha_lean,
            "alpha_lean_exp14": info14["alpha_lean"],
            "alpha_rest": alpha_rest,
            "alpha_rest_exp14": info14["alpha_rest"],
            "alpha_full86": float(ffull["best_alpha"]),
            "stack_weights_exp14": [float(w0), float(w1)],
            "stack_intercept_exp14": b0,
            "models": model_info,
        })

    if dry_folds:
        print(f"[dry] {dry_folds} folds in {time.time()-t0:.1f}s", flush=True)
        return {"rep": int(rep), "seed": int(seed), "runtime_s": round(time.time()-t0, 1),
                "metrics": {}, "folds": fold_infos}

    metrics = {}
    for m in REFERENCE_MODEL_NAMES + NONLINEAR_MODEL_NAMES:
        if np.isnan(oof[m]).any():
            raise RuntimeError(f"NaN OOF for {m}")
        mm = metrics_from_oof(oof[m], y, thresholds)
        mm["rep"] = int(rep)
        metrics[m] = mm
    metrics[TARGET_MODEL] = _G["target_metrics"][rep]
    print(
        f"[exp15] rep {rep+1:02d}/{REPS} stack={metrics[TARGET_MODEL]['r']:.4f} "
        f"kr_base={metrics['kernel_ridge_rbf_task_rest']['r']:.4f} "
        f"gb_base={metrics['gradient_boosting_task_rest']['r']:.4f} "
        f"mlp_base={metrics['mlp_task_rest']['r']:.4f} "
        f"kr86={metrics['kernel_ridge_rbf_full86']['r']:.4f} "
        f"gb86={metrics['gradient_boosting_full86']['r']:.4f} "
        f"mlp86={metrics['mlp_full86']['r']:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "rep": int(rep), "seed": int(seed), "runtime_s": round(time.time() - t0, 1),
        "metrics": metrics, "folds": fold_infos,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run-folds", type=int, default=0)
    args = ap.parse_args()
    data, splits, parts14 = load_exp15_design()
    target_metrics = {int(p["rep"]): p["metrics"][TARGET_MODEL] for p in parts14}
    _G["data"] = data
    _G["splits"] = splits
    _G["parts14"] = parts14
    _G["target_metrics"] = target_metrics
    seeds = [OLD_SEED_BASE + 1000 * r for r in range(REPS)]
    if args.dry_run_folds:
        r = run_one_rep((0, seeds[0]), dry_folds=args.dry_run_folds)
        print(json.dumps({
            "runtime_s": r["runtime_s"],
            "folds": [{k: f[k] for k in ["fold", "n_selected_contrasts", "alpha_lean", "alpha_rest", "alpha_full86"]} for f in r["folds"]],
            "model_info": r["folds"][-1]["models"],
        }, indent=2)[:4000], flush=True)
        return
    jobs = []
    for r in range(REPS):
        part = os.path.join(PARTS_DIR, f"rep{r:02d}.json")
        if os.path.exists(part) and not args.force:
            continue
        jobs.append((r, seeds[r]))
    print(f"exp15 nonlinear: n={data['n']} p={data['p']} rest={data['rest_edges']} reps={REPS} jobs={len(jobs)} workers={args.workers}", flush=True)
    if not jobs:
        print("all parts exist", flush=True)
        return
    try:
        torch_threads = int(os.environ.get("TORCH_THREADS", "1"))
    except Exception:
        torch_threads = 1
    import torch
    torch.set_num_threads(torch_threads)
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        done = 0
        for r in pool.imap_unordered(run_one_rep, jobs):
            part = os.path.join(PARTS_DIR, f"rep{r['rep']:02d}.json")
            tmp = part + ".tmp"
            with open(tmp, "w") as f:
                json.dump(r, f, indent=2)
            os.replace(tmp, part)
            done += 1
            print(f"  saved rep {r['rep']+1:02d} ({done}/{len(jobs)}, elapsed {(time.time()-t0)/60:.1f}m)", flush=True)
    print(f"DONE exp15 nonlinear jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
