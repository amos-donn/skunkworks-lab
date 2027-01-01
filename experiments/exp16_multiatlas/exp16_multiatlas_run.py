"""Experiment 16 runner: nested NNLS stack of five Schaefer scales plus rest.

Runs the 20 original exp14 family-batch-grouped split designs (10 folds each,
200 outer folds). For each outer fold:
  1. Rebuilds the five per-scale task ridge scores (Schaefer 100, 200, 400,
     600, 1000) on the 960 rows with the same covariates and inner 4-fold
     alpha tuning as Experiment 11.
  2. Rebuilds the rest-block ridge score (exp8/exp12 Glasser-360 rest FC) and
     the 86-contrast full ridge score (exp13, 85,828 features).
  3. Learns an NNLS stack (free intercept) on the inner-OOF base scores of the
     five scale scores + rest block inside the outer-training fold, and scores
     the outer-test fold. Repeats with the 86-contrast ridge score added as a
     sixth task score (seven inputs including rest).
  4. Saves aggregate fold weights, alphas and split-level metrics.

The outer-test fold never enters scaling, alpha tuning, NNLS weights or the
intercept. Saves aggregate part JSON per rep in ~/hcp_cache/exp16_multiatlas.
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
from exp16_multiatlas_common import (  # noqa: E402
    FULL86_SCORE_KEY, MODEL_NAMES, MODEL_SCALES_FULL86_REST, MODEL_SCALES_REST,
    PARTS_DIR, REPS, REST_SCORE_KEY, SCALE_SCORE_KEYS, SCALES, STACK_A_INPUTS,
    STACK_B_INPUTS, fit_gram_single, fit_nnls_stack, load_exp16_design_and_splits,
    metrics_from_oof, prep_flat, prepare_outer,
)

_G = {}


def _weights_dict(inputs, weights, intercept):
    return {
        "inputs": list(inputs),
        "weights": [float(x) for x in weights],
        "weights_by_input": {name: float(w) for name, w in zip(inputs, weights)},
        "intercept": float(intercept),
        "sum_weights": float(np.sum(weights)),
    }


def run_one_rep(job, dry_folds=None):
    rep, seed = job
    design = _G["design"]
    data = design["data"]
    scale_designs = design["scale_designs"]
    folds = _G["splits"][rep]
    if dry_folds:
        folds = folds[:dry_folds]
    n = data["n"]
    y = data["cohort"]["y"]
    subjects = data["cohort"]["subjects"]
    cov = data["cohort"]["cov"]
    Xflat = data["X"]
    rest_all = data["rest"]
    oof = {m: np.full(n, np.nan) for m in MODEL_NAMES}
    thresholds = np.zeros(n)
    fold_infos = []
    t0 = time.time()
    for fi, te in enumerate(folds):
        te = np.asarray(te, dtype=int)
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_tr_part = Dtr @ by
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)

        # 1. Per-scale task ridge scores, rebuilt exactly as Experiment 11.
        scale_in = {}
        scale_te = {}
        alphas = {}
        for res in SCALES:
            Xtr, Xte = prep_flat(scale_designs[res], tr, te, pinv, Dtr32, Dte32)
            G = (Xtr @ Xtr.T).astype(np.float64)
            K = (Xte @ Xtr.T).astype(np.float64)
            del Xtr, Xte
            fit = fit_gram_single(G, K, yres, inner)
            del G, K
            key = SCALE_SCORE_KEYS[res]
            scale_in[res] = fit["inner_pred"] + cov_tr_part
            scale_te[res] = fit["te_centered"] + cov_te_part
            oof[key][te] = scale_te[res]
            alphas[f"schaefer{res}"] = float(fit["best_alpha"])
            del fit

        # 2. Rest-block ridge score (same block, preprocessing and folds as exp14).
        Rtr, Rte = prep_flat(rest_all, tr, te, pinv, Dtr32, Dte32)
        Gr = (Rtr @ Rtr.T).astype(np.float64)
        Kr = (Rte @ Rtr.T).astype(np.float64)
        del Rtr, Rte
        frest = fit_gram_single(Gr, Kr, yres, inner)
        del Gr, Kr
        rest_in = frest["inner_pred"] + cov_tr_part
        rest_te = frest["te_centered"] + cov_te_part
        oof[REST_SCORE_KEY][te] = rest_te
        alphas["rest"] = float(frest["best_alpha"])
        del frest

        # 3. 86-contrast full ridge score (all 85,828 features, same folds).
        Xtr, Xte = prep_flat(Xflat, tr, te, pinv, Dtr32, Dte32)
        G86 = (Xtr @ Xtr.T).astype(np.float64)
        K86 = (Xte @ Xtr.T).astype(np.float64)
        del Xtr, Xte
        ffull = fit_gram_single(G86, K86, yres, inner)
        del G86, K86
        full_in = ffull["inner_pred"] + cov_tr_part
        full_te = ffull["te_centered"] + cov_te_part
        oof[FULL86_SCORE_KEY][te] = full_te
        alphas["full86"] = float(ffull["best_alpha"])
        del ffull

        ytr = y[tr]

        # 4a. NNLS stack: five scale task scores + rest block (6 inputs).
        P_in_a = np.column_stack([scale_in[r] for r in SCALES] + [rest_in])
        P_te_a = np.column_stack([scale_te[r] for r in SCALES] + [rest_te])
        pred_a, w_a, b_a = fit_nnls_stack(P_in_a, ytr, P_te_a)
        oof[MODEL_SCALES_REST][te] = pred_a

        # 4b. Same stack with the 86-contrast ridge score added
        # (six task scores: five scales + full 86-contrast score, plus rest = 7 inputs).
        P_in_b = np.column_stack([scale_in[r] for r in SCALES] + [rest_in, full_in])
        P_te_b = np.column_stack([scale_te[r] for r in SCALES] + [rest_te, full_te])
        pred_b, w_b, b_b = fit_nnls_stack(P_in_b, ytr, P_te_b)
        oof[MODEL_SCALES_FULL86_REST][te] = pred_b

        thresholds[te] = float(np.median(ytr))
        fold_infos.append({
            "fold": fi,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "alphas": alphas,
            "stack_scales_rest": _weights_dict(STACK_A_INPUTS, w_a, b_a),
            "stack_scales_full86_rest": _weights_dict(STACK_B_INPUTS, w_b, b_b),
        })

    if dry_folds:
        print(f"[dry] {dry_folds} folds in {time.time()-t0:.1f}s", flush=True)
        return {"rep": int(rep), "seed": int(seed), "runtime_s": round(time.time() - t0, 1),
                "metrics": {}, "folds": fold_infos}

    metrics = {}
    for m in MODEL_NAMES:
        if np.isnan(oof[m]).any():
            raise RuntimeError(f"NaN OOF for {m}")
        mm = metrics_from_oof(oof[m], y, thresholds)
        mm["rep"] = int(rep)
        metrics[m] = mm
    print(
        f"[exp16] rep {rep+1:02d}/{REPS} "
        f"scales={[round(metrics[SCALE_SCORE_KEYS[r]]['r'], 4) for r in SCALES]} "
        f"stack6={metrics[MODEL_SCALES_REST]['r']:.4f} "
        f"stack7={metrics[MODEL_SCALES_FULL86_REST]['r']:.4f} ({time.time()-t0:.1f}s)",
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
    design, splits, seeds, parts14, parts15 = load_exp16_design_and_splits()
    _G["design"] = design
    _G["splits"] = splits
    _G["parts14"] = parts14
    _G["parts15"] = parts15
    print(
        f"exp16 multiatlas: n={design['data']['n']} scale_shapes={design['scale_design_shapes']} "
        f"scale1000_vs_exp13_selected7_max_abs={design['design_check_schaefer1000_vs_exp13_selected7_max_abs']:.8f} "
        f"rest={design['data']['rest_edges']} reps={REPS}",
        flush=True,
    )
    if args.dry_run_folds:
        r = run_one_rep((0, seeds[0]), dry_folds=args.dry_run_folds)
        print(json.dumps({
            "runtime_s": r["runtime_s"],
            "folds": r["folds"],
        }, indent=2), flush=True)
        return
    jobs = []
    for r in range(REPS):
        part = os.path.join(PARTS_DIR, f"rep{r:02d}.json")
        if os.path.exists(part) and not args.force:
            continue
        jobs.append((r, seeds[r]))
    print(f"jobs={len(jobs)} workers={args.workers} seeds={seeds[0]}..{seeds[-1]}", flush=True)
    if not jobs:
        print("all parts exist", flush=True)
        return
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
    print(f"DONE exp16 multiatlas jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
