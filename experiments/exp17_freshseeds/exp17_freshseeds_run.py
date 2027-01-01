"""Experiment 17 runner: fresh-seed validation of the seven-input nested stack.

Runs the 20 new exp17 family-batch-grouped split designs (10 folds each,
200 outer folds) that are disjoint from all seeds used in exp11-16.
For each outer fold it rebuilds the five Schaefer scale task scores, rest block
score, 86-contrast full ridge score, same-fold Schaefer-1000 task baseline,
the six-input stack (five scales + rest) and the seven-input stack (five scales
+ rest + 86-contrast score), using the exact Experiment 16 nested protocol.

Saves one aggregate part JSON per rep in ~/hcp_cache/exp17_freshseeds/parts and
per-subject OOF arrays (stack7, stack6, baseline) outside git in
~/hcp_cache/exp17_freshseeds/oof for the outer-fold bootstrap. No subject IDs
are stored.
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
from exp17_freshseeds_common import (  # noqa: E402
    BASELINE_KEY, FRESH17_SEEDS, FULL86_SCORE_KEY, MODEL_NAMES,
    MODEL_SCALES_FULL86_REST, MODEL_SCALES_REST, OOF_DIR, PARTS_DIR, REPS,
    REST_SCORE_KEY, SCALE_SCORE_KEYS, SCALES, STACK6, STACK7, STACK_A_INPUTS,
    STACK_B_INPUTS, fit_gram_single, fit_nnls_stack, load_exp17_design_and_splits,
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

        P_in_a = np.column_stack([scale_in[r] for r in SCALES] + [rest_in])
        P_te_a = np.column_stack([scale_te[r] for r in SCALES] + [rest_te])
        pred_a, w_a, b_a = fit_nnls_stack(P_in_a, ytr, P_te_a)
        oof[STACK6][te] = pred_a

        P_in_b = np.column_stack([scale_in[r] for r in SCALES] + [rest_in, full_in])
        P_te_b = np.column_stack([scale_te[r] for r in SCALES] + [rest_te, full_te])
        pred_b, w_b, b_b = fit_nnls_stack(P_in_b, ytr, P_te_b)
        oof[STACK7][te] = pred_b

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

    # Save OOF predictions outside git for the outer-fold bootstrap (no IDs).
    oof_path = os.path.join(OOF_DIR, f"rep{rep:02d}.npz")
    tmp_oof = oof_path + ".tmp.npz"
    np.savez(
        tmp_oof,
        stack7=oof[STACK7].astype(np.float32),
        stack6=oof[STACK6].astype(np.float32),
        baseline=oof[BASELINE_KEY].astype(np.float32),
        y=y.astype(np.float32),
    )
    os.replace(tmp_oof, oof_path)

    print(
        f"[exp17] rep {rep+1:02d}/{REPS} seed={seed} "
        f"base={metrics[BASELINE_KEY]['r']:.4f} "
        f"six={metrics[STACK6]['r']:.4f} seven={metrics[STACK7]['r']:.4f} "
        f"({time.time()-t0:.1f}s)",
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
    design, splits, seed_check = load_exp17_design_and_splits()
    _G["design"] = design
    _G["splits"] = splits
    print(
        f"exp17 freshseeds: n={design['data']['n']} fresh_base={seed_check['fresh17_seed_base']} "
        f"first={FRESH17_SEEDS[0]} last={FRESH17_SEEDS[-1]} "
        f"overlap_original={seed_check['overlap_with_original']} "
        f"overlap_exp14fresh={seed_check['overlap_with_exp14_fresh']} "
        f"rest={design['data']['rest_edges']} reps={REPS}",
        flush=True,
    )
    if args.dry_run_folds:
        r = run_one_rep((0, FRESH17_SEEDS[0]), dry_folds=args.dry_run_folds)
        print(json.dumps({"runtime_s": r["runtime_s"], "folds": r["folds"]}, indent=2), flush=True)
        return
    jobs = []
    for r in range(REPS):
        part = os.path.join(PARTS_DIR, f"rep{r:02d}.json")
        oof_path = os.path.join(OOF_DIR, f"rep{r:02d}.npz")
        if os.path.exists(part) and os.path.exists(oof_path) and not args.force:
            continue
        jobs.append((r, FRESH17_SEEDS[r]))
    print(f"jobs={len(jobs)} workers={args.workers}", flush=True)
    if not jobs:
        print("all parts and OOF files exist", flush=True)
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
    print(f"DONE exp17 freshseeds jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
