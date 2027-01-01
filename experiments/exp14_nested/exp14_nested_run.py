"""Experiment 14: nested validation of the lean contrast set.

For each outer fold (outer training rows only):
  1. Build the full 86-contrast Gram and inner 4-fold subject-unique CV.
  2. Compute inner-OOF r for the full model and for each leave-one-contrast-out
     model (86 refits, same inner folds, own inner-selected alpha).
  3. Apply the exp13 carrier rule: keep a contrast if removing it lowers inner
     OOF r (delta_removed_minus_full < 0). The outer test fold never enters this
     step.
  4. Fit the lean ridge on the selected contrasts with inner alpha tuning and
     predict the outer test fold.
  5. Fit a rest-only ridge score on the exp8/exp12 Glasser-360 rest block with
     the same outer fold and covariates, and form an NNLS stack of the nested
     lean task score and the rest block score (weights/intercept learned on
     inner-OOF scores only). No motion_rest is used; covariates are age, sex
     and the seven task motions, matching exp11-13.

Runs the same procedure on the original 20 exp13 split seeds and on 20 fresh
family-batch-grouped split seeds. Saves one aggregate part per rep in
~/hcp_cache/exp14_nested/parts so the run is resumable.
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
from exp14_nested_common import (  # noqa: E402
    ALL_CONTRASTS, EXP13_CARRIER_INDICES, EXP14_CACHE, FRESH_SEED_BASE, INNER,
    N_CONTRASTS, N_FEATURES, N_PARCELS, OLD_SEED_BASE, REPS, REST_EDGES, SEED,
    TASKS, fit_gram_single, fit_inner_single, fit_nnls_stack, gram_sum_blocks,
    load_exp13_cohort, load_family_batches, load_nested_data, make_family_folds,
    make_seed_splits, metrics_from_oof, pearson, prep_flat, prepare_outer,
)

PARTS_DIR = os.path.join(EXP14_CACHE, "parts")
os.makedirs(PARTS_DIR, exist_ok=True)
_G = {}


def run_one_rep(job, dry_folds=None):
    split_set, rep, seed = job
    data = _G["data"]
    folds = _G["splits"][split_set][rep]
    if dry_folds:
        folds = folds[:dry_folds]
    n = data["n"]
    y = data["cohort"]["y"]
    subjects = data["cohort"]["subjects"]
    cov = data["cohort"]["cov"]
    Xflat = data["X"]
    rest_all = data["rest"]
    sel7 = data["sel7"]
    oof_base = np.full(n, np.nan)
    oof_lean = np.full(n, np.nan)
    oof_stack = np.full(n, np.nan)
    thresholds = np.zeros(n)
    per_fold = []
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
        Xtr, Xte = prep_flat(Xflat, tr, te, pinv, Dtr32, Dte32)

        # Nested selection on outer-training rows only.
        Xtr3 = Xtr.reshape(len(tr), N_CONTRASTS, N_PARCELS)
        Xte3 = Xte.reshape(len(te), N_CONTRASTS, N_PARCELS)
        Gtot = (Xtr @ Xtr.T).astype(np.float64)
        full_inner = fit_inner_single(Gtot, yres, inner)
        r_full = pearson(full_inner["inner_pred"] + cov_tr_part, y[tr])
        selected = []
        for ci in range(N_CONTRASTS):
            a = Xtr3[:, ci, :]
            Gc = (a @ a.T).astype(np.float64)
            inner_fit = fit_inner_single(Gtot - Gc, yres, inner)
            r_minus = pearson(inner_fit["inner_pred"] + cov_tr_part, y[tr])
            if (r_minus - r_full) < 0.0:
                selected.append(ci)

        Gbase, Kbase = gram_sum_blocks(Xtr, Xte, sel7)
        if selected:
            Gsel, Ksel = gram_sum_blocks(Xtr, Xte, selected)
        else:
            Gsel = Ksel = None
        del Xtr, Xte, Xtr3, Xte3

        fbase = fit_gram_single(Gbase, Kbase, yres, inner)
        oof_base[te] = fbase["te_centered"] + cov_te_part
        if selected:
            flean = fit_gram_single(Gsel, Ksel, yres, inner)
            lean_te = flean["te_centered"] + cov_te_part
            lean_in = flean["inner_pred"] + cov_tr_part
            alpha_lean = flean["best_alpha"]
        else:
            lean_te = cov_te_part.copy()
            lean_in = cov_tr_part.copy()
            alpha_lean = None
        oof_lean[te] = lean_te

        # Rest-only ridge score on the same outer fold and covariates.
        Rtr, Rte = prep_flat(rest_all, tr, te, pinv, Dtr32, Dte32)
        Gr = (Rtr @ Rtr.T).astype(np.float64)
        Kr = (Rte @ Rtr.T).astype(np.float64)
        del Rtr, Rte
        frest = fit_gram_single(Gr, Kr, yres, inner)
        rest_te = frest["te_centered"] + cov_te_part
        rest_in = frest["inner_pred"] + cov_tr_part
        P_in = np.column_stack([lean_in, rest_in])
        P_te = np.column_stack([lean_te, rest_te])
        pred_stack, w_stack, b_stack = fit_nnls_stack(P_in, y[tr], P_te)
        oof_stack[te] = pred_stack
        thresholds[te] = float(np.median(y[tr]))
        per_fold.append({
            "fold": fi,
            "n_selected": int(len(selected)),
            "selected_indices": [int(v) for v in selected],
            "alpha_baseline": float(fbase["best_alpha"]),
            "alpha_lean": float(alpha_lean) if alpha_lean is not None else None,
            "alpha_rest": float(frest["best_alpha"]),
            "stack_weights": [float(w_stack[0]), float(w_stack[1])],
            "stack_intercept": float(b_stack),
        })

    if dry_folds:
        print(f"[dry] {dry_folds} folds in {time.time()-t0:.1f}s", flush=True)
        return {"split_set": split_set, "rep": int(rep), "seed": int(seed), "runtime_s": round(time.time()-t0, 1), "metrics": {}, "folds": per_fold}
    metrics = {}
    for name, oof in [
        ("baseline_exp11_7", oof_base),
        ("nested_lean", oof_lean),
        ("nnls_nested_lean_plus_rest", oof_stack),
    ]:
        if np.isnan(oof).any():
            raise RuntimeError(f"NaN OOF for {name}")
        mm = metrics_from_oof(oof, y, thresholds)
        mm["rep"] = int(rep)
        metrics[name] = mm
    print(
        f"[nested] {split_set} rep {rep+1:02d}/{REPS} base={metrics['baseline_exp11_7']['r']:.4f} "
        f"lean={metrics['nested_lean']['r']:.4f} stack={metrics['nnls_nested_lean_plus_rest']['r']:.4f} "
        f"nsel_med={int(np.median([f['n_selected'] for f in per_fold]))} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "split_set": split_set, "rep": int(rep), "seed": int(seed),
        "runtime_s": round(time.time() - t0, 1),
        "metrics": metrics, "folds": per_fold,
    }


def load_design():
    data = load_nested_data()
    batch_map = load_family_batches()
    seeds = make_seed_splits(data["cohort"]["subjects"], batch_map)
    return data, seeds


def dry_run_folds(n_folds: int):
    data, seeds = load_design()
    _G["data"] = data
    _G["splits"] = {"original": seeds["old_splits"], "fresh": seeds["fresh_splits"]}
    job = ("original", 0, seeds["old_seeds"][0])
    r = run_one_rep(job, dry_folds=n_folds)
    print(json.dumps({"folds": n_folds, "runtime_s": r["runtime_s"], "n_selected": [f["n_selected"] for f in r["folds"]]}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", choices=["both", "original", "fresh"], default="both")
    ap.add_argument("--dry-run-folds", type=int, default=0)
    args = ap.parse_args()
    if args.dry_run_folds:
        dry_run_folds(args.dry_run_folds)
        return
    data, seeds = load_design()
    _G["data"] = data
    _G["splits"] = {"original": seeds["old_splits"], "fresh": seeds["fresh_splits"]}
    jobs = []
    for split_set, seed_list in [("original", seeds["old_seeds"]), ("fresh", seeds["fresh_seeds"])]:
        if args.only != "both" and args.only != split_set:
            continue
        for r, s in enumerate(seed_list):
            part = os.path.join(PARTS_DIR, f"{split_set}_rep{r:02d}.json")
            if os.path.exists(part) and not args.force:
                continue
            jobs.append((split_set, r, s))
    print(
        f"exp14 nested: n={data['n']} p={data['p']} rest_edges={data['rest_edges']} "
        f"jobs={len(jobs)} workers={args.workers} seeds_old={seeds['old_seeds'][0]}..{seeds['old_seeds'][-1]} "
        f"seeds_fresh={seeds['fresh_seeds'][0]}..{seeds['fresh_seeds'][-1]}",
        flush=True,
    )
    if not jobs:
        print("all requested parts exist", flush=True)
        return
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        done = 0
        for r in pool.imap_unordered(run_one_rep, jobs):
            part = os.path.join(PARTS_DIR, f"{r['split_set']}_rep{r['rep']:02d}.json")
            tmp = part + ".tmp"
            with open(tmp, "w") as f:
                json.dump(r, f, indent=2)
            os.replace(tmp, part)
            done += 1
            print(f"  saved {r['split_set']} rep {r['rep']+1:02d} ({done}/{len(jobs)}, elapsed {(time.time()-t0)/60:.1f}m)", flush=True)
    print(f"DONE exp14 nested jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
