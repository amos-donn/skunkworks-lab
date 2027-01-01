"""Experiment 21 runner: structural and diffusion blocks on top of the record.

Same 960 HCP Young Adult subjects, target, covariates and same 20 fresh exp17
family-batch-grouped split designs as Experiments 17 and 20.  Every outer fold
rebuilds:
  - five Schaefer task scale ridge scores;
  - exact-S3 Schaefer-200 rest block score (Experiment 20 record input);
  - 86-contrast Schaefer-1000 ridge score;
  - four fixed Glasser-360 structural block ridge scores (thickness, area,
    myelin, subcortical volumes), each learned on outer training rows only;
  - diffusion connectome block ridge score (native Glasser-360, 64,620 edges,
    missing rows median-imputed inside the outer training fold only);
  - the seven-input record stack and candidate stacks adding one block at a
    time, all four structural blocks, and all four plus diffusion.
All stack NNLS weights are learned on inner-OOF base scores of outer-training
rows only, exactly as Experiments 17 and 20.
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
from exp21_blocks_common import (  # noqa: E402
    ADD_KEYS, ALL_KEY, BASELINE_KEY, CANDIDATE_KEYS, DIFF_KEY, FRESH17_SEEDS,
    FULL86_KEY, MODEL_NAMES, NEW_BLOCK_KEYS, OOF_DIR, PARTS_DIR, RECORD_INPUTS,
    RECORD_KEY, REPS, REST_EXACT_KEY, SCALES, SCALE_SCORE_KEYS, STRUCT_ALL_KEY,
    STRUCT_BLOCKS, STRUCT_KEYS, STACK_INPUTS, fit_block_features,
    fit_nnls_stack, load_diffusion_aligned, load_exp21_design, load_family_batches,
    metrics_from_oof, prep_flat, prepare_outer, fit_gram_single, build_fresh17_splits,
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
    d = _G["design"]
    cohort = d["cohort"]
    scale_designs = d["scale_designs"]
    folds = _G["splits"][rep]
    if dry_folds:
        folds = folds[:dry_folds]
    n = cohort["n"]
    y = cohort["y"]
    subjects = cohort["subjects"]
    cov = cohort["cov"]
    Xflat = d["X"]
    rest_exact = d["rest_exact"]
    structural = d["structural"]
    diffusion = d["diffusion"]
    diff_valid = d["diffusion_valid"]
    oof = {m: np.full(n, np.nan) for m in MODEL_NAMES}
    thresholds = np.zeros(n)
    fold_infos = []
    t0 = time.time()
    for fold_idx, te in enumerate(folds):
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
        alphas = {}

        # Seven record base components: five scales, exact rest, full86.
        base_in = {}
        base_te = {}
        for res in SCALES:
            Xtr, Xte = prep_flat(scale_designs[res], tr, te, pinv, Dtr32, Dte32)
            G = (Xtr @ Xtr.T).astype(np.float64)
            K = (Xte @ Xtr.T).astype(np.float64)
            del Xtr, Xte
            fit = fit_gram_single(G, K, yres, inner)
            del G, K
            key = SCALE_SCORE_KEYS[res]
            base_in[key] = fit["inner_pred"] + cov_tr_part
            base_te[key] = fit["te_centered"] + cov_te_part
            oof[key][te] = base_te[key]
            alphas[f"schaefer{res}"] = float(fit["best_alpha"])
            del fit

        ri, rt, a = fit_block_features(rest_exact, tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part)
        base_in[REST_EXACT_KEY] = ri
        base_te[REST_EXACT_KEY] = rt
        oof[REST_EXACT_KEY][te] = rt
        alphas["rest_exact_s3_schaefer200"] = a

        fi, ft, a = fit_block_features(Xflat, tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part)
        base_in[FULL86_KEY] = fi
        base_te[FULL86_KEY] = ft
        oof[FULL86_KEY][te] = ft
        alphas["full86"] = a

        # New structural blocks.
        for b in STRUCT_BLOCKS:
            bi, bt, a = fit_block_features(structural[b], tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part)
            key = STRUCT_KEYS[b]
            base_in[key] = bi
            base_te[key] = bt
            oof[key][te] = bt
            alphas[f"structural_{b}"] = a

        # Diffusion block with training-fold median imputation for missing rows.
        di, dt, a = fit_block_features(diffusion, tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part, valid=diff_valid)
        base_in[DIFF_KEY] = di
        base_te[DIFF_KEY] = dt
        oof[DIFF_KEY][te] = dt
        alphas["diffusion_connectome"] = a

        ytr = y[tr]
        record_cols = [SCALE_SCORE_KEYS[r] for r in SCALES] + [REST_EXACT_KEY, FULL86_KEY]
        P_in = np.column_stack([base_in[c] for c in record_cols])
        P_te = np.column_stack([base_te[c] for c in record_cols])
        pred, w, b0 = fit_nnls_stack(P_in, ytr, P_te)
        oof[RECORD_KEY][te] = pred
        fold_weights = {RECORD_KEY: _weights_dict(STACK_INPUTS[RECORD_KEY], w, b0)}

        # Candidate stacks: record + each new block one at a time, all structural, all blocks.
        def add_candidate(key, extra_keys):
            cols_in = [base_in[c] for c in record_cols] + [base_in[c] for c in extra_keys]
            cols_te = [base_te[c] for c in record_cols] + [base_te[c] for c in extra_keys]
            pin = np.column_stack(cols_in)
            pte = np.column_stack(cols_te)
            p, ww, bb = fit_nnls_stack(pin, ytr, pte)
            oof[key][te] = p
            fold_weights[key] = _weights_dict(STACK_INPUTS[key], ww, bb)

        add_candidate(ADD_KEYS["thickness"], [STRUCT_KEYS["thickness"]])
        add_candidate(ADD_KEYS["area"], [STRUCT_KEYS["area"]])
        add_candidate(ADD_KEYS["myelin"], [STRUCT_KEYS["myelin"]])
        add_candidate(ADD_KEYS["subcortical"], [STRUCT_KEYS["subcortical"]])
        add_candidate(ADD_KEYS["diffusion"], [DIFF_KEY])
        add_candidate(STRUCT_ALL_KEY, [STRUCT_KEYS[b] for b in STRUCT_BLOCKS])
        add_candidate(ALL_KEY, [STRUCT_KEYS[b] for b in STRUCT_BLOCKS] + [DIFF_KEY])

        thresholds[te] = float(np.median(ytr))
        fold_infos.append({
            "fold": int(fold_idx),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "alphas": alphas,
            "stacks": fold_weights,
        })
        del base_in, base_te

    if dry_folds:
        print(f"[exp21 dry] {dry_folds} folds in {time.time()-t0:.1f}s", flush=True)
        return {
            "rep": int(rep), "seed": int(seed), "runtime_s": round(time.time() - t0, 1),
            "metrics": {}, "folds": fold_infos,
        }

    metrics = {}
    for m in MODEL_NAMES:
        if np.isnan(oof[m]).any():
            raise RuntimeError(f"NaN OOF for {m}")
        mm = metrics_from_oof(oof[m], y, thresholds)
        mm["rep"] = int(rep)
        metrics[m] = mm

    oof_path = os.path.join(OOF_DIR, f"rep{rep:02d}.npz")
    tmp_oof = oof_path + ".tmp.npz"
    np.savez(
        tmp_oof,
        record7=oof[RECORD_KEY].astype(np.float32),
        add_thickness8=oof[ADD_KEYS["thickness"]].astype(np.float32),
        add_area8=oof[ADD_KEYS["area"]].astype(np.float32),
        add_myelin8=oof[ADD_KEYS["myelin"]].astype(np.float32),
        add_subcortical8=oof[ADD_KEYS["subcortical"]].astype(np.float32),
        add_diffusion8=oof[ADD_KEYS["diffusion"]].astype(np.float32),
        all_structural11=oof[STRUCT_ALL_KEY].astype(np.float32),
        all_blocks12=oof[ALL_KEY].astype(np.float32),
        block_thickness=oof[STRUCT_KEYS["thickness"]].astype(np.float32),
        block_area=oof[STRUCT_KEYS["area"]].astype(np.float32),
        block_myelin=oof[STRUCT_KEYS["myelin"]].astype(np.float32),
        block_subcortical=oof[STRUCT_KEYS["subcortical"]].astype(np.float32),
        block_diffusion=oof[DIFF_KEY].astype(np.float32),
        task_baseline=oof[BASELINE_KEY].astype(np.float32),
        full86=oof[FULL86_KEY].astype(np.float32),
        rest_exact=oof[REST_EXACT_KEY].astype(np.float32),
        scale100=oof[SCALE_SCORE_KEYS[100]].astype(np.float32),
        scale200=oof[SCALE_SCORE_KEYS[200]].astype(np.float32),
        scale400=oof[SCALE_SCORE_KEYS[400]].astype(np.float32),
        scale600=oof[SCALE_SCORE_KEYS[600]].astype(np.float32),
        scale1000=oof[SCALE_SCORE_KEYS[1000]].astype(np.float32),
        y=y.astype(np.float32),
    )
    os.replace(tmp_oof, oof_path)

    print(
        f"[exp21] rep {rep+1:02d}/{REPS} seed={seed} "
        f"record={metrics[RECORD_KEY]['r']:.4f} "
        f"thk={metrics[ADD_KEYS['thickness']]['r']:.4f} "
        f"area={metrics[ADD_KEYS['area']]['r']:.4f} "
        f"mye={metrics[ADD_KEYS['myelin']]['r']:.4f} "
        f"sub={metrics[ADD_KEYS['subcortical']]['r']:.4f} "
        f"diff={metrics[ADD_KEYS['diffusion']]['r']:.4f} "
        f"structAll={metrics[STRUCT_ALL_KEY]['r']:.4f} "
        f"all={metrics[ALL_KEY]['r']:.4f} "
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
    ap.add_argument("--reps", type=int, default=0)
    args = ap.parse_args()
    design = load_exp21_design()
    cohort = design["cohort"]
    subjects = cohort["subjects"]
    batch_map = load_family_batches()
    splits, seed_check = build_fresh17_splits(subjects, batch_map)
    _G["design"] = design
    _G["splits"] = splits
    print(
        f"exp21 blocks: n={design['n']} fresh_base={seed_check['fresh17_seed_base']} "
        f"first={FRESH17_SEEDS[0]} last={FRESH17_SEEDS[-1]} "
        f"overlap_original={seed_check['overlap_with_original']} "
        f"overlap_exp14fresh={seed_check['overlap_with_exp14_fresh']} "
        f"design_check={design['design_check_schaefer1000_vs_exp13_selected7_max_abs']:.6g} "
        f"struct={ {b: design['structural'][b].shape[1] for b in STRUCT_BLOCKS} } "
        f"diffusion_edges={design['diffusion'].shape[1]} "
        f"diffusion_available={int(design['diffusion_valid'].sum())}/960 missing={design['diffusion_missing_subjects']} "
        f"reps={REPS}",
        flush=True,
    )
    if args.dry_run_folds:
        r = run_one_rep((0, FRESH17_SEEDS[0]), dry_folds=args.dry_run_folds)
        print(json.dumps({"runtime_s": r["runtime_s"], "folds": r["folds"]}, indent=2), flush=True)
        return
    jobs = []
    limit = args.reps if args.reps > 0 else REPS
    for r in range(limit):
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
    print(f"DONE exp21 jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
