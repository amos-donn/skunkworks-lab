"""Experiment 20 runner: corrected-rest rerun and exact-S3 rest swap.

For each of the same 20 fresh exp17 split designs (base 20270103 + 1000*r,
10 family-batch-grouped folds), rebuild once per outer fold:
  - five Schaefer task scale scores (100/200/400/600/1000 parcels);
  - the 86-contrast Schaefer-1000 ridge score;
  - corrected Glasser-360 rest block score from the fixed parcel_matrix();
  - exact-S3 Schaefer-200 rest block score from the same S3 rest runs;
  - literal fixed-CSV rest score (exp13 rep-0 rest_only_score, join on Subject).

Stacks:
  part 1: five scales + corrected Glasser rest (six) and + full86 (seven).
  part 2 primary: five scales + exact-S3 rest (six) and + full86 (seven).
  part 2 sensitivity: five scales + fixed CSV rest (six) and + full86 (seven).
All climate exactly mirrors exp17: outer-training residualisation and
standardisation, inner 4-fold alpha tuning, NNLS learned on inner-OOF base
scores in the outer-training fold only.  Parts and OOF arrays stay outside git.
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
from exp20_common import (  # noqa: E402
    BASELINE_KEY, FRESH17_SEEDS, FULL86_KEY, MODEL_NAMES, OOF_DIR, PARTS_DIR,
    REPS, REST_CSV_KEY, REST_EXACT_KEY, REST_GLA_KEY, SCALES,
    SCALE_SCORE_KEYS, STACK6_CSV, STACK6_EXACT, STACK6_GLA, STACK7_CSV,
    STACK7_EXACT, STACK7_GLA, STACK_INPUTS, load_exact_rest, load_exp20_design,
    load_family_batches, load_glasser_rest, load_rest_csv, fit_nnls_stack,
    metrics_from_oof, paired_compare, prep_flat, prepare_outer, fit_gram_single,
)
from exp16_multiatlas_common import MODEL_NAMES as EXP16_MODEL_NAMES  # noqa: E402
from exp17_freshseeds_common import build_fresh17_splits  # noqa: E402

_G = {}


def _weights_dict(inputs, weights, intercept):
    return {
        "inputs": list(inputs),
        "weights": [float(x) for x in weights],
        "weights_by_input": {name: float(w) for name, w in zip(inputs, weights)},
        "intercept": float(intercept),
        "sum_weights": float(np.sum(weights)),
    }


def _fit_rest(rest_flat, tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part):
    Xtr, Xte = prep_flat(rest_flat, tr, te, pinv, Dtr32, Dte32)
    G = (Xtr @ Xtr.T).astype(np.float64)
    K = (Xte @ Xtr.T).astype(np.float64)
    del Xtr, Xte
    fit = fit_gram_single(G, K, yres, inner)
    del G, K
    return fit["inner_pred"] + cov_tr_part, fit["te_centered"] + cov_te_part, float(fit["best_alpha"])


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
    rest_gla = _G["rest_gla"]
    rest_exact = _G["rest_exact"]
    rest_csv = _G["rest_csv"]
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

        gla_in, gla_te, a_gla = _fit_rest(rest_gla, tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part)
        oof[REST_GLA_KEY][te] = gla_te
        alphas["rest_glasser_corrected"] = a_gla
        exact_in, exact_te, a_exact = _fit_rest(rest_exact, tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part)
        oof[REST_EXACT_KEY][te] = exact_te
        alphas["rest_exact_s3_schaefer200"] = a_exact
        # literal fixed rep-0 CSV rest input (sensitivity only; not fresh OOF)
        csv_in = rest_csv[tr].astype(np.float64)
        csv_te = rest_csv[te].astype(np.float64)
        oof[REST_CSV_KEY][te] = csv_te

        Xtr, Xte = prep_flat(Xflat, tr, te, pinv, Dtr32, Dte32)
        G86 = (Xtr @ Xtr.T).astype(np.float64)
        K86 = (Xte @ Xtr.T).astype(np.float64)
        del Xtr, Xte
        ffull = fit_gram_single(G86, K86, yres, inner)
        del G86, K86
        full_in = ffull["inner_pred"] + cov_tr_part
        full_te = ffull["te_centered"] + cov_te_part
        oof[FULL86_KEY][te] = full_te
        alphas["full86"] = float(ffull["best_alpha"])
        del ffull

        ytr = y[tr]

        def add_stack(key6, key7, rest_i, rest_t, tags):
            P_in = np.column_stack([scale_in[r] for r in SCALES] + [rest_i])
            P_te = np.column_stack([scale_te[r] for r in SCALES] + [rest_t])
            pred, w, b = fit_nnls_stack(P_in, ytr, P_te)
            oof[key6][te] = pred
            P_in7 = np.column_stack([scale_in[r] for r in SCALES] + [rest_i, full_in])
            P_te7 = np.column_stack([scale_te[r] for r in SCALES] + [rest_t, full_te])
            pred7, w7, b7 = fit_nnls_stack(P_in7, ytr, P_te7)
            oof[key7][te] = pred7
            return (
                _weights_dict(STACK_INPUTS[tags + "6"], w, b),
                _weights_dict(STACK_INPUTS[tags + "7"], w7, b7),
            )

        wg6, wg7 = add_stack(STACK6_GLA, STACK7_GLA, gla_in, gla_te, "gla")
        we6, we7 = add_stack(STACK6_EXACT, STACK7_EXACT, exact_in, exact_te, "exact")
        wc6, wc7 = add_stack(STACK6_CSV, STACK7_CSV, csv_in, csv_te, "csv")

        thresholds[te] = float(np.median(ytr))
        fold_infos.append({
            "fold": fi,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "alphas": alphas,
            "part1_stack_scales_corrected_rest": wg6,
            "part1_stack_scales_corrected_rest_full86": wg7,
            "part2_stack_scales_exact_s3_rest": we6,
            "part2_stack_scales_exact_s3_rest_full86": we7,
            "part2_sens_stack_scales_fixed_csv_rest": wc6,
            "part2_sens_stack_scales_fixed_csv_rest_full86": wc7,
        })
        del scale_in, scale_te, gla_in, gla_te, exact_in, exact_te, full_in, full_te

    if dry_folds:
        print(f"[exp20 dry] {dry_folds} folds in {time.time()-t0:.1f}s", flush=True)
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
        part1_stack7=oof[STACK7_GLA].astype(np.float32),
        part1_stack6=oof[STACK6_GLA].astype(np.float32),
        part2_stack7=oof[STACK7_EXACT].astype(np.float32),
        part2_stack6=oof[STACK6_EXACT].astype(np.float32),
        part2_sens_stack7=oof[STACK7_CSV].astype(np.float32),
        part2_sens_stack6=oof[STACK6_CSV].astype(np.float32),
        baseline=oof[BASELINE_KEY].astype(np.float32),
        y=y.astype(np.float32),
    )
    os.replace(tmp_oof, oof_path)

    print(
        f"[exp20] rep {rep+1:02d}/{REPS} seed={seed} "
        f"base={metrics[BASELINE_KEY]['r']:.4f} "
        f"p1_6={metrics[STACK6_GLA]['r']:.4f} p1_7={metrics[STACK7_GLA]['r']:.4f} "
        f"p2_6={metrics[STACK6_EXACT]['r']:.4f} p2_7={metrics[STACK7_EXACT]['r']:.4f} "
        f"csv7={metrics[STACK7_CSV]['r']:.4f} ({time.time()-t0:.1f}s)",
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
    ap.add_argument("--reps", type=int, default=0, help="only first N reps (testing)")
    args = ap.parse_args()
    design = load_exp20_design()
    cohort = design["cohort"]
    subjects = cohort["subjects"]
    batch_map = load_family_batches()
    splits, seed_check = build_fresh17_splits(subjects, batch_map)
    rest_gla = load_glasser_rest(rowz=True)
    rest_exact = load_exact_rest(rowz=True)
    rest_csv, _ = load_rest_csv(subjects)
    _G["design"] = design
    _G["splits"] = splits
    _G["rest_gla"] = rest_gla
    _G["rest_exact"] = rest_exact
    _G["rest_csv"] = rest_csv
    print(
        f"exp20: n={cohort['n']} fresh_base={seed_check['fresh17_seed_base']} "
        f"first={FRESH17_SEEDS[0]} last={FRESH17_SEEDS[-1]} "
        f"overlap_original={seed_check['overlap_with_original']} "
        f"overlap_exp14fresh={seed_check['overlap_with_exp14_fresh']} "
        f"design_check={design['design_check_schaefer1000_vs_exp13_selected7_max_abs']:.6g} "
        f"gla_edges={rest_gla.shape[1]} exact_edges={rest_exact.shape[1]} reps={REPS}",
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
    print(f"DONE exp20 jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
