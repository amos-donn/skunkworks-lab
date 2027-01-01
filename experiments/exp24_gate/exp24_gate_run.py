"""Experiment 24 runner: subject-similarity gating and CPM node-strength input.

Same exact 960-subject cohort, features and 20 fresh family-batch-grouped split
designs as the 0.6802 exp20 stack.  Per outer fold:
  - rebuild five scale scores, exact-S3 rest 200 score and 86-contrast score;
  - NNLS stack7 on inner-OOF base scores;
  - gating: local weighted ridge experts on [seven base scores + stack7],
    connectivity = exact-S3 Schaefer-200 rest FC, width tuned on inner folds;
  - CPM: positive/negative edge selection at 200+400 rest edges (p<0.01,
    outer-training only), per-subject node-strength vectors, nested ridge
    score; stack8 = stack7 inputs + this CPM score.
Parts and OOF arrays stay in ~/hcp_cache/exp24_gate (outside git).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task", "exp24_gate",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))
sys.path.insert(0, str(_HERE))

from exp13_contrasts_common import (  # noqa: E402
    fit_gram_single, fit_nnls_stack, metrics_from_oof, prep_flat, prepare_outer,
)
from exp24_gate_common import (  # noqa: E402
    BASE_KEYS, CPM_FEATURE_NAMES, CPM_EDGE_P, CPM_KEY, EXP20_RECORD_KEY,
    FRESH17_SEEDS, FULL86_SCORE_KEY, GATING_EXPERTS, GATING_FEATURES,
    GATING_KEY, GATING_RIDGE_ALPHA, GATING_WIDTH_MULTS, MODEL_KEYS, N_FOLDS,
    N_INNER, OOF_DIR, PARTS_DIR, PREPARE_META, RECORD_BEFORE, REST_SCORE_KEY,
    REST400_RAW, REST400_ROWZ, REPS, SCALES, SCALE_SCORE_KEYS, STACK7_INPUTS,
    STACK7_KEY, STACK8_INPUTS, STACK8_KEY, connectivity_dist2, cpm_fold,
    load_baseline_parts, load_design, save_json, tune_and_fit_gating,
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


def _ridge_flat(X_flat, tr, te, pinv, Dtr32, Dte32, yres, inner,
                cov_tr_part, cov_te_part):
    Xtr, Xte = prep_flat(X_flat, tr, te, pinv, Dtr32, Dte32)
    G = (Xtr @ Xtr.T).astype(np.float64)
    K = (Xte @ Xtr.T).astype(np.float64)
    del Xtr, Xte
    fit = fit_gram_single(G, K, yres, inner)
    del G, K
    return (
        fit["inner_pred"] + cov_tr_part,
        fit["te_centered"] + cov_te_part,
        float(fit["best_alpha"]),
    )


def run_one_rep(job):
    rep, seed = job
    d = _G["design"]
    cohort = _G["cohort"]
    scale_designs = d["scale_designs"]
    Xflat = d["X"]
    folds = _G["splits"][rep]
    dry_folds = int(_G.get("dry_folds", 0))
    if dry_folds:
        folds = folds[:dry_folds]
    n = cohort["n"]
    y = cohort["y"].astype(np.float64)
    subjects = cohort["subjects"]
    cov = cohort["cov"]
    rest200 = _G["rest200"]
    rest400 = _G["rest400"]
    dist2 = _G["dist2"]
    med_d = float(_G["med_d"])
    baseline_r = _G["exp20_r"][rep]
    oof = {m: np.full(n, np.nan) for m in MODEL_KEYS}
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

        scale_in, scale_te, alphas = {}, {}, {}
        for res in SCALES:
            cin, cte, alpha = _ridge_flat(
                scale_designs[res], tr, te, pinv, Dtr32, Dte32, yres, inner,
                cov_tr_part, cov_te_part,
            )
            key = SCALE_SCORE_KEYS[res]
            scale_in[res] = cin
            scale_te[res] = cte
            oof[key][te] = cte
            alphas[f"schaefer{res}"] = float(alpha)
            del cin, cte

        rest_in, rest_te, a_rest = _ridge_flat(
            rest200, tr, te, pinv, Dtr32, Dte32, yres, inner,
            cov_tr_part, cov_te_part,
        )
        oof[REST_SCORE_KEY][te] = rest_te
        alphas["rest_exact_s3_schaefer200"] = float(a_rest)

        full_in, full_te, a_full = _ridge_flat(
            Xflat, tr, te, pinv, Dtr32, Dte32, yres, inner,
            cov_tr_part, cov_te_part,
        )
        oof[FULL86_SCORE_KEY][te] = full_te
        alphas["full86"] = float(a_full)

        ytr = y[tr]
        P7_in = np.column_stack([scale_in[r] for r in SCALES] + [rest_in, full_in])
        P7_te = np.column_stack([scale_te[r] for r in SCALES] + [rest_te, full_te])
        stack7_te, w7, b7 = fit_nnls_stack(P7_in, ytr, P7_te)
        stack7_in = P7_in @ w7 + b7
        oof[STACK7_KEY][te] = stack7_te

        # Change 1: subject-similarity gating on stack7 + seven inputs.
        Ztr = np.column_stack([P7_in, stack7_in])
        Zte = np.column_stack([P7_te, stack7_te])
        gate_te, gate_info = tune_and_fit_gating(
            Ztr, Zte, ytr, tr, te, dist2, med_d, inner,
            n_experts=GATING_EXPERTS,
        )
        oof[GATING_KEY][te] = gate_te

        # Change 2: CPM-style edge selection at 200+400, node-strength score.
        cpm_in, cpm_te, cpm_info = cpm_fold(
            rest200, rest400, tr, te, cov, y, subjects, inner,
        )
        oof[CPM_KEY][te] = cpm_te

        P8_in = np.column_stack([P7_in, cpm_in])
        P8_te = np.column_stack([P7_te, cpm_te])
        stack8_te, w8, b8 = fit_nnls_stack(P8_in, ytr, P8_te)
        oof[STACK8_KEY][te] = stack8_te

        thresholds[te] = float(np.median(ytr))
        fold_infos.append({
            "fold": int(fi),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "alphas": alphas,
            "stack7": _weights_dict(STACK7_INPUTS, w7, b7),
            "gating": gate_info,
            "cpm": cpm_info,
            "stack8": _weights_dict(STACK8_INPUTS, w8, b8),
        })
        del (
            scale_in, scale_te, rest_in, rest_te, full_in, full_te, P7_in, P7_te,
            P8_in, P8_te, Ztr, Zte, stack7_in, gate_te, cpm_in, cpm_te,
        )

    if dry_folds:
        print(
            f"[exp24 dry] rep={rep} fold_time={(time.time()-t0)/max(dry_folds,1):.1f}s "
            f"gating_width={fold_infos[0]['gating']['chosen_width_multiplier']} "
            f"gate_eff_n={fold_infos[0]['gating']['gate_effective_n_test_median']:.1f} "
            f"cpm_pos200={fold_infos[0]['cpm']['selection_outer']['schaefer200']['n_positive']} "
            f"cpm_neg400={fold_infos[0]['cpm']['selection_outer']['schaefer400']['n_negative']} "
            f"cpm_alpha={fold_infos[0]['cpm']['ridge_alpha']:.4g}",
            flush=True,
        )
        return {
            "rep": int(rep), "seed": int(seed), "dry": True,
            "runtime_s": round(time.time() - t0, 1), "folds": fold_infos,
        }

    metrics = {}
    for m in MODEL_KEYS:
        if np.isnan(oof[m]).any():
            raise RuntimeError(f"NaN OOF for {m}")
        mm = metrics_from_oof(oof[m], y, thresholds)
        mm["rep"] = int(rep)
        metrics[m] = mm

    oof_path = os.path.join(OOF_DIR, f"rep{rep:02d}.npz")
    tmp = oof_path + ".tmp.npz"
    np.savez(
        tmp,
        y=y.astype(np.float32),
        thresholds=thresholds.astype(np.float32),
        **{m: oof[m].astype(np.float32) for m in MODEL_KEYS},
    )
    os.replace(tmp, oof_path)

    width = float(np.median([f["gating"]["chosen_width_multiplier"] for f in fold_infos]))
    wcpm = [f["stack8"]["weights_by_input"]["cpm_node_strength"] for f in fold_infos]
    print(
        f"[exp24] rep {rep+1:02d}/{REPS} seed={seed} "
        f"stack7={metrics[STACK7_KEY]['r']:.4f} (exp20 {baseline_r:.4f}) "
        f"gating={metrics[GATING_KEY]['r']:.4f} cpm={metrics[CPM_KEY]['r']:.4f} "
        f"stack8={metrics[STACK8_KEY]['r']:.4f} width={width:.2f}x "
        f"cpm_w_med={np.median(wcpm):.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "rep": int(rep), "seed": int(seed),
        "runtime_s": round(time.time() - t0, 1),
        "metrics": metrics, "folds": fold_infos,
    }


def setup(dry_folds=0):
    D = load_design()
    dist2, med_d = connectivity_dist2(D["rest200"])
    baseline_parts = D["baseline_parts"]
    exp20_r = {
        int(p["rep"]): float(p["metrics"][EXP20_RECORD_KEY]["r"])
        for p in baseline_parts
    }
    meta = {
        "experiment": "Experiment 24 - subject-similarity gating and CPM node-strength input",
        "n": int(D["cohort"]["n"]),
        "n_reps": REPS, "n_folds": N_FOLDS, "n_inner": N_INNER,
        "fresh_seed_base": FRESH17_SEEDS[0], "fresh_seeds": FRESH17_SEEDS,
        "record_before": RECORD_BEFORE,
        "stack7_inputs": STACK7_INPUTS,
        "stack8_inputs": STACK8_INPUTS,
        "gating": {
            "features": GATING_FEATURES,
            "connectivity": "exact-S3 Schaefer-200 rest FC row-z, 19,900 edges",
            "n_experts": GATING_EXPERTS,
            "center_selection": "deterministic farthest-point training subjects in connectivity space (medoid first)",
            "expert_model": "weighted ridge with free intercept, weights Gaussian in mean squared connectivity distance",
            "ridge_alpha": GATING_RIDGE_ALPHA,
            "width_grid_multipliers": [float(x) for x in GATING_WIDTH_MULTS],
            "width_units": "multiplier times median pairwise root mean squared edge difference",
            "median_pairwise_distance_scale": float(med_d),
            "width_tuning": "inner 4-fold subject-unique CV inside each outer-training fold only",
        },
        "cpm": {
            "scales": [200, 400],
            "edge_matrices": "exact-S3 resting FC row-z at Schaefer-200 and Schaefer-400; residualised on age, sex and seven task motions using outer-training coefficients",
            "edge_selection": "separate positive and negative networks, Pearson correlation with residualised target; two-sided p<0.01; outer-test score selects edges on outer-training only; inner OOF score re-selects edges inside each inner fold on inner-training only",
            "node_strength": "per-subject sum of selected residualised edge weights incident to each parcel; positive and negative networks separate",
            "feature_order": "200 pos, 200 neg, 400 pos, 400 neg (1,200 features)",
            "score": "ridge on standardised node-strength features with inner 4-fold subject-unique alpha tuning; one extra stack input",
            "edge_p_threshold_two_sided": CPM_EDGE_P,
            "n_node_strength_features": len(CPM_FEATURE_NAMES),
        },
        "exp20_baseline_key": EXP20_RECORD_KEY,
        "exp20_baseline_r_by_rep": {str(r): exp20_r[r] for r in range(REPS)},
    }
    try:
        pmeta = json.loads(Path(PREPARE_META).read_text())
        meta["rest_extraction_validation"] = {
            "validation_200_raw_vs_exp20_max_abs": pmeta.get("validation_200_raw_vs_exp20_max_abs"),
            "validation_200_rowz_vs_exp20_max_abs": pmeta.get("validation_200_rowz_vs_exp20_max_abs"),
            "validation_ok": bool(pmeta.get("validation_ok")),
            "n": pmeta.get("n"),
        }
        if pmeta.get("validation_full_960") and not pmeta.get("validation_ok"):
            raise RuntimeError("exp24 rest extraction validation failed")
    except FileNotFoundError:
        meta["rest_extraction_validation"] = {"validation_ok": False, "n": None}
    save_json(os.path.join(os.path.expanduser("~/hcp_cache/exp24_gate"), "run_meta.json"), meta)
    _G.clear()
    _G.update({
        "design": D["design"], "cohort": D["cohort"],
        "rest200": D["rest200"], "rest400": D["rest400"],
        "splits": D["splits"], "dist2": dist2, "med_d": med_d,
        "exp20_r": exp20_r, "dry_folds": int(dry_folds),
    })
    print(
        f"exp24 setup n={D['cohort']['n']} rest200={D['rest200'].shape} "
        f"rest400={D['rest400'].shape} med_d={med_d:.4f} "
        f"gating_experts={GATING_EXPERTS} widths={len(GATING_WIDTH_MULTS)} "
        f"seeds={FRESH17_SEEDS[0]}..{FRESH17_SEEDS[-1]}",
        flush=True,
    )
    return _G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run-folds", type=int, default=0)
    args = ap.parse_args()
    setup(dry_folds=args.dry_run_folds)
    if args.dry_run_folds:
        run_one_rep((0, FRESH17_SEEDS[0]))
        return
    jobs = []
    for r in range(REPS):
        part = os.path.join(PARTS_DIR, f"rep{r:02d}.json")
        oof = os.path.join(OOF_DIR, f"rep{r:02d}.npz")
        if os.path.exists(part) and os.path.exists(oof) and not args.force:
            continue
        jobs.append((r, FRESH17_SEEDS[r]))
    print(f"exp24 jobs={len(jobs)} workers={args.workers}", flush=True)
    if not jobs:
        print("all parts and OOF files exist", flush=True)
        return
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        done = 0
        for r in pool.imap_unordered(run_one_rep, jobs):
            if r.get("dry"):
                continue
            part = os.path.join(PARTS_DIR, f"rep{r['rep']:02d}.json")
            tmp = part + ".tmp"
            with open(tmp, "w") as f:
                json.dump(r, f, indent=2)
            os.replace(tmp, part)
            done += 1
            print(
                f"  saved exp24 rep {r['rep']+1:02d} ({done}/{len(jobs)}, "
                f"elapsed {(time.time()-t0)/60:.1f}m)",
                flush=True,
            )
    print(f"DONE exp24 jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
