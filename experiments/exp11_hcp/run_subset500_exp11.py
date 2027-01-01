"""Experiment 11 robustness: 20 random n=500 subject subsets per model.

For each model, 20 subsets of 500 subjects are drawn without replacement from
the model's eligible cohort (sorted after sampling). Each subset gets one
family-batch-grouped 10-fold design and one subject-unique 10-fold design with
seed SEED + 1000*k, matching the Experiment 10 gap-diagnostic protocol. The
same pre-registered ridge recipe (inner 4-fold alpha tuning inside each outer
training fold) is applied. Only aggregate metrics are written; no subject IDs.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from exp11_common import ALPHAS, EXP8_DIR, EXP10_DIR, EXP11_DIR, FAMILY_SOURCE, RES, SEED, TASKS, load_task_base
from exp8_common import make_subject_folds, metrics_from_oof
from run_model_exp8 import fit_predict_fold, zscore_inplace
from exp9_common import load_family_batches, make_family_folds
from run_blocks_exp11 import MODELS, load_blocks


def build_design_matrix(model_type: str, res: int, block_model: str):
    if model_type == "block":
        data = load_blocks(1000)
        blocks = data["blocks"]
        bnames = MODELS[block_model]
        Xz = np.concatenate([blocks[b] for b in bnames], axis=1).astype(np.float32)
        meta = {
            "n_eligible": data["n"],
            "n_features": int(Xz.shape[1]),
            "blocks": bnames,
            "description": f"{block_model} (Schaefer-1000 task/structural blocks; diffusion block native Glasser-360 edges)",
            "atlas": "schaefer1000_task_struct_glasser360_diffusion",
            "target": "CogTotalComp_AgeAdj",
        }
        return data["subjects"], data["y"], data["cov"], Xz, meta
    rows, subjects_all, y_all, age_all, sex_all, ok, motion = load_task_base()
    idx = np.where(np.all(ok, axis=1))[0]
    subjects = subjects_all[idx]
    y = y_all[idx]
    cov = np.column_stack([age_all[idx], sex_all[idx]] + [motion[idx, TASKS.index(t)] for t in TASKS])
    if model_type == "res":
        X = np.load(os.path.join(EXP11_DIR, f"X_tasks_schaefer{res}.npy"))
        blocks = []
        for ti in range(len(TASKS)):
            b = np.array(X[idx, ti, :], dtype=np.float32)
            zscore_inplace(b)
            blocks.append(b)
        Xz = np.concatenate(blocks, axis=1)
        meta = {
            "n_eligible": len(idx),
            "n_features": int(Xz.shape[1]),
            "blocks": list(TASKS),
            "description": f"all-7-task concat ridge, Schaefer-{res}",
            "atlas": f"schaefer{res}",
            "target": "CogTotalComp_AgeAdj",
        }
        return subjects, y, cov, Xz, meta
    if model_type == "glasser":
        X = np.load(os.path.join(EXP10_DIR, "X_tasks_glasser.npy"))
        blocks = []
        for ti in range(len(TASKS)):
            b = np.array(X[idx, ti, :], dtype=np.float32)
            zscore_inplace(b)
            blocks.append(b)
        Xz = np.concatenate(blocks, axis=1)
        meta = {
            "n_eligible": len(idx),
            "n_features": int(Xz.shape[1]),
            "blocks": list(TASKS),
            "description": "all-7-task concat ridge, Glasser-360",
            "atlas": "glasser360",
            "target": "CogTotalComp_AgeAdj",
        }
        return subjects, y, cov, Xz, meta
    if model_type == "matched":
        X = np.load(os.path.join(EXP10_DIR, "X_tasks_glasser.npy"))
        rng = np.random.default_rng(SEED)
        parcels = np.sort(rng.choice(360, size=200, replace=False))
        blocks = []
        for ti in range(len(TASKS)):
            b = np.array(X[idx, ti, :][:, parcels], dtype=np.float32)
            zscore_inplace(b)
            blocks.append(b)
        Xz = np.concatenate(blocks, axis=1)
        meta = {
            "n_eligible": len(idx),
            "n_features": int(Xz.shape[1]),
            "blocks": list(TASKS),
            "description": "Glasser-360 subsampled to 200 parcels per task (draw 0 seed 20261231), 1400 features",
            "atlas": "glasser360_matched200",
            "target": "CogTotalComp_AgeAdj",
            "parcel_subset_seed": SEED,
            "n_parcels_sampled": 200,
        }
        return subjects, y, cov, Xz, meta
    raise ValueError(model_type)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", required=True, choices=["res", "glasser", "matched", "block"])
    ap.add_argument("--res", type=int, default=200)
    ap.add_argument("--block-model", default="")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--subset-n", type=int, default=500)
    ap.add_argument("--out-dir", default=str(RES))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    subjects, y, cov, Xz, meta = build_design_matrix(args.model_type, args.res, args.block_model)
    n_elig = len(y)
    if n_elig < args.subset_n:
        raise SystemExit(f"eligible n={n_elig} < subset n={args.subset_n}")
    batch_map = load_family_batches()
    out = {"meta": {"experiment": "Exp 11 robustness: 20 random n=500 subject subsets", **meta,
                    "n_subset": args.subset_n, "n_draws": args.draws,
                    "protocol": ("20 random subsets of 500 subjects without replacement from the eligible cohort, sorted after sampling; "
                                 "each draw has one family-batch-grouped 10-fold and one subject-unique 10-fold design with seed SEED + 1000*k; "
                                 "same pre-registered ridge recipe and alpha grid 0.01..100000; inner 4-fold alpha tuning inside outer-training folds."),
                    "alphas": [float(a) for a in ALPHAS], "seed": SEED},
           "family10": [], "subject": []}
    for k in range(args.draws):
        rng = np.random.default_rng(SEED + 1000 * k)
        sel = np.sort(rng.choice(n_elig, size=args.subset_n, replace=False))
        subj_sel = subjects[sel]
        y_sel = y[sel]
        cov_sel = cov[sel]
        Xz_sel = Xz[sel]
        for cv in ["family10", "subject"]:
            if cv == "family10":
                folds = make_family_folds(subj_sel, batch_map, SEED + 1000 * k, 10)
            else:
                folds = make_subject_folds(args.subset_n, SEED + 1000 * k, 10)
            oof = np.full(args.subset_n, np.nan)
            thresholds = np.zeros(args.subset_n)
            alphas = []
            for te in folds:
                mask = np.zeros(args.subset_n, dtype=bool)
                mask[te] = True
                tr = np.where(~mask)[0]
                pred, alpha = fit_predict_fold(Xz_sel, y_sel, cov_sel, subj_sel, tr, te)
                oof[te] = pred
                thresholds[te] = float(np.median(y_sel[tr]))
                alphas.append(float(alpha))
            m = metrics_from_oof(oof, y_sel, thresholds)
            entry = {"draw": k, "seed": int(SEED + 1000 * k), "n": args.subset_n, **m, "alphas": alphas}
            out[cv].append(entry)
        print(f"[{args.model_type}:{args.res or args.block_model}] draw {k+1}/{args.draws} "
              f"family10={out['family10'][-1]['r']:.4f} subject={out['subject'][-1]['r']:.4f}", flush=True)
    for cv in ["family10", "subject"]:
        entries = out[cv]
        rv = np.array([e["r"] for e in entries])
        r2 = np.array([e["r2"] for e in entries])
        mae = np.array([e["mae"] for e in entries])
        hf = np.array([e["hi_lo_formula"] for e in entries])
        he = np.array([e["hi_lo_empirical"] for e in entries])
        w10 = np.array([e["within_10"] for e in entries])
        w15 = np.array([e["within_15"] for e in entries])
        out[cv + "_summary"] = {
            "n_draws": len(entries), "subset_n": args.subset_n,
            "r_median": round(float(np.median(rv)), 6),
            "r_mean": round(float(rv.mean()), 6),
            "r_sd": round(float(rv.std()), 6),
            "r_min": round(float(rv.min()), 6),
            "r_max": round(float(rv.max()), 6),
            "r_percentile_2_5": round(float(np.percentile(rv, 2.5)), 6),
            "r_percentile_97_5": round(float(np.percentile(rv, 97.5)), 6),
            "r2_median": round(float(np.median(r2)), 6),
            "mae_median": round(float(np.median(mae)), 4),
            "hi_lo_formula_median": round(float(np.median(hf)), 4),
            "hi_lo_empirical_median": round(float(np.median(he)), 4),
            "within_10_median": round(float(np.median(w10)), 4),
            "within_15_median": round(float(np.median(w15)), 4),
        }
    out["meta"]["runtime_s"] = round(time.time() - t0, 1)
    if args.model_type == "res":
        name = f"exp11_r500_schaefer{args.res}_n{n_elig}.json"
    elif args.model_type == "glasser":
        name = f"exp11_r500_glasser360_n{n_elig}.json"
    elif args.model_type == "matched":
        name = f"exp11_r500_glasser_matched200_n{n_elig}.json"
    else:
        name = f"exp11_r500_block_{args.block_model}_n{n_elig}.json"
    p = os.path.join(args.out_dir, name)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, p)
    print(f"wrote {p} family10_median={out['family10_summary']['r_median']:.4f} subject_median={out['subject_summary']['r_median']:.4f}", flush=True)


if __name__ == "__main__":
    main()
