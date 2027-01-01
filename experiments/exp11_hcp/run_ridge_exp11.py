"""Experiment 11 pre-registered ridge models.

Same exact recipe as Experiments 8-10:
  1. Per-block per-subject z-score (row-wise).
  2. Inside each outer-training fold: residualise features and target on age,
     sex and task motion covariates with intercept; standardise columns inside
     the training fold.
  3. Inner 4-fold subject-unique CV chooses alpha from the fixed grid
     0.01..100000 by MSE, strictly inside the outer-training fold.
  4. Outer CV: 20 random family-batch-grouped 10-fold designs (headline) or
     20 random subject-unique 10-fold designs (reported beside).

Models in this runner:
  - all_tasks_schaefer with --res 100/200/400/600/1000 (all-7-task concat)
  - all_tasks_glasser (Glasser-360 reference)
  - all_tasks_glasser_matched --n-parcels 200 --parcel-seed S (same random
    parcel subset across all 7 task blocks, matching Schaefer-200 feature count)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from exp11_common import ALPHAS, EXP8_DIR, EXP10_DIR, EXP11_DIR, FAMILY_SOURCE, RES, RESOLUTIONS, TASKS, load_task_base
from exp8_common import SEED, make_subject_folds
from run_model_exp8 import run_model
from exp9_common import family_batch_summary, load_family_batches, make_family_folds


def build_model_spec(args, subjects, y, age, sex, ok, motion):
    idx = np.where(np.all(ok, axis=1))[0]
    if args.subset == "diffusion_available":
        raise SystemExit("diffusion subset handled by run_blocks_exp11.py")
    n = len(idx)
    cov = np.column_stack([age[idx], sex[idx]] + [motion[idx, TASKS.index(t)] for t in TASKS])
    cov_names = ["age", "sex"] + [f"motion_{t}" for t in TASKS]
    meta_extra = {
        "subset": "all_tasks_common_complete",
        "subset_rule": f"all {n} subjects complete across all 7 task families in sorted order",
        "covariates": cov_names,
        "task_blocks": list(TASKS),
        "target": "CogTotalComp_AgeAdj",
        "experiment": "Exp 11 - Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness",
    }
    if args.model == "all_tasks_schaefer":
        res = int(args.res)
        X = np.load(os.path.join(EXP11_DIR, f"X_tasks_schaefer{res}.npy"))
        blocks = [np.array(X[idx, ti, :], dtype=np.float32) for ti in range(len(TASKS))]
        p_each = int(X.shape[2])
        meta_extra.update(
            {
                "model": f"all_tasks_schaefer{res}",
                "description": f"all 7 HCP task activation blocks, Schaefer-{res} ({p_each} populated parcels), concatenated features",
                "atlas": f"schaefer{res}",
                "n_features": p_each * len(TASKS),
                "feature_blocks": [p_each] * len(TASKS),
            }
        )
        base_suffix = f"all_tasks_schaefer{res}"
    elif args.model == "all_tasks_glasser":
        X = np.load(os.path.join(EXP10_DIR, "X_tasks_glasser.npy"))
        blocks = [np.array(X[idx, ti, :], dtype=np.float32) for ti in range(len(TASKS))]
        meta_extra.update(
            {
                "model": "all_tasks_glasser",
                "description": "all 7 HCP task activation blocks, Glasser-360, concatenated features",
                "atlas": "glasser360",
                "n_features": 360 * len(TASKS),
                "feature_blocks": [360] * len(TASKS),
            }
        )
        base_suffix = "all_tasks_glasser"
    elif args.model == "all_tasks_glasser_matched":
        X = np.load(os.path.join(EXP10_DIR, "X_tasks_glasser.npy"))
        n_parcels = int(args.n_parcels)
        rng = np.random.default_rng(int(args.parcel_seed))
        parcels = np.sort(rng.choice(360, size=n_parcels, replace=False))
        blocks = [np.array(X[idx, ti, :][:, parcels], dtype=np.float32) for ti in range(len(TASKS))]
        meta_extra.update(
            {
                "model": f"all_tasks_glasser_matched{n_parcels}",
                "description": f"all 7 HCP task activation blocks, Glasser-360 subsampled to {n_parcels} parcels per task (same parcel subset across tasks), concatenated features",
                "atlas": "glasser360",
                "n_features": n_parcels * len(TASKS),
                "feature_blocks": [n_parcels] * len(TASKS),
                "n_parcels_sampled": n_parcels,
                "parcel_subset_seed": int(args.parcel_seed),
                "parcel_subset_note": (
                    "Random subset of 200 of 360 Glasser parcels drawn without replacement; "
                    "the same parcel indices are used in all 7 task blocks. Draw 0 is primary; "
                    "additional draws test selection sensitivity."
                ),
            }
        )
        base_suffix = f"all_tasks_glasser_matched{n_parcels}"
        if args.tag:
            base_suffix += f"_{args.tag}"
    else:
        raise SystemExit(f"unknown model {args.model}")
    if not all(np.isfinite(b).all() for b in blocks):
        raise RuntimeError("non-finite features")
    return idx, blocks, cov, y[idx], base_suffix, meta_extra, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["all_tasks_schaefer", "all_tasks_glasser", "all_tasks_glasser_matched"])
    ap.add_argument("--res", type=int, default=200)
    ap.add_argument("--n-parcels", type=int, default=200)
    ap.add_argument("--parcel-seed", type=int, default=SEED)
    ap.add_argument("--cv", required=True, choices=["family10", "subject"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--subset", default="all_tasks_common", choices=["all_tasks_common"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default=str(RES))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows, subjects, y, age, sex, ok, motion = load_task_base()
    idx, blocks, cov, yy, base_suffix, meta_extra, n = build_model_spec(args, subjects, y, age, sex, ok, motion)
    subj = subjects[idx]
    if args.cv == "subject":
        cv_tag = "subject"
        splits = [make_subject_folds(n, args.seed + 1000 * rep, 10) for rep in range(args.reps)]
        outer_cv = "subject_unique_10fold"
        outer_cv_desc = f"{args.reps} random subject-unique 10-fold partitions"
        batch_summary = None
        family_source = None
    else:
        cv_tag = "family10"
        batch_map = load_family_batches()
        batch_summary = family_batch_summary(subj, batch_map)
        splits = [make_family_folds(subj, batch_map, args.seed + 1000 * rep, 10) for rep in range(args.reps)]
        outer_cv = "family_batch_grouped_10fold"
        outer_cv_desc = f"{args.reps} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)"
        family_source = FAMILY_SOURCE

    suffix = f"exp11_{base_suffix}_n{n}_{cv_tag}"
    out_path = os.path.join(args.out_dir, suffix + ".json")
    if os.path.exists(out_path) and not args.force:
        print("exists, skipping", out_path, flush=True)
        return
    meta = {
        "experiment": meta_extra["experiment"],
        "model": meta_extra["model"],
        "description": meta_extra["description"],
        "atlas": meta_extra["atlas"],
        "task_blocks": meta_extra["task_blocks"],
        "task_contrasts": json.load(open(os.path.join(EXP10_DIR, "tasks.json")))["contrasts"],
        "target": meta_extra["target"],
        "alphas": [float(a) for a in ALPHAS],
        "alpha_tuning": "inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000",
        "outer_cv": outer_cv,
        "outer_cv_description": outer_cv_desc,
        "seed": args.seed,
        "n": n,
        "n_features": meta_extra["n_features"],
        "feature_blocks": meta_extra["feature_blocks"],
        "covariates": meta_extra["covariates"],
        "subset": meta_extra["subset"],
        "subset_rule": meta_extra["subset_rule"],
        "target_mean": round(float(yy.mean()), 4),
        "target_sd": round(float(yy.std()), 4),
        "age_mean": round(float(age[idx].mean()), 2),
        "male_fraction": round(float(sex[idx].mean()), 3),
        "family_grouping_source": family_source,
        "family_batch_summary": batch_summary,
        "per_subject_block_zscore_note": "Each feature block is z-scored within each subject (row-wise) before modelling; this is independent of n.",
    }
    for k in ["n_parcels_sampled", "parcel_subset_seed", "parcel_subset_note"]:
        if k in meta_extra:
            meta[k] = meta_extra[k]
    print(
        f"model={meta['model']} atlas={meta['atlas']} cv={args.cv} n={n} p={meta['n_features']} reps={args.reps}",
        flush=True,
    )
    r = run_model(meta["model"], blocks, cov, yy, subj, splits, args.reps, log_prefix=f"[{suffix}] ", clear_inputs=True)
    out = {"meta": meta, "summary": r["summary"], "replicates": r["replicates"]}
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    s = r["summary"]
    print(
        f"SUMMARY {suffix}: median r={s['r']['median']:.4f} 95% CI [{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}] "
        f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} hi/lo={s['hi_lo_formula']['median']:.2f}% "
        f"emp={s['hi_lo_empirical']['median']:.2f}% runtime={s['runtime_s']}s",
        flush=True,
    )
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
