"""Experiment 10 standard pre-registered ridge models.

Uses the exact Experiment 8 dual-kernel ridge implementation (per-subject
block z-score, outer-train covariate residualisation with add-back, inner
4-fold subject-unique alpha tuning, 20 outer split designs). Experiment 10
changes only the outer folds: family-batch-grouped (headline) or subject-unique
(side-by-side reference).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp8_common import SEED, make_subject_folds  # noqa: E402
from run_model_exp8 import run_model  # noqa: E402
from exp9_common import family_batch_summary, load_family_batches, make_family_folds  # noqa: E402
from exp10_common import CONTRASTS, EXP8_DIR, EXP10_DIR, TASKS  # noqa: E402

RES = _REPO / "experiments" / "results"


def load_all():
    cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
    rows = cohort["subjects"]
    subjects = np.array([r["subject"] for r in rows], dtype=str)
    y = np.array([r["y_total"] for r in rows], dtype=np.float64)
    age = np.array([r["age"] for r in rows], dtype=np.float64)
    sex = np.array([r["sex"] for r in rows], dtype=np.float64)
    meta = json.load(open(os.path.join(EXP10_DIR, "tasks.json")))
    Xg = np.load(os.path.join(EXP10_DIR, "X_tasks_glasser.npy"))
    Xs = np.load(os.path.join(EXP10_DIR, "X_tasks_schaefer.npy"))
    ok = np.load(os.path.join(EXP10_DIR, "task_ok.npy")).astype(bool)
    motion = np.load(os.path.join(EXP10_DIR, "motion_tasks.npy")).astype(np.float64)
    return rows, subjects, y, age, sex, Xg, Xs, ok, motion, meta


def select_rows(subjects, y, age, sex, ok, motion, model: str, n: int, row_start: int, row_end: int):
    if model.startswith("task_"):
        # task_<task>_glasser|schaefer
        parts = model.split("_")
        atlas = parts[-1]
        task = "_".join(parts[1:-1])
        ti = TASKS.index(task)
        idx = np.where(ok[:, ti])[0]
        subset = f"{task}_complete"
        subset_rule = f"all {len(idx)} {task}-complete cohort subjects in sorted order"
        if n:
            idx = idx[:n]
            subset_rule = f"first {n} {task}-complete cohort subjects in sorted order"
        if row_start or row_end:
            raise SystemExit("row slices not used for single-task models")
        sel_axes = {task: (idx, ti)}
        cov = np.column_stack([age[idx], sex[idx], motion[idx, ti]])
        cov_names = ["age", "sex", f"motion_{task}"]
        return idx, sel_axes, atlas, subset, subset_rule, cov, cov_names, task
    if model.startswith("stack_wm_rel_"):
        parts = model.split("_")
        atlas = parts[-1]
        assert atlas in {"glasser", "schaefer"}
        iw, ir = TASKS.index("wm"), TASKS.index("relational")
        idx = np.where(ok[:, iw] & ok[:, ir])[0]
        subset = "wm_rel_complete"
        subset_rule = f"first n {len(idx)} WM+relational-complete cohort subjects in sorted order"
        if n:
            idx = idx[:n]
            subset_rule = f"first {n} of {len(idx)} WM+relational-complete cohort subjects in sorted order" if n < len(idx) else subset_rule
        if row_start or row_end:
            idx = idx[row_start:row_end]
            subset = "wm_rel_row_block"
            subset_rule = f"rel-complete rows {row_start}:{row_end} in sorted order"
        sel_axes = {"wm": (idx, iw), "relational": (idx, ir)}
        cov = np.column_stack([age[idx], sex[idx], motion[idx, iw], motion[idx, ir]])
        cov_names = ["age", "sex", "motion_wm", "motion_relational"]
        return idx, sel_axes, atlas, subset, subset_rule, cov, cov_names, "stack_wm_rel"
    if model.startswith("all_tasks_") or model.startswith("loto_"):
        if model.startswith("all_tasks_"):
            atlas = model.split("_")[-1]
            exclude = None
            mkey = "all_tasks"
        else:
            # loto_<task>_<atlas>
            parts = model.split("_")
            atlas = parts[-1]
            exclude = "_".join(parts[1:-1])
            mkey = f"loto_{exclude}"
        assert atlas in {"glasser", "schaefer"}, atlas
        idx = np.where(np.all(ok, axis=1))[0]
        subset = "all_tasks_common_complete"
        subset_rule = f"all {len(idx)} subjects complete across all 7 task families in sorted order"
        sel_axes = {t: (idx, TASKS.index(t)) for t in TASKS if t != exclude}
        cov_cols = [age[idx], sex[idx]] + [motion[idx, TASKS.index(t)] for t in TASKS if t != exclude]
        cov_names = ["age", "sex"] + [f"motion_{t}" for t in TASKS if t != exclude]
        cov = np.column_stack(cov_cols)
        return idx, sel_axes, atlas, subset, subset_rule, cov, cov_names, mkey
    raise SystemExit(f"unknown model {model}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--row-start", type=int, default=0)
    ap.add_argument("--row-end", type=int, default=0)
    ap.add_argument("--cv", required=True, choices=["subject", "family10"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", default=str(RES))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows, subjects, y, age, sex, Xg, Xs, ok, motion, meta = load_all()
    idx, sel_axes, atlas, subset, subset_rule, cov, cov_names, mkey = select_rows(
        subjects, y, age, sex, ok, motion, args.model, args.n, args.row_start, args.row_end
    )
    n = len(idx)
    if n == 0:
        raise SystemExit("empty selection")
    blocks, feature_blocks = [], []
    block_names = []
    X = Xg if atlas == "glasser" else Xs
    for task in TASKS:
        if task in sel_axes:
            i, ti = sel_axes[task]
            blocks.append(np.array(X[i, ti, :], dtype=np.float32))
            feature_blocks.append(int(X.shape[2]))
            block_names.append(task)
    if any(not np.isfinite(b).all() for b in blocks):
        raise RuntimeError("non-finite features")
    if not np.isfinite(cov).all():
        raise RuntimeError("non-finite covariates")

    if args.model.startswith("stack_wm_rel_"):
        desc = f"WM activation + RELATIONAL activation, {atlas} parcels, concatenated features"
    elif args.model.startswith("all_tasks_"):
        desc = f"all 7 HCP task activation blocks ({', '.join(block_names)}), {atlas} parcels, concatenated features"
    elif args.model.startswith("loto_"):
        desc = f"all 7 HCP task activation blocks except {block_names and [t for t in TASKS if t not in block_names][0]}, {atlas} parcels, concatenated features"
    else:
        task = block_names[0]
        desc = f"{task} activation {CONTRASTS[task]['name']} ({CONTRASTS[task]['desc']}), {atlas} parcels"

    if args.cv == "subject":
        cv_tag = ""
        splits = [make_subject_folds(n, args.seed + 1000 * rep, 10) for rep in range(args.reps)]
        outer_cv = "subject_unique_10fold"
        outer_cv_description = f"{args.reps} random subject-unique 10-fold partitions"
        batch_summary = None
        family_source = None
    else:
        cv_tag = "_family10"
        batch_map = load_family_batches()
        subjects_all = subjects[idx]
        batch_summary = family_batch_summary(subjects_all, batch_map)
        splits = [make_family_folds(subjects_all, batch_map, args.seed + 1000 * rep, 10) for rep in range(args.reps)]
        outer_cv = "family_batch_grouped_10fold"
        outer_cv_description = f"{args.reps} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)"
        family_source = (
            "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit 02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; "
            "20 family-disjoint batches built from HCP restricted Pedigree_ID)"
        )

    suffix = args.model
    if args.row_start or args.row_end:
        suffix += f"_rows{args.row_start}_{args.row_end}_n{n}"
    elif args.n:
        suffix += f"_n{args.n}"
    else:
        suffix += f"_n{n}"
    suffix += cv_tag
    out_path = os.path.join(args.out_dir, f"exp10_{suffix}.json")
    if os.path.exists(out_path) and not args.force:
        print(f"exists, skipping: {out_path}", flush=True)
        return

    subj = subjects[idx]
    yy = y[idx]
    print(
        f"model={mkey} atlas={atlas} cv={args.cv} n={n} p={sum(feature_blocks)} tasks={block_names} reps={args.reps} "
        f"target mean={yy.mean():.2f} sd={yy.std():.2f}",
        flush=True,
    )
    r = run_model(mkey, blocks, cov, yy, subj, splits, args.reps, log_prefix=f"[{suffix}] ", clear_inputs=True)
    meta_out = {
        "experiment": "Exp 10 - Stack gap, multi-task stacks, all HCP task families",
        "model": mkey,
        "description": desc,
        "atlas": atlas,
        "task_blocks": block_names,
        "task_contrasts": {t: CONTRASTS[t] for t in block_names},
        "target": "CogTotalComp_AgeAdj",
        "alpha_tuning": "inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000",
        "outer_cv": outer_cv,
        "outer_cv_description": outer_cv_description,
        "seed": args.seed,
        "n": n,
        "n_features": int(sum(feature_blocks)),
        "feature_blocks": feature_blocks,
        "covariates": cov_names,
        "subset": subset,
        "subset_rule": subset_rule,
        "target_mean": round(float(yy.mean()), 4),
        "target_sd": round(float(yy.std()), 4),
        "age_mean": round(float(age[idx].mean()), 2),
        "male_fraction": round(float(sex[idx].mean()), 3),
        "family_grouping_source": family_source,
        "family_batch_summary": batch_summary,
        "per_subject_block_zscore_note": "Each feature block is z-scored within each subject (row-wise) before modelling; this transformation is independent of sample size n.",
    }
    out = {"meta": meta_out, "summary": r["summary"], "replicates": r["replicates"]}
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
