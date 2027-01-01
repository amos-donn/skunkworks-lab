"""Experiment 9 models: family-grouped folds, rest curve, SOCIAL, Schaefer-200.

Uses the exact Experiment 8 pre-registered model implementation (dual-kernel
ridge, inner 4-fold subject-unique alpha tuning, 20 random outer folds).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
for sub in ["exp8_hcp", "exp7_task"]:
    sys.path.insert(0, os.path.join(_REPO, "experiments", sub))

from exp8_common import SEED, make_subject_folds  # noqa: E402
from run_model_exp8 import run_model  # noqa: E402
from exp9_common import (  # noqa: E402
    EXP8_DIR,
    EXP9_DIR,
    family_batch_summary,
    load_family_batches,
    make_family_folds,
    make_lobo_folds,
)

MODELS = {
    "task_activation": dict(
        blocks=["task"], cov=["age", "sex", "m_task"], select="full",
        desc="WM 2-back vs 0-back activation, 360 Glasser parcels",
        cov_names=["age", "sex", "motion_task"],
    ),
    "rest_fc": dict(
        blocks=["rest"], cov=["age", "sex", "m_rest"], select="full",
        desc="4-run resting-state FC, 64,620 Glasser edges",
        cov_names=["age", "sex", "motion_rest"],
    ),
    "social_activation": dict(
        blocks=["social"], cov=["age", "sex", "m_social"], select="social",
        desc="SOCIAL TOM minus RANDOM (contrast 6, cope6), 360 Glasser parcels",
        cov_names=["age", "sex", "motion_social"],
    ),
    "stack_task_social": dict(
        blocks=["task", "social"], cov=["age", "sex", "m_task", "m_social"], select="social",
        desc="WM task activation + SOCIAL TOM-RANDOM activation, concatenated features",
        cov_names=["age", "sex", "motion_task", "motion_social"],
    ),
    "task_activation_socialsubset": dict(
        blocks=["task"], cov=["age", "sex", "m_task"], select="social",
        desc="WM task activation on the SOCIAL-complete subset",
        cov_names=["age", "sex", "motion_task"],
    ),
    "task_schaefer200": dict(
        blocks=["schaefer"], cov=["age", "sex", "m_task"], select="full",
        desc="WM 2-back vs 0-back activation, 200 Schaefer-7Network parcels",
        cov_names=["age", "sex", "motion_task"],
    ),
    "stack_task_rel": dict(
        blocks=["task", "rel"], cov=["age", "sex", "m_task", "m_rel"], select="rel",
        desc="WM task activation + RELATIONAL REL-MATCH activation, concatenated features",
        cov_names=["age", "sex", "motion_task", "motion_rel"],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--n", type=int, default=0, help="optional prefix length; 0 = all selected rows")
    ap.add_argument("--cv", default="subject", choices=["subject", "family10", "lobo"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--exp8-dir", default=EXP8_DIR)
    ap.add_argument("--exp9-dir", default=EXP9_DIR)
    ap.add_argument("--out-dir", default=os.path.join(_REPO, "experiments", "results"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cohort = json.load(open(os.path.join(args.exp8_dir, "cohort.json")))
    rows = cohort["subjects"]
    subjects = np.array([r["subject"] for r in rows], dtype=str)
    y = np.array([r["y_total"] for r in rows], dtype=np.float64)
    age = np.array([r["age"] for r in rows], dtype=np.float64)
    sex = np.array([r["sex"] for r in rows], dtype=np.float64)
    m_task = np.array([r["motion_task"] for r in rows], dtype=np.float64)
    m_rest = np.array([r["motion_rest"] for r in rows], dtype=np.float64)

    spec = MODELS[args.model]
    if spec["select"] == "social":
        X_soc = np.load(os.path.join(args.exp9_dir, "X_social_activation.npy"))
        soc_ok = np.load(os.path.join(args.exp9_dir, "social_ok.npy")).astype(bool)
        m_soc = np.load(os.path.join(args.exp9_dir, "motion_social.npy")).astype(np.float64)
        idx = np.where(soc_ok & np.isfinite(m_soc))[0]
    elif spec["select"] == "rel":
        rel_ok = np.load(os.path.join(args.exp8_dir, "rel_ok.npy")).astype(bool)
        m_rel = np.load(os.path.join(args.exp8_dir, "motion_rel.npy")).astype(np.float64)
        idx = np.where(rel_ok & np.isfinite(m_rel))[0]
    else:
        idx = np.arange(len(subjects))
    if args.n:
        idx = idx[: args.n]
    sel = idx
    n = len(sel)
    if n == 0:
        raise SystemExit("no subjects selected")
    subjects = subjects[sel]
    y = y[sel]
    age = age[sel]
    sex = sex[sel]
    m_task = m_task[sel]
    m_rest = m_rest[sel]

    blocks = []
    feature_blocks = []
    for b in spec["blocks"]:
        if b == "task":
            X = np.load(os.path.join(args.exp8_dir, "X_task_activation.npy"), mmap_mode="r")
            arr = np.array(X[sel], dtype=np.float32)
        elif b == "rest":
            X = np.load(os.path.join(args.exp8_dir, "X_rest_fc.npy"), mmap_mode="r")
            arr = np.array(X[sel], dtype=np.float32)
        elif b == "rel":
            X = np.load(os.path.join(args.exp8_dir, "X_rel_activation.npy"), mmap_mode="r")
            arr = np.array(X[sel], dtype=np.float32)
        elif b == "social":
            arr = np.array(X_soc[sel], dtype=np.float32)
        elif b == "schaefer":
            X = np.load(os.path.join(args.exp9_dir, "X_task_schaefer200.npy"), mmap_mode="r")
            arr = np.array(X[sel], dtype=np.float32)
        else:
            raise KeyError(b)
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite features in block {b}")
        blocks.append(arr)
        feature_blocks.append(int(arr.shape[1]))

    m_social = None
    if "m_social" in spec["cov"]:
        m_social = np.load(os.path.join(args.exp9_dir, "motion_social.npy")).astype(np.float64)[sel]
    m_rel = None
    if "m_rel" in spec["cov"]:
        m_rel = np.load(os.path.join(args.exp8_dir, "motion_rel.npy")).astype(np.float64)[sel]
    cov_map = {"age": age, "sex": sex, "m_task": m_task, "m_rest": m_rest, "m_social": m_social, "m_rel": m_rel}
    cov = np.column_stack([cov_map[c] for c in spec["cov"]])
    if not np.isfinite(cov).all():
        raise RuntimeError("non-finite covariates")

    batch_summary = None
    if args.cv == "subject":
        cv_tag = ""
        reps = args.reps
        splits = [make_subject_folds(n, args.seed + 1000 * rep, 10) for rep in range(reps)]
        cv_desc = f"{reps} random subject-unique 10-fold partitions"
        outer_cv = "subject_unique_10fold"
    else:
        batch_map = load_family_batches(args.exp9_dir)
        batch_summary = family_batch_summary(subjects, batch_map)
        if args.cv == "family10":
            cv_tag = "family10"
            reps = args.reps
            splits = [make_family_folds(subjects, batch_map, args.seed + 1000 * rep, 10) for rep in range(reps)]
            cv_desc = f"{reps} random family-batch-grouped 10-fold partitions (whole batches per fold)"
            outer_cv = "family_batch_grouped_10fold"
        else:
            cv_tag = "lobo"
            reps = 1
            splits = [make_lobo_folds(subjects, batch_map)]
            cv_desc = "leave-one-family-batch-out (20 folds, one deterministic design)"
            outer_cv = "leave_one_family_batch_out"

    suffix = f"{args.model}"
    if cv_tag:
        suffix += f"_{cv_tag}"
    suffix += f"_n{n}"
    out_path = os.path.join(args.out_dir, f"exp9_{suffix}.json")
    if os.path.exists(out_path) and not args.force:
        print(f"exists, skipping: {out_path}", flush=True)
        return

    print(
        f"model={args.model} cv={args.cv} n={n} p={sum(feature_blocks)} reps={reps} "
        f"target mean={y.mean():.2f} sd={y.std():.2f} age={age.mean():.1f} male={sex.mean():.3f}",
        flush=True,
    )
    r = run_model(args.model, blocks, cov, y, subjects, splits, reps, log_prefix=f"[{suffix}] ", clear_inputs=True)
    meta = {
        "experiment": "Exp 9 - Family-grouped folds, rest gap, SOCIAL task, Schaefer-200 atlas",
        "model": args.model,
        "description": spec["desc"],
        "target": "CogTotalComp_AgeAdj",
        "alpha_tuning": "inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000",
        "outer_cv": outer_cv,
        "outer_cv_description": cv_desc,
        "seed": args.seed,
        "n": n,
        "n_features": int(sum(feature_blocks)),
        "feature_blocks": feature_blocks,
        "covariates": spec["cov_names"],
        "subset": spec["select"],
        "subset_rule": (
            "rel-complete 979 in sorted order" if spec["select"] == "rel"
            else "SOCIAL-complete 987 in sorted order" if spec["select"] == "social"
            else "full 996 complete cohort in sorted order"
        ),
        "target_mean": round(float(y.mean()), 4),
        "target_sd": round(float(y.std()), 4),
        "age_mean": round(float(age.mean()), 2),
        "male_fraction": round(float(sex.mean()), 3),
        "motion_task_mean": round(float(m_task.mean()), 4),
        "motion_rest_mean": round(float(m_rest.mean()), 4),
        "family_grouping_source": (
            "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit 02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; "
            "20 family-disjoint batches built from HCP restricted Pedigree_ID)"
        ) if batch_summary else None,
        "family_batch_summary": batch_summary,
    }
    out = {"meta": meta, "summary": r["summary"], "replicates": r["replicates"]}
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    s = r["summary"]
    print(
        f"SUMMARY {suffix} n={n}: median r={s['r']['median']:.4f} "
        f"95% CI [{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}] "
        f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} "
        f"hi/lo={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}% "
        f"runtime={s['runtime_s']}s",
        flush=True,
    )
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
