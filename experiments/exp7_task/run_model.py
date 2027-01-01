"""Experiment 7: pre-registered ridge model on HCP task and rest features.

Model (same recipe as Experiments 2/3, adapted to one scanning site):
  1. Subject-level feature z-scoring: for each person and each feature block,
     subtract the mean over features and divide by the SD over features.
  2. Inside each outer-training split, residualise both the z-scored features
     and the NIH Toolbox target on the covariates (age, sex, motion) with an
     intercept; fit ridge on the residualised features and residualised target;
     add the linear covariate part back to the prediction.
  3. Ridge alpha is chosen by inner 4-fold subject-unique CV inside the outer
     training set, using mean squared error, alphas 0.01..100000.
  4. Outer CV: 20 random subject-unique 10-fold partitions. Feature scaling,
     confound models, target residualisation and alpha tuning use training
     subjects only.

Models:
  task_activation : WM 2-back vs 0-back cope11, 360 Glasser parcels
  rest_fc         : 4-run resting-state FC, 64,620 Glasser edges
  stack_task_rest : task activation + rest FC
  task_fc         : 2-run WM task FC, 64,620 Glasser edges
  stack_all       : task activation + task FC + rest FC

Primary target: CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted).
Secondary targets (optional): CogFluidComp_AgeAdj, CogCrystalComp_AgeAdj.

Usage:
  python experiments/exp7_task/run_model.py --work-dir ~/hcp_cache/exp7 \
      --out-dir experiments/results --reps 20
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from exp7_common import (
    ALPHAS,
    N_INNER,
    SEED,
    make_subject_folds,
    metrics_from_oof,
    pearson,
    stat_block,
    subject_z,
    summarize_reps,
)


def tune_alpha_fast(Ztr: np.ndarray, yres: np.ndarray, inner):
    """Exact ridge inner-OOF for all alphas using one SVD per inner fold."""
    preds = np.zeros((len(yres), len(ALPHAS)))
    for itr, ite in inner:
        A = Ztr[itr]
        b = yres[itr]
        mu = A.mean(0)
        ym = float(b.mean())
        U, S, Vt = np.linalg.svd(A - mu, full_matrices=False)
        proj = U.T @ (b - ym)
        factors = (S[:, None] / (S[:, None] ** 2 + ALPHAS[None, :])) * proj[:, None]
        coef = Vt.T @ factors
        preds[ite, :] = ym + (Ztr[ite] - mu) @ coef
    mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
    j = int(np.argmin(mses))
    return float(ALPHAS[j]), preds[:, j]


def residualized_gram(Xz: np.ndarray, Dtr: np.ndarray, Dte: np.ndarray, tr, te):
    """Gram and cross-Gram of standardized residualised train/test features."""
    pinv = np.linalg.pinv(Dtr).astype(np.float32)
    Dtr32 = Dtr.astype(np.float32)
    Dte32 = Dte.astype(np.float32)
    Xtr = np.asarray(Xz[tr], dtype=np.float32)
    Xte = np.asarray(Xz[te], dtype=np.float32)
    B = pinv @ Xtr
    Xtr -= Dtr32 @ B
    Xte -= Dte32 @ B
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr -= mu
    Xtr /= sd
    Xte -= mu
    Xte /= sd
    G = (Xtr @ Xtr.T).astype(np.float64)
    K = (Xte @ Xtr.T).astype(np.float64)
    return G, K


def fit_predict_fold(Xz, y, cov, subjects, tr, te):
    cov_tr = cov[tr].copy()
    cov_te = cov[te].copy()
    # median impute each covariate from outer-training values
    for j in range(cov_tr.shape[1]):
        med = np.nanmedian(cov_tr[:, j])
        if not np.isfinite(med):
            med = 0.0
        cov_tr[np.isnan(cov_tr[:, j]), j] = med
        cov_te[np.isnan(cov_te[:, j]), j] = med
    mu_c = cov_tr.mean(0)
    sd_c = cov_tr.std(0)
    sd_c[sd_c < 1e-10] = 1.0
    Dtr = np.column_stack([np.ones(len(tr)), (cov_tr - mu_c) / sd_c])
    Dte = np.column_stack([np.ones(len(te)), (cov_te - mu_c) / sd_c])

    ytr = y[tr]
    by = np.linalg.lstsq(Dtr, ytr, rcond=None)[0]
    yres = ytr - Dtr @ by

    G, K = residualized_gram(Xz, Dtr, Dte, tr, te)
    G = 0.5 * (G + G.T)
    w, U = np.linalg.eigh(G)
    order = np.argsort(w)[::-1]
    w, U = w[order], U[:, order]
    smax = np.sqrt(max(w[0], 1.0))
    keep = w > (1e-7 * smax) ** 2
    w, U = w[keep], U[:, keep]
    s = np.sqrt(w)
    Ztr = U * s
    Zte = K @ (U / s)

    # Subject-unique inner CV: one group per training subject.
    inner = list(GroupKFold(n_splits=N_INNER).split(Ztr, yres, groups=subjects[tr]))
    best_a, _ = tune_alpha_fast(Ztr, yres, inner)
    m = Ridge(alpha=best_a).fit(Ztr, yres)
    return m.predict(Zte) + Dte @ by, best_a


def run_model(name: str, blocks: list[np.ndarray], cov: np.ndarray, y: np.ndarray, subjects: np.ndarray, splits, reps: int, log_prefix: str = "") -> dict:
    """Run repeated outer CV for one feature configuration."""
    t0 = time.time()
    n = len(y)
    if any(b.shape[0] != n for b in blocks):
        raise SystemExit(f"{name}: feature rows do not match y ({n})")
    # subject-level z-scoring within each block separately, then concatenate
    parts = [subject_z(b.astype(np.float32, copy=True)) for b in blocks]
    Xz = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
    p = Xz.shape[1]
    rep_metrics = []
    for rep in range(reps):
        tr0 = time.time()
        folds = splits[rep]
        oof = np.full(n, np.nan)
        thresholds = np.zeros(n)
        alphas = []
        fold_r = []
        for te in folds:
            mask = np.zeros(n, dtype=bool)
            mask[te] = True
            tr = np.where(~mask)[0]
            pred, alpha = fit_predict_fold(Xz, y, cov, subjects, tr, te)
            oof[te] = pred
            thresholds[te] = float(np.median(y[tr]))
            alphas.append(alpha)
            fold_r.append(round(pearson(pred, y[te]), 6))
        m = metrics_from_oof(oof, y, thresholds)
        m.update({"rep": rep, "fold_r": fold_r, "alphas": alphas})
        rep_metrics.append(m)
        print(
            f"{log_prefix}{name} rep {rep+1:02d}/{reps}: r={m['r']:.4f} r2={m['r2']:.4f} "
            f"mae={m['mae']:.2f} hi/lo={m['hi_lo_formula']:.1f}% ({time.time()-tr0:.1f}s)",
            flush=True,
        )
    summary = summarize_reps(rep_metrics, n, p, reps)
    rvals = np.array([m["r"] for m in rep_metrics], dtype=float)
    summary["r"]["ci95_low"] = round(float(np.percentile(rvals, 2.5)), 6)
    summary["r"]["ci95_high"] = round(float(np.percentile(rvals, 97.5)), 6)
    summary["runtime_s"] = round(time.time() - t0, 1)
    # Do not keep per-replicate fold details in the site JSON; keep compact reps.
    compact = []
    for m in rep_metrics:
        compact.append(
            {
                "rep": m["rep"],
                "r": m["r"],
                "r2": m["r2"],
                "mae": m["mae"],
                "hi_lo_formula": m["hi_lo_formula"],
                "hi_lo_empirical": m["hi_lo_empirical"],
                "within_10": m["within_10"],
                "within_15": m["within_15"],
                "pred_sd": m["pred_sd"],
                "alphas": m["alphas"],
            }
        )
    return {"name": name, "summary": summary, "replicates": compact}


def run_pred_stack(name: str, blocks: list[np.ndarray], covs: list[np.ndarray], y: np.ndarray, subjects: np.ndarray, splits, reps: int) -> dict:
    """Honest NNLS stack of base-model predictions (lab Experiment 1 convention).

    Inside each outer-training split, each base model produces inner 4-fold
    subject-unique OOF predictions and a full outer-train prediction. NNLS
    weights are fitted on the inner OOF predictions only; the outer test
    prediction is the weighted combination of the base outer predictions.
    """
    t0 = time.time()
    n = len(y)
    parts = [subject_z(b.astype(np.float32, copy=True)) for b in blocks]
    rep_metrics = []
    for rep in range(reps):
        tr0 = time.time()
        folds = splits[rep]
        oof = np.full(n, np.nan)
        thresholds = np.zeros(n)
        weights = []
        for te in folds:
            mask = np.zeros(n, dtype=bool)
            mask[te] = True
            tr = np.where(~mask)[0]
            inner_oofs = []
            outer_preds = []
            for Xz, cov in zip(parts, covs):
                inner = list(GroupKFold(n_splits=N_INNER).split(np.zeros(len(tr)), y[tr], groups=subjects[tr]))
                oof_inner = np.zeros(len(tr))
                for itr, ite in inner:
                    pred_in, _ = fit_predict_fold(Xz, y, cov, subjects, tr[itr], tr[ite])
                    oof_inner[ite] = pred_in
                pred_te, _ = fit_predict_fold(Xz, y, cov, subjects, tr, te)
                inner_oofs.append(oof_inner)
                outer_preds.append(pred_te)
            P = np.column_stack(inner_oofs)
            Q = np.column_stack(outer_preds)
            pmean = P.mean(0)
            ymean = float(y[tr].mean())
            w, _ = nnls(P - pmean, y[tr] - ymean)
            weights.append([round(float(x), 5) for x in w])
            oof[te] = ymean + (Q - pmean) @ w
            thresholds[te] = float(np.median(y[tr]))
        m = metrics_from_oof(oof, y, thresholds)
        m["rep"] = rep
        m["mean_weights"] = [round(float(x), 5) for x in np.mean(np.asarray(weights), axis=0)]
        rep_metrics.append(m)
        print(
            f"{name} rep {rep+1:02d}/{reps}: r={m['r']:.4f} r2={m['r2']:.4f} "
            f"mae={m['mae']:.2f} hi/lo={m['hi_lo_formula']:.1f}% "
            f"w={m['mean_weights']} ({time.time()-tr0:.1f}s)",
            flush=True,
        )
    summary = summarize_reps(rep_metrics, n, 0, reps)
    rvals = np.array([m["r"] for m in rep_metrics], dtype=float)
    summary["r"]["ci95_low"] = round(float(np.percentile(rvals, 2.5)), 6)
    summary["r"]["ci95_high"] = round(float(np.percentile(rvals, 97.5)), 6)
    summary["runtime_s"] = round(time.time() - t0, 1)
    compact = []
    for m in rep_metrics:
        compact.append(
            {
                "rep": m["rep"],
                "r": m["r"],
                "r2": m["r2"],
                "mae": m["mae"],
                "hi_lo_formula": m["hi_lo_formula"],
                "hi_lo_empirical": m["hi_lo_empirical"],
                "within_10": m["within_10"],
                "within_15": m["within_15"],
                "pred_sd": m["pred_sd"],
                "mean_weights": m["mean_weights"],
            }
        )
    return {"name": name, "summary": summary, "replicates": compact}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.expanduser("~/hcp_cache/exp7"))
    ap.add_argument("--out-dir", default=None, help="results directory (default: experiments/results)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--max-subjects", type=int, default=0, help="pilot: first K subjects from per_subject files")
    ap.add_argument("--only", default="", help="comma-separated model names")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    out_dir = args.out_dir or os.path.join(repo, "experiments", "results")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    cohort = json.load(open(os.path.join(args.work_dir, "cohort.json")))
    rows = cohort["subjects"]
    if args.max_subjects:
        rows = rows[: args.max_subjects]
        # ensure all requested subjects are extracted
        have = []
        for r in rows:
            p = os.path.join(args.work_dir, "per_subject", f"{r['subject']}.npz")
            if os.path.exists(p):
                have.append(r)
        rows = have
        if not rows:
            raise SystemExit("no extracted subjects available for pilot")
    n = len(rows)
    subjects = np.array([r["subject"] for r in rows], dtype=str)
    y = np.array([r["y_total"] for r in rows], dtype=np.float64)
    y_fluid = np.array([np.nan if r["y_fluid"] is None else r["y_fluid"] for r in rows], dtype=np.float64)
    age = np.array([r["age"] for r in rows], dtype=np.float64)
    sex = np.array([r["sex"] for r in rows], dtype=np.float64)
    m_task = np.array([r["motion_task"] for r in rows], dtype=np.float64)
    m_rest = np.array([r["motion_rest"] for r in rows], dtype=np.float64)

    if args.max_subjects:
        # read per-subject files in cohort order
        blocks = {"task_activation": [], "rest_fc": [], "task_fc": []}
        for s in subjects:
            d = np.load(os.path.join(args.work_dir, "per_subject", f"{s}.npz"))
            for k in blocks:
                blocks[k].append(d[k])
        X_task = np.stack(blocks["task_activation"], 0)
        X_rest = np.stack(blocks["rest_fc"], 0)
        X_tfc = np.stack(blocks["task_fc"], 0)
    else:
        X_task = np.load(os.path.join(args.work_dir, "X_task_activation.npy"))[:n]
        X_rest = np.load(os.path.join(args.work_dir, "X_rest_fc.npy"))[:n]
        X_tfc = np.load(os.path.join(args.work_dir, "X_task_fc.npy"))[:n]
    print(f"n={n}; features task={X_task.shape} rest={X_rest.shape} task_fc={X_tfc.shape}", flush=True)

    cov_task = np.column_stack([age, sex, m_task])
    cov_rest = np.column_stack([age, sex, m_rest])
    cov_stack = np.column_stack([age, sex, m_task, m_rest])

    model_defs = [
        ("task_activation", [X_task], cov_task, y, "WM 2-back vs 0-back activation, 360 Glasser parcels"),
        ("rest_fc", [X_rest], cov_rest, y, "4-run resting-state FC, 64,620 Glasser edges"),
        ("stack_task_rest", [X_task, X_rest], cov_stack, y, "task activation + rest FC, concatenated features"),
        ("task_fc", [X_tfc], cov_task, y, "2-run WM task FC, 64,620 Glasser edges"),
        ("stack_all", [X_task, X_tfc, X_rest], cov_stack, y, "task activation + task FC + rest FC, concatenated features"),
    ]
    wanted = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else None
    if wanted:
        model_defs = [m for m in model_defs if m[0] in wanted]

    splits = [make_subject_folds(n, SEED + 1000 * rep, 10) for rep in range(args.reps)]
    results = {}
    for name, blks, cov, target, desc in model_defs:
        r = run_model(name, blks, cov, target, subjects, splits, args.reps, log_prefix=f"[{name}] ")
        results[name] = {
            "description": desc,
            "n_features": int(sum(b.shape[1] for b in blks)),
            "feature_blocks": [int(b.shape[1]) for b in blks],
            "covariates": {
                "task_activation": ["age", "sex", "motion_task"],
                "rest_fc": ["age", "sex", "motion_rest"],
                "stack_task_rest": ["age", "sex", "motion_task", "motion_rest"],
                "task_fc": ["age", "sex", "motion_task"],
                "stack_all": ["age", "sex", "motion_task", "motion_rest"],
                "stack_task_rest_pred": ["task model: age, sex, motion_task", "rest model: age, sex, motion_rest"],
            }.get(name, []),
            **r,
        }
        with open(os.path.join(out_dir, f"exp7_{name}.json"), "w") as f:
            json.dump(
                {
                    "meta": {
                        "experiment": "Exp 7 - HCP task fMRI vs rest for NIH Toolbox cognition",
                        "model": name,
                        "description": desc,
                        "target": "CogTotalComp_AgeAdj",
                        "alpha_tuning": "inner 4-fold subject-unique CV, MSE, alphas 0.01..100000",
                        "outer_cv": f"{args.reps} random subject-unique 10-fold partitions",
                        "seed": SEED,
                        "n": n,
                    },
                    "summary": results[name]["summary"],
                    "replicates": results[name]["replicates"],
                },
                f,
                indent=2,
            )

    # Lab stacking convention: NNLS weights on inner-OOF predictions of the
    # task-activation and rest-FC base models.
    if wanted is None or "stack_task_rest_pred" in wanted:
        name = "stack_task_rest_pred"
        r = run_pred_stack(name, [X_task, X_rest], [cov_task, cov_rest], y, subjects, splits, args.reps)
        results[name] = {
            "description": "NNLS prediction stack of task activation and rest FC models",
            "n_features": 0,
            "feature_blocks": [360, 64620],
            "covariates": ["task model: age, sex, motion_task", "rest model: age, sex, motion_rest"],
            **r,
        }
        with open(os.path.join(out_dir, f"exp7_{name}.json"), "w") as f:
            json.dump(
                {
                    "meta": {
                        "experiment": "Exp 7 - HCP task fMRI vs rest for NIH Toolbox cognition",
                        "model": name,
                        "description": results[name]["description"],
                        "target": "CogTotalComp_AgeAdj",
                        "alpha_tuning": "inner 4-fold subject-unique CV inside each base model; NNLS weights on inner-OOF predictions",
                        "outer_cv": f"{args.reps} random subject-unique 10-fold partitions",
                        "seed": SEED,
                        "n": n,
                    },
                    "summary": results[name]["summary"],
                    "replicates": results[name]["replicates"],
                },
                f,
                indent=2,
            )

    fm_path = os.path.join(args.work_dir, "features_meta.json")
    run_rel = {}
    if os.path.exists(fm_path):
        fm = json.load(open(fm_path))
        run_rel = {
            "rest_run_to_run_edge_r_median": fm.get("rest_run_corr_median"),
            "task_run_to_run_edge_r_median": fm.get("task_run_corr_median"),
            "parcel_averaging": fm.get("parcel_averaging"),
        }
    summary_out = {
        "meta": {
            "experiment": "Exp 7 - HCP task fMRI vs rest for NIH Toolbox cognition",
            "date": "2026-12-31",
            "run_reliability": run_rel,
            "cohort": "HCP Young Adult 1200 (3T), first 200 sorted subject IDs with complete WM task, 4 rest runs, motion and CogTotalComp_AgeAdj",
            "n": n,
            "target": "CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted)",
            "outcome_mean": round(float(np.nanmean(y)), 4),
            "outcome_sd": round(float(np.nanstd(y)), 4),
            "age_mean": round(float(np.nanmean(age)), 2),
            "male_fraction": round(float(np.nanmean(sex)), 3),
            "motion_task_mean": round(float(np.nanmean(m_task)), 4),
            "motion_rest_mean": round(float(np.nanmean(m_rest)), 4),
            "pre_registered_model": "subject z-score (per block) -> confound residualisation of X and target with covariate add-back -> ridge alpha tuned by inner 4-fold subject-unique CV (MSE) -> 20 random subject-unique 10-fold outer partitions",
            "ci_note": "95% CI is the 2.5-97.5 percentile range of r across the 20 random 10-fold split designs",
            "runtime_s": round(time.time() - t0, 1),
            "pilot_max_subjects": args.max_subjects,
        },
        "models": results,
    }
    out_path = os.path.join(out_dir, "exp7_results.json")
    with open(out_path, "w") as f:
        json.dump(summary_out, f, indent=2)
    print(f"wrote {out_path}", flush=True)
    for name in results:
        s = results[name]["summary"]
        print(
            f"SUMMARY {name}: median r={s['r']['median']:.4f} "
            f"95% CI [{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}] "
            f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} "
            f"hi/lo={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}% "
            f"n={n}",
            flush=True,
        )


if __name__ == "__main__":
    main()
