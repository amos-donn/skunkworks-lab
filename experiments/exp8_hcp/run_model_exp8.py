"""Experiment 8: pre-registered ridge models at n=500, n=750 and full HCP cohort.

Same recipe as Experiment 7, unchanged:
  1. Subject-level feature z-scoring per block (structural measurements are separate
     blocks: thickness, surface area, myelin, subcortical volumes).
  2. Inside each outer-training split, residualise both z-scored features and the
     target on covariates (age, sex, motion) with an intercept; fit ridge on the
     residualised features and target; add the linear covariate part back.
  3. Ridge alpha is chosen by inner 4-fold subject-unique CV inside the outer
     training set, using mean squared error, alphas 0.01..100000.
  4. Outer CV: 20 random subject-unique 10-fold partitions. Feature scaling,
     confound models, target residualisation and alpha tuning use training
     subjects only.

Usage:
  python experiments/exp8_hcp/run_model_exp8.py --work-dir ~/hcp_cache/exp8 \
      --out-dir experiments/results --model task_activation --n 500 --reps 20
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from exp8_common import (
    ALPHAS,
    N_INNER,
    N_PARCELS,
    SEED,
    make_subject_folds,
    metrics_from_oof,
    pearson,
    stat_block,
    summarize_reps,
)


def zscore_inplace(X: np.ndarray) -> np.ndarray:
    """Per-row z-score, same formula as exp7_common.subject_z (population SD)."""
    rm = X.mean(1, keepdims=True)
    rs = X.std(1, keepdims=True)
    rs[rs < 1e-10] = 1.0
    X -= rm
    X /= rs
    return X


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
    """Gram and cross-Gram of standardised residualised train/test features."""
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
    """Exact dual-kernel implementation of the pre-registered exp7 ridge model.

    The outer model and the inner 4-fold alpha tuning are mathematically the same
    as exp7's subject-z -> residualise -> standardise -> Ridge(alpha) with inner
    GroupKFold CV. Instead of SVD of an n x r Z matrix and an outer eigendecomp,
    we use the already-computed outer-train Gram G = Xtr Xtr^T and cross-Gram
    K = Xte Xtr^T. Inner folds centre the corresponding Gram blocks with
    P = I - 11^T/m, eigendecompose the centred Gram once per inner fold for all
    alphas, and the outer fit solves (G + alpha I) c = yres directly.
    """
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

    # Inner subject-unique 4-fold CV: same splits as exp7 (GroupKFold).
    inner = list(GroupKFold(n_splits=N_INNER).split(np.zeros(len(tr)), yres, groups=subjects[tr]))
    preds = np.zeros((len(yres), len(ALPHAS)), dtype=np.float64)
    for itr, ite in inner:
        G_II = G[np.ix_(itr, itr)]
        G_JI = G[np.ix_(ite, itr)]
        # Centre both Gram blocks: P_i G_II P_i and P_j G_JI P_i.
        GramA = G_II - G_II.mean(0)[None, :] - G_II.mean(1)[:, None] + G_II.mean()
        GramA = 0.5 * (GramA + GramA.T)
        Cross = G_JI - G_JI.mean(0)[None, :] - G_JI.mean(1)[:, None] + G_JI.mean()
        b = yres[itr]
        ym = float(b.mean())
        bc = b - ym
        lam, V = np.linalg.eigh(GramA)
        lam = np.maximum(lam, 0.0)
        proj = V.T @ bc
        C = Cross @ V
        preds[ite, :] = ym + C @ (proj[:, None] / (lam[:, None] + ALPHAS[None, :]))
    mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
    j = int(np.argmin(mses))
    best_a = float(ALPHAS[j])

    # Outer fit: dual ridge on the outer-training Gram matrix.
    coef = np.linalg.solve(G + best_a * np.eye(len(tr)), yres)
    return K @ coef + Dte @ by, best_a


def build_design(blocks: list[np.ndarray], clear_inputs: bool = False) -> np.ndarray:
    """Subject-z-score each block in place then concatenate, memory efficiently."""
    n = blocks[0].shape[0]
    total_p = sum(int(b.shape[1]) for b in blocks)
    Xz = np.empty((n, total_p), dtype=np.float32)
    off = 0
    for b in blocks:
        if b.shape[0] != n:
            raise SystemExit(f"feature rows {b.shape} != {n}")
        if not (b.dtype == np.float32 and b.flags.writeable):
            b = np.array(b, dtype=np.float32, copy=True)
        zscore_inplace(b)
        d = b.shape[1]
        Xz[:, off : off + d] = b
        off += d
    if clear_inputs:
        blocks.clear()
    return Xz


def run_model(name: str, blocks: list[np.ndarray], cov: np.ndarray, y: np.ndarray, subjects: np.ndarray, splits, reps: int, log_prefix: str = "", clear_inputs: bool = False) -> dict:
    """Run repeated outer CV for one feature configuration."""
    t0 = time.time()
    n = len(y)
    if any(b.shape[0] != n for b in blocks):
        raise SystemExit(f"{name}: feature rows do not match y ({n})")
    Xz = build_design(blocks, clear_inputs=clear_inputs)
    p = Xz.shape[1]
    print(f"{log_prefix}{name} n={n} p={p} design built in {time.time()-t0:.1f}s", flush=True)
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


def load_data(work_dir: str, max_subjects: int = 0):
    cohort = json.load(open(os.path.join(work_dir, "cohort.json")))
    rows = cohort["subjects"]
    if max_subjects:
        rows = rows[:max_subjects]
    have = [
        r
        for r in rows
        if os.path.exists(os.path.join(work_dir, "per_subject", f"{r['subject']}.npz"))
    ]
    if max_subjects:
        rows = have
    subjects = np.array([r["subject"] for r in rows], dtype=str)
    y = np.array([r["y_total"] for r in rows], dtype=np.float64)
    age = np.array([r["age"] for r in rows], dtype=np.float64)
    sex = np.array([r["sex"] for r in rows], dtype=np.float64)
    m_task = np.array([r["motion_task"] for r in rows], dtype=np.float64)
    m_rest = np.array([r["motion_rest"] for r in rows], dtype=np.float64)
    return cohort, rows, subjects, y, age, sex, m_task, m_rest


def load_features(work_dir: str, subjects: np.ndarray, max_subjects: int = 0, need_fmri: bool = True):
    X_task = X_rest = X_tfc = None
    if need_fmri:
        if max_subjects:
            task, rest, tfc = [], [], []
            for s in subjects:
                d = np.load(os.path.join(work_dir, "per_subject", f"{s}.npz"))
                task.append(d["task_activation"])
                rest.append(d["rest_fc"])
                tfc.append(d["task_fc"])
            X_task = np.stack(task, 0).astype(np.float32)
            X_rest = np.stack(rest, 0).astype(np.float32)
            X_tfc = np.stack(tfc, 0).astype(np.float32)
        else:
            X_task = np.load(os.path.join(work_dir, "X_task_activation.npy"))
            X_rest = np.load(os.path.join(work_dir, "X_rest_fc.npy"))
            X_tfc = np.load(os.path.join(work_dir, "X_task_fc.npy"))
    X_struct = np.load(os.path.join(work_dir, "X_struct.npy"))
    X_rel = np.load(os.path.join(work_dir, "X_rel_activation.npy"))
    rel_ok = np.load(os.path.join(work_dir, "rel_ok.npy")).astype(bool)
    motion_rel = np.load(os.path.join(work_dir, "motion_rel.npy")).astype(np.float64)
    return X_task, X_rest, X_tfc, X_struct, X_rel, rel_ok, motion_rel


# Canonical model definitions: blocks, covariates, description.
STRUCT_SLICES = [(0, 360, "thickness"), (360, 720, "area"), (720, 1080, "myelin"), (1080, 1097, "subcortical")]


def make_model(name: str, X_task, X_rest, X_tfc, X_struct, X_rel, cov_task, cov_rest, cov_rel, cov_stack, cov_struct):
    """Return (blocks, cov, description, feature_blocks, cov_names, needs_rel)."""
    struct_blocks = [X_struct[:, a:b] for a, b, _ in STRUCT_SLICES]
    if name == "task_activation":
        return [X_task], cov_task, "WM 2-back vs 0-back activation, 360 Glasser parcels", [360], ["age", "sex", "motion_task"], False
    if name == "rest_fc":
        return [X_rest], cov_rest, "4-run resting-state FC, 64,620 Glasser edges", [64620], ["age", "sex", "motion_rest"], False
    if name == "task_fc":
        return [X_tfc], cov_task, "2-run WM task FC, 64,620 Glasser edges", [64620], ["age", "sex", "motion_task"], False
    if name == "struct":
        return struct_blocks, cov_struct, "structural MRI alone: cortical thickness + surface area + myelin + subcortical volumes (per-block subject z)", [360, 360, 360, 17], ["age", "sex", "motion_mean"], False
    if name == "struct_thickness":
        return [X_struct[:, 0:360]], cov_struct, "structural MRI: cortical thickness alone (Glasser 360)", [360], ["age", "sex", "motion_mean"], False
    if name == "struct_area":
        return [X_struct[:, 360:720]], cov_struct, "structural MRI: midthickness surface area alone (Glasser 360)", [360], ["age", "sex", "motion_mean"], False
    if name == "struct_myelin":
        return [X_struct[:, 720:1080]], cov_struct, "structural MRI: T1w/T2w myelin map alone (Glasser 360)", [360], ["age", "sex", "motion_mean"], False
    if name == "struct_subcortical":
        return [X_struct[:, 1080:1097]], cov_struct, "structural MRI: 17 FreeSurfer aseg subcortical volumes", [17], ["age", "sex", "motion_mean"], False
    if name == "stack_task_struct":
        return [X_task] + struct_blocks, cov_stack, "task activation + structural MRI (thickness, area, myelin, subcortical), concatenated features", [360, 360, 360, 360, 17], ["age", "sex", "motion_task", "motion_rest"], False
    if name == "stack_task_rest":
        return [X_task, X_rest], cov_stack, "task activation + rest FC, concatenated features", [360, 64620], ["age", "sex", "motion_task", "motion_rest"], False
    if name == "stack_task_struct_rest":
        return [X_task] + struct_blocks + [X_rest], cov_stack, "task activation + structural MRI + rest FC, concatenated features", [360, 360, 360, 360, 17, 64620], ["age", "sex", "motion_task", "motion_rest"], False
    if name == "stack_all":
        return [X_task, X_tfc, X_rest], cov_stack, "task activation + task FC + rest FC, concatenated features", [360, 64620, 64620], ["age", "sex", "motion_task", "motion_rest"], False
    if name == "stack_all_struct":
        return [X_task, X_tfc] + struct_blocks + [X_rest], cov_stack, "task activation + task FC + structural MRI + rest FC, concatenated features", [360, 64620, 360, 360, 360, 17, 64620], ["age", "sex", "motion_task", "motion_rest"], False
    if name == "rel_activation":
        return [X_rel], cov_rel, "RELATIONAL task activation REL-MATCH (cope4), 360 Glasser parcels", [360], ["age", "sex", "motion_rel"], True
    if name == "stack_task_rel":
        return [X_task, X_rel], np.column_stack([cov_stack[:, 0], cov_stack[:, 1], cov_task[:, 2], cov_rel[:, 2]]), "WM task activation + RELATIONAL task activation REL-MATCH, concatenated features", [360, 360], ["age", "sex", "motion_task", "motion_rel"], True
    if name == "full_stack":
        return [X_task, X_rel, X_tfc] + struct_blocks + [X_rest], np.column_stack([cov_stack, cov_rel[:, 2]]), "full stack: WM activation + RELATIONAL activation + structural MRI + WM task FC + rest FC, concatenated features (L2 ridge)", [360, 360, 64620, 360, 360, 360, 17, 64620], ["age", "sex", "motion_task", "motion_rest", "motion_rel"], True
    raise KeyError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.expanduser("~/hcp_cache/exp8"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=996, help="target n (first n rows; relational models use first n rel-complete rows)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--max-subjects", type=int, default=0, help="pilot mode: first K per-subject rows")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--rel-subset", action="store_true", help="restrict any model to the rel-complete subset (same 979 people as relational models)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    out_dir = args.out_dir or os.path.join(repo, "experiments", "results")
    os.makedirs(out_dir, exist_ok=True)

    cohort, rows, subjects, y, age, sex, m_task, m_rest = load_data(args.work_dir, args.max_subjects)
    full_n = len(rows)
    if args.max_subjects:
        # per-subject pilot uses only extracted subjects
        full_n = len(rows)
    fmri_only_free = args.model in {"struct", "struct_thickness", "struct_area", "struct_myelin", "struct_subcortical", "rel_activation"}
    X_task, X_rest, X_tfc, X_struct, X_rel, rel_ok, motion_rel = load_features(args.work_dir, subjects, args.max_subjects, need_fmri=not fmri_only_free)

    # Which rows does this model use? Relational models use the complete-case subset
    # of the cohort, in the same sorted-ID order; others use the full cohort unless
    # --rel-subset asks for the same rel-complete people for an apples-to-apples check.
    needs_rel = args.model in {"rel_activation", "stack_task_rel", "full_stack"}
    use_rel_rows = needs_rel or args.rel_subset
    if use_rel_rows:
        idx = np.where(rel_ok[: len(subjects)])[0]
    else:
        idx = np.arange(len(subjects))

    target_n = min(args.n, len(idx))
    sel = idx[:target_n]
    n = len(sel)
    if n == 0:
        raise SystemExit("no subjects selected")
    subjects = subjects[sel]
    y = y[sel]
    age = age[sel]
    sex = sex[sel]
    m_task = m_task[sel]
    m_rest = m_rest[sel]
    motion_rel = motion_rel[sel]
    rel_ok = rel_ok[sel]
    if X_task is not None:
        X_task = X_task[sel]
        X_rest = X_rest[sel]
        X_tfc = X_tfc[sel]
    X_struct = X_struct[sel]
    X_rel = X_rel[sel]

    cov_task = np.column_stack([age, sex, m_task])
    cov_rest = np.column_stack([age, sex, m_rest])
    cov_rel = np.column_stack([age, sex, motion_rel])
    cov_stack = np.column_stack([age, sex, m_task, m_rest])
    cov_struct = np.column_stack([age, sex, 0.5 * (m_task + m_rest)])

    blocks, cov, desc, feature_blocks, cov_names, needs_rel = make_model(
        args.model, X_task, X_rest, X_tfc, X_struct, X_rel,
        cov_task, cov_rest, cov_rel, cov_stack, cov_struct,
    )
    if sum(b.shape[1] for b in blocks) != sum(feature_blocks):
        raise RuntimeError("feature block size mismatch")
    # Drop main-scope references so run_model can free raw blocks after building Xz.
    del X_task, X_rest, X_tfc, X_struct, X_rel

    n_tag = str(n)
    suffix = f"rel{n_tag}" if (use_rel_rows and not needs_rel) else f"n{n_tag}"
    out_path = os.path.join(out_dir, f"exp8_{args.model}_{suffix}.json")
    if os.path.exists(out_path) and not args.force:
        print(f"exists, skipping: {out_path}", flush=True)
        return

    print(
        f"model={args.model} n={n} p={sum(b.shape[1] for b in blocks)} reps={args.reps} "
        f"target mean={y.mean():.2f} sd={y.std():.2f} age={age.mean():.1f} male={sex.mean():.3f} "
        f"m_task={m_task.mean():.4f} m_rest={m_rest.mean():.4f}",
        flush=True,
    )
    splits = [make_subject_folds(n, args.seed + 1000 * rep, 10) for rep in range(args.reps)]
    # clear_inputs: free original block arrays once design is built (single-model process)
    r = run_model(args.model, blocks, cov, y, subjects, splits, args.reps, log_prefix=f"[{args.model} n={n}] ", clear_inputs=True)

    out = {
        "meta": {
            "experiment": "Exp 8 - Full HCP cohort, structural MRI and second task stack",
            "model": args.model,
            "description": desc,
            "target": "CogTotalComp_AgeAdj",
            "alpha_tuning": "inner 4-fold subject-unique CV, MSE, alphas 0.01..100000",
            "outer_cv": f"{args.reps} random subject-unique 10-fold partitions",
            "seed": args.seed,
            "n": n,
            "n_features": int(sum(feature_blocks)),
            "feature_blocks": feature_blocks,
            "covariates": cov_names,
            "needs_relational": needs_rel,
            "subset": "rel_complete" if use_rel_rows else "full_prefix",
            "cohort_definition": "HCP Young Adult 1200 complete WM cope11 + 4 rest runs + 2 WM task runs + 6 motion files + CogTotalComp_AgeAdj; sorted by subject ID; relational models use the rel-complete subset in the same order",
            "subset_rule": "first n sorted subject IDs",
            "target_mean": round(float(y.mean()), 4),
            "target_sd": round(float(y.std()), 4),
            "age_mean": round(float(age.mean()), 2),
            "male_fraction": round(float(sex.mean()), 3),
            "motion_task_mean": round(float(m_task.mean()), 4),
            "motion_rest_mean": round(float(m_rest.mean()), 4),
            "motion_rel_mean": round(float(np.nanmean(motion_rel)), 4),
        },
        "summary": r["summary"],
        "replicates": r["replicates"],
    }
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    s = r["summary"]
    print(
        f"SUMMARY {args.model} n={n}: median r={s['r']['median']:.4f} "
        f"95% CI [{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}] "
        f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} "
        f"hi/lo={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}% "
        f"runtime={s['runtime_s']}s",
        flush=True,
    )
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
