"""Experiment 10 nested regularised stacking and multi-task stacks.

Methods per subject set / atlas / outer-CV design:
  - base_task: pre-registered ridge on each task activation block alone
  - ridge_concat: pre-registered ridge on concatenated per-block z-scored features
  - nnls: nonnegative least-squares blend of base task models, with intercept,
    fitted on inner 4-fold out-of-fold base predictions inside each outer-train fold
  - nested_calibrated_blend: nonnegative simplex blend of base task models,
    then a linear slope/intercept calibration, all fitted on the same nested
    inner out-of-fold predictions inside each outer-train fold

The base task ridge uses the exact Experiment 8 inner alpha tuning. All outer
folds are family-batch-grouped (headline) or subject-unique (reference).
No outer-test subject enters scaling, alpha tuning, stack weights or calibration.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
from sklearn.model_selection import GroupKFold

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp8_common import (  # noqa: E402
    ALPHAS,
    N_INNER,
    SEED,
    make_subject_folds,
    metrics_from_oof,
    summarize_reps,
)
from run_model_exp8 import zscore_inplace  # noqa: E402
from exp9_common import family_batch_summary, load_family_batches, make_family_folds  # noqa: E402
from exp10_common import CONTRASTS, EXP8_DIR, EXP10_DIR, TASKS  # noqa: E402

RES = _REPO / "experiments" / "results"


def block_gram(Xz, Dtr, Dte, y, tr, te, cov, by):
    """Exact residualized_gram for one block with shared outer covariate model."""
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


def prepare_outer(cov, y, subjects, tr, te):
    cov_tr = cov[tr].copy()
    cov_te = cov[te].copy()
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
    inner = list(GroupKFold(n_splits=N_INNER).split(np.zeros(len(tr)), yres, groups=subjects[tr]))
    return Dtr, Dte, by, yres, inner


def fit_from_gram(G, K, Dtr, Dte, by, yres, inner):
    """Return alpha, outer-test y prediction, inner-OOF y prediction on outer-train."""
    G = 0.5 * (G + G.T)
    preds = np.zeros((len(yres), len(ALPHAS)), dtype=np.float64)
    for itr, ite in inner:
        G_II = G[np.ix_(itr, itr)]
        G_JI = G[np.ix_(ite, itr)]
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
    coef = np.linalg.solve(G + best_a * np.eye(len(yres)), yres)
    cov_tr_part = Dtr @ by
    cov_te_part = Dte @ by
    pred_te = K @ coef + cov_te_part
    inner_pred = preds[:, j] + cov_tr_part
    return best_a, pred_te, inner_pred


def fit_nnls_stack(P: np.ndarray, y: np.ndarray):
    pbar = P.mean(0)
    ybar = float(y.mean())
    w, _ = nnls(P - pbar, y - ybar)
    b = ybar - float(pbar @ w)
    return w, b


def fit_calibrated_blend(P: np.ndarray, y: np.ndarray):
    T = P.shape[1]
    if T == 1:
        w = np.ones(1, dtype=float)
    else:
        def obj(w):
            r = P @ w - y
            return float(r @ r)

        def grad(w):
            return 2.0 * (P.T @ (P @ w - y))

        x0 = np.ones(T) / T
        res = minimize(
            obj, x0, jac=grad, method="SLSQP",
            bounds=[(0.0, 1.0)] * T,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            options={"maxiter": 300, "ftol": 1e-11},
        )
        w = np.clip(res.x, 0.0, None)
        if w.sum() <= 0:
            w = np.ones(T) / T
        else:
            w = w / w.sum()
    blend = P @ w
    A = np.column_stack([blend, np.ones(len(y))])
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return w, float(a), float(b)


def finalize(rep_metrics: list[dict], n: int, n_features: int, reps: int) -> dict:
    summary = summarize_reps(rep_metrics, n, n_features, reps)
    rvals = np.array([m["r"] for m in rep_metrics], dtype=float)
    summary["r"]["ci95_low"] = round(float(np.percentile(rvals, 2.5)), 6)
    summary["r"]["ci95_high"] = round(float(np.percentile(rvals, 97.5)), 6)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["wm_rel", "all_tasks"])
    ap.add_argument("--atlas", required=True, choices=["glasser", "schaefer"])
    ap.add_argument("--cv", required=True, choices=["subject", "family10"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--loto-stack", action="store_true")
    ap.add_argument("--loto-concat", action="store_true")
    ap.add_argument("--out-dir", default=str(RES))
    ap.add_argument("--tag", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
    rows = cohort["subjects"]
    all_subjects = np.array([r["subject"] for r in rows], dtype=str)
    y_all = np.array([r["y_total"] for r in rows], dtype=np.float64)
    age_all = np.array([r["age"] for r in rows], dtype=np.float64)
    sex_all = np.array([r["sex"] for r in rows], dtype=np.float64)
    ok = np.load(os.path.join(EXP10_DIR, "task_ok.npy")).astype(bool)
    motion_all = np.load(os.path.join(EXP10_DIR, "motion_tasks.npy")).astype(np.float64)
    X = np.load(os.path.join(EXP10_DIR, "X_tasks_glasser.npy" if args.atlas == "glasser" else "X_tasks_schaefer.npy"))

    if args.config == "wm_rel":
        tasks = ["wm", "relational"]
        tis = [TASKS.index(t) for t in tasks]
        idx = np.where(ok[:, tis[0]] & ok[:, tis[1]])[0]
        if args.n:
            idx = idx[: args.n]
        cov_cols = [age_all[idx], sex_all[idx]] + [motion_all[idx, ti] for ti in tis]
        cov_names = ["age", "sex"] + [f"motion_{t}" for t in tasks]
        subset = "wm_rel_complete"
        subset_rule = f"first {len(idx)} WM+relational-complete cohort subjects in sorted order" if args.n else f"all {len(idx)} WM+relational-complete cohort subjects in sorted order"
    else:
        tasks = list(TASKS)
        tis = [TASKS.index(t) for t in tasks]
        idx = np.where(np.all(ok, axis=1))[0]
        cov_cols = [age_all[idx], sex_all[idx]] + [motion_all[idx, ti] for ti in tis]
        cov_names = ["age", "sex"] + [f"motion_{t}" for t in tasks]
        subset = "all_tasks_common_complete"
        subset_rule = f"all {len(idx)} subjects complete across all 7 task families in sorted order"

    n = len(idx)
    subjects = all_subjects[idx]
    y = y_all[idx]
    cov = np.column_stack(cov_cols)
    Xz_blocks = []
    for ti in tis:
        b = np.array(X[idx, ti, :], dtype=np.float32)
        zscore_inplace(b)
        Xz_blocks.append(b)
    p_each = Xz_blocks[0].shape[1]
    p_total = p_each * len(tasks)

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
        batch_summary = family_batch_summary(subjects, batch_map)
        splits = [make_family_folds(subjects, batch_map, args.seed + 1000 * rep, 10) for rep in range(args.reps)]
        outer_cv = "family_batch_grouped_10fold"
        outer_cv_desc = f"{args.reps} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)"
        family_source = (
            "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit 02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; "
            "20 family-disjoint batches built from HCP restricted Pedigree_ID)"
        )

    suffix = f"exp10_stack_{args.config}_{args.atlas}_{cv_tag}_n{n}"
    if args.tag:
        suffix += f"_{args.tag}"
    out_path = os.path.join(args.out_dir, suffix + ".json")
    if os.path.exists(out_path) and not args.force:
        print("exists, skipping", out_path, flush=True)
        return

    base_names = tasks
    loto_keys = []
    if args.config == "all_tasks" and args.loto_stack:
        for t in tasks:
            loto_keys += [f"loto_nnls_{t}", f"loto_blend_{t}"]
    if args.config == "all_tasks" and args.loto_concat:
        for t in tasks:
            loto_keys.append(f"loto_concat_{t}")

    methods = ["ridge_concat", "nnls", "nested_calibrated_blend"] + loto_keys
    all_methods = base_names + methods
    reps_out = {m: [] for m in all_methods}
    weights_nnls = []
    weights_blend = []
    slopes_blend = []
    intercepts_blend = []
    loto_weight_store = {k: [] for k in loto_keys}

    t0 = time.time()
    print(
        f"stack config={args.config} atlas={args.atlas} cv={args.cv} n={n} p={p_total} tasks={tasks} reps={args.reps} "
        f"loto_stack={args.loto_stack} loto_concat={args.loto_concat}",
        flush=True,
    )
    for rep in range(args.reps):
        tr0 = time.time()
        folds = splits[rep]
        oof = {m: np.full(n, np.nan, dtype=np.float64) for m in all_methods}
        thresholds = np.zeros(n, dtype=np.float64)
        rep_alphas = {t: [] for t in tasks}
        rep_alpha_concat = []
        rep_loto_alphas = {k: [] for k in loto_keys if k.startswith("loto_concat_")}
        rep_weights_nnls = []
        rep_weights_blend = []
        rep_slopes = []
        rep_intercepts = []
        rep_loto_w = {k: [] for k in loto_keys if not k.startswith("loto_concat_")}
        for te in folds:
            mask = np.zeros(n, dtype=bool)
            mask[te] = True
            tr = np.where(~mask)[0]
            Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
            Gs, Ks = [], []
            for bi in range(len(tasks)):
                G, K = block_gram(Xz_blocks[bi], Dtr, Dte, y, tr, te, cov, by)
                Gs.append(G)
                Ks.append(K)
            # Base task models.
            P_in = np.zeros((len(tr), len(tasks)), dtype=np.float64)
            P_te = np.zeros((len(te), len(tasks)), dtype=np.float64)
            for bi, t in enumerate(tasks):
                a, pte, ptr = fit_from_gram(Gs[bi], Ks[bi], Dtr, Dte, by, yres, inner)
                P_te[:, bi] = pte
                P_in[:, bi] = ptr
                oof[t][te] = pte
                rep_alphas[t].append(a)
            # Ridge on concatenated features.
            Gtot = sum(Gs)
            Ktot = sum(Ks)
            a_c, pte_c, _ = fit_from_gram(Gtot, Ktot, Dtr, Dte, by, yres, inner)
            oof["ridge_concat"][te] = pte_c
            rep_alpha_concat.append(a_c)
            # NNLS stack (free nonnegative weights + intercept), inner OOF calibration.
            w, b = fit_nnls_stack(P_in, y[tr])
            oof["nnls"][te] = P_te @ w + b
            rep_weights_nnls.append(w.copy())
            # Nested calibrated blend (simplex weights + slope/intercept).
            wb, sl, ic = fit_calibrated_blend(P_in, y[tr])
            oof["nested_calibrated_blend"][te] = sl * (P_te @ wb) + ic
            rep_weights_blend.append(wb.copy())
            rep_slopes.append(sl)
            rep_intercepts.append(ic)
            # Leave-one-task-out on the stackers.
            if args.config == "all_tasks" and args.loto_stack:
                for ei, t in enumerate(tasks):
                    cols = [c for c in range(len(tasks)) if c != ei]
                    P_in_s = P_in[:, cols]
                    P_te_s = P_te[:, cols]
                    w_s, b_s = fit_nnls_stack(P_in_s, y[tr])
                    oof[f"loto_nnls_{t}"][te] = P_te_s @ w_s + b_s
                    rep_loto_w[f"loto_nnls_{t}"].append(w_s.copy())
                    wb_s, sl_s, ic_s = fit_calibrated_blend(P_in_s, y[tr])
                    oof[f"loto_blend_{t}"][te] = sl_s * (P_te_s @ wb_s) + ic_s
                    rep_loto_w[f"loto_blend_{t}"].append(wb_s.copy())
            # Leave-one-task-out on ridge concatenation.
            if args.config == "all_tasks" and args.loto_concat:
                for ei, t in enumerate(tasks):
                    Gs_s = sum(Gs[c] for c in range(len(tasks)) if c != ei)
                    Ks_s = sum(Ks[c] for c in range(len(tasks)) if c != ei)
                    a_s, pte_s, _ = fit_from_gram(Gs_s, Ks_s, Dtr, Dte, by, yres, inner)
                    oof[f"loto_concat_{t}"][te] = pte_s
                    rep_loto_alphas[f"loto_concat_{t}"].append(a_s)
            thresholds[te] = float(np.median(y[tr]))

        for m in all_methods:
            if np.isnan(oof[m]).any():
                raise RuntimeError(f"missing OOF predictions for {m}")
            mm = metrics_from_oof(oof[m], y, thresholds)
            entry = {"rep": rep, **mm}
            entry["alphas"] = rep_alpha_concat if m == "ridge_concat" else (rep_alphas.get(m, []))
            if m == "nnls":
                entry["weights_mean"] = np.mean(rep_weights_nnls, axis=0).round(6).tolist()
                entry["weights_tasks"] = tasks
            elif m == "nested_calibrated_blend":
                entry["weights_mean"] = np.mean(rep_weights_blend, axis=0).round(6).tolist()
                entry["weights_tasks"] = tasks
                entry["calibration_slope_mean"] = round(float(np.mean(rep_slopes)), 6)
                entry["calibration_intercept_mean"] = round(float(np.mean(rep_intercepts)), 6)
            elif m in rep_loto_alphas and repr(rep_loto_alphas[m]):
                entry["alphas"] = rep_loto_alphas[m]
            reps_out[m].append(entry)
        weights_nnls.append(np.mean(rep_weights_nnls, axis=0))
        weights_blend.append(np.mean(rep_weights_blend, axis=0))
        slopes_blend.append(float(np.mean(rep_slopes)))
        intercepts_blend.append(float(np.mean(rep_intercepts)))
        for k in rep_loto_w:
            loto_weight_store[k].append(np.mean(rep_loto_w[k], axis=0))
        print(
            f"[{suffix}] rep {rep+1:02d}/{args.reps}: concat={oof_metrics_r(oof['ridge_concat'], y, thresholds):.4f} "
            f"nnls={oof_metrics_r(oof['nnls'], y, thresholds):.4f} blend={oof_metrics_r(oof['nested_calibrated_blend'], y, thresholds):.4f} "
            f"({time.time()-tr0:.1f}s)",
            flush=True,
        )

    models_out = {}
    for m in all_methods:
        if m in tasks:
            nf = p_each
        elif m.startswith("loto_"):
            nf = p_each * (len(tasks) - 1)
        else:
            nf = p_total
        summary = finalize(reps_out[m], n, nf, args.reps)
        summary["runtime_s"] = round(time.time() - t0, 1)
        if m in tasks:
            desc = f"{m} activation {CONTRASTS[m]['name']} ({CONTRASTS[m]['desc']}), {args.atlas} parcels, on stack subject set"
            smethod = "base_ridge"
        elif m == "ridge_concat":
            desc = f"ridge on concatenated task blocks ({', '.join(tasks)}), {args.atlas} parcels"
            smethod = "ridge_concat"
        elif m == "nnls":
            desc = f"NNLS blend of base task models ({', '.join(tasks)}) with intercept, weights calibrated on nested inner OOF predictions"
            smethod = "nnls"
        elif m == "nested_calibrated_blend":
            desc = f"nested-calibrated convex blend of base task models ({', '.join(tasks)}): simplex weights plus linear slope/intercept calibration on nested inner OOF predictions"
            smethod = "nested_calibrated_blend"
        elif m.startswith("loto_concat_"):
            ex = m[len("loto_concat_"):]
            desc = f"leave-one-task-out ridge concat excluding {ex}, {args.atlas} parcels"
            smethod = "loto_concat"
        elif m.startswith("loto_nnls_"):
            ex = m[len("loto_nnls_"):]
            desc = f"leave-one-task-out NNLS stack excluding {ex}"
            smethod = "loto_nnls"
        elif m.startswith("loto_blend_"):
            ex = m[len("loto_blend_"):]
            desc = f"leave-one-task-out nested-calibrated blend excluding {ex}"
            smethod = "loto_blend"
        else:
            desc, smethod = m, m
        entry = {"meta": {"method": smethod, "description": desc}, "summary": summary, "replicates": reps_out[m]}
        if m == "nnls":
            entry["mean_weights_tasks"] = tasks
            entry["mean_weights"] = np.mean(weights_nnls, axis=0).round(6).tolist()
        elif m == "nested_calibrated_blend":
            entry["mean_weights_tasks"] = tasks
            entry["mean_weights"] = np.mean(weights_blend, axis=0).round(6).tolist()
            entry["mean_calibration_slope"] = round(float(np.mean(slopes_blend)), 6)
        elif m in loto_weight_store and loto_weight_store[m]:
            entry["weights_tasks_remaining"] = [t for t in tasks if t not in m.split("_", 2)[-1]]
            entry["mean_weights"] = np.mean(loto_weight_store[m], axis=0).round(6).tolist()
        models_out[m] = entry

    meta = {
        "experiment": "Exp 10 - Stack gap, multi-task stacks, all HCP task families",
        "config": args.config,
        "atlas": args.atlas,
        "task_blocks": tasks,
        "task_contrasts": {t: CONTRASTS[t] for t in tasks},
        "target": "CogTotalComp_AgeAdj",
        "alpha_tuning": "base ridge: inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000",
        "outer_cv": outer_cv,
        "outer_cv_description": outer_cv_desc,
        "seed": args.seed,
        "n": n,
        "n_features_concat": p_total,
        "n_features_per_task": p_each,
        "covariates": cov_names,
        "subset": subset,
        "subset_rule": subset_rule,
        "target_mean": round(float(y.mean()), 4),
        "target_sd": round(float(y.std()), 4),
        "age_mean": round(float(age_all[idx].mean()), 2),
        "male_fraction": round(float(sex_all[idx].mean()), 3),
        "family_grouping_source": family_source,
        "family_batch_summary": batch_summary,
        "stacking_protocol": (
            "For each outer split, base task ridge models use alpha tuned by inner 4-fold subject-unique CV. "
            "Their inner out-of-fold predictions on the outer-training set calibrate the stacker: NNLS uses "
            "nonnegative weights with a free intercept; nested_calibrated_blend uses nonnegative weights summing "
            "to 1 followed by a linear slope/intercept calibration. Stacker weights/calibration use outer-training "
            "subjects only; the outer-test base predictions receive the same fitted blend and calibration."
        ),
        "per_subject_block_zscore_note": "Each feature block is z-scored within each subject (row-wise) before modelling; this is independent of n.",
    }
    out = {"meta": meta, "models": models_out}
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    for m in ["ridge_concat", "nnls", "nested_calibrated_blend"]:
        s = models_out[m]["summary"]
        print(
            f"SUMMARY {suffix} {m}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}] "
            f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} hi/lo={s['hi_lo_formula']['median']:.2f}% "
            f"emp={s['hi_lo_empirical']['median']:.2f}%",
            flush=True,
        )
    print(f"wrote {out_path}", flush=True)


def oof_metrics_r(oof, y, thresholds):
    return float(metrics_from_oof(oof, y, thresholds)["r"])


if __name__ == "__main__":
    main()
