#!/usr/bin/env python3
"""Experiment 11: full-cohort (n=1,079) HCP-YA rest-FC model comparisons.

Models:
  ridge_age_sex_motion        pre-registered ridge (age, sex, head motion)
  ridge_age_sex               head motion removed
  ridge_age_sex_motion_icv    brain volume (ICV) added
  ridge_age_sex_icv           head motion removed + brain volume added
  enet_age_sex_motion         Dubois-style elastic net sensitivity
  rbf_age_sex_motion          RBF kernel ridge sensitivity

All models use the same target (CogTotalComp_AgeAdj), the same 1,079 subjects,
the same 20 family-batch-grouped 10-fold outer split designs (whole family-
disjoint batches held out; seeds 20261231 + 1000*rep), subject-level feature
z-scoring, training-fold confound residualisation with covariate add-back,
and tuning only inside outer-training folds. Inner tuning uses subject-unique
4-fold CV. No subject rows are written to the repository.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for sub in ["exp7_task", "exp8_hcp", "exp9_hcp"]:
    sys.path.insert(0, os.path.join(REPO, "experiments", sub))

from exp7_common import pearson  # noqa: E402
from exp8_common import ALPHAS, N_INNER, SEED, metrics_from_oof  # noqa: E402
from run_model_exp8 import (  # noqa: E402
    build_design,
    fit_predict_fold,
    residualized_gram,
    run_model,
)
from exp9_common import (  # noqa: E402
    family_batch_summary,
    load_family_batches,
    make_family_folds,
    make_lobo_folds,
)

CACHE = os.path.expanduser("~/hcp_cache/exp10")
OUT_DIR = os.path.join(CACHE, "results_exp10")
PARTS_DIR = os.path.join(OUT_DIR, "parts")
N_REPS = 20
N_FOLDS = 10
K_EDGES = 2000
RBF_GAMMA_FACTORS = (0.25, 0.5, 1.0, 2.0)
ENET_L1_RATIOS = (0.1, 0.5, 0.9)


def load_cache():
    X = np.load(os.path.join(CACHE, "X_rest_fc.npy"), mmap_mode="r")
    X = np.array(X, dtype=np.float32)
    m = np.load(os.path.join(CACHE, "meta.npz"), allow_pickle=True)
    return X, m


def load_cohort():
    X, m = load_cache()
    y = np.asarray(m["y_total"], dtype=np.float64)
    age = np.asarray(m["age"], dtype=np.float64)
    sex = np.asarray(m["sex"], dtype=np.float64)
    motion = np.asarray(m["motion_rest"], dtype=np.float64)
    icv = np.asarray(m["icv"], dtype=np.float64)
    subjects = np.asarray(m["subject"], dtype=str)
    batch_map = load_family_batches(CACHE)
    return X, y, age, sex, motion, icv, subjects, batch_map


def make_splits(subjects, batch_map, reps=N_REPS):
    return [make_family_folds(subjects, batch_map, SEED + 1000 * rep, N_FOLDS) for rep in range(reps)]


def fold_prep(Xz, y, cov, tr, te):
    """Same covariate handling, residualisation, standardisation and y add-back
    as exp8 fit_predict_fold."""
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
    return Xtr, Xte, yres, Dte @ by


def fit_predict_fold_enet(Xz, y, cov, subjects, tr, te, seed=0, k_edges=K_EDGES,
                          n_alphas=10, l1_ratios=ENET_L1_RATIOS):
    t0 = time.time()
    Xtr, Xte, yres, add = fold_prep(Xz, y, cov, tr, te)
    # Univariate screening on outer-training rows only.
    yc = yres - yres.mean()
    ynorm = float(np.sqrt((yc ** 2).sum())) + 1e-12
    xnorm = np.sqrt((Xtr.astype(np.float64) ** 2).sum(0)) + 1e-12
    num = Xtr.astype(np.float64).T @ yc
    corr = np.abs(num) / (xnorm * ynorm)
    k = min(k_edges, Xtr.shape[1])
    idx = np.argpartition(corr, -k)[-k:]
    Xs_tr = Xtr[:, idx]
    Xs_te = Xte[:, idx]
    # Alpha grid is built from the outer-training alpha_max only (same scale as
    # sklearn's default path but restricted to useful values to avoid tiny-alpha
    # overfitting blowups). Inner 4-fold subject-unique CV chooses l1_ratio/alpha.
    alpha_max = float(np.max(np.abs(Xs_tr.T @ yres)) / len(yres)) + 1e-12
    alphas = np.geomspace(alpha_max * 0.005, alpha_max * 0.8, n_alphas)
    inner = list(GroupKFold(n_splits=N_INNER).split(np.zeros(len(tr)), yres, groups=subjects[tr]))
    model = ElasticNetCV(
        l1_ratio=list(l1_ratios), alphas=alphas, cv=inner, max_iter=4000,
        tol=1e-2, precompute=True, n_jobs=1, random_state=seed, selection="cyclic",
    )
    model.fit(Xs_tr, yres)
    pred = model.predict(Xs_te) + add
    return pred, float(model.alpha_), float(model.l1_ratio_), {"screen_top_k": int(k), "alpha_max": round(alpha_max, 4), "sec": round(time.time() - t0, 1)}


def fit_predict_fold_rbf(Xz, y, cov, subjects, tr, te, gamma_factors=RBF_GAMMA_FACTORS):
    t0 = time.time()
    Xtr, Xte, yres, add = fold_prep(Xz, y, cov, tr, te)
    sq_tr = (Xtr.astype(np.float32) ** 2).sum(1).astype(np.float64)
    sq_te = (Xte.astype(np.float32) ** 2).sum(1).astype(np.float64)
    dot_tr = (Xtr @ Xtr.T).astype(np.float64)
    dot_te = (Xte @ Xtr.T).astype(np.float64)
    D2_tr = sq_tr[:, None] + sq_tr[None, :] - 2.0 * dot_tr
    D2_te = sq_te[:, None] + sq_tr[None, :] - 2.0 * dot_te
    np.maximum(D2_tr, 0.0, out=D2_tr)
    np.maximum(D2_te, 0.0, out=D2_te)
    med_d2 = float(np.median(D2_tr[np.triu_indices(len(tr), k=1)]))
    med_d2 = max(med_d2, 1e-8)
    gammas = [g / med_d2 for g in gamma_factors]

    inner = list(GroupKFold(n_splits=N_INNER).split(np.zeros(len(tr)), yres, groups=subjects[tr]))
    best = None
    for gamma in gammas:
        Ktr = np.exp(-gamma * D2_tr)
        preds = np.zeros((len(tr), len(ALPHAS)), dtype=np.float64)
        for itr, ite in inner:
            KII = Ktr[np.ix_(itr, itr)]
            KJI = Ktr[np.ix_(ite, itr)]
            mA = KII.mean()
            r = KII.mean(1, keepdims=True)
            c = KII.mean(0, keepdims=True)
            GramA = KII - r - c + mA
            GramA = 0.5 * (GramA + GramA.T)
            Cross = KJI - KJI.mean(1, keepdims=True) - c + mA
            b = yres[itr]
            ym = float(b.mean())
            lam, V = np.linalg.eigh(GramA)
            lam = np.maximum(lam, 0.0)
            proj = V.T @ (b - ym)
            C = Cross @ V
            preds[ite, :] = ym + C @ (proj[:, None] / (lam[:, None] + ALPHAS[None, :]))
        mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
        j = int(np.argmin(mses))
        cand = (float(mses[j]), gamma, float(ALPHAS[j]))
        if best is None or cand[0] < best[0]:
            best = cand
    _, gamma, alpha = best
    Ktr = np.exp(-gamma * D2_tr)
    Kte = np.exp(-gamma * D2_te)
    Ktr_mean0 = Ktr.mean(0)
    Ktr_mean = Ktr.mean()
    Kc = Ktr - Ktr_mean0[None, :] - Ktr.mean(1)[:, None] + Ktr_mean
    Kc = 0.5 * (Kc + Kc.T)
    Kcte = Kte - Kte.mean(1, keepdims=True) - Ktr_mean0[None, :] + Ktr_mean
    yc = yres - yres.mean()
    coef = np.linalg.solve(Kc + alpha * np.eye(len(tr)), yc)
    pred = Kcte @ coef + yres.mean() + add
    return pred, gamma, alpha, {"median_d2": round(med_d2, 4), "gamma_factor": round(gamma * med_d2, 4), "sec": round(time.time() - t0, 1)}


def evaluate_rep(kind, Xz, y, cov, subjects, folds, rep, seed=0):
    n = len(y)
    oof = np.full(n, np.nan)
    thresholds = np.zeros(n)
    params = []
    fold_r = []
    for fi, te in enumerate(folds):
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        if kind == "ridge":
            pred, p = fit_predict_fold(Xz, y, cov, subjects, tr, te)
            params.append({"alpha": p})
        elif kind == "enet":
            pred, alpha, l1, extra = fit_predict_fold_enet(Xz, y, cov, subjects, tr, te, seed=seed + 100 * rep + fi)
            params.append({"alpha": alpha, "l1_ratio": l1, **extra})
        elif kind == "rbf":
            pred, gamma, alpha, extra = fit_predict_fold_rbf(Xz, y, cov, subjects, tr, te)
            params.append({"alpha": alpha, "gamma": gamma, **extra})
        else:
            raise KeyError(kind)
        oof[te] = pred
        thresholds[te] = float(np.median(y[tr]))
        fold_r.append(round(pearson(pred, y[te]), 6))
    m = metrics_from_oof(oof, y, thresholds)
    m.update({"rep": rep, "fold_r": fold_r, "params": params})
    return m


def parse_reps(s: str):
    reps = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            reps.extend(range(int(a), int(b) + 1))
        elif part:
            reps.append(int(part))
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["ridge_age_sex_motion", "ridge_age_sex", "ridge_age_sex_motion_icv",
                             "ridge_age_sex_icv", "enet_age_sex_motion", "rbf_age_sex_motion"])
    ap.add_argument("--rep-list", default="0-19")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PARTS_DIR, exist_ok=True)

    X, y, age, sex, motion, icv, subjects, batch_map = load_cohort()
    batch_summary = family_batch_summary(subjects, batch_map)
    splits = make_splits(subjects, batch_map, N_REPS)
    cov_map = {
        "age": age, "sex": sex, "motion": motion, "icv": icv,
    }
    specs = {
        "ridge_age_sex_motion": dict(kind="ridge", cov=["age", "sex", "motion"], family="ridge",
                                     desc="Pre-registered ridge: rest FC, covariates age, sex and head motion (mean relative RMS)"),
        "ridge_age_sex": dict(kind="ridge", cov=["age", "sex"], family="ridge",
                              desc="Ridge sensitivity: head motion removed (covariates age, sex)"),
        "ridge_age_sex_motion_icv": dict(kind="ridge", cov=["age", "sex", "motion", "icv"], family="ridge",
                                         desc="Ridge sensitivity: brain volume (FS_IntraCranial_Vol) added to age, sex and head motion"),
        "ridge_age_sex_icv": dict(kind="ridge", cov=["age", "sex", "icv"], family="ridge",
                                  desc="Ridge sensitivity: head motion removed and brain volume added (covariates age, sex, ICV)"),
        "enet_age_sex_motion": dict(kind="enet", cov=["age", "sex", "motion"], family="elastic_net",
                                    desc="Dubois-style elastic net sensitivity: top-2000 training edges, ElasticNetCV (l1_ratio 0.1/0.5/0.9), covariates age, sex and head motion"),
        "rbf_age_sex_motion": dict(kind="rbf", cov=["age", "sex", "motion"], family="rbf_kernel_ridge",
                                   desc="RBF kernel ridge sensitivity: Gaussian kernel on standardised residual edges, gamma and alpha tuned inside outer-training folds, covariates age, sex and head motion"),
    }
    spec = specs[args.model]
    cov = np.column_stack([cov_map[c] for c in spec["cov"]])
    reps = parse_reps(args.rep_list)
    t0 = time.time()

    if spec["kind"] == "ridge":
        out_path = os.path.join(OUT_DIR, f"{args.model}.json")
        if os.path.exists(out_path) and not args.force:
            print("exists, skipping", out_path, flush=True)
            return
        # run_model subject-z-scores X in place, then runs the exp8 repeated-CV model.
        sub_splits = [splits[r] for r in reps]
        r = run_model(args.model, [X], cov, y, subjects, sub_splits, len(reps),
                      log_prefix=f"[{args.model}] ", clear_inputs=True)
        # map local rep index back to global rep ids
        for m, rid in zip(r["replicates"], reps):
            m["rep"] = rid
        out = {
            "meta": {
                "experiment": "Experiment 11 - Full-cohort HCP-YA rest FC models with family-batch folds",
                "model": args.model,
                "model_family": spec["family"],
                "description": spec["desc"],
                "target": "CogTotalComp_AgeAdj",
                "n": int(len(y)),
                "n_features": int(X.shape[1]),
                "feature_blocks": [int(X.shape[1])],
                "covariates": spec["cov"],
                "covariate_names": spec["cov"],
                "outer_cv": "family_batch_grouped_10fold",
                "outer_cv_description": f"{N_REPS} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)",
                "seed": SEED,
                "alpha_tuning": "inner 4-fold subject-unique CV, MSE, alphas 0.01..100000",
                "family_batch_summary": batch_summary,
                "pre_registered": args.model == "ridge_age_sex_motion",
                "sensitivity": args.model != "ridge_age_sex_motion",
                "role": "primary pre-registered model" if args.model == "ridge_age_sex_motion" else "sensitivity check (reported apart from primary)",
            },
            "summary": r["summary"],
            "replicates": r["replicates"],
        }
        # If reps are a full 0-19 run, compute CI and save directly.
        if len(reps) == N_REPS and sorted(reps) == list(range(N_REPS)):
            rv = np.array([m["r"] for m in out["replicates"]], dtype=float)
            out["summary"]["r"]["ci95_low"] = round(float(np.percentile(rv, 2.5)), 6)
            out["summary"]["r"]["ci95_high"] = round(float(np.percentile(rv, 97.5)), 6)
            out["summary"]["runtime_s"] = round(time.time() - t0, 1)
            tmp = out_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(out, f, indent=2)
            os.replace(tmp, out_path)
            s = out["summary"]
            print(f"SUMMARY {args.model} n={len(y)} median r={s['r']['median']:.4f} "
                  f"CI [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} "
                  f"mae={s['mae']['median']:.2f} hi/lo={s['hi_lo_formula']['median']:.2f}% "
                  f"emp={s['hi_lo_empirical']['median']:.2f}% runtime={s['runtime_s']}s", flush=True)
        else:
            for m in out["replicates"]:
                p = os.path.join(PARTS_DIR, f"{args.model}_ridge_rep{m['rep']:02d}.json")
                with open(p, "w") as f:
                    json.dump({"metrics": m, "meta": out["meta"]}, f, indent=2)
            print("wrote.", len(reps), "ridge rep parts", flush=True)
    else:
        Xz = build_design([X], clear_inputs=False)
        for rep in reps:
            p = os.path.join(PARTS_DIR, f"{args.model}_rep{rep:02d}.json")
            if os.path.exists(p) and not args.force:
                print("exists, skipping rep", rep, flush=True)
                continue
            t1 = time.time()
            m = evaluate_rep(spec["kind"], Xz, y, cov, subjects, splits[rep], rep, seed=SEED)
            out = {
                "metrics": m,
                "meta": {
                    "experiment": "Experiment 11 - Full-cohort HCP-YA rest FC models with family-batch folds",
                    "model": args.model,
                    "model_family": spec["family"],
                    "description": spec["desc"],
                    "target": "CogTotalComp_AgeAdj",
                    "n": int(len(y)),
                    "n_features": int(Xz.shape[1]),
                    "feature_blocks": [int(X.shape[1])],
                    "covariates": spec["cov"],
                    "covariate_names": spec["cov"],
                    "outer_cv": "family_batch_grouped_10fold",
                    "outer_cv_description": f"{N_REPS} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)",
                    "seed": SEED,
                    "alpha_tuning": "inner 4-fold subject-unique CV, MSE",
                    "family_batch_summary": batch_summary,
                    "pre_registered": False,
                    "sensitivity": True,
                    "role": "sensitivity check (reported apart from primary)",
                    "hyperparameter_grid": {
                        "k_edges": K_EDGES, "l1_ratios": list(ENET_L1_RATIOS), "alphas_n": 10,
                    } if spec["kind"] == "enet" else {
                        "gamma_factors": list(RBF_GAMMA_FACTORS), "alphas": [float(a) for a in ALPHAS],
                    },
                },
            }
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                json.dump(out, f, indent=2)
            os.replace(tmp, p)
            print(f"{args.model} rep {rep:02d}: r={m['r']:.4f} r2={m['r2']:.4f} mae={m['mae']:.2f} "
                  f"hi/lo={m['hi_lo_formula']:.2f}% emp={m['hi_lo_empirical']:.2f}% ({time.time()-t1:.1f}s)", flush=True)
    print(f"DONE {args.model} total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
