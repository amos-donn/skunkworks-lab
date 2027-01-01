"""Run Experiment 22 external within-cohort ceiling and HCP-stack-recipe tests.

Two primary tests on OpenNeuro ds004469 (n=42 with resting run, Sternberg
working-memory run and WAIS-IV Global IQ):

  1. Within-cohort ceiling: direct nested-CV ridge on the concatenated
     row-z-scored fixed-parcel blocks (Schaefer-200 task, Schaefer-1000 task,
     Schaefer-200 resting edges; 21,100 features) with age, sex and the two
     run-specific mean-FD covariates.  No stack constraint.  This is the
     upper reference for these available feature blocks, not an absolute
     ceiling for every possible model.
  2. HCP 0.6802 stack recipe rebuilt on the new cohort's own folds: the
     Schaefer-200 task score, Schaefer-1000 task score and Schaefer-200 rest
     score are each fitted with the exp11/exp18 ridge recipe inside outer
     training folds; NNLS weights with free intercept are fitted on inner
     OOF base scores strictly inside the outer-training fold and applied to
     the outer test fold.  HCP weights cannot be applied unchanged because
     the HCP record stack uses five task scales and 86 contrasts, while
     ds004469 has one working-memory task and two parcel scales.  This is
     therefore a recipe-level transfer test, as requested ("the HCP 0.6802
     stack's recipe rebuilt on the new cohort's own folds").

Outer CV: 20 repeated 6-fold subject-unique splits, fixed seeds.  Primary
point estimate uses each subject's mean OOF prediction over the 20 repeats;
1,000 subject-resamples give the bootstrap 95% CI; per-repeat summaries are
also stored.  Aggregate JSON only; no subject-level rows or IDs enter git.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from sklearn.model_selection import GroupKFold

import exp22_external_common as C
from exp18_external_common import metrics, zscore_rows
from exp18_external_models import (
    apply_nnls_stack,
    fit_nnls_stack,
    fit_ridge_full,
    predict_ridge,
)

MODELS = ["task200", "task1000", "rest200", "hcp_stack_recipe", "within_cohort_ceiling"]
LABELS = {
    "task200": "Schaefer-200 task score (Retention > baseline ridge)",
    "task1000": "Schaefer-1000 task score (Retention > baseline ridge)",
    "rest200": "Schaefer-200 rest score (19,900 resting edges ridge)",
    "hcp_stack_recipe": "HCP 0.6802 stack recipe rebuilt on external folds (NNLS of task200, task1000, rest200)",
    "within_cohort_ceiling": "Within-cohort ceiling (direct ridge on task200 + task1000 + rest200 parcel features)",
}


def _rowz(X, mask=None):
    """Row-z score features, optionally over present parcels only.

    Missing parcels (outside the native EPI slab) are set to 0 after row-z,
    so they have a neutral value in training-standardized feature space.
    """
    X = np.asarray(X, dtype=np.float32)
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(X.shape[0]):
        if mask is None:
            m = np.ones(X.shape[1], dtype=bool)
        else:
            m = np.asarray(mask[i], dtype=bool)
        if int(m.sum()) < 10:
            raise RuntimeError("too few present features for row-z")
        v = X[i, m].astype(np.float64)
        mu = float(v.mean())
        sd = float(v.std())
        if sd < 1e-8:
            sd = 1.0
        out[i, m] = ((v - mu) / sd).astype(np.float32)
        out[i, ~m] = 0.0
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite row-z features")
    return out


def _r2_mae(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    mae = float(np.mean(np.abs(y - p)))
    r = float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else float("nan")
    return r, r2, mae


def _boot(vals, seed, n_boot=C.N_BOOT):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "median": round(float(np.median(a)), 6),
        "mean": round(float(np.mean(a)), 6),
        "ci95_low": round(float(np.percentile(a, 2.5)), 6),
        "ci95_high": round(float(np.percentile(a, 97.5)), 6),
    }


def bootstrap_metrics(y, p, n_boot=C.N_BOOT, seed=C.SEED_BOOT):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    r, r2, mae = _r2_mae(y, p)
    rng = np.random.default_rng(seed)
    rs, r2s, maes = [], [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, pt = y[idx], p[idx]
        if yt.std() == 0 or pt.std() == 0:
            continue
        rr, rr2, mm = _r2_mae(yt, pt)
        rs.append(rr); r2s.append(rr2); maes.append(mm)
    return {
        "n": int(n),
        "r": round(float(r), 6),
        "r2": round(float(r2), 6),
        "mae": round(float(mae), 6),
        "pred_mean": round(float(p.mean()), 4),
        "pred_sd": round(float(p.std()), 4),
        "target_mean": round(float(y.mean()), 4),
        "target_sd": round(float(y.std()), 4),
        "bootstrap": {
            "n_boot": int(n_boot), "seed": int(seed),
            "r": _boot(rs, seed), "r2": _boot(r2s, seed), "mae": _boot(maes, seed),
        },
    }


def _repeat_summary(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "median": round(float(np.median(a)), 6),
        "mean": round(float(np.mean(a)), 6),
        "q25": round(float(np.percentile(a, 25)), 6),
        "q75": round(float(np.percentile(a, 75)), 6),
        "min": round(float(np.min(a)), 6),
        "max": round(float(np.max(a)), 6),
        "ci95_low": round(float(np.percentile(a, 2.5)), 6),
        "ci95_high": round(float(np.percentile(a, 97.5)), 6),
    }


def make_subject_folds(n, seed, n_folds=C.N_FOLDS):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = [np.sort(perm[i::n_folds]) for i in range(n_folds)]
    if any(len(f) == 0 for f in folds):
        raise RuntimeError("empty fold")
    return folds


def _fit_base_models(Xs, ys, covs, tr, subjects):
    """Fit the three base ridge models on training rows; return models, preds, alphas."""
    models, alphas = {}, {}
    for k in ["task200", "task1000", "rest200"]:
        cov_k = covs[k]
        m = fit_ridge_full(Xs[k][tr], ys[tr], cov_k[tr], inner_groups=subjects[tr])
        models[k] = m
        alphas[k] = float(m["alpha"])
    return models, alphas


def _predict_base(models, Xs, covs, te):
    return {k: predict_ridge(models[k], Xs[k][te], covs[k][te]) for k in ["task200", "task1000", "rest200"]}


def _inner_stack_weights(Xs, y, covs, tr, subjects_tr, seed):
    """Inner OOF base scores inside outer-train; return NNLS weights/intercept."""
    n_tr = len(tr)
    inner = list(GroupKFold(n_splits=C.INNER).split(np.zeros(n_tr), y[tr], groups=subjects_tr))
    inner_oof = {k: np.full(n_tr, np.nan, dtype=np.float64) for k in ["task200", "task1000", "rest200"]}
    for itr, ite in inner:
        gtr = tr[itr]; gte = tr[ite]
        for k in ["task200", "task1000", "rest200"]:
            m = fit_ridge_full(
                Xs[k][gtr], y[gtr], covs[k][gtr], inner_groups=subjects_tr[itr]
            )
            inner_oof[k][ite] = predict_ridge(m, Xs[k][gte], covs[k][gte])
    if not all(np.isfinite(v).all() for v in inner_oof.values()):
        raise RuntimeError("incomplete inner OOF base scores")
    P = np.column_stack([inner_oof["task200"], inner_oof["task1000"], inner_oof["rest200"]])
    w, b = fit_nnls_stack(P, y[tr])
    return w.astype(float), float(b)


def _alpha_summary(vals):
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return {"n_fits": 0, "note": "not a single ridge fit (NNLS stack of base scores)"}
    from collections import Counter
    counts = Counter(float(v) for v in a)
    return {
        "n_fits": int(len(a)),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(np.mean(a)), 4),
        "most_common": float(counts.most_common(1)[0][0]),
        "most_common_fraction": round(float(counts.most_common(1)[0][1] / len(a)), 3),
        "counts": {str(k): int(v) for k, v in sorted(counts.items())},
    }


def main():
    t0 = time.time()
    f = np.load(os.path.join(C.EXP22_DIR, "features.npz"), allow_pickle=True)
    ids = np.asarray([str(x) for x in f["ids"]])
    groups = np.asarray([str(x) for x in f["groups"]])
    y = np.asarray(f["y"], dtype=np.float64)
    age = np.asarray(f["age"], dtype=np.float64)
    sex = np.asarray(f["sex"], dtype=np.float64)
    fd_rest = np.asarray(f["fd_rest"], dtype=np.float64)
    fd_task = np.asarray(f["fd_task"], dtype=np.float64)
    n = len(y)
    if n != 42:
        raise RuntimeError(f"expected 42 usable subjects, got {n}")
    rest_mask = np.asarray(f["rest_present_200"], dtype=bool) if "rest_present_200" in f.files else np.ones((n, 200), dtype=bool)
    t200_mask = np.asarray(f["task_present_200"], dtype=bool) if "task_present_200" in f.files else np.ones((n, 200), dtype=bool)
    t1000_mask = np.asarray(f["task_present_1000"], dtype=bool) if "task_present_1000" in f.files else np.ones((n, 1000), dtype=bool)
    coverage = {
        "rest_min_present": int(rest_mask.sum(axis=1).min()),
        "rest_missing_parcel_cells": int((~rest_mask).sum()),
        "task200_min_present": int(t200_mask.sum(axis=1).min()),
        "task200_missing_parcel_cells": int((~t200_mask).sum()),
        "task1000_min_present": int(t1000_mask.sum(axis=1).min()),
        "task1000_mean_present": round(float(t1000_mask.sum(axis=1).mean()), 2),
        "task1000_missing_parcel_cells": int((~t1000_mask).sum()),
        "note": "Native 33/34-slice EPI slabs do not cover every cortical parcel in every run. Present parcels are used for within-subject row-z; missing parcels are set to 0 after row-z (neutral in standardized feature space). Missing/flat rest parcels are set to a zero time series before FC; edges involving such a parcel have r=0. No subject was excluded for coverage.",
    }

    Xs = {
        "task200": _rowz(f["task_beta200"], t200_mask),
        "task1000": _rowz(f["task_beta1000"], t1000_mask),
        "rest200": _rowz(f["rest_edges"]),
    }
    Xs["within_cohort_ceiling"] = np.ascontiguousarray(
        np.concatenate([Xs["task200"], Xs["task1000"], Xs["rest200"]], axis=1),
        dtype=np.float32,
    )
    covs = {
        "task200": np.column_stack([age, sex, fd_task]),
        "task1000": np.column_stack([age, sex, fd_task]),
        "rest200": np.column_stack([age, sex, fd_rest]),
        "within_cohort_ceiling": np.column_stack([age, sex, fd_rest, fd_task]),
    }
    cov_names = {
        "task200": ["age", "sex", "mean_fd_task"],
        "task1000": ["age", "sex", "mean_fd_task"],
        "rest200": ["age", "sex", "mean_fd_rest"],
        "within_cohort_ceiling": ["age", "sex", "mean_fd_rest", "mean_fd_task"],
    }
    subjects = ids.copy()

    oofs = {m: np.full((C.N_REPS, n), np.nan, dtype=np.float64) for m in MODELS}
    rep_metrics = {m: [] for m in MODELS}
    alphas = {m: [] for m in MODELS}
    weights_rows = []
    fold_counts = []

    for rep in range(C.N_REPS):
        t_rep = time.time()
        folds = make_subject_folds(n, C.SEED_EXP22 + 1000 * rep)
        fold_counts.append([len(x) for x in folds])
        for te in folds:
            tr = np.setdiff1d(np.arange(n), te)
            # Base models on full outer-train for outer-test predictions.
            base_models, a_base = _fit_base_models(Xs, y, covs, tr, subjects)
            pred_te = _predict_base(base_models, Xs, covs, te)
            for k in ["task200", "task1000", "rest200"]:
                oofs[k][rep, te] = pred_te[k]
                alphas[k].append(a_base[k])
            # Inner OOF stack weights strictly inside outer-train.
            w, b = _inner_stack_weights(Xs, y, covs, tr, subjects[tr], seed=C.SEED_EXP22 + 1000 * rep)
            Pte = np.column_stack([pred_te["task200"], pred_te["task1000"], pred_te["rest200"]])
            oofs["hcp_stack_recipe"][rep, te] = apply_nnls_stack(Pte, w, b)
            weights_rows.append({"rep": rep, "w_task200": float(w[0]), "w_task1000": float(w[1]), "w_rest200": float(w[2]), "intercept": float(b)})
            # Ceiling direct ridge on concatenated features.
            m_ceil = fit_ridge_full(
                Xs["within_cohort_ceiling"][tr], y[tr], covs["within_cohort_ceiling"][tr],
                inner_groups=subjects[tr],
            )
            oofs["within_cohort_ceiling"][rep, te] = predict_ridge(
                m_ceil, Xs["within_cohort_ceiling"][te], covs["within_cohort_ceiling"][te]
            )
            alphas["within_cohort_ceiling"].append(float(m_ceil["alpha"]))
        for m in MODELS:
            if not np.isfinite(oofs[m][rep]).all():
                raise RuntimeError(f"incomplete OOF for {m} rep {rep}")
            r, r2, mae = _r2_mae(y, oofs[m][rep])
            rep_metrics[m].append({"rep": rep, "r": round(r, 6), "r2": round(r2, 6), "mae": round(mae, 6)})
        print(
            f"rep {rep+1}/{C.N_REPS} done in {time.time()-t_rep:.1f}s; "
            + " ".join(f"{m}={rep_metrics[m][-1]['r']:.3f}" for m in MODELS),
            flush=True,
        )

    # Per-model aggregate summaries.
    out_models = {}
    mean_oofs = {}
    for m in MODELS:
        mean_oof = oofs[m].mean(axis=0)
        mean_oofs[m] = mean_oof
        prim = bootstrap_metrics(y, mean_oof)
        rvals = [x["r"] for x in rep_metrics[m]]
        r2vals = [x["r2"] for x in rep_metrics[m]]
        maivals = [x["mae"] for x in rep_metrics[m]]
        out_models[m] = {
            "label": LABELS[m],
            "covariates": cov_names.get(m, ["age", "sex", "mean_fd_rest", "mean_fd_task"]),
            "n_features_by_block": (
                {"task200": 200, "task1000": 1000, "rest200": 19900}
                if m in ("hcp_stack_recipe", "within_cohort_ceiling")
                else {"task200": 200} if m == "task200"
                else {"task1000": 1000} if m == "task1000"
                else {"rest200": 19900}
            ),
            "primary_mean_oof_across_20_repeats": prim,
            "bootstrap_ci": prim["bootstrap"],
            "repeats": {
                "n_reps": C.N_REPS, "n_folds": C.N_FOLDS,
                "r": _repeat_summary(rvals),
                "r2": _repeat_summary(r2vals),
                "mae": _repeat_summary(maivals),
                "per_rep": rep_metrics[m],
            },
            "alpha_summary": _alpha_summary(alphas[m]),
        }
    np.savez_compressed(
        os.path.join(C.EXP22_DIR, "oof_predictions.npz"),
        ids=ids, y=y,
        **{f"oof_{m}": oofs[m] for m in MODELS},
        **{f"mean_oof_{m}": mean_oofs[m] for m in MODELS},
    )
    weights = {k: [row[k] for row in weights_rows] for k in weights_rows[0]}
    out_models["hcp_stack_recipe"]["stacks"] = {
        "n_outer_folds": len(weights_rows),
        "inputs": ["task200", "task1000", "rest200"],
        "recipe": "NNLS weights + free intercept fitted on inner 4-fold OOF base scores strictly inside each outer-training fold; base ridge models fitted with exp11/exp18 recipe (training-fold covariate residualisation, standardisation, inner 4-fold subject-unique alpha tuning, covariate add-back).",
        "weights_summary": {
            "task200": _repeat_summary(weights["w_task200"]),
            "task1000": _repeat_summary(weights["w_task1000"]),
            "rest200": _repeat_summary(weights["w_rest200"]),
            "intercept": _repeat_summary(weights["intercept"]),
            "fraction_positive": {
                "task200": round(float(np.mean(np.array(weights["w_task200"]) > 0)), 4),
                "task1000": round(float(np.mean(np.array(weights["w_task1000"]) > 0)), 4),
                "rest200": round(float(np.mean(np.array(weights["w_rest200"]) > 0)), 4),
            },
        },
    }

    # Correlations among mean OOF predictions and target.
    corr = {}
    keys = MODELS + ["y"]
    arrs = {k: (y if k == "y" else mean_oofs[k]) for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            corr[f"{a}_vs_{b}"] = round(float(np.corrcoef(arrs[a], arrs[b])[0, 1]), 6)

    # Paired differences stack vs ceiling across repeats and on mean OOF.
    dr = np.array([rep_metrics["within_cohort_ceiling"][i]["r"] - rep_metrics["hcp_stack_recipe"][i]["r"] for i in range(C.N_REPS)])
    paired = {
        "label": "within-cohort ceiling minus HCP-stack recipe (per-repeat paired)",
        "median_delta_r": round(float(np.median(dr)), 6),
        "ci95_low": round(float(np.percentile(dr, 2.5)), 6),
        "ci95_high": round(float(np.percentile(dr, 97.5)), 6),
        "n_reps_ceiling_better": int((dr > 0).sum()),
        "delta_r_mean_oof": round(
            out_models["within_cohort_ceiling"]["primary_mean_oof_across_20_repeats"]["r"]
            - out_models["hcp_stack_recipe"]["primary_mean_oof_across_20_repeats"]["r"], 6
        ),
    }

    # Group breakdown (single site: no site/scanner breakdown possible).
    group_breakdown = {}
    for g in sorted(set(groups.tolist())):
        mask = groups == g
        block = {"n": int(mask.sum()), "iq_mean": round(float(y[mask].mean()), 3), "iq_sd": round(float(y[mask].std(ddof=1)), 3)}
        for m in MODELS:
            r, r2, mae = _r2_mae(y[mask], mean_oofs[m][mask])
            block[m] = {"r": round(r, 6), "r2": round(r2, 6), "mae": round(mae, 6)}
        group_breakdown[g] = block

    results = {
        "meta": {
            "experiment": "Experiment 22 - external task+rest+IQ cohort",
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed_cv": C.SEED_EXP22, "seed_bootstrap": C.SEED_BOOT,
            "n_boot": C.N_BOOT, "n_reps": C.N_REPS, "n_folds": C.N_FOLDS,
            "aggregate_only": True,
            "record_unchanged": "0.6802 (HCP within-cohort record; exp22 is external only and does not change the record)",
        },
        "dataset_audit": {
            "requested_first": "Enhanced Nathan Kline Institute Rockland Sample, OpenNeuro ds000030",
            "ds000030_true_identity": "UCLA Consortium for Neuropsychiatric Phenomics LA5c Study (not Enhanced NKI Rockland)",
            "ds000030_counts": {
                "participants": 272, "rest_flagged": 268, "scap_workmem_flagged": 268,
                "fsiq_available": False,
                "note": "phenotype/wais.tsv has 57 raw subtest/timing columns; no FSIQ/IQ/full-scale column exists in any of the 52 phenotype TSV headers. No derivatives; raw NIfTI only.",
            },
            "other_sources": C.NO_DUA_SOURCES_CHECKED,
            "chosen_dataset": {
                "openneuro_id": C.DATASET, "name": C.DATASET_NAME,
                "doi": C.DATASET_DOI, "license": C.DATASET_LICENSE,
                "why": "Openly downloadable CC0, no DUA; has resting-state and Sternberg working-memory task fMRI plus WAIS-IV Global IQ (participants.tsv IQ column). 42 of 74 participants have the dataset's own usable flags for rest and task, nonmissing IQ, age and sex, and HTTP-verified files. Raw BOLD only; no derivatives were published.",
                "total_participants": 74, "n_rest_flag": 46, "n_task_flag": 62,
                "n_iq": 60, "n_all_three": 42,
                "http_verified_usable": 42,
                "download_size_gb_rest_task_events_pheno": 4.76,
                "raw_images_committed": False,
            },
            "cohort_counts": {
                "n": n, "group": {g: int((groups == g).sum()) for g in sorted(set(groups.tolist()))},
                "sex_M": int((sex == 1).sum()), "sex_F": int((sex == 0).sum()),
                "age_mean_sd": [round(float(age.mean()), 2), round(float(age.std(ddof=1)), 2)],
                "age_range": [round(float(age.min()), 1), round(float(age.max()), 1)],
                "iq_mean_sd": [round(float(y.mean()), 2), round(float(y.std(ddof=1)), 2)],
                "iq_range": [round(float(y.min()), 1), round(float(y.max()), 1)],
                "n_sites": C.N_SITES, "n_scanners": C.N_SCANNERS, "scanner": C.SCANNER,
            },
        },
        "feature_recipe": {
            "parcels": "fixed Schaefer-2018 7-network parcels at 200 and 1000 (FSL MNI152 2 mm atlas, nearest-neighbour resampled to each native EPI grid)",
            "task_run": "Sternberg working-memory run (190 volumes, TR 2.0 s, 34 slices); events Coding/Retention/Test; task contrast = Retention > implicit baseline beta (canonical HRF); some Schaefer-1000 parcels outside the 34-slice EPI slab are masked to neutral 0 after within-subject row-z",
            "rest_run": "resting run (200 volumes, TR 2.0 s, 33 slices); Schaefer-200 parcel FC, nuisance OLS (intercept, linear/quadratic, 6 motion + derivatives), 0.01-0.08 Hz Butterworth bandpass, Fisher z, 19,900 strict upper-triangle edges",
            "row_z": f"Each subject's feature block is z-scored across present features before ridge modelling (same as HCP exp11/exp18 recipe). Parcel coverage: rest Sch-200 min {coverage['rest_min_present']}/200 ({coverage['rest_missing_parcel_cells']} missing parcel cells); task Sch-200 min {coverage['task200_min_present']}/200 ({coverage['task200_missing_parcel_cells']} missing cells); task Sch-1000 min {coverage['task1000_min_present']}/1000, mean {coverage['task1000_mean_present']} ({coverage['task1000_missing_parcel_cells']} missing cells). Missing parcels are set to 0 after within-subject row-z (neutral in standardized feature space); no subject was excluded for coverage.",
            "parcel_coverage": coverage,
            "rest_missing_note": "One rest parcel cell is missing/flat across the 42 subjects (min 199/200 present); its parcel time series is set to zero before FC, so edges involving that parcel have r=0. All other rest parcels are present in every subject.",
            "target": C.TARGET_DESC,
            "covariates": "Same HCP-style covariates: age and sex; task scores additionally control mean FD of the task run; rest score controls mean FD of the rest run; ceiling controls both mean FDs.",
            "preprocessing": "Raw ds004469 BOLD only: affine MI EPI-to-MNI registration, per-volume rigid motion correction, parcel means; no T1w downloaded. No WM/CSF aCompCor, no slice-timing correction, no spatial smoothing. UNAM's paper used C-PAC/fMRIPrep but those derivatives are not shared.",
            "n_features": {"task200": 200, "task1000": 1000, "rest200": 19900, "ceiling_concat": 21100, "stack_inputs": 3},
            "band": C.REST_BAND, "contrast": C.TASK_CONTRAST_NAME,
            "contrast_note": C.TASK_CONTRAST_NOTE,
        },
        "protocol": {
            "cv": "20 repeated 6-fold subject-unique splits (all models share folds inside each repeat)",
            "inner_alpha": "4-fold subject-unique inner CV strictly inside each outer-training fold; alpha grid 0.01-100000; MSE selection",
            "ridge_recipe": "training-fold covariate residualisation, training standardisation, ridge via dual Gram solve, covariate add-back (same exp11/exp18 recipe)",
            "hcp_stack_recipe_test": "zero-shot recipe transfer: no HCP subject or HCP model weight enters; the three base scores are rebuilt on external folds and NNLS stack weights are fitted on inner OOF base scores inside each outer-training fold. This is recipe-level transfer, not weight-level zero-shot transfer, because the HCP 0.6802 stack uses five task scales + 86 contrasts while ds004469 has one task and two parcel scales.",
            "ceiling_test": "within-cohort direct ridge on concatenated task200 + task1000 + rest200 features with age, sex and both run mean FDs; nested CV; no NNLS constraint. It is the within-cohort upper reference for these feature blocks, not a universal ceiling.",
            "primary_point": "each subject's mean OOF prediction across the 20 repeats",
            "bootstrap": "1,000 subject-bootstrap resamples of the mean OOF prediction vector; percentile 95% CI; per-repeat r distribution also reported",
        },
        "models": out_models,
        "primary_tests": {
            "within_cohort_ceiling": {
                "point_r": out_models["within_cohort_ceiling"]["primary_mean_oof_across_20_repeats"]["r"],
                "bootstrap_ci95": [
                    out_models["within_cohort_ceiling"]["bootstrap_ci"]["r"]["ci95_low"],
                    out_models["within_cohort_ceiling"]["bootstrap_ci"]["r"]["ci95_high"],
                ],
                "repeat_r_median": out_models["within_cohort_ceiling"]["repeats"]["r"]["median"],
                "repeat_r_ci95": [
                    out_models["within_cohort_ceiling"]["repeats"]["r"]["ci95_low"],
                    out_models["within_cohort_ceiling"]["repeats"]["r"]["ci95_high"],
                ],
                "note": LABELS["within_cohort_ceiling"],
            },
            "hcp_06802_stack_recipe_rebuilt_on_external_folds": {
                "point_r": out_models["hcp_stack_recipe"]["primary_mean_oof_across_20_repeats"]["r"],
                "bootstrap_ci95": [
                    out_models["hcp_stack_recipe"]["bootstrap_ci"]["r"]["ci95_low"],
                    out_models["hcp_stack_recipe"]["bootstrap_ci"]["r"]["ci95_high"],
                ],
                "repeat_r_median": out_models["hcp_stack_recipe"]["repeats"]["r"]["median"],
                "repeat_r_ci95": [
                    out_models["hcp_stack_recipe"]["repeats"]["r"]["ci95_low"],
                    out_models["hcp_stack_recipe"]["repeats"]["r"]["ci95_high"],
                ],
                "note": LABELS["hcp_stack_recipe"],
            },
            "paired_ceiling_minus_stack": paired,
        },
        "base_scores": {
            "task200": {
                "point_r": out_models["task200"]["primary_mean_oof_across_20_repeats"]["r"],
                "bootstrap_ci95": [out_models["task200"]["bootstrap_ci"]["r"]["ci95_low"], out_models["task200"]["bootstrap_ci"]["r"]["ci95_high"]],
            },
            "task1000": {
                "point_r": out_models["task1000"]["primary_mean_oof_across_20_repeats"]["r"],
                "bootstrap_ci95": [out_models["task1000"]["bootstrap_ci"]["r"]["ci95_low"], out_models["task1000"]["bootstrap_ci"]["r"]["ci95_high"]],
            },
            "rest200": {
                "point_r": out_models["rest200"]["primary_mean_oof_across_20_repeats"]["r"],
                "bootstrap_ci95": [out_models["rest200"]["bootstrap_ci"]["r"]["ci95_low"], out_models["rest200"]["bootstrap_ci"]["r"]["ci95_high"]],
            },
        },
        "correlations_among_mean_oof": corr,
        "site_scanner_breakdown": {
            "n_sites": 1, "n_scanners": 1, "scanner": C.SCANNER,
            "note": "Only one site and one scanner are present, so no multi-site or multi-scanner breakdown exists; all 42 subjects are in the single stratum.",
            "single_stratum": {
                "name": "UNAM 3T Philips Achieva", "n": n,
                "within_cohort_ceiling_r": out_models["within_cohort_ceiling"]["primary_mean_oof_across_20_repeats"]["r"],
                "hcp_stack_recipe_r": out_models["hcp_stack_recipe"]["primary_mean_oof_across_20_repeats"]["r"],
            },
            "by_group_sensitivity_descriptive": group_breakdown,
        },
        "caveats": [
            "Small external cohort (n=42), mixed 23 healthy and 19 temporal-lobe-epilepsy participants; all are from one UNAM site/scanner. Group is not a primary covariate to keep the HCP covariate recipe; by-group correlations are descriptive only and unstable with n=23/19.",
            "Raw ds004469 BOLD only; the compact preprocessing (affine EPI-to-MNI, rigid motion correction, parcel means, no aCompCor/WM-CSF nuisance, no slice-timing correction, no spatial smoothing) is simpler than HCP minimal preprocessing and the UNAM paper's C-PAC/fMRIPrep pipelines. External absolute levels may be lower for preprocessing reasons.",
            "HCP 0.6802 stack weights cannot be applied unchanged: HCP uses five Schaefer task scales across seven tasks plus an 86-contrast score plus exact-S3 Sch-200 rest; ds004469 has one working-memory task and Sch-200/1000 only. The transfer test is therefore the HCP stack recipe rebuilt on the new cohort's own folds, as requested.",
            "Task score uses Retention > implicit baseline beta because events files do not carry digit load; it is not the HCP 2-back > 0-back contrast.",
            "Native EPI slabs do not cover every cortical parcel: rest Sch-200 min 199/200 (one missing/flat parcel cell), task Sch-200 min 196/200, task Sch-1000 min 935/1000 (mean 986). Missing parcels are neutral 0 after within-subject row-z; rest edges involving the missing/flat rest parcel are set to 0. No subject was excluded for coverage.",
            "The within-cohort ceiling is a direct ridge on the available blocks (21,100 features) and is an upper reference for this pipeline, not an absolute ceiling; with n=42 and 21,100 features its estimate has high variance and its bootstrap CI is wide.",
            "No HCP subject data or weights enter this experiment; the HCP record stays 0.6802.",
        ],
        "artifacts": {
            "scripts": [
                "experiments/exp22_external/exp22_external_common.py",
                "experiments/exp22_external/exp22_external_prepare.py",
                "experiments/exp22_external/exp22_external_run.py",
                "experiments/exp22_external/exp22_external_aggregate.py",
                "experiments/exp22_external/exp22_external_site_update.py",
                "experiments/exp22_external/exp22_external_notebook_update.py",
            ],
            "aggregate_results": "experiments/results/exp22_external_results.json",
            "cache": "~/hcp_cache/exp22_external (raw deleted after feature extraction; parts and feature arrays not committed)",
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    # Save raw-ish run output in cache and aggregate copy in repo results.
    C.save_json(os.path.join(C.EXP22_DIR, "run_results.json"), results)
    print("wrote run_results.json; primary:", json.dumps(results["primary_tests"], indent=2), flush=True)


if __name__ == "__main__":
    main()
