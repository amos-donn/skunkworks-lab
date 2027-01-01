"""Run Experiment 18 external-cohort transfer checks.

1. HCP rest-only model (exp11 recipe) applied to ABIDE II with no refitting.
2. Within-ABIDE site-held-out reference on the same 360 cortical edges.
3. Quantified IQ and within-cohort Z-standardised forms.
4. HCP rest + cortical thickness NNLS block stack trained on HCP and applied
   to ABIDE without refitting (the only overlapping HCP blocks available).

Outputs aggregate-only JSON; intermediate arrays stay in ~/hcp_cache/exp18_external.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from exp18_external_common import (
    ABIDE_COV_NAMES,
    EXP18_DIR,
    N_BOOT,
    N_FOLDS_WITHIN,
    N_REPS_WITHIN,
    SEED,
    SEED_EXP18,
    TARGET_ABIDE,
    TARGET_HCP,
    load_abide_cache,
    load_hcp_rest_struct,
    metrics,
    pearson,
    pearson_boot_metrics,
    zscore_rows,
)
from exp18_external_models import (
    apply_nnls_stack,
    fit_nnls_stack,
    fit_ridge_full,
    oof_block_predictions,
    predict_ridge,
    within_cohort_oof,
)


def _stat(vals):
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


def _z(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / v.std()


def _summary_metrics(vals):
    return {k: _stat(vals[k]) for k in ("r", "r2", "mae")}


def run_rest(data):
    t0 = time.time()
    hcp_rest, hcp_thick, y_hcp, cov_hcp, subj_hcp, rows_hcp = load_hcp_rest_struct()
    X_abide = data["X_rest"].astype(np.float32)
    y_abide = data["y"].astype(np.float64)
    cov_abide_all = data["cov"].astype(np.float64)
    cov_abide = cov_abide_all[:, :3]
    sites = data["sites"].astype(str)
    ids = data["ids"].astype(str)
    n = len(y_abide)
    print(f"ABIDE rest cohort n={n}, sites={len(set(sites))}, edges={X_abide.shape[1]}", flush=True)

    Xz_hcp = zscore_rows(hcp_rest)
    Xz_abide = zscore_rows(X_abide)

    # Quantified IQ form: HCP target raw, evaluate raw ABIDE FIQ.
    model_raw = fit_ridge_full(Xz_hcp, y_hcp, cov_hcp)
    pred_abide_raw = predict_ridge(model_raw, Xz_abide, cov_abide)
    point_raw = metrics(y_abide, pred_abide_raw)
    boot_raw = pearson_boot_metrics(
        y_abide, pred_abide_raw, n_boot=N_BOOT, seed=SEED_EXP18
    )
    print("cross-cohort raw", point_raw, "alpha", model_raw["alpha"], flush=True)

    # Z-standardised within-cohort form: target z-scored in each cohort.
    y_hcp_z = _z(y_hcp)
    y_abide_z = _z(y_abide)
    model_z = fit_ridge_full(Xz_hcp, y_hcp_z, cov_hcp)
    pred_abide_z = predict_ridge(model_z, Xz_abide, cov_abide)
    point_z = metrics(y_abide_z, pred_abide_z)
    boot_z = pearson_boot_metrics(
        y_abide_z, pred_abide_z, n_boot=N_BOOT, seed=SEED_EXP18
    )
    print("cross-cohort z", point_z, "alpha", model_z["alpha"], flush=True)

    # Calibration diagnostics (raw points and z units).
    def calib(y, p):
        slope, intercept = np.polyfit(p, y, 1)
        return {
            "slope_y_on_pred": round(float(slope), 4),
            "intercept_y_on_pred": round(float(intercept), 4),
            "pred_mean": round(float(p.mean()), 4),
            "pred_sd": round(float(p.std()), 4),
            "target_mean": round(float(y.mean()), 4),
            "target_sd": round(float(y.std()), 4),
        }

    out = {
        "stage": "rest",
        "hcp_model": {
            "recipe": "exp11 rest-only Glasser-360 ridge: subject edge z-score, training-fold covariate residualisation (age, sex, motion_rest), training standardisation, ridge alpha tuned by inner 4-fold subject-unique CV, MSE, alphas 0.01..100000, covariate add-back",
            "n_train": int(len(y_hcp)),
            "n_features": int(hcp_rest.shape[1]),
            "target": TARGET_HCP,
            "target_mean": round(float(y_hcp.mean()), 4),
            "target_sd": round(float(y_hcp.std()), 4),
            "covariates": ["age", "sex", "motion_rest"],
            "alpha_raw": model_raw["alpha"],
            "alpha_z": model_z["alpha"],
            "inner_residual_r_raw": round(model_raw["inner_r"], 4),
            "inner_residual_r_z": round(model_z["inner_r"], 4),
            "n_train_note": "996 HCP subjects with complete 4-run rest FC and paired Glasser-360 thickness in the exp8 cache; the exp11 n=1,079 rest matrix was not retained in this workspace. Same exp11 recipe and target.",
        },
        "abide_cohort": {
            "n": int(n),
            "n_sites": int(len(set(sites))),
            "n_edges": int(X_abide.shape[1]),
            "target": TARGET_ABIDE,
            "target_mean": round(float(y_abide.mean()), 4),
            "target_sd": round(float(y_abide.std()), 4),
            "covariates": ABIDE_COV_NAMES,
            "age_mean": round(float(np.nanmean(cov_abide[:, 0])), 3),
            "male_fraction": round(float(np.nanmean(cov_abide[:, 1])), 4),
            "fd_median": round(float(np.nanmedian(cov_abide[:, 2])), 4),
            "target_filter": "FIQ > 50, age present, baseline-preferred resting scan, >=100 frames, <20 flat ROIs, motion mask available",
        },
        "quantified_iq": {
            "form": "train HCP on raw CogTotalComp_AgeAdj; evaluate ABIDE raw FIQ in IQ points",
            "point": point_raw,
            "bootstrap": boot_raw,
            "calibration": calib(y_abide, pred_abide_raw),
        },
        "z_within_cohort": {
            "form": "z-score target within each cohort: HCP z for training, ABIDE z for evaluation (cohort mean/SD used for target transform only, not model fitting)",
            "point": point_z,
            "bootstrap": boot_z,
            "calibration": calib(y_abide_z, pred_abide_z),
            "target_transform": {"abide_mean": round(float(y_abide.mean()), 4), "abide_sd": round(float(y_abide.std()), 4)},
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    return out, pred_abide_raw, model_raw


def run_within(data, reps=N_REPS_WITHIN):
    t0 = time.time()
    X = zscore_rows(data["X_rest"].astype(np.float32))
    y = data["y"].astype(np.float64)
    cov = data["cov"].astype(np.float64)[:, :3]
    sites = data["sites"].astype(str)
    ids = data["ids"].astype(str)
    import time as _time

    oofs = within_cohort_oof(
        X, y, cov, ids, sites, n_reps=reps, n_folds=N_FOLDS_WITHIN, seed=SEED
    )
    y_z = _z(y)
    reps_raw, reps_z = [], []
    for rep, oof in enumerate(oofs):
        mr = metrics(y, oof)
        pred_z = (oof - y.mean()) / y.std()
        mz = metrics(y_z, pred_z)
        mr["rep"] = rep
        mz["rep"] = rep
        reps_raw.append(mr)
        reps_z.append(mz)
        print(
            f"within rep {rep+1:02d}/{reps}: r={mr['r']:.4f} r2={mr['r2']:.4f} mae={mr['mae']:.2f}",
            flush=True,
        )
    agg_raw = _summary_metrics({k: [m[k] for m in reps_raw] for k in ("r", "r2", "mae")})
    agg_z = _summary_metrics({k: [m[k] for m in reps_z] for k in ("r", "r2", "mae")})
    out = {
        "stage": "within",
        "n": int(len(y)),
        "n_sites": int(len(set(sites))),
        "n_features": int(X.shape[1]),
        "protocol": "same 360 Glasser cortical edges as the HCP rest model; exp11-style ridge recipe (subject edge z-score, training-fold covariate residualisation on age, sex, mean FD; training standardisation; alpha tuned inner 4-fold site-grouped CV; covariate add-back). Outer CV: 20 random site-grouped 6-fold partitions (same seed/design sequence as exp2); whole sites held out. No autism-diagnosis covariate so the model matches the transferable HCP model; earlier exp2 anchor 0.3902 used 379 ROIs and included diagnosis.",
        "n_reps": int(reps),
        "n_folds": int(N_FOLDS_WITHIN),
        "alpha_grid": [0.01, 0.1, 1.0, 10.0,100.0, 1000.0, 10000.0, 100000.0],
        "quantified_iq": {"aggregate": agg_raw, "replicates": reps_raw},
        "z_within_cohort": {"aggregate": agg_z, "replicates": reps_z},
        "runtime_s": round(time.time() - t0, 1),
    }
    return out


def run_stack(data, rest_model, pred_rest_all):
    t0 = time.time()
    hcp_rest, hcp_thick, y_hcp, cov_hcp, subj_hcp, rows_hcp = load_hcp_rest_struct()
    mask_th = data["thickness_ok"].astype(bool) & np.isfinite(data["X_thickness"]).all(axis=1)
    if mask_th.sum() < 100:
        raise RuntimeError(f"too few ABIDE subjects with thickness: {mask_th.sum()}")
    X_rest_ab = data["X_rest"][mask_th].astype(np.float32)
    X_thick_ab = data["X_thickness"][mask_th].astype(np.float32)
    y_ab = data["y"].astype(np.float64)[mask_th]
    cov_ab = data["cov"].astype(np.float64)[mask_th, :3]
    pred_rest_sub = pred_rest_all[mask_th]
    n_stack = int(mask_th.sum())

    Xz_rest_h = zscore_rows(hcp_rest)
    Xz_thick_h = zscore_rows(hcp_thick)
    Xz_rest_ab = zscore_rows(X_rest_ab)
    Xz_thick_ab = zscore_rows(X_thick_ab)

    # HCP block OOF scores and NNLS stack weights (weights learned on HCP only).
    oof_rest_h, _ = oof_block_predictions(Xz_rest_h, y_hcp, cov_hcp, subj_hcp, n_splits=4)
    oof_thick_h, _ = oof_block_predictions(Xz_thick_h, y_hcp, cov_hcp, subj_hcp, n_splits=4)
    w, b = fit_nnls_stack(np.column_stack([oof_rest_h, oof_thick_h]), y_hcp)
    oof_stack_h = apply_nnls_stack(np.column_stack([oof_rest_h, oof_thick_h]), w, b)
    print(
        "HCP OOF blocks r rest/thick:", round(pearson(oof_rest_h, y_hcp), 4),
        round(pearson(oof_thick_h, y_hcp), 4),
        "NNLS w", w, "b", b, flush=True,
    )

    # Final block models trained on all HCP; applied to ABIDE with no refit.
    m_rest = rest_model
    m_thick = fit_ridge_full(Xz_thick_h, y_hcp, cov_hcp)
    pred_rest = predict_ridge(m_rest, Xz_rest_ab, cov_ab)
    pred_thick = predict_ridge(m_thick, Xz_thick_ab, cov_ab)
    pred_stack = apply_nnls_stack(np.column_stack([pred_rest, pred_thick]), w, b)

    yz = _z(y_ab)
    y_hcp_mean, y_hcp_sd = float(y_hcp.mean()), float(y_hcp.std())
    preds_raw = {"rest_only": pred_rest, "thickness_only": pred_thick, "rest_plus_thickness": pred_stack}
    out_models = {}
    for name, pred in preds_raw.items():
        pz = (pred - y_hcp_mean) / y_hcp_sd
        mr = metrics(y_ab, pred)
        mz = metrics(yz, pz)
        br = pearson_boot_metrics(y_ab, pred, n_boot=N_BOOT, seed=SEED_EXP18)
        bz = pearson_boot_metrics(yz, pz, n_boot=N_BOOT, seed=SEED_EXP18)
        out_models[name] = {
            "quantified_iq": {"point": mr, "bootstrap": br},
            "z_within_cohort": {"point": mz, "bootstrap": bz},
        }
        print("stack subset", name, "raw r", mr["r"], "z r", mz["r"], flush=True)

    out = {
        "stage": "stack",
        "overlap_check": {
            "resting_fc": "available: ABIDE II DCAN HCP2016 atlas ROI timeseries (360 cortical Glasser parcels match HCP rest block; 19 subcortical excluded)",
            "thickness": "available: ABIDE II DCAN fsLR32k cortical thickness dscalar, parcellated into the same 360 Glasser parcels",
            "missing_hcp_blocks": [
                "task activation contrast maps (no task cope derivatives in the DCAN ABIDE II release)",
                "diffusion streamline-count connectome",
                "cortical surface area",
                "T1w/T2w myelin",
                "FreeSurfer subcortical volumes",
            ],
            "note": "The best exp12 four-block stack (task + structural + diffusion + rest, r=0.6478) cannot be transferred because ABIDE II DCAN lacks task contrast maps and diffusion connectomes, and has only thickness among the four structural measurements. The best stack from overlapping blocks is rest FC + cortical thickness.",
        },
        "hcp_stack": {
            "blocks": ["rest_fc_glasser360", "cortical_thickness_glasser360"],
            "recipe": "each block row-z-scored; exp11 ridge recipe per block (alpha tuned inner 4-fold subject-unique CV); NNLS nonnegative weights + free intercept learned on 4-fold subject OOF block scores on HCP only; final block models trained on all HCP and combined; applied to ABIDE without refitting",
            "n_train": int(len(y_hcp)),
            "n_abide_with_thickness": n_stack,
            "rest_alpha": float(m_rest["alpha"]),
            "thickness_alpha": float(m_thick["alpha"]),
            "nnls_weights": {"rest_fc": float(w[0]), "cortical_thickness": float(w[1])},
            "nnls_intercept": float(b),
            "hcp_oof_r_rest": round(float(pearson(oof_rest_h, y_hcp)), 6),
            "hcp_oof_r_thickness": round(float(pearson(oof_thick_h, y_hcp)), 6),
            "hcp_oof_r_stack": round(float(pearson(oof_stack_h, y_hcp)), 6),
            "hcp_oof_note": "descriptive HCP OOF block/stack scores; NNLS weights were fitted on these OOF scores, so the OOF stack r is not an independent test.",
        },
        "abide_stack_subset": {
            "n": n_stack,
            "n_without_thickness": int(len(data["y"]) - n_stack),
            "target_mean": round(float(y_ab.mean()), 4),
            "target_sd": round(float(y_ab.std()), 4),
        },
        "models": out_models,
        "runtime_s": round(time.time() - t0, 1),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="rest,within,stack")
    ap.add_argument("--within-reps", type=int, default=N_REPS_WITHIN)
    args = ap.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    os.makedirs(EXP18_DIR, exist_ok=True)
    data = load_abide_cache()
    combined = {"meta": {
        "experiment": "Experiment 18 - External-cohort transfer check on ABIDE II",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED_EXP18,
        "bootstrap_draws": N_BOOT,
        "aggregate_only": True,
    }}
    pred_rest_path = os.path.join(EXP18_DIR, "pred_rest.npz")
    rest_model_path = os.path.join(EXP18_DIR, "rest_model.npz")
    rest_result = None
    pred_rest = None
    rest_model = None
    if "rest" in stages:
        rest_result, pred_rest, rest_model = run_rest(data)
        np.savez_compressed(
            pred_rest_path,
            y=data["y"].astype(np.float64),
            pred_raw=pred_rest,
            ids=data["ids"],
            sites=data["sites"],
        )
        np.savez_compressed(
            rest_model_path,
            w=rest_model["w"], B=rest_model["B"], mu_x=rest_model["mu_x"],
            sd_x=rest_model["sd_x"], mu_c=rest_model["mu_c"], sd_c=rest_model["sd_c"],
            cov_median=rest_model["cov_median"], by=rest_model["by"],
            alpha=rest_model["alpha"],
        )
        combined["cross_cohort_rest"] = rest_result
        with open(os.path.join(EXP18_DIR, "rest_results.json"), "w") as f:
            json.dump(rest_result, f, indent=2)
    else:
        if os.path.exists(pred_rest_path):
            z = np.load(pred_rest_path, allow_pickle=True)
            pred_rest = z["pred_raw"]
        if os.path.exists(rest_model_path):
            z = np.load(rest_model_path, allow_pickle=True)
            rest_model = {k: z[k] for k in z.files}

    if "within" in stages:
        within = run_within(data, reps=args.within_reps)
        combined["within_abide_rest"] = within
        with open(os.path.join(EXP18_DIR, "within_results.json"), "w") as f:
            json.dump(within, f, indent=2)

    if "stack" in stages:
        if rest_model is None or pred_rest is None:
            raise RuntimeError("stack stage needs rest stage or cached rest predictions/model")
        stack = run_stack(data, rest_model, pred_rest)
        combined["block_stack"] = stack
        with open(os.path.join(EXP18_DIR, "stack_results.json"), "w") as f:
            json.dump(stack, f, indent=2)

    # Merge cached stages if only a subset ran now.
    for key, fn in [
        ("cross_cohort_rest", "rest_results.json"),
        ("within_abide_rest", "within_results.json"),
        ("block_stack", "stack_results.json"),
    ]:
        p = os.path.join(EXP18_DIR, fn)
        if key not in combined and os.path.exists(p):
            combined[key] = json.load(open(p))
    with open(os.path.join(EXP18_DIR, "combined_results.json"), "w") as f:
        json.dump(combined, f, indent=2)
    print("wrote", os.path.join(EXP18_DIR, "combined_results.json"), flush=True)


if __name__ == "__main__":
    main()
