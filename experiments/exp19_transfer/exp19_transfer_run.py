"""Run Experiment 19 transfer fixes in order and save aggregate results.

Attempt 1: feature harmonisation (site-wise feature standardisation).
Attempt 2: attempt 1 + one scalar slope/intercept calibrated on ABIDE training
           folds only (leave-one-site-out primary; 20 site-grouped 6-fold
           sensitivity).
Attempt 3: public bandpassed HCP release (Schaefer-200) + matched ABIDE
           Schaefer-200 features from DCAN dense filtered timeseries; rerun
           rest-only, thickness-only and rest+thickness NNLS stack.

Only aggregate metrics are written to JSON.  Subject-level arrays stay in
~/hcp_cache/exp19_transfer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp19_transfer_common import (  # noqa: E402
    EXP19_DIR,
    N_BOOT,
    N_FOLDS_WITHIN,
    N_REPS_WITHIN,
    SEED,
    SEED_EXP18,
    SUCCESS_NOTE,
    SUCCESS_R_MIN,
    _z,
    apply_nnls_stack,
    calibrate_loso,
    calibrate_site_splits,
    fit_nnls_stack,
    fit_ridge_full,
    harmonise,
    is_success,
    load_abide_cache,
    load_exp18_within_reference,
    load_hcp_rest_struct,
    metrics,
    oof_block_predictions,
    pearson,
    pearson_boot_metrics,
    per_site_r,
    predict_ridge,
    summary_metrics,
    within_cohort_oof,
    zcol,
    zscore_rows,
)


def _point_boot(y, pred, seed=SEED_EXP18):
    return {
        "point": metrics(y, pred),
        "bootstrap": pearson_boot_metrics(y, pred, n_boot=N_BOOT, seed=seed),
    }


def _with_metrics(y_raw, pred_raw, y_z):
    """Raw and z-within-cohort metric blocks from one raw prediction vector."""
    mraw = _point_boot(y_raw, pred_raw)
    pred_z = _z(pred_raw) if False else pred_raw
    # z form uses HCP-mean/SD scale for cross-cohort predictions; the caller
    # passes the correct z-scale prediction in _point_boot.  Here raw only.
    return mraw


def evaluate_attempt1(data, hcp_rest, hcp_thick, y_hcp, cov_hcp, subj_hcp, within_ref):
    t0 = time.time()
    Xab = data["X_rest"].astype(np.float32)
    y_ab = data["y"].astype(np.float64)
    cov_ab = data["cov"].astype(np.float64)[:, :3]
    sites = data["sites"].astype(str)
    ids = data["ids"].astype(str)
    Xh = zcol(zscore_rows(hcp_rest))
    Xa = np.empty_like(zscore_rows(Xab))
    Xa_row = zscore_rows(Xab)
    for s in np.unique(sites):
        m = sites == s
        Xa[m] = zcol(Xa_row[m])
    # Also harmonise raw Fisher-z columns before row-z as a sensitivity check
    # is deliberately not run; the primary uses the exp11 row-z then site
    # feature-wise standardisation.
    m_raw = fit_ridge_full(Xh, y_hcp, cov_hcp)
    p_raw = predict_ridge(m_raw, Xa, cov_ab)
    y_hcp_mean, y_hcp_sd = float(y_hcp.mean()), float(y_hcp.std())
    m_z = fit_ridge_full(Xh, _z(y_hcp), cov_hcp)
    p_z = predict_ridge(m_z, Xa, cov_ab)
    max_abs_mean = 0.0
    for s in np.unique(sites):
        mm = sites == s
        max_abs_mean = max(max_abs_mean, float(np.abs(Xa[mm].mean(0)).max()))
    print("attempt 1 harmonised raw:", metrics(y_ab, p_raw), "alpha", m_raw["alpha"], flush=True)
    print("attempt 1 harmonised z:", metrics(_z(y_ab), p_z), "alpha", m_z["alpha"], flush=True)
    out = {
        "attempt": 1,
        "name": "feature_harmonisation",
        "description": "Feature-wise standardisation of every rest edge within each ABIDE site (site mean/SD, no target) and within the whole HCP cohort before weights are learned; exp11 subject row-z and ridge recipe retained.",
        "preprocessing": "subject row-z (exp11), then each edge centred/scaled by cohort/site mean/SD (HCP whole cohort; ABIDE whole site)",
        "site_harmonisation": {
            "max_abs_site_feature_mean_after": round(max_abs_mean, 8),
            "hcp_n_train": int(len(y_hcp)),
            "hcp_n_features": int(hcp_rest.shape[1]),
            "abide_n": int(len(y_ab)),
            "abide_n_sites": int(len(set(sites.tolist()))),
        },
        "hcp_model": {
            "alpha_raw": float(m_raw["alpha"]),
            "alpha_z": float(m_z["alpha"]),
            "inner_residual_r_raw": round(float(m_raw["inner_r"]), 4),
            "inner_residual_r_z": round(float(m_z["inner_r"]), 4),
        },
        "quantified_iq": _point_boot(y_ab, p_raw),
        "z_within_cohort": _point_boot(_z(y_ab), p_z),
        "within_reference_ceiling": within_ref,
        "per_site_r": {"quantified_iq": per_site_r(y_ab, p_raw, sites)},
        "runtime_s": round(time.time() - t0, 1),
    }
    out["success_criterion"] = {"r_min": SUCCESS_R_MIN, "note": SUCCESS_NOTE}
    out["works"] = is_success(out["z_within_cohort"])
    out["gap_vs_within_reference_r"] = round(float(out["z_within_cohort"]["point"]["r"] - within_ref["quantified_iq"]["r"]["median"]), 4)
    return out, p_raw, p_z, Xh, Xa


def evaluate_attempt2(data, y_hcp, cov_hcp, within_ref, attempt1, p_raw, p_z, Xh_harm, Xa_harm):
    t0 = time.time()
    y_ab = data["y"].astype(np.float64)
    sites = data["sites"].astype(str)
    y_ab_z = _z(y_ab)
    # Primary: leave-one-site-out calibration; held-out site target never used.
    pc_raw, folds_raw = calibrate_loso(y_ab, p_raw, sites)
    pc_z, folds_z = calibrate_loso(y_ab_z, p_z, sites)
    res_raw = _point_boot(y_ab, pc_raw)
    res_z = _point_boot(y_ab_z, pc_z)
    splits_z = calibrate_site_splits(y_ab_z, p_z, sites)
    splits_raw = calibrate_site_splits(y_ab, p_raw, sites)
    print("attempt 2 LOSO calibrated raw:", res_raw["point"], flush=True)
    print("attempt 2 LOSO calibrated z:", res_z["point"], flush=True)
    out = {
        "attempt": 2,
        "name": "scalar_calibration_abide_training_folds",
        "description": "Single slope and intercept fitted on ABIDE training-site predictions and targets only, then applied to the held-out site; applied to the harmonised rest model predictions from attempt 1. Primary protocol is leave-one-site-out calibration (each site held out once; calibrator fitted on the other 15 sites).",
        "legitimacy": {
            "legitimate_under_site_held_out_folds": True,
            "plain_statement": "Yes, this is legitimate under site-held-out folds: the held-out site's target values never enter the slope or intercept. The calibrator uses only the other ABIDE sites' predictions and targets. It changes the question from zero-shot HCP-to-ABIDE transfer to transfer with labelled ABIDE calibration sites, and it does not use the held-out site's labels.",
            "caveat": "It is not a zero-shot HCP-only result; the scaler is fitted on ABIDE training sites. Pearson r is unchanged by one global linear calibration, but site-held-out scalers vary and can slightly change the pooled r.",
        },
        "loso_calibration": {
            "raw": res_raw,
            "z_within_cohort": res_z,
            "fold_parameters": {"raw": folds_raw, "z_within_cohort": folds_z},
        },
        "site_grouped_6fold_sensitivity": {
            "note": "20 random site-grouped 6-fold designs; scalar fitted on the training folds only and applied to held-out folds.",
            "raw": splits_raw,
            "z_within_cohort": splits_z,
        },
        "quantified_iq": res_raw,
        "z_within_cohort": res_z,
        "within_reference_ceiling": within_ref,
        "per_site_r": {"quantified_iq": per_site_r(y_ab, pc_raw, sites)},
        "success_criterion": {"r_min": SUCCESS_R_MIN, "note": SUCCESS_NOTE},
        "runtime_s": round(time.time() - t0, 1),
    }
    out["works"] = is_success(out["z_within_cohort"])
    out["gap_vs_within_reference_r"] = round(float(out["z_within_cohort"]["point"]["r"] - within_ref["quantified_iq"]["r"]["median"]), 4)
    return out


def evaluate_attempt3(data, hcp_rest_old, hcp_thick, y_hcp, cov_hcp, subj_hcp, within_ref, within_reps=20):
    t0 = time.time()
    hbp_path = os.path.join(EXP19_DIR, "hcp_bandpassed_schaefer200.npz")
    asch_path = os.path.join(EXP19_DIR, "abide_schaefer200.npz")
    if not (os.path.exists(hbp_path) and os.path.exists(asch_path)):
        raise RuntimeError("step-3 caches missing: run exp19_transfer_prepare.py first")
    hbp = np.load(hbp_path, allow_pickle=True)
    asch = np.load(asch_path, allow_pickle=True)
    X_h_bp = hbp["X_rest"].astype(np.float32)
    ok_h = hbp["ok"].astype(bool) & np.isfinite(X_h_bp).all(axis=1)
    if len(ok_h) != len(y_hcp):
        raise RuntimeError("HCP bandpassed subject axis mismatch")
    # ABIDE Schaefer features aligned to exp18 order
    ids_ab = data["ids"].astype(str)
    ids_bs = asch["ids"].astype(str)
    if list(ids_bs) != list(ids_ab):
        idx = {s: i for i, s in enumerate(ids_bs.tolist())}
        order = [idx[s] for s in ids_ab.tolist()]
        X_a_bp = asch["X_rest"][order].astype(np.float32)
    else:
        X_a_bp = asch["X_rest"].astype(np.float32)
    ok_a = np.isfinite(X_a_bp).all(axis=1)
    y_ab_all = data["y"].astype(np.float64)
    cov_ab_all = data["cov"].astype(np.float64)[:, :3]
    sites_all = data["sites"].astype(str)
    mask_a = ok_a & data["thickness_ok"].astype(bool) & np.isfinite(data["X_thickness"]).all(axis=1)
    n_a = int(mask_a.sum())
    print(f"attempt 3: HCP bandpassed available {int(ok_h.sum())}/{len(ok_h)}, ABIDE matched {int(ok_a.sum())}/{len(ok_a)}, stack subset {n_a}", flush=True)

    X_h = X_h_bp[ok_h]
    y_h = y_hcp[ok_h]
    cov_h = cov_hcp[ok_h]
    subj_h = np.asarray(subj_hcp)[ok_h]
    X_a = X_a_bp[mask_a]
    y_a = y_ab_all[mask_a]
    cov_a = cov_ab_all[mask_a]
    sites_a = sites_all[mask_a]
    y_az = _z(y_a)
    y_hz = _z(y_h)
    mean_h, sd_h = float(y_h.mean()), float(y_h.std())

    # Matched ABIDE within-cohort ceiling on the same Schaefer-200 features
    # (site harmonisation uses no target; folds hold out whole sites).
    within_matched = None
    if within_reps > 0:
        tw = time.time()
        Xa_h = np.empty_like(zscore_rows(X_a))
        Xa_row = zscore_rows(X_a)
        for s in np.unique(sites_a):
            mm = sites_a == s
            Xa_h[mm] = zcol(Xa_row[mm])
        oofs = within_cohort_oof(Xa_h, y_a, cov_a, data["ids"].astype(str)[mask_a], sites_a, n_reps=within_reps, n_folds=N_FOLDS_WITHIN, seed=SEED)
        reps_raw, reps_z = [], []
        for rep, oof in enumerate(oofs):
            mr = metrics(y_a, oof)
            mz = metrics(y_az, (oof - y_a.mean()) / y_a.std())
            mr["rep"] = rep; mz["rep"] = rep
            reps_raw.append(mr); reps_z.append(mz)
            if rep % 5 == 0 or rep == len(oofs) - 1:
                print(f"step3 matched within rep {rep+1}/{len(oofs)}: r={mr['r']:.4f} r2={mr['r2']:.4f}", flush=True)
        within_matched = {
            "source": "ABIDE within-cohort reference recomputed on the matched bandpassed Schaefer-200 features, same exp11 recipe, age/sex/FD, 20 site-grouped 6-fold designs, whole-site schedule harmonisation (no target)",
            "n": int(len(y_a)),
            "n_sites": int(len(set(sites_a.tolist()))),
            "n_features": int(X_a.shape[1]),
            "quantified_iq": {"aggregate": summary_metrics({k: [m[k] for m in reps_raw] for k in ("r", "r2", "mae")})},
            "z_within_cohort": {"aggregate": summary_metrics({k: [m[k] for m in reps_z] for k in ("r", "r2", "mae")})},
            "n_reps": int(len(oofs)),
            "runtime_s": round(time.time() - tw, 1),
        }

    # Harmonised rest block (HCP whole cohort, ABIDE whole site).
    Xh_bp = np.empty_like(zscore_rows(X_h))
    Xh_row = zscore_rows(X_h)
    Xh_bp = zcol(Xh_row)
    Xa_bp = np.empty_like(zscore_rows(X_a))
    Xa_row = zscore_rows(X_a)
    for s in np.unique(sites_a):
        mm = sites_a == s
        Xa_bp[mm] = zcol(Xa_row[mm])

    m_rest_raw = fit_ridge_full(Xh_bp, y_h, cov_h)
    p_rest_raw = predict_ridge(m_rest_raw, Xa_bp, cov_a)
    m_rest_z = fit_ridge_full(Xh_bp, y_hz, cov_h)
    p_rest_z = predict_ridge(m_rest_z, Xa_bp, cov_a)
    # z-scale raw prediction for z-form comparison (same convention as exp18)
    p_rest_z_from_raw = (p_rest_raw - mean_h) / sd_h
    print("step3 rest raw:", metrics(y_a, p_rest_raw), "alpha", m_rest_raw["alpha"], flush=True)
    print("step3 rest z:", metrics(y_az, p_rest_z_from_raw), "alpha", m_rest_z["alpha"], flush=True)

    # Calibration on the new rest model (same legitimate LOSO training-fold scaler)
    pc_raw, folds_raw = calibrate_loso(y_a, p_rest_raw, sites_a)
    pc_z, folds_z = calibrate_loso(y_az, p_rest_z_from_raw, sites_a)
    rest_cal_raw = _point_boot(y_a, pc_raw)
    rest_cal_z = _point_boot(y_az, pc_z)

    # Thickness block: unchanged exp18 thickness features (same recipe as exp18).
    Xth_h = zscore_rows(hcp_thick)
    Xth_a = zscore_rows(data["X_thickness"][mask_a].astype(np.float32))
    m_th_raw = fit_ridge_full(Xth_h, y_hcp, cov_hcp)
    p_th_raw = predict_ridge(m_th_raw, Xth_a, cov_ab_all[mask_a])
    m_th_z = fit_ridge_full(Xth_h, _z(y_hcp), cov_hcp)
    p_th_z = predict_ridge(m_th_z, Xth_a, cov_ab_all[mask_a])
    p_th_z_from_raw = (p_th_raw - mean_h) / sd_h
    print("step3 thickness raw:", metrics(y_a, p_th_raw), "alpha", m_th_raw["alpha"], flush=True)

    # HCP NNLS stack weights learned only on HCP 4-fold OOF block scores.
    oof_rest_h, _ = oof_block_predictions(Xh_bp, y_h, cov_h, subj_h, n_splits=4)
    oof_th_h, _ = oof_block_predictions(Xth_h, y_hcp, cov_hcp, np.asarray(subj_hcp), n_splits=4)
    w, b = fit_nnls_stack(np.column_stack([oof_rest_h, oof_th_h]), y_h)
    oof_stack_h = apply_nnls_stack(np.column_stack([oof_rest_h, oof_th_h]), w, b)
    # Final models: rest model already trained on all available HCP; thickness
    # model trained on all HCP.  Apply stack weights.
    p_stack_raw = apply_nnls_stack(np.column_stack([p_rest_raw, p_th_raw]), w, b)
    p_stack_z = (p_stack_raw - mean_h) / sd_h
    print("step3 stack raw:", metrics(y_a, p_stack_raw), "weights", w, "b", b, flush=True)

    models = {}
    for name, pred_raw, pred_z, extra in [
        ("rest_only", p_rest_raw, p_rest_z_from_raw, {}),
        ("thickness_only", p_th_raw, p_th_z_from_raw, {}),
        ("rest_plus_thickness", p_stack_raw, p_stack_z, {}),
    ]:
        mr = _point_boot(y_a, pred_raw)
        mz = _point_boot(y_az, pred_z)
        models[name] = {
            "quantified_iq": mr,
            "z_within_cohort": mz,
            "works": is_success(mz),
            "gap_vs_within_reference_r": round(float(mz["point"]["r"] - within_ref["quantified_iq"]["r"]["median"]), 4),
            **extra,
        }

    out = {
        "attempt": 3,
        "name": "bandpassed_public_hcp_release_schaefer200",
        "description": "Swap HCP rest feature source from the exact-S3 Glasser-360 extraction to the public LLNL/UCSD bandpassed HCP-YA release (Schaefer-200, non-GSR, 0.009-0.08 Hz, 19,900 edges). ABIDE rest features were recomputed on the same Schaefer-200 parcels from each selected subject's DCAN desc-filtered dense resting timeseries. Harmonisation and scalar calibration kept; rerun rest-only, thickness-only and rest+thickness NNLS stack.",
        "sources": {
            "hcp_public_release": "LLNL/UCSD Derived Products from HCP-YA fMRI, Connectomes for Schaefer 200 (non-GSR), DOI 10.6075/J0C24WMW; 0.009-0.08 Hz bandpass, MSMAll ICA-FIX; per-run r clip +/-0.9999, Fisher-z, mean over runs, upper triangle 19,900 edges",
            "abide_features": "ABIDE II DCAN task-rest_bold_desc-filtered_timeseries.dtseries.nii parcellated with the same Schaefer-2018 200-parcel matrix on the 59,412 cortical grayordinates; clip +/-0.999999, Fisher-z, upper triangle 19,900 edges",
            "hcp_bandpassed_n_target": int(len(ok_h)),
            "hcp_bandpassed_n_available": int(ok_h.sum()),
            "abide_matched_n": int(n_a),
            "abide_sites": int(len(set(sites_a.tolist()))),
            "n_rest_edges": int(X_a.shape[1]),
            "note": "The HCP exact-S3 exp8 rest matrix used a Glasser parcel matrix that paired parcel labels with the wrong vertex columns; the ABIDE HCP2016 ptseries was correctly parcellated by the DCAN atlas. This is a feature-definition mismatch in exp18, separate from cohort shift. The public bandpassed release has correct Schaefer-200 parcels and matched ABIDE features were computed for this attempt.",
        },
        "within_reference_ceiling": within_ref,
        "within_reference_matched_schaefer": within_matched,
        "hcp_rest_model": {
            "alpha_raw": float(m_rest_raw["alpha"]),
            "alpha_z": float(m_rest_z["alpha"]),
            "inner_residual_r_raw": round(float(m_rest_raw["inner_r"]), 4),
            "inner_residual_r_z": round(float(m_rest_z["inner_r"]), 4),
        },
        "hcp_thickness_model": {"alpha_raw": float(m_th_raw["alpha"]), "alpha_z": float(m_th_z["alpha"])},
        "hcp_stack": {
            "recipe": "HCP 4-fold subject OOF block scores for harmonised bandpassed rest and exp18 thickness; NNLS nonnegative weights + free intercept learned on HCP only; final HCP block models applied to matched ABIDE without refitting",
            "nnls_weights": {"rest_fc_schaefer200": float(w[0]), "cortical_thickness_glasser360": float(w[1])},
            "nnls_intercept": float(b),
            "hcp_oof_r_rest": round(float(pearson(oof_rest_h, y_h)), 6),
            "hcp_oof_r_thickness": round(float(pearson(oof_th_h, y_hcp)), 6),
            "hcp_oof_r_stack": round(float(pearson(oof_stack_h, y_hcp)), 6),
            "hcp_oof_note": "descriptive HCP OOF block/stack scores; NNLS weights fitted on these OOF scores, so OOF stack r is not an independent test",
        },
        "models": models,
        "calibrated_rest_only": {
            "legitimate_under_site_held_out_folds": True,
            "raw": rest_cal_raw,
            "z_within_cohort": rest_cal_z,
            "works": is_success(rest_cal_z),
            "fold_parameters": {"raw": folds_raw, "z_within_cohort": folds_z},
        },
        "quantified_iq": models["rest_only"]["quantified_iq"],
        "z_within_cohort": models["rest_only"]["z_within_cohort"],
        "per_site_r": {
            "rest_only": per_site_r(y_a, p_rest_raw, sites_a),
            "thickness_only": per_site_r(y_a, p_th_raw, sites_a),
            "rest_plus_thickness": per_site_r(y_a, p_stack_raw, sites_a),
            "rest_only_calibrated": per_site_r(y_a, pc_raw, sites_a),
        },
        "success_criterion": {"r_min": SUCCESS_R_MIN, "note": SUCCESS_NOTE},
        "runtime_s": round(time.time() - t0, 1),
    }
    out["works"] = any(bool(models[k]["works"]) for k in models) or bool(out["calibrated_rest_only"]["works"])
    out["best_model"] = max(models.keys(), key=lambda k: models[k]["z_within_cohort"]["point"]["r"])
    out["gap_vs_within_reference_r"] = round(float(models[out["best_model"]]["z_within_cohort"]["point"]["r"] - within_ref["quantified_iq"]["r"]["median"]), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="attempt1,attempt2,attempt3")
    ap.add_argument("--within-reps", type=int, default=N_REPS_WITHIN)
    args = ap.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    os.makedirs(EXP19_DIR, exist_ok=True)
    t0 = time.time()
    data = load_abide_cache()
    hcp_rest, hcp_thick, y_hcp, cov_hcp, subj_hcp, rows_hcp = load_hcp_rest_struct()
    within_ref = load_exp18_within_reference()
    combined_path = os.path.join(EXP19_DIR, "combined_results.json")
    combined = {"meta": {
        "experiment": "Experiment 19 - Transfer fixes in order: feature harmonisation, scalar calibration, bandpassed public HCP release",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED_EXP18,
        "bootstrap_draws": N_BOOT,
        "aggregate_only": True,
        "order": ["attempt_1_feature_harmonisation", "attempt_2_scalar_calibration", "attempt_3_bandpassed_public_release"],
    }}
    if within_ref is not None:
        combined["within_reference_exp18"] = within_ref
    p_raw = p_z = Xh_h = Xa_h = None
    if "attempt1" in stages:
        a1, p_raw, p_z, Xh_h, Xa_h = evaluate_attempt1(data, hcp_rest, hcp_thick, y_hcp, cov_hcp, subj_hcp, within_ref)
        combined["attempt_1_feature_harmonisation"] = a1
        print("attempt1 works:", a1["works"], flush=True)
    if "attempt2" in stages:
        if p_raw is None:
            a1, p_raw, p_z, Xh_h, Xa_h = evaluate_attempt1(data, hcp_rest, hcp_thick, y_hcp, cov_hcp, subj_hcp, within_ref)
        a2 = evaluate_attempt2(data, y_hcp, cov_hcp, within_ref, a1, p_raw, p_z, Xh_h, Xa_h)
        combined["attempt_2_scalar_calibration"] = a2
        print("attempt2 works:", a2["works"], flush=True)
    if "attempt3" in stages:
        a3 = evaluate_attempt3(data, hcp_rest, hcp_thick, y_hcp, cov_hcp, subj_hcp, within_ref, within_reps=args.within_reps)
        combined["attempt_3_bandpassed_public_release"] = a3
        print("attempt3 works:", a3["works"], "best", a3["best_model"], flush=True)

    # Determine first working step and overall verdict.
    steps = [
        ("attempt_1_feature_harmonisation", combined.get("attempt_1_feature_harmonisation")),
        ("attempt_2_scalar_calibration", combined.get("attempt_2_scalar_calibration")),
        ("attempt_3_bandpassed_public_release", combined.get("attempt_3_bandpassed_public_release")),
    ]
    first_work = None
    for name, res in steps:
        if res is not None and res.get("works"):
            first_work = name
            break
    combined["meta"]["built_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    combined["first_working_step"] = first_work
    combined["nothing_fixed_transfer"] = first_work is None
    combined["runtime_s"] = round(time.time() - t0, 1)
    with open(combined_path, "w") as f:
        json.dump(combined, f, indent=2)
    print("wrote", combined_path, "first_working_step", first_work, "runtime", combined["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
