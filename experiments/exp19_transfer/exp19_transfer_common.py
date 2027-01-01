"""Shared helpers for Experiment 19: transfer fixes in order.

Attempt 1: feature harmonisation (feature-wise site mean/SD standardisation).
Attempt 2: one scalar calibration slope/intercept fitted on ABIDE training
           sites only, applied to the held-out site.
Attempt 3: public bandpassed HCP release (Schaefer-200) with matched ABIDE
           Schaefer-200 features from the DCAN dense filtered timeseries;
           rerun rest-only, thickness-only and rest+thickness NNLS stack.

Aggregate outputs only; subject-level arrays stay in ~/hcp_cache/exp19_transfer.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp18_external", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp18_external_common import (  # noqa: E402
    EXP18_DIR,
    N_BOOT,
    N_FOLDS_WITHIN,
    N_REPS_WITHIN,
    SEED,
    SEED_EXP18,
    load_abide_cache,
    load_hcp_rest_struct,
    metrics,
    pearson,
    pearson_boot_metrics,
    zscore_rows,
)
from exp18_external_models import (  # noqa: E402
    apply_nnls_stack,
    fit_nnls_stack,
    fit_ridge_full,
    make_site_folds,
    oof_block_predictions,
    predict_ridge,
    within_cohort_oof,
)

EXP19_DIR = os.path.expanduser("~/hcp_cache/exp19_transfer")
SUCCESS_R_MIN = 0.20  # 60% of the 0.3330 within-ABIDE ceiling
SUCCESS_NOTE = (
    "Clear transfer judged against the within-ABIDE 0.3330 reference: point r >= 0.20 "
    "(at least 60% of the within-ABIDE ceiling) and subject-bootstrap 95% CI lower bound > 0."
)


def _z(v):
    v = np.asarray(v, dtype=np.float64)
    sd = float(v.std())
    return (v - v.mean()) / sd if sd > 0 else v - v.mean()


def zcol(X):
    """Standardise every feature (column) to mean 0, SD 1."""
    X = np.asarray(X, dtype=np.float32)
    m = X.mean(0)
    s = X.std(0)
    s = np.where(s < 1e-8, 1.0, s)
    return ((X - m) / s).astype(np.float32)


def harmonise(hcp_rowz, abide_rowz, sites):
    """Feature-wise standardisation inside HCP (whole cohort) and each ABIDE site.

    Inputs are subject row-z-scored rest features (exp11 recipe).  Each feature
    is then centred and scaled with the mean/SD of the cohort or site.  ABIDE
    site statistics use only that site's subjects and no target values.
    """
    Xh = zcol(hcp_rowz)
    Xa = np.empty_like(np.asarray(abide_rowz, dtype=np.float32))
    sites = np.asarray(sites).astype(str)
    for s in np.unique(sites):
        m = sites == s
        Xa[m] = zcol(np.asarray(abide_rowz)[m])
    return Xh, Xa


def per_site_r(y, pred, sites):
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    sites = np.asarray(sites).astype(str)
    out = {}
    for s in sorted(set(sites.tolist())):
        m = sites == s
        n = int(m.sum())
        if n >= 3 and np.std(y[m]) > 0 and np.std(pred[m]) > 0:
            r = round(float(np.corrcoef(y[m], pred[m])[0, 1]), 6)
        elif n == 2 and np.std(y[m]) > 0 and np.std(pred[m]) > 0:
            r = -1.0 if (y[m][0] - y[m][1]) * (pred[m][0] - pred[m][1]) < 0 else 1.0
        else:
            r = None
        out[s] = {"n": n, "r": r, "stable": bool(n >= 10)}
    return out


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


def summary_metrics(vals):
    return {k: _stat(vals[k]) for k in ("r", "r2", "mae")}


def calib_fit(y, p):
    slope, intercept = np.polyfit(np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64), 1)
    return float(slope), float(intercept)


def calibrate_loso(y, p, sites):
    """Leave-one-site-out calibration: fit slope/intercept on other sites only."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    sites = np.asarray(sites).astype(str)
    pc = np.empty_like(y)
    folds = {}
    for s in sorted(set(sites.tolist())):
        te = np.where(sites == s)[0]
        tr = np.setdiff1d(np.arange(len(sites)), te)
        sl, ic = calib_fit(y[tr], p[tr])
        pc[te] = sl * p[te] + ic
        folds[s] = {"slope": round(sl, 6), "intercept": round(ic, 6), "n_held_out": int(len(te))}
    return pc, folds


def calibrate_site_splits(y, p, sites, n_reps=N_REPS_WITHIN, n_folds=N_FOLDS_WITHIN, seed=SEED):
    """20 site-grouped 6-fold designs: calibrator fitted on training folds only."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    sites = np.asarray(sites).astype(str)
    reps = []
    for rep in range(n_reps):
        folds = make_site_folds(sites, seed + 1000 * rep, n_folds=n_folds)
        oof = np.empty_like(y)
        for te in folds:
            tr = np.setdiff1d(np.arange(len(sites)), te)
            sl, ic = calib_fit(y[tr], p[tr])
            oof[te] = sl * p[te] + ic
        mr = metrics(y, oof)
        mr["rep"] = rep
        reps.append(mr)
    agg = summary_metrics({k: [m[k] for m in reps] for k in ("r", "r2", "mae")})
    return {"aggregate": agg, "replicates": reps}


def is_success(metrics_block):
    p = metrics_block["point"] if "point" in metrics_block else metrics_block
    b = metrics_block["bootstrap"]["r"] if "bootstrap" in metrics_block else metrics_block["r"]
    low = b["ci95_low"] if isinstance(b, dict) else b
    return bool(p["r"] >= SUCCESS_R_MIN and low > 0)


def load_exp18_within_reference():
    p = os.path.join(EXP18_DIR, "within_results.json")
    if os.path.exists(p):
        d = json.load(open(p))
        return {
            "source": "Experiment 18 within-ABIDE site-held-out reference (360 Glasser cortical edges, exp11 recipe, age/sex/FD, 20 site-grouped 6-fold designs)",
            "n": d["n"],
            "n_sites": d["n_sites"],
            "quantified_iq": d["quantified_iq"]["aggregate"],
            "z_within_cohort": d["z_within_cohort"]["aggregate"],
        }
    return None
