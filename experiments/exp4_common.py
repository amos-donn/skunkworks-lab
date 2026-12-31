"""Shared helpers for Experiment 4 target harmonisation.

Builds FIQ test-type metadata for the frozen ABIDE I (962) and ABIDE II (866)
cohorts, target transforms, and metric summaries. All target statistics are
computed inside outer-training folds only.
"""
from __future__ import annotations

import csv
import json
import os
import urllib.request
from collections import Counter

import numpy as np
from scipy.io import loadmat  # noqa: F401  (kept for parity with environment)

ABIDE1_PHENO_URL = (
    "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/"
    "Phenotypic_V1_0b_preprocessed1.csv"
)
ABIDE2_PHENO_URL = (
    "https://github.com/data-indi/disease/releases/download/abide2_2/phenotypes.tsv"
)
CACHE = "/tmp/abide_exp/exp4"


def _download_if_missing(url: str, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def _clean_type(v: object) -> str:
    if v is None:
        return "UNKNOWN"
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "n/a", "na", "none", "-9999"):
        return "UNKNOWN"
    return s


def type_family(raw_type: str) -> str:
    """Collapse FIQ test names into WASI / WISC / WAIS / OTHER / UNKNOWN."""
    v = str(raw_type).upper().replace("-", "_")
    if v.startswith("WASI"):
        return "WASI"
    if v.startswith("WISC") or v.startswith("HAWIK"):
        return "WISC"
    if v.startswith("WAIS"):
        return "WAIS"
    if v in ("UNKNOWN", "MISSING", "-9999"):
        return "UNKNOWN"
    return "OTHER"


def load_abide1_types(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw FIQ test type, family) for ABIDE I ids (PCP FILE_IDs)."""
    ids = np.asarray(ids).astype(str)
    local = "/tmp/abide_exp/pheno.csv"
    path = local if os.path.exists(local) else _download_if_missing(ABIDE1_PHENO_URL, f"{CACHE}/pheno_abide1.csv")
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.DictReader(f))
    by_fid = {r.get("FILE_ID", ""): r for r in rows}
    raw = []
    for fid in ids:
        r = by_fid.get(fid)
        raw.append("UNKNOWN" if r is None else _clean_type(r.get("FIQ_TEST_TYPE")))
    raw = np.asarray(raw, dtype=str)
    fam = np.asarray([type_family(x) for x in raw], dtype=str)
    return raw, fam


def load_abide2_types(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw FIQ test type, family) for ABIDE II ids (ABIDEII_<sub>).

    Uses the baseline row in the ABIDE II composite phenotype table. Duplicate
    baseline rows (multiple DWI runs) have identical FIQ and test type; keep
    the first. Missing values become UNKNOWN.
    """
    ids = np.asarray(ids).astype(str)
    local = "/tmp/abide_exp/abide2_phenotypes.tsv"
    path = local if os.path.exists(local) else _download_if_missing(ABIDE2_PHENO_URL, f"{CACHE}/abide2_phenotypes.tsv")
    rows = {}
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for r in rd:
            if str(r.get("SESSION", "")).strip() != "Baseline":
                continue
            sub = str(r.get("subject_id", "")).replace("sub-", "").strip()
            if not sub:
                continue
            if sub not in rows:
                rows[sub] = r
    raw = []
    for fid in ids:
        sub = fid.replace("ABIDEII_", "")
        r = rows.get(sub)
        raw.append("UNKNOWN" if r is None else _clean_type(r.get("FIQ_TEST_TYPE")))
    raw = np.asarray(raw, dtype=str)
    fam = np.asarray([type_family(x) for x in raw], dtype=str)
    return raw, fam


def load_types(cohort: str, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if cohort == "abide1":
        return load_abide1_types(ids)
    if cohort == "abide2":
        return load_abide2_types(ids)
    raise ValueError(cohort)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def target_for_fold(
    mode: str,
    y: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    sites: np.ndarray,
    families: np.ndarray,
    type_min_n: int = 10,
    site_min_n: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build the outer-training target and test back-transform.

    Returns (y_fit_for_training, mu_test, sd_test, info). Predictions on the
    standardized target are mapped to the raw FIQ scale as
        pred_raw = mu_test + sd_test * pred_target.
    All statistics come from outer-training subjects only.
    """
    ytr = np.asarray(y[tr], dtype=np.float64)
    nte = len(te)
    gmu = float(ytr.mean())
    gsd = float(ytr.std(ddof=0))
    if not np.isfinite(gsd) or gsd < 1e-8:
        gsd = 1.0
    info = {"mode": mode, "global_mu": gmu, "global_sd": gsd}

    if mode == "raw":
        return ytr.copy(), np.zeros(nte), np.ones(nte), info

    if mode == "type_z":
        ftr = families[tr]
        fte = families[te]
        stats = {}
        for f in np.unique(ftr):
            vals = ytr[ftr == f]
            sd = float(vals.std(ddof=0))
            if len(vals) >= type_min_n and sd >= 1e-8:
                stats[str(f)] = (float(vals.mean()), sd)
            else:
                stats[str(f)] = (gmu, gsd)
        mu_tr = np.array([stats[str(f)][0] for f in ftr])
        sd_tr = np.array([stats[str(f)][1] for f in ftr])
        y_fit = (ytr - mu_tr) / sd_tr
        mu_te = np.array([stats.get(str(f), (gmu, gsd))[0] for f in fte])
        sd_te = np.array([stats.get(str(f), (gmu, gsd))[1] for f in fte])
        info["family_fallback_train"] = int(sum(1 for f in np.unique(ftr) if stats[str(f)] == (gmu, gsd)))
        info["family_fallback_test"] = int(sum(1 for f in fte if str(f) not in stats))
        info["family_stats"] = {k: [v[0], v[1]] for k, v in stats.items()}
        return y_fit, mu_te, sd_te, info

    if mode == "site_z":
        str_ = sites[tr]
        stats = {}
        for s in np.unique(str_):
            vals = ytr[str_ == s]
            sd = float(vals.std(ddof=0))
            if len(vals) >= site_min_n and sd >= 1e-8:
                stats[str(s)] = (float(vals.mean()), sd)
            else:
                stats[str(s)] = (gmu, gsd)
        mu_tr = np.array([stats[str(s)][0] for s in str_])
        sd_tr = np.array([stats[str(s)][1] for s in str_])
        y_fit = (ytr - mu_tr) / sd_tr
        # Held-out sites have no site statistics: map back with training global stats.
        mu_te = np.full(nte, gmu)
        sd_te = np.full(nte, gsd)
        info["site_fallback_train"] = int(sum(1 for s in np.unique(str_) if stats[str(s)] == (gmu, gsd)))
        info["site_stats"] = {k: [v[0], v[1]] for k, v in stats.items()}
        return y_fit, mu_te, sd_te, info

    raise ValueError(f"unknown target mode: {mode}")


def metrics_from_oof(oof: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> dict:
    r = pearson(oof, y)
    r2 = float(1.0 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
    mae = float(np.mean(np.abs(y - oof)))
    hi_formula = 50.0 + np.degrees(np.arcsin(np.clip(r, -1.0, 1.0))) / np.pi
    hi_emp = 100.0 * float(np.mean((oof > thresholds) == (y > thresholds)))
    return {
        "r": round(float(r), 6),
        "r2": round(r2, 6),
        "mae": round(mae, 6),
        "hi_lo_formula": round(float(hi_formula), 4),
        "hi_lo_empirical": round(float(hi_emp), 4),
        "within_10": round(100.0 * float(np.mean(np.abs(y - oof) <= 10.0)), 4),
        "within_15": round(100.0 * float(np.mean(np.abs(y - oof) <= 15.0)), 4),
        "pred_sd": round(float(oof.std()), 4),
    }


def stat_block(vals) -> dict:
    v = np.asarray(vals, dtype=float)
    return {
        "median": round(float(np.median(v)), 6),
        "q25": round(float(np.percentile(v, 25)), 6),
        "q75": round(float(np.percentile(v, 75)), 6),
        "min": round(float(v.min()), 6),
        "max": round(float(v.max()), 6),
        "mean": round(float(v.mean()), 6),
    }


def summarize_reps(reps: list[dict], n: int, n_sites: int, n_edges: int) -> dict:
    rvals = np.asarray([m["r"] for m in reps], dtype=float)
    out = {
        "n": n,
        "n_sites": n_sites,
        "n_edges": n_edges,
        "n_reps": len(reps),
        "r": stat_block([m["r"] for m in reps]),
        "r_harmonized": stat_block([m["r_harmonized"] for m in reps]),
        "hi_lo_formula_harmonized": stat_block([m["hi_lo_formula_harmonized"] for m in reps]),
        "r2": stat_block([m["r2"] for m in reps]),
        "mae": stat_block([m["mae"] for m in reps]),
        "hi_lo_formula": stat_block([m["hi_lo_formula"] for m in reps]),
        "hi_lo_empirical": stat_block([m["hi_lo_empirical"] for m in reps]),
        "within_10": stat_block([m["within_10"] for m in reps]),
        "within_15": stat_block([m["within_15"] for m in reps]),
        "n_splits_r_gt_020": int((rvals > 0.20).sum()),
        "n_splits_r_gt_000": int((rvals > 0.0).sum()),
        "n_splits_r_ge_050": int((rvals >= 0.50).sum()),
    }
    return out


def type_metadata(ids: np.ndarray, raw: np.ndarray, fam: np.ndarray) -> dict:
    return {
        "n": int(len(ids)),
        "raw_counts": dict(Counter(raw.tolist()).most_common()),
        "family_counts": dict(Counter(fam.tolist()).most_common()),
    }
