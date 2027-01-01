"""Shared data loading and modelling helpers for Experiment 26.

Experiment 26 pools HCP Young Adult with external cohorts on matched
Schaefer-200 resting-state FC edges (19,900 edges).  The HCP features come
from the public LLNL/UCSD bandpassed HCP-YA release (non-GSR) and the ABIDE II
features from public fcp-indi DCAN filtered dense resting timeseries
parcellated with the same Schaefer-2018 200-parcel 7-network atlas.

Everything subject-level stays in ~/hcp_cache/exp26 outside git.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

CACHE = os.path.expanduser("~/hcp_cache/exp26")
ABIDE_PARTS = os.path.expanduser("~/hcp_cache/exp18_external/parts")
ABIDE_DENSE = {
    100: os.path.join(CACHE, "abide_schaefer100_parts"),
    200: os.path.join(CACHE, "abide_schaefer200_parts"),
}
ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
SEED_BASE = 20270126
N_SEEDS = 20
N_FOLDS = 5
N_BOOT = 1000
BOOT_SEED = 20270127


def row_z(X: np.ndarray) -> np.ndarray:
    a = np.asarray(X, dtype=np.float32)
    mu = a.mean(axis=1, keepdims=True)
    sd = a.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = ((a - mu) / sd).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite row-z matrix")
    return out


def parse_age_band(v) -> float:
    s = str(v)
    m = re.search(r"(\d+)\D+(\d+)", s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0
    m = re.search(r"(\d+)\s*\+", s)
    if m:
        return float(m.group(1)) + 2.0
    return float("nan")


def load_hcp(scale: int = 200) -> dict:
    d = np.load(os.path.join(CACHE, f"hcp_public_schaefer{scale}.npz"))
    beh = pd.read_csv(os.path.join(CACHE, "unrestricted_HCP_behavioral.csv"), low_memory=False)
    beh["Subject"] = beh["Subject"].astype(str)
    beh = beh.drop_duplicates("Subject", keep="first").set_index("Subject")
    subs = [str(s) for s in d["subjects"]]
    y_raw = np.full(len(subs), np.nan, dtype=np.float64)
    age = np.full(len(subs), np.nan, dtype=np.float64)
    sex = np.full(len(subs), np.nan, dtype=np.float64)
    for i, s in enumerate(subs):
        if s not in beh.index:
            continue
        r = beh.loc[s]
        try:
            y_raw[i] = float(r["CogTotalComp_AgeAdj"])
        except Exception:
            pass
        try:
            age[i] = parse_age_band(r["Age"])
        except Exception:
            pass
        try:
            sex[i] = 1.0 if str(r["Gender"]).strip().upper().startswith("M") else 0.0
        except Exception:
            pass
    X_rest = np.asarray(d["X_rest"], dtype=np.float32)
    X_task = np.asarray(d["X_task"], dtype=np.float32) if "X_task" in d.files else None
    n_rest = np.asarray(d["n_rest_runs"])
    keep = (
        np.isfinite(y_raw)
        & np.isfinite(age)
        & np.isfinite(sex)
        & np.isfinite(X_rest).all(axis=1)
        & (n_rest > 0)
    )
    out = {
        "subjects": np.array(subs, dtype=str)[keep],
        "y": y_raw[keep],
        "cov": np.column_stack([age[keep], sex[keep]]),
        "X_rest": X_rest[keep],
        "n_rest_runs": n_rest[keep],
        "raw_n": len(subs),
    }
    if X_task is not None:
        out["X_task"] = X_task[keep]
    else:
        out["X_task"] = None
    return out


def load_abide(scale: int = 200) -> dict:
    rows = []
    for p in sorted(glob.glob(os.path.join(ABIDE_PARTS, "*.npz"))):
        sub = os.path.basename(p)[:-4]
        dp = os.path.join(ABIDE_DENSE[scale], f"{sub}.npz")
        if not os.path.exists(dp):
            continue
        meta = np.load(p, allow_pickle=True)
        edge = np.load(dp, allow_pickle=True)
        if edge["edges"].shape != ((scale * (scale - 1) // 2),):
            raise RuntimeError(f"bad dense edges shape for {sub}")
        rows.append(
            {
                "sub": sub,
                "site": str(meta["site"]),
                "y": float(meta["y"]),
                "cov": meta["cov"].astype(np.float64),
                "edges": edge["edges"].astype(np.float32),
                "thickness": meta["thickness"].astype(np.float32),
                "thickness_ok": bool(meta["thickness_ok"]),
                "n_frames": int(meta["n_frames"]),
            }
        )
    subs = [r["sub"] for r in rows]
    return {
        "subjects": np.array(subs, dtype=str),
        "site": np.array([r["site"] for r in rows], dtype=str),
        "y": np.array([r["y"] for r in rows], dtype=np.float64),
        "cov": np.stack([r["cov"] for r in rows]),
        "X_rest": np.stack([r["edges"] for r in rows]),
        "thickness": np.stack([r["thickness"] for r in rows]),
        "thickness_ok": np.array([r["thickness_ok"] for r in rows], dtype=bool),
        "n_frames": np.array([r["n_frames"] for r in rows], dtype=np.int32),
        "raw_n": len(rows),
    }


def load_hcp_batches(subjects) -> dict:
    js = json.load(open(os.path.join(CACHE, "hcpya_subject_batch_splits.json")))
    mp = {}
    for b, ss in js.items():
        for s in ss:
            mp[str(s)] = str(b)
    out = {}
    for i, s in enumerate([str(x) for x in subjects]):
        out[s] = mp.get(s, f"missing-{i}")
    return out


def make_hcp_folds(subjects, batches, seed, n_folds=N_FOLDS):
    subs = [str(s) for s in subjects]
    uniq = sorted(set(batches[s] for s in subs))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    sizes = {b: sum(1 for s in subs if batches[s] == b) for b in uniq}
    load = np.zeros(n_folds, dtype=int)
    fb = {}
    for b in uniq:
        k = int(np.argmin(load))
        fb[b] = k
        load[k] += sizes[b]
    return np.array([fb[batches[s]] for s in subs], dtype=int)


def make_site_folds(sites, seed, n_folds=N_FOLDS):
    sites = np.asarray([str(s) for s in sites])
    uniq = sorted(set(sites.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    counts = {u: int((sites == u).sum()) for u in uniq}
    load = np.zeros(n_folds, dtype=int)
    fs = {}
    for u in uniq:
        k = int(np.argmin(load))
        fs[u] = k
        load[k] += counts[u]
    return np.array([fs[s] for s in sites], dtype=int)


def _design(cov_tr, cov_te):
    cov_tr = np.asarray(cov_tr, dtype=np.float64).copy()
    cov_te = np.asarray(cov_te, dtype=np.float64).copy()
    for j in range(cov_tr.shape[1]):
        med = np.nanmedian(cov_tr[:, j])
        if not np.isfinite(med):
            med = 0.0
        cov_tr[np.isnan(cov_tr[:, j]), j] = med
        cov_te[np.isnan(cov_te[:, j]), j] = med
    mu = cov_tr.mean(0)
    sd = cov_tr.std(0)
    sd[sd < 1e-10] = 1.0
    Dtr = np.column_stack([np.ones(len(cov_tr)), (cov_tr - mu) / sd])
    Dte = np.column_stack([np.ones(len(cov_te)), (cov_te - mu) / sd])
    return Dtr, Dte


def ridge_gcv(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, centered: bool = False):
    """Kernel ridge with alpha chosen by GCV on the training rows only."""
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xte = np.asarray(Xte, dtype=np.float32)
    if centered:
        # Columns were already residualised on an intercept in training.
        G = (Xtr @ Xtr.T).astype(np.float64)
        K = (Xte @ Xtr.T).astype(np.float64)
    else:
        xm = Xtr.mean(axis=0, dtype=np.float64).astype(np.float32)
        A = Xtr - xm
        B = Xte - xm
        G = (A @ A.T).astype(np.float64)
        K = (B @ A.T).astype(np.float64)
        del A, B
    G = 0.5 * (G + G.T)
    y = np.asarray(ytr, dtype=np.float64)
    ym = float(y.mean())
    yc = y - ym
    lam, V = np.linalg.eigh(G)
    lam = np.maximum(lam, 0.0)
    proj = V.T @ yc
    n = len(y)
    best_a, best_gcv = None, np.inf
    for a in ALPHAS:
        f = lam / (lam + a)
        resid = yc - V @ (proj * f)
        rss = float(np.dot(resid, resid))
        df = float(np.sum(f))
        denom = max(1.0 - df / n, 1e-8)
        gcv = (rss / n) / (denom * denom)
        if gcv < best_gcv:
            best_gcv, best_a = gcv, float(a)
    coef = proj / (lam + best_a)
    pred = K @ (V @ coef) + ym
    return pred.astype(np.float64), best_a, best_gcv


def fit_predict_multi(cohorts, tr_list, te_list, harmonize=True, indicator=False, scales=None):
    """Fit one ridge across cohorts with fold-internal harmonisation.

    Each cohort dict provides X (already row-z), y and cov.  Feature z-scoring
    is fitted on that cohort's training rows only (harmonize=True), then both
    features and cohort-standardised target are residualised on age and sex
    using training rows of that cohort only.  A shared ridge is fitted on the
    concatenated residualised training rows.  Test predictions are mapped back
    to raw IQ units with the cohort's training target mean/SD.
    """
    if scales is None:
        scales = [1.0] * len(cohorts)
    prep = []
    if not harmonize:
        n_tot = sum(len(tr) for tr in tr_list)
        s = None
        ss = None
        for c, tr in zip(cohorts, tr_list):
            Xtr = np.asarray(c["X"][tr], dtype=np.float64)
            s0 = Xtr.sum(axis=0)
            ss0 = (Xtr * Xtr).sum(axis=0)
            s = s0 if s is None else s + s0
            ss = ss0 if ss is None else ss + ss0
        mu_g = (s / n_tot).astype(np.float32)
        var_g = np.maximum(ss / n_tot - (s / n_tot) ** 2, 1e-12)
        sd_g = np.sqrt(var_g).astype(np.float32)
    for c, tr, te, sc in zip(cohorts, tr_list, te_list, scales):
        X = c["X"]
        y = c["y"]
        cov = c["cov"]
        tr = np.asarray(tr, dtype=int)
        te = np.asarray(te, dtype=int)
        Dtr, Dte = _design(cov[tr], cov[te])
        Xtr = np.asarray(X[tr], dtype=np.float32)
        Xte = np.asarray(X[te], dtype=np.float32)
        if harmonize:
            mu = Xtr.mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = Xtr.std(axis=0, dtype=np.float64).astype(np.float32)
            sd = np.where(sd < 1e-8, 1.0, sd)
        else:
            mu, sd = mu_g, sd_g
        Ztr = (Xtr - mu) / sd
        Zte = (Xte - mu) / sd
        del Xtr, Xte
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)
        Bc = pinv @ Ztr
        Ztr = Ztr - Dtr32 @ Bc
        Zte = Zte - Dte32 @ Bc
        del Bc, Dtr32, Dte32
        ytr_raw = y[tr]
        ym = float(ytr_raw.mean())
        ys = float(ytr_raw.std())
        if ys < 1e-8:
            ys = 1.0
        yz_tr = (ytr_raw - ym) / ys
        by = np.linalg.lstsq(Dtr, yz_tr, rcond=None)[0]
        yres = (yz_tr - Dtr @ by).astype(np.float64)
        prep.append(
            {
                "Ztr": Ztr,
                "Zte": Zte,
                "Dte": Dte,
                "yres": yres,
                "ym": ym,
                "ys": ys,
                "by": by,
            }
        )
    Xtr_all = np.vstack([p["Ztr"] for p in prep] + ([np.empty((0, 0))] if False else []))
    if indicator:
        parts = []
        for k, p in enumerate(prep):
            ind = np.full((len(p["Ztr"]), len(prep) - 1), -1.0, dtype=np.float32)
            if len(prep) > 1:
                for j in range(len(prep) - 1):
                    ind[:, j] = 1.0 if k > j else 0.0
            parts.append(np.hstack([p["Ztr"], ind]))
        Xtr_all = np.vstack(parts)
        yres_all = np.concatenate([p["yres"] for p in prep])
        Xte_parts = []
        for k, p in enumerate(prep):
            ind = np.full((len(p["Zte"]), len(prep) - 1), -1.0, dtype=np.float32)
            if len(prep) > 1:
                for j in range(len(prep) - 1):
                    ind[:, j] = 1.0 if k > j else 0.0
            Xte_parts.append(np.hstack([p["Zte"], ind]))
        Xte_all = np.vstack(Xte_parts)
    else:
        yres_all = np.concatenate([p["yres"] for p in prep])
        Xte_all = np.vstack([p["Zte"] for p in prep])
        if len(prep) > 1 and any(len(p["Zte"]) for p in prep):
            pass
    pred_all, alpha, gcv = ridge_gcv(Xtr_all, yres_all, Xte_all, centered=(not indicator))
    out = []
    pos = 0
    for p in prep:
        m = len(p["Zte"])
        pz = pred_all[pos : pos + m] + p["Dte"] @ p["by"]
        pos += m
        out.append(
            {
                "pred_z": pz.astype(np.float64),
                "pred_raw": (pz * p["ys"] + p["ym"]).astype(np.float64),
                "alpha": alpha,
                "ym": p["ym"],
                "ys": p["ys"],
            }
        )
    return out


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def bootstrap_r_ci(y, p, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = len(y)
    out = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        out[i] = pearson(y[idx], p[idx])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def paired_bootstrap_r_ci(y, p_a, p_b, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.float64)
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    n = len(y)
    out = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        out[i] = pearson(y[idx], p_b[idx]) - pearson(y[idx], p_a[idx])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
