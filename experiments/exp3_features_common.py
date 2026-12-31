"""Shared connectivity variants and split-half reliability for Experiment 3."""
from __future__ import annotations

import numpy as np
from sklearn.covariance import ledoit_wolf

MIN_SCRUB_FRAMES = 50
FD_THRESHOLD = 0.5


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def raw_edges(ts: np.ndarray) -> np.ndarray:
    """Fisher-z Pearson edges, matching Experiment 1/2 preprocessing."""
    ts = np.asarray(ts, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(ts.T)
    C = np.nan_to_num(C, nan=0.0)
    C = np.clip(C, -0.999999, 0.999999)
    iu = np.triu_indices(C.shape[0], 1)
    return np.arctanh(C)[iu].astype(np.float32)


def shrink_and_partial_edges(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ledoit-Wolf covariance shrinkage and partial correlation edges.

    Returns (shrink_edges, partial_edges), both Fisher-z transformed.
    ROIs are standardised to unit variance (flat ROIs stay zero). The shrunk
    covariance matrix is converted to a correlation matrix for the shrinkage
    variant. The partial-correlation variant inverts the shrunk covariance
    (plus a small ridge 1e-6 * mean variance) and normalises off-diagonals.
    """
    ts = np.asarray(ts, dtype=np.float64)
    z = ts - ts.mean(0, keepdims=True)
    sd = z.std(0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    z = z / sd
    C, _ = ledoit_wolf(z, assume_centered=True)
    C = 0.5 * (C + C.T)
    p = C.shape[0]
    iu = np.triu_indices(p, 1)

    D = np.sqrt(np.maximum(np.diag(C), 1e-12))
    R = C / np.outer(D, D)
    R = np.clip(R, -0.999999, 0.999999)
    shrink = np.arctanh(R)[iu].astype(np.float32)

    ridge = 1e-6 * max(float(np.trace(C)) / p, 1e-8)
    P = np.linalg.inv(C + ridge * np.eye(p))
    d = np.sqrt(np.maximum(np.diag(P), 1e-12))
    PC = -P / np.outer(d, d)
    np.fill_diagonal(PC, 1.0)
    PC = np.clip(PC, -0.999999, 0.999999)
    partial = np.arctanh(PC)[iu].astype(np.float32)
    return shrink, partial


def make_scrub_mask(fd: np.ndarray, T: int) -> np.ndarray:
    """Boolean keep mask for frames with FD <= 0.5 mm.

    If fewer than 50 frames remain, keep the 50 frames with the lowest FD
    (in time order). Works for both continuous FD (ABIDE I) and a discrete
    DCAN mask (pass 0/1 values where 0 = keep, converted before calling).
    """
    fd = np.asarray(fd, dtype=np.float64).ravel()
    n = min(len(fd), T)
    fd = fd[:n]
    keep = fd <= FD_THRESHOLD
    if keep.sum() < MIN_SCRUB_FRAMES:
        order = np.argsort(fd, kind="stable")[: min(MIN_SCRUB_FRAMES, n)]
        keep = np.zeros(n, dtype=bool)
        keep[order] = True
    return keep


def split_half_reliability_all(ts: np.ndarray, keep_mask: np.ndarray | None = None) -> dict[str, float]:
    """Split-half edge-vector reliability for all four variants in one pass."""
    ts = np.asarray(ts, dtype=np.float64)
    n = ts.shape[0]
    h = n // 2
    out = {v: float("nan") for v in ["raw_fisher", "cov_shrinkage", "partial_corr", "motion_scrub"]}
    if h < 10:
        return out
    a, b = ts[:h], ts[h : 2 * h]
    ra, rb = raw_edges(a), raw_edges(b)
    sa, pa = shrink_and_partial_edges(a)
    sb, pb = shrink_and_partial_edges(b)
    out["raw_fisher"] = pearson(ra, rb)
    out["cov_shrinkage"] = pearson(sa, sb)
    out["partial_corr"] = pearson(pa, pb)
    if keep_mask is not None:
        tsc = ts[keep_mask]
        hc = tsc.shape[0] // 2
        if hc >= 10:
            out["motion_scrub"] = pearson(raw_edges(tsc[:hc]), raw_edges(tsc[hc : 2 * hc]))
    return out


def split_half_reliability(ts: np.ndarray, variant: str, keep_mask: np.ndarray | None = None) -> float:
    """Pearson r between edge vectors from first and second half of usable frames."""
    ts = np.asarray(ts, dtype=np.float64)
    if variant == "motion_scrub":
        ts = ts[keep_mask]
    n = ts.shape[0]
    h = n // 2
    if h < 10:
        return float("nan")
    a, b = ts[:h], ts[h : 2 * h]
    if variant == "raw_fisher":
        ea, eb = raw_edges(a), raw_edges(b)
    elif variant == "cov_shrinkage":
        ea = shrink_and_partial_edges(a)[0]
        eb = shrink_and_partial_edges(b)[0]
    elif variant == "partial_corr":
        ea = shrink_and_partial_edges(a)[1]
        eb = shrink_and_partial_edges(b)[1]
    elif variant == "motion_scrub":
        ea, eb = raw_edges(a), raw_edges(b)
    else:
        raise ValueError(variant)
    return pearson(ea, eb)
