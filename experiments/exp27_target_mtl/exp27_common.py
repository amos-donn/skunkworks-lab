"""Shared definitions for Experiment 27: target transforms and multi-task learning.

Pre-registered protocol and kill rule: see exp27_protocol.md (written before
any run). All new files use the ``exp27_`` prefix.

Baseline: the exp20 exact-S3 seven-input NNLS stack, median r = 0.6802 on the
20 fresh family-batch-grouped split designs (seeds 20270103 + 1000*r).

Lever 1: target transforms (rank-normalised ridge; high/low logistic) fitted
inside outer-training folds only, mapped back to IQ units and stacked.
Lever 2: multi-task kernel ridge on IQ plus seven complete NIH Toolbox
age-adjusted cognitive subtests, shared + IQ-specific deviation (penalty ratio
4:1), tuned on inner IQ MSE only, read out IQ and stacked.

No tuning after results. Aggregate-only outputs in git.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import rankdata

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))
sys.path.insert(0, str(_HERE))

import exp20_common as e20c  # noqa: E402
from exp11_common import ALPHAS  # noqa: E402
from exp13_contrasts_common import (  # noqa: E402
    fit_nnls_stack, metrics_from_oof, prep_flat, prepare_outer,
)
from exp14_nested_common import load_family_batches  # noqa: E402
from exp17_freshseeds_common import (  # noqa: E402
    FRESH17_SEED_BASE, FRESH17_SEEDS, REPS, build_fresh17_splits,
)

CACHE = os.path.expanduser("~/hcp_cache/exp27")
PARTS_DIR = os.path.join(CACHE, "parts")
OOF_DIR = os.path.join(CACHE, "oof")
os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

BEHAVIORAL_CSV = os.path.expanduser("~/hcp_cache/unrestricted_HCP_behavioral.csv")
RECORD_BEFORE = 0.6802
N_FOLDS = 10
N_INNER = 4
SCALES = [100, 200, 400, 600, 1000]
SCALE_SCORE_KEYS = {r: f"schaefer{r}_task" for r in SCALES}
REST_SCORE_KEY = "rest_block_exact_s3_schaefer200"
FULL86_SCORE_KEY = "full86_contrast"
STACK_INPUTS = [
    SCALE_SCORE_KEYS[100], SCALE_SCORE_KEYS[200], SCALE_SCORE_KEYS[400],
    SCALE_SCORE_KEYS[600], SCALE_SCORE_KEYS[1000], REST_SCORE_KEY, FULL86_SCORE_KEY,
]
BLOCK_FEATURE_COUNTS = {
    SCALE_SCORE_KEYS[100]: 700,
    SCALE_SCORE_KEYS[200]: 1400,
    SCALE_SCORE_KEYS[400]: 2800,
    SCALE_SCORE_KEYS[600]: 4200,
    SCALE_SCORE_KEYS[1000]: 6986,
    REST_SCORE_KEY: 19900,
    FULL86_SCORE_KEY: 85828,
}

AUX_TARGETS = [
    ("PicSeq_AgeAdj", "Picture Sequence Memory"),
    ("CardSort_AgeAdj", "Dimensional Change Card Sort"),
    ("Flanker_AgeAdj", "Flanker Inhibitory Control and Attention"),
    ("ListSort_AgeAdj", "List Sorting Working Memory"),
    ("PicVocab_AgeAdj", "Picture Vocabulary"),
    ("ReadEng_AgeAdj", "Oral Reading Recognition"),
    ("ProcSpeed_AgeAdj", "Pattern Comparison Processing Speed"),
]
AUX_TARGET_NAMES = [x[0] for x in AUX_TARGETS]
MTL_TASKS = ["CogTotalComp_AgeAdj"] + AUX_TARGET_NAMES
MTL_COUPLING_RATIO = 4.0

# Model keys for the four stacks produced by exp27.
MODEL_KEYS = [
    "raw_recomputed_stack7",
    "stack_rank_normal",
    "stack_high_low_logistic",
    "stack_multi_task",
]
MODEL_DESCRIPTIONS = {
    "raw_recomputed_stack7": "Sanity recomputation of the exp20 raw-target seven-input stack from the same folds and Gram matrices",
    "stack_rank_normal": "Lever 1a: seven-input NNLS stack of rank-normalised-target ridge base scores mapped back to IQ units",
    "stack_high_low_logistic": "Lever 1b: seven-input NNLS stack of median-split high/low logistic base scores mapped back to IQ units",
    "stack_multi_task": "Lever 2: seven-input NNLS stack of multi-task (IQ + 7 cognitive subtests) IQ-readout base scores",
}

KILL_RULE = (
    "For each lever, if no variant gives a fresh-seed paired 95% delta-r interval "
    "against the exp20 0.6802 baseline with its lower bound above zero, stop that "
    "lever, report it as a dead end, and say so in one line. Do not tune "
    "hyperparameters after seeing results."
)
RECORD_RULE = (
    "A result counts as a record only if its median r point estimate is above 0.68 "
    "and its fresh-seed paired interval against the baseline is above zero. "
    "Anything at or below 0.68 is a tie or replication, not a record."
)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_baseline_parts():
    parts = []
    for r in range(REPS):
        p = os.path.join(os.path.expanduser("~/hcp_cache/exp20/parts"), f"rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp20 part {p}")
        d = json.loads(Path(p).read_text())
        if int(d["rep"]) != r or int(d["seed"]) != FRESH17_SEEDS[r]:
            raise RuntimeError(f"bad exp20 rep/seed in {p}")
        parts.append(d)
    return parts


def load_aux_targets(subjects):
    """Load the seven complete aux cognitive targets for the 960 cohort rows."""
    subs = [str(s).strip() for s in subjects]
    wanted = {s: i for i, s in enumerate(subs)}
    if len(wanted) != len(subs):
        raise RuntimeError("duplicate subjects in cohort")
    vals = np.full((len(subs), len(AUX_TARGET_NAMES)), np.nan, dtype=np.float64)
    with open(BEHAVIORAL_CSV, newline="") as f:
        reader = csv.DictReader(f)
        missing_cols = [c for c in AUX_TARGET_NAMES if c not in reader.fieldnames]
        if missing_cols:
            raise RuntimeError(f"behavioral CSV missing columns {missing_cols}")
        for row in reader:
            s = str(row["Subject"]).strip()
            if s.endswith(".0"):
                s = s[:-2]
            if s not in wanted:
                continue
            i = wanted[s]
            for j, c in enumerate(AUX_TARGET_NAMES):
                v = row[c]
                if v is None or str(v).strip() == "" or str(v).strip().lower() == "nan":
                    continue
                vals[i, j] = float(v)
    n_missing = int(np.isnan(vals).sum())
    if n_missing != 0:
        raise RuntimeError(f"aux targets have {n_missing} missing values in cohort")
    if not np.isfinite(vals).all():
        raise RuntimeError("non-finite aux targets")
    return vals


def load_design():
    """Load exact exp20 960-subject features, rest200, splits and baseline parts."""
    design = e20c.load_exp20_design()
    cohort = design["cohort"]
    if cohort["n"] != 960:
        raise RuntimeError(f"expected 960 cohort rows, got {cohort['n']}")
    rest200 = e20c.load_exact_rest(rowz=True)
    if rest200.shape != (960, 19900):
        raise RuntimeError(f"bad rest200 shape {rest200.shape}")
    splits, seed_check = build_fresh17_splits(cohort["subjects"], load_family_batches())
    if len(splits) != REPS:
        raise RuntimeError("bad number of fresh split designs")
    aux = load_aux_targets(cohort["subjects"])
    return {
        "design": design,
        "cohort": cohort,
        "rest200": rest200,
        "aux": aux,
        "splits": splits,
        "seed_check": seed_check,
        "baseline_parts": load_baseline_parts(),
    }


def blocks_for_design(D):
    d = D["design"]
    return [
        (SCALE_SCORE_KEYS[100], d["scale_designs"][100]),
        (SCALE_SCORE_KEYS[200], d["scale_designs"][200]),
        (SCALE_SCORE_KEYS[400], d["scale_designs"][400]),
        (SCALE_SCORE_KEYS[600], d["scale_designs"][600]),
        (SCALE_SCORE_KEYS[1000], d["scale_designs"][1000]),
        (REST_SCORE_KEY, D["rest200"]),
        (FULL86_SCORE_KEY, d["X"]),
    ]


# --------------------------- target transform helpers ---------------------------

def rank_normal_scores(y):
    """Blom rank-normal scores for a training vector."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    r = rankdata(y, method="average")
    u = (r - 0.375) / (n + 0.25)
    return ndtri(np.clip(u, 1e-9, 1.0 - 1e-9))


def transform_to_normal(y_train, y_values):
    """Map new values through the training empirical CDF to Blom-normal scores."""
    yt = np.sort(np.asarray(y_train, dtype=np.float64))
    n = len(yt)
    probs = (np.arange(1, n + 1, dtype=np.float64) - 0.375) / (n + 0.25)
    u = np.interp(np.asarray(y_values, dtype=np.float64), yt, probs,
                  left=probs[0], right=probs[-1])
    return ndtri(np.clip(u, 1e-9, 1.0 - 1e-9))


def normal_to_raw(z_values, y_train):
    """Inverse empirical quantile map from normal scores back to training units."""
    y = np.asarray(y_train, dtype=np.float64)
    z = rank_normal_scores(y)
    order = np.argsort(y, kind="mergesort")
    return np.interp(np.asarray(z_values, dtype=np.float64),
                     z[order], y[order], left=y[order][0], right=y[order][-1])


def quantile_map(y_ref, p):
    """Map probabilities to training empirical quantiles."""
    y = np.sort(np.asarray(y_ref, dtype=np.float64))
    n = len(y)
    probs = (np.arange(n, dtype=np.float64) + 0.5) / n
    return np.interp(np.asarray(p, dtype=np.float64), probs, y,
                     left=y[0], right=y[-1])


def median_split_labels(y):
    """Balanced deterministic high (+1) / low (-1) labels on training rows."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    order = np.argsort(y, kind="mergesort")
    t = np.full(n, -1.0, dtype=np.float64)
    t[order[n // 2:]] = 1.0
    return t


# --------------------------- kernel ridge / logistic helpers ---------------------------

def ridge_inner_all(y_inner, lam, V, C, alpha_scale=1.0):
    """Inner-test ridge predictions for all ALPHAS given inner eigen factors.

    y_inner: target aligned with inner-training rows.
    Returns array (n_inner_test, n_alphas).
    """
    b = np.asarray(y_inner, dtype=np.float64)
    bm = float(b.mean())
    proj = V.T @ (b - bm)
    alphas = np.asarray(ALPHAS, dtype=np.float64) * float(alpha_scale)
    return C @ (proj[:, None] / (lam[:, None] + alphas[None, :])) + bm


def fit_logistic_eigen(Z, t, alpha):
    """L2 kernel logistic regression in eigen-feature coordinates Z (n x r)."""
    r = Z.shape[1]
    y01 = 0.5 * (np.asarray(t, dtype=np.float64) + 1.0)
    tt = np.asarray(t, dtype=np.float64)

    def fg(w):
        f = Z @ w
        loss = float(np.logaddexp(0.0, -tt * f).sum() + alpha * float(np.dot(w, w)))
        p = expit(f)
        g = Z.T @ (p - y01) + 2.0 * alpha * w
        return loss, g

    res = minimize(
        fg, np.zeros(r, dtype=np.float64), jac=True, method="L-BFGS-B",
        options={"maxiter": 80, "ftol": 1e-10, "gtol": 1e-5, "maxls": 30},
    )
    return res.x, float(res.fun)


def logistic_predict(C, w, lam):
    """Test logits from cross-basis C = Cross @ V and eigen-feature weights w."""
    inv_sqrt = np.where(lam > 1e-10, 1.0 / np.sqrt(np.maximum(lam, 1e-30)), 0.0)
    return C @ (w * inv_sqrt)


def fit_block_all_models(G, K, yres, aux_tr, aux_te, inner, cov_tr_part, cov_te_part):
    """Fit raw, rank, high/low logistic and multi-task base scores on one block/fold.

    All targets, labels, standardisations, alphas and mappings use outer-training
    rows only; inner loops use inner-training rows only for mappings.
    Returns dict of inner OOF predictions (aligned with outer-training rows),
    outer-test predictions, selected alphas and diagnostics.
    """
    n_tr = len(yres)
    n_te = len(cov_te_part)
    na = len(ALPHAS)
    alphas = np.asarray(ALPHAS, dtype=np.float64)
    aux_tr = np.asarray(aux_tr, dtype=np.float64)
    aux_te = np.asarray(aux_te, dtype=np.float64)
    if aux_tr.shape != (n_tr, len(AUX_TARGET_NAMES)):
        raise RuntimeError("bad aux_tr shape")
    if aux_te.shape != (n_te, len(AUX_TARGET_NAMES)):
        raise RuntimeError("bad aux_te shape")

    inner_raw = np.zeros((n_tr, na), dtype=np.float64)
    inner_rank_mse = np.zeros(na, dtype=np.float64)
    inner_logit_ll = np.zeros(na, dtype=np.float64)
    inner_mtl_mse = np.zeros(na, dtype=np.float64)
    fold_store = []

    for itr, ite in inner:
        itr = np.asarray(itr, dtype=int)
        ite = np.asarray(ite, dtype=int)
        G_II = G[np.ix_(itr, itr)]
        G_JI = G[np.ix_(ite, itr)]
        GramA = G_II - G_II.mean(0)[None, :] - G_II.mean(1)[:, None] + G_II.mean()
        GramA = 0.5 * (GramA + GramA.T)
        Cross = G_JI - G_JI.mean(0)[None, :] - G_JI.mean(1)[:, None] + G_JI.mean()
        lam, V = np.linalg.eigh(GramA)
        lam = np.maximum(lam, 0.0)
        C = Cross @ V
        inv_sqrt = np.where(lam > 1e-10, 1.0 / np.sqrt(np.maximum(lam, 1e-30)), 0.0)
        Z = V * np.sqrt(lam)[None, :]

        # Raw-target ridge (sanity recomputation of exp20).
        raw_all = ridge_inner_all(yres[itr], lam, V, C, 1.0)
        inner_raw[ite, :] = raw_all

        # Rank-normalised target ridge.
        y_in = np.asarray(yres[itr], dtype=np.float64)
        z_in = rank_normal_scores(y_in)
        z_test_true = transform_to_normal(y_in, yres[ite])
        z_pred_all = ridge_inner_all(z_in, lam, V, C, 1.0)
        inner_rank_mse += np.sum((z_pred_all - z_test_true[:, None]) ** 2, axis=0)

        # High/low median-split logistic.
        t_in = median_split_labels(y_in)
        thr_in = float(np.median(y_in))
        tv = np.where(yres[ite] > thr_in, 1.0, -1.0)
        logit_all = np.zeros((len(ite), na), dtype=np.float64)
        for j, alpha in enumerate(alphas):
            w, _ = fit_logistic_eigen(Z, t_in, float(alpha))
            f_test = logistic_predict(C, w, lam)
            logit_all[:, j] = f_test
            inner_logit_ll[j] += float(np.logaddexp(0.0, -tv * f_test).sum())

        # Multi-task hierarchical kernel ridge (IQ + 7 aux targets).
        R = np.column_stack([y_in, aux_tr[itr]])
        mu = R.mean(axis=0)
        sd = R.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Zt = (R - mu) / sd
        y_bar = Zt.mean(axis=1)
        y_diff = Zt[:, 0] - y_bar
        pred_bar = ridge_inner_all(y_bar, lam, V, C, 1.0)
        pred_diff = ridge_inner_all(y_diff, lam, V, C, MTL_COUPLING_RATIO)
        pred_z_iq = pred_bar + pred_diff
        pred_yres_all = pred_z_iq * float(sd[0]) + float(mu[0])
        inner_mtl_mse += np.sum((pred_yres_all - yres[ite][:, None]) ** 2, axis=0)

        fold_store.append({
            "itr": itr, "ite": ite,
            "z_pred_all": z_pred_all, "logit_all": logit_all,
            "pred_yres_all": pred_yres_all,
        })

    alpha_raw = float(alphas[int(np.argmin(np.mean((inner_raw - yres[:, None]) ** 2, axis=0)))])
    alpha_rank = float(alphas[int(np.argmin(inner_rank_mse))])
    alpha_logit = float(alphas[int(np.argmin(inner_logit_ll))])
    alpha_mtl = float(alphas[int(np.argmin(inner_mtl_mse))])

    raw_inner = inner_raw[:, int(np.where(alphas == alpha_raw)[0][0])] + cov_tr_part
    rank_inner = np.zeros(n_tr, dtype=np.float64)
    logit_inner = np.zeros(n_tr, dtype=np.float64)
    mtl_inner = np.zeros(n_tr, dtype=np.float64)
    j_rank = int(np.where(alphas == alpha_rank)[0][0])
    j_logit = int(np.where(alphas == alpha_logit)[0][0])
    j_mtl = int(np.where(alphas == alpha_mtl)[0][0])
    for fs in fold_store:
        itr = fs["itr"]
        ite = fs["ite"]
        y_in = yres[itr]
        z_pred = fs["z_pred_all"][:, j_rank]
        rank_inner[ite] = normal_to_raw(z_pred, y_in)
        p = expit(fs["logit_all"][:, j_logit])
        logit_inner[ite] = quantile_map(y_in, p)
        mtl_inner[ite] = fs["pred_yres_all"][:, j_mtl]
    rank_inner += cov_tr_part
    logit_inner += cov_tr_part
    mtl_inner += cov_tr_part

    # ---- Outer fits at the selected alphas ----
    I = np.eye(n_tr)

    # Raw outer prediction (mirror exp20 exactly: no target centring).
    coef = np.linalg.solve(G + alpha_raw * I, yres)
    raw_te = K @ coef + cov_te_part

    # Rank outer fit.
    z_outer = rank_normal_scores(yres)
    zm = float(z_outer.mean())
    coef = np.linalg.solve(G + alpha_rank * I, z_outer - zm)
    z_te = K @ coef + zm
    rank_te = normal_to_raw(z_te, yres) + cov_te_part

    # Logistic outer fit using one outer eigendecomposition.
    lam_o, V_o = np.linalg.eigh(G)
    lam_o = np.maximum(lam_o, 0.0)
    Z_o = V_o * np.sqrt(lam_o)[None, :]
    t_outer = median_split_labels(yres)
    w_o, _ = fit_logistic_eigen(Z_o, t_outer, alpha_logit)
    C_o = K @ V_o
    f_te = logistic_predict(C_o, w_o, lam_o)
    logit_te = quantile_map(yres, expit(f_te)) + cov_te_part

    # Multi-task outer fit on outer-training standardised targets.
    R_out = np.column_stack([yres, aux_tr])
    mu_o = R_out.mean(axis=0)
    sd_o = R_out.std(axis=0)
    sd_o = np.where(sd_o < 1e-8, 1.0, sd_o)
    Zt_o = (R_out - mu_o) / sd_o
    y_bar_o = Zt_o.mean(axis=1)
    y_diff_o = Zt_o[:, 0] - y_bar_o
    ybm = float(y_bar_o.mean())
    ydm = float(y_diff_o.mean())
    cb = np.linalg.solve(G + alpha_mtl * I, y_bar_o - ybm)
    pred_bar_te = K @ cb + ybm
    cd = np.linalg.solve(G + MTL_COUPLING_RATIO * alpha_mtl * I, y_diff_o - ydm)
    pred_diff_te = K @ cd + ydm
    pred_z_te = pred_bar_te + pred_diff_te
    mtl_te = pred_z_te * float(sd_o[0]) + float(mu_o[0]) + cov_te_part

    return {
        "raw_in": raw_inner, "raw_te": raw_te, "alpha_raw": alpha_raw,
        "rank_in": rank_inner, "rank_te": rank_te, "alpha_rank": alpha_rank,
        "logit_in": logit_inner, "logit_te": logit_te, "alpha_logit": alpha_logit,
        "mtl_in": mtl_inner, "mtl_te": mtl_te, "alpha_mtl": alpha_mtl,
        "inner_rank_mse_min": float(np.min(inner_rank_mse) / n_tr),
        "inner_logit_logloss_min": float(np.min(inner_logit_ll) / n_tr),
        "inner_mtl_mse_min": float(np.min(inner_mtl_mse) / n_tr),
    }


def weight_dict(inputs, weights, intercept):
    return {
        "inputs": list(inputs),
        "weights": [float(x) for x in weights],
        "weights_by_input": {name: float(w) for name, w in zip(inputs, weights)},
        "intercept": float(intercept),
        "sum_weights": float(np.sum(weights)),
    }
