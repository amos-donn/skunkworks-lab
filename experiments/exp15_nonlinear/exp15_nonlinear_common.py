"""Shared definitions for Experiment 15: nonlinear models on the exp14 base scores.

All new files use the ``exp15_nonlinear_*`` prefix.

Rows: the same 960 HCP Young Adult subjects as Experiments 11-14.
Feature set A (base): the exp14 stack inputs concatenated into two columns:
  (1) the nested-lean task ridge score (exp14 selected contrasts per outer fold),
  (2) the rest-block ridge score (Glasser-360 rest block, 64,620 edges).
Feature set B: the 86-contrast full ridge score alone.

All base scores use inner-OOF values on outer-training rows and outer-fold
predictions on outer-test rows, matching the exp14 stacking protocol. Nonlinear
hyperparameters and early stopping use inner folds of the outer-training rows
only. No outer-test data enters tuning, scaling or early stopping.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh as scipy_eigh
from sklearn.ensemble import HistGradientBoostingRegressor
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp14_nested", "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp14_nested_common import (  # noqa: E402
    ALPHAS, EXP14_CACHE, N_CONTRASTS, N_FEATURES, N_PARCELS, OLD_SEED_BASE, REPS,
    REST_EDGES, SEED, fit_gram_single, fit_nnls_stack, gram_sum_blocks,
    load_exp13_cohort, load_family_batches, load_nested_data, make_family_folds,
    make_seed_splits, metrics_from_oof, paired_compare, pearson, prep_flat,
    prepare_outer, summarize_model,
)

EXP15_CACHE = os.path.expanduser("~/hcp_cache/exp15_nonlinear")
os.makedirs(EXP15_CACHE, exist_ok=True)
PARTS_DIR = os.path.join(EXP15_CACHE, "parts")
os.makedirs(PARTS_DIR, exist_ok=True)

KERNEL_GAMMAS = np.array([8.0, 2.0, 0.5, 0.125, 0.03125, 0.0078125], dtype=float)
KERNEL_SIGMAS = np.sqrt(1.0 / (2.0 * KERNEL_GAMMAS))
ALPHA_GRID = np.array(ALPHAS, dtype=float)
GBM_MAX_ITER = 300
GBM_LEARNING_RATE = 0.05
GBM_MAX_DEPTH = 3
GBM_MIN_SAMPLES_LEAF = 10
GBM_PATIENCE = 25
MLP_MAX_EPOCHS = 250
MLP_PATIENCE = 20
MLP_LR = 0.01
MLP_WEIGHT_DECAY = 1e-4
MLP_HIDDEN = (16, 8)

NONLINEAR_MODEL_NAMES = [
    "kernel_ridge_rbf_task_rest",
    "gradient_boosting_task_rest",
    "mlp_task_rest",
    "kernel_ridge_rbf_full86",
    "gradient_boosting_full86",
    "mlp_full86",
]
REFERENCE_MODEL_NAMES = [
    "exp14_stack_reconstructed",
    "nested_lean_score_linear",
    "full86_ridge_score_linear",
]
TARGET_MODEL = "nnls_nested_lean_plus_rest"


def load_exp14_original_parts():
    parts = []
    for r in range(REPS):
        p = os.path.join(EXP14_CACHE, "parts", f"original_rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp14 part {p}")
        parts.append(json.loads(Path(p).read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def load_exp15_design():
    data = load_nested_data()
    batch_map = load_family_batches()
    splits = make_seed_splits(data["cohort"]["subjects"], batch_map)["old_splits"]
    parts14 = load_exp14_original_parts()
    return data, splits, parts14


def _standardize(Xa, Xb=None):
    Xa = np.asarray(Xa, dtype=float)
    mu = Xa.mean(0, keepdims=True)
    sd = Xa.std(0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Za = (Xa - mu) / sd
    if Xb is None:
        return Za
    return Za, (np.asarray(Xb, dtype=float) - mu) / sd


def _sqdist(A, B):
    aa = np.sum(A * A, axis=1)[:, None]
    bb = np.sum(B * B, axis=1)[None, :]
    D2 = aa + bb - 2.0 * (A @ B.T)
    return np.maximum(D2, 0.0)


def fit_kernel_rbf_single(X_in, y_in, inner, X_te):
    """Nested RBF kernel ridge with inner tuning of (gamma, alpha)."""
    X_in = np.asarray(X_in, dtype=float)
    X_te = np.asarray(X_te, dtype=float)
    n_in = len(y_in)
    ng = len(KERNEL_GAMMAS)
    na = len(ALPHA_GRID)
    mse_sum = np.zeros((ng, na), dtype=float)
    for itr, ite in inner:
        Xa, Xb = _standardize(X_in[itr], X_in[ite])
        ya = y_in[itr]
        yb = y_in[ite]
        ybar = float(ya.mean())
        yc = ya - ybar
        Daa = _sqdist(Xa, Xa)
        Dba = _sqdist(Xb, Xa)
        for gi, gamma in enumerate(KERNEL_GAMMAS):
            Kaa = np.exp(-gamma * Daa)
            Kaa = 0.5 * (Kaa + Kaa.T)
            Kba = np.exp(-gamma * Dba)
            lam, V = scipy_eigh(Kaa, driver="evd", check_finite=False, overwrite_a=True)
            lam = np.maximum(lam, 0.0)
            proj = V.T @ yc
            C = Kba @ V
            preds = C @ (proj[:, None] / (lam[:, None] + ALPHA_GRID[None, :])) + ybar
            mse_sum[gi] += np.mean((preds - yb[:, None]) ** 2, axis=0)
    best_flat = int(np.argmin(mse_sum))
    gi, ai = divmod(best_flat, na)
    gamma = float(KERNEL_GAMMAS[gi])
    alpha = float(ALPHA_GRID[ai])
    Za, Zte = _standardize(X_in, X_te)
    Ktr = np.exp(-gamma * _sqdist(Za, Za))
    Ktr = 0.5 * (Ktr + Ktr.T)
    Kte = np.exp(-gamma * _sqdist(Zte, Za))
    lam, V = scipy_eigh(Ktr, driver="evd", check_finite=False, overwrite_a=True)
    lam = np.maximum(lam, 0.0)
    ybar = float(np.mean(y_in))
    yc = y_in - ybar
    coef = V @ ((V.T @ yc) / (lam + alpha))
    pred = Kte @ coef + ybar
    return pred, {
        "gamma": gamma,
        "sigma": float(np.sqrt(1.0 / (2.0 * gamma))),
        "alpha": alpha,
        "inner_mse": float(mse_sum[gi, ai] / len(inner)),
    }


def fit_gbm_single(X_in, y_in, inner, X_te):
    """Histogram gradient boosting with inner-fold early stopping (patience)."""
    X_in = np.asarray(X_in, dtype=float)
    X_te = np.asarray(X_te, dtype=float)
    inner_best = []
    for itr, ite in inner:
        model = HistGradientBoostingRegressor(
            max_iter=GBM_MAX_ITER,
            learning_rate=GBM_LEARNING_RATE,
            max_depth=GBM_MAX_DEPTH,
            min_samples_leaf=GBM_MIN_SAMPLES_LEAF,
            early_stopping=False,
            random_state=0,
        )
        model.fit(X_in[itr], y_in[itr])
        best_mse = np.inf
        best_iter = 1
        no_imp = 0
        y_val = y_in[ite]
        for k, pred in enumerate(model.staged_predict(X_in[ite]), start=1):
            mse = float(np.mean((pred - y_val) ** 2))
            if mse < best_mse - 1e-9:
                best_mse = mse
                best_iter = k
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= GBM_PATIENCE:
                    break
        inner_best.append(int(best_iter))
    n_est = int(np.clip(round(float(np.median(inner_best))), 10, GBM_MAX_ITER))
    final = HistGradientBoostingRegressor(
        max_iter=n_est,
        learning_rate=GBM_LEARNING_RATE,
        max_depth=GBM_MAX_DEPTH,
        min_samples_leaf=GBM_MIN_SAMPLES_LEAF,
        early_stopping=False,
        random_state=0,
    )
    final.fit(X_in, y_in)
    pred = final.predict(X_te)
    return pred, {
        "n_estimators": n_est,
        "inner_best_iters": inner_best,
        "learning_rate": GBM_LEARNING_RATE,
        "max_depth": GBM_MAX_DEPTH,
        "min_samples_leaf": GBM_MIN_SAMPLES_LEAF,
    }


def _mlp_model(d, seed):
    torch.manual_seed(int(seed))
    return torch.nn.Sequential(
        torch.nn.Linear(d, MLP_HIDDEN[0]),
        torch.nn.ReLU(),
        torch.nn.Linear(MLP_HIDDEN[0], MLP_HIDDEN[1]),
        torch.nn.ReLU(),
        torch.nn.Linear(MLP_HIDDEN[1], 1),
    )


def _mlp_train_one(Xa, ya, Xb=None, yb=None, seed=0, epochs=None, patience=MLP_PATIENCE):
    Xt = torch.tensor(Xa, dtype=torch.float32)
    yt = torch.tensor(ya, dtype=torch.float32)
    Xv = None if Xb is None else torch.tensor(Xb, dtype=torch.float32)
    yv = None if yb is None else torch.tensor(yb, dtype=torch.float32)
    model = _mlp_model(Xa.shape[1], seed)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    if epochs is not None:
        for _ in range(int(epochs)):
            model.train()
            opt.zero_grad()
            loss = torch.mean((model(Xt).squeeze(-1) - yt) ** 2)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(Xb, dtype=torch.float32)).squeeze(-1).numpy()
        return pred, int(epochs), None
    best_mse = np.inf
    best_epoch = 1
    best_state = None
    no_imp = 0
    for ep in range(1, MLP_MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(Xt).squeeze(-1) - yt) ** 2)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xv).squeeze(-1)
            mse = float(torch.mean((pv - yv) ** 2))
        if mse < best_mse - 1e-6:
            best_mse = mse
            best_epoch = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xv).squeeze(-1).numpy()
    return pred, int(best_epoch), float(best_mse)


def fit_mlp_single(X_in, y_in, inner, X_te):
    """Small MLP (two hidden layers) with inner-fold early stopping."""
    X_in = np.asarray(X_in, dtype=float)
    X_te = np.asarray(X_te, dtype=float)
    inner_best_epochs = []
    inner_best_mse = []
    for k, (itr, ite) in enumerate(inner):
        Xa, Xb = _standardize(X_in[itr], X_in[ite])
        mu = float(np.mean(y_in[itr]))
        sd = float(np.std(y_in[itr]))
        sd = 1.0 if sd < 1e-8 else sd
        ya = (y_in[itr] - mu) / sd
        yb = (y_in[ite] - mu) / sd
        _, best_ep, best_mse = _mlp_train_one(Xa, ya, Xb, yb, seed=100 + k)
        inner_best_epochs.append(int(best_ep))
        inner_best_mse.append(float(best_mse))
    n_epochs = int(np.clip(round(float(np.median(inner_best_epochs))), 5, MLP_MAX_EPOCHS))
    Za, Zte = _standardize(X_in, X_te)
    mu = float(np.mean(y_in))
    sd = float(np.std(y_in))
    sd = 1.0 if sd < 1e-8 else sd
    ya = (y_in - mu) / sd
    pred_s, _, _ = _mlp_train_one(Za, ya, Zte, None, seed=999, epochs=n_epochs)
    pred = pred_s * sd + mu
    return pred, {
        "epochs": n_epochs,
        "inner_best_epochs": inner_best_epochs,
        "inner_best_mse": inner_best_mse,
        "hidden_layers": list(MLP_HIDDEN),
        "learning_rate": MLP_LR,
        "weight_decay": MLP_WEIGHT_DECAY,
    }
