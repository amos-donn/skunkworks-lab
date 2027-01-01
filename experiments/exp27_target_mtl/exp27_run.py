"""Experiment 27 runner: target transforms and multi-task learning.

For each of the 20 fresh exp20/exp17 split designs (10 family-batch-grouped
folds; inner 4-fold subject-unique tuning) and each of the seven baseline
feature blocks, recompute the Gram matrix once per outer fold and fit:
  - raw-target ridge (sanity recomputation of exp20);
  - rank-normalised-target ridge mapped back to IQ units;
  - median-split high/low kernel logistic mapped back to IQ units;
  - multi-task hierarchical kernel ridge on IQ + 7 cognitive subtests,
    read out IQ.
Each produces a seven-input NNLS stack with the same recipe as exp20.
Parts and OOF arrays stay outside git in ~/hcp_cache/exp27.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
sys.path.insert(0, str(_HERE))
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp13_contrasts_common import (  # noqa: E402
    fit_nnls_stack, metrics_from_oof, prep_flat, prepare_outer,
)
from exp27_common import (  # noqa: E402
    AUX_TARGET_NAMES, FRESH17_SEEDS, MODEL_KEYS, OOF_DIR, PARTS_DIR, REPS,
    STACK_INPUTS, blocks_for_design, fit_block_all_models, load_design, save_json,
    weight_dict,
)

BLOCK_ORDER = list(STACK_INPUTS)
_G = {}


def run_one_rep(job):
    rep, seed = job
    D = _G["D"]
    cohort = D["cohort"]
    blocks = _G["blocks"]
    aux_full = D["aux"]
    folds = D["splits"][rep]
    dry_folds = int(_G.get("dry_folds", 0))
    if dry_folds:
        folds = folds[:dry_folds]
    n = cohort["n"]
    y = cohort["y"].astype(np.float64)
    subjects = cohort["subjects"]
    cov = cohort["cov"]

    oof = {m: np.full(n, np.nan, dtype=np.float64) for m in MODEL_KEYS}
    base_oof = {}
    for variant in ["raw", "rank", "logistic", "multi_task"]:
        for b in BLOCK_ORDER:
            base_oof[(variant, b)] = np.full(n, np.nan, dtype=np.float64)
    thresholds = np.zeros(n, dtype=np.float64)
    fold_infos = []
    t0 = time.time()

    for fi, te in enumerate(folds):
        te = np.asarray(te, dtype=int)
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_tr_part = Dtr @ by
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)

        # Residualise auxiliary targets with the same outer-training covariate model.
        aux_tr = np.zeros((len(tr), len(AUX_TARGET_NAMES)), dtype=np.float64)
        aux_te = np.zeros((len(te), len(AUX_TARGET_NAMES)), dtype=np.float64)
        for j in range(len(AUX_TARGET_NAMES)):
            aj = aux_full[:, j].astype(np.float64)
            ba = np.linalg.lstsq(Dtr, aj[tr], rcond=None)[0]
            aux_tr[:, j] = aj[tr] - Dtr @ ba
            aux_te[:, j] = aj[te] - Dte @ ba
        if not (np.isfinite(aux_tr).all() and np.isfinite(aux_te).all()):
            raise RuntimeError("non-finite auxiliary residuals")

        P_in = {k: [] for k in ["raw", "rank", "logistic", "multi_task"]}
        P_te = {k: [] for k in ["raw", "rank", "logistic", "multi_task"]}
        alphas_fold = {"raw": {}, "rank": {}, "logistic": {}, "multi_task": {}}

        for bname, X in blocks:
            Xtr, Xte = prep_flat(X, tr, te, pinv, Dtr32, Dte32)
            G = (Xtr @ Xtr.T).astype(np.float64)
            K = (Xte @ Xtr.T).astype(np.float64)
            del Xtr, Xte
            G = 0.5 * (G + G.T)
            res = fit_block_all_models(
                G, K, yres, aux_tr, aux_te, inner, cov_tr_part, cov_te_part,
            )
            del G, K
            P_in["raw"].append(res["raw_in"])
            P_te["raw"].append(res["raw_te"])
            P_in["rank"].append(res["rank_in"])
            P_te["rank"].append(res["rank_te"])
            P_in["logistic"].append(res["logit_in"])
            P_te["logistic"].append(res["logit_te"])
            P_in["multi_task"].append(res["mtl_in"])
            P_te["multi_task"].append(res["mtl_te"])
            alphas_fold["raw"][bname] = res["alpha_raw"]
            alphas_fold["rank"][bname] = res["alpha_rank"]
            alphas_fold["logistic"][bname] = res["alpha_logit"]
            alphas_fold["multi_task"][bname] = res["alpha_mtl"]
            base_oof[("raw", bname)][te] = res["raw_te"]
            base_oof[("rank", bname)][te] = res["rank_te"]
            base_oof[("logistic", bname)][te] = res["logit_te"]
            base_oof[("multi_task", bname)][te] = res["mtl_te"]

        ytr = y[tr]
        stack_weights = {}
        for variant, mkey in [
            ("raw", "raw_recomputed_stack7"),
            ("rank", "stack_rank_normal"),
            ("logistic", "stack_high_low_logistic"),
            ("multi_task", "stack_multi_task"),
        ]:
            Stack_in = np.column_stack(P_in[variant])
            Stack_te = np.column_stack(P_te[variant])
            pred_te, w, b0 = fit_nnls_stack(Stack_in, ytr, Stack_te)
            oof[mkey][te] = pred_te
            stack_weights[mkey] = weight_dict(STACK_INPUTS, w, b0)

        thresholds[te] = float(np.median(ytr))
        fold_infos.append({
            "fold": int(fi),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "alphas": alphas_fold,
            "stack_weights": stack_weights,
        })
        del P_in, P_te, aux_tr, aux_te

    if dry_folds:
        print(
            f"[exp27 dry] rep={rep} fold_time={(time.time()-t0)/max(dry_folds,1):.1f}s "
            f"first_fold_alphas=" + json.dumps(fold_infos[0]["alphas"]),
            flush=True,
        )
        return {
            "rep": int(rep), "seed": int(seed), "dry": True,
            "runtime_s": round(time.time() - t0, 1), "folds": fold_infos,
        }

    metrics = {}
    for m in MODEL_KEYS:
        if not np.isfinite(oof[m]).all():
            raise RuntimeError(f"NaN OOF for {m}")
        mm = metrics_from_oof(oof[m], y, thresholds)
        mm["rep"] = int(rep)
        metrics[m] = mm

    base_metrics = {}
    for (variant, bname), arr in base_oof.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"NaN base OOF for {variant}/{bname}")
        mm = metrics_from_oof(arr, y, thresholds)
        mm["rep"] = int(rep)
        base_metrics[f"{variant}:{bname}"] = mm

    oof_path = os.path.join(OOF_DIR, f"rep{rep:02d}.npz")
    tmp = oof_path + ".tmp.npz"
    np.savez(
        tmp,
        y=y.astype(np.float32),
        thresholds=thresholds.astype(np.float32),
        **{m: oof[m].astype(np.float32) for m in MODEL_KEYS},
    )
    os.replace(tmp, oof_path)

    print(
        f"[exp27] rep {rep+1:02d}/{REPS} seed={seed} "
        f"raw={metrics['raw_recomputed_stack7']['r']:.4f} "
        f"rank={metrics['stack_rank_normal']['r']:.4f} "
        f"hilow={metrics['stack_high_low_logistic']['r']:.4f} "
        f"mtl={metrics['stack_multi_task']['r']:.4f} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "rep": int(rep), "seed": int(seed),
        "runtime_s": round(time.time() - t0, 1),
        "metrics": metrics, "base_metrics": base_metrics, "folds": fold_infos,
    }


def setup(dry_folds=0):
    D = load_design()
    blocks = blocks_for_design(D)
    if [b[0] for b in blocks] != BLOCK_ORDER:
        raise RuntimeError("block order mismatch")
    _G.clear()
    _G.update({"D": D, "blocks": blocks, "dry_folds": int(dry_folds)})
    print(
        f"exp27 setup n={D['cohort']['n']} blocks={len(blocks)} "
        f"aux={len(AUX_TARGET_NAMES)} seeds={FRESH17_SEEDS[0]}..{FRESH17_SEEDS[-1]} "
        f"alphas={len(__import__('exp11_common').ALPHAS)}",
        flush=True,
    )
    return _G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run-folds", type=int, default=0)
    ap.add_argument("--reps", type=int, default=0, help="only first N reps (testing)")
    args = ap.parse_args()
    setup(dry_folds=args.dry_run_folds)
    if args.dry_run_folds:
        run_one_rep((0, FRESH17_SEEDS[0]))
        return
    jobs = []
    limit = args.reps if args.reps > 0 else REPS
    for r in range(limit):
        part = os.path.join(PARTS_DIR, f"rep{r:02d}.json")
        oof = os.path.join(OOF_DIR, f"rep{r:02d}.npz")
        if os.path.exists(part) and os.path.exists(oof) and not args.force:
            continue
        jobs.append((r, FRESH17_SEEDS[r]))
    print(f"exp27 jobs={len(jobs)} workers={args.workers}", flush=True)
    if not jobs:
        print("all parts and OOF files exist", flush=True)
        return
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        done = 0
        for r in pool.imap_unordered(run_one_rep, jobs):
            if r.get("dry"):
                continue
            part = os.path.join(PARTS_DIR, f"rep{r['rep']:02d}.json")
            save_json(part, r)
            done += 1
            print(
                f"  saved exp27 rep {r['rep']+1:02d} ({done}/{len(jobs)}, "
                f"elapsed {(time.time()-t0)/60:.1f}m)",
                flush=True,
            )
    print(f"DONE exp27 jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
