"""Experiment 23 runner: larger-n HCP Young Adult seven-input stack.

Runs the exact exp17/exp20 nested fresh-seed protocol on:
  full979     - all 979 HCP Young Adults with IQ, cleaned rest, WM and relational
  resampled960- one pre-specified random 960-of-979 subset (seed 20270123)
  n700, n480  - nested prefixes (sorted subject IDs) of the original 960
                all-7-task-complete subset (the n=960 curve point is the
                published exp20 0.6802 result on exactly those 960 subjects).

Base scores:
  - five Schaefer task scales (100/200/400/600/1000 parcels); missing task
    feature cells are filled per feature by medians of observed outer-training
    rows only, before residualisation/standardisation;
  - 86-contrast Schaefer-1000 ridge score; missing task contrast cells handled
    the same way inside each outer-training fold;
  - exact-S3 Schaefer-200 rest score.
Stack: five scale scores + exact-S3 rest + 86-contrast score, NNLS with free
intercept learned on inner-OOF base scores inside each outer-training fold.

All per-rep parts and OOF arrays stay in ~/hcp_cache/exp23_largen/<config>/.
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
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task", "exp23_largen",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))
sys.path.insert(0, str(_HERE))

from exp13_contrasts_common import (  # noqa: E402
    fit_gram_single, fit_nnls_stack, metrics_from_oof, prepare_outer,
    prep_flat,
)
from exp23_largen_common import (  # noqa: E402
    CACHE, FRESH17_SEEDS, MODEL_KEYS, N_CONTRASTS, N_FOLDS, N_PARCELS, REPS,
    RESAMPLED_960_SEED, REST_SCORE_KEY, FULL86_SCORE_KEY, SCALE_SCORE_KEYS,
    SCALES, STACK7_KEY, STACK_INPUTS, build_splits, coverage_patterns,
    load_cohort_979, load_features_979, make_subset, original_960_in_979,
    prep_flat_missing, resampled_960_indices, save_json,
)

_G = {}


def _config_indices(cohort, config):
    if config == "full979":
        return np.arange(cohort["n"], dtype=int)
    if config == "resampled960":
        return resampled_960_indices(cohort, seed=RESAMPLED_960_SEED)
    if config in ("n480", "n700", "n960"):
        idx960, _ = original_960_in_979(cohort)
        n = int(config[1:])
        if n == 960:
            return idx960
        if n > len(idx960):
            raise RuntimeError("bad learning-curve n")
        return idx960[:n]
    raise KeyError(config)


def _weights_dict(inputs, weights, intercept):
    return {
        "inputs": list(inputs),
        "weights": [float(x) for x in weights],
        "weights_by_input": {name: float(w) for name, w in zip(inputs, weights)},
        "intercept": float(intercept),
        "sum_weights": float(np.sum(weights)),
    }


def _prep(X, tr, te, pinv, Dtr32, Dte32, has_missing):
    if has_missing:
        return prep_flat_missing(X, tr, te, pinv, Dtr32, Dte32)
    return prep_flat(X, tr, te, pinv, Dtr32, Dte32)


def _ridge_fold(X_flat, tr, te, pinv, Dtr32, Dte32, yres, inner, cov_tr_part, cov_te_part, has_missing):
    Xtr, Xte = _prep(X_flat, tr, te, pinv, Dtr32, Dte32, has_missing)
    G = (Xtr @ Xtr.T).astype(np.float64)
    K = (Xte @ Xtr.T).astype(np.float64)
    del Xtr, Xte
    fit = fit_gram_single(G, K, yres, inner)
    del G, K
    return (
        fit["inner_pred"] + cov_tr_part,
        fit["te_centered"] + cov_te_part,
        float(fit["best_alpha"]),
    )


def run_one_rep(job):
    rep, seed = job
    g = _G
    data = g["data"]
    cohort = g["cohort"]
    folds = g["splits"][rep]
    dry_folds = int(g.get("dry_folds", 0))
    if dry_folds:
        folds = folds[:dry_folds]
    n = cohort["n"]
    y = cohort["y"]
    subjects = cohort["subjects"]
    cov = cohort["cov"]
    rest = data["rest"]
    x86 = data["x86_flat"]
    scales = data["scales"]
    has_missing = bool(g["has_missing"])
    oof = {m: np.full(n, np.nan) for m in MODEL_KEYS}
    thresholds = np.zeros(n)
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

        scale_in = {}
        scale_te = {}
        alphas = {}
        for res in SCALES:
            cin, cte, alpha = _ridge_fold(
                scales[res], tr, te, pinv, Dtr32, Dte32, yres, inner,
                cov_tr_part, cov_te_part, has_missing,
            )
            key = SCALE_SCORE_KEYS[res]
            scale_in[res] = cin
            scale_te[res] = cte
            oof[key][te] = cte
            alphas[f"schaefer{res}"] = float(alpha)
            del cin, cte

        rest_in, rest_te, a_rest = _ridge_fold(
            rest, tr, te, pinv, Dtr32, Dte32, yres, inner,
            cov_tr_part, cov_te_part, has_missing,
        )
        oof[REST_SCORE_KEY][te] = rest_te
        alphas["rest_exact_s3_schaefer200"] = float(a_rest)

        full_in, full_te, a_full = _ridge_fold(
            x86, tr, te, pinv, Dtr32, Dte32, yres, inner,
            cov_tr_part, cov_te_part, has_missing,
        )
        oof[FULL86_SCORE_KEY][te] = full_te
        alphas["full86"] = float(a_full)

        P_in = np.column_stack([scale_in[r] for r in SCALES] + [rest_in, full_in])
        P_te = np.column_stack([scale_te[r] for r in SCALES] + [rest_te, full_te])
        pred, w, b = fit_nnls_stack(P_in, y[tr], P_te)
        oof[STACK7_KEY][te] = pred
        thresholds[te] = float(np.median(y[tr]))
        fold_infos.append({
            "fold": int(fi),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "alphas": alphas,
            "stack7": _weights_dict(STACK_INPUTS, w, b),
        })
        del scale_in, scale_te, rest_in, rest_te, full_in, full_te

    if dry_folds:
        print(f"[exp23 dry] config={g['config']} n={n} folds={dry_folds} time={time.time()-t0:.1f}s", flush=True)
        return {"rep": rep, "seed": seed, "dry": True, "runtime_s": round(time.time() - t0, 1), "folds": fold_infos}

    metrics = {}
    for m in MODEL_KEYS:
        if np.isnan(oof[m]).any():
            raise RuntimeError(f"NaN OOF for {m}")
        mm = metrics_from_oof(oof[m], y, thresholds)
        mm["rep"] = int(rep)
        metrics[m] = mm

    out_dir = g["out_dir"]
    oof_dir = os.path.join(out_dir, "oof")
    os.makedirs(oof_dir, exist_ok=True)
    oof_path = os.path.join(oof_dir, f"rep{rep:02d}.npz")
    tmp_oof = oof_path + ".tmp.npz"
    np.savez_compressed(
        tmp_oof,
        y=y.astype(np.float32),
        thresholds=thresholds.astype(np.float32),
        **{m: oof[m].astype(np.float32) for m in MODEL_KEYS},
    )
    os.replace(tmp_oof, oof_path)

    print(
        f"[exp23] {g['config']} rep {rep+1:02d}/{REPS} n={n} seed={seed} "
        f"scale1000={metrics[SCALE_SCORE_KEYS[1000]]['r']:.4f} "
        f"full86={metrics[FULL86_SCORE_KEY]['r']:.4f} "
        f"rest={metrics[REST_SCORE_KEY]['r']:.4f} "
        f"stack7={metrics[STACK7_KEY]['r']:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "rep": int(rep), "seed": int(seed), "config": g["config"], "n": int(n),
        "runtime_s": round(time.time() - t0, 1),
        "metrics": metrics, "folds": fold_infos,
    }


def setup_config(config, dry_folds=0):
    cohort979 = load_cohort_979()
    idx = _config_indices(cohort979, config)
    sub = make_subset(cohort979, idx, config)
    feats = load_features_979()
    if len(idx) == cohort979["n"] and config == "full979":
        scales = feats["scales"]
        x86_flat = feats["x86_flat"]
        rest = feats["rest"]
    else:
        scales = {r: np.asarray(feats["scales"][r][idx], dtype=np.float32) for r in SCALES}
        x86_flat = np.ascontiguousarray(feats["x86_flat"][idx], dtype=np.float32)
        rest = np.asarray(feats["rest"][idx], dtype=np.float32)
    has_missing = bool(np.isnan(x86_flat).any() or any(np.isnan(scales[r]).any() for r in SCALES))
    splits = build_splits(sub["subjects"], FRESH17_SEEDS)
    out_dir = os.path.join(CACHE, config)
    os.makedirs(os.path.join(out_dir, "parts"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "oof"), exist_ok=True)
    _G.clear()
    _G.update({
        "config": config,
        "cohort": sub,
        "data": {"scales": scales, "x86_flat": x86_flat, "rest": rest},
        "splits": splits,
        "has_missing": has_missing,
        "dry_folds": int(dry_folds),
        "out_dir": out_dir,
        "indices_in_979": idx,
    })
    # Save aggregate index/coverage metadata in cache (no subject IDs).
    meta = {
        "config": config,
        "n": sub["n"],
        "n_features": {
            "scales": {str(r): int(scales[r].shape[1]) for r in SCALES},
            "rest_edges": int(rest.shape[1]),
            "full86": int(x86_flat.shape[1]),
        },
        "has_missing_task_cells": has_missing,
        "task_coverage": coverage_patterns(sub["ok"]),
        "missing_feature_cells": {
            "scale100": int(np.isnan(scales[100]).sum()),
            "scale200": int(np.isnan(scales[200]).sum()),
            "scale400": int(np.isnan(scales[400]).sum()),
            "scale600": int(np.isnan(scales[600]).sum()),
            "scale1000": int(np.isnan(scales[1000]).sum()),
            "full86": int(np.isnan(x86_flat).sum()),
            "rest": int(np.isnan(rest).sum()),
        },
    }
    save_json(os.path.join(out_dir, "config_meta.json"), meta)
    if config == "resampled960":
        np.save(os.path.join(CACHE, "resampled960_indices.npy"), idx)
    print(
        f"exp23 setup config={config} n={sub['n']} has_missing={has_missing} "
        f"feature_missing_cells={{'scale1000': {meta['missing_feature_cells']['scale1000']}, "
        f"'full86': {meta['missing_feature_cells']['full86']}}} "
        f"seeds={FRESH17_SEEDS[0]}..{FRESH17_SEEDS[-1]}",
        flush=True,
    )
    return _G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["full979", "resampled960", "n700", "n480"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run-folds", type=int, default=0)
    args = ap.parse_args()
    setup_config(args.config, dry_folds=args.dry_run_folds)
    out_dir = _G["out_dir"]
    parts_dir = os.path.join(out_dir, "parts")
    oof_dir = os.path.join(out_dir, "oof")
    if args.dry_run_folds:
        r = run_one_rep((0, FRESH17_SEEDS[0]))
        print(json.dumps(r["folds"][0]["alphas"], indent=2), flush=True)
        return
    jobs = []
    for r in range(REPS):
        part = os.path.join(parts_dir, f"rep{r:02d}.json")
        oof = os.path.join(oof_dir, f"rep{r:02d}.npz")
        if os.path.exists(part) and os.path.exists(oof) and not args.force:
            continue
        jobs.append((r, FRESH17_SEEDS[r]))
    print(f"exp23 config={args.config} jobs={len(jobs)} workers={args.workers}", flush=True)
    if not jobs:
        print("all parts and OOF files exist", flush=True)
        return
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        done = 0
        for r in pool.imap_unordered(run_one_rep, jobs):
            if r.get("dry"):
                print(json.dumps(r, indent=2), flush=True)
                continue
            part = os.path.join(parts_dir, f"rep{r['rep']:02d}.json")
            tmp = part + ".tmp"
            with open(tmp, "w") as f:
                json.dump(r, f, indent=2)
            os.replace(tmp, part)
            done += 1
            print(
                f"  saved {args.config} rep {r['rep']+1:02d} ({done}/{len(jobs)}, "
                f"elapsed {(time.time()-t0)/60:.1f}m)",
                flush=True,
            )
    print(f"DONE exp23 config={args.config} jobs={len(jobs)} elapsed {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
