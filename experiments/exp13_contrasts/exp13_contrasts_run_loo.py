"""Experiment 13 leave-one-contrast-out (LOO) screening on the full 86-contrast set.

For each of the 86 contrasts, remove its 998 features and refit the exact ridge
model (same folds, covariates, preprocessing and inner alpha tuning) on the
remaining 85 contrasts. Paired against the full all-contrast model on the same
20 split designs. A contrast "carries signal" when removing it lowers median r
(delta_removed_minus_full < 0); contrasts with delta >= 0 "add nothing".
The point-estimate rule is the pre-registered selection rule; paired 95%
intervals are also reported for each contrast.

Writes aggregate-only results to experiments/results/exp13_contrasts_loo.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from exp13_contrasts_common import (  # noqa: E402
    ALL_CONTRASTS, ALPHAS, EXP13_CACHE, INNER, N_CONTRASTS, N_FEATURES, N_PARCELS, RES, SEED,
    TASKS, alpha_counts, fit_gram_single, gram_sum_blocks, load_exp13_cohort, load_family_batches,
    load_feature_matrix, make_family_folds, metrics_from_oof, paired_compare, prep_flat,
    prepare_outer, summarize_model,
)

_G = {}


def load_loo_data():
    cohort = load_exp13_cohort()
    X = np.load(os.path.join(EXP13_CACHE, "X_all_schaefer1000.npy"), mmap_mode=None)
    if X.shape != (cohort["n"], N_CONTRASTS, N_PARCELS):
        raise RuntimeError(f"bad X shape {X.shape}")
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite exp13 features")
    return {"cohort": cohort, "X": X.reshape(cohort["n"], N_FEATURES), "n": cohort["n"]}


def run_one_rep_loo(rep: int):
    data = _G["data"]
    folds = _G["splits"][rep]
    n = data["n"]
    y = data["cohort"]["y"]
    subjects = data["cohort"]["subjects"]
    cov = data["cohort"]["cov"]
    Xflat = data["X"]
    oof = np.full((N_CONTRASTS, n), np.nan, dtype=np.float64)
    alpha_folds = [[] for _ in range(N_CONTRASTS)]
    thresholds = np.zeros(n)
    t0 = time.time()
    for fi, te in enumerate(folds):
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)
        Xtr, Xte = prep_flat(Xflat, tr, te, pinv, Dtr32, Dte32)
        # Compute the full Gram once, then subtract each contrast block's Gram
        # on the fly; keeps memory low enough for 4 parallel workers.
        Gtot, Ktot = gram_sum_blocks(Xtr, Xte, list(range(N_CONTRASTS)))
        Xtr3 = Xtr.reshape(len(Xtr), N_CONTRASTS, N_PARCELS)
        Xte3 = Xte.reshape(len(Xte), N_CONTRASTS, N_PARCELS)
        for ci in range(N_CONTRASTS):
            a = Xtr3[:, ci, :]
            b = Xte3[:, ci, :]
            G = Gtot - (a @ a.T).astype(np.float64)
            K = Ktot - (b @ a.T).astype(np.float64)
            fit = fit_gram_single(G, K, yres, inner)
            oof[ci, te] = fit["te_centered"] + cov_te_part
            alpha_folds[ci].append(fit["best_alpha"])
        del Xtr, Xte, Xtr3, Xte3
        thresholds[te] = float(np.median(y[tr]))
        print(f"[loo] rep {rep+1:02d} fold {fi+1}/10 done ({time.time()-t0:.1f}s)", flush=True)
    metrics = []
    for ci in range(N_CONTRASTS):
        if np.isnan(oof[ci]).any():
            raise RuntimeError(f"NaN OOF for LOO contrast {ci}")
        mm = metrics_from_oof(oof[ci], y, thresholds)
        mm["rep"] = rep
        metrics.append(mm)
    print(
        f"[loo] rep {rep+1:02d}/{len(_G['splits'])} done in {time.time()-t0:.1f}s",
        flush=True,
    )
    return {"rep": rep, "metrics": metrics, "alpha_folds": alpha_folds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run-one-rep", action="store_true")
    args = ap.parse_args()
    data = load_loo_data()
    batch_map = load_family_batches()
    splits = [make_family_folds(data["cohort"]["subjects"], batch_map, SEED + 1000 * r, 10) for r in range(args.reps)]
    _G["data"] = data
    _G["splits"] = splits
    print(f"loo n={data['n']} p={N_FEATURES} contrasts={N_CONTRASTS} reps={args.reps} workers={args.workers}", flush=True)
    t0 = time.time()
    if args.dry_run_one_rep:
        results = [run_one_rep_loo(0)]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = []
            for r in pool.imap_unordered(run_one_rep_loo, list(range(args.reps))):
                results.append(r)
                print(f"  collected loo rep {r['rep']+1}/{args.reps} ({time.time()-t0:.1f}s elapsed)", flush=True)
    results.sort(key=lambda x: x["rep"])
    n_reps = len(results)

    core_path = os.path.join(str(RES), "exp13_contrasts_core.json")
    full_reps = None
    if os.path.exists(core_path):
        core = json.loads(open(core_path).read())
        full_reps = {int(r["rep"]): r for r in core["models"]["full_all_contrasts"]["replicates"]}

    contrasts_out = []
    for c in ALL_CONTRASTS:
        ci = c["index"]
        reps_m = [r["metrics"][ci] for r in results]
        entry = {
            "index": ci,
            "task": c["task"],
            "cope": c["cope"],
            "name": c["name"],
            "label": c["label"],
            "summary": summarize_model(reps_m, data["n"], (N_CONTRASTS - 1) * N_PARCELS, n_reps, time.time() - t0),
            "alpha_summary": alpha_counts([v for r in results for v in r["alpha_folds"][ci]]),
            "replicates": reps_m,
        }
        if full_reps is not None:
            common = sorted(set(full_reps) & {int(r["rep"]) for r in reps_m})
            dr = np.array([next(m["r"] for m in reps_m if int(m["rep"]) == rep) - full_reps[rep]["r"] for rep in common], dtype=float)
            dr2 = np.array([next(m["r2"] for m in reps_m if int(m["rep"]) == rep) - full_reps[rep]["r2"] for rep in common], dtype=float)
            dmae = np.array([next(m["mae"] for m in reps_m if int(m["rep"]) == rep) - full_reps[rep]["mae"] for rep in common], dtype=float)
            med_dr = float(np.median(dr))
            entry["without_vs_full"] = {
                "label": "removed_contrast_minus_full",
                "n_paired_reps": len(common),
                "median_r_without": round(float(np.median([next(m["r"] for m in reps_m if int(m["rep"]) == rep) for rep in common])), 4),
                "median_r_full": round(float(np.median([full_reps[rep]["r"] for rep in common])), 4),
                "median_delta_r_removed_minus_full": round(med_dr, 4),
                "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
                "n_reps_removed_better_r": int(np.sum(dr > 0)),
                "median_delta_r2_removed_minus_full": round(float(np.median(dr2)), 4),
                "median_delta_mae_removed_minus_full": round(float(np.median(dmae)), 3),
                "interval_excludes_zero": bool(np.percentile(dr, 97.5) < 0 or np.percentile(dr, 2.5) > 0),
                "carries_signal_by_point_rule": bool(med_dr < 0),
                "carries_signal_by_interval": bool(np.percentile(dr, 97.5) < 0),
            }
        contrasts_out.append(entry)

    carrying = [c for c in contrasts_out if c.get("without_vs_full", {}).get("carries_signal_by_point_rule")]
    dropped = [c for c in contrasts_out if c.get("without_vs_full") and not c["without_vs_full"]["carries_signal_by_point_rule"]]
    out = {
        "meta": {
            "experiment": "Experiment 13 - leave-one-contrast-out on the full 86-contrast set",
            "n": data["n"], "n_reps": n_reps,
            "n_contrasts_full": N_CONTRASTS,
            "n_features_full": N_FEATURES,
            "n_features_removed": (N_CONTRASTS - 1) * N_PARCELS,
            "selection_rule": "For each contrast, remove its 998 parcel features and refit ridge on the remaining 85 contrasts with identical folds/covariates/preprocessing/inner alpha tuning. Contrast carries signal if median paired delta r (removed minus full) < 0; adds nothing if delta >= 0. Intervals are paired 95% percentile intervals over 20 split designs; interval_excludes_zero and carries_signal_by_interval are reported as sensitivity checks.",
            "caveat": "LOO selection uses the same 20 split designs and data as the full model; the lean model refit on the selected contrasts is therefore a post-selection estimate, not an independent validation.",
            "seed": SEED,
            "runtime_s": round(time.time() - t0, 1),
            "note": "Aggregate-only JSON: split-level metrics, paired split-design deltas, alpha summaries; no subject rows or subject IDs.",
        },
        "carrying_signal": [
            {"index": c["index"], "task": c["task"], "cope": c["cope"], "name": c["name"], "label": c["label"]}
            for c in carrying
        ],
        "dropped_adds_nothing": [
            {"index": c["index"], "task": c["task"], "cope": c["cope"], "name": c["name"], "label": c["label"]}
            for c in dropped
        ],
        "contrasts": contrasts_out,
    }
    out_path = str(RES / "exp13_contrasts_loo.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    print(f"wrote {out_path} in {out['meta']['runtime_s']}s", flush=True)
    print(f"carrying={len(carrying)} dropped={len(dropped)}", flush=True)
    for c in sorted(contrasts_out, key=lambda x: x.get("without_vs_full", {}).get("median_delta_r_removed_minus_full", 999)):
        w = c.get("without_vs_full")
        if w:
            print(f"  {c['label']}: r_without={c['summary']['r']['median']:.4f} d={w['median_delta_r_removed_minus_full']:+.4f} [{w['delta_r_ci95'][0]:+.4f},{w['delta_r_ci95'][1]:+.4f}] carry={w['carries_signal_by_point_rule']}", flush=True)


if __name__ == "__main__":
    main()
