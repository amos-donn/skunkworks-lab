"""Experiment 13 lean form (a): ridge on contrasts retained by leave-one-contrast-out.

Reads the LOO table, keeps contrasts whose removal lowered median r
(carries_signal_by_point_rule), drops contrasts that add nothing, and refits
ridge on the selected contrast subset with the same 20 family-batch-grouped
fold designs, covariates and inner alpha tuning as the full model.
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
    ALL_CONTRASTS, EXP13_CACHE, N_CONTRASTS, N_PARCELS, RES, SEED, alpha_counts,
    load_exp13_cohort, load_family_batches, make_family_folds, metrics_from_oof,
    paired_compare, prep_flat, prepare_outer, summarize_model,
)
from exp13_contrasts_common import fit_gram_single  # noqa: E402

_G = {}


def load_lean_data(selected_indices):
    cohort = load_exp13_cohort()
    X = np.load(os.path.join(EXP13_CACHE, "X_all_schaefer1000.npy"), mmap_mode=None)
    if X.shape != (cohort["n"], N_CONTRASTS, N_PARCELS):
        raise RuntimeError(f"bad X shape {X.shape}")
    Xsel = np.array(X[:, selected_indices, :], dtype=np.float32, copy=True)
    if not np.isfinite(Xsel).all():
        raise RuntimeError("non-finite exp13 lean features")
    return {
        "cohort": cohort, "X": Xsel.reshape(cohort["n"], -1),
        "n_sel": len(selected_indices), "p": len(selected_indices) * N_PARCELS,
        "n": cohort["n"],
    }


def run_one_rep_lean(rep: int):
    data = _G["data"]
    folds = _G["splits"][rep]
    n = data["n"]
    y = data["cohort"]["y"]
    subjects = data["cohort"]["subjects"]
    cov = data["cohort"]["cov"]
    Xflat = data["X"]
    oof = np.full(n, np.nan)
    alpha_folds = []
    thresholds = np.zeros(n)
    t0 = time.time()
    for te in folds:
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)
        Xtr, Xte = prep_flat(Xflat, tr, te, pinv, Dtr32, Dte32)
        G = (Xtr @ Xtr.T).astype(np.float64)
        K = (Xte @ Xtr.T).astype(np.float64)
        del Xtr, Xte
        fit = fit_gram_single(G, K, yres, inner)
        oof[te] = fit["te_centered"] + cov_te_part
        alpha_folds.append(fit["best_alpha"])
        thresholds[te] = float(np.median(y[tr]))
    if np.isnan(oof).any():
        raise RuntimeError("NaN OOF for lean model")
    mm = metrics_from_oof(oof, y, thresholds)
    mm["rep"] = rep
    print(f"[lean] rep {rep+1:02d}/{len(_G['splits'])} r={mm['r']:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return {"rep": rep, "metrics": mm, "alpha_folds": alpha_folds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--loo", default=str(RES / "exp13_contrasts_loo.json"))
    ap.add_argument("--core", default=str(RES / "exp13_contrasts_core.json"))
    args = ap.parse_args()
    loo = json.loads(open(args.loo).read())
    selected = sorted([int(c["index"]) for c in loo["carrying_signal"]])
    if not selected:
        raise SystemExit("LOO selected no contrasts; check selection rule")
    dropped = sorted([int(c["index"]) for c in loo["dropped_adds_nothing"]])
    data = load_lean_data(selected)
    batch_map = load_family_batches()
    splits = [make_family_folds(data["cohort"]["subjects"], batch_map, SEED + 1000 * r, 10) for r in range(args.reps)]
    _G["data"] = data
    _G["splits"] = splits
    print(f"lean selected={len(selected)} dropped={len(dropped)} p={data['p']} reps={args.reps}", flush=True)
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        results = []
        for r in pool.imap_unordered(run_one_rep_lean, list(range(args.reps))):
            results.append(r)
            print(f"  collected lean rep {r['rep']+1}/{args.reps} ({time.time()-t0:.1f}s elapsed)", flush=True)
    results.sort(key=lambda x: x["rep"])
    n_reps = len(results)
    reps_m = [r["metrics"] for r in results]
    entry = {
        "meta": {
            "model": "lean_loo_selected",
            "description": "Ridge on the subset of contrasts that carry signal by leave-one-contrast-out on the full 86-contrast set (removal lowered median r); contrasts whose removal had delta r >= 0 dropped.",
            "atlas": "schaefer1000",
            "selection_rule": loo["meta"]["selection_rule"],
            "selection_was_post_hoc_same_splits": True,
            "n_contrasts_selected": len(selected),
            "n_contrasts_dropped": len(dropped),
            "n_features": data["p"],
            "selected_contrasts": [
                {"index": c["index"], "task": c["task"], "cope": c["cope"], "name": c["name"], "label": c["label"]}
                for c in ALL_CONTRASTS if c["index"] in set(selected)
            ],
            "dropped_contrasts": [
                {"index": c["index"], "task": c["task"], "cope": c["cope"], "name": c["name"], "label": c["label"]}
                for c in ALL_CONTRASTS if c["index"] in set(dropped)
            ],
        },
        "summary": summarize_model(reps_m, data["n"], data["p"], n_reps, time.time() - t0),
        "alpha_summary": alpha_counts([v for r in results for v in r["alpha_folds"]]),
        "replicates": reps_m,
    }
    paired = {}
    if os.path.exists(args.core):
        core = json.loads(open(args.core).read())
        base = core["models"]["baseline_exp11_7"]
        full = core["models"]["full_all_contrasts"]
        paired["lean_vs_baseline_exp11_7"] = paired_compare(base, entry, "lean_loo_selected - baseline_exp11_7")
        paired["lean_vs_full_all_contrasts"] = paired_compare(full, entry, "lean_loo_selected - full_all_contrasts")
    out = {
        "meta": {
            "experiment": "Experiment 13 lean form (a) - leave-one-contrast-out selected ridge",
            "n": data["n"], "n_reps": n_reps,
            "seed": SEED,
            "reference_baseline_family10_r": 0.6444,
            "paired": paired,
            "runtime_s": round(time.time() - t0, 1),
            "note": "Aggregate-only JSON; selection used the same 20 split designs, so the lean estimate is post-selection and not independent validation.",
        },
        "models": {"lean_loo_selected": entry},
        "paired": paired,
    }
    out_path = str(RES / "exp13_contrasts_lean.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    s = entry["summary"]
    print(f"wrote {out_path} in {out['meta']['runtime_s']}s", flush=True)
    print(f"SUMMARY lean_loo_selected: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} hi/lo={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}%", flush=True)
    for k, pc in paired.items():
        if pc:
            print(f"  {k}: delta={pc['median_delta_r_b_minus_a']:+.4f} [{pc['delta_r_ci95'][0]:+.4f},{pc['delta_r_ci95'][1]:+.4f}] {pc['n_reps_b_better_r']}/20 dR2={pc['median_delta_r2_b_minus_a']:+.4f} dMAE={pc['median_delta_mae_b_minus_a']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
