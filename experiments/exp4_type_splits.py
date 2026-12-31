"""Experiment 4: split cohorts by FIQ test type and fit the fixed model inside groups.

For each dataset and each FIQ test grouping with enough people and scanning
sites, run the fixed Experiment 2 model on the subgroup with site-grouped
splits (same seeds as Experiment 2, n_folds = min(6, number of sites in group))
and inner site-grouped alpha tuning. Groups with fewer than 3 sites or 30
people are skipped and recorded as not feasible.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.linear_model import Ridge

from exp2_replication import N_FOLDS, SEED, make_site_folds, subject_z
from exp3_model import tune_alpha_fast
from exp4_common import (
    load_types,
    metrics_from_oof,
    pearson,
    summarize_reps,
    type_metadata,
)
from exp4_model import fold_kernels, inner_folds


def evaluate_group(
    Xz: np.ndarray,
    y: np.ndarray,
    cov: np.ndarray,
    sites: np.ndarray,
    reps: int,
) -> tuple[dict, list[dict]]:
    n = len(y)
    p = Xz.shape[1]
    n_sites = len(set(sites.tolist()))
    n_folds = min(N_FOLDS, n_sites)
    rep_metrics = []
    for rep in range(reps):
        folds = make_site_folds(sites, SEED + 1000 * rep, n_folds=n_folds)
        oof = np.full(n, np.nan)
        thresholds = np.zeros(n)
        alphas = []
        fold_r = []
        for te in folds:
            mask = np.zeros(n, dtype=bool)
            mask[te] = True
            tr = np.where(~mask)[0]
            Dtr, Dte, Ztr, Zte = fold_kernels(Xz, cov, tr, te)
            inner = inner_folds(Ztr, y[tr], sites[tr])
            by = np.linalg.lstsq(Dtr, y[tr], rcond=None)[0]
            yres = y[tr] - Dtr @ by
            best_a, _ = tune_alpha_fast(Ztr, yres, inner)
            model = Ridge(alpha=best_a).fit(Ztr, yres)
            pred = model.predict(Zte) + Dte @ by
            oof[te] = pred
            thresholds[te] = float(np.median(y[tr]))
            alphas.append(best_a)
            fold_r.append(round(pearson(pred, y[te]), 6))
        met = metrics_from_oof(oof, y, thresholds)
        met.update(
            {
                "rep": rep,
                "r_harmonized": met["r"],
                "hi_lo_formula_harmonized": met["hi_lo_formula"],
                "fold_r": fold_r,
                "alphas": alphas,
            }
        )
        rep_metrics.append(met)
    summary = summarize_reps(rep_metrics, n, n_sites, p)
    return summary, rep_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--features", default=None)
    ap.add_argument("--cohort", required=True, choices=["abide1", "abide2"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--min-sites", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()

    b = np.load(args.base, allow_pickle=True)
    y = b["y"].astype(np.float64)
    sites = b["sites"].astype(str)
    cov = b["cov"].astype(np.float64)
    ids = b["ids"].astype(str)
    n = len(y)
    if args.features is None:
        X = b["X"]
    elif args.features.endswith(".npz"):
        X = np.load(args.features, allow_pickle=True)["X"]
    else:
        X = np.load(args.features, mmap_mode="r")
    Xz = np.asarray(X, dtype=np.float32).copy()
    Xz = subject_z(Xz)
    p = int(Xz.shape[1])
    raw_types, families = load_types(args.cohort, ids)
    tmeta = type_metadata(ids, raw_types, families)
    print(f"data {args.name}: n={n}, sites={len(set(sites))}, edges={p}", flush=True)

    out = {
        "meta": {
            "experiment": "Exp 4 - FIQ test-type split analysis",
            "name": args.name,
            "cohort": args.cohort,
            "model": "Exp 2 fixed model on raw FIQ within test-type group",
            "outer_cv": f"{args.reps} site-grouped designs (n_folds=min(6, group sites)); first Exp 2 seeds",
            "seed": SEED,
            "n": n,
            "n_sites": int(len(set(sites))),
            "n_edges": p,
            "min_n": args.min_n,
            "min_sites": args.min_sites,
            "runtime_s": None,
        },
        "test_types": tmeta,
        "groups": {"family": {}, "raw_type": {}},
        "skipped": [],
    }

    for grouping, values in (("family", families), ("raw_type", raw_types)):
        for group in sorted(set(values.tolist())):
            idx = np.where(values == group)[0]
            n_g = len(idx)
            sites_g = sites[idx]
            n_s = len(set(sites_g.tolist()))
            key = f"{grouping}:{group}"
            if n_g < args.min_n or n_s < args.min_sites:
                out["skipped"].append(
                    {"group": key, "n": int(n_g), "sites": int(n_s), "reason": "n<min_n or sites<min_sites"}
                )
                continue
            print(f"group {key}: n={n_g}, sites={n_s}", flush=True)
            tg = time.time()
            summary, reps = evaluate_group(
                Xz[idx], y[idx], cov[idx], sites_g, args.reps
            )
            summary["group"] = group
            summary["grouping"] = grouping
            note = (
                "n_sites <= 6: each site is its own fold; seeds only permute fold labels, so the repeated designs give identical OOF predictions"
                if n_s <= 6
                else "some sites are singleton groups; one-member folds make fold-level r undefined but pooled OOF metrics remain valid"
                if min(int((sites_g == s).sum()) for s in set(sites_g.tolist())) == 1
                else ""
            )
            out["groups"][grouping][group] = {"summary": summary, "replicates": reps, "note": note}
            print(
                f"  SUMMARY {key}: median r={summary['r']['median']:.4f} "
                f"hi/lo={summary['hi_lo_formula']['median']:.2f}% "
                f"emp={summary['hi_lo_empirical']['median']:.2f}% "
                f"splits>=0.50={summary['n_splits_r_ge_050']}/{args.reps} ({time.time()-tg:.1f}s)",
                flush=True,
            )
    out["meta"]["runtime_s"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
