"""Experiment 26 primary pooled HCP-YA + ABIDE II resting-FC model.

One matched feature set (Schaefer-200 resting FC, 19,900 Fisher-z edges,
subject row-z), two cohorts.  Outer CV: 20 fresh seeds x 5 folds; HCP folds are
family-batch grouped (public Brainmarks batches) and ABIDE II folds are
site-grouped.  Cohort harmonisation is learned inside outer training folds only
(per-cohort feature z-scoring; second run adds a cohort indicator to the
ridge).  Also fits HCP-only and ABIDE-II-only baselines on the same folds.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from exp26_common import (  # noqa: E402
    ALPHAS, BOOT_SEED, CACHE, N_BOOT, N_FOLDS, N_SEEDS, SEED_BASE,
    bootstrap_r_ci, fit_predict_multi, load_abide, load_hcp, load_hcp_batches,
    make_hcp_folds, make_site_folds, paired_bootstrap_r_ci, pearson, row_z,
    save_json,
)

_G = {}


def setup():
    t0 = time.time()
    hcp = load_hcp(200)
    abide = load_abide(200)
    Xr_h = row_z(hcp["X_rest"])
    Xr_a = row_z(abide["X_rest"])
    cov_h = hcp["cov"][:, :2]  # age, sex
    cov_a = abide["cov"][:, :2]  # age, sex (match HCP; fd/dx not transferable)
    batches = load_hcp_batches(hcp["subjects"])
    _G.clear()
    _G.update(
        {
            "hcp": hcp,
            "abide": abide,
            "Xr_h": Xr_h,
            "Xr_a": Xr_a,
            "cov_h": cov_h,
            "cov_a": cov_a,
            "batches": batches,
        }
    )
    print(
        f"setup HCP n={len(hcp['y'])} ABIDE n={len(abide['y'])} "
        f"HCP_sites? families={len(set(batches.values()))} "
        f"ABIDE_sites={len(set(abide['site']))} "
        f"edges={Xr_h.shape[1]} elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


def _empty(n):
    return np.full(n, np.nan, dtype=np.float64)


def run_seed(seed_idx):
    seed = SEED_BASE + 1000 * seed_idx
    hcp, abide = _G["hcp"], _G["abide"]
    Xh, Xa = _G["Xr_h"], _G["Xr_a"]
    yh, ya = hcp["y"], abide["y"]
    ch, ca = _G["cov_h"], _G["cov_a"]
    fh = make_hcp_folds(hcp["subjects"], _G["batches"], seed, N_FOLDS)
    fa = make_site_folds(abide["site"], seed, N_FOLDS)
    nh, na = len(yh), len(ya)
    models = ["hcp_only", "abide_only", "pooled_z", "pooled_z_ind"]
    res = {
        m: {
            "pred_raw_h": _empty(nh),
            "pred_z_h": _empty(nh),
            "yz_h": _empty(nh),
            "pred_raw_a": _empty(na),
            "pred_z_a": _empty(na),
            "yz_a": _empty(na),
            "alphas": [],
        }
        for m in models
    }
    cohorts = [
        {"X": Xh, "y": yh, "cov": ch},
        {"X": Xa, "y": ya, "cov": ca},
    ]
    t0 = time.time()
    for k in range(N_FOLDS):
        tr_h = np.where(fh != k)[0]
        te_h = np.where(fh == k)[0]
        tr_a = np.where(fa != k)[0]
        te_a = np.where(fa == k)[0]

        # HCP-only baseline
        o = fit_predict_multi(
            [cohorts[0]], [tr_h], [te_h], harmonize=True, indicator=False
        )[0]
        m = "hcp_only"
        res[m]["pred_raw_h"][te_h] = o["pred_raw"]
        res[m]["pred_z_h"][te_h] = o["pred_z"]
        res[m]["yz_h"][te_h] = (yh[te_h] - o["ym"]) / o["ys"]
        res[m]["alphas"].append(o["alpha"])

        # ABIDE-II-only baseline
        o = fit_predict_multi(
            [cohorts[1]], [tr_a], [te_a], harmonize=True, indicator=False
        )[0]
        m = "abide_only"
        res[m]["pred_raw_a"][te_a] = o["pred_raw"]
        res[m]["pred_z_a"][te_a] = o["pred_z"]
        res[m]["yz_a"][te_a] = (ya[te_a] - o["ym"]) / o["ys"]
        res[m]["alphas"].append(o["alpha"])

        # Pooled per-cohort feature z-scoring
        out = fit_predict_multi(
            cohorts, [tr_h, tr_a], [te_h, te_a], harmonize=True, indicator=False
        )
        m = "pooled_z"
        for j, key_h, key_a, y_c in [(0, "h", "a", yh), (1, "a", "h", ya)]:
            pass
        o_h, o_a = out
        res[m]["pred_raw_h"][te_h] = o_h["pred_raw"]
        res[m]["pred_z_h"][te_h] = o_h["pred_z"]
        res[m]["yz_h"][te_h] = (yh[te_h] - o_h["ym"]) / o_h["ys"]
        res[m]["pred_raw_a"][te_a] = o_a["pred_raw"]
        res[m]["pred_z_a"][te_a] = o_a["pred_z"]
        res[m]["yz_a"][te_a] = (ya[te_a] - o_a["ym"]) / o_a["ys"]
        res[m]["alphas"].extend([o_h["alpha"], o_a["alpha"]])

        # Pooled per-cohort feature z-scoring + cohort indicator in ridge
        out = fit_predict_multi(
            cohorts, [tr_h, tr_a], [te_h, te_a], harmonize=True, indicator=True
        )
        m = "pooled_z_ind"
        o_h, o_a = out
        res[m]["pred_raw_h"][te_h] = o_h["pred_raw"]
        res[m]["pred_z_h"][te_h] = o_h["pred_z"]
        res[m]["yz_h"][te_h] = (yh[te_h] - o_h["ym"]) / o_h["ys"]
        res[m]["pred_raw_a"][te_a] = o_a["pred_raw"]
        res[m]["pred_z_a"][te_a] = o_a["pred_z"]
        res[m]["yz_a"][te_a] = (ya[te_a] - o_a["ym"]) / o_a["ys"]
        res[m]["alphas"].extend([o_h["alpha"], o_a["alpha"]])
    return {"seed_idx": int(seed_idx), "seed": int(seed), "runtime_s": round(time.time() - t0, 1),
            "models": res}


def _metrics_for(res_seed):
    models = ["hcp_only", "abide_only", "pooled_z", "pooled_z_ind"]
    ms = {}
    for m in models:
        d = res_seed["models"][m]
        rh = pearson(d["yz_h"], d["pred_z_h"]) if m != "abide_only" else None
        ra = pearson(d["yz_a"], d["pred_z_a"]) if m != "hcp_only" else None
        if m in ("pooled_z", "pooled_z_ind"):
            yz = np.concatenate([d["yz_h"], d["yz_a"]])
            pz = np.concatenate([d["pred_z_h"], d["pred_z_a"]])
            rp = pearson(yz, pz)
        else:
            yz = d["yz_h"] if m == "hcp_only" else d["yz_a"]
            pz = d["pred_z_h"] if m == "hcp_only" else d["pred_z_a"]
            rp = pearson(yz, pz)
        ms[m] = {"r_hcp": rh, "r_abide": ra, "r_pooled": rp}
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--out", default="experiments/results/exp26_pool_results.json")
    args = ap.parse_args()
    setup()
    if args.dry:
        t0 = time.time()
        r = run_seed(0)
        ms = _metrics_for(r)
        print("dry seed runtime", r["runtime_s"], ms, flush=True)
        return
    t0 = time.time()
    seeds = list(range(args.seeds))
    if args.workers <= 1:
        results = [run_seed(i) for i in seeds]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = list(pool.imap_unordered(run_seed, seeds))
    results.sort(key=lambda x: x["seed_idx"])
    models = ["hcp_only", "abide_only", "pooled_z", "pooled_z_ind"]
    per_seed = []
    for r in results:
        per_seed.append({"rep": r["seed_idx"], "seed": r["seed"], "runtime_s": r["runtime_s"], "metrics": _metrics_for(r)})
    # mean-OOF predictions across seeds
    hcp, abide = _G["hcp"], _G["abide"]
    nh, na = len(hcp["y"]), len(abide["y"])
    mean_pred = {}
    for m in models:
        def stack(key, src, n):
            arrs = [r["models"][m][src] for r in results]
            return np.mean(np.vstack(arrs), axis=0)
        mean_pred[m] = {
            "pred_z_h": stack("h", "pred_z_h", nh),
            "yz_h": stack("h", "yz_h", nh),
            "pred_raw_h": stack("h", "pred_raw_h", nh),
            "pred_z_a": stack("a", "pred_z_a", na),
            "yz_a": stack("a", "yz_a", na),
            "pred_raw_a": stack("a", "pred_raw_a", na),
        }
    summary = {}
    for m in models:
        d = mean_pred[m]
        row = {}
        if m != "abide_only":
            row["hcp"] = {
                "n": int(nh),
                "r_mean_oof": pearson(d["yz_h"], d["pred_z_h"]),
                "r_boot_ci95": list(bootstrap_r_ci(d["yz_h"], d["pred_z_h"], N_BOOT, BOOT_SEED)),
                "r_reps": [s["metrics"][m]["r_hcp"] for s in per_seed],
            }
        if m != "hcp_only":
            row["abide"] = {
                "n": int(na),
                "r_mean_oof": pearson(d["yz_a"], d["pred_z_a"]),
                "r_boot_ci95": list(bootstrap_r_ci(d["yz_a"], d["pred_z_a"], N_BOOT, BOOT_SEED)),
                "r_reps": [s["metrics"][m]["r_abide"] for s in per_seed],
            }
        if m in ("pooled_z", "pooled_z_ind"):
            yz = np.concatenate([d["yz_h"], d["yz_a"]])
            pz = np.concatenate([d["pred_z_h"], d["pred_z_a"]])
            row["pooled"] = {
                "n": int(nh + na),
                "r_mean_oof": pearson(yz, pz),
                "r_boot_ci95": list(bootstrap_r_ci(yz, pz, N_BOOT, BOOT_SEED)),
                "r_reps": [s["metrics"][m]["r_pooled"] for s in per_seed],
            }
        else:
            yz = d["yz_h"] if m == "hcp_only" else d["yz_a"]
            pz = d["pred_z_h"] if m == "hcp_only" else d["pred_z_a"]
            row["self"] = {
                "r_mean_oof": pearson(yz, pz),
                "r_boot_ci95": list(bootstrap_r_ci(yz, pz, N_BOOT, BOOT_SEED)),
            }
        if "hcp" in row:
            rr = np.array([x for x in row["hcp"]["r_reps"]], dtype=float)
            row["hcp"]["r_median_across_seeds"] = float(np.median(rr))
            row["hcp"]["r_split_ci95"] = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
        if "abide" in row:
            rr = np.array([x for x in row["abide"]["r_reps"]], dtype=float)
            row["abide"]["r_median_across_seeds"] = float(np.median(rr))
            row["abide"]["r_split_ci95"] = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
        if "pooled" in row:
            rr = np.array([x for x in row["pooled"]["r_reps"]], dtype=float)
            row["pooled"]["r_median_across_seeds"] = float(np.median(rr))
            row["pooled"]["r_split_ci95"] = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
        summary[m] = row
    # paired comparisons
    def paired_delta(a, b, subset):
        """b minus a."""
        ra = np.array([s["metrics"][a][subset] for s in per_seed], dtype=float)
        rb = np.array([s["metrics"][b][subset] for s in per_seed], dtype=float)
        dr = rb - ra
        if subset == "r_hcp":
            y = mean_pred[a]["yz_h"]
            pa = mean_pred[a]["pred_z_h"]
            pb = mean_pred[b]["pred_z_h"]
        elif subset == "r_abide":
            y = mean_pred[a]["yz_a"]
            pa = mean_pred[a]["pred_z_a"]
            pb = mean_pred[b]["pred_z_a"]
        else:
            y = np.concatenate([mean_pred[a]["yz_h"], mean_pred[a]["yz_a"]])
            pa = np.concatenate([mean_pred[a]["pred_z_h"], mean_pred[a]["pred_z_a"]])
            pb = np.concatenate([mean_pred[b]["pred_z_h"], mean_pred[b]["pred_z_a"]])
        boot = paired_bootstrap_r_ci(y, pa, pb, N_BOOT, BOOT_SEED)
        return {
            "delta_r_median_across_seeds": float(np.median(dr)),
            "delta_r_split_ci95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
            "n_seeds_b_better": int((dr > 0).sum()),
            "delta_r_mean_oof": pearson(y, pb) - pearson(y, pa),
            "delta_r_boot_ci95": list(boot),
            "interval_excludes_zero_positive": bool(boot[0] > 0 or np.percentile(dr, 2.5) > 0),
        }
    comparisons = {
        "pooled_z_minus_hcp_only_on_hcp": paired_delta("hcp_only", "pooled_z", "r_hcp"),
        "pooled_z_ind_minus_hcp_only_on_hcp": paired_delta("hcp_only", "pooled_z_ind", "r_hcp"),
        "pooled_z_ind_minus_pooled_z_on_hcp": paired_delta("pooled_z", "pooled_z_ind", "r_hcp"),
        "pooled_z_minus_abide_only_on_abide": paired_delta("abide_only", "pooled_z", "r_abide"),
        "pooled_z_ind_minus_pooled_z_on_pooled": paired_delta("pooled_z", "pooled_z_ind", "r_pooled"),
    }
    out = {
        "experiment": "Experiment 26 - pooled HCP-YA + ABIDE II resting-FC model",
        "n_hcp": int(nh), "n_abide": int(na), "n_pooled": int(nh + na),
        "n_sites_abide": int(len(set(abide["site"]))),
        "n_hcp_families": int(len(set(_G["batches"].values()))),
        "n_seeds": len(seeds), "n_folds": N_FOLDS,
        "seed_base": SEED_BASE,
        "features": "Schaefer-2018 200-parcel 7-network resting FC, 19,900 Fisher-z edges, subject row-z",
        "hcp_source": "LLNL/UCSD public bandpassed HCP-YA connectomes (non-GSR, 0.009-0.08 Hz), mean of 4 rest runs",
        "abide_source": "fcp-indi ABIDE II DCAN desc-filtered dense rest timeseries parcellated with Schaefer-2018 200",
        "covariates": ["age", "sex"],
        "alpha_grid": [float(x) for x in ALPHAS],
        "alpha_tuning": "GCV on outer-training rows only",
        "models": summary,
        "paired_comparisons": comparisons,
        "per_seed": per_seed,
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(args.out, out)
    save_json(os.path.join(CACHE, "pool_results_full.json"), out)
    print(f"DONE pooled in {time.time()-t0:.1f}s -> {args.out}", flush=True)
    for m in models:
        row = summary[m]
        prints = {}
        for k in ("hcp", "abide", "pooled"):
            if k in row:
                prints[k] = round(row[k]["r_mean_oof"], 4)
        print(m, prints, flush=True)
    for k, v in comparisons.items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}, flush=True)


if __name__ == "__main__":
    main()
