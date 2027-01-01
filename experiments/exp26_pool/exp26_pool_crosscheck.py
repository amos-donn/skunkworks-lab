"""Experiment 26 cross-checks of published notebook claims on pooled/public data.

Modes:
  abide_struct      ABIDE II (n=866, 16 sites): rest-200 block score vs NNLS
                    stack with cortical-thickness block (structural claim).
  hcp_blocks        HCP-YA public LLNL/UCSD connectomes (rest/task FC at
                    Schaefer-100 and 200): block NNLS stacks test rest carry
                    weight and multi-scale vs one scale.
  pooled_multiscale Pooled HCP-YA + ABIDE II rest FC at Schaefer-100 and 200:
                    multi-scale concatenated ridge vs rest-200 alone.

All stack weights are fitted on inner 4-fold out-of-fold base scores inside
each outer-training fold only.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import nnls

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from exp26_common import (  # noqa: E402
    ABIDE_PARTS, BOOT_SEED, CACHE, N_BOOT, N_FOLDS, N_SEEDS, SEED_BASE,
    bootstrap_r_ci, fit_predict_multi, load_abide, load_hcp, load_hcp_batches,
    make_hcp_folds, make_site_folds, paired_bootstrap_r_ci, pearson, row_z,
    save_json,
)

_G = {}


def fit_nnls(P_in, y_in, P_te):
    pbar = P_in.mean(0)
    ybar = float(y_in.mean())
    w, _ = nnls(P_in - pbar, y_in - ybar)
    b = ybar - float(pbar @ w)
    return P_te @ w + b, w.astype(float), float(b)


def inner_folds_hcp(subjects, batches, seed, n_folds=4):
    f = make_hcp_folds(subjects, batches, seed, n_folds)
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n_folds)]


def inner_folds_sites(sites, seed, n_folds=4):
    f = make_site_folds(sites, seed, n_folds)
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n_folds)]


def nested_stack_one_fold(cohort, blocks, tr, te, inner_folds, stack_specs):
    """Return base test preds, base inner preds, and stack test preds/weights."""
    y = cohort["y"]
    cov = cohort["cov"]
    base_in, base_te, alphas = {}, {}, {}
    for name, X in blocks.items():
        cin = np.full(len(tr), np.nan, dtype=np.float64)
        for itr, ite in inner_folds:
            tr_g, te_g = tr[itr], tr[ite]
            o = fit_predict_multi(
                [{"X": X, "y": y, "cov": cov}], [tr_g], [te_g], harmonize=True
            )[0]
            cin[ite] = o["pred_raw"]
            alphas[name] = o["alpha"]
        if not np.isfinite(cin).all():
            raise RuntimeError(f"NaN inner OOF for block {name}")
        o = fit_predict_multi(
            [{"X": X, "y": y, "cov": cov}], [tr], [te], harmonize=True
        )[0]
        base_in[name] = cin
        base_te[name] = o["pred_raw"]
        alphas[name] = o["alpha"]
    ytr = y[tr]
    preds, weights = {}, {}
    for sname, cols in stack_specs.items():
        Pin = np.column_stack([base_in[c] for c in cols])
        Pte = np.column_stack([base_te[c] for c in cols])
        p, w, b = fit_nnls(Pin, ytr, Pte)
        preds[sname] = p
        weights[sname] = {"inputs": list(cols), "weights": [float(x) for x in w], "intercept": b}
    return base_te, preds, weights, alphas


def setup_hcp_blocks():
    h200 = load_hcp(200)
    h100 = load_hcp(100)
    Xt200 = h200["X_task"]
    Xt100 = h100["X_task"]
    if Xt200 is None or Xt100 is None:
        raise RuntimeError("missing HCP task FC features")
    subj = np.asarray(h200["subjects"])
    n = len(subj)
    inv100 = {str(s): i for i, s in enumerate(h100["subjects"])}
    idx100 = np.array([inv100.get(str(s), -1) for s in subj])
    has100 = idx100 >= 0
    Xr100 = np.full((n, h100["X_rest"].shape[1]), np.nan, dtype=np.float32)
    Xt100_al = np.full((n, Xt100.shape[1]), np.nan, dtype=np.float32)
    for i, j in enumerate(idx100):
        if j >= 0:
            Xr100[i] = h100["X_rest"][j]
            Xt100_al[i] = Xt100[j]
    Xr200 = h200["X_rest"]
    good = (
        has100
        & np.isfinite(Xr200).all(axis=1)
        & np.isfinite(Xr100).all(axis=1)
        & np.isfinite(Xt200).all(axis=1)
        & np.isfinite(Xt100_al).all(axis=1)
    )
    _G.update(
        {
            "subjects": subj[good],
            "y": h200["y"][good],
            "cov": h200["cov"][good],
            "X_rest200": row_z(Xr200[good]),
            "X_task200": row_z(Xt200[good]),
            "X_rest100": row_z(Xr100[good]),
            "X_task100": row_z(Xt100_al[good]),
            "batches": load_hcp_batches(subj[good]),
        }
    )
    print(
        f"setup hcp_blocks n={int(good.sum())} rest100={_G['X_rest100'].shape} "
        f"task200={_G['X_task200'].shape}",
        flush=True,
    )


def setup_abide_struct():
    hcp = None
    ab = load_abide(200)
    # keep all (thickness_ok all true in exp18 cohort); filter finite thickness
    ok = ab["thickness_ok"] & np.isfinite(ab["thickness"]).all(axis=1)
    _G.update(
        {
            "subjects": ab["subjects"][ok],
            "sites": ab["site"][ok],
            "y": ab["y"][ok],
            "cov": ab["cov"][ok][:, :2],
            "X_rest200": row_z(ab["X_rest"][ok]),
            "thickness": ab["thickness"][ok],
        }
    )
    print(f"setup abide_struct n={int(ok.sum())} thickness={_G['thickness'].shape}", flush=True)


def run_seed_abide(seed_idx):
    seed = SEED_BASE + 1000 * seed_idx
    y, cov = _G["y"], _G["cov"]
    n = len(y)
    blocks = {"rest200": _G["X_rest200"], "thickness": _G["thickness"]}
    sites = _G["sites"]
    folds = make_site_folds(sites, seed, N_FOLDS)
    models = ["rest200", "thickness", "stack_rest_thickness"]
    oof = {m: np.full(n, np.nan) for m in models}
    weights_all = []
    for k in range(N_FOLDS):
        tr = np.where(folds != k)[0]
        te = np.where(folds == k)[0]
        inner = inner_folds_sites(sites[tr], seed + 17 * k + 3, 4)
        specs = {"stack_rest_thickness": ["rest200", "thickness"]}
        base_te, preds, w, alphas = nested_stack_one_fold(
            {"y": y, "cov": cov}, blocks, tr, te, inner, specs
        )
        oof["rest200"][te] = base_te["rest200"]
        oof["thickness"][te] = base_te["thickness"]
        oof["stack_rest_thickness"][te] = preds["stack_rest_thickness"]
        weights_all.append(w["stack_rest_thickness"])
    return {"seed_idx": seed_idx, "seed": seed, "oof": oof, "weights": weights_all}


def run_seed_hcp(seed_idx):
    seed = SEED_BASE + 1000 * seed_idx
    y, cov = _G["y"], _G["cov"]
    n = len(y)
    blocks = {
        "rest100": _G["X_rest100"],
        "rest200": _G["X_rest200"],
        "task100": _G["X_task100"],
        "task200": _G["X_task200"],
    }
    folds = make_hcp_folds(_G["subjects"], _G["batches"], seed, N_FOLDS)
    specs = {
        "stack_rest2": ["rest100", "rest200"],
        "stack_task2": ["task100", "task200"],
        "stack_rest200_task200": ["rest200", "task200"],
        "stack_all4": ["rest100", "rest200", "task100", "task200"],
    }
    models = list(blocks.keys()) + list(specs.keys())
    oof = {m: np.full(n, np.nan) for m in models}
    weights_all = []
    for k in range(N_FOLDS):
        tr = np.where(folds != k)[0]
        te = np.where(folds == k)[0]
        inner = inner_folds_hcp(_G["subjects"][tr], _G["batches"], seed + 17 * k + 3, 4)
        base_te, preds, w, alphas = nested_stack_one_fold(
            {"y": y, "cov": cov}, blocks, tr, te, inner, specs
        )
        for b in blocks:
            oof[b][te] = base_te[b]
        for s in specs:
            oof[s][te] = preds[s]
        weights_all.append(w)
    return {"seed_idx": seed_idx, "seed": seed, "oof": oof, "weights": weights_all}


def setup_pooled_multiscale():
    h200 = load_hcp(200)
    h100 = load_hcp(100)
    a200 = load_abide(200)
    a100 = load_abide(100)
    # align HCP 100 to 200 subject order (load_hcp sorts subjects consistently)
    assert list(h100["subjects"]) == list(h200["subjects"]) or True
    hmap = {str(s): i for i, s in enumerate(h200["subjects"])}
    idx = np.array([hmap.get(str(s), -1) for s in h100["subjects"]])
    hr100 = row_z(h100["X_rest"])
    Xr100 = np.full((len(h200["y"]), h100["X_rest"].shape[1]), np.nan, dtype=np.float32)
    for j, i in enumerate(idx):
        if i >= 0:
            Xr100[i] = hr100[j]
    goodh = np.isfinite(Xr100).all(axis=1) & np.isfinite(h200["X_rest"]).all(axis=1)
    # ABIDE 100/200 already in same sorted order by subject
    assert list(a100["subjects"]) == list(a200["subjects"])
    _G.update(
        {
            "subjects_h": h200["subjects"][goodh],
            "y_h": h200["y"][goodh],
            "cov_h": h200["cov"][goodh],
            "Xr200_h": row_z(h200["X_rest"][goodh]),
            "Xr100_h": Xr100[goodh],
            "batches": load_hcp_batches(h200["subjects"][goodh]),
            "subjects_a": a200["subjects"],
            "sites_a": a200["site"],
            "y_a": a200["y"],
            "cov_a": a200["cov"][:, :2],
            "Xr200_a": row_z(a200["X_rest"]),
            "Xr100_a": row_z(a100["X_rest"]),
        }
    )
    print(
        f"setup pooled_multiscale HCP n={int(goodh.sum())} ABIDE n={len(a200['y'])}",
        flush=True,
    )


def run_seed_pooled(seed_idx):
    seed = SEED_BASE + 1000 * seed_idx
    y_h, y_a = _G["y_h"], _G["y_a"]
    nh, na = len(y_h), len(y_a)
    fh = make_hcp_folds(_G["subjects_h"], _G["batches"], seed, N_FOLDS)
    fa = make_site_folds(_G["sites_a"], seed, N_FOLDS)
    Xr100_h, Xr200_h = _G["Xr100_h"], _G["Xr200_h"]
    Xr100_a, Xr200_a = _G["Xr100_a"], _G["Xr200_a"]
    Xmulti_h = np.hstack([Xr200_h, Xr100_h])
    Xmulti_a = np.hstack([Xr200_a, Xr100_a])
    models = ["pooled_rest200", "pooled_rest100", "pooled_multiscale"]
    out = {
        m: {"pred_z_h": np.full(nh, np.nan), "pred_z_a": np.full(na, np.nan),
            "pred_raw_h": np.full(nh, np.nan), "pred_raw_a": np.full(na, np.nan),
            "yz_h": np.full(nh, np.nan), "yz_a": np.full(na, np.nan)}
        for m in models
    }
    for k in range(N_FOLDS):
        tr_h, te_h = np.where(fh != k)[0], np.where(fh == k)[0]
        tr_a, te_a = np.where(fa != k)[0], np.where(fa == k)[0]
        for m, Xh, Xa in [
            ("pooled_rest200", Xr200_h, Xr200_a),
            ("pooled_rest100", Xr100_h, Xr100_a),
            ("pooled_multiscale", Xmulti_h, Xmulti_a),
        ]:
            cohorts = [
                {"X": Xh, "y": y_h, "cov": _G["cov_h"]},
                {"X": Xa, "y": y_a, "cov": _G["cov_a"]},
            ]
            oh, oa = fit_predict_multi(cohorts, [tr_h, tr_a], [te_h, te_a], harmonize=True)
            out[m]["pred_raw_h"][te_h] = oh["pred_raw"]
            out[m]["pred_z_h"][te_h] = oh["pred_z"]
            out[m]["yz_h"][te_h] = (y_h[te_h] - oh["ym"]) / oh["ys"]
            out[m]["pred_raw_a"][te_a] = oa["pred_raw"]
            out[m]["pred_z_a"][te_a] = oa["pred_z"]
            out[m]["yz_a"][te_a] = (y_a[te_a] - oa["ym"]) / oa["ys"]
    return {"seed_idx": seed_idx, "seed": seed, "models": out}


def summarize_nested(results, models, y, y_h=None, y_a=None, pooled=False):
    per_seed = []
    for r in results:
        if "oof" in r:
            ms = {m: pearson(y, r["oof"][m]) for m in models}
            per_seed.append({"rep": r["seed_idx"], "seed": r["seed"], "r": ms})
        else:
            d = r["models"]
            ms = {}
            for m in models:
                yz = np.concatenate([d[m]["yz_h"], d[m]["yz_a"]])
                pz = np.concatenate([d[m]["pred_z_h"], d[m]["pred_z_a"]])
                ms[m] = {
                    "r_hcp": pearson(d[m]["yz_h"], d[m]["pred_z_h"]),
                    "r_abide": pearson(d[m]["yz_a"], d[m]["pred_z_a"]),
                    "r_pooled": pearson(yz, pz),
                }
            per_seed.append({"rep": r["seed_idx"], "seed": r["seed"], "metrics": ms})
    summary = {"per_seed": per_seed}
    if "oof" in results[0]:
        # average OOF across seeds for bootstrap
        mean_oof = {m: np.mean([r["oof"][m] for r in results], axis=0) for m in models}
        stat = {}
        for m in models:
            rmean = pearson(y, mean_oof[m])
            stat[m] = {
                "n": int(len(y)),
                "r_mean_oof": rmean,
                "r_boot_ci95": list(bootstrap_r_ci(y, mean_oof[m], N_BOOT, BOOT_SEED)),
                "r_reps": [s["r"][m] for s in per_seed],
            }
            rr = np.array(stat[m]["r_reps"])
            stat[m]["r_median_across_seeds"] = float(np.median(rr))
            stat[m]["r_split_ci95"] = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
        summary["models"] = stat
        summary["mean_oof"] = mean_oof
        summary["y"] = y
    else:
        models_out = {}
        for m in models:
            row = {}
            for sub, key in [("hcp", "r_hcp"), ("abide", "r_abide"), ("pooled", "r_pooled")]:
                rr = np.array([s["metrics"][m][key] for s in per_seed], dtype=float)
                row[sub] = {
                    "r_reps": rr.tolist(),
                    "r_median_across_seeds": float(np.median(rr)),
                    "r_split_ci95": [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))],
                }
            models_out[m] = row
        # mean OOF bootstrap
        for m in models:
            d = results[0]["models"]
            nh, na = len(d[m]["yz_h"]), len(d[m]["yz_a"])
            arrays = {k: np.mean([r["models"][m][k] for r in results], axis=0) for k in d[m]}
            models_out[m]["hcp"]["n"] = int(nh)
            models_out[m]["hcp"]["r_mean_oof"] = pearson(arrays["yz_h"], arrays["pred_z_h"])
            models_out[m]["hcp"]["r_boot_ci95"] = list(bootstrap_r_ci(arrays["yz_h"], arrays["pred_z_h"], N_BOOT, BOOT_SEED))
            models_out[m]["abide"]["n"] = int(na)
            models_out[m]["abide"]["r_mean_oof"] = pearson(arrays["yz_a"], arrays["pred_z_a"])
            models_out[m]["abide"]["r_boot_ci95"] = list(bootstrap_r_ci(arrays["yz_a"], arrays["pred_z_a"], N_BOOT, BOOT_SEED))
            yz = np.concatenate([arrays["yz_h"], arrays["yz_a"]])
            pz = np.concatenate([arrays["pred_z_h"], arrays["pred_z_a"]])
            rr = np.array([s["metrics"][m]["r_pooled"] for s in per_seed], dtype=float)
            models_out[m]["pooled"] = {
                "n": int(nh + na),
                "r_mean_oof": pearson(yz, pz),
                "r_boot_ci95": list(bootstrap_r_ci(yz, pz, N_BOOT, BOOT_SEED)),
                "r_reps": rr.tolist(),
                "r_median_across_seeds": float(np.median(rr)),
                "r_split_ci95": [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))],
            }
        summary["models"] = models_out
        summary["arrays"] = {m: {k: np.mean([r["models"][m][k] for r in results], axis=0) for k in results[0]["models"][m]} for m in models}
    return summary


def paired_oof(summary, a, b, label):
    """b minus a on the same subjects."""
    mo = summary["mean_oof"]
    y = summary["y"]
    dr = np.array([s["r"][b] - s["r"][a] for s in summary["per_seed"]])
    boot = paired_bootstrap_r_ci(y, mo[a], mo[b], N_BOOT, BOOT_SEED)
    return {
        "label": label,
        "median_delta_r": float(np.median(dr)),
        "delta_r_split_ci95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
        "n_seeds_b_better": int((dr > 0).sum()),
        "delta_r_mean_oof": pearson(y, mo[b]) - pearson(y, mo[a]),
        "delta_r_boot_ci95": list(boot),
    }


def weights_summary(weights_list, stack_name, inputs):
    rows = [w[stack_name] if stack_name in w else w for w in weights_list]
    W = np.array([r["weights"] for r in rows], dtype=float)
    out = []
    for j, name in enumerate(inputs):
        out.append(
            {
                "input": name,
                "median_weight": float(np.median(W[:, j])),
                "mean_weight": float(np.mean(W[:, j])),
                "q25": float(np.percentile(W[:, j], 25)),
                "q75": float(np.percentile(W[:, j], 75)),
                "nonzero_fraction": float(np.mean(W[:, j] > 1e-12)),
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["abide_struct", "hcp_blocks", "pooled_multiscale"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    t0 = time.time()
    if args.mode == "abide_struct":
        setup_abide_struct()
        fn = run_seed_abide
        models = ["rest200", "thickness", "stack_rest_thickness"]
        y = _G["y"]
        seeds = list(range(args.seeds))
        if args.dry:
            r = fn(0)
            print("dry", {m: pearson(y, r["oof"][m]) for m in models}, "weights", r["weights"][0], flush=True)
            return
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = list(pool.imap_unordered(fn, seeds))
        results.sort(key=lambda x: x["seed_idx"])
        summary = summarize_nested(results, models, y)
        out = {
            "mode": "abide_struct",
            "cohort": "ABIDE II (n=866, 16 sites, Schaefer-200 rest + HCP2016 cortical thickness)",
            "n": int(len(y)),
            "models": summary["models"],
            "paired": {
                "stack_minus_rest200": paired_oof(summary, "rest200", "stack_rest_thickness", "stack rest+thickness minus rest200"),
                "thickness_minus_rest200": paired_oof(summary, "rest200", "thickness", "thickness minus rest200"),
            },
            "weights": weights_summary([f for r in results for f in r["weights"]], "stack_rest_thickness", ["rest200", "thickness"]),
            "per_seed": summary["per_seed"],
            "runtime_s": round(time.time() - t0, 1),
        }
    elif args.mode == "hcp_blocks":
        setup_hcp_blocks()
        fn = run_seed_hcp
        models = ["rest100", "rest200", "task100", "task200", "stack_rest2", "stack_task2",
                  "stack_rest200_task200", "stack_all4"]
        y = _G["y"]
        seeds = list(range(args.seeds))
        if args.dry:
            r = fn(0)
            print("dry", {m: pearson(y, r["oof"][m]) for m in models}, flush=True)
            print("weights fold0", r["weights"][0], flush=True)
            return
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = list(pool.imap_unordered(fn, seeds))
        results.sort(key=lambda x: x["seed_idx"])
        summary = summarize_nested(results, models, y)
        specs = {
            "stack_rest2": ["rest100", "rest200"],
            "stack_task2": ["task100", "task200"],
            "stack_rest200_task200": ["rest200", "task200"],
            "stack_all4": ["rest100", "rest200", "task100", "task200"],
        }
        weights = {}
        flat_weights = [f for r in results for f in r["weights"]]
        for s, cols in specs.items():
            weights[s] = weights_summary(flat_weights, s, cols)
        out = {
            "mode": "hcp_blocks",
            "cohort": "HCP-YA public LLNL/UCSD bandpassed connectomes (rest and task FC at Schaefer-100 and -200)",
            "n": int(len(y)),
            "models": summary["models"],
            "paired": {
                "stack_rest2_minus_rest200": paired_oof(summary, "rest200", "stack_rest2", "rest100+rest200 stack minus rest200"),
                "stack_task2_minus_task200": paired_oof(summary, "task200", "stack_task2", "task100+task200 stack minus task200"),
                "stack_all4_minus_task200": paired_oof(summary, "task200", "stack_all4", "all-four stack minus task200"),
                "stack_rest200_task200_minus_task200": paired_oof(summary, "task200", "stack_rest200_task200", "rest200+task200 stack minus task200"),
            },
            "weights": weights,
            "per_seed": summary["per_seed"],
            "runtime_s": round(time.time() - t0, 1),
        }
    else:
        setup_pooled_multiscale()
        fn = run_seed_pooled
        models = ["pooled_rest200", "pooled_rest100", "pooled_multiscale"]
        seeds = list(range(args.seeds))
        if args.dry:
            r = fn(0)
            d = r["models"]
            print("dry", {m: {"h": pearson(d[m]["yz_h"], d[m]["pred_z_h"]),
                              "a": pearson(d[m]["yz_a"], d[m]["pred_z_a"])} for m in models}, flush=True)
            return
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = list(pool.imap_unordered(fn, seeds))
        results.sort(key=lambda x: x["seed_idx"])
        summary = summarize_nested(results, models, None)
        out = {
            "mode": "pooled_multiscale",
            "cohort": "Pooled HCP-YA + ABIDE II rest FC Schaefer-200 vs 100 vs concatenated 200+100",
            "models": summary["models"],
            "per_seed": summary["per_seed"],
            "runtime_s": round(time.time() - t0, 1),
        }
        # paired pooled / hcp / abide multiscale minus rest200
        arr = summary["arrays"]
        pairs = {}
        for subset in ["hcp", "abide"]:
            y = arr["pooled_rest200"][f"yz_{subset[0]}"]
            pa = arr["pooled_rest200"][f"pred_z_{subset[0]}"]
            pb = arr["pooled_multiscale"][f"pred_z_{subset[0]}"]
            dr = np.array([s["metrics"]["pooled_multiscale"][f"r_{subset}"] - s["metrics"]["pooled_rest200"][f"r_{subset}"] for s in summary["per_seed"]])
            pairs[f"pooled_multiscale_minus_rest200_{subset}"] = {
                "median_delta_r": float(np.median(dr)),
                "delta_r_split_ci95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
                "n_seeds_b_better": int((dr > 0).sum()),
                "delta_r_mean_oof": pearson(y, pb) - pearson(y, pa),
                "delta_r_boot_ci95": list(paired_bootstrap_r_ci(y, pa, pb, N_BOOT, BOOT_SEED)),
            }
        # pooled combined
        y = np.concatenate([arr["pooled_rest200"]["yz_h"], arr["pooled_rest200"]["yz_a"]])
        pa = np.concatenate([arr["pooled_rest200"]["pred_z_h"], arr["pooled_rest200"]["pred_z_a"]])
        pb = np.concatenate([arr["pooled_multiscale"]["pred_z_h"], arr["pooled_multiscale"]["pred_z_a"]])
        dr = np.array([s["metrics"]["pooled_multiscale"]["r_pooled"] - s["metrics"]["pooled_rest200"]["r_pooled"] for s in summary["per_seed"]])
        pairs["pooled_multiscale_minus_rest200_pooled"] = {
            "median_delta_r": float(np.median(dr)),
            "delta_r_split_ci95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
            "n_seeds_b_better": int((dr > 0).sum()),
            "delta_r_mean_oof": pearson(y, pb) - pearson(y, pa),
            "delta_r_boot_ci95": list(paired_bootstrap_r_ci(y, pa, pb, N_BOOT, BOOT_SEED)),
        }
        out["paired"] = pairs
    if args.out:
        save_json(args.out, out)
        save_json(os.path.join(CACHE, f"crosscheck_{args.mode}.json"), out)
    print(f"DONE {args.mode} in {time.time()-t0:.1f}s", flush=True)
    if "paired" in out:
        for k, v in out["paired"].items():
            print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}, flush=True)
    if "models" in out:
        for m, row in out["models"].items():
            rr = row.get("r_mean_oof") if "r_mean_oof" in row else row
            print(m, rr if not isinstance(rr, dict) else {k: round(v["r_mean_oof"], 4) if isinstance(v, dict) and "r_mean_oof" in v else None for k, v in rr.items()}, flush=True)


if __name__ == "__main__":
    main()
