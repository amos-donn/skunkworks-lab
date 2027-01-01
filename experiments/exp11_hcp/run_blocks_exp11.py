"""Experiment 11 non-task blocks at the best Schaefer resolution.

Blocks:
  - 7 task activation blocks (same task contrasts and contrasts as Exp 10)
  - structural: cortical thickness, surface area, T1w/T2w myelin, 17
    FreeSurfer subcortical volumes (all at the chosen Schaefer resolution)
  - diffusion connectivity: Rosen & Halgren (2021) individual streamline-count
    connectomes aggregated to the chosen Schaefer resolution

Cohort: all-7-task complete subjects that also have a diffusion connectome
(n=954 of the 960 all-task-complete subjects; 990/996 of the full cohort have
diffusion). Every model uses the same rows and covariates (age, sex, seven
task-motion relative-RMS values), so paired differences isolate the blocks.

The runner shares per-block Gram matrices across models within an outer fold.
This is mathematically identical to fitting one ridge on the concatenated,
row-z-scored blocks: each block is residualised on the outer-training
covariates, standardised inside the outer-training fold, and the ridge Gram is
the sum of block Grams. Inner 4-fold subject-unique CV chooses alpha from the
fixed 0.01..100000 grid strictly inside each outer-training fold.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.model_selection import GroupKFold

from exp11_common import ALPHAS, EXP8_DIR, EXP10_DIR, EXP11_DIR, FAMILY_SOURCE, INNER, RES, TASKS, load_task_base
from exp8_common import SEED, make_subject_folds, metrics_from_oof, summarize_reps
from run_model_exp8 import zscore_inplace
from exp9_common import family_batch_summary, load_family_batches, make_family_folds

STRUCT = ["thickness", "area", "myelin", "subcortical"]

MODELS = {
    "task_stack": TASKS,
    "thickness": ["thickness"],
    "area": ["area"],
    "myelin": ["myelin"],
    "subcortical": ["subcortical"],
    "struct_all": STRUCT,
    "diffusion": ["diffusion"],
    "task_plus_thickness": TASKS + ["thickness"],
    "task_plus_area": TASKS + ["area"],
    "task_plus_myelin": TASKS + ["myelin"],
    "task_plus_subcortical": TASKS + ["subcortical"],
    "task_plus_struct": TASKS + STRUCT,
    "task_plus_diffusion": TASKS + ["diffusion"],
    "task_plus_all_non_task": TASKS + STRUCT + ["diffusion"],
    "lobo_thickness": TASKS + ["area", "myelin", "subcortical", "diffusion"],
    "lobo_area": TASKS + ["thickness", "myelin", "subcortical", "diffusion"],
    "lobo_myelin": TASKS + ["thickness", "area", "subcortical", "diffusion"],
    "lobo_subcortical": TASKS + ["thickness", "area", "myelin", "diffusion"],
    "lobo_diffusion": TASKS + STRUCT,
}
MODEL_DESCRIPTIONS = {
    "task_stack": "all 7 HCP task activation blocks, ridge on concatenated features (baseline on the diffusion-available all-task cohort)",
    "thickness": "cortical thickness alone",
    "area": "midthickness surface area alone",
    "myelin": "T1w/T2w myelin alone",
    "subcortical": "17 FreeSurfer aseg subcortical volumes alone",
    "struct_all": "structural MRI alone: thickness + area + myelin + subcortical",
    "diffusion": "diffusion streamline-count connectivity alone (log1p upper-triangle edges, native Glasser-360 release)",
    "task_plus_thickness": "all 7 task blocks + cortical thickness",
    "task_plus_area": "all 7 task blocks + surface area",
    "task_plus_myelin": "all 7 task blocks + myelin",
    "task_plus_subcortical": "all 7 task blocks + subcortical volumes",
    "task_plus_struct": "all 7 task blocks + all four structural blocks",
    "task_plus_diffusion": "all 7 task blocks + diffusion connectivity",
    "task_plus_all_non_task": "all 7 task blocks + all four structural blocks + diffusion connectivity",
    "lobo_thickness": "full task + structural + diffusion stack without cortical thickness",
    "lobo_area": "full task + structural + diffusion stack without surface area",
    "lobo_myelin": "full task + structural + diffusion stack without myelin",
    "lobo_subcortical": "full task + structural + diffusion stack without subcortical volumes",
    "lobo_diffusion": "full task + structural + diffusion stack without diffusion connectivity (same block set as task_plus_struct)",
}


def prepare_outer(cov, y, subjects, tr, te):
    cov_tr = cov[tr].copy()
    cov_te = cov[te].copy()
    for j in range(cov_tr.shape[1]):
        med = np.nanmedian(cov_tr[:, j])
        if not np.isfinite(med):
            med = 0.0
        cov_tr[np.isnan(cov_tr[:, j]), j] = med
        cov_te[np.isnan(cov_te[:, j]), j] = med
    mu_c = cov_tr.mean(0)
    sd_c = cov_tr.std(0)
    sd_c[sd_c < 1e-10] = 1.0
    Dtr = np.column_stack([np.ones(len(tr)), (cov_tr - mu_c) / sd_c])
    Dte = np.column_stack([np.ones(len(te)), (cov_te - mu_c) / sd_c])
    ytr = y[tr]
    by = np.linalg.lstsq(Dtr, ytr, rcond=None)[0]
    yres = ytr - Dtr @ by
    inner = list(GroupKFold(n_splits=INNER).split(np.zeros(len(tr)), yres, groups=subjects[tr]))
    return Dtr, Dte, by, yres, inner


def block_gram(Xz, tr, te, pinv, Dtr32, Dte32):
    Xtr = np.asarray(Xz[tr], dtype=np.float32)
    Xte = np.asarray(Xz[te], dtype=np.float32)
    B = pinv @ Xtr
    Xtr -= Dtr32 @ B
    Xte -= Dte32 @ B
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    Xtr -= mu
    Xtr /= sd
    Xte -= mu
    Xte /= sd
    G = (Xtr @ Xtr.T).astype(np.float64)
    K = (Xte @ Xtr.T).astype(np.float64)
    return G, K


def fit_from_gram(G, K, Dtr, Dte, by, yres, inner):
    G = 0.5 * (G + G.T)
    preds = np.zeros((len(yres), len(ALPHAS)), dtype=np.float64)
    for itr, ite in inner:
        G_II = G[np.ix_(itr, itr)]
        G_JI = G[np.ix_(ite, itr)]
        GramA = G_II - G_II.mean(0)[None, :] - G_II.mean(1)[:, None] + G_II.mean()
        GramA = 0.5 * (GramA + GramA.T)
        Cross = G_JI - G_JI.mean(0)[None, :] - G_JI.mean(1)[:, None] + G_JI.mean()
        b = yres[itr]
        ym = float(b.mean())
        bc = b - ym
        lam, V = np.linalg.eigh(GramA)
        lam = np.maximum(lam, 0.0)
        proj = V.T @ bc
        C = Cross @ V
        preds[ite, :] = ym + C @ (proj[:, None] / (lam[:, None] + ALPHAS[None, :]))
    mses = np.mean((preds - yres[:, None]) ** 2, axis=0)
    j = int(np.argmin(mses))
    best_a = float(ALPHAS[j])
    coef = np.linalg.solve(G + best_a * np.eye(len(yres)), yres)
    cov_tr_part = Dtr @ by
    cov_te_part = Dte @ by
    pred_te = K @ coef + cov_te_part
    return best_a, pred_te


def load_blocks(res: int):
    rows, subjects, y, age, sex, ok, motion = load_task_base()
    diff_ok = np.load(os.path.join(EXP11_DIR, "diff_ok.npy")).astype(bool)
    idx = np.where(np.all(ok, axis=1) & diff_ok)[0]
    n = len(idx)
    subj = subjects[idx]
    yy = y[idx]
    cov = np.column_stack([age[idx], sex[idx]] + [motion[idx, TASKS.index(t)] for t in TASKS])
    cov_names = ["age", "sex"] + [f"motion_{t}" for t in TASKS]

    Xtask = np.load(os.path.join(EXP11_DIR, f"X_tasks_schaefer{res}.npy"))
    dstruct = np.load(os.path.join(EXP11_DIR, f"X_struct_schaefer{res}.npz"))
    # The only open individual diffusion connectome with near-complete cohort
    # coverage is distributed natively in Glasser-360 (Rosen & Halgren 2021);
    # no individual Schaefer-1000 connectome exists in the public release.
    Xdiff_all = np.load(os.path.join(EXP11_DIR, "X_diff_glasser360.npy"))
    diff_ci = np.load(os.path.join(EXP11_DIR, "diff_cohort_index.npy"))
    pos = np.searchsorted(diff_ci, idx)
    if not np.array_equal(diff_ci[pos], idx):
        raise RuntimeError("diffusion cohort index mismatch")
    Xdiff = np.array(Xdiff_all[pos], dtype=np.float32)

    blocks = {}
    for ti, t in enumerate(TASKS):
        b = np.array(Xtask[idx, ti, :], dtype=np.float32)
        zscore_inplace(b)
        blocks[t] = b
    for name in ["thickness", "area", "myelin", "subcortical"]:
        b = np.array(dstruct[name][idx, :], dtype=np.float32)
        zscore_inplace(b)
        blocks[name] = b
    zscore_inplace(Xdiff)
    blocks["diffusion"] = Xdiff
    p_counts = {k: int(v.shape[1]) for k, v in blocks.items()}
    if not all(np.isfinite(v).all() for v in blocks.values()):
        raise RuntimeError("non-finite block features")
    return {
        "rows": rows,
        "idx": idx,
        "subjects": subj,
        "y": yy,
        "cov": cov,
        "cov_names": cov_names,
        "blocks": blocks,
        "p_counts": p_counts,
        "n": n,
        "res": res,
    }


def run_cv(data, cv: str, models: list[str], reps: int, seed: int, batch_map):
    n = data["n"]
    subjects = data["subjects"]
    y = data["y"]
    cov = data["cov"]
    blocks = data["blocks"]
    if cv == "subject":
        cv_tag = "subject"
        splits = [make_subject_folds(n, seed + 1000 * rep, 10) for rep in range(reps)]
        outer_cv = "subject_unique_10fold"
        outer_cv_desc = f"{reps} random subject-unique 10-fold partitions"
        batch_summary = None
        family_source = None
    else:
        cv_tag = "family10"
        batch_summary = family_batch_summary(subjects, batch_map)
        splits = [make_family_folds(subjects, batch_map, seed + 1000 * rep, 10) for rep in range(reps)]
        outer_cv = "family_batch_grouped_10fold"
        outer_cv_desc = f"{reps} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)"
        family_source = FAMILY_SOURCE
    # Deduplicate block combinations so aliases (e.g., task_plus_struct == lobo_diffusion) compute once.
    combo_to_key = {}
    key_to_combo = {}
    key_to_models = {}
    for m in models:
        combo = tuple(sorted(MODELS[m], key=lambda x: list(blocks).index(x)))
        if combo not in combo_to_key:
            combo_to_key[combo] = f"m{len(combo_to_key)}"
            key_to_combo[combo_to_key[combo]] = combo
            key_to_models[combo_to_key[combo]] = []
        key_to_models[combo_to_key[combo]].append(m)
    block_union = sorted({b for combo in key_to_combo.values() for b in combo}, key=lambda x: list(blocks).index(x))
    print(f"blocks cv={cv} n={n} p={ {k: data['p_counts'][k] for k in block_union} } models={len(models)} combos={len(key_to_combo)}", flush=True)
    oof = {k: np.full((reps, n), np.nan) for k in key_to_combo}
    rep_metrics = {k: [] for k in key_to_combo}
    t0 = time.time()
    for rep in range(reps):
        tr0 = time.time()
        folds = splits[rep]
        thresholds = np.zeros(n)
        fold_alphas = {k: [] for k in key_to_combo}
        rep_oof = {k: np.full(n, np.nan) for k in key_to_combo}
        for fold_i, te in enumerate(folds):
            mask = np.zeros(n, dtype=bool)
            mask[te] = True
            tr = np.where(~mask)[0]
            Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
            pinv = np.linalg.pinv(Dtr).astype(np.float32)
            Dtr32 = Dtr.astype(np.float32)
            Dte32 = Dte.astype(np.float32)
            Gmap = {}
            Kmap = {}
            for bname in block_union:
                G, K = block_gram(blocks[bname], tr, te, pinv, Dtr32, Dte32)
                Gmap[bname] = G
                Kmap[bname] = K
            for key, combo in key_to_combo.items():
                Gtot = sum(Gmap[b] for b in combo)
                Ktot = sum(Kmap[b] for b in combo)
                a, pte = fit_from_gram(Gtot, Ktot, Dtr, Dte, by, yres, inner)
                rep_oof[key][te] = pte
                fold_alphas[key].append(a)
            thresholds[te] = float(np.median(y[tr]))
        for key in key_to_combo:
            if np.isnan(rep_oof[key]).any():
                raise RuntimeError(f"NaN OOF for {key}")
            mm = metrics_from_oof(rep_oof[key], y, thresholds)
            mm["rep"] = rep
            mm["alphas"] = fold_alphas[key]
            oof[key][rep] = rep_oof[key]
            rep_metrics[key].append(mm)
        print(
            f"[{cv}] rep {rep+1:02d}/{reps} " + " ".join(f"{k}={rep_metrics[k][-1]['r']:.4f}" for k in list(key_to_combo)[:6]) + f" ({time.time()-tr0:.1f}s)",
            flush=True,
        )
    # Summarize.
    models_out = {}
    for key, mods in key_to_models.items():
        summary = summarize_reps(rep_metrics[key], n, sum(data["p_counts"][b] for b in key_to_combo[key]), reps)
        rvals = np.array([m["r"] for m in rep_metrics[key]], dtype=float)
        summary["r"]["ci95_low"] = round(float(np.percentile(rvals, 2.5)), 6)
        summary["r"]["ci95_high"] = round(float(np.percentile(rvals, 97.5)), 6)
        summary["runtime_s"] = round(time.time() - t0, 1)
        for m in mods:
            blocks_m = list(MODELS[m])
            entry = {
                "meta": {
                    "method": "ridge_concat",
                    "description": MODEL_DESCRIPTIONS[m],
                    "blocks": blocks_m,
                    "n_features": int(sum(data["p_counts"][b] for b in blocks_m)),
                },
                "summary": summary,
                "replicates": rep_metrics[key],
            }
            models_out[m] = entry
    meta = {
        "experiment": "Exp 11 - Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness",
        "atlas": f"schaefer{data['res']}",
        "resolution": data["res"],
        "cv": cv,
        "outer_cv": outer_cv,
        "outer_cv_description": outer_cv_desc,
        "seed": seed,
        "n": n,
        "subset": "all_task_common_diffusion_available",
        "subset_rule": (
            "All 960 subjects complete across all 7 task families, restricted to the 954 with a matched "
            "Rosen & Halgren diffusion connectome (990/996 of the full cohort matched)."
        ),
        "covariates": data["cov_names"],
        "target": "CogTotalComp_AgeAdj",
        "alphas": [float(a) for a in ALPHAS],
        "alpha_tuning": "inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000",
        "feature_blocks": data["p_counts"],
        "block_notes": {
            "structural": "Thickness, MyelinMap_BC_MSMAll dscalars and midthickness surface area at the Schaefer resolution; 17 FreeSurfer aseg subcortical volumes; same HCP open-release inputs as Experiment 8.",
            "diffusion": "Rosen & Halgren (2021) individual raw streamline counts (Zenodo 4060485, CC BY 4.0), symmetrised, log1p, strict upper-triangle edges in their native Glasser-360 parcel order. No open individual Schaefer-1000 diffusion connectome exists, so the diffusion feature block is Glasser-360 while task and structural feature blocks use the best Schaefer resolution; blocks are z-scored separately and concatenated.",
            "scaling": "Each block is z-scored within subject (row-wise) before modelling; covariates are identical across every model on the n=954 cohort.",
        },
        "family_grouping_source": family_source,
        "family_batch_summary": batch_summary,
        "per_subject_block_zscore_note": "Each feature block is z-scored within each subject (row-wise) before modelling; this is independent of n.",
    }
    return {"meta": meta, "models": models_out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, required=True)
    ap.add_argument("--cv", required=True, choices=["family10", "subject", "both"])
    ap.add_argument("--models", default="all", help="comma-separated model names or 'all'")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default=str(RES))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    models = list(MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m}")
    data = load_blocks(args.res)
    batch_map = load_family_batches()
    cvs = ["family10", "subject"] if args.cv == "both" else [args.cv]
    for cv in cvs:
        suffix = f"exp11_blocks_n{data['n']}_{cv}"
        if args.tag:
            suffix += f"_{args.tag}"
        out_path = os.path.join(args.out_dir, suffix + ".json")
        if os.path.exists(out_path) and not args.force:
            print("exists, skipping", out_path, flush=True)
            continue
        res = run_cv(data, cv, models, args.reps, args.seed, batch_map)
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=2)
        os.replace(tmp, out_path)
        for m in models:
            s = res["models"][m]["summary"]
            print(
                f"SUMMARY {cv} {m}: n={s['n']} p={s['n_features']} r={s['r']['median']:.4f} "
                f"[{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} "
                f"mae={s['mae']['median']:.2f} hi/lo={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}%",
                flush=True,
            )
        print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
