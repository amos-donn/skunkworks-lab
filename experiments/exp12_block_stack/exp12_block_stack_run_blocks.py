"""Experiment 12 part 1: block-weighted stacking and block-specific shrinkage.

Cohort: n=954 all-7-task-complete subjects with a matched diffusion connectome.
All rest connectomes are available for these 954 subjects.
Blocks (each row-z-scored within subject before modelling):
  task        7 task activation blocks at Schaefer-1000 (6,986 features)
  structural  thickness + area + myelin + subcortical at Schaefer-1000 (3,011)
  diffusion   Rosen & Halgren Glasser-360 streamline counts (64,620 edges)
  rest        HCP-YA rest FC, Glasser-360 (64,620 edges)

Models:
  - plain concat: one ridge on summed block Gram matrices, single shared alpha
  - block-specific alpha shrinkage: each block has its own ridge alpha, chosen
    jointly on the inner 4-fold subject-unique CV inside each outer-train fold
  - block-weighted linear stack: base per-block ridge scores (alpha tuned on
    inner CV), combination weights + intercept learned by OLS on inner-OOF scores
  - block-weighted NNLS stack: same base scores, nonnegative weights + intercept

Outer CV: 20 family-batch-grouped 10-fold split designs (seeds 20261231+1000*rep).
Only aggregate split-level metrics and alpha/weight summaries are saved in git.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np

from exp12_block_stack_common import (
    ALPHAS,
    EXP8_DIR,
    EXP10_DIR,
    EXP11_DIR,
    FAMILY_SOURCE,
    RES,
    SEED,
    TASKS,
    block_gram,
    choose_block_alphas,
    fit_gram_all,
    fit_stack_linear,
    fit_stack_nnls,
    load_task_base,
    make_family_folds,
    make_subject_folds,
    family_batch_summary,
    load_family_batches,
    metrics_from_oof,
    paired_compare,
    prepare_outer,
    stat_summary,
    summarize_model,
    zscore_inplace,
)

CONCAT_MODELS = {
    "task_baseline": ("task",),
    "plain_concat_task_struct": ("task", "structural"),
    "plain_concat_task_diffusion": ("task", "diffusion"),
    "plain_concat_task_struct_diffusion": ("task", "structural", "diffusion"),
    "plain_concat_task_rest": ("task", "rest"),
    "plain_concat_task_struct_diffusion_rest": ("task", "structural", "diffusion", "rest"),
}
BLOCK_ALPHA_MODELS = {
    "block_alpha_task_diffusion": ("task", "diffusion"),
    "block_alpha_task_struct": ("task", "structural"),
    "block_alpha_task_rest": ("task", "rest"),
    "block_alpha_task_struct_diffusion": ("task", "structural", "diffusion"),
    "block_alpha_task_struct_diffusion_rest": ("task", "structural", "diffusion", "rest"),
}
STACK_MODELS = {
    "stack_linear_task_struct_diffusion": ("task", "structural", "diffusion"),
    "stack_linear_task_struct_diffusion_rest": ("task", "structural", "diffusion", "rest"),
    "stack_nnls_task_struct_diffusion": ("task", "structural", "diffusion"),
    "stack_nnls_task_struct_diffusion_rest": ("task", "structural", "diffusion", "rest"),
}
ALL_MODELS = {**CONCAT_MODELS, **BLOCK_ALPHA_MODELS, **STACK_MODELS}

MODEL_DESCRIPTIONS = {
    "task_baseline": "All 7 task activation blocks at Schaefer-1000, single ridge on concatenated features (n=954 baseline)",
    "plain_concat_task_struct": "Plain concat: task + structural, one shared ridge alpha",
    "plain_concat_task_diffusion": "Plain concat: task + diffusion, one shared ridge alpha",
    "plain_concat_task_struct_diffusion": "Plain concat: task + structural + diffusion (same block set as Exp11 task+all non-task)",
    "plain_concat_task_rest": "Plain concat: task + rest FC, one shared ridge alpha",
    "plain_concat_task_struct_diffusion_rest": "Plain concat: task + structural + diffusion + rest, one shared ridge alpha",
    "block_alpha_task_diffusion": "Block-specific ridge shrinkage alphas: task and diffusion each get their own alpha, tuned jointly on inner folds",
    "block_alpha_task_struct": "Block-specific ridge shrinkage alphas: task and structural each get their own alpha, tuned jointly on inner folds",
    "block_alpha_task_rest": "Block-specific ridge shrinkage alphas: task and rest each get their own alpha, tuned jointly on inner folds",
    "block_alpha_task_struct_diffusion": "Block-specific ridge shrinkage alphas: task, structural and diffusion each get their own alpha, tuned jointly on inner folds",
    "block_alpha_task_struct_diffusion_rest": "Block-specific ridge shrinkage alphas: task, structural, diffusion and rest each get their own alpha, tuned jointly on inner folds",
    "stack_linear_task_struct_diffusion": "Block-weighted linear stack of per-block ridge scores (task, structural, diffusion): unconstrained OLS weights + intercept learned on inner-OOF scores",
    "stack_linear_task_struct_diffusion_rest": "Block-weighted linear stack of per-block ridge scores (task, structural, diffusion, rest): unconstrained OLS weights + intercept learned on inner-OOF scores",
    "stack_nnls_task_struct_diffusion": "Block-weighted NNLS stack of per-block ridge scores (task, structural, diffusion): nonnegative weights + intercept learned on inner-OOF scores",
    "stack_nnls_task_struct_diffusion_rest": "Block-weighted NNLS stack of per-block ridge scores (task, structural, diffusion, rest): nonnegative weights + intercept learned on inner-OOF scores",
}

_G = {}


def load_blocks_data():
    rows, subjects, y, age, sex, ok, motion = load_task_base()
    diff_ok = np.load(os.path.join(EXP11_DIR, "diff_ok.npy")).astype(bool)
    idx = np.where(np.all(ok, axis=1) & diff_ok)[0]
    n = len(idx)
    subj = subjects[idx]
    yy = y[idx]
    cov = np.column_stack([age[idx], sex[idx]] + [motion[idx, TASKS.index(t)] for t in TASKS])
    cov_names = ["age", "sex"] + [f"motion_{t}" for t in TASKS]

    Xtask = np.load(os.path.join(EXP11_DIR, "X_tasks_schaefer1000.npy"))
    task_parts = []
    task_p_counts = []
    for ti, t in enumerate(TASKS):
        b = np.array(Xtask[idx, ti, :], dtype=np.float32)
        zscore_inplace(b)
        task_parts.append(b)
        task_p_counts.append(int(b.shape[1]))
    task = np.concatenate(task_parts, axis=1)
    del task_parts

    dstruct = np.load(os.path.join(EXP11_DIR, "X_struct_schaefer1000.npz"))
    struct_parts = []
    struct_p_counts = {}
    for name in ["thickness", "area", "myelin", "subcortical"]:
        b = np.array(dstruct[name][idx, :], dtype=np.float32)
        zscore_inplace(b)
        struct_parts.append(b)
        struct_p_counts[name] = int(b.shape[1])
    struct = np.concatenate(struct_parts, axis=1)
    del struct_parts

    Xdiff_all = np.load(os.path.join(EXP11_DIR, "X_diff_glasser360.npy"))
    diff_ci = np.load(os.path.join(EXP11_DIR, "diff_cohort_index.npy"))
    pos = np.searchsorted(diff_ci, idx)
    if not np.array_equal(diff_ci[pos], idx):
        raise RuntimeError("diffusion cohort index mismatch")
    diff = np.array(Xdiff_all[pos], dtype=np.float32)
    del Xdiff_all
    zscore_inplace(diff)

    rest_all = np.load(os.path.join(EXP8_DIR, "X_rest_fc.npy"), mmap_mode="r")
    rest = np.array(rest_all[idx], dtype=np.float32)
    zscore_inplace(rest)

    blocks = {"task": task, "structural": struct, "diffusion": diff, "rest": rest}
    p_counts = {
        "task": int(task.shape[1]),
        "structural": int(struct.shape[1]),
        "diffusion": int(diff.shape[1]),
        "rest": int(rest.shape[1]),
    }
    if not all(np.isfinite(v).all() for v in blocks.values()):
        raise RuntimeError("non-finite block features")
    if n != 954:
        raise RuntimeError(f"expected n=954, got {n}")
    return {
        "rows": rows,
        "idx": idx,
        "subjects": subj,
        "y": yy,
        "cov": cov,
        "cov_names": cov_names,
        "blocks": blocks,
        "p_counts": p_counts,
        "task_p_counts": dict(zip(TASKS, task_p_counts)),
        "struct_p_counts": struct_p_counts,
        "n": n,
    }


def _sum_by_combo(Gmap, Kmap, combo):
    G = Gmap[combo[0]].copy()
    K = Kmap[combo[0]].copy()
    for b in combo[1:]:
        G += Gmap[b]
        K += Kmap[b]
    return G, K


def run_one_rep(rep: int):
    data = _G["data"]
    folds = _G["splits"][rep]
    n = data["n"]
    subjects = data["subjects"]
    y = data["y"]
    cov = data["cov"]
    blocks = data["blocks"]
    block_names = ["task", "structural", "diffusion", "rest"]
    oof = {m: np.full(n, np.nan) for m in ALL_MODELS}
    alpha_folds = {m: [] for m in CONCAT_MODELS}
    block_alpha_folds = {m: {b: [] for b in ALL_MODELS[m]} for m in BLOCK_ALPHA_MODELS}
    weight_folds = {m: [] for m in STACK_MODELS}
    thresholds = np.zeros(n)
    t0 = time.time()
    for te in folds:
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)
        cov_tr_part = Dtr @ by
        cov_te_part = Dte @ by
        pinv = np.linalg.pinv(Dtr).astype(np.float32)
        Dtr32 = Dtr.astype(np.float32)
        Dte32 = Dte.astype(np.float32)

        Gmap = {}
        Kmap = {}
        for bname in block_names:
            Gmap[bname], Kmap[bname] = block_gram(blocks[bname], tr, te, pinv, Dtr32, Dte32)
        fits = {bname: fit_gram_all(Gmap[bname], Kmap[bname], yres, inner) for bname in block_names}

        for m in CONCAT_MODELS:
            G, K = _sum_by_combo(Gmap, Kmap, CONCAT_MODELS[m])
            fit = fit_gram_all(G, K, yres, inner)
            oof[m][te] = fit["te_centered"][:, fit["best_j"]] + cov_te_part
            alpha_folds[m].append(fit["best_alpha"])

        for m in BLOCK_ALPHA_MODELS:
            combo = BLOCK_ALPHA_MODELS[m]
            idxs, _ = choose_block_alphas(
                [fits[b]["inner_centered"] for b in combo],
                fits[combo[0]]["inner_offset"],
                yres,
            )
            pred = cov_te_part.copy()
            for b, j in zip(combo, idxs):
                pred = pred + fits[b]["te_centered"][:, j]
                block_alpha_folds[m][b].append(float(ALPHAS[j]))
            oof[m][te] = pred

        for m in STACK_MODELS:
            combo = STACK_MODELS[m]
            P_in = np.column_stack([
                fits[b]["inner_centered"][:, fits[b]["best_j"]] + fits[b]["inner_offset"] + cov_tr_part
                for b in combo
            ])
            P_te = np.column_stack([
                fits[b]["te_centered"][:, fits[b]["best_j"]] + cov_te_part
                for b in combo
            ])
            if m.startswith("stack_linear"):
                pred, w, b0 = fit_stack_linear(P_in, y[tr], P_te)
            else:
                pred, w, b0 = fit_stack_nnls(P_in, y[tr], P_te)
            oof[m][te] = pred
            weight_folds[m].append({
                "weights": [float(x) for x in w],
                "intercept": float(b0),
                "base_alphas": {b: fits[b]["best_alpha"] for b in combo},
            })
        thresholds[te] = float(np.median(y[tr]))

    metrics = {}
    for m in ALL_MODELS:
        if np.isnan(oof[m]).any():
            raise RuntimeError(f"NaN OOF for {m}")
        mm = metrics_from_oof(oof[m], y, thresholds)
        mm["rep"] = rep
        metrics[m] = mm
    print(f"[blocks] rep {rep+1:02d}/{len(_G['splits'])} done in {time.time()-t0:.1f}s", flush=True)
    return {
        "rep": rep,
        "metrics": metrics,
        "alpha_folds": alpha_folds,
        "block_alpha_folds": block_alpha_folds,
        "weight_folds": weight_folds,
    }


def _alpha_summary_from_lists(vals):
    if not vals:
        return {}
    counts = Counter(float(v) for v in vals)
    mode_val, mode_n = counts.most_common(1)[0]
    return {
        "n_folds": len(vals),
        "median": round(float(np.median(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
        "most_common": mode_val,
        "most_common_fraction": round(mode_n / len(vals), 3),
        "counts": {str(k): int(counts[k]) for k in sorted(counts)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(RES / "exp12_block_stack_blocks.json"))
    ap.add_argument("--dry-run-one-rep", action="store_true")
    args = ap.parse_args()

    data = load_blocks_data()
    batch_map = load_family_batches()
    # Family-batch folds for the headline; seeds follow Experiment 11 exactly.
    splits = [make_family_folds(data["subjects"], batch_map, SEED + 1000 * r, 10) for r in range(args.reps)]
    _G["data"] = data
    _G["splits"] = splits
    print(
        f"blocks n={data['n']} features={data['p_counts']} tasks={data['task_p_counts']} "
        f"struct={data['struct_p_counts']} reps={args.reps} workers={args.workers}",
        flush=True,
    )
    t0 = time.time()
    if args.dry_run_one_rep:
        results = [run_one_rep(0)]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = []
            for r in pool.imap_unordered(run_one_rep, list(range(args.reps))):
                results.append(r)
                print(f"  collected rep {r['rep']+1}/{args.reps} ({time.time()-t0:.1f}s elapsed)", flush=True)
    results.sort(key=lambda x: x["rep"])
    n_reps = len(results)

    models_out = {}
    for m in ALL_MODELS:
        reps_m = [r["metrics"][m] for r in results]
        combo = ALL_MODELS[m]
        n_features = int(sum(data["p_counts"][b] for b in combo))
        summary = summarize_model(reps_m, data["n"], n_features, n_reps, time.time() - t0)
        entry = {
            "meta": {
                "model": m,
                "description": MODEL_DESCRIPTIONS[m],
                "blocks": list(combo),
                "n_features": n_features,
                "n_base_scores": len(combo) if m in STACK_MODELS else None,
                "method": (
                    "plain_concat" if m in CONCAT_MODELS else
                    "block_specific_alpha" if m in BLOCK_ALPHA_MODELS else
                    ("stack_linear" if m.startswith("stack_linear") else "stack_nnls")
                ),
            },
            "summary": summary,
            "replicates": reps_m,
        }
        if m in CONCAT_MODELS:
            vals = []
            for r in results:
                vals.extend(r["alpha_folds"][m])
            entry["alpha_summary"] = _alpha_summary_from_lists(vals)
        elif m in BLOCK_ALPHA_MODELS:
            entry["alpha_summary"] = {
                b: _alpha_summary_from_lists([v for r in results for v in r["block_alpha_folds"][m][b]])
                for b in combo
            }
        else:
            wf = [x for r in results for x in r["weight_folds"][m]]
            entry["weight_summary"] = {
                "blocks": list(combo),
                "weights": {
                    b: stat_summary([x["weights"][i] for x in wf]) for i, b in enumerate(combo)
                },
                "intercept": stat_summary([x["intercept"] for x in wf]),
                "base_alpha": {
                    b: _alpha_summary_from_lists([x["base_alphas"][b] for x in wf]) for b in combo
                },
                "n_fold_fits": len(wf),
            }
        models_out[m] = entry

    task_entry = models_out["task_baseline"]
    paired = {}
    for m in ALL_MODELS:
        if m == "task_baseline":
            continue
        c = paired_compare(task_entry, models_out[m], f"{m} - task_baseline")
        if c:
            paired[m] = c

    meta = {
        "experiment": "Experiment 12 part 1 - block-weighted stacking and block-specific ridge shrinkage",
        "atlas": "schaefer1000_task_struct; glasser360_diffusion_rest",
        "cv": "family10",
        "outer_cv": "family_batch_grouped_10fold",
        "outer_cv_description": f"{n_reps} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)",
        "seed": SEED,
        "n": data["n"],
        "n_reps": n_reps,
        "target": "CogTotalComp_AgeAdj",
        "subset": "all_task_common_diffusion_available",
        "subset_rule": (
            "All 960 subjects complete across all 7 task families, restricted to the 954 with a matched "
            "Rosen & Halgren diffusion connectome. All 954 have rest FC in the 996-subject Exp8 cohort."
        ),
        "covariates": data["cov_names"],
        "covariate_note": "Identical covariates (age, sex, seven task-motion relative-RMS values) across all models so paired differences isolate blocks; rest motion is not added, keeping the task baseline at the pre-registered .6434 reference.",
        "feature_blocks": data["p_counts"],
        "task_features": data["task_p_counts"],
        "structural_features": data["struct_p_counts"],
        "alphas": [float(a) for a in ALPHAS],
        "alpha_tuning": "inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000; block-specific alpha models choose one alpha per block jointly on the same inner folds",
        "scaling": "Each block is row-z-scored within each subject before modelling; inside each outer-training fold features are residualised on covariates and column-standardised. Rest and diffusion blocks are native Glasser-360; task and structural blocks are Schaefer-1000 (998 populated parcels).",
        "diffusion_note": "Diffusion and rest blocks are Glasser-360 native (64,620 edges each); no individual Schaefer-1000 diffusion/rest connectome exists in the open release.",
        "rest_note": "Rest FC is the mean Fisher-z Pearson correlations over four cleaned MSMAll rest runs (Glasser-360); all 954 subjects have rest data.",
        "leakage_note": "Outer-test subjects never enter scaling, covariate fits, block alpha tuning, base block alpha tuning or stack weights. Stack base ridge alpha is tuned on inner 4-fold subject-unique CV; stack weights and block-specific alphas are learned on inner-OOF predictions inside each outer-training fold.",
        "family_grouping_source": FAMILY_SOURCE,
        "family_batch_summary": family_batch_summary(data["subjects"], batch_map),
        "reference_task_baseline_family10_r": 0.6434,
        "reference_note": "The .6434 reference is the Experiment 11 n=954 task_stack family10 median; task_baseline is recomputed here on the same folds and is the paired comparator.",
        "paired_vs_task_baseline": paired,
        "runtime_s": round(time.time() - t0, 1),
    }
    out = {"meta": meta, "models": models_out}
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    print(f"wrote {args.out} in {meta['runtime_s']}s", flush=True)
    for m in ALL_MODELS:
        s = models_out[m]["summary"]
        pcmp = paired.get(m)
        d = f" delta={pcmp['median_delta_r_b_minus_a']:+.4f} [{pcmp['delta_r_ci95'][0]:+.4f},{pcmp['delta_r_ci95'][1]:+.4f}] {pcmp['n_reps_b_better_r']}/20" if pcmp else ""
        print(f"SUMMARY {m}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f}{d}", flush=True)


if __name__ == "__main__":
    main()
