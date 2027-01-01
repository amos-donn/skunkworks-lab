#!/usr/bin/env python3
"""Experiment 13: Experiment 12 protocol on exact S3 hp2000_clean rest FC.

Same 960 subjects, same task stack, same structural block, same 20
family-batch-grouped 10-fold split designs and seeds as Experiment 12.
Only the resting-state block changes: extracted straight from HCP S3 with the
Experiment 11 pipeline (no extra 0.009-0.08 Hz bandpass), Schaefer-200
parcels, 19,900 edges, clip +/-0.9999, Fisher-z, four runs averaged.

Models: task_only, rest_only, concat_task_rest, blend_blocks, nnls_task_rest,
and structural add-on variants for each rest+task form; aggregate reports the
one matching the winning form.

Writes aggregate-only per-rep parts to ~/hcp_cache/exp13/results_parts/.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in ["exp13_hcp_rest_s3", "exp12_hcp_rest_stack", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp8_common import SEED, metrics_from_oof, pearson  # noqa: E402
from exp9_common import family_batch_summary, make_family_folds  # noqa: E402
from exp10_common import TASKS  # noqa: E402
from run_model_exp8 import zscore_inplace  # noqa: E402
from run_stack_exp10 import (  # noqa: E402
    block_gram,
    fit_calibrated_blend,
    fit_from_gram,
    fit_nnls_stack,
    prepare_outer,
)
from exp13_common import (  # noqa: E402
    CACHE,
    EXP12_CACHE,
    N_REST_EDGES,
    N_SCHAEFER,
    N_STRUCT,
    N_TASKS,
    STRUCT_BLOCKS,
    ensure_cache,
    load_family_batches,
    load_rest_meta,
    selection_meta,
    target_subjects,
)

PARTS_DIR = os.path.join(CACHE, "results_parts")
TASK_BLOCKS = N_TASKS
PRIMARY_METHODS = ["task_only", "rest_only", "concat_task_rest", "blend_blocks", "nnls_task_rest"]
STRUCT_METHODS = [
    "concat_task_rest_plus_struct",
    "blend_blocks_plus_struct",
    "nnls_task_rest_plus_struct",
]
ALL_METHODS = PRIMARY_METHODS + STRUCT_METHODS
N_REPS = 20
N_FOLDS = 10

_G = {}


def parse_reps(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def load_design():
    """Load rows, build z-scored feature blocks and outer splits."""
    ensure_cache()
    meta = load_rest_meta()
    subs_all = np.asarray(meta["subject"], dtype=str)
    X_tasks_all = np.load(os.path.join(EXP12_CACHE, "X_tasks_schaefer.npy"))
    ok = np.load(os.path.join(EXP12_CACHE, "task_ok.npy")).astype(bool)
    motion_all = np.load(os.path.join(EXP12_CACHE, "motion_tasks.npy")).astype(np.float64)
    y_all = np.asarray(meta["y_total"], dtype=np.float64)
    age_all = np.asarray(meta["age"], dtype=np.float64)
    sex_all = np.asarray(meta["sex"], dtype=np.float64)

    complete = np.all(ok, axis=1) & np.isfinite(y_all) & (np.asarray(meta["n_runs"]) == 4)
    idx = np.where(complete)[0]
    expected = target_subjects()
    if not np.array_equal(subs_all[idx], expected):
        raise RuntimeError("Experiment 13 cohort selection differs from exp13_common.target_subjects")
    subjects = subs_all[idx]
    n = len(idx)
    y = y_all[idx]
    age = age_all[idx]
    sex = sex_all[idx]
    motion = motion_all[idx]
    cov = np.column_stack([age, sex] + [motion[:, ti] for ti in range(N_TASKS)])
    cov_names = ["age", "sex"] + [f"motion_{t}" for t in TASKS]

    task_blocks = []
    for ti in range(N_TASKS):
        b = np.array(X_tasks_all[idx, ti, :], dtype=np.float32, copy=True)
        zscore_inplace(b)
        task_blocks.append(b)

    # Exact S3 rest block aligned by subject.
    with open(os.path.join(CACHE, "rest_subjects.json")) as f:
        rsub = json.load(f)
    rsubs = np.asarray(rsub["subjects"], dtype=str)
    pos = {s: i for i, s in enumerate(rsubs)}
    if not all(s in pos for s in subjects):
        raise RuntimeError("exp13 rest subject list does not cover the 960 subjects")
    rorder = np.array([pos[s] for s in subjects], dtype=int)
    X_rest = np.array(np.load(os.path.join(CACHE, "X_rest_fc.npy"))[rorder], dtype=np.float32, copy=True)
    zscore_inplace(X_rest)

    with open(os.path.join(EXP12_CACHE, "struct.json")) as f:
        sjson = json.load(f)
    ssubs = np.asarray(sjson["subjects"], dtype=str)
    spos = {s: i for i, s in enumerate(ssubs)}
    if not all(s in spos for s in subjects):
        raise RuntimeError("structural subject list does not cover the 960 subjects")
    sorder = np.array([spos[s] for s in subjects], dtype=int)
    X_struct = np.load(os.path.join(EXP12_CACHE, "X_struct_schaefer.npy"))[sorder]
    struct_blocks = []
    for _, a, b in STRUCT_BLOCKS:
        xb = np.array(X_struct[:, a:b], dtype=np.float32, copy=True)
        zscore_inplace(xb)
        struct_blocks.append(xb)

    batch_map = load_family_batches()
    batch_summary = family_batch_summary(subjects, batch_map)
    splits = [
        make_family_folds(subjects, batch_map, SEED + 1000 * rep, N_FOLDS)
        for rep in range(N_REPS)
    ]
    return {
        "subjects": subjects,
        "idx": idx,
        "n": n,
        "y": y,
        "age": age,
        "sex": sex,
        "cov": cov,
        "cov_names": cov_names,
        "task_blocks": task_blocks,
        "rest_block": X_rest,
        "struct_blocks": struct_blocks,
        "splits": splits,
        "batch_summary": batch_summary,
        "meta": meta,
        "selection": selection_meta(),
        "rest_n_runs": np.asarray(rsub["n_runs"], dtype=int)[rorder],
    }


def _sum_grams(gs, ks):
    G = gs[0].copy()
    K = ks[0].copy()
    for g in gs[1:]:
        G += g
    for k in ks[1:]:
        K += k
    return G, K


def process_fold(job):
    """Fit every model on one outer fold; return test predictions and diagnostics."""
    rep, fi = job
    g = _G
    subjects = g["subjects"]
    y = g["y"]
    cov = g["cov"]
    n = g["n"]
    te = g["splits"][rep][fi]
    mask = np.zeros(n, dtype=bool)
    mask[te] = True
    tr = np.where(~mask)[0]
    Dtr, Dte, by, yres, inner = prepare_outer(cov, y, subjects, tr, te)

    P_in_task = np.zeros((len(tr), N_TASKS), dtype=np.float64)
    P_te_task = np.zeros((len(te), N_TASKS), dtype=np.float64)
    Gs_t, Ks_t = [], []
    alphas_tasks = []
    for bi in range(N_TASKS):
        G, K = block_gram(g["task_blocks"][bi], Dtr, Dte, y, tr, te, cov, by)
        Gs_t.append(G)
        Ks_t.append(K)
        a, pte, pin = fit_from_gram(G, K, Dtr, Dte, by, yres, inner)
        P_te_task[:, bi] = pte
        P_in_task[:, bi] = pin
        alphas_tasks.append(a)
    G_task, K_task = _sum_grams(Gs_t, Ks_t)
    a_task, pte_task, pin_task = fit_from_gram(G_task, K_task, Dtr, Dte, by, yres, inner)

    G_rest, K_rest = block_gram(g["rest_block"], Dtr, Dte, y, tr, te, cov, by)
    a_rest, pte_rest, pin_rest = fit_from_gram(G_rest, K_rest, Dtr, Dte, by, yres, inner)

    a_concat, pte_concat, _ = fit_from_gram(
        G_task + G_rest, K_task + K_rest, Dtr, Dte, by, yres, inner
    )

    P_in_blend = np.column_stack([P_in_task, pin_rest])
    P_te_blend = np.column_stack([P_te_task, pte_rest])
    w_blend, sl_blend, ic_blend = fit_calibrated_blend(P_in_blend, y[tr])
    pte_blend = sl_blend * (P_te_blend @ w_blend) + ic_blend

    P_in_nnls = np.column_stack([pin_task, pin_rest])
    P_te_nnls = np.column_stack([pte_task, pte_rest])
    w_nnls, b_nnls = fit_nnls_stack(P_in_nnls, y[tr])
    pte_nnls = P_te_nnls @ w_nnls + b_nnls

    Gs_s, Ks_s = [], []
    for bi in range(len(g["struct_blocks"])):
        G, K = block_gram(g["struct_blocks"][bi], Dtr, Dte, y, tr, te, cov, by)
        Gs_s.append(G)
        Ks_s.append(K)
    G_struct, K_struct = _sum_grams(Gs_s, Ks_s)
    a_struct, pte_struct, pin_struct = fit_from_gram(
        G_struct, K_struct, Dtr, Dte, by, yres, inner
    )

    a_cs, pte_concat_s, _ = fit_from_gram(
        G_task + G_rest + G_struct,
        K_task + K_rest + K_struct,
        Dtr,
        Dte,
        by,
        yres,
        inner,
    )
    P_in_bs = np.column_stack([P_in_task, pin_rest, pin_struct])
    P_te_bs = np.column_stack([P_te_task, pte_rest, pte_struct])
    w_bs, sl_bs, ic_bs = fit_calibrated_blend(P_in_bs, y[tr])
    pte_blend_s = sl_bs * (P_te_bs @ w_bs) + ic_bs
    P_in_ns = np.column_stack([pin_task, pin_rest, pin_struct])
    P_te_ns = np.column_stack([pte_task, pte_rest, pte_struct])
    w_ns, b_ns = fit_nnls_stack(P_in_ns, y[tr])
    pte_nnls_s = P_te_ns @ w_ns + b_ns

    preds = {
        "task_only": pte_task,
        "rest_only": pte_rest,
        "concat_task_rest": pte_concat,
        "blend_blocks": pte_blend,
        "nnls_task_rest": pte_nnls,
        "concat_task_rest_plus_struct": pte_concat_s,
        "blend_blocks_plus_struct": pte_blend_s,
        "nnls_task_rest_plus_struct": pte_nnls_s,
    }
    return {
        "rep": rep,
        "fold": fi,
        "te": te,
        "preds": preds,
        "thresholds": float(np.median(y[tr])),
        "alphas": {
            "task_blocks": alphas_tasks,
            "task_only": a_task,
            "rest_only": a_rest,
            "concat_task_rest": a_concat,
            "struct_only": a_struct,
            "concat_task_rest_plus_struct": a_cs,
        },
        "weights": {
            "blend_blocks": w_blend.copy(),
            "nnls_task_rest": w_nnls.copy(),
            "blend_blocks_plus_struct": w_bs.copy(),
            "nnls_task_rest_plus_struct": w_ns.copy(),
        },
        "calibration": {
            "blend_blocks": [sl_blend, ic_blend],
            "blend_blocks_plus_struct": [sl_bs, ic_bs],
        },
        "intercepts": {
            "nnls_task_rest": b_nnls,
            "nnls_task_rest_plus_struct": b_ns,
        },
    }


def assemble_rep(rep: int, fold_results: list[dict], design: dict) -> dict:
    n = design["n"]
    y = design["y"]
    thresholds = np.zeros(n, dtype=np.float64)
    oof = {m: np.full(n, np.nan, dtype=np.float64) for m in ALL_METHODS}
    fold_r = {m: [] for m in ALL_METHODS}
    alphas = {k: [] for k in [
        "task_only", "rest_only", "concat_task_rest", "struct_only", "concat_task_rest_plus_struct"
    ]}
    task_alphas = []
    weights = {k: [] for k in ["blend_blocks", "nnls_task_rest", "blend_blocks_plus_struct", "nnls_task_rest_plus_struct"]}
    calibration = {"blend_blocks": [], "blend_blocks_plus_struct": []}
    intercepts = {"nnls_task_rest": [], "nnls_task_rest_plus_struct": []}
    for fr in sorted(fold_results, key=lambda z: z["fold"]):
        te = fr["te"]
        thresholds[te] = fr["thresholds"]
        for m in ALL_METHODS:
            p = np.asarray(fr["preds"][m], dtype=np.float64)
            oof[m][te] = p
            fold_r[m].append(round(pearson(p, y[te]), 6))
        for k in alphas:
            alphas[k].append(fr["alphas"][k])
        task_alphas.append(fr["alphas"]["task_blocks"])
        for k in weights:
            weights[k].append(np.asarray(fr["weights"][k], dtype=float))
        for k in calibration:
            calibration[k].append(fr["calibration"][k])
        for k in intercepts:
            intercepts[k].append(fr["intercepts"][k])

    metrics = {}
    for m in ALL_METHODS:
        if np.isnan(oof[m]).any():
            raise RuntimeError(f"rep {rep} missing OOF predictions for {m}")
        entry = {"rep": rep, **metrics_from_oof(oof[m], y, thresholds)}
        entry["fold_r"] = fold_r[m]
        metrics[m] = entry

    params = {
        "alphas": alphas,
        "task_block_alphas_mean": np.mean(np.asarray(task_alphas, dtype=float), axis=0).round(6).tolist(),
        "weights_mean": {k: np.mean(np.vstack(v), axis=0).round(6).tolist() for k, v in weights.items()},
        "calibration_mean": {k: np.mean(np.asarray(v, dtype=float), axis=0).round(6).tolist() for k, v in calibration.items()},
        "intercepts_mean": {k: round(float(np.mean(v)), 6) for k, v in intercepts.items()},
    }
    return {"rep": rep, "metrics": metrics, "params": params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep-list", default="0-19")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_cache()
    reps = parse_reps(args.rep_list)
    todo = []
    for rep in reps:
        p = os.path.join(PARTS_DIR, f"run_all_rep{rep:02d}.json")
        if os.path.exists(p) and not args.force:
            print(f"exists, skipping rep {rep}", flush=True)
            continue
        todo.append(rep)
    if not todo:
        print("all requested reps already present", flush=True)
        return

    t0 = time.time()
    design = load_design()
    _G.update(
        subjects=design["subjects"],
        y=design["y"],
        cov=design["cov"],
        n=design["n"],
        task_blocks=design["task_blocks"],
        rest_block=design["rest_block"],
        struct_blocks=design["struct_blocks"],
        splits=design["splits"],
    )
    print(
        f"exp13 design: n={design['n']} tasks={TASKS} rest_edges={design['rest_block'].shape[1]} "
        f"struct={N_STRUCT} reps={todo} workers={args.workers} "
        f"rest_runs={dict(zip(*np.unique(design['rest_n_runs'], return_counts=True)))}",
        flush=True,
    )
    jobs = [(rep, fi) for rep in todo for fi in range(N_FOLDS)]
    ctx = mp.get_context("fork")
    results_by_rep = {rep: [] for rep in todo}
    with ctx.Pool(processes=args.workers) as pool:
        for i, fr in enumerate(pool.imap_unordered(process_fold, jobs, chunksize=1), 1):
            results_by_rep[fr["rep"]].append(fr)
            if i % 10 == 0 or i == len(jobs):
                print(f"folds [{i}/{len(jobs)}] elapsed {time.time()-t0:.1f}s", flush=True)
    for rep in todo:
        t1 = time.time()
        out = assemble_rep(rep, results_by_rep[rep], design)
        out["meta"] = {
            "experiment": "Experiment 13 - Experiment 12 protocol on exact S3 hp2000_clean rest FC",
            "n": design["n"],
            "target": "CogTotalComp_AgeAdj",
            "tasks": TASKS,
            "covariates": design["cov_names"],
            "seed": SEED,
            "outer_cv": "family_batch_grouped_10fold",
            "family_batch_summary": design["batch_summary"],
            "selection": design["selection"],
            "rest_source": "HCP-YA open-access S3 HCP_1200/MSMAll ICA-FIX hp2000_clean dtseries; exact Experiment 11 pipeline at Schaefer-200; no extra bandpass",
            "rest_run_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(design["rest_n_runs"], return_counts=True))},
            "structural_recipe": "Schaefer-200 cortical thickness + surface area + myelin + 17 FreeSurfer subcortical volumes; 4 blocks, 617 features",
        }
        p = os.path.join(PARTS_DIR, f"run_all_rep{rep:02d}.json")
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp, p)
        m = out["metrics"]
        print(
            f"rep {rep:02d}: task={m['task_only']['r']:.4f} rest={m['rest_only']['r']:.4f} "
            f"concat={m['concat_task_rest']['r']:.4f} blend={m['blend_blocks']['r']:.4f} "
            f"nnls={m['nnls_task_rest']['r']:.4f} ({time.time()-t1:.1f}s)",
            flush=True,
        )
    print(f"DONE reps {todo} total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
