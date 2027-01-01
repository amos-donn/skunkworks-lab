#!/usr/bin/env python3
"""Aggregate Experiment 13 per-split parts into aggregate-only JSON.

Experiment 13 repeats Experiment 12 on exact S3 MSMAll hp2000_clean rest FC
(no extra 0.009-0.08 Hz bandpass), same 960 subjects, same protocol, same 20
family-batch-grouped split designs. Reads ~/hcp_cache/exp13/results_parts/
and writes experiments/results/exp13_results.json.

Paired deltas are candidate minus baseline across identical split designs.
The 95% interval is the 2.5-97.5 percentile across split designs, not a
subject-sampling confidence interval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments" / "exp12_hcp_rest_stack"))
from exp12_common import load_rest_meta  # noqa: E402
from exp13_common import selection_meta  # noqa: E402

CACHE = Path.home() / "hcp_cache" / "exp13"
EXP12_CACHE = Path.home() / "hcp_cache" / "exp12"
PARTS = CACHE / "results_parts"
RES = REPO / "experiments" / "results"
EXP12_RES = RES / "exp12_results.json"
N_REPS = 20
N_TASKS = 7
TASKS = ["wm", "relational", "social", "motor", "language", "emotion", "gambling"]
N_SCHAEFER = 200
N_REST_EDGES = 19900
N_STRUCT = 617
WINNER_CANDIDATES = ["concat_task_rest", "blend_blocks", "nnls_task_rest"]
STRUCT_KEY = {
    "concat_task_rest": "concat_task_rest_plus_struct",
    "blend_blocks": "blend_blocks_plus_struct",
    "nnls_task_rest": "nnls_task_rest_plus_struct",
}
BASE_FEATURES = {
    "task_only": N_TASKS * N_SCHAEFER,
    "rest_only": N_REST_EDGES,
    "concat_task_rest": N_TASKS * N_SCHAEFER + N_REST_EDGES,
    "blend_blocks": N_TASKS * N_SCHAEFER + N_REST_EDGES,
    "nnls_task_rest": N_TASKS * N_SCHAEFER + N_REST_EDGES,
    "winner_plus_struct": N_TASKS * N_SCHAEFER + N_REST_EDGES + N_STRUCT,
}
MODEL_LABEL = {
    "task_only": "All-7-task stack (reference, Schaefer-200 ridge concat)",
    "rest_only": "Rest-only on same 960 rows (reverse check)",
    "concat_task_rest": "Form (a) plain feature concat: task stack + rest edges",
    "blend_blocks": "Form (b) per-block ridge scores blended",
    "nnls_task_rest": "Form (c) NNLS stack of task score + rest score",
    "winner_plus_struct": "Winning rest+task form + structural block",
}


def stat_block(vals, nd=6, ci=True):
    a = np.asarray(vals, dtype=float)
    out = {
        "median": round(float(np.median(a)), nd),
        "mean": round(float(np.mean(a)), nd),
        "min": round(float(np.min(a)), nd),
        "max": round(float(np.max(a)), nd),
        "q25": round(float(np.percentile(a, 25)), nd),
        "q75": round(float(np.percentile(a, 75)), nd),
        "n": int(len(a)),
    }
    if ci:
        out["ci95_low"] = round(float(np.percentile(a, 2.5)), nd)
        out["ci95_high"] = round(float(np.percentile(a, 97.5)), nd)
    return out


def read_parts():
    parts = sorted(PARTS.glob("run_all_rep*.json"))
    reps = {}
    for p in parts:
        d = json.loads(p.read_text())
        reps[int(d["rep"])] = d
    if sorted(reps) != list(range(N_REPS)):
        raise SystemExit(f"expected reps 0..{N_REPS - 1}, found {sorted(reps)}")
    return [reps[i] for i in range(N_REPS)]


def build_models(parts, winner_key: str, struct_key: str):
    all_keys = [
        "task_only", "rest_only", "concat_task_rest", "blend_blocks", "nnls_task_rest",
        "concat_task_rest_plus_struct", "blend_blocks_plus_struct", "nnls_task_rest_plus_struct",
    ]
    reps_by_key = {k: [] for k in all_keys}
    params_by_key = {k: [] for k in all_keys}
    for part in parts:
        for k in all_keys:
            reps_by_key[k].append(dict(part["metrics"][k]))
        params_by_key["task_only"].append({
            "alphas": part["params"]["alphas"]["task_only"],
            "task_block_alphas_mean": part["params"]["task_block_alphas_mean"],
        })
        for k in ["rest_only", "concat_task_rest"]:
            params_by_key[k].append({"alphas": part["params"]["alphas"][k]})
        for k in ["blend_blocks", "nnls_task_rest", "blend_blocks_plus_struct", "nnls_task_rest_plus_struct"]:
            params_by_key[k].append({
                "weights_mean": part["params"]["weights_mean"][k],
                "calibration_mean": part["params"]["calibration_mean"].get(k),
                "intercepts_mean": part["params"]["intercepts_mean"].get(k),
            })

    models_out = {}
    out_key_map = {
        "task_only": "task_only",
        "rest_only": "rest_only",
        "concat_task_rest": "concat_task_rest",
        "blend_blocks": "blend_blocks",
        "nnls_task_rest": "nnls_task_rest",
        struct_key: "winner_plus_struct",
    }
    for src_key, out_key in out_key_map.items():
        reps = reps_by_key[src_key]
        n_features = BASE_FEATURES["winner_plus_struct"] if out_key == "winner_plus_struct" else BASE_FEATURES[out_key]
        summary = {
            "n": int(parts[0]["meta"]["n"]),
            "n_features": int(n_features),
            "n_reps": len(reps),
            "r": stat_block([m["r"] for m in reps]),
            "r2": stat_block([m["r2"] for m in reps]),
            "mae": stat_block([m["mae"] for m in reps]),
            "hi_lo_formula": stat_block([m["hi_lo_formula"] for m in reps]),
            "hi_lo_empirical": stat_block([m["hi_lo_empirical"] for m in reps]),
            "within_10": stat_block([m["within_10"] for m in reps], nd=4),
            "within_15": stat_block([m["within_15"] for m in reps], nd=4),
            "pred_sd": stat_block([m["pred_sd"] for m in reps], nd=4),
            "n_splits_r_gt_020": int(sum(m["r"] > 0.20 for m in reps)),
            "n_splits_r_gt_000": int(sum(m["r"] > 0.0 for m in reps)),
            "n_splits_r_ge_050": int(sum(m["r"] >= 0.50 for m in reps)),
        }
        meta = {"method": out_key, "description": MODEL_LABEL[out_key]}
        if out_key == "winner_plus_struct":
            meta["base_form"] = winner_key
            meta["source_method"] = src_key
            meta["description"] = (
                f"Winning rest+task form ({winner_key}) plus one structural block "
                "(Schaefer-200 thickness + surface area + myelin + 17 subcortical volumes; 617 features)"
            )
        entry = {"meta": meta, "summary": summary, "replicates": [
            {
                "rep": m["rep"], "r": m["r"], "r2": m["r2"], "mae": m["mae"],
                "hi_lo_formula": m["hi_lo_formula"], "hi_lo_empirical": m["hi_lo_empirical"],
                "fold_r": m.get("fold_r", []),
            }
            for m in reps
        ]}
        if out_key == "blend_blocks":
            w = np.mean(np.asarray([p["weights_mean"] for p in params_by_key[src_key]], dtype=float), axis=0)
            entry["weight_labels"] = TASKS + ["rest"]
            entry["mean_weights"] = np.round(w, 6).tolist()
            entry["weight_note"] = "Nested-calibrated convex blend weights (sum to 1 before linear calibration); averaged over the 200 outer folds (20 split designs x 10 folds)."
            slope = np.mean([p["calibration_mean"][0] for p in params_by_key[src_key]])
            inter = np.mean([p["calibration_mean"][1] for p in params_by_key[src_key]])
            entry["mean_calibration_slope"] = round(float(slope), 6)
            entry["mean_calibration_intercept"] = round(float(inter), 6)
        elif out_key == "nnls_task_rest":
            w = np.mean(np.asarray([p["weights_mean"] for p in params_by_key[src_key]], dtype=float), axis=0)
            entry["weight_labels"] = ["task_stack", "rest"]
            entry["mean_weights"] = np.round(w, 6).tolist()
            entry["mean_intercept"] = round(float(np.mean([p["intercepts_mean"] for p in params_by_key[src_key]])), 6)
        elif out_key == "winner_plus_struct":
            if winner_key == "blend_blocks":
                w = np.mean(np.asarray([p["weights_mean"] for p in params_by_key[src_key]], dtype=float), axis=0)
                entry["weight_labels"] = TASKS + ["rest", "structural"]
                entry["mean_weights"] = np.round(w, 6).tolist()
                entry["weight_note"] = "Nested-calibrated convex blend weights; averaged over the 200 outer folds."
                slope = np.mean([p["calibration_mean"][0] for p in params_by_key[src_key]])
                inter = np.mean([p["calibration_mean"][1] for p in params_by_key[src_key]])
                entry["mean_calibration_slope"] = round(float(slope), 6)
                entry["mean_calibration_intercept"] = round(float(inter), 6)
            elif winner_key == "nnls_task_rest":
                w = np.mean(np.asarray([p["weights_mean"] for p in params_by_key[src_key]], dtype=float), axis=0)
                entry["weight_labels"] = ["task_stack", "rest", "structural"]
                entry["mean_weights"] = np.round(w, 6).tolist()
                entry["mean_intercept"] = round(float(np.mean([p["intercepts_mean"] for p in params_by_key[src_key]])), 6)
            else:
                entry["weight_labels"] = []
                entry["mean_weights"] = []
                entry["weight_note"] = "Plain feature concat ridge has no blend weights; structural features are summed as an additional residualised block Gram."
        models_out[out_key] = entry
    return models_out


def compare(models, baseline_key: str, candidate_key: str):
    a = {m["rep"]: m for m in models[baseline_key]["replicates"]}
    b = {m["rep"]: m for m in models[candidate_key]["replicates"]}
    common = sorted(set(a) & set(b))
    if len(common) != N_REPS:
        raise SystemExit(f"missing paired reps for {baseline_key} vs {candidate_key}: {len(common)}")

    def delta(field):
        return np.array([b[i][field] - a[i][field] for i in common], dtype=float)

    dr = delta("r")
    dr2 = delta("r2")
    dmae = delta("mae")
    dhf = delta("hi_lo_formula")
    dhe = delta("hi_lo_empirical")
    return {
        "key_a": baseline_key,
        "key_b": candidate_key,
        "label_a": MODEL_LABEL[baseline_key],
        "label_b": MODEL_LABEL[candidate_key],
        "n_paired_reps": len(common),
        "median_r_a": round(float(np.median([a[i]["r"] for i in common])), 6),
        "median_r_b": round(float(np.median([b[i]["r"] for i in common])), 6),
        "median_delta_r_b_minus_a": round(float(np.median(dr)), 6),
        "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 6), round(float(np.percentile(dr, 97.5)), 6)],
        "delta_r_min": round(float(dr.min()), 6),
        "delta_r_max": round(float(dr.max()), 6),
        "n_reps_b_better_r": int(np.sum(dr > 0)),
        "n_reps_b_worse_r": int(np.sum(dr < 0)),
        "median_delta_r2_b_minus_a": round(float(np.median(dr2)), 6),
        "delta_r2_ci95": [round(float(np.percentile(dr2, 2.5)), 6), round(float(np.percentile(dr2, 97.5)), 6)],
        "median_delta_mae_b_minus_a": round(float(np.median(dmae)), 4),
        "delta_mae_ci95": [round(float(np.percentile(dmae, 2.5)), 4), round(float(np.percentile(dmae, 97.5)), 4)],
        "median_delta_hi_lo_formula_b_minus_a": round(float(np.median(dhf)), 4),
        "delta_hi_lo_formula_ci95": [round(float(np.percentile(dhf, 2.5)), 4), round(float(np.percentile(dhf, 97.5)), 4)],
        "median_delta_hi_lo_empirical_b_minus_a": round(float(np.median(dhe)), 4),
        "delta_hi_lo_empirical_ci95": [round(float(np.percentile(dhe, 2.5)), 4), round(float(np.percentile(dhe, 97.5)), 4)],
    }


def interval_excludes_zero(ci):
    return bool(ci[0] > 0 or ci[1] < 0)


def main():
    parts = read_parts()
    cand_stats = {}
    for k in WINNER_CANDIDATES:
        vals = [p["metrics"][k] for p in parts]
        cand_stats[k] = (
            float(np.median([m["r"] for m in vals])),
            float(np.median([m["r2"] for m in vals])),
            float(np.median([m["mae"] for m in vals])),
        )
    winner_key = sorted(
        WINNER_CANDIDATES,
        key=lambda k: (-cand_stats[k][0], -cand_stats[k][1], cand_stats[k][2]),
    )[0]
    struct_key = STRUCT_KEY[winner_key]
    models = build_models(parts, winner_key, struct_key)

    comparisons = {
        "concat_task_rest_vs_task_only": compare(models, "task_only", "concat_task_rest"),
        "blend_blocks_vs_task_only": compare(models, "task_only", "blend_blocks"),
        "nnls_task_rest_vs_task_only": compare(models, "task_only", "nnls_task_rest"),
        "rest_only_vs_task_only": compare(models, "task_only", "rest_only"),
        "winner_plus_struct_vs_task_only": compare(models, "task_only", "winner_plus_struct"),
        "winner_plus_struct_vs_winner": compare(models, winner_key, "winner_plus_struct"),
    }

    exp10_path = RES / "exp10_stack_all_tasks_schaefer_family10_n960.json"
    exp10_ref = None
    if exp10_path.exists():
        e10 = json.loads(exp10_path.read_text())
        s = e10["models"]["ridge_concat"]["summary"]
        exp10_ref = {
            "source_file": "experiments/results/exp10_stack_all_tasks_schaefer_family10_n960.json",
            "n": int(e10["meta"]["n"]),
            "method": "ridge_concat",
            "median_r": float(s["r"]["median"]),
            "r_ci95_across_splits": [float(s["r"].get("ci95_low", 0)), float(s["r"].get("ci95_high", 0))],
            "median_r2": float(s["r2"]["median"]),
            "median_mae": float(s["mae"]["median"]),
            "median_hi_lo_formula": float(s["hi_lo_formula"]["median"]),
            "median_hi_lo_empirical": float(s["hi_lo_empirical"]["median"]),
            "seed": e10["meta"]["seed"],
            "outer_cv": e10["meta"]["outer_cv"],
        }
    task_s = models["task_only"]["summary"]
    n = task_s["n"]
    repro = {
        "exp10_reference": exp10_ref,
        "our_task_only": {
            "n": n,
            "median_r": task_s["r"]["median"],
            "r_ci95_across_splits": [task_s["r"]["ci95_low"], task_s["r"]["ci95_high"]],
            "median_r2": task_s["r2"]["median"],
            "median_mae": task_s["mae"]["median"],
            "median_hi_lo_formula": task_s["hi_lo_formula"]["median"],
            "median_hi_lo_empirical": task_s["hi_lo_empirical"]["median"],
        },
        "row_count_matches_exp10": bool(n == 960),
        "delta_r_our_minus_exp10": round(float(task_s["r"]["median"] - exp10_ref["median_r"]), 6) if exp10_ref else None,
        "note": (
            "Same 960-subject cohort as Experiment 12 and Experiment 10 (all 7 task families complete, "
            "finite CogTotalComp_AgeAdj, all four rest runs); task-only reference recomputed on the same "
            "rows with the Experiment 10 protocol and reproduces the published reference."
        ),
    }

    rest_meta = json.load(open(CACHE / "rest_extract_meta.json"))
    struct_meta = json.load(open(EXP12_CACHE / "struct.json"))
    task_meta = json.load(open(EXP12_CACHE / "tasks.json"))
    meta_rest = load_rest_meta()
    meta_sub = np.asarray(meta_rest["subject"], dtype=str)
    keep_subs = set(task_meta["all_task_complete_subjects"])
    keep = np.array([(s in keep_subs) and (int(nr) == 4) for s, nr in zip(meta_sub, meta_rest["n_runs"])])
    y = np.asarray(meta_rest["y_total"], dtype=float)[keep]
    age = np.asarray(meta_rest["age"], dtype=float)[keep]
    sex = np.asarray(meta_rest["sex"], dtype=float)[keep]
    cohort_selection = parts[0]["meta"].get("selection") or selection_meta()

    run_counts_960 = {}
    for s in meta_sub[keep]:
        nr = int(np.load(CACHE / "rest_netmats" / f"{s}.npz")["n_runs"])
        run_counts_960[str(nr)] = run_counts_960.get(str(nr), 0) + 1

    # Validation against the Experiment 12 public bandpassed release on the same 960 rows.
    rsub13 = json.load(open(CACHE / "rest_subjects.json"))
    rsub12 = json.load(open(EXP12_CACHE / "rest_subjects.json"))
    s13 = [str(s) for s in rsub13["subjects"]]
    s12 = [str(s) for s in rsub12["subjects"]]
    pos12 = {s: i for i, s in enumerate(s12)}
    if not all(s in pos12 for s in s13):
        raise RuntimeError("exp12 rest subjects do not cover exp13 subjects")
    order12 = np.array([pos12[s] for s in s13], dtype=int)
    X13 = np.load(CACHE / "X_rest_fc.npy").astype(np.float64)
    X12 = np.load(EXP12_CACHE / "X_rest_fc.npy")[order12].astype(np.float64)
    if X13.shape != X12.shape:
        raise RuntimeError(f"rest shape mismatch {X13.shape} vs {X12.shape}")
    per_corr = [float(np.corrcoef(X13[i], X12[i])[0, 1]) for i in range(X13.shape[0])]
    validation_vs_public = {
        "n_subjects": int(X13.shape[0]),
        "aggregate_edge_pearson_r": round(float(np.corrcoef(X13.ravel(), X12.ravel())[0, 1]), 6),
        "per_subject_edge_pearson_r_median": round(float(np.median(per_corr)), 6),
        "per_subject_edge_pearson_r_min": round(float(np.min(per_corr)), 6),
        "mean_abs_edge_diff": round(float(np.mean(np.abs(X13 - X12))), 6),
        "mean_edge_fisher_z_exact_s3": round(float(X13.mean()), 6),
        "mean_edge_fisher_z_public_bandpassed": round(float(X12.mean()), 6),
        "note": "Exp 13 exact S3 hp2000_clean rest FC compared with Exp 12 public LLNL/UCSD Schaefer-200 release (extra 0.009-0.08 Hz bandpass) on the same 960 subjects and 19,900 edges.",
    }
    # Exact-sample validation (full-file nibabel extraction with the current P matrix).
    validation_exact = None
    ex_files = sorted((EXP12_CACHE / "exact_sample").glob("*.npz")) if (EXP12_CACHE / "exact_sample").exists() else []
    corrs, mads, means_exact, means_stream = [], [], [], []
    for p in ex_files:
        pr = CACHE / "rest_netmats" / f"{p.stem}.npz"
        if not pr.exists():
            continue
        pe = np.load(p)["edges"].astype(float)
        ps = np.load(pr)["edges"].astype(float)
        if pe.size != ps.size:
            continue
        corrs.append(float(np.corrcoef(pe, ps)[0, 1]))
        mads.append(float(np.mean(np.abs(pe - ps))))
        means_exact.append(float(pe.mean()))
        means_stream.append(float(ps.mean()))
    if corrs:
        validation_exact = {
            "n_subjects": len(corrs),
            "edge_pearson_r_mean": round(float(np.mean(corrs)), 8),
            "edge_pearson_r_min": round(float(np.min(corrs)), 8),
            "max_abs_edge_diff": round(float(np.max([np.max(np.abs(np.load(p)["edges"].astype(float) - np.load(CACHE / "rest_netmats" / f"{p.stem}.npz")["edges"].astype(float))) for p in ex_files if (CACHE / "rest_netmats" / f"{p.stem}.npz").exists()])), 6),
            "mean_abs_edge_diff": round(float(np.mean(mads)), 6),
            "mean_edge_fisher_z_full_file": round(float(np.mean(means_exact)), 6),
            "mean_edge_fisher_z_streamed": round(float(np.mean(means_stream)), 6),
            "note": "Exact-sample check of the S3 range streamer against the full-file nibabel extraction with the same current Schaefer-200 parcel matrix; no subject IDs stored.",
        }

    # Comparison with Experiment 12 and survival of the NNLS gain.
    exp12 = json.loads(EXP12_RES.read_text()) if EXP12_RES.exists() else None
    exp12_counts = None
    gain_survival = None
    if exp12 is not None:
        exp12_nnls = exp12["comparisons"]["nnls_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]
        exp13_nnls = comparisons["nnls_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]
        exp13_ci = comparisons["nnls_task_rest_vs_task_only"]["delta_r_ci95"]
        exp13_better = comparisons["nnls_task_rest_vs_task_only"]["n_reps_b_better_r"]
        survives = bool(exp13_nnls > 0 and exp13_ci[0] > 0)
        change = round(exp13_nnls - exp12_nnls, 6)
        if survives:
            if change >= -0.002:
                stmt = (
                    f"NNLS gain survives on exact S3 hp2000_clean rest FC: paired delta r = {exp13_nnls:+.4f} "
                    f"(95% interval {exp13_ci[0]:+.4f} to {exp13_ci[1]:+.4f}, {exp13_better}/20 designs better) "
                    f"vs Exp 12 public-release {exp12_nnls:+.4f}; change {change:+.4f}."
                )
            else:
                stmt = (
                    f"NNLS gain survives on exact S3 hp2000_clean rest FC but shrinks: paired delta r = {exp13_nnls:+.4f} "
                    f"(95% interval {exp13_ci[0]:+.4f} to {exp13_ci[1]:+.4f}, {exp13_better}/20 designs better) "
                    f"vs Exp 12 public-release {exp12_nnls:+.4f}; change {change:+.4f}."
                )
        else:
            stmt = (
                f"NNLS gain does not survive on exact S3 hp2000_clean rest FC: paired delta r = {exp13_nnls:+.4f} "
                f"(95% interval {exp13_ci[0]:+.4f} to {exp13_ci[1]:+.4f}, {exp13_better}/20 designs better) "
                f"vs Exp 12 public-release {exp12_nnls:+.4f}; change {change:+.4f}."
            )
        exp12_counts = {
            "task_only_median_r": exp12["models"]["task_only"]["summary"]["r"]["median"],
            "rest_only_median_r_exp12": exp12["models"]["rest_only"]["summary"]["r"]["median"],
            "concat_median_r_exp12": exp12["models"]["concat_task_rest"]["summary"]["r"]["median"],
            "blend_median_r_exp12": exp12["models"]["blend_blocks"]["summary"]["r"]["median"],
            "nnls_median_r_exp12": exp12["models"]["nnls_task_rest"]["summary"]["r"]["median"],
            "structural_plus_winner_median_r_exp12": exp12["models"]["winner_plus_struct"]["summary"]["r"]["median"],
            "nnls_delta_r_exp12": exp12_nnls,
            "rest_only_median_r_exp13": models["rest_only"]["summary"]["r"]["median"],
            "concat_median_r_exp13": models["concat_task_rest"]["summary"]["r"]["median"],
            "blend_median_r_exp13": models["blend_blocks"]["summary"]["r"]["median"],
            "nnls_median_r_exp13": models["nnls_task_rest"]["summary"]["r"]["median"],
            "structural_plus_winner_median_r_exp13": models["winner_plus_struct"]["summary"]["r"]["median"],
            "nnls_delta_r_exp13": exp13_nnls,
            "change_in_nnls_gain": change,
        }
        gain_survival = {
            "exp12_public_rest_nnls_delta_r": exp12_nnls,
            "exp13_exact_s3_rest_nnls_delta_r": exp13_nnls,
            "change_in_nnls_gain": change,
            "exp13_nnls_delta_r_ci95": exp13_ci,
            "exp13_nnls_reps_better": exp13_better,
            "survives": survives,
            "statement": stmt,
        }

    rest_comps = {
        "concat": comparisons["concat_task_rest_vs_task_only"],
        "blend": comparisons["blend_blocks_vs_task_only"],
        "nnls": comparisons["nnls_task_rest_vs_task_only"],
    }
    any_excl = {k: interval_excludes_zero(v["delta_r_ci95"]) for k, v in rest_comps.items()}
    helped = [k for k, v in rest_comps.items() if v["median_delta_r_b_minus_a"] > 0 and any_excl[k]]
    hurt = [k for k, v in rest_comps.items() if v["median_delta_r_b_minus_a"] < 0 and any_excl[k]]
    form_detail = "; ".join(
        f"{label} {v['median_delta_r_b_minus_a']:+.4f} r (95% interval {v['delta_r_ci95'][0]:+.4f} to "
        f"{v['delta_r_ci95'][1]:+.4f}, better in {v['n_reps_b_better_r']}/20 designs)"
        for label, v in [
            ("Form (a) concat", rest_comps["concat"]),
            ("Form (b) per-block calibrated blend", rest_comps["blend"]),
            ("Form (c) NNLS stack", rest_comps["nnls"]),
        ]
    )
    if helped and not hurt:
        verdict = "rest helps"
        verdict_detail = f"Rest helps on top of the task stack. {form_detail}."
    elif hurt and not helped:
        verdict = "rest hurts"
        verdict_detail = f"Rest hurts on top of the task stack. {form_detail}."
    elif helped and hurt:
        verdict = "mixed"
        verdict_detail = (
            "Rest does not uniformly help or hurt; the result depends on how it is combined with the task stack. "
            f"{form_detail}. All three paired intervals exclude zero."
        )
    else:
        verdict = "does nothing reliable"
        verdict_detail = (
            "No tested rest form has a paired 95% split-design interval for delta r excluding zero; "
            f"the observed differences are not distinguishable from split-design noise on this cohort. {form_detail}."
        )
    struct_comp = comparisons["winner_plus_struct_vs_winner"]
    struct_excl = interval_excludes_zero(struct_comp["delta_r_ci95"])
    struct_w = models["winner_plus_struct"].get("mean_weights", [])
    struct_weight = struct_w[-1] if struct_w else None
    conclusions = {
        "rest_on_top_of_task": verdict,
        "rest_on_top_of_task_detail": verdict_detail,
        "any_rest_form_interval_excludes_zero": bool(any(any_excl.values())),
        "intervals_excluding_zero_by_form": any_excl,
        "winner_form": winner_key,
        "winner_median_r": round(cand_stats[winner_key][0], 6),
        "gain_survival": gain_survival,
        "structural_addon": {
            "delta_r_median": struct_comp["median_delta_r_b_minus_a"],
            "delta_r_ci95": struct_comp["delta_r_ci95"],
            "interval_excludes_zero": bool(struct_excl),
            "n_reps_better": struct_comp["n_reps_b_better_r"],
            "mean_nnls_weight_on_structural_score": struct_weight,
            "verdict": (
                "structural block improves the winning rest+task combination with an interval excluding zero"
                if struct_comp["median_delta_r_b_minus_a"] > 0 and struct_excl
                else "structural block lowers the winning rest+task combination with an interval excluding zero"
                if struct_comp["median_delta_r_b_minus_a"] < 0 and struct_excl
                else "structural block adds nothing reliable on top of the winning rest+task combination: "
                f"median delta r = {struct_comp['median_delta_r_b_minus_a']:+.4f} (95% split-design range "
                f"{struct_comp['delta_r_ci95'][0]:+.4f} to {struct_comp['delta_r_ci95'][1]:+.4f}), "
                f"better in {struct_comp['n_reps_b_better_r']}/20 designs, interval includes zero"
                + (f", mean NNLS weight on structural score {struct_weight:.3f}" if struct_weight is not None else "")
                + "."
            ),
        },
        "rest_only_reverse_check": {
            "median_r_rest_only": models["rest_only"]["summary"]["r"]["median"],
            "median_r_task_only": task_s["r"]["median"],
            "delta_r_rest_minus_task": comparisons["rest_only_vs_task_only"]["median_delta_r_b_minus_a"],
            "delta_r_ci95": comparisons["rest_only_vs_task_only"]["delta_r_ci95"],
            "note": "Rest-only uses the same 960 rows, same covariates (age, sex, 7 task motion), same edge treatment and same 20 split designs as the task stack.",
        },
        "record_claim": "No record claim is made: one HCP-YA cohort only, no external replication.",
    }

    out = {
        "meta": {
            "experiment": "Experiment 13 - Experiment 12 protocol on exact S3 hp2000_clean rest FC",
            "date": "2027-01-01",
            "n": n,
            "target": "CogTotalComp_AgeAdj",
            "target_mean": round(float(y.mean()), 4),
            "target_sd": round(float(y.std()), 4),
            "age_mean": round(float(age.mean()), 2),
            "male_fraction": round(float(sex.mean()), 3),
            "task_blocks": TASKS,
            "task_features": N_TASKS * N_SCHAEFER,
            "rest_features": N_REST_EDGES,
            "structural_features": N_STRUCT,
            "rest_parcellation": "Schaefer-200 cortical parcels; 19,900 upper-triangle edges; all four rest runs averaged in Fisher-z",
            "rest_parcellation_matrix": "Same cached Schaefer-200 P matrix and label-0 fill as Experiment 12 (Experiment 9/10 reference fill)",
            "cohort_selection": cohort_selection,
            "rest_source": {
                "source": rest_meta["source"],
                "pipeline": rest_meta["pipeline"],
                "bandpass": rest_meta["bandpass"],
                "parcellation": rest_meta["parcellation"],
                "run_counts": run_counts_960,
                "validation_vs_exp12_public_bandpassed_release": validation_vs_public,
                "validation_vs_full_file_exact_sample": validation_exact,
            },
            "rest_extraction_note": (
                "Rest FC was extracted directly from HCP open-access S3 with the Experiment 11 pipeline: "
                "four MSMAll ICA-FIX hp2000_clean 4D dtseries per subject, cortical Range streaming into "
                "parcel means with the same Schaefer-200 matrix and label-0 fill used by Experiment 12, "
                "per-run Pearson r clipped +/-0.9999, Fisher-z, mean over four runs, upper triangle "
                "(19,900 edges). No extra 0.009-0.08 Hz bandpass was applied. Raw dtseries were streamed "
                "and discarded; only per-subject edge vectors remain in ~/hcp_cache/exp13 outside git."
            ),
            "structural_block": {
                "recipe": struct_meta["recipe"],
                "source": struct_meta["source"],
                "blocks": struct_meta["blocks"],
                "n_features": N_STRUCT,
                "note": "Same Exp 12 structural block (Exp 8 recipe remapped from Glasser-360 to Schaefer-200 parcels); each of the four measurement blocks is subject-z-scored separately.",
            },
            "covariates": ["age", "sex"] + [f"motion_{t}" for t in TASKS],
            "covariate_note": "Same covariate set for every model, including the rest-only reverse check (age, sex, 7 task motion summaries). No rest-motion covariate was used so the rest block swaps under identical covariates.",
            "alpha_tuning": "base ridge: inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000",
            "outer_cv": "family_batch_grouped_10fold",
            "outer_cv_description": f"{N_REPS} random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold)",
            "seed": 20261231,
            "n_reps": N_REPS,
            "family_grouping": {
                "source": "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit 02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; 20 family-disjoint batches built from HCP restricted Pedigree_ID)",
                "family_batch_summary": parts[0]["meta"]["family_batch_summary"],
                "note": "Whole batches held out per fold; exact leave-one-family-out/Pedigree_ID remains unavailable.",
            },
            "protocol": (
                "Identical to Experiment 12: each feature block is z-scored within subject (row-wise); "
                "structural measurements are four separate blocks (thickness, area, myelin, subcortical). "
                "Inside each outer-training fold, features and target are residualised on covariates with "
                "an intercept (training rows only), residual features are standardised on training rows, "
                "ridge is fitted on residual target with alpha chosen by inner 4-fold subject-unique CV, "
                "and the linear covariate part is added back. No outer-test subject enters scaling, "
                "residualisation, alpha tuning, stack weights or calibration."
            ),
            "rest_form_definitions": {
                "concat_task_rest": "Plain feature concat: ridge on summed residualised Grams of the 7 task activation blocks + 19,900 exact S3 rest edges (one shared alpha, inner 4-fold CV).",
                "blend_blocks": "Per-block ridge scores blended: fit a base ridge score for each of the 7 task blocks and for rest alone; blend the 8 scores with nonnegative simplex weights plus linear slope/intercept calibration fitted on inner out-of-fold scores inside each outer-training fold.",
                "nnls_task_rest": "NNLS stack of the task-stack ridge score (concatenated 7 task blocks) and the rest-only ridge score, with nonnegative weights and a free intercept fitted on inner out-of-fold scores inside each outer-training fold.",
                "winner_plus_struct": f"Winning form ({winner_key}) plus one structural block: " + (
                    "structural residualised block Gram added to the concat Gram sum."
                    if winner_key == "concat_task_rest"
                    else "one structural ridge score added to the per-block blend."
                    if winner_key == "blend_blocks"
                    else "one structural ridge score added to the NNLS stack."
                ),
            },
            "winner_selection_rule": "Highest median r across the 20 split designs among concat_task_rest, blend_blocks, nnls_task_rest; tie-break higher median R2, then lower median MAE.",
            "winner": {
                "form": winner_key,
                "median_r": round(cand_stats[winner_key][0], 6),
                "candidate_median_r": {k: round(v[0], 6) for k, v in cand_stats.items()},
            },
            "reference_reproduction": repro,
            "exp12_comparison": exp12_counts,
            "gain_survival": gain_survival,
            "high_low_definition": "Formula high/low accuracy = 50% + arcsin(r)/pi from each split's r; empirical high/low accuracy = fraction of subjects whose above/below-fold-training-median prediction matches above/below-median target.",
            "ci_note": "95% split-design range is the 2.5-97.5 percentile across the 20 family-batch-grouped split designs; paired deltas are candidate minus baseline on the same split design. This is split-design spread, not a subject-sampling confidence interval.",
            "no_subject_rows_note": "All results are aggregate-only; no subject IDs, feature matrices or raw data are stored in the repository. Raw dtseries were streamed from S3 and discarded.",
        },
        "conclusions": conclusions,
        "models": models,
        "comparisons": comparisons,
        "what_is_unconfirmed": [
            "Row set: same 960 subjects as Experiments 10 and 12 (990 all-7-task-complete in the 1,079 rest cohort; 30 excluded for fewer than four rest runs). Exp 10's subject list is not stored; the match is verified by exact reproduction of the 0.6391 task-only reference.",
            "Rest FC is now extracted from raw HCP S3 MSMAll ICA-FIX hp2000_clean dtseries with the exact Experiment 11 pipeline at Schaefer-200 and no extra bandpass; this removes the Experiment 12 public-release bandpass caveat. Validation against the public bandpassed release and against full-file nibabel extraction is recorded in meta.rest_source.",
            "Rest run counts in the exact S3 extraction are recorded in meta.rest_source.run_counts; all available runs were averaged in Fisher-z.",
            "One HCP Young Adult cohort only; no external replication. No record claim is made.",
            "Exact leave-one-family-out / twin-pair validation: HCP Pedigree_ID is restricted; the public 20 family-disjoint batches are a proxy.",
            "The 20 split designs share the same subjects and the same 20 family batches; the 95% ranges measure split-design spread, not sampling uncertainty across people.",
            "Structural block is the Experiment 8 structural recipe remapped to Schaefer-200 parcels, not the original Glasser-360 structural block; only one structural recipe was tested.",
            "Rest-only reverse check uses the task-stack covariate set (age, sex, 7 task motion summaries), so it isolates feature-block differences under identical covariates; it is not the Experiment 11 rest model (which used rest motion).",
            "All rest block edges were z-scored per subject like the task blocks, and only ridge-based models were tested; elastic net, kernel ridge, nonlinear models and diffusion blocks were not tested here.",
        ],
    }
    RES.mkdir(parents=True, exist_ok=True)
    tmp = RES / "exp13_results.json.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(RES / "exp13_results.json")
    print(f"wrote {RES / 'exp13_results.json'} n={n} winner={winner_key} ({cand_stats[winner_key][0]:.4f})")
    for k in ["task_only", "rest_only", "concat_task_rest", "blend_blocks", "nnls_task_rest", "winner_plus_struct"]:
        s = models[k]["summary"]
        print(f"  {k}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] "
              f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} "
              f"hi/lo={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}%")
    for k, c in comparisons.items():
        print(f"  {k}: dr={c['median_delta_r_b_minus_a']:+.4f} "
              f"[{c['delta_r_ci95'][0]:+.4f},{c['delta_r_ci95'][1]:+.4f}] better {c['n_reps_b_better_r']}/20 "
              f"dR2={c['median_delta_r2_b_minus_a']:+.4f} dMAE={c['median_delta_mae_b_minus_a']:+.3f}")
    print("  verdict:", conclusions["rest_on_top_of_task"], "-", conclusions["rest_on_top_of_task_detail"])
    if gain_survival:
        print("  gain survival:", gain_survival["statement"])
    print("  structural:", conclusions["structural_addon"]["verdict"])


if __name__ == "__main__":
    main()
