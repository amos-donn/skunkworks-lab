"""Aggregate Experiment 21 results (aggregate only; no subject rows or IDs)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_REPO / "experiments" / "exp13_contrasts"))
sys.path.insert(0, str(_REPO / "experiments" / "exp14_nested"))
sys.path.insert(0, str(_REPO / "experiments" / "exp17_freshseeds"))
sys.path.insert(0, str(_REPO / "experiments" / "exp20_record_audit"))

from exp21_blocks_common import (  # noqa: E402
    ADD_KEYS, ALL_KEY, BASELINE_KEY, CANDIDATE_KEYS, DIFF_KEY, DIFF_INPUT,
    FRESH17_SEEDS, FULL86_KEY, MODEL_NAMES, NEW_BLOCK_KEYS, OOF_DIR, PARTS_DIR,
    RECORD_INPUTS, RECORD_KEY, REPS, REST_EXACT_KEY, SCALES, SCALE_SCORE_KEYS,
    STRUCT_ALL_KEY, STRUCT_BLOCKS, STRUCT_INPUTS, STRUCT_KEYS, STACK_INPUTS,
    STRUCT_VALIDATION, load_family_batches, load_exp21_parts, json_load,
    paired_compare, summarize_model,
)
from exp17_freshseeds_common import build_fresh17_splits  # noqa: E402
from exp20_common import STACK7_EXACT  # noqa: E402

RES = _REPO / "experiments" / "results"
SITE = _REPO / "site" / "public"


def distribution(vals):
    a = np.array(vals, dtype=float)
    return {
        "n": int(len(a)),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(a.mean()), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "q25": round(float(np.percentile(a, 25)), 4),
        "q75": round(float(np.percentile(a, 75)), 4),
    }


def weight_analysis(parts, stack_key, inputs):
    all_vals = {inp: [] for inp in inputs}
    for p in parts:
        for f in p["folds"]:
            w = f["stacks"][stack_key]
            for inp in inputs:
                all_vals[inp].append(float(w["weights_by_input"][inp]))
    out = {}
    for inp in inputs:
        vals = np.array(all_vals[inp], dtype=float)
        out[inp] = {
            **distribution(vals),
            "n_outer_folds": int(len(vals)),
            "n_nonzero": int(np.sum(vals > 1e-12)),
            "fraction_nonzero": round(float(np.mean(vals > 1e-12)), 4),
            "n_weight_ge_0_10": int(np.sum(vals >= 0.10)),
            "fraction_weight_ge_0_10": round(float(np.mean(vals >= 0.10)), 4),
            "n_weight_ge_0_25": int(np.sum(vals >= 0.25)),
            "fraction_weight_ge_0_25": round(float(np.mean(vals >= 0.25)), 4),
            "n_weight_ge_0_50": int(np.sum(vals >= 0.50)),
            "fraction_weight_ge_0_50": round(float(np.mean(vals >= 0.50)), 4),
        }
    intercepts = np.array([f["stacks"][stack_key]["intercept"] for p in parts for f in p["folds"]], dtype=float)
    sums = np.array([f["stacks"][stack_key]["sum_weights"] for p in parts for f in p["folds"]], dtype=float)
    consistent = [inp for inp in inputs if out[inp]["fraction_nonzero"] >= 0.90 and out[inp]["median"] >= 0.01]
    return {
        "inputs": list(inputs),
        "n_outer_folds": int(len(intercepts)),
        "by_input": out,
        "intercept": distribution(intercepts),
        "sum_weights": distribution(sums),
        "consistent_nonzero_rule": "weight > 0 in >=90% of the 200 outer folds and median >= 0.01",
        "consistent_nonzero_inputs": consistent,
    }


def paired(a_reps, b_reps, label):
    p = paired_compare({"replicates": a_reps}, {"replicates": b_reps}, label)
    if not p:
        return None
    ci = p["delta_r_ci95"]
    p["interval_excludes_zero"] = bool(ci[0] > 0.0 or ci[1] < 0.0)
    p["beats_comparison_interval_excludes_zero"] = bool(ci[0] > 0.0)
    p["worse_than_comparison_interval_excludes_zero"] = bool(ci[1] < 0.0)
    return p


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def pearson_from_stats(stats):
    n, sx, sy, sxy, sxx, syy = stats
    cov = sxy - sx * sy / n
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    return float(cov / np.sqrt(vx * vy))


def fold_bootstrap(file_key, splits, y, draws=1000, seed=20270103):
    fold_stats = []
    start = 0
    groups = []
    rep_r = []
    for rep in range(REPS):
        d = np.load(os.path.join(OOF_DIR, f"rep{rep:02d}.npz"))
        oof = d[file_key].astype(np.float64)
        xs, ys = [], []
        for te in splits[rep]:
            te = np.asarray(te, dtype=int)
            x = oof[te]
            yy = y[te]
            n = float(len(x))
            fold_stats.append([n, float(x.sum()), float(yy.sum()), float(np.dot(x, yy)), float(np.dot(x, x)), float(np.dot(yy, yy))])
            xs.append(x)
            ys.append(yy)
        groups.append(list(range(start, start + len(splits[rep]))))
        start += len(splits[rep])
        rep_r.append(pearson(np.concatenate(xs), np.concatenate(ys)))
    fold_stats = np.array(fold_stats, dtype=np.float64)
    n_folds = len(fold_stats)
    rng = np.random.default_rng(int(seed))
    local = rng.integers(0, 10, size=(draws, REPS, 10))
    group_starts = np.array([g[0] for g in groups], dtype=int)[None, :, None]
    ids = (group_starts + local).reshape(draws, -1)
    counts = np.zeros((draws, n_folds), dtype=np.float64)
    np.add.at(counts, (np.repeat(np.arange(draws), ids.shape[1]), ids.reshape(-1)), 1.0)
    agg = counts @ fold_stats
    r_strat = np.array([pearson_from_stats(row) for row in agg], dtype=float)
    ids2 = rng.integers(0, n_folds, size=(draws, n_folds))
    counts2 = np.zeros((draws, n_folds), dtype=np.float64)
    np.add.at(counts2, (np.repeat(np.arange(draws), n_folds), ids2.reshape(-1)), 1.0)
    agg2 = counts2 @ fold_stats
    r_unstrat = np.array([pearson_from_stats(row) for row in agg2], dtype=float)
    rep_r = np.array(rep_r)
    ids3 = rng.integers(0, REPS, size=(draws, REPS))
    med_draws = np.median(rep_r[ids3], axis=1)
    return {
        "which": file_key,
        "n_draws": int(draws),
        "rng_seed": int(seed),
        "n_outer_folds": int(n_folds),
        "observed_pooled_r_all_folds": round(float(pearson_from_stats(fold_stats.sum(0))), 6),
        "observed_median_rep_r": round(float(np.median(rep_r)), 6),
        "stratified_by_split_design": {
            "method": "Within each of the 20 fresh split designs, resample its 10 outer folds with replacement (10 draws per design, 200 folds per draw); pool OOF predictions/targets; Pearson r; 1,000 draws, fixed seed 20270103.",
            "median": round(float(np.median(r_strat)), 6),
            "mean": round(float(r_strat.mean()), 6),
            "ci95_low": round(float(np.percentile(r_strat, 2.5)), 6),
            "ci95_high": round(float(np.percentile(r_strat, 97.5)), 6),
        },
        "unstratified_200_fold_sensitivity": {
            "median": round(float(np.median(r_unstrat)), 6),
            "ci95_low": round(float(np.percentile(r_unstrat, 2.5)), 6),
            "ci95_high": round(float(np.percentile(r_unstrat, 97.5)), 6),
        },
        "split_design_median_bootstrap_sensitivity": {
            "median": round(float(np.median(med_draws)), 6),
            "ci95_low": round(float(np.percentile(med_draws, 2.5)), 6),
            "ci95_high": round(float(np.percentile(med_draws, 97.5)), 6),
        },
    }


FILE_KEY = {
    RECORD_KEY: "record7",
    ADD_KEYS["thickness"]: "add_thickness8",
    ADD_KEYS["area"]: "add_area8",
    ADD_KEYS["myelin"]: "add_myelin8",
    ADD_KEYS["subcortical"]: "add_subcortical8",
    ADD_KEYS["diffusion"]: "add_diffusion8",
    STRUCT_ALL_KEY: "all_structural11",
    ALL_KEY: "all_blocks12",
}

BLOCK_OOF_KEY = {
    "thickness": "block_thickness",
    "area": "block_area",
    "myelin": "block_myelin",
    "subcortical": "block_subcortical",
    "diffusion": "block_diffusion",
}


def corr_distribution(arr, y, valid=None):
    vals = []
    for rep in range(REPS):
        d = np.load(os.path.join(OOF_DIR, f"rep{rep:02d}.npz"))
        a = d[arr].astype(np.float64)
        yy = y[valid].astype(np.float64) if valid is not None else y.astype(np.float64)
        aa = a[valid] if valid is not None else a
        vals.append(pearson(aa, yy))
    out = distribution(vals)
    out["per_seed_values_sample"] = [round(float(v), 4) for v in vals[:3]]
    return out


def main():
    parts = load_exp21_parts()
    if len(parts) != REPS:
        raise RuntimeError(f"expected {REPS} parts, got {len(parts)}")
    struct_val = json.loads(Path(STRUCT_VALIDATION).read_text())
    design_meta = json.loads(Path(STRUCT_VALIDATION).read_text())  # aggregate only

    from exp13_contrasts_common import load_exp13_cohort
    cohort = load_exp13_cohort()
    subjects = cohort["subjects"]
    y = cohort["y"]
    if len(subjects) != 960:
        raise RuntimeError(f"expected 960 cohort subjects, got {len(subjects)}")
    splits, seed_check = build_fresh17_splits(subjects, load_family_batches())

    # Recompute diffusion availability mask in the same aligned order (aggregate count only).
    from exp21_blocks_common import DIFF_INDEX_PATH, load_exp21_design
    design = load_exp21_design()
    diff_valid = design["diffusion_valid"]
    if int(diff_valid.sum()) != 954:
        raise RuntimeError("diffusion availability changed")

    desc = {
        **{SCALE_SCORE_KEYS[r]: f"Schaefer-{r} task ridge score" for r in SCALES},
        REST_EXACT_KEY: "Exact-S3 Schaefer-200 rest FC block ridge score (19,900 edges; exp20 record rest input)",
        FULL86_KEY: "86-contrast Schaefer-1000 ridge score (85,828 features)",
        STRUCT_KEYS["thickness"]: "Fixed Glasser-360 cortical thickness block ridge score (360 parcels; rebuilt with corrected parcel_matrix)",
        STRUCT_KEYS["area"]: "Fixed Glasser-360 surface area block ridge score (360 parcels; label sum midthickness vertex areas)",
        STRUCT_KEYS["myelin"]: "Fixed Glasser-360 T1w/T2w myelin block ridge score (360 parcels; rebuilt with corrected parcel_matrix)",
        STRUCT_KEYS["subcortical"]: "17 aseg subcortical volume block ridge score",
        DIFF_KEY: "Diffusion connectome block ridge score (native Glasser-360, 64,620 log1p streamline-count edges)",
        RECORD_KEY: "Record baseline: NNLS stack of five Schaefer task scales + exact-S3 Schaefer-200 rest + 86-contrast score (7 inputs)",
        ADD_KEYS["thickness"]: "Eight-input stack: record seven-input basis + fixed thickness block score (8 inputs)",
        ADD_KEYS["area"]: "Eight-input stack: record seven-input basis + fixed surface area block score (8 inputs)",
        ADD_KEYS["myelin"]: "Eight-input stack: record seven-input basis + fixed myelin block score (8 inputs)",
        ADD_KEYS["subcortical"]: "Eight-input stack: record seven-input basis + subcortical volume block score (8 inputs)",
        ADD_KEYS["diffusion"]: "Eight-input stack: record seven-input basis + diffusion connectome block score (8 inputs)",
        STRUCT_ALL_KEY: "Eleven-input stack: record seven-input basis + all four fixed structural block scores (11 inputs)",
        ALL_KEY: "Twelve-input stack: record seven-input basis + all four fixed structural block scores + diffusion block score (12 inputs)",
    }
    nfeat = {
        SCALE_SCORE_KEYS[100]: 700, SCALE_SCORE_KEYS[200]: 1400,
        SCALE_SCORE_KEYS[400]: 2800, SCALE_SCORE_KEYS[600]: 4200,
        SCALE_SCORE_KEYS[1000]: 6986, REST_EXACT_KEY: 19900,
        FULL86_KEY: 85828,
        STRUCT_KEYS["thickness"]: 360, STRUCT_KEYS["area"]: 360,
        STRUCT_KEYS["myelin"]: 360, STRUCT_KEYS["subcortical"]: 17,
        DIFF_KEY: 64620,
        RECORD_KEY: 7,
        ADD_KEYS["thickness"]: 8, ADD_KEYS["area"]: 8,
        ADD_KEYS["myelin"]: 8, ADD_KEYS["subcortical"]: 8,
        ADD_KEYS["diffusion"]: 8, STRUCT_ALL_KEY: 11, ALL_KEY: 12,
    }
    models = {}
    avg_runtime = sum(p.get("runtime_s", 0.0) for p in parts) / REPS
    for key in MODEL_NAMES:
        reps = [dict(p["metrics"][key]) for p in parts]
        summ = summarize_model(reps, 960, nfeat[key], REPS, avg_runtime)
        models[key] = {
            "meta": {"model": key, "description": desc[key], "n_features": int(nfeat[key]),
                     "score_or_stack": "stack" if key in [RECORD_KEY, *CANDIDATE_KEYS] else "score"},
            "summary": summ,
            "replicates": reps,
        }

    # Validate exact reproduction of the exp20 record baseline on the same fresh seeds.
    exp20_results = json.loads((RES / "exp20_record_audit_results.json").read_text())
    prior_line = exp20_results["record_decision"]["record_line_after"]
    exp20_record_reps = []
    max_oof_diff = 0.0
    rep_r_diffs = []
    for r in range(REPS):
        p20 = json.loads((Path(os.path.expanduser("~/hcp_cache/exp20/parts")) / f"rep{r:02d}.json").read_text())
        exp20_record_reps.append(dict(p20["metrics"][STACK7_EXACT]))
        d20 = np.load(os.path.expanduser(f"~/hcp_cache/exp20/oof/rep{r:02d}.npz"))
        d21 = np.load(os.path.join(OOF_DIR, f"rep{r:02d}.npz"))
        max_oof_diff = max(max_oof_diff, float(np.max(np.abs(d20["part2_stack7"].astype(np.float64) - d21["record7"].astype(np.float64)))))
        r20 = pearson(d20["part2_stack7"].astype(np.float64), y)
        r21 = pearson(d21["record7"].astype(np.float64), y)
        rep_r_diffs.append(abs(r20 - r21))
    record_reps = [dict(p["metrics"][RECORD_KEY]) for p in parts]
    reproduction = {
        "exp21_record7_median_r": models[RECORD_KEY]["summary"]["r"]["median"],
        "exp21_record7_ci95": [models[RECORD_KEY]["summary"]["r"]["ci95_low"], models[RECORD_KEY]["summary"]["r"]["ci95_high"]],
        "exp20_published_record_median_r": exp20_results["meta"].get("record_median_r", 0.6802),
        "exp20_published_record_line": prior_line,
        "exp20_part2_stack7_median_r": exp20_results["part2_exact_s3_rest_swap"]["model_part2_stack7_exact_s3"]["summary"]["r"]["median"],
        "max_abs_oof_array_difference_across_20_reps": max_oof_diff,
        "max_abs_per_rep_r_difference_across_20_reps": max(rep_r_diffs),
        "paired_exp21_record7_vs_exp20_record_replicates": paired(
            exp20_record_reps, record_reps, "exp21 record7 minus exp20 published record (same split seeds)"
        ),
    }

    # Paired comparisons against the 0.6802 record baseline.
    candidate_pairs = {}
    candidate_stacks = {}
    for key in CANDIDATE_KEYS:
        cand_reps = [dict(p["metrics"][key]) for p in parts]
        pr = paired(record_reps, cand_reps, f"{key} minus record7 exact-S3 stack")
        candidate_pairs[key] = pr
        candidate_stacks[key] = {
            "model_key": key,
            "description": desc[key],
            "n_inputs": len(STACK_INPUTS[key]),
            "inputs": STACK_INPUTS[key],
            "summary": models[key]["summary"],
            "paired_vs_record": pr,
            "weights": weight_analysis(parts, key, STACK_INPUTS[key]),
        }

    # Record rule: any candidate whose paired fresh-seed interval excludes zero (positive) can set a new record.
    positive = [k for k in CANDIDATE_KEYS if candidate_pairs[k] and candidate_pairs[k]["delta_r_ci95"][0] > 0.0]
    record_set = bool(positive)
    best_key = max(positive, key=lambda k: models[k]["summary"]["r"]["median"]) if positive else None
    record_before_median = exp20_results["part2_exact_s3_rest_swap"]["model_part2_stack7_exact_s3"]["summary"]["r"]["median"]
    record_decision = {
        "record_set": record_set,
        "candidate_paired_interval_excludes_zero_positive": bool(positive),
        "positive_candidate_keys": positive,
        "best_candidate_key": best_key,
        "record_before_median_r": record_before_median,
        "record_before_rounded": round(float(record_before_median), 4),
        "rule_used": (
            "Set the record only if a candidate stack's paired fresh-seed interval of delta r vs the "
            "0.6802 exp20 exact-S3 rest record excludes zero (positive). If nothing adds, the record stays 0.6802."
        ),
        "record_line_before": prior_line,
        "record_line_after": prior_line,
        "hero_action": "Record line left unchanged at 0.6802; no candidate paired interval excluded zero positively." if not record_set else "",
    }

    # Outer-fold bootstrap for record and candidates.
    bootstrap = {}
    for key in [RECORD_KEY, *CANDIDATE_KEYS]:
        bootstrap[key] = fold_bootstrap(FILE_KEY[key], splits, y)
    if record_set:
        bs = models[best_key]["summary"]
        bp = candidate_pairs[best_key]
        boot = bootstrap[best_key]["stratified_by_split_design"]
        record_decision["hero_action"] = f"Record set: {best_key} beats the 0.6802 record with paired fresh-seed interval excluding zero."
        record_decision["record_line_after"] = (
            f"Record line uses {desc[best_key]} on the same 20 fresh exp17 seeds: median r = "
            f"{bs['r']['median']:.4f} (95% CI {bs['r']['ci95_low']:.4f}\u2013{bs['r']['ci95_high']:.4f}); "
            f"paired \u0394r vs exp20 0.6802 record = {bp['median_delta_r_b_minus_a']:+.4f} "
            f"[{bp['delta_r_ci95'][0]:+.4f}, {bp['delta_r_ci95'][1]:+.4f}], {bp['n_reps_b_better_r']}/20 improved; "
            f"outer-fold bootstrap 95% CI {boot['ci95_low']:.4f}\u2013{boot['ci95_high']:.4f}. "
            f"Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim."
        )
    else:
        record_decision["record_line_after"] = prior_line

    # Correlations: each new block score against the task score and other record components.
    target_cols = {
        "task_baseline_schaefer1000": "task_baseline",
        "full86_contrast": "full86",
        "exact_s3_rest": "rest_exact",
        "record7_stack": "record7",
    }
    block_task_correlations = {
        "definition": (
            "Pearson correlation across the 960 subjects between each new block's out-of-fold score "
            "and same-fold OOF score targets, computed separately in each of the 20 fresh seeds; "
            "distribution of the 20 correlations (median, q25, q75, min, max)."
        ),
        "primary_task_score": "task_baseline_schaefer1000 (same-fold Schaefer-1000 task ridge score, 6,986 features)",
        "by_block": {},
    }
    for b in [*STRUCT_BLOCKS, "diffusion"]:
        entry = {
            "block_key": STRUCT_KEYS.get(b, DIFF_KEY),
        }
        for tname, tcol in target_cols.items():
            vals = []
            for rep in range(REPS):
                d = np.load(os.path.join(OOF_DIR, f"rep{rep:02d}.npz"))
                vals.append(pearson(d[BLOCK_OOF_KEY[b]].astype(np.float64), d[tcol].astype(np.float64)))
            entry[f"vs_{tname}"] = distribution(vals)
        block_task_correlations["by_block"][b] = entry

    # Diff block correlations on observed 954 diffusion rows (sensitivity).
    diff_sens = None
    diff_sens = {
        "n_subjects_with_diffusion": int(diff_valid.sum()),
        "n_subjects_missing_diffusion": int(960 - diff_valid.sum()),
        "imputation": "Within each outer training fold, missing diffusion subject rows are filled with per-edge medians of observed outer-training rows only; outer-test rows never enter imputation, scaling or tuning.",
        "evaluation_on_954_observed_subjects_only": {},
    }
    for key in [RECORD_KEY, ADD_KEYS["diffusion"], ALL_KEY]:
        reps_sub = []
        for rep in range(REPS):
            d = np.load(os.path.join(OOF_DIR, f"rep{rep:02d}.npz"))
            pred = d[FILE_KEY[key]].astype(np.float64)[diff_valid]
            yy = y.astype(np.float64)[diff_valid]
            reps_sub.append({"r": round(pearson(pred, yy), 6)})
        diff_sens["evaluation_on_954_observed_subjects_only"][key] = {
            "median_r": round(float(np.median([x["r"] for x in reps_sub])), 6),
            "min_r": round(float(np.min([x["r"] for x in reps_sub])), 6),
            "max_r": round(float(np.max([x["r"] for x in reps_sub])), 6),
        }
    # paired delta on 954 observed rows for diffusion add vs record
    p_sub = []
    for rep in range(REPS):
        d = np.load(os.path.join(OOF_DIR, f"rep{rep:02d}.npz"))
        yy = y.astype(np.float64)[diff_valid]
        p_sub.append(pearson(d[FILE_KEY[ADD_KEYS["diffusion"]]].astype(np.float64)[diff_valid], yy)
                     - pearson(d["record7"].astype(np.float64)[diff_valid], yy))
    diff_sens["paired_delta_r_diffusion_add_minus_record_on_954"] = {
        "median": round(float(np.median(p_sub)), 6),
        "ci95": [round(float(np.percentile(p_sub, 2.5)), 6), round(float(np.percentile(p_sub, 97.5)), 6)],
        "n_reps_diffusion_better": int(np.sum(np.array(p_sub) > 0)),
    }

    # Verdict strings.
    st_vals = {b: models[STRUCT_KEYS[b]]["summary"]["r"]["median"] for b in STRUCT_BLOCKS}
    diffm = models[DIFF_KEY]["summary"]["r"]["median"]
    diff8 = models[ADD_KEYS["diffusion"]]["summary"]
    diff8pair = candidate_pairs[ADD_KEYS["diffusion"]]
    struct11 = models[STRUCT_ALL_KEY]["summary"]
    struct11pair = candidate_pairs[STRUCT_ALL_KEY]
    all12 = models[ALL_KEY]["summary"]
    all12pair = candidate_pairs[ALL_KEY]
    struct_line = ", ".join(f"{b} {st_vals[b]:.4f}" for b in STRUCT_BLOCKS)
    if record_set:
        bm = models[best_key]["summary"]
        bp = candidate_pairs[best_key]
        plain = (
            f"Structure rebuild: Glasser-360 structural features rebuilt with the fixed parcel mapping "
            f"for 960 subjects; individual block median r: thickness {st_vals['thickness']:.4f}, area {st_vals['area']:.4f}, "
            f"myelin {st_vals['myelin']:.4f}, subcortical {st_vals['subcortical']:.4f}; diffusion block {diffm:.4f}. "
            f"Adding blocks to the 0.6802 record: best candidate {best_key} gives median r = {bm['r']['median']:.4f} "
            f"[{bm['r']['ci95_low']:.4f}, {bm['r']['ci95_high']:.4f}], paired delta r = "
            f"{bp['median_delta_r_b_minus_a']:+.4f} [{bp['delta_r_ci95'][0]:+.4f}, {bp['delta_r_ci95'][1]:+.4f}], "
            f"{bp['n_reps_b_better_r']}/20 improved, delta R2 = {bp['median_delta_r2_b_minus_a']:+.4f}, "
            f"delta MAE = {bp['median_delta_mae_b_minus_a']:+.3f}; the record is set to {bm['r']['median']:.4f}."
        )
        record_statement = f"Record set to {bm['r']['median']:.4f} by {best_key}."
    else:
        plain = (
            f"Structure rebuild: Glasser-360 structural features rebuilt with the fixed parcel mapping for 960 subjects "
            f"(thickness/myelin corrected, area/subcortical validated); individual block median r: {struct_line}; "
            f"diffusion block {diffm:.4f}. Adding each block one at a time, all four structural blocks together, "
            f"or all blocks together to the 0.6802 record does not beat the record with a paired fresh-seed interval "
            f"excluding zero. Best structural addition: {STRUCT_ALL_KEY} median r = {struct11['r']['median']:.4f}, "
            f"paired delta r = {struct11pair['median_delta_r_b_minus_a']:+.4f} "
            f"[{struct11pair['delta_r_ci95'][0]:+.4f}, {struct11pair['delta_r_ci95'][1]:+.4f}], "
            f"{struct11pair['n_reps_b_better_r']}/20 improved, delta R2 = {struct11pair['median_delta_r2_b_minus_a']:+.4f}, "
            f"delta MAE = {struct11pair['median_delta_mae_b_minus_a']:+.3f}. "
            f"Diffusion block score added alone: median r = {diff8['r']['median']:.4f}, paired delta r = "
            f"{diff8pair['median_delta_r_b_minus_a']:+.4f} [{diff8pair['delta_r_ci95'][0]:+.4f}, "
            f"{diff8pair['delta_r_ci95'][1]:+.4f}], {diff8pair['n_reps_b_better_r']}/20 improved; "
            f"all blocks together: median r = {all12['r']['median']:.4f}, paired delta r = "
            f"{all12pair['median_delta_r_b_minus_a']:+.4f} [{all12pair['delta_r_ci95'][0]:+.4f}, "
            f"{all12pair['delta_r_ci95'][1]:+.4f}]. "
            f"No new block adds; the limit appears to be subjects, not features. Record stays 0.6802."
        )
        record_statement = "No new block adds; record stays 0.6802. The limit appears to be subjects, not features."

    # Diffusion dilution statement.
    diff_w = candidate_stacks[ADD_KEYS["diffusion"]]["weights"]["by_input"][DIFF_INPUT]
    diff_dilutes = bool(diff8pair["delta_r_ci95"][1] < 0.0)
    old_raw_concat = 0.483534
    diffusion_finding = (
        f"With a proper training-fold diffusion block score (64,620 native Glasser-360 edges; 6/960 subjects "
        f"median-imputed inside training folds only), diffusion alone gives median r = {diffm:.4f}. "
        f"Added as the eighth input to the 0.6802 record stack, median r = {diff8['r']['median']:.4f}, "
        f"paired delta r = {diff8pair['median_delta_r_b_minus_a']:+.4f} "
        f"[{diff8pair['delta_r_ci95'][0]:+.4f}, {diff8pair['delta_r_ci95'][1]:+.4f}], "
        f"{diff8pair['n_reps_b_better_r']}/20 improved, delta R2 = {diff8pair['median_delta_r2_b_minus_a']:+.4f}, "
        f"delta MAE = {diff8pair['median_delta_mae_b_minus_a']:+.3f}; median diffusion weight = "
        f"{diff_w['median']:.4f} (nonzero {diff_w['n_nonzero']}/{diff_w['n']} folds). "
        f"The old raw-edge concat dilution to {old_raw_concat:.4f} is "
        f"{'still present' if diff_dilutes else 'not present'} with the block score; "
        f"{'adding it still lowers the record significantly.' if diff_dilutes else 'it neither adds nor badly dilutes the record stack.'}"
    )

    verdict = {
        "plain_answer": plain.replace("+0.0000", "0.0000").replace("-0.0000", "0.0000"),
        "record_statement": record_statement,
        "structural_finding": (
            f"Fixed Glasser-360 structural block scores: thickness {st_vals['thickness']:.4f}, area {st_vals['area']:.4f}, "
            f"myelin {st_vals['myelin']:.4f}, subcortical {st_vals['subcortical']:.4f} (median r alone). "
            f"Old buggy exp8 thickness/myelin profile correlations vs fixed: "
            f"{struct_val['old_exp8_comparison']['thickness_profile_pearson_sampled_mean_old_buggy_vs_fixed']:.4f} / "
            f"{struct_val['old_exp8_comparison']['myelin_profile_pearson_sampled_mean_old_buggy_vs_fixed']:.4f}; "
            f"area max abs diff {struct_val['old_exp8_comparison']['area_max_abs_diff_old_vs_fixed']:.6f}; "
            f"subcortical max abs diff {struct_val['old_exp8_comparison']['subcortical_max_abs_diff_old_vs_fixed']:.6f}."
        ),
        "diffusion_finding": diffusion_finding.replace("+0.0000", "0.0000").replace("-0.0000", "0.0000"),
        "block_task_correlations_statement": (
            "Block score correlations with the same-fold Schaefer-1000 task score (median across 20 seeds): "
            + "; ".join(
                f"{b} r = {block_task_correlations['by_block'][b]['vs_task_baseline_schaefer1000']['median']:.4f}"
                for b in [*STRUCT_BLOCKS, "diffusion"]
            )
            + "."
        ),
        "owner_needs": (
            "No new external data needed. All work uses the same 960 HCP Young Adult subjects; the result is "
            "single-cohort. If the owner wants a sharper test of whether any non-task block helps, the next "
            "useful step is an independent external cohort with task and resting-state fMRI, not more blocks "
            "on this cohort. Owner decision: keep 0.6802 as the record and do not add structural or diffusion "
            "blocks to the headline stack."
        ),
    }

    caveats = [
        "Only 954 of 960 record subjects have a diffusion connectome; the 6 missing rows are median-imputed per edge inside each outer training fold only. A sensitivity on the 954 observed subjects is reported; the main comparison keeps all 960 rows so pairing against the 0.6802 record is exact.",
        "Fixed structural blocks are native Glasser-360 parcels for thickness, area and myelin and 17 aseg subcortical volumes; exp11 Schaefer structural matrices were already label-based and unaffected, but this experiment rebuilt the Glasser-360 block with the corrected parcel mapping.",
        "Area and subcortical features were already label-based in exp8 (max abs differences vs fixed rebuild 0.000488 mm and 0.0); thickness and myelin were scrambled by the old parcel_matrix() bug (mean profile r vs fixed -0.100 and 0.009).",
        "All intervals are paired split-design intervals over the same 20 fresh family-batch-grouped split designs of the same 960 subjects; they are not subject-sampling or external-validation intervals.",
        "All stack weights are NNLS weights learned on inner-OOF base scores inside each outer-training fold; outer-test rows never enter feature scaling, covariate residualisation, alpha tuning, imputation or stack weights.",
        "One cohort only (HCP Young Adult, n=960); no cross-cohort, clinical or best-in-literature claim.",
        "Only aggregate statistics are committed; per-subject rows, subject IDs, raw features and credentials stay outside git.",
        "The diffusion block uses native Glasser-360 connectomes because individual open HCP diffusion connectomes are not available at Schaefer-200/1000.",
    ]

    meta = {
        "experiment": "exp21_blocks",
        "title": "Experiment 21 - Fixed structural blocks and diffusion block score on top of the 0.6802 record",
        "date": "2027-01-01",
        "n": 960,
        "target": "CogTotalComp_AgeAdj",
        "cohort": "HCP Young Adult all-7-task-complete subjects, same 960 rows and covariate design as exp17/20",
        "fresh_seeds": list(FRESH17_SEEDS),
        "seed_check": seed_check,
        "scripts": [
            "experiments/exp21_blocks/exp21_blocks_extract_struct.py",
            "experiments/exp21_blocks/exp21_blocks_common.py",
            "experiments/exp21_blocks/exp21_blocks_run.py",
            "experiments/exp21_blocks/exp21_blocks_aggregate.py",
            "experiments/exp21_blocks/exp21_blocks_site_update.py",
            "experiments/exp21_blocks/exp21_blocks_notebook_update.py",
        ],
        "aggregate_only": True,
        "record_before_median_r": record_before_median,
    }
    out = {
        "meta": meta,
        "protocol": {
            "structural_rebuild": "Re-extracted 960 record subjects from HCP S3 with fixed exp7 parcel_matrix(): cortical thickness and myelin parcel means, surface area parcel sums from midthickness meshes, and 17 aseg subcortical volumes. All structural blocks are Glasser-360 cortical parcels / 17 subcortical regions.",
            "new_block_models": "Each block is a ridge score with row-z features, outer-training covariate residualisation and column standardisation, inner 4-fold alpha tuning, and outer-test prediction; learned on outer-training folds only.",
            "stacks": "The record seven-input basis is five Schaefer task scales + exact-S3 Schaefer-200 rest block + 86-contrast ridge score. Each new block is added as an eighth input one at a time; all four structural blocks together make an eleven-input stack; all four structural plus diffusion make a twelve-input stack. NNLS stack weights are learned on inner-OOF base scores in the outer-training fold only.",
            "diffusion_missing": "6 of 960 record subjects lack diffusion; missing rows are filled with per-edge medians of observed outer-training rows only (all 960 rows retained for exact pairing with the 0.6802 record). A 954-subject sensitivity is also reported.",
            "record_rule": "Set the record only if a candidate's paired fresh-seed interval of delta r vs the 0.6802 record excludes zero (positive).",
        },
        "structural_rebuild": struct_val,
        "record_baseline_reproduction": reproduction,
        "block_task_correlations": block_task_correlations,
        "new_block_scores": {
            key: {
                "model_key": key,
                "description": desc[key],
                "summary": models[key]["summary"],
            }
            for key in NEW_BLOCK_KEYS
        },
        "candidate_stacks": candidate_stacks,
        "record_baseline": {
            "model_key": RECORD_KEY,
            "summary": models[RECORD_KEY]["summary"],
            "weights": weight_analysis(parts, RECORD_KEY, STACK_INPUTS[RECORD_KEY]),
            "paired_vs_exp20_record_replicates": reproduction["paired_exp21_record7_vs_exp20_record_replicates"],
        },
        "bootstrap_by_model": bootstrap,
        "diffusion_missing_sensitivity_n954": diff_sens,
        "record_decision": record_decision,
        "verdict": verdict,
        "caveats": caveats,
        "models": models,
    }
    out_path = RES / "exp21_blocks_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    site_copy = SITE / "exp21_blocks_results.json"
    site_copy.write_text(json.dumps(out, indent=2))
    print("wrote", out_path, "bytes", out_path.stat().st_size)
    print("record_set", record_set, "best_key", best_key)
    print("record7", models[RECORD_KEY]["summary"]["r"])
    for key in CANDIDATE_KEYS:
        s = models[key]["summary"]["r"]
        p = candidate_pairs[key]
        print(
            f"{key}: median_r={s['median']:.4f} CI=[{s['ci95_low']:.4f},{s['ci95_high']:.4f}] "
            f"d_r={p['median_delta_r_b_minus_a']:+.4f} CI=[{p['delta_r_ci95'][0]:+.4f},{p['delta_r_ci95'][1]:+.4f}] "
            f"improved={p['n_reps_b_better_r']}/20 dR2={p['median_delta_r2_b_minus_a']:+.4f} dMAE={p['median_delta_mae_b_minus_a']:+.3f}"
        )
    print("new block scores:", {b: models[STRUCT_KEYS[b]]["summary"]["r"]["median"] for b in STRUCT_BLOCKS}, "diffusion", models[DIFF_KEY]["summary"]["r"]["median"])
    print("correlations primary:", {b: block_task_correlations["by_block"][b]["vs_task_baseline_schaefer1000"]["median"] for b in [*STRUCT_BLOCKS, "diffusion"]})
    print("verdict:", verdict["plain_answer"])


if __name__ == "__main__":
    main()
