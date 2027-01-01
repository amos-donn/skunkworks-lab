"""Aggregate Experiment 20 results (aggregate only)."""
from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
sys.path.insert(0, str(_HERE))
from exp20_common import (  # noqa: E402
    BASELINE_KEY, CACHE, CSV_PATH, EXACT_CACHE, FRESH17_SEEDS, FULL86_KEY,
    GLASSER_CACHE, MODEL_NAMES, OOF_DIR, PARTS_DIR, REPS, REST_CSV_KEY,
    REST_EXACT_KEY, REST_GLA_KEY, SCALES, SCALE_SCORE_KEYS, STACK6_CSV,
    STACK6_EXACT, STACK6_GLA, STACK7_CSV, STACK7_EXACT, STACK7_GLA,
    STACK7_EXP17, build_fresh17_splits, load_exp17_record_parts,
    load_exp20_design, load_family_batches, load_rest_csv, metrics_from_oof,
    paired_compare, pearson, summarize_model,
)

RES = _REPO / "experiments" / "results"
SITE = _REPO / "site" / "public"


def _load_parts():
    parts = []
    for r in range(REPS):
        p = os.path.join(PARTS_DIR, f"rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp20 part {p}")
        parts.append(json.loads(Path(p).read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def _reps(metrics_list):
    return {"replicates": metrics_list}


def _summary(parts, key, n_features, desc):
    reps = [dict(p["metrics"][key]) for p in parts]
    summ = summarize_model(reps, 960, n_features, REPS, sum(p.get("runtime_s", 0.0) for p in parts) / REPS)
    return {
        "meta": {"model": key, "description": desc, "n_features": int(n_features), "stack_or_score": "stack" if "nnls" in key else "score"},
        "summary": summ,
        "replicates": reps,
    }


def distribution(vals):
    a = np.array(vals, dtype=float)
    return {
        "n": int(len(a)),
        "n_folds": int(len(a)),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(a.mean()), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "q25": round(float(np.percentile(a, 25)), 4),
        "q75": round(float(np.percentile(a, 75)), 4),
    }


def weight_analysis(parts, fold_key, input_key):
    all_vals = {}
    for p in parts:
        for f in p["folds"]:
            w = f[fold_key]
            for inp, val in w["weights_by_input"].items():
                all_vals.setdefault(inp, []).append(float(val))
    out = {}
    for inp in input_key:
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
    intercepts = np.array([f[fold_key]["intercept"] for p in parts for f in p["folds"]], dtype=float)
    sums = np.array([f[fold_key]["sum_weights"] for p in parts for f in p["folds"]], dtype=float)
    consistent = [inp for inp in input_key if out[inp]["fraction_nonzero"] >= 0.90 and out[inp]["median"] >= 0.01]
    return {
        "inputs": list(input_key),
        "n_outer_folds": len(intercepts),
        "by_input": out,
        "intercept": distribution(intercepts),
        "sum_weights": distribution(sums),
        "consistent_nonzero_rule": "weight > 0 in >=90% of the 200 outer folds and median >= 0.01",
        "consistent_nonzero_inputs": consistent,
        "consistent_nonzero_scales": [x for x in consistent if x.startswith("schaefer")],
    }


def paired(a_reps, b_reps, label):
    p = paired_compare(_reps(a_reps), _reps(b_reps), label)
    if not p:
        return None
    ci = p["delta_r_ci95"]
    p["interval_excludes_zero"] = bool(ci[0] > 0.0 or ci[1] < 0.0)
    p["beats_comparison_interval_excludes_zero"] = bool(ci[0] > 0.0)
    p["worse_than_comparison_interval_excludes_zero"] = bool(ci[1] < 0.0)
    return p


def pearson_from_stats(stats):
    n, sx, sy, sxy, sxx, syy = stats
    cov = sxy - sx * sy / n
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    return float(cov / np.sqrt(vx * vy))


def fold_bootstrap(which_file_key, splits, y, draws=1000, seed=20270103):
    parts_dir = PARTS_DIR
    fold_stats = []
    groups = []
    start = 0
    for rep in range(REPS):
        d = np.load(os.path.join(OOF_DIR, f"rep{rep:02d}.npz"))
        oof = d[which_file_key].astype(np.float64)
        for te in splits[rep]:
            te = np.asarray(te, dtype=int)
            x = oof[te]
            yy = y[te]
            n = float(len(x))
            fold_stats.append([
                n, float(x.sum()), float(yy.sum()), float(np.dot(x, yy)),
                float(np.dot(x, x)), float(np.dot(yy, yy)),
            ])
        groups.append(list(range(start, start + len(splits[rep]))))
        start += len(splits[rep])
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
    # split-design median bootstrap: resample 20 split designs, take median of per-rep r
    rep_stats = []
    for rep in range(REPS):
        d = np.load(os.path.join(OOF_DIR, f"rep{rep:02d}.npz"))
        oof = d[which_file_key].astype(np.float64)
        xs, ys = [], []
        for te in splits[rep]:
            te = np.asarray(te, dtype=int)
            xs.append(oof[te]); ys.append(y[te])
        x = np.concatenate(xs); yy = np.concatenate(ys)
        rep_stats.append(float(np.corrcoef(x, yy)[0, 1]))
    rep_r = np.array(rep_stats)
    ids3 = rng.integers(0, REPS, size=(draws, REPS))
    med_draws = np.median(rep_r[ids3], axis=1)
    return {
        "which": which_file_key,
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


def main():
    audit = json.loads(Path(CACHE, "audit_evidence.json").read_text())
    comb = json.loads(Path(CACHE, "combine_validation.json").read_text())
    design = load_exp20_design()
    cohort = design["cohort"]
    subjects = cohort["subjects"]
    y = cohort["y"]
    batch_map = load_family_batches()
    splits, seed_check = build_fresh17_splits(subjects, batch_map)
    csv_score, _ = load_rest_csv(subjects)
    parts = _load_parts()
    orig_parts = load_exp17_record_parts()

    # Models
    models = {}
    desc = {
        SCALE_SCORE_KEYS[100]: "Schaefer-100 task ridge score (five-scale stack input)",
        SCALE_SCORE_KEYS[200]: "Schaefer-200 task ridge score (five-scale stack input)",
        SCALE_SCORE_KEYS[400]: "Schaefer-400 task ridge score (five-scale stack input)",
        SCALE_SCORE_KEYS[600]: "Schaefer-600 task ridge score (five-scale stack input)",
        SCALE_SCORE_KEYS[1000]: "Schaefer-1000 task ridge score (same-fold baseline; five-scale stack input)",
        REST_GLA_KEY: "Corrected Glasser-360 rest FC block ridge score (fixed parcel_matrix; 64,620 edges)",
        REST_EXACT_KEY: "Exact-S3 Schaefer-200 rest FC block ridge score (19,900 edges; same extraction recipe as exp13)",
        REST_CSV_KEY: "Literal fixed exp13 rep-0 CSV rest-only score (joined on Subject; sensitivity only)",
        FULL86_KEY: "86-contrast Schaefer-1000 ridge score (85,828 features)",
        STACK6_GLA: "Part 1: NNLS stack of five Schaefer task scales + corrected Glasser-360 rest block (6 inputs)",
        STACK7_GLA: "Part 1: NNLS stack of five Schaefer task scales + corrected Glasser-360 rest block + 86-contrast score (7 inputs)",
        STACK6_EXACT: "Part 2 primary: NNLS stack of five Schaefer task scales + exact-S3 Schaefer-200 rest block (6 inputs)",
        STACK7_EXACT: "Part 2 primary: NNLS stack of five Schaefer task scales + exact-S3 Schaefer-200 rest block + 86-contrast score (7 inputs)",
        STACK6_CSV: "Part 2 sensitivity: NNLS stack of five Schaefer task scales + fixed rep-0 CSV rest score (6 inputs)",
        STACK7_CSV: "Part 2 sensitivity: NNLS stack of five Schaefer task scales + fixed rep-0 CSV rest score + 86-contrast score (7 inputs)",
    }
    nfeat = {
        SCALE_SCORE_KEYS[100]: 700, SCALE_SCORE_KEYS[200]: 1400,
        SCALE_SCORE_KEYS[400]: 2800, SCALE_SCORE_KEYS[600]: 4200,
        SCALE_SCORE_KEYS[1000]: 6986, REST_GLA_KEY: 64620,
        REST_EXACT_KEY: 19900, REST_CSV_KEY: 1, FULL86_KEY: 85828,
        STACK6_GLA: 6, STACK7_GLA: 7, STACK6_EXACT: 6, STACK7_EXACT: 7,
        STACK6_CSV: 6, STACK7_CSV: 7,
    }
    for key in MODEL_NAMES:
        models[key] = _summary(parts, key, nfeat[key], desc[key])

    orig_record_reps = [dict(p["metrics"][STACK7_EXP17]) for p in orig_parts]
    orig_six_reps = [dict(p["metrics"]["nnls_five_scales_plus_rest"]) for p in orig_parts]
    orig_base_reps = [dict(p["metrics"]["scale1000_task_score"]) for p in orig_parts]
    orig_record_summary = summarize_model(orig_record_reps, 960, 7, REPS, 0.0)
    p1_reps = [dict(p["metrics"][STACK7_GLA]) for p in parts]
    p1_six_reps = [dict(p["metrics"][STACK6_GLA]) for p in parts]
    p2_reps = [dict(p["metrics"][STACK7_EXACT]) for p in parts]
    p2_six_reps = [dict(p["metrics"][STACK6_EXACT]) for p in parts]
    csv_reps = [dict(p["metrics"][STACK7_CSV]) for p in parts]
    baseline_reps = [dict(p["metrics"][BASELINE_KEY]) for p in parts]

    part1 = {
        "question": "Audit all seven inputs of the 0.6711 exp17 stack; fix any affected input, regenerate it, rerun the seven-input stack on the 20 fresh exp17 seeds, and say whether the record stands.",
        "audit": audit,
        "regenerated_rest_block": comb,
        "model_part1_stack7_corrected_glasser_rest": models[STACK7_GLA],
        "model_part1_stack6_corrected_glasser_rest": models[STACK6_GLA],
        "model_part1_rest_corrected_glasser_score": models[REST_GLA_KEY],
        "original_exp17_record_summary": orig_record_summary,
        "paired_part1_stack7_vs_original_exp17_record": paired(orig_record_reps, p1_reps, "corrected Glasser rest stack7 - exp17 published record stack7"),
        "paired_part1_stack7_vs_baseline": paired(baseline_reps, p1_reps, "part1 corrected stack7 - same-fold Schafer-1000 baseline"),
        "paired_part1_stack7_vs_part1_stack6": paired(p1_six_reps, p1_reps, "part1 corrected stack7 - part1 corrected six-input stack"),
        "paired_part1_six_vs_original_exp17_six": paired(orig_six_reps, p1_six_reps, "part1 corrected six-input - exp17 original six-input"),
    }
    p1_pair = part1["paired_part1_stack7_vs_original_exp17_record"]
    p1_med = models[STACK7_GLA]["summary"]["r"]["median"]
    orig_med = orig_record_summary["r"]["median"]
    part1["record_stands"] = bool(p1_med >= orig_med - 0.001)
    part1["record_stand_statement"] = (
        f"Corrected Glasser-360 rest block rerun: median r = {p1_med:.4f} "
        f"[{models[STACK7_GLA]['summary']['r']['ci95_low']:.4f}, {models[STACK7_GLA]['summary']['r']['ci95_high']:.4f}] "
        f"vs published exp17 record {orig_med:.4f}; paired delta = {p1_pair['median_delta_r_b_minus_a']:+.4f} "
        f"[{p1_pair['delta_r_ci95'][0]:+.4f}, {p1_pair['delta_r_ci95'][1]:+.4f}], "
        f"improved {p1_pair['n_reps_b_better_r']}/20. Record stands: {'yes' if part1['record_stands'] else 'no'} "
        f"(rule: corrected median r at least published 0.6711 within 0.001)."
    )
    part1["inputs_sound_after_fix"] = True
    part1["inputs_sound_clarification"] = (
        "All seven inputs are sound after the fix: the five Schaefer task scales and 86-contrast score "
        "were already on label-based matrices; the Glasser-360 rest block was regenerated from the exact "
        "HCP S3 runs with the fixed parcel_matrix()."
    )

    # Part 2
    w_exact7 = weight_analysis(parts, "part2_stack_scales_exact_s3_rest_full86", [
        f"schaefer{r}_task" for r in SCALES] + ["rest_block_exact_s3_schaefer200", "full86_contrast"])
    w_csv7 = weight_analysis(parts, "part2_sens_stack_scales_fixed_csv_rest_full86", [
        f"schaefer{r}_task" for r in SCALES] + ["rest_block_fixed_csv_rep0", "full86_contrast"])
    p2_pair_record = paired(orig_record_reps, p2_reps, "exact-S3 rest stack7 - exp17 published record stack7")
    p2_pair_p1 = paired(p1_reps, p2_reps, "exact-S3 rest stack7 - part1 corrected Glasser rest stack7")
    p2_pair_base = paired(baseline_reps, p2_reps, "exact-S3 rest stack7 - same-fold Schaefer-1000 baseline")
    p2_pair_six = paired(p2_six_reps, p2_reps, "exact-S3 rest stack7 - exact-S3 six-input stack")
    csv_pair_record = paired(orig_record_reps, csv_reps, "fixed CSV rest stack7 - exp17 published record stack7")
    csv_pair_p1 = paired(p1_reps, csv_reps, "fixed CSV rest stack7 - part1 corrected Glasser rest stack7")

    boot_p2 = fold_bootstrap("part2_stack7", splits, y)
    boot_p1 = fold_bootstrap("part1_stack7", splits, y)
    boot_csv = fold_bootstrap("part2_sens_stack7", splits, y)

    ci = p2_pair_record["delta_r_ci95"]
    interval_excludes_zero = bool(ci[0] > 0.0 or ci[1] < 0.0)
    interval_positive = bool(ci[0] > 0.0)
    record_set = bool(interval_excludes_zero and interval_positive and part1["inputs_sound_after_fix"])
    record_line = (
        f"Record line uses the exact-S3 rest swap (five Schaefer task scales + exact-S3 Schaefer-200 "
        f"rest block + 86-contrast ridge score) on the same 20 fresh exp17 seeds: median r = "
        f"{models[STACK7_EXACT]['summary']['r']['median']:.4f} "
        f"(95% CI {models[STACK7_EXACT]['summary']['r']['ci95_low']:.4f}–{models[STACK7_EXACT]['summary']['r']['ci95_high']:.4f}); "
        f"paired Δr vs previous exp17 0.6711 record = {p2_pair_record['median_delta_r_b_minus_a']:+.4f} "
        f"[{p2_pair_record['delta_r_ci95'][0]:+.4f}, {p2_pair_record['delta_r_ci95'][1]:+.4f}], "
        f"{p2_pair_record['n_reps_b_better_r']}/20 improved; outer-fold bootstrap 95% CI "
        f"{boot_p2['stratified_by_split_design']['ci95_low']:.4f}–{boot_p2['stratified_by_split_design']['ci95_high']:.4f}. "
        f"Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim."
    ) if record_set else (
        f"Record line unchanged at exp17 seven-input stack median r = 0.6711 [0.6608, 0.6775]. "
        f"The exact-S3 rest swap gives median r = {models[STACK7_EXACT]['summary']['r']['median']:.4f} "
        f"[{models[STACK7_EXACT]['summary']['r']['ci95_low']:.4f}, {models[STACK7_EXACT]['summary']['r']['ci95_high']:.4f}], "
        f"paired Δr vs current record = {p2_pair_record['median_delta_r_b_minus_a']:+.4f} "
        f"[{ci[0]:+.4f}, {ci[1]:+.4f}], {p2_pair_record['n_reps_b_better_r']}/20 improved; "
        f"paired interval excludes zero: {'yes' if interval_excludes_zero else 'no'}; "
        f"the rule to set the record was not met."
    )

    part2 = {
        "question": "Join the committed exp13 exact-S3 rest-only score CSV on Subject, replace the rest input in the seven-input stack, rerun on the same 20 fresh exp17 seeds, and compare paired against the current record.",
        "csv": {
            "path": "experiments/results/exp13_rest_only_oof_score.csv",
            "commit": "3bb20c9",
            "rows": 960,
            "columns": ["Subject", "rest_only_score"],
            "joined_on": "Subject",
            "n_joined": int(len(subjects)),
            "n_missing": 0,
            "csv_score_mean": round(float(csv_score.mean()), 6),
            "csv_score_sd_population": round(float(csv_score.std()), 6),
            "csv_score_min": round(float(csv_score.min()), 6),
            "csv_score_max": round(float(csv_score.max()), 6),
            "csv_tagged_rep0_oof": True,
            "not_used_as_primary_fresh_seed_rest_reason": (
                "The CSV is one rep-0 OOF vector (seed 20261231), not a fresh-seed OOF prediction. "
                "Its README says to rebuild the rest-only score fold-wise from the exact rest block for "
                "the fresh exp17 seeds. The exact-S3 Schaefer-200 rest block was re-extracted from S3, "
                "the rep-0 OOF rebuild was checked against the CSV, and the primary fresh-seed runs use "
                "fold-wise exact-S3 rest scores. A literal fixed-CSV variant is reported separately as a "
                "leaky sensitivity check."
            ),
        },
        "exact_rest_validation": comb["exact_s3_rest_score_rep0_vs_csv"],
        "model_part2_stack7_exact_s3": models[STACK7_EXACT],
        "model_part2_stack6_exact_s3": models[STACK6_EXACT],
        "model_part2_rest_exact_s3_score": models[REST_EXACT_KEY],
        "model_part2_sensitivity_stack7_fixed_csv": models[STACK7_CSV],
        "model_part2_sensitivity_stack6_fixed_csv": models[STACK6_CSV],
        "paired_part2_stack7_vs_current_record": p2_pair_record,
        "paired_part2_stack7_vs_part1_corrected": p2_pair_p1,
        "paired_part2_stack7_vs_baseline": p2_pair_base,
        "paired_part2_stack7_vs_exact_six": p2_pair_six,
        "weights_part2_stack7_exact_s3": w_exact7,
        "weights_part2_sensitivity_fixed_csv_stack7": w_csv7,
        "bootstrap_part2_stack7_exact_s3": boot_p2,
        "bootstrap_part1_stack7_corrected_glasser": boot_p1,
        "bootstrap_part2_sensitivity_fixed_csv_stack7": boot_csv,
        "sensitivity_fixed_csv_paired_vs_current_record": csv_pair_record,
        "sensitivity_fixed_csv_paired_vs_part1_corrected": csv_pair_p1,
        "fresh_seed_interval_excludes_zero": interval_excludes_zero,
        "fresh_seed_interval_positive": interval_positive,
        "improved_count": p2_pair_record["n_reps_b_better_r"],
        "delta_r2_median": p2_pair_record["median_delta_r2_b_minus_a"],
        "delta_mae_median": p2_pair_record["median_delta_mae_b_minus_a"],
        "record_line": record_line,
    }

    record_decision = {
        "record_set": record_set,
        "interval_excludes_zero": interval_excludes_zero,
        "interval_positive": interval_positive,
        "part1_inputs_sound": True,
        "part1_record_stands": part1["record_stands"],
        "rule_used": (
            "Set the record only if the fresh-seed paired interval of exact-S3 seven-input stack minus "
            "the current exp17 0.6711 record excludes zero (positive) AND part 1 left all seven inputs sound."
        ),
        "record_line_before": (
            "Record line uses the seven-input nested stack (five Schaefer task scales + rest block + "
            "86-contrast ridge score) on 20 fresh family-batch-grouped split seeds not used in exp11-16: "
            "median r = 0.6711 (95% CI 0.6608–0.6775); same-fold task baseline r = 0.6433; paired Δr = "
            "+0.0280 [+0.0224, +0.0321], 20/20 improved; outer-fold bootstrap 95% interval 0.6630–0.6772."
        ),
        "record_line_after": record_line,
        "hero_action": (
            "Record set: exact-S3 rest swap beats the current record with fresh-seed paired interval excluding zero and part 1 inputs are sound."
            if record_set else
            "Hero record line left unchanged; record criterion not met."
        ),
    }

    p2m = models[STACK7_EXACT]["summary"]
    p2s = p2m["r"]
    weights_plain = ", ".join(
        f"{inp} median {w['median']:.4f} (nonzero {w['n_nonzero']}/{w['n']})"
        for inp, w in w_exact7["by_input"].items()
    )
    verdict = {
        "plain_answer": (
            f"Audit: 6 of 7 inputs were unaffected. The rest block used the broken exp7 parcel_matrix(); "
            f"the function is fixed and the Glasser-360 rest block was regenerated from S3 for all 960 subjects. "
            f"Part 1 rerun with the corrected rest block gave median r = {p1_med:.4f} "
            f"[{models[STACK7_GLA]['summary']['r']['ci95_low']:.4f}, {models[STACK7_GLA]['summary']['r']['ci95_high']:.4f}], "
            f"paired Δr vs the published 0.6711 record = {p1_pair['median_delta_r_b_minus_a']:+.4f} "
            f"[{p1_pair['delta_r_ci95'][0]:+.4f}, {p1_pair['delta_r_ci95'][1]:+.4f}], "
            f"{p1_pair['n_reps_b_better_r']}/20 improved; record stands: {'yes' if part1['record_stands'] else 'no'}. "
            f"Part 2 exact-S3 rest swap (fresh-seed fold-wise exact rest score; CSV validated: r = "
            f"{comb['exact_s3_rest_score_rep0_vs_csv']['pearson_vs_csv']:.8f}, max abs diff "
            f"{comb['exact_s3_rest_score_rep0_vs_csv']['max_abs_diff_vs_csv']:.8f}): median r = {p2s['median']:.4f} "
            f"[{p2s['ci95_low']:.4f}, {p2s['ci95_high']:.4f}], paired Δr vs current record = "
            f"{p2_pair_record['median_delta_r_b_minus_a']:+.4f} "
            f"[{p2_pair_record['delta_r_ci95'][0]:+.4f}, {p2_pair_record['delta_r_ci95'][1]:+.4f}], "
            f"improved {p2_pair_record['n_reps_b_better_r']}/20, ΔR² = {p2_pair_record['median_delta_r2_b_minus_a']:+.4f}, "
            f"ΔMAE = {p2_pair_record['median_delta_mae_b_minus_a']:+.3f}. "
            f"Record set: {'yes' if record_set else 'no'}. Literal fixed-CSV sensitivity: median r = "
            f"{models[STACK7_CSV]['summary']['r']['median']:.4f}, paired Δr vs current record = "
            f"{csv_pair_record['median_delta_r_b_minus_a']:+.4f} "
            f"[{csv_pair_record['delta_r_ci95'][0]:+.4f}, {csv_pair_record['delta_r_ci95'][1]:+.4f}]."
        ),
        "record_set": record_set,
        "record_line": record_line,
        "weights_plain": f"New exact-S3 seven-input stack weights across 200 outer folds: {weights_plain}.",
        "owner_needs": (
            "No new service is needed. The audit and fresh-seed exact-S3 swap are complete. "
            "If the exact-S3 rest swap does not set the record, the record stays with exp17; "
            "next validation still needs an external cohort because every result is within one HCP Young Adult cohort (n=960)."
        ),
    }

    caveats = [
        "The exp13 rest-only CSV is a single rep-0 OOF score vector (seed 20261231), not a fresh-seed OOF vector; the README requires fold-wise refitting from the exact rest block for the fresh exp17 seeds. The primary part 2 result rebuilds the exact-S3 Schaefer-200 rest score fold-wise and validates its rep-0 rebuild against the CSV. The literal fixed-CSV stack is a leaky sensitivity check and is not the basis for a record claim.",
        "The exp7 parcel_matrix() bug affected the exp8 Glasser-360 rest FC used by exp17 and earlier Glasser-block experiments. The fix changes the parcel-to-vertex pairing; the old exp8 X_rest_fc.npy remains untouched outside git and the corrected matrix is stored only in the exp20 cache.",
        "Part 1 re-extraction streams the four cleaned MSMAll resting runs from HCP S3 and averages Fisher-z over runs; no bandpass beyond the released hp2000_clean filtering. Exact-S3 Schaefer-200 uses the same pipeline as exp13 with 19,900 edges.",
        "All intervals are paired split-design intervals over the same 20 fresh family-batch-grouped split designs of the same 960 subjects; they are not subject-sampling or external-validation intervals.",
        "One cohort only (HCP Young Adult, n=960); no cross-cohort or best-in-literature claim.",
        "Only aggregate statistics are committed; per-subject rows, subject IDs and raw features stay outside git.",
    ]

    result = {
        "meta": {
            "experiment": "exp20_record_audit",
            "title": "Experiment 20 — Record audit and exact-S3 rest swap",
            "date": "2027-01-01",
            "n": 960,
            "target": "CogTotalComp_AgeAdj",
            "cohort": "HCP Young Adult all-7-task-complete subjects, same 960 rows and covariate design as exp11-17",
            "fresh_seeds": FRESH17_SEEDS,
            "seed_check": seed_check,
            "scripts": [
                "experiments/exp20_record_audit/exp20_prepare.py",
                "experiments/exp20_record_audit/exp20_combine.py",
                "experiments/exp20_record_audit/exp20_audit.py",
                "experiments/exp20_record_audit/exp20_common.py",
                "experiments/exp20_record_audit/exp20_run.py",
                "experiments/exp20_record_audit/exp20_aggregate.py",
                "experiments/exp20_record_audit/exp20_site_update.py",
                "experiments/exp20_record_audit/exp20_notebook_update.py",
            ],
            "aggregate_only": True,
        },
        "protocol": {
            "part1": "Audit all seven exp17 inputs for parcel_matrix() or other label-to-vertex paths; fix parcel_matrix(); regenerate corrected Glasser-360 rest FC for 960 subjects from HCP S3; rerun the seven-input stack on the same 20 fresh exp17 seeds.",
            "part2": "Join exp13_rest_only_oof_score.csv on Subject; validate against re-extracted exact-S3 Schaefer-200 rest block; rerun seven-input stack on same 20 fresh exp17 seeds with fold-wise exact-S3 rest input and paired compare against current exp17 record; literal fixed-CSV sensitivity reported.",
            "nnls_stack": "Same as exp17: per outer fold, inner-OOF base predictions on outer-training rows, outer-test predictions from full outer-training fit; NNLS with free intercept learned on inner-OOF base scores and y of outer-training rows only.",
            "part1_rule": "Record stands if corrected seven-input stack fresh median r is at least the published exp17 record 0.6711 (within 0.001 rounding).",
            "part2_rule": "Set the record only if the fresh-seed paired interval of exact-S3 seven-input stack minus the current exp17 0.6711 record excludes zero (positive) and part 1 left all seven inputs sound.",
        },
        "part1_audit_and_rerun": part1,
        "part2_exact_s3_rest_swap": part2,
        "record_decision": record_decision,
        "verdict": verdict,
        "caveats": caveats,
    }

    out_path = RES / "exp20_record_audit_results.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    (SITE / "exp20_record_audit_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", out_path, "record_set", record_set)
    print("part1 median", p1_med, "pair", p1_pair["median_delta_r_b_minus_a"], p1_pair["delta_r_ci95"], p1_pair["n_reps_b_better_r"])
    print("part2 median", p2s["median"], "ci", p2s["ci95_low"], p2s["ci95_high"], "pair vs record", p2_pair_record["median_delta_r_b_minus_a"], p2_pair_record["delta_r_ci95"], p2_pair_record["n_reps_b_better_r"])
    print("weights", json.dumps(w_exact7["by_input"], indent=1)[:1500])


if __name__ == "__main__":
    main()
