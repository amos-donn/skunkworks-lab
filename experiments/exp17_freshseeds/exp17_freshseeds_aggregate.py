"""Aggregate Experiment 17 fresh-seed validation results (aggregate only)."""
from __future__ import annotations

import datetime
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp17_freshseeds_common import (  # noqa: E402
    BASELINE_KEY, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EXP14_FRESH_SEED_BASE,
    FRESH17_SEED_BASE, FRESH17_SEEDS, FULL86_SCORE_KEY, MODEL_NAMES, OOF_DIR,
    ORIGINAL_SEED_BASE, PARTS_DIR, REPS, REST_SCORE_KEY, SCALE_SCORE_KEYS,
    SCALES, STACK6, STACK7, STACK_A_INPUTS, STACK_B_INPUTS, load_exp16_results,
    load_exp17_design_and_splits, load_exp17_parts, paired_compare, pearson,
    summarize_model,
)

PARTS = PARTS_DIR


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


def enrich_paired(p):
    if not p:
        return p
    ci = p["delta_r_ci95"]
    p["interval_excludes_zero"] = bool(ci[0] > 0.0 or ci[1] < 0.0)
    p["beats_comparison_interval_excludes_zero"] = bool(ci[0] > 0.0)
    p["worse_than_comparison_interval_excludes_zero"] = bool(ci[1] < 0.0)
    return p


def weight_analysis(all_folds, stack_key, inputs):
    out = {}
    for inp in inputs:
        vals = np.array([f[stack_key]["weights_by_input"][inp] for f in all_folds], dtype=float)
        out[inp] = {
            **distribution(vals),
            "n_nonzero": int(np.sum(vals > 1e-12)),
            "fraction_nonzero": round(float(np.mean(vals > 1e-12)), 4),
            "n_weight_ge_0_01": int(np.sum(vals >= 0.01)),
            "fraction_weight_ge_0_01": round(float(np.mean(vals >= 0.01)), 4),
            "n_weight_ge_0_05": int(np.sum(vals >= 0.05)),
            "fraction_weight_ge_0_05": round(float(np.mean(vals >= 0.05)), 4),
        }
    intercepts = np.array([f[stack_key]["intercept"] for f in all_folds], dtype=float)
    sums = np.array([f[stack_key]["sum_weights"] for f in all_folds], dtype=float)
    consistent = [
        inp for inp in inputs
        if out[inp]["fraction_nonzero"] >= 0.90 and out[inp]["median"] >= 0.01
    ]
    return {
        "inputs": list(inputs),
        "by_input": out,
        "intercept": distribution(intercepts),
        "sum_weights": distribution(sums),
        "consistent_nonzero_rule": (
            "A scale gets a consistent nonzero weight if its NNLS weight is > 0 in at least 90% of "
            "the 200 outer folds and its median weight is at least 0.01."
        ),
        "consistent_nonzero_inputs": consistent,
        "consistent_nonzero_scales": [inp for inp in consistent if inp.startswith("schaefer")],
    }


def pearson_from_stats(stats):
    """Pearson r from aggregate sums [n, sx, sy, sxy, sxx, syy]."""
    n, sx, sy, sxy, sxx, syy = stats
    cov = sxy - sx * sy / n
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    return float(cov / np.sqrt(vx * vy))


def fold_bootstrap(parts, splits, y, which="stack7", draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    fold_stats = []
    groups = []
    start = 0
    for p in parts:
        rep = int(p["rep"])
        oof_path = Path(OOF_DIR) / f"rep{rep:02d}.npz"
        d = np.load(oof_path)
        oof = d[which].astype(np.float64)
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

    # Stratified outer-fold bootstrap: within each of the 20 split designs,
    # resample its 10 outer folds with replacement; pool all 200 resampled folds.
    local = rng.integers(0, 10, size=(draws, REPS, 10))
    group_starts = np.array([g[0] for g in groups], dtype=int)[None, :, None]
    ids = (group_starts + local).reshape(draws, -1)
    counts = np.zeros((draws, n_folds), dtype=np.float64)
    np.add.at(counts, (np.repeat(np.arange(draws), ids.shape[1]), ids.reshape(-1)), 1.0)
    agg = counts @ fold_stats
    r_strat = np.array([pearson_from_stats(row) for row in agg], dtype=float)

    # Sensitivity: unstratified resample of all 200 outer folds.
    ids2 = rng.integers(0, n_folds, size=(draws, n_folds))
    counts2 = np.zeros((draws, n_folds), dtype=np.float64)
    np.add.at(counts2, (np.repeat(np.arange(draws), n_folds), ids2.reshape(-1)), 1.0)
    agg2 = counts2 @ fold_stats
    r_unstrat = np.array([pearson_from_stats(row) for row in agg2], dtype=float)

    return {
        "which": which,
        "n_draws": int(draws),
        "rng_seed": int(seed),
        "n_outer_folds": int(n_folds),
        "observed_pooled_r_all_folds": round(float(pearson_from_stats(fold_stats.sum(0))), 6),
        "stratified_by_split_design": {
            "method": (
                "Within each of the 20 fresh split designs, resample its 10 outer folds with replacement "
                "(10 draws per design, 200 folds per draw); pool all resampled outer-fold predictions and "
                "targets and compute pooled OOF Pearson r. 1,000 draws, fixed RNG seed."
            ),
            "median": round(float(np.median(r_strat)), 6),
            "mean": round(float(r_strat.mean()), 6),
            "ci95": [round(float(np.percentile(r_strat, 2.5)), 6), round(float(np.percentile(r_strat, 97.5)), 6)],
            "q2_5": round(float(np.percentile(r_strat, 2.5)), 6),
            "q97_5": round(float(np.percentile(r_strat, 97.5)), 6),
        },
        "unstratified_all_200_folds_sensitivity": {
            "method": (
                "Resample all 200 outer folds with replacement (200 folds per draw), pool predictions and "
                "targets, compute pooled OOF Pearson r. 1,000 draws, same RNG stream."
            ),
            "median": round(float(np.median(r_unstrat)), 6),
            "mean": round(float(r_unstrat.mean()), 6),
            "ci95": [round(float(np.percentile(r_unstrat, 2.5)), 6), round(float(np.percentile(r_unstrat, 97.5)), 6)],
            "q2_5": round(float(np.percentile(r_unstrat, 2.5)), 6),
            "q97_5": round(float(np.percentile(r_unstrat, 97.5)), 6),
        },
    }


def split_design_bootstrap(rvals, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(int(seed) + 17)
    r = np.array(rvals, dtype=float)
    meds = []
    for _ in range(int(draws)):
        meds.append(np.median(r[rng.integers(0, len(r), size=len(r))]))
    return {
        "method": "Non-parametric bootstrap of the 20 fresh split-design r values (median across designs), 1,000 draws.",
        "n_draws": int(draws),
        "rng_seed": int(seed) + 17,
        "median": round(float(np.median(meds)), 6),
        "ci95": [round(float(np.percentile(meds, 2.5)), 6), round(float(np.percentile(meds, 97.5)), 6)],
    }


def main():
    parts = load_exp17_parts()
    design, splits, seed_check = load_exp17_design_and_splits()
    data = design["data"]
    y = data["cohort"]["y"]
    n = data["n"]
    all_folds = [f for p in parts for f in p["folds"]]
    exp16 = load_exp16_results()

    reps = {m: [dict(p["metrics"][m], rep=int(p["rep"])) for p in parts] for m in MODEL_NAMES}

    # Original exp16 reference comparisons computed from its replicates, for side-by-side context.
    om = exp16["models"]
    orig7_vs_base = enrich_paired(paired_compare(
        om["scale1000_task_score"], om[STACK7], f"orig {STACK7} - orig task baseline"
    ))
    orig7_vs_six = enrich_paired(paired_compare(
        om[STACK6], om[STACK7], f"orig {STACK7} - orig {STACK6}"
    ))
    orig6_vs_base = enrich_paired(paired_compare(
        om["scale1000_task_score"], om[STACK6], f"orig {STACK6} - orig task baseline"
    ))

    model_meta = {
        "scale100_task_score": ("Schaefer-100 task ridge score alone on fresh seeds (700 features), same exp11 protocol.", 1, 700),
        "scale200_task_score": ("Schaefer-200 task ridge score alone on fresh seeds (1,400 features), same exp11 protocol.", 1, 1400),
        "scale400_task_score": ("Schaefer-400 task ridge score alone on fresh seeds (2,800 features), same exp11 protocol.", 1, 2800),
        "scale600_task_score": ("Schaefer-600 task ridge score alone on fresh seeds (4,200 features), same exp11 protocol.", 1, 4200),
        "scale1000_task_score": (
            "Same-fold task baseline: Schaefer-1000 all-7-task ridge score rebuilt from scratch on the fresh seeds "
            "(6,986 features; same exp11 baseline recipe, original-seed median r = 0.6444).", 1, 6986),
        "rest_block_score": (
            "Rest-block ridge score on fresh seeds: exp8/exp12 Glasser-360 rest FC block (64,620 edges), row-z per subject, "
            "same folds/covariates/inner alpha tuning.", 1, 64620),
        "full86_contrast_score": (
            "86-contrast full task ridge score on fresh seeds: all 86 contrast maps x 998 Schaefer-1000 parcels "
            "(85,828 features), same folds/covariates/inner alpha tuning.", 1, 85828),
        STACK6: (
            "Nested NNLS stack (non-negative weights, free intercept) of the five Schaefer scale task scores + rest block "
            "(6 inputs), weights learned on inner-OOF scores inside each fresh outer-training fold.", 6, 6),
        STACK7: (
            "Nested NNLS stack of the five Schaefer scale task scores + rest block + 86-contrast ridge score "
            "(7 inputs: six task scores plus rest), weights learned on inner-OOF scores inside each fresh outer-training fold.", 7, 7),
    }
    models = {}
    for m in MODEL_NAMES:
        nfeat = model_meta[m][1]
        models[m] = {
            "meta": {
                "model": m,
                "description": model_meta[m][0],
                "n_features": nfeat,
                "underlying_features": model_meta[m][2],
                "stack_or_score": "stack" if m.startswith("nnls_") else "score",
                "is_same_fold_task_baseline": bool(m == BASELINE_KEY),
            },
            "summary": summarize_model(
                reps[m], n, nfeat, REPS,
                sum(float(p.get("runtime_s", 0.0)) for p in parts) if m.startswith("nnls_") else 0.0,
            ),
            "replicates": reps[m],
        }

    # Required fresh-seed paired comparisons.
    fresh7_vs_base = enrich_paired(paired_compare(
        models[BASELINE_KEY], models[STACK7], f"fresh {STACK7} - fresh same-fold task baseline"
    ))
    fresh7_vs_six = enrich_paired(paired_compare(
        models[STACK6], models[STACK7], f"fresh {STACK7} - fresh {STACK6}"
    ))
    fresh6_vs_base = enrich_paired(paired_compare(
        models[BASELINE_KEY], models[STACK6], f"fresh {STACK6} - fresh same-fold task baseline"
    ))
    paired = {
        "seven_vs_fresh_task_baseline": fresh7_vs_base,
        "seven_vs_fresh_five_scales_plus_rest": fresh7_vs_six,
        "six_vs_fresh_task_baseline": fresh6_vs_base,
        "original_exp16_seven_vs_task_baseline": orig7_vs_base,
        "original_exp16_seven_vs_five_scales_plus_rest": orig7_vs_six,
        "original_exp16_six_vs_task_baseline": orig6_vs_base,
    }

    # Weights on fresh seeds and stability versus exp16 original seeds.
    weights = {
        STACK6: weight_analysis(all_folds, "stack_scales_rest", STACK_A_INPUTS),
        STACK7: weight_analysis(all_folds, "stack_scales_full86_rest", STACK_B_INPUTS),
    }
    stability = {}
    for stack_key, inputs in [(STACK6, STACK_A_INPUTS), (STACK7, STACK_B_INPUTS)]:
        ow = exp16["weights_across_outer_folds"][stack_key]
        rows = {}
        for inp in inputs:
            f = weights[stack_key]["by_input"][inp]
            o = ow["by_input"][inp]
            rows[inp] = {
                "fresh_median": f["median"],
                "fresh_fraction_nonzero": f["fraction_nonzero"],
                "fresh_n_nonzero": f["n_nonzero"],
                "fresh_n_folds": f["n_folds"],
                "original_exp16_median": o["median"],
                "original_exp16_fraction_nonzero": o["fraction_nonzero"],
                "original_exp16_n_nonzero": o["n_nonzero"],
                "original_exp16_n_folds": o["n_folds"],
                "delta_median_fresh_minus_original": round(f["median"] - o["median"], 4),
                "delta_fraction_nonzero_fresh_minus_original": round(f["fraction_nonzero"] - o["fraction_nonzero"], 4),
            }
        stability[stack_key] = {
            "by_input": rows,
            "fresh_consistent_nonzero_scales": weights[stack_key]["consistent_nonzero_scales"],
            "original_exp16_consistent_nonzero_scales": ow["consistent_nonzero_scales"],
            "same_consistent_nonzero_scales": weights[stack_key]["consistent_nonzero_scales"] == ow["consistent_nonzero_scales"],
        }

    # Outer-fold bootstrap on the fresh seven-input stack r.
    boot = fold_bootstrap(parts, splits, y, which="stack7")
    boot["stack7_split_design_median_bootstrap_sensitivity"] = split_design_bootstrap(
        [x["r"] for x in reps[STACK7]]
    )
    boot["point_estimates"] = {
        "fresh_stack7_median_r_across_20_designs": models[STACK7]["summary"]["r"]["median"],
        "fresh_stack7_mean_r_across_20_designs": round(float(np.mean([x["r"] for x in reps[STACK7]])), 6),
        "fresh_stack7_pooled_r_all_200_folds": boot["observed_pooled_r_all_folds"],
    }

    # Record decision: only if both fresh paired intervals exclude zero in the
    # positive direction (versus same-fold baseline and versus five-scale+rest).
    ci_base = fresh7_vs_base["delta_r_ci95"]
    ci_six = fresh7_vs_six["delta_r_ci95"]
    base_excludes = bool(ci_base[0] > 0.0)
    six_excludes = bool(ci_six[0] > 0.0)
    record_set = bool(base_excludes and six_excludes)
    r7 = models[STACK7]["summary"]["r"]
    r6 = models[STACK6]["summary"]["r"]
    rb = models[BASELINE_KEY]["summary"]["r"]
    boot_ci = boot["stratified_by_split_design"]["ci95"]
    boot_plain = (
        f"Outer-fold bootstrap on the fresh seven-input stack: pooled OOF r = {boot['observed_pooled_r_all_folds']:.4f}; "
        f"95% interval {boot_ci[0]:.4f}–{boot_ci[1]:.4f} (1,000 stratified draws of the 200 outer folds)."
    )
    if record_set:
        record_line = (
            f"Record line now uses the seven-input nested stack (five Schaefer task scales + rest block + 86-contrast ridge score) "
            f"on 20 fresh family-batch-grouped split seeds not used in exp11-16: median r = {r7['median']:.4f} "
            f"(95% CI {r7['ci95_low']:.4f}–{r7['ci95_high']:.4f}); same-fold task baseline r = {rb['median']:.4f} "
            f"(original exp11 baseline 0.6444); paired Δr = {fresh7_vs_base['median_delta_r_b_minus_a']:+.4f} "
            f"[{ci_base[0]:+.4f}, {ci_base[1]:+.4f}], {fresh7_vs_base['n_reps_b_better_r']}/20 improved; "
            f"outer-fold bootstrap 95% interval {boot_ci[0]:.4f}–{boot_ci[1]:.4f}. Uses one cohort "
            f"(HCP Young Adult, n=960); no cross-cohort claim."
        )
        hero_action = (
            "Record set: fresh-seed paired intervals exclude zero against both the same-fold task baseline and the "
            "five-scale + rest stack. Hero updated to the seven-input fresh-seed median r with its CI, baseline, paired "
            "interval, improved count, bootstrap CI and one-cohort statement."
        )
        owner_needs = (
            "No new data or service is needed. The fresh-seed check held, so the record line moves from nested lean 0.649 "
            "to the fresh seven-input stack. Record wording must state that it uses one cohort (HCP Young Adult, n=960). "
            "If budget remains, an external cohort is the next validation step; no more tuning on these same-cohort scores."
        )
    else:
        record_line = (
            "Record not changed: the fresh-seed paired interval against the same-fold task baseline does not exclude zero "
            f"(seven-input median r = {r7['median']:.4f}, baseline {rb['median']:.4f}, Δr "
            f"{fresh7_vs_base['median_delta_r_b_minus_a']:+.4f} [{ci_base[0]:+.4f}, {ci_base[1]:+.4f}], "
            f"{fresh7_vs_base['n_reps_b_better_r']}/20 improved). Hero stays at nested lean 0.649 with baseline 0.644."
        )
        hero_action = (
            "Record not set: the fresh-seed paired interval against the same-fold task baseline includes zero. "
            "Hero left unchanged at the existing nested-lean record line."
        )
        owner_needs = (
            "No new data or service is needed. The fresh-seed check did not hold, so the hero stays at nested lean 0.649 "
            "with baseline 0.644. Do not promote the seven-input stack to the record line; report it as a candidate."
        )

    plain_answer = (
        f"On 20 new fresh family-batch-grouped split seeds (disjoint from exp11-16), the seven-input nested stack gives "
        f"median r = {r7['median']:.4f} [95% CI {r7['ci95_low']:.4f}, {r7['ci95_high']:.4f}], R² = "
        f"{models[STACK7]['summary']['r2']['median']:.4f}, MAE = {models[STACK7]['summary']['mae']['median']:.2f}. "
        f"Against the same-fold task baseline (r = {rb['median']:.4f}): Δr = {fresh7_vs_base['median_delta_r_b_minus_a']:+.4f} "
        f"[{ci_base[0]:+.4f}, {ci_base[1]:+.4f}], improved {fresh7_vs_base['n_reps_b_better_r']}/20, "
        f"ΔR² = {fresh7_vs_base['median_delta_r2_b_minus_a']:+.4f}, ΔMAE = {fresh7_vs_base['median_delta_mae_b_minus_a']:+.3f}. "
        f"Against the same-fold five-scale + rest stack (r = {r6['median']:.4f}): Δr = {fresh7_vs_six['median_delta_r_b_minus_a']:+.4f} "
        f"[{ci_six[0]:+.4f}, {ci_six[1]:+.4f}], improved {fresh7_vs_six['n_reps_b_better_r']}/20, "
        f"ΔR² = {fresh7_vs_six['median_delta_r2_b_minus_a']:+.4f}, ΔMAE = {fresh7_vs_six['median_delta_mae_b_minus_a']:+.3f}. "
        + ("Both fresh-seed paired intervals exclude zero; the fresh-seed check holds." if record_set else
           ("The fresh-seed interval against the task baseline excludes zero, but the comparison against five scales + rest does not." if base_excludes else
            "The fresh-seed paired interval against the task baseline includes zero; the fresh-seed check does not hold."))
    )

    weights_plain = (
        f"Fresh seven-input stack weights: "
        + "; ".join(
            f"{inp} median {weights[STACK7]['by_input'][inp]['median']:.4f}, nonzero {weights[STACK7]['by_input'][inp]['n_nonzero']}/200"
            for inp in STACK_B_INPUTS
        )
        + f". Fresh consistent nonzero scales: {', '.join(weights[STACK7]['consistent_nonzero_scales']) or 'none'} "
        f"(exp16 original: {', '.join(exp16['weights_across_outer_folds'][STACK7]['consistent_nonzero_scales']) or 'none'})."
    )

    verdict = {
        "plain_answer": plain_answer,
        "record_set": record_set,
        "record_line": record_line,
        "hero_action": hero_action,
        "weights_plain": weights_plain,
        "bootstrap_plain": boot_plain,
        "owner_needs": owner_needs,
        "criteria": {
            "fresh_paired_interval_vs_task_baseline_excludes_zero": base_excludes,
            "fresh_paired_interval_vs_five_scales_plus_rest_excludes_zero": six_excludes,
            "rule_used": "Record is set only if the fresh-seed paired interval excludes zero versus the same-fold task baseline and versus the five-scale + rest stack, both positive.",
        },
    }

    out = {
        "meta": {
            "experiment": "Experiment 17 - Fresh-seed validation of the seven-input multi-atlas stack",
            "built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target": "CogTotalComp_AgeAdj",
            "n": n,
            "n_reps": REPS,
            "headline_cv": "family-batch-grouped 10-fold (family10), 20 fresh exp17 split seeds",
            "fresh_seed_base": FRESH17_SEED_BASE,
            "fresh_seeds": FRESH17_SEEDS,
            "note": (
                "Aggregate-only JSON: split-level metrics, paired split-design deltas, per-fold NNLS weights, "
                "fold-bootstrap summaries and alpha summaries; no subject rows, subject IDs, raw features or credentials."
            ),
        },
        "protocol": {
            "cohort": "Same 960 all-7-task-complete HCP Young Adult subjects, target, order and covariates as Experiments 11-16.",
            "fresh_seeds": (
                "20 new family-batch-grouped split seeds, base 20270103 + 1000*r (r=0..19), 10 folds each (200 outer folds). "
                "Every seed is disjoint from the original exp11-13/15-16 seeds (base 20261231) and from the exp14 fresh seeds "
                "(base 20270101); overlap counts are in seed_disjointness."
            ),
            "task_scores": (
                "Five Schaefer 7-network task ridge scores (100, 200, 400, 600, 1000 parcels; 700, 1,400, 2,800, 4,200, 6,986 "
                "features) rebuilt from exp11 raw matrices with the same per-subject row-z, covariates, outer-training "
                "residualisation/column standardisation and inner 4-fold alpha tuning (grid 0.01..100000)."
            ),
            "baseline": (
                "Same-fold task baseline is the Schaefer-1000 all-7-task ridge score rebuilt from scratch on the fresh folds "
                "(exp11 baseline recipe; original-seed median r = 0.6444)."
            ),
            "rest_and_full86": (
                "Rest block: exp8/exp12 Glasser-360 rest FC (64,620 edges), row-z per subject, same folds/covariates/inner alpha "
                "tuning. 86-contrast score: exp13 all-contrast Schaefer-1000 matrix (85,828 features), same folds/covariates/inner alpha tuning."
            ),
            "nnls_stack": (
                "For each fresh outer fold, every base score gives inner-OOF predictions on outer-training rows and outer-test "
                "predictions from fits on the full outer-training fold. NNLS (non-negative weights, free intercept) is learned on "
                "inner-OOF base scores and y of outer-training rows only, then applied to outer-test base scores. "
                "Six-input stack: five scale scores + rest block. Seven-input stack: five scale scores + rest block + 86-contrast score "
                "(six task scores plus rest). The outer-test fold never enters scaling, alpha tuning, stack weights or intercept."
            ),
            "bootstrap": (
                "Outer-fold bootstrap on the fresh seven-input stack OOF predictions: within each of the 20 fresh split designs, "
                "resample its 10 outer folds with replacement (10 draws per design; 200 resampled folds per draw); pool predictions "
                "and targets and compute pooled OOF Pearson r; 1,000 draws with fixed RNG seed 20270103. An unstratified "
                "200-fold bootstrap and a split-design median bootstrap are reported as sensitivity checks."
            ),
            "covariates": (
                "Age, sex and seven task motions, same covariate component as exp11-16. No motion_rest was used; the covariate "
                "question was not rerun."
            ),
            "stack_inputs_six": STACK_A_INPUTS,
            "stack_inputs_seven": STACK_B_INPUTS,
            "rest_edges": 64620,
            "n_contrasts": 86,
            "n_parcels": 998,
            "n_features_full_contrast_matrix": 85828,
            "reference_original_task_baseline_r": 0.6444,
        },
        "seed_disjointness": seed_check,
        "validation": {
            "all_scales_rebuilt_from_exp11_raw_matrices": True,
            "baseline_is_schaefer1000_scale_score": True,
            "n_outer_folds": int(len(all_folds)),
            "per_rep_seed_check": {
                "fresh_seeds_recorded": [int(p["seed"]) for p in parts],
                "match_protocol_seeds": [int(p["seed"]) for p in parts] == FRESH17_SEEDS,
            },
            "oof_cache_files": [f"rep{r:02d}.npz" for r in range(REPS)],
        },
        "models": models,
        "paired": paired,
        "weights_across_outer_folds": weights,
        "weight_stability_vs_exp16_original": stability,
        "bootstrap": boot,
        "record_decision": {
            "record_set": record_set,
            "fresh_seven_vs_task_baseline_interval_excludes_zero": base_excludes,
            "fresh_seven_vs_five_scales_plus_rest_interval_excludes_zero": six_excludes,
            "rule_used": verdict["criteria"]["rule_used"],
            "record_line": record_line,
            "hero_action": hero_action,
        },
        "side_by_side_original_vs_fresh": {
            "note": "Each row has original exp16 seeds and fresh exp17 seeds computed on the same-fold reference and stack within each seed set.",
            "seven_vs_task_baseline": {
                "original_exp16": orig7_vs_base,
                "fresh_exp17": fresh7_vs_base,
            },
            "seven_vs_five_scales_plus_rest": {
                "original_exp16": orig7_vs_six,
                "fresh_exp17": fresh7_vs_six,
            },
            "median_r": {
                "task_baseline": {"original_exp16": om[BASELINE_KEY]["summary"]["r"]["median"], "fresh_exp17": rb["median"]},
                STACK6: {"original_exp16": om[STACK6]["summary"]["r"]["median"], "fresh_exp17": r6["median"]},
                STACK7: {"original_exp16": om[STACK7]["summary"]["r"]["median"], "fresh_exp17": r7["median"]},
            },
        },
        "beat_summary": {
            "fresh_seven_beats_task_baseline_interval_excludes_zero": base_excludes,
            "fresh_seven_beats_five_scales_plus_rest_interval_excludes_zero": six_excludes,
            "any_fresh_seven_interval_excludes_zero": bool(base_excludes or six_excludes),
            "record_set": record_set,
        },
        "verdict": verdict,
        "caveats": [
            "Single cohort (HCP Young Adult, n=960). All split-design intervals are paired intervals over 20 fresh family-batch-grouped split designs of the same subjects; the outer-fold bootstrap resamples the 200 outer folds and is not an external-cohort or subject-sampling interval.",
            "The 20 fresh seeds are new (base 20270103 + 1000*r) and disjoint from original exp11-13/15-16 seeds and exp14 fresh seeds. They are not new subjects or new data.",
            "The five scale task scores are built from the same seven contrast maps at different Schaefer parcellation scales; the 86-contrast score includes those maps. The seven-input stack is still same-cohort task activation plus rest FC, not a new task or external cohort.",
            "NNLS weights and intercept are learned on inner-OOF scores inside each outer-training fold only; outer-test folds never enter feature scaling, alpha tuning, stack weights or the intercept. All fresh base scores were rebuilt from raw matrices on the fresh folds, not copied from exp16.",
            "The outer-fold bootstrap pools resampled outer folds; because the same subjects appear in different split designs, it measures fold-level stability and is not a subject-level confidence interval.",
            "No motion_rest was used; covariates stay age, sex and seven task motions as in exp11-16. The covariate question belongs to the other chat and was not rerun here.",
            "No cross-cohort claim. If the record is set, it is a within-cohort record line and states that it uses one cohort.",
        ],
    }

    out_path = RES / "exp17_freshseeds_results.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(out_path)
    SITE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, SITE / "exp17_freshseeds_results.json")

    print("wrote", out_path, "and site copy")
    print("seed check", json.dumps(seed_check)[:500])
    for key, label in [(BASELINE_KEY, "baseline"), (STACK6, "stack6"), (STACK7, "stack7")]:
        s = models[key]["summary"]
        print(f"{label}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f}")
    print("fresh7 vs base", json.dumps(fresh7_vs_base, indent=2))
    print("fresh7 vs six", json.dumps(fresh7_vs_six, indent=2))
    print("original7 vs base", json.dumps(orig7_vs_base, indent=2))
    print("original7 vs six", json.dumps(orig7_vs_six, indent=2))
    print("fresh weights stack7", json.dumps(weights[STACK7], indent=2))
    print("stability stack7", json.dumps(stability[STACK7], indent=2))
    print("bootstrap", json.dumps(boot, indent=2))
    print("verdict", json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
