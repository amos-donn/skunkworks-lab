"""Aggregate Experiment 16 multi-atlas scale stacking results (aggregate only)."""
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
from exp16_multiatlas_common import (  # noqa: E402
    FULL86_SCORE_KEY, MODEL_NAMES, MODEL_SCALES_FULL86_REST, MODEL_SCALES_REST,
    OLD_SEED_BASE, PARTS_DIR, REPS, REST_SCORE_KEY, SCALE_SCORE_KEYS, SCALES,
    STACK_A_INPUTS, STACK_B_INPUTS, TARGET_MODEL, LEAN_MODEL, load_exp14_original_parts,
    load_exp15_original_parts, load_exp16_design_and_splits, metrics_from_oof,
    paired_compare, summarize_model,
)

PARTS = PARTS_DIR
EXP14_STACK_REF = "exp14_stack_reference"
EXP14_LEAN_REF = "exp14_nested_lean_reference"
ALL_MODEL_KEYS = [EXP14_STACK_REF, EXP14_LEAN_REF] + MODEL_NAMES

UNDERLYING_FEATURES = {
    SCALE_SCORE_KEYS[100]: 700,
    SCALE_SCORE_KEYS[200]: 1400,
    SCALE_SCORE_KEYS[400]: 2800,
    SCALE_SCORE_KEYS[600]: 4200,
    SCALE_SCORE_KEYS[1000]: 6986,
    REST_SCORE_KEY: 64620,
    FULL86_SCORE_KEY: 85828,
    MODEL_SCALES_REST: 6,
    MODEL_SCALES_FULL86_REST: 7,
}


def load_parts():
    parts = []
    for r in range(REPS):
        p = Path(PARTS) / f"rep{r:02d}.json"
        if not p.exists():
            raise RuntimeError(f"missing exp16 part {p}")
        parts.append(json.loads(p.read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def distribution(vals):
    a = np.array(vals, dtype=float)
    return {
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
    vals_by_input = {}
    for inp in inputs:
        vals = np.array([f[stack_key]["weights_by_input"][inp] for f in all_folds], dtype=float)
        vals_by_input[inp] = vals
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
        "consistent_nonzero_scales": [
            inp for inp in consistent if inp.startswith("schaefer")
        ],
    }


def main():
    parts = load_parts()
    design, splits, seeds, parts14, parts15 = load_exp16_design_and_splits()
    n = 960
    all_folds = [f for p in parts for f in p["folds"]]

    # Reference replicates from exp14 original parts.
    ref_reps = {
        EXP14_STACK_REF: [dict(p["metrics"][TARGET_MODEL], rep=int(p["rep"])) for p in parts14],
        EXP14_LEAN_REF: [dict(p["metrics"][LEAN_MODEL], rep=int(p["rep"])) for p in parts14],
    }
    reps = dict(ref_reps)
    for m in MODEL_NAMES:
        reps[m] = [dict(p["metrics"][m], rep=int(p["rep"])) for p in parts]

    # Validation: per-scale rebuilds against exp11 replicates.
    exp11_val = {}
    for res in SCALES:
        key = SCALE_SCORE_KEYS[res]
        e11 = json.loads((RES / f"exp11_all_tasks_schaefer{res}_n960_family10.json").read_text())
        e11_reps = e11["replicates"]
        our_reps = reps[key]
        exp11_val[f"schaefer{res}"] = {
            "exp11_median_r": round(float(e11["summary"]["r"]["median"]), 6),
            "rebuilt_median_r": round(float(np.median([x["r"] for x in our_reps])), 6),
            "max_abs_r_diff_vs_exp11": float(max(abs(a["r"] - b["r"]) for a, b in zip(our_reps, e11_reps))),
            "max_abs_r2_diff_vs_exp11": float(max(abs(a["r2"] - b["r2"]) for a, b in zip(our_reps, e11_reps))),
            "max_abs_mae_diff_vs_exp11": float(max(abs(a["mae"] - b["mae"]) for a, b in zip(our_reps, e11_reps))),
            "max_abs_alpha_diff_vs_exp11": float(max(
                abs(f["alphas"][f"schaefer{res}"] - float(a))
                for p in parts for fi, f in enumerate(p["folds"])
                for a in [e11_reps[int(p["rep"])]["alphas"][fi]]
            )),
        }

    # Validation: full 86-contrast score against exp15's full86 reference.
    full86_r_diff = float(max(
        abs(p["metrics"][FULL86_SCORE_KEY]["r"] - q["metrics"]["full86_ridge_score_linear"]["r"])
        for p, q in zip(parts, parts15)
    ))
    full86_r2_diff = float(max(
        abs(p["metrics"][FULL86_SCORE_KEY]["r2"] - q["metrics"]["full86_ridge_score_linear"]["r2"])
        for p, q in zip(parts, parts15)
    ))
    full86_mae_diff = float(max(
        abs(p["metrics"][FULL86_SCORE_KEY]["mae"] - q["metrics"]["full86_ridge_score_linear"]["mae"])
        for p, q in zip(parts, parts15)
    ))
    full86_alpha_diff = float(max(
        abs(p["folds"][fi]["alphas"]["full86"] - float(q["folds"][fi]["alpha_full86"]))
        for p, q in zip(parts, parts15) for fi in range(len(p["folds"]))
    ))
    rest_alpha_diff_14 = float(max(
        abs(p["folds"][fi]["alphas"]["rest"] - float(q["folds"][fi]["alpha_rest"]))
        for p, q in zip(parts, parts14) for fi in range(len(p["folds"]))
    ))
    rest_alpha_diff_15 = float(max(
        abs(p["folds"][fi]["alphas"]["rest"] - float(q["folds"][fi]["alpha_rest"]))
        for p, q in zip(parts, parts15) for fi in range(len(p["folds"]))
    ))

    validation = {
        "design_check_schaefer1000_vs_exp13_selected7_max_abs": design["design_check_schaefer1000_vs_exp13_selected7_max_abs"],
        "scale_scores_vs_exp11": exp11_val,
        "full86_score_vs_exp15": {
            "max_abs_r_diff": full86_r_diff,
            "max_abs_r2_diff": full86_r2_diff,
            "max_abs_mae_diff": full86_mae_diff,
            "max_abs_alpha_diff": full86_alpha_diff,
        },
        "rest_alpha_max_abs_diff_vs_exp14": rest_alpha_diff_14,
        "rest_alpha_max_abs_diff_vs_exp15": rest_alpha_diff_15,
        "exp14_reference_replicates": {
            "exp14_stack_median_r": round(float(np.median([x["r"] for x in ref_reps[EXP14_STACK_REF]])), 6),
            "exp14_nested_lean_median_r": round(float(np.median([x["r"] for x in ref_reps[EXP14_LEAN_REF]])), 6),
        },
    }

    # Hyperparameters / alpha summaries.
    hyp = {}
    for res in SCALES:
        vals = [f["alphas"][f"schaefer{res}"] for f in all_folds]
        ch = Counter(float(v) for v in vals)
        hyp[f"schaefer{res}_alpha"] = {
            **distribution(vals),
            "counts": {str(k): int(v) for k, v in sorted(ch.items())},
        }
    for name in ["rest", "full86"]:
        vals = [f["alphas"][name] for f in all_folds]
        ch = Counter(float(v) for v in vals)
        hyp[f"{name}_alpha"] = {
            **distribution(vals),
            "counts": {str(k): int(v) for k, v in sorted(ch.items())},
        }

    weights = {
        MODEL_SCALES_REST: weight_analysis(all_folds, "stack_scales_rest", STACK_A_INPUTS),
        MODEL_SCALES_FULL86_REST: weight_analysis(all_folds, "stack_scales_full86_rest", STACK_B_INPUTS),
    }

    runtime = sum(float(p.get("runtime_s", 0.0)) for p in parts)

    model_meta = {
        EXP14_STACK_REF: (
            "Exp14 conditional NNLS stack of the nested-lean task ridge score and rest-block ridge score "
            "(2 inputs; original 20 exp13 split seeds); the task+rest stack to beat. Median r = 0.6526.", 2, None),
        EXP14_LEAN_REF: (
            "Exp14 nested-lean task ridge score alone (selected contrasts chosen inside each outer fold; "
            "original 20 split seeds); the nested lean comparison. Median r = 0.6487.", 1, None),
        SCALE_SCORE_KEYS[100]: (
            "Task ridge score rebuilt from the Schaefer-100 7-network atlas: 7 task blocks x 100 parcels "
            "(700 features), row-z per task block, same covariates and inner 4-fold alpha tuning as exp11.", 1, 700),
        SCALE_SCORE_KEYS[200]: (
            "Task ridge score rebuilt from the Schaefer-200 7-network atlas: 7 task blocks x 200 parcels "
            "(1,400 features), same protocol as exp11.", 1, 1400),
        SCALE_SCORE_KEYS[400]: (
            "Task ridge score rebuilt from the Schaefer-400 7-network atlas: 7 task blocks x 400 parcels "
            "(2,800 features), same protocol as exp11.", 1, 2800),
        SCALE_SCORE_KEYS[600]: (
            "Task ridge score rebuilt from the Schaefer-600 7-network atlas: 7 task blocks x 600 parcels "
            "(4,200 features), same protocol as exp11.", 1, 4200),
        SCALE_SCORE_KEYS[1000]: (
            "Task ridge score rebuilt from the Schaefer-1000 7-network atlas: 7 task blocks x 998 populated parcels "
            "(6,986 features), same protocol as exp11; matches the exp11 baseline score.", 1, 6986),
        REST_SCORE_KEY: (
            "Rest-block ridge score: exp8/exp12 Glasser-360 rest FC block (64,620 edges), row-z per subject, "
            "same outer folds, covariates and inner 4-fold alpha tuning as exp14.", 1, 64620),
        FULL86_SCORE_KEY: (
            "86-contrast full task ridge score: all 86 contrast maps x 998 Schaefer-1000 parcels (85,828 features), "
            "same outer folds, covariates and inner 4-fold alpha tuning as exp13-15.", 1, 85828),
        MODEL_SCALES_REST: (
            "Nested NNLS stack (non-negative weights, free intercept) of the five Schaefer scale task scores plus the "
            "rest-block ridge score (6 inputs). Weights and intercept learned on inner-OOF base scores inside each "
            "outer-training fold only; outer-test rows scored with those weights.", 6, 6),
        MODEL_SCALES_FULL86_REST: (
            "Same nested NNLS stack with the 86-contrast ridge score added: six task scores (five Schaefer scales + "
            "86-contrast score) plus the rest block = 7 inputs. Weights and intercept learned on inner-OOF base scores "
            "inside each outer-training fold only.", 7, 7),
    }

    models = {}
    for m in ALL_MODEL_KEYS:
        nfeat = model_meta[m][1]
        underlying = model_meta[m][2]
        models[m] = {
            "meta": {
                "model": m,
                "description": model_meta[m][0],
                "n_features": nfeat,
                "stack_or_score": "reference" if m in (EXP14_STACK_REF, EXP14_LEAN_REF) else (
                    "stack" if m.startswith("nnls_") else "score"),
                "underlying_features": underlying,
            },
            "summary": summarize_model(
                reps[m], n, nfeat, REPS, runtime if m not in (EXP14_STACK_REF, EXP14_LEAN_REF) else 0.0
            ),
            "replicates": reps[m],
        }
        if m in weights:
            models[m]["weights_across_outer_folds"] = weights[m]
    for res in SCALES:
        models[SCALE_SCORE_KEYS[res]]["meta"]["scale_parcels"] = res

    # Paired comparisons for all exp16 models vs the two exp14 references.
    exp16_models = list(MODEL_NAMES)
    paired_vs_stack = {}
    paired_vs_lean = {}
    for m in exp16_models:
        p = paired_compare(models[EXP14_STACK_REF], models[m], f"{m} - {EXP14_STACK_REF}")
        paired_vs_stack[m] = enrich_paired(p)
        p = paired_compare(models[EXP14_LEAN_REF], models[m], f"{m} - {EXP14_LEAN_REF}")
        paired_vs_lean[m] = enrich_paired(p)
    # Also the exp14 stack vs nested lean comparison for context.
    paired_refs = enrich_paired(paired_compare(
        models[EXP14_LEAN_REF], models[EXP14_STACK_REF], f"{EXP14_STACK_REF} - {EXP14_LEAN_REF}"
    ))
    paired_full86_added = enrich_paired(paired_compare(
        models[MODEL_SCALES_REST], models[MODEL_SCALES_FULL86_REST],
        f"{MODEL_SCALES_FULL86_REST} - {MODEL_SCALES_REST}",
    ))

    # Plain verdict, computed directly from the results.
    s6 = models[MODEL_SCALES_REST]["summary"]
    s7 = models[MODEL_SCALES_FULL86_REST]["summary"]
    s_ref = models[EXP14_STACK_REF]["summary"]
    s_lean = models[EXP14_LEAN_REF]["summary"]
    p6 = paired_vs_stack[MODEL_SCALES_REST]
    p7 = paired_vs_stack[MODEL_SCALES_FULL86_REST]
    p6_lean = paired_vs_lean[MODEL_SCALES_REST]
    p7_lean = paired_vs_lean[MODEL_SCALES_FULL86_REST]
    p_add = paired_full86_added
    b6 = p6["beats_comparison_interval_excludes_zero"]
    b7 = p7["beats_comparison_interval_excludes_zero"]
    consistent_a = weights[MODEL_SCALES_REST]["consistent_nonzero_scales"]
    consistent_b = weights[MODEL_SCALES_FULL86_REST]["consistent_nonzero_scales"]
    all_scales_consistent_any = sorted(set(consistent_a) | set(consistent_b))

    def wfmt(inp):
        w = weights[MODEL_SCALES_REST]["by_input"][inp]
        nb = weights[MODEL_SCALES_FULL86_REST]["by_input"].get(inp)
        txt = f"{inp}: median {w['median']:.3f} (nonzero in {100*w['fraction_nonzero']:.0f}% of folds)"
        if nb:
            txt += f"; with 86-score added median {nb['median']:.3f} (nonzero in {100*nb['fraction_nonzero']:.0f}%)"
        return txt

    if not b6 and not b7:
        plain_answer = (
            f"Nothing beats 0.6526 with a paired 95% interval excluding zero. "
            f"The five-scale + rest stack gives median r = {s6['r']['median']:.4f} vs exp14 stack {s_ref['r']['median']:.4f} "
            f"(Δr = {p6['median_delta_r_b_minus_a']:+.4f}, 95% interval [{p6['delta_r_ci95'][0]:+.4f}, {p6['delta_r_ci95'][1]:+.4f}], "
            f"{p6['n_reps_b_better_r']}/20 improved). Adding the 86-contrast score gives median r = {s7['r']['median']:.4f} "
            f"(Δr vs exp14 stack = {p7['median_delta_r_b_minus_a']:+.4f}, 95% interval "
            f"[{p7['delta_r_ci95'][0]:+.4f}, {p7['delta_r_ci95'][1]:+.4f}], {p7['n_reps_b_better_r']}/20 improved)."
        )
    elif b7 and not b6:
        plain_answer = (
            f"The five-scale + rest stack does not beat 0.6526 with a paired 95% interval excluding zero "
            f"(median r = {s6['r']['median']:.4f}; Δr vs exp14 stack = {p6['median_delta_r_b_minus_a']:+.4f}, "
            f"95% interval [{p6['delta_r_ci95'][0]:+.4f}, {p6['delta_r_ci95'][1]:+.4f}], {p6['n_reps_b_better_r']}/20 improved). "
            f"Adding the 86-contrast ridge score does beat it: median r = {s7['r']['median']:.4f}, "
            f"Δr vs exp14 stack = {p7['median_delta_r_b_minus_a']:+.4f}, 95% interval "
            f"[{p7['delta_r_ci95'][0]:+.4f}, {p7['delta_r_ci95'][1]:+.4f}], {p7['n_reps_b_better_r']}/20 improved; "
            f"ΔR² = {p7['median_delta_r2_b_minus_a']:+.4f}, ΔMAE = {p7['median_delta_mae_b_minus_a']:+.3f}. "
            f"The 86-contrast score adds on top of the five scales + rest: Δr = {p_add['median_delta_r_b_minus_a']:+.4f} "
            f"[{p_add['delta_r_ci95'][0]:+.4f}, {p_add['delta_r_ci95'][1]:+.4f}], {p_add['n_reps_b_better_r']}/20 improved."
        )
    elif b6 and not b7:
        plain_answer = (
            f"The five-scale + rest stack beats 0.6526 with a paired 95% interval excluding zero: median r = {s6['r']['median']:.4f}, "
            f"Δr = {p6['median_delta_r_b_minus_a']:+.4f} [{p6['delta_r_ci95'][0]:+.4f}, {p6['delta_r_ci95'][1]:+.4f}], "
            f"{p6['n_reps_b_better_r']}/20 improved. The seven-input stack with the 86-contrast score does not "
            f"(r = {s7['r']['median']:.4f}, Δr = {p7['median_delta_r_b_minus_a']:+.4f} "
            f"[{p7['delta_r_ci95'][0]:+.4f}, {p7['delta_r_ci95'][1]:+.4f}])."
        )
    else:
        plain_answer = (
            f"Both stacks beat 0.6526 with a paired 95% interval excluding zero. Five scales + rest: median r = {s6['r']['median']:.4f}, "
            f"Δr = {p6['median_delta_r_b_minus_a']:+.4f} [{p6['delta_r_ci95'][0]:+.4f}, {p6['delta_r_ci95'][1]:+.4f}], "
            f"{p6['n_reps_b_better_r']}/20 improved. Adding the 86-contrast score: median r = {s7['r']['median']:.4f}, "
            f"Δr = {p7['median_delta_r_b_minus_a']:+.4f} [{p7['delta_r_ci95'][0]:+.4f}, {p7['delta_r_ci95'][1]:+.4f}], "
            f"{p7['n_reps_b_better_r']}/20 improved; addition over five scales + rest Δr = {p_add['median_delta_r_b_minus_a']:+.4f} "
            f"[{p_add['delta_r_ci95'][0]:+.4f}, {p_add['delta_r_ci95'][1]:+.4f}]."
        )

    # Data-derived wording for the weight summary (no assumptions beyond the table).
    parts_w = []
    for inp in STACK_A_INPUTS:
        if inp.startswith("schaefer"):
            w = weights[MODEL_SCALES_REST]["by_input"][inp]
            parts_w.append(f"{inp} median {w['median']:.3f}, nonzero {100*w['fraction_nonzero']:.0f}% of folds")
    weights_plain = (
        "Five scales + rest stack weights across 200 outer folds: " + "; ".join(parts_w) + ". "
        f"Consistent nonzero scales (weight > 0 in >=90% of folds and median >= 0.01): "
        f"{', '.join(consistent_a) if consistent_a else 'none'}. "
        "With the 86-contrast score added: "
        + "; ".join(
            f"{inp} median {weights[MODEL_SCALES_FULL86_REST]['by_input'][inp]['median']:.3f}, "
            f"nonzero {100*weights[MODEL_SCALES_FULL86_REST]['by_input'][inp]['fraction_nonzero']:.0f}% of folds"
            for inp in STACK_B_INPUTS
        )
        + f". Consistent nonzero scales in the seven-input stack: {', '.join(consistent_b) if consistent_b else 'none'}."
    )

    if b6 or b7:
        worth = (
            "Yes, this is worth a focused follow-up before any record change. The positive stack result uses the same single HCP Young Adult cohort "
            "and the 20 original split designs, and the 86-contrast score is the main added ingredient. Next check it on fresh family-batch-grouped "
            "split seeds and then an external cohort; do not promote it as a record from this run alone."
        )
        owner_needs = (
            "No new data or service is needed for this run. Owner review is needed before adopting the new stack as a record figure. "
            "The published record line stays at nested lean r = 0.649 with baseline 0.644 and paired interval; exp14 conditional stack remains 0.6526. "
            "If budget remains, validate the seven-input stack on fresh split seeds and an external cohort."
        )
    else:
        worth = (
            "No on these scores and atlases. Stacking the five Schaefer scales and rest does not beat the exp14 stack, and adding the "
            "86-contrast score does not rescue it. This is a useful place to stop; another pass needs new data, features or an external cohort."
        )
        owner_needs = (
            "No new data or service is needed. The record line stays at nested lean r = 0.649 (baseline 0.644) and the exp14 conditional "
            "stack stays at 0.6526. Stop stacking these same-cohort task scores; move budget to new subjects, new features, or external validation."
        )

    verdict = {
        "plain_answer": plain_answer,
        "weights_plain": weights_plain,
        "consistent_nonzero_scales": {
            "five_scales_plus_rest": consistent_a,
            "five_scales_plus_full86_plus_rest": consistent_b,
            "definition": weights[MODEL_SCALES_REST]["consistent_nonzero_rule"],
        },
        "beats_0_6526_interval_excludes_zero": {
            "five_scales_plus_rest": b6,
            "five_scales_plus_full86_plus_rest": b7,
            "any": bool(b6 or b7),
        },
        "worth_another_pass": worth,
        "owner_needs": owner_needs,
    }

    beat_summary = {
        "target_reference": "exp14_stack_reference (original median r = 0.6526)",
        "lean_reference": "exp14_nested_lean_reference (original median r = 0.6487)",
        "five_scales_plus_rest_beats_0_6526_interval_excludes_zero": b6,
        "five_scales_plus_full86_plus_rest_beats_0_6526_interval_excludes_zero": b7,
        "any_beats_0_6526_interval_excludes_zero": bool(b6 or b7),
        "full86_adds_on_top_of_five_scales_plus_rest": bool(
            paired_full86_added["beats_comparison_interval_excludes_zero"]
        ),
    }

    out = {
        "meta": {
            "experiment": "Experiment 16 - Stacking the five Schaefer atlas scales plus the rest block",
            "built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target": "CogTotalComp_AgeAdj",
            "n": n,
            "n_reps": REPS,
            "headline_cv": "family-batch-grouped 10-fold (family10), original 20 exp13/exp14 split seeds",
            "split_seeds_base": int(OLD_SEED_BASE),
            "note": (
                "Aggregate-only JSON: split-level metrics, paired split-design deltas, per-fold NNLS weights and "
                "alpha summaries; no subject rows, subject IDs, raw features or credentials."
            ),
        },
        "protocol": {
            "cohort": (
                "Same 960 all-7-task-complete HCP Young Adult subjects, target (CogTotalComp_AgeAdj), order and "
                "covariates as Experiments 11-15."
            ),
            "per_scale_task_scores": (
                "Five task ridge scores rebuilt from the exp11 Schaefer 7-network matrices at 100, 200, 400, 600 and "
                "1000 parcels (998 populated parcels at 1000): 7 task blocks per scale, per-subject row-z within each "
                "task block, concatenated; per outer fold, covariates residualised from features and target on "
                "outer-training rows only, training-fold column standardisation, inner 4-fold subject-unique CV for "
                "ridge alpha on the fixed exp11 grid 0.01..100000. Same outer folds and seeds as exp11."
            ),
            "rest_block_score": (
                "Exp8/exp12 Glasser-360 rest FC block (64,620 edges), row-z per subject, residualised and standardised "
                "on outer-training rows, inner 4-fold alpha tuning; same protocol as exp14."
            ),
            "full86_contrast_score": (
                "Exp13 all-86-contrast Schaefer-1000 matrix (86 contrasts x 998 parcels = 85,828 features; row-z per "
                "contrast), residualised and standardised on outer-training rows, inner 4-fold alpha tuning; same "
                "protocol as exp13-15."
            ),
            "nnls_stack": (
                "For each outer fold, all base scores are converted to inner-OOF predictions on outer-training rows "
                "(alpha tuned inside inner folds) and to outer-test predictions from models fit on the full outer "
                "training fold. NNLS with non-negative weights and a free intercept is fit on the inner-OOF base "
                "scores and y of the outer-training rows only, then applied to outer-test base scores. "
                "Stack 1 (six inputs): five scale task scores + rest block. Stack 2 (seven inputs): five scale task "
                "scores + rest block + full 86-contrast ridge score (six task scores plus rest)."
            ),
            "covariates": (
                "Age, sex and seven task motions, same covariate component as exp11-15. No motion_rest was used; "
                "the covariate question was not rerun."
            ),
            "rows_and_folds": (
                "20 original exp14 family-batch-grouped split designs (seeds 20261231+1000*r, 10 folds each; 200 outer "
                "folds). Fresh split seeds were not rerun."
            ),
            "stack_inputs_five_scales_plus_rest": STACK_A_INPUTS,
            "stack_inputs_five_scales_plus_full86_plus_rest": STACK_B_INPUTS,
            "scale_parcels": SCALES,
            "scale_feature_counts": {"schaefer100": 700, "schaefer200": 1400, "schaefer400": 2800, "schaefer600": 4200, "schaefer1000": 6986},
            "rest_edges": 64620,
            "n_contrasts": 86,
            "n_parcels": 998,
            "n_features_full_contrast_matrix": 85828,
            "reference_stack_r": 0.6526,
            "reference_lean_r": 0.6487,
        },
        "validation": validation,
        "models": models,
        "paired_vs_exp14_stack": paired_vs_stack,
        "paired_vs_exp14_nested_lean": paired_vs_lean,
        "paired_exp14_stack_vs_nested_lean": paired_refs,
        "paired_stack_full86_added_minus_five_scales_plus_rest": paired_full86_added,
        "weights_across_outer_folds": weights,
        "alpha_summaries": hyp,
        "beat_summary": beat_summary,
        "verdict": verdict,
        "caveats": [
            "Single cohort (HCP Young Adult, n=960). All intervals are paired split-design intervals over 20 family-batch-grouped folds of the same subjects, not subject-sampling or external-validation intervals.",
            "The five scale task scores are built from the same seven contrast maps at different Schaefer parcellation scales; they are highly correlated and share subjects, covariates and folds. The 86-contrast score uses all 86 contrast maps at Schaefer-1000 and includes the seven selected maps.",
            "NNLS weights and intercept are learned on inner-OOF scores inside each outer-training fold only; the outer-test fold never enters feature scaling, alpha tuning, stack weights or the intercept. All scores are rebuilt from raw features, not copied from published per-rep files.",
            "Per-scale rebuilt scores are validated against the exp11 published replicates; the 86-contrast score is validated against the exp15 reference. Exact agreement checks are reported in validation.",
            "Schaefer-1000 uses 998 populated parcels (labels 533 and 903 are empty in the public CBIG file); all other scales use all requested parcels.",
            "Scale stacking compares different atlases of the same task contrasts, not new task information. The 86-contrast score adds contrast maps but is still same-cohort task activation.",
            "No motion_rest was used; covariates stay age, sex and seven task motions as in exp11-15. The covariate question belongs to the other chat and was not rerun here.",
            "No cross-cohort or record claim on one cohort; any positive stack result needs fresh-seed and external-cohort validation before a record decision.",
        ],
    }
    out_path = RES / "exp16_multiatlas_results.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(out_path)
    SITE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, SITE / "exp16_multiatlas_results.json")
    print("wrote", out_path, "and site copy")
    print("validation", json.dumps(validation, indent=2)[:1800])
    for m in ALL_MODEL_KEYS:
        s = models[m]["summary"]
        p = paired_vs_stack.get(m)
        line = f"{m}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f}"
        if p:
            line += f" vs_stack delta={p['median_delta_r_b_minus_a']:+.4f} [{p['delta_r_ci95'][0]:+.4f},{p['delta_r_ci95'][1]:+.4f}] improved={p['n_reps_b_better_r']}/20 dR2={p['median_delta_r2_b_minus_a']:+.4f} dMAE={p['median_delta_mae_b_minus_a']:+.3f}"
            pl = paired_vs_lean[m]
            line += f" | vs_lean delta={pl['median_delta_r_b_minus_a']:+.4f} [{pl['delta_r_ci95'][0]:+.4f},{pl['delta_r_ci95'][1]:+.4f}] improved={pl['n_reps_b_better_r']}/20 dR2={pl['median_delta_r2_b_minus_a']:+.4f} dMAE={pl['median_delta_mae_b_minus_a']:+.3f}"
        print(line)
    print("pair add vs stack6", json.dumps(paired_full86_added, indent=2))
    print("weights 6", json.dumps(weights[MODEL_SCALES_REST], indent=2))
    print("weights 7", json.dumps(weights[MODEL_SCALES_FULL86_REST], indent=2))
    print("verdict", json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
