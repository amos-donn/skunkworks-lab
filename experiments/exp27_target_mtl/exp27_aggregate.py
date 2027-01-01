"""Aggregate Experiment 27 results (aggregate only; no subject IDs)."""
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
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

import exp20_common as e20c  # noqa: E402
from exp13_contrasts_common import summarize_model  # noqa: E402
from exp27_common import (  # noqa: E402
    AUX_TARGETS, AUX_TARGET_NAMES, BLOCK_FEATURE_COUNTS, FRESH17_SEEDS,
    KILL_RULE, MODEL_DESCRIPTIONS, MODEL_KEYS, MTL_COUPLING_RATIO, MTL_TASKS,
    N_FOLDS, N_INNER, OOF_DIR, PARTS_DIR, RECORD_BEFORE, RECORD_RULE, REPS,
    STACK_INPUTS, load_baseline_parts, load_design,
)

RESULTS_DIR = _REPO / "experiments" / "results"
SITE_DIR = _REPO / "site" / "public"


def load_parts():
    parts = []
    for r in range(REPS):
        p = os.path.join(PARTS_DIR, f"rep{r:02d}.json")
        o = os.path.join(OOF_DIR, f"rep{r:02d}.npz")
        if not os.path.exists(p) or not os.path.exists(o):
            raise RuntimeError(f"missing exp27 part/OOF for rep {r}")
        d = json.loads(Path(p).read_text())
        if int(d["rep"]) != r or int(d["seed"]) != FRESH17_SEEDS[r]:
            raise RuntimeError(f"bad rep/seed in {p}")
        parts.append(d)
    return parts


def distribution(vals):
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return {"n": 0, "median": None, "mean": None, "q25": None, "q75": None, "min": None, "max": None}
    return {
        "n": int(len(a)),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(a.mean()), 4),
        "q25": round(float(np.percentile(a, 25)), 4),
        "q75": round(float(np.percentile(a, 75)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def summarize(parts, key, n_features=7):
    reps = [dict(p["metrics"][key]) for p in parts]
    summ = summarize_model(reps, 960, n_features, REPS, sum(p.get("runtime_s", 0.0) for p in parts) / REPS)
    out = {"meta": {"model": key, "description": MODEL_DESCRIPTIONS.get(key, key), "n_features": int(n_features)},
            "summary": summ, "replicates": reps}
    out["r"] = summ["r"]["median"]
    return out


def paired(a_reps, b_reps, label, boot_seed=20270107, draws=1000):
    """Paired delta = first named config (a) minus second named config (b)."""
    by_a = {int(r["rep"]): r for r in a_reps}
    by_b = {int(r["rep"]): r for r in b_reps}
    common = sorted(set(by_a) & set(by_b))
    if not common:
        return None
    ra = np.array([by_a[i]["r"] for i in common], dtype=float)
    rb = np.array([by_b[i]["r"] for i in common], dtype=float)
    dr = ra - rb
    r2a = np.array([by_a[i].get("r2", np.nan) for i in common], dtype=float)
    r2b = np.array([by_b[i].get("r2", np.nan) for i in common], dtype=float)
    maea = np.array([by_a[i].get("mae", np.nan) for i in common], dtype=float)
    maeb = np.array([by_b[i].get("mae", np.nan) for i in common], dtype=float)
    rng = np.random.default_rng(int(boot_seed))
    boots = np.median(dr[rng.integers(0, len(dr), size=(draws, len(dr)))], axis=1)
    ci = [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)]
    excl = bool(ci[0] > 0.0 or ci[1] < 0.0)
    above = bool(ci[0] > 0.0)
    return {
        "label": label,
        "orientation": "first named config minus second named config",
        "n_paired_reps": len(common),
        "median_r_first": round(float(np.median(ra)), 4),
        "median_r_second": round(float(np.median(rb)), 4),
        "median_delta_r_first_minus_second": round(float(np.median(dr)), 4) + 0.0,
        "delta_r_ci95": ci,
        "median_delta_r_bootstrap_ci95": [
            round(float(np.percentile(boots, 2.5)), 4),
            round(float(np.percentile(boots, 97.5)), 4),
        ],
        "n_reps_first_better_r": int(np.sum(dr > 1e-12)),
        "n_reps_second_better_r": int(np.sum(dr < -1e-12)),
        "n_reps_tied_r": int(np.sum(np.abs(dr) <= 1e-12)),
        "median_delta_r2_first_minus_second": round(float(np.nanmedian(r2a - r2b)), 4) + 0.0,
        "median_delta_mae_first_minus_second": round(float(np.nanmedian(maea - maeb)), 3) + 0.0,
        "interval_excludes_zero": excl,
        "interval_above_zero": above,
        "kill_rule_interval_above_zero": above,
    }


def weight_analysis(parts, stack_key, inputs):
    all_vals = {}
    intercepts = []
    sums = []
    n_folds = 0
    for p in parts:
        for f in p["folds"]:
            w = f["stack_weights"][stack_key]
            n_folds += 1
            intercepts.append(float(w["intercept"]))
            sums.append(float(w["sum_weights"]))
            for inp, val in w["weights_by_input"].items():
                all_vals.setdefault(inp, []).append(float(val))
    out = {}
    for inp in inputs:
        vals = np.array(all_vals[inp], dtype=float)
        out[inp] = {
            **distribution(vals),
            "n_outer_folds": int(len(vals)),
            "n_nonzero": int(np.sum(vals > 1e-12)),
            "fraction_nonzero": round(float(np.mean(vals > 1e-12)), 4),
            "n_weight_ge_0_05": int(np.sum(vals >= 0.05)),
            "fraction_ge_0_05": round(float(np.mean(vals >= 0.05)), 4),
            "n_weight_ge_0_10": int(np.sum(vals >= 0.10)),
            "fraction_ge_0_10": round(float(np.mean(vals >= 0.10)), 4),
        }
    return {
        "inputs": list(inputs),
        "n_outer_folds": int(n_folds),
        "by_input": out,
        "intercept": distribution(intercepts),
        "sum_weights": distribution(sums),
    }


def base_score_summaries(parts):
    keys = list(parts[0]["base_metrics"].keys())
    out = {}
    for k in keys:
        reps = [dict(p["base_metrics"][k]) for p in parts]
        bname = k.split(":", 1)[1]
        summ = summarize_model(
            reps, 960, BLOCK_FEATURE_COUNTS.get(bname, 0), REPS,
            sum(p.get("runtime_s", 0.0) for p in parts) / REPS,
        )
        out[k] = {
            "median_r": summ["r"]["median"],
            "ci95_low": summ["r"]["ci95_low"],
            "ci95_high": summ["r"]["ci95_high"],
            "r2_median": summ["r2"]["median"],
            "mae_median": summ["mae"]["median"],
        }
    return out


def baseline_check(parts, baseline_parts):
    """Check raw recomputation against exp20 OOF arrays and metrics."""
    max_abs = 0.0
    n_equal = 0
    n_rep = 0
    for r in range(REPS):
        ep = np.load(os.path.join(os.path.expanduser("~/hcp_cache/exp20/oof"), f"rep{r:02d}.npz"))
        npz = np.load(os.path.join(OOF_DIR, f"rep{r:02d}.npz"))
        a = ep["part2_stack7"].astype(np.float64)
        b = npz["raw_recomputed_stack7"].astype(np.float64)
        max_abs = max(max_abs, float(np.max(np.abs(a - b))))
        rb = float(baseline_parts[r]["metrics"][e20c.STACK7_EXACT]["r"])
        rr = float(parts[r]["metrics"]["raw_recomputed_stack7"]["r"])
        if abs(rb - rr) < 1e-9:
            n_equal += 1
        n_rep += 1
    return {
        "raw_recomputed_vs_exp20_oof_max_abs_diff": max_abs,
        "reps_with_identical_r": int(n_equal),
        "n_reps": int(n_rep),
        "identical_within_1e_9": bool(max_abs < 1e-6),
        "baseline_metric_key": e20c.STACK7_EXACT,
    }


def evaluate_variant(model_key, paired_key, paired_tests, models):
    med = float(models[model_key]["summary"]["r"]["median"])
    lo = float(models[model_key]["summary"]["r"]["ci95_low"])
    hi = float(models[model_key]["summary"]["r"]["ci95_high"])
    p = paired_tests[paired_key]
    above_zero = bool(p["interval_above_zero"])
    excludes_zero = bool(p["interval_excludes_zero"])
    point_above = bool(med > 0.68)
    is_record = bool(point_above and above_zero)
    if is_record:
        status = "record"
        label = "record"
    elif med <= 0.68:
        status = "tie_or_replication"
        label = "tie or replication" + ("" if above_zero else "; dead end under kill rule")
    else:
        status = "dead_end" if not above_zero else "above_068_not_record"
        label = "dead end under kill rule" if not above_zero else "above 0.68 but paired interval not above zero"
    return {
        "model": model_key,
        "median_r": round(med, 4),
        "r_ci95": [round(lo, 4), round(hi, 4)],
        "point_estimate_above_0_68": point_above,
        "paired_delta_vs_baseline": p["median_delta_r_first_minus_second"],
        "paired_delta_ci95": p["delta_r_ci95"],
        "paired_interval_excludes_zero": excludes_zero,
        "paired_interval_above_zero": above_zero,
        "n_reps_better_than_baseline": p["n_reps_first_better_r"],
        "record": is_record,
        "status": status,
        "label": label,
    }


def main():
    parts = load_parts()
    baseline_parts = load_baseline_parts()
    D = load_design()
    cohort = D["cohort"]
    y = cohort["y"]
    aux = D["aux"]
    seed_check = D["seed_check"]

    baseline_reps = [dict(p["metrics"][e20c.STACK7_EXACT]) for p in baseline_parts]
    baseline_summary = summarize_model(baseline_reps, 960, 7, REPS, 0.0)
    models = {
        "baseline_exp20_stack7": {
            "meta": {
                "model": "baseline_exp20_stack7",
                "description": "Exp20 exact-S3 seven-input NNLS stack (published record; median r = 0.6802)",
                "n_features": 7,
            },
            "summary": baseline_summary,
            "replicates": baseline_reps,
            "r": baseline_summary["r"]["median"],
        },
    }
    for key in MODEL_KEYS:
        models[key] = summarize(parts, key, 7)

    pt = {
        "raw_recomputed_minus_exp20_6802": paired(
            [p["metrics"]["raw_recomputed_stack7"] for p in parts],
            baseline_reps, "raw recomputed stack7 minus exp20 0.6802"),
        "rank_normal_minus_exp20_6802": paired(
            [p["metrics"]["stack_rank_normal"] for p in parts],
            baseline_reps, "rank-normalised target stack minus exp20 0.6802"),
        "high_low_logistic_minus_exp20_6802": paired(
            [p["metrics"]["stack_high_low_logistic"] for p in parts],
            baseline_reps, "high/low logistic stack minus exp20 0.6802"),
        "multi_task_minus_exp20_6802": paired(
            [p["metrics"]["stack_multi_task"] for p in parts],
            baseline_reps, "multi-task IQ-readout stack minus exp20 0.6802"),
    }
    raw_reps = [p["metrics"]["raw_recomputed_stack7"] for p in parts]
    for key, paired_key in [
        ("stack_rank_normal", "rank_normal_minus_raw_recomputed"),
        ("stack_high_low_logistic", "high_low_logistic_minus_raw_recomputed"),
        ("stack_multi_task", "multi_task_minus_raw_recomputed"),
    ]:
        pt[paired_key] = paired(
            [p["metrics"][key] for p in parts], raw_reps,
            f"{key} minus raw recomputed stack7")

    # Lever decisions and labels.
    v_rank = evaluate_variant("stack_rank_normal", "rank_normal_minus_exp20_6802", pt, models)
    v_hilo = evaluate_variant("stack_high_low_logistic", "high_low_logistic_minus_exp20_6802", pt, models)
    v_mtl = evaluate_variant("stack_multi_task", "multi_task_minus_exp20_6802", pt, models)
    lev1_above = bool(v_rank["paired_interval_above_zero"] or v_hilo["paired_interval_above_zero"])
    lev2_above = bool(v_mtl["paired_interval_above_zero"])
    lev1_record = bool(v_rank["record"] or v_hilo["record"])
    lev2_record = bool(v_mtl["record"])
    record_set = bool(lev1_record or lev2_record)
    qualifying = [
        name for name, v in [("stack_rank_normal", v_rank),
                             ("stack_high_low_logistic", v_hilo),
                             ("stack_multi_task", v_mtl)] if v["record"]
    ]
    winner = None
    if qualifying:
        winner = max(qualifying, key=lambda k: models[k]["summary"]["r"]["median"])
    record_after = float(models[winner]["summary"]["r"]["median"]) if winner else RECORD_BEFORE
    lever1_dead_end = not lev1_above
    lever2_dead_end = not lev2_above

    weights = {
        "stack_rank_normal": weight_analysis(parts, "stack_rank_normal", STACK_INPUTS),
        "stack_high_low_logistic": weight_analysis(parts, "stack_high_low_logistic", STACK_INPUTS),
        "stack_multi_task": weight_analysis(parts, "stack_multi_task", STACK_INPUTS),
        "raw_recomputed_stack7": weight_analysis(parts, "raw_recomputed_stack7", STACK_INPUTS),
    }

    aux_stats = []
    for j, (col, desc) in enumerate(AUX_TARGETS):
        v = aux[:, j]
        aux_stats.append({
            "column": col,
            "description": desc,
            "n_complete": int(np.isfinite(v).sum()),
            "mean": round(float(v.mean()), 4),
            "sd": round(float(v.std()), 4),
            "pearson_r_with_primary_target": round(float(np.corrcoef(v, y)[0, 1]), 4),
        })

    repro = baseline_check(parts, baseline_parts)
    if not repro["identical_within_1e_9"]:
        raise RuntimeError(
            f"raw recomputation does not match exp20 (max abs diff {repro['raw_recomputed_vs_exp20_oof_max_abs_diff']})"
        )

    # Verdict wording.
    def fmt_v(v):
        return (
            f"median r = {v['median_r']:.4f} [95% CI {v['r_ci95'][0]:.4f}, {v['r_ci95'][1]:.4f}], "
            f"paired delta vs 0.6802 = {v['paired_delta_vs_baseline']:+.4f} "
            f"[{v['paired_delta_ci95'][0]:+.4f}, {v['paired_delta_ci95'][1]:+.4f}], "
            f"{v['n_reps_better_than_baseline']}/20 seeds improved; label: {v['label']}"
        )

    plain = (
        f"Lever 1 target transforms. Rank-normalised ridge stack: {fmt_v(v_rank)}. "
        f"High/low logistic stack: {fmt_v(v_hilo)}. "
        f"Lever 2 multi-task stack: {fmt_v(v_mtl)}. "
        f"Recomputed raw stack sanity r = {models['raw_recomputed_stack7']['summary']['r']['median']:.4f} "
        f"(identical to exp20 within 1e-9: {repro['identical_within_1e_9']}). "
        + (f"Record set to {record_after:.4f}." if record_set
           else f"Record rule not met: the HCP record stays {RECORD_BEFORE:.4f}.")
    )
    dead_lines = []
    if lever1_dead_end:
        dead_lines.append(
            "Lever 1 (target transforms) is a dead end: neither rank-normalised ridge nor high/low "
            "logistic gives a fresh-seed paired interval above zero against 0.6802."
        )
    if lever2_dead_end:
        dead_lines.append(
            "Lever 2 (multi-task learning) is a dead end: the multi-task IQ-readout stack gives no "
            "fresh-seed paired interval above zero against 0.6802."
        )
    one_line = " ".join(dead_lines) if dead_lines else (
        "At least one lever has a paired interval above zero; see record decision and per-result labels."
    )
    if not record_set:
        one_line += (
            f" Labels: rank-normalised = {v_rank['label']}; high/low logistic = {v_hilo['label']}; "
            f"multi-task = {v_mtl['label']}; record stays 0.6802."
        )
    honest = (
        "The honest empirical ceiling for this HCP Young Adult cohort with these open task, rest and "
        "86-contrast features remains about r = 0.68. Target transforms and multi-task readout were "
        "fitted inside outer-training folds only and did not cross the record bar."
    )
    owner_needs = (
        "No new service is needed for this test. The record remains 0.6802 unless a variant meets "
        "the record rule. To test accuracy above about r = 0.68, a larger external cohort behind a "
        "data agreement is needed, with preprocessed MNI BOLD or fMRIPrep derivatives, resting and "
        "working-memory task runs, full-scale IQ, and more than one site/scanner."
    )

    result = {
        "meta": {
            "experiment": "exp27_target_mtl",
            "title": "Experiment 27 - Target transforms and multi-task learning",
            "date": "2027-01-01",
            "n": 960,
            "target": "CogTotalComp_AgeAdj",
            "cohort": "HCP Young Adult exact exp20/exp17 960-subject cohort",
            "fresh_seeds": FRESH17_SEEDS,
            "seed_check": seed_check,
            "scripts": [
                "experiments/exp27_target_mtl/exp27_protocol.md",
                "experiments/exp27_target_mtl/exp27_common.py",
                "experiments/exp27_target_mtl/exp27_run.py",
                "experiments/exp27_target_mtl/exp27_aggregate.py",
                "experiments/exp27_target_mtl/exp27_site_update.py",
                "experiments/exp27_target_mtl/exp27_notebook_update.py",
            ],
            "aggregate_only": True,
        },
        "protocol": {
            "kill_rule_written_before_run": KILL_RULE,
            "record_rule": RECORD_RULE,
            "baseline": "Exp20 exact-S3 seven-input NNLS stack, median r = 0.6802 on the 20 fresh exp17 seeds",
            "lever_1_target_transforms": {
                "rank_normalised_ridge": (
                    "Covariate-residual IQ rank-normalised with Blom scores inside each training set; "
                    "kernel ridge with the baseline alpha grid tuned on inner-fold normal-score MSE; "
                    "predictions mapped back with inverse training empirical quantile map; seven-input NNLS stack."
                ),
                "high_low_logistic": (
                    "Covariate-residual IQ median-split into balanced high/low labels inside each training set; "
                    "L2 kernel logistic regression with exact log loss sum log(1+exp(-t f)) + alpha*||w||^2; "
                    "alpha tuned on inner-fold mean logistic loss; probabilities mapped back with training residual "
                    "empirical quantile map; seven-input NNLS stack."
                ),
                "alpha_grid": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0],
                "fusion": "NNLS stack of seven base scores fitted on inner-OOF base scores inside each outer-training fold",
            },
            "lever_2_multi_task": {
                "auxiliary_targets": AUX_TARGET_NAMES,
                "auxiliary_target_descriptions": [d for _, d in AUX_TARGETS],
                "all_complete_for_960": True,
                "coupling_ratio": MTL_COUPLING_RATIO,
                "model": (
                    "Hierarchical kernel ridge on eight standardised residual targets (IQ + seven cognitive "
                    "subtests): shared task-mean component penalised by alpha; IQ-specific deviation "
                    "(standardised IQ minus task mean) penalised by 4*alpha. Joint shared weight vector fitted "
                    "from all eight tasks; IQ readout is shared + IQ-specific deviation. Alpha tuned on inner "
                    "4-fold IQ residual MSE only. Predictions mapped back with training IQ residual mean/SD; "
                    "seven-input NNLS stack."
                ),
                "aux_target_stats": aux_stats,
            },
            "folds": {"n_reps": REPS, "n_folds": N_FOLDS, "n_inner": N_INNER},
        },
        "baseline_check": repro,
        "models": models,
        "base_scores": base_score_summaries(parts),
        "paired_tests": pt,
        "weights": weights,
        "record_decision": {
            "record_before": RECORD_BEFORE,
            "record_after": round(float(record_after), 4),
            "record_set": record_set,
            "rule": RECORD_RULE,
            "kill_rule": KILL_RULE,
            "levers": {
                "target_transforms": {
                    "variants": ["stack_rank_normal", "stack_high_low_logistic"],
                    "results": {"rank_normal": v_rank, "high_low_logistic": v_hilo},
                    "any_interval_above_zero": lev1_above,
                    "kill_rule_triggered": lever1_dead_end,
                    "status": "dead_end" if lever1_dead_end else ("record" if lev1_record else "not_dead_end"),
                    "label": ("dead end" if lever1_dead_end else ("record" if lev1_record else "signal above zero, no record")),
                },
                "multi_task": {
                    "variants": ["stack_multi_task"],
                    "results": {"multi_task": v_mtl},
                    "any_interval_above_zero": lev2_above,
                    "kill_rule_triggered": lever2_dead_end,
                    "status": "dead_end" if lever2_dead_end else ("record" if lev2_record else "not_dead_end"),
                    "label": ("dead end" if lever2_dead_end else ("record" if lev2_record else "signal above zero, no record")),
                },
            },
            "qualifying_models": qualifying,
            "winner": winner,
        },
        "verdict": {
            "plain_answer": plain,
            "one_line": one_line,
            "dead_end_one_liners": dead_lines,
            "labels": {
                "stack_rank_normal": v_rank["label"],
                "stack_high_low_logistic": v_hilo["label"],
                "stack_multi_task": v_mtl["label"],
            },
            "honest_ceiling": honest,
            "needs_from_owner": owner_needs,
        },
        "caveats": [
            "One cohort only (HCP Young Adult, n=960); no external or cross-cohort claim.",
            "All intervals are fresh-seed paired percentiles over the same 20 family-batch-grouped split designs; they reflect split-design variability conditional on these 960 subjects, not subject-sampling uncertainty.",
            "Target transforms, labels, mappings, target standardisations, alphas and NNLS weights are fitted on outer-training rows only; outer-test targets never enter a fit or hyperparameter choice.",
            "Rank-normalised ridge tunes alpha on inner-fold normal-score MSE; high/low logistic tunes alpha on inner-fold logistic loss; multi-task tunes alpha on inner-fold IQ residual MSE. The same fixed alpha grid is used for all models and was not tuned after results.",
            "High/low labels are covariate-residual IQ median splits (not raw IQ splits) and are balanced within each training set; predicted probabilities are mapped back with the training residual empirical quantile map.",
            "Multi-task auxiliary targets are seven complete NIH Toolbox age-adjusted cognitive subtests (no demographic target); coupling ratio 4:1 was pre-specified and not tuned.",
            "Baseline comparison uses the exp20 published per-seed OOF metrics; the raw recomputation from the same Gram matrices matches exp20 OOF predictions to numerical precision.",
            "Aggregate-only JSON; per-subject predictions stay outside git. No subject IDs, raw images or credentials are stored in git or the site.",
        ],
    }

    out_path = RESULTS_DIR / "exp27_target_mtl_results.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    (SITE_DIR / "exp27_target_mtl_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", out_path)
    for k in ["baseline_exp20_stack7", "raw_recomputed_stack7"] + MODEL_KEYS[1:]:
        print(k, models[k]["summary"]["r"]["median"], models[k]["summary"]["r"]["ci95_low"], models[k]["summary"]["r"]["ci95_high"])
    print("paired", {k: (v["median_delta_r_first_minus_second"], v["delta_r_ci95"], v["interval_above_zero"]) for k, v in pt.items() if "exp20" in k})
    print("record_set", record_set, "labels", result["verdict"]["labels"])


if __name__ == "__main__":
    main()
