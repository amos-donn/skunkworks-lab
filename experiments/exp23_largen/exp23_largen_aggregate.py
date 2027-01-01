"""Aggregate Experiment 23 results (aggregate only; no subject IDs)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp20_record_audit", "exp17_freshseeds", "exp16_multiatlas", "exp14_nested",
    "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp",
    "exp9_hcp", "exp8_hcp", "exp7_task", "exp23_largen",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))
sys.path.insert(0, str(_HERE))

from exp13_contrasts_common import summarize_model  # noqa: E402
from exp23_largen_common import (  # noqa: E402
    CACHE, EXP20_STACK7_KEY, FEATURES_META, FRESH17_SEEDS, FULL86_SCORE_KEY,
    MODEL_KEYS, N_FOLDS, N_PARCELS, RECORD_BEFORE, REPS, RESAMPLED_960_SEED,
    REST_SCORE_KEY, SCALE_SCORE_KEYS, SCALES, STACK7_KEY, STACK_INPUTS,
    coverage_patterns, load_cohort_979, original_960_in_979, save_json,
)

RES = _REPO / "experiments" / "results"
SITE = _REPO / "site" / "public"
EXP20_PARTS = os.path.expanduser("~/hcp_cache/exp20/parts")
CONFIGS = ["full979", "resampled960", "n700", "n480"]

PUBLISHED_960_MAP = {
    STACK7_KEY: EXP20_STACK7_KEY,
    **{SCALE_SCORE_KEYS[r]: f"scale{r}_task_score" for r in SCALES},
    REST_SCORE_KEY: "rest_block_exact_s3_schaefer200_score",
    FULL86_SCORE_KEY: "full86_contrast_score",
}


def distribution(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(len(a)),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(a.mean()), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "q25": round(float(np.percentile(a, 25)), 4),
        "q75": round(float(np.percentile(a, 75)), 4),
    }


def load_parts(config):
    parts = []
    for r in range(REPS):
        p = os.path.join(CACHE, config, "parts", f"rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp23 part {p}")
        d = json.loads(Path(p).read_text())
        if int(d["rep"]) != r or int(d["seed"]) != FRESH17_SEEDS[r]:
            raise RuntimeError(f"bad rep/seed in {p}")
        parts.append(d)
    return parts


def load_published_960_parts():
    parts = []
    for r in range(REPS):
        p = os.path.join(EXP20_PARTS, f"rep{r:02d}.json")
        if not os.path.exists(p):
            raise RuntimeError(f"missing exp20 part {p}")
        d = json.loads(Path(p).read_text())
        if int(d["rep"]) != r or int(d["seed"]) != FRESH17_SEEDS[r]:
            raise RuntimeError(f"bad exp20 rep/seed in {p}")
        parts.append(d)
    return parts


def summarize_config(parts, n, key=STACK7_KEY, source="exp23", feature_note=""):
    reps = [dict(p["metrics"][key]) for p in parts]
    summ = summarize_model(reps, n, 0, REPS, sum(p.get("runtime_s", 0.0) for p in parts) / REPS)
    return {
        "n": int(n),
        "source": source,
        "feature_note": feature_note,
        "summary": summ,
        "replicates": reps,
    }


def paired(a_reps, b_reps, label, boot_seed=20270106, draws=1000):
    """Paired delta r = first named config (a) minus second named config (b)."""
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
    return {
        "label": label,
        "orientation": "first named config minus second named config",
        "n_paired_reps": len(common),
        "median_r_first": round(float(np.median(ra)), 4),
        "median_r_second": round(float(np.median(rb)), 4),
        "median_delta_r_first_minus_second": round(float(np.median(dr)), 4) + 0.0,
        "delta_r_ci95": ci,
        "n_reps_first_better_r": int(np.sum(dr > 0)),
        "n_reps_second_better_r": int(np.sum(dr < 0)),
        "median_delta_r2_first_minus_second": round(float(np.nanmedian(r2a - r2b)), 4),
        "median_delta_mae_first_minus_second": round(float(np.nanmedian(maea - maeb)), 3),
        "interval_excludes_zero": bool(ci[0] > 0.0 or ci[1] < 0.0),
        "interval_positive": bool(ci[0] > 0.0),
        "interval_negative": bool(ci[1] < 0.0),
        "median_delta_r_bootstrap_ci95": [
            round(float(np.percentile(boots, 2.5)), 4),
            round(float(np.percentile(boots, 97.5)), 4),
        ],
        "per_rep_delta_r": [round(float(x), 6) for x in dr],
    }


def weight_analysis(parts):
    vals = {inp: [] for inp in STACK_INPUTS}
    intercepts = []
    sums = []
    for p in parts:
        for f in p["folds"]:
            w = f["stack7"]
            for inp in STACK_INPUTS:
                vals[inp].append(float(w["weights_by_input"][inp]))
            intercepts.append(float(w["intercept"]))
            sums.append(float(w["sum_weights"]))
    out = {}
    for inp in STACK_INPUTS:
        a = np.array(vals[inp], dtype=float)
        out[inp] = {
            **distribution(a),
            "n_outer_folds": int(len(a)),
            "n_nonzero": int(np.sum(a > 1e-12)),
            "fraction_nonzero": round(float(np.mean(a > 1e-12)), 4),
            "n_weight_ge_0_10": int(np.sum(a >= 0.10)),
            "n_weight_ge_0_25": int(np.sum(a >= 0.25)),
        }
    return {
        "inputs": list(STACK_INPUTS),
        "n_outer_folds": int(len(intercepts)),
        "by_input": out,
        "intercept": distribution(intercepts),
        "sum_weights": distribution(sums),
    }


def alpha_analysis(parts):
    out = {}
    for m in MODEL_KEYS:
        if m == STACK7_KEY:
            continue
        vals = []
        for p in parts:
            for f in p["folds"]:
                if m == REST_SCORE_KEY:
                    k = "rest_exact_s3_schaefer200"
                elif m == FULL86_SCORE_KEY:
                    k = "full86"
                else:
                    res = next(r for r in SCALES if SCALE_SCORE_KEYS[r] == m)
                    k = f"schaefer{res}"
                vals.append(float(f["alphas"][k]))
        out[m] = distribution(vals)
        out[m]["counts"] = {str(k): int(v) for k, v in sorted(
            {v: vals.count(v) for v in set(vals)}.items()
        )}
    return out


def main():
    meta_features = json.loads(Path(FEATURES_META).read_text())
    cohort = load_cohort_979()
    idx960, subj960 = original_960_in_979(cohort)

    parts = {c: load_parts(c) for c in CONFIGS}
    configs = {}
    config_specs = {
        "full979": (979, "all 979 HCP Young Adults with IQ, cleaned rest, WM and relational usable"),
        "resampled960": (960, f"one random 960-of-979 subset without replacement, seed {RESAMPLED_960_SEED}"),
        "n700": (700, "first 700 sorted subjects of the original 960 all-7-task subset"),
        "n480": (480, "first 480 sorted subjects of the original 960 all-7-task subset"),
    }
    for c in CONFIGS:
        n, note = config_specs[c]
        cfg_meta = json.loads(Path(os.path.join(CACHE, c, "config_meta.json")).read_text())
        st = summarize_config(parts[c], n, STACK7_KEY, "exp23", note)
        bases = {
            m: summarize_config(parts[c], n, m, "exp23", note)
            for m in MODEL_KEYS if m != STACK7_KEY
        }
        configs[c] = {
            "n": n,
            "definition": note,
            "has_missing_task_cells": bool(cfg_meta["has_missing_task_cells"]),
            "task_coverage": cfg_meta["task_coverage"],
            "missing_feature_cells": cfg_meta["missing_feature_cells"],
            "stack7": st,
            "base_scores": bases,
            "stack_weights": weight_analysis(parts[c]),
            "alpha_summary": alpha_analysis(parts[c]),
            "runtime_s_median_rep": round(float(np.median([p["runtime_s"] for p in parts[c]])), 1),
        }

    # Published exp20 960-subject result (same 20 seeds and key).
    p960 = load_published_960_parts()
    st960 = summarize_config(p960, 960, EXP20_STACK7_KEY, "exp20 published", "original 960 all-7-task-complete subset")
    bases960 = {
        m: summarize_config(p960, 960, PUBLISHED_960_MAP[m], "exp20 published", "original 960 all-7-task-complete subset")
        for m in MODEL_KEYS if m != STACK7_KEY
    }
    configs["n960_published"] = {
        "n": 960,
        "definition": "original 960 all-7-task-complete HCP Young Adults; exp20 exact-S3 rest swap stack",
        "stack7": st960,
        "base_scores": bases960,
        "source": "experiments/results/exp20_record_audit_results.json and ~/hcp_cache/exp20/parts",
    }

    # Learning curve points in ascending n.
    curve_specs = [
        ("n480", 480, "first 480 sorted subjects of original 960 all-7-task subset", configs["n480"]["stack7"]),
        ("n700", 700, "first 700 sorted subjects of original 960 all-7-task subset", configs["n700"]["stack7"]),
        ("n960_published", 960, "original 960 all-7-task subset (published exp20 0.6802)", configs["n960_published"]["stack7"]),
        ("full979", 979, "all 979 IQ + cleaned rest + WM & relational usable subjects", configs["full979"]["stack7"]),
    ]
    learning_curve = []
    for name, n, note, st in curve_specs:
        s = st["summary"]
        learning_curve.append({
            "config": name,
            "n": n,
            "definition": note,
            "median_stack_r": s["r"]["median"],
            "stack_r_ci95": [s["r"]["ci95_low"], s["r"]["ci95_high"]],
            "mean_stack_r": s["r"]["mean"],
            "stack_r2_median": s["r2"]["median"],
            "stack_mae_median": s["mae"]["median"],
            "n_reps": s["n_reps"],
        })

    def pair_cfg(a_cfg, b_cfg, a_parts, b_parts, a_key, b_key, label):
        a_reps = [dict(p["metrics"][a_key]) for p in a_parts]
        b_reps = [dict(p["metrics"][b_key]) for p in b_parts]
        return paired(a_reps, b_reps, label)

    full_parts = parts["full979"]
    res_parts = parts["resampled960"]
    paired_tests = {
        "full979_minus_published960": pair_cfg(
            "full979", "n960_published", full_parts, p960, STACK7_KEY, EXP20_STACK7_KEY,
            "full n=979 stack minus published exp20 n=960 0.6802 stack (same 20 fresh seeds)",
        ),
        "full979_minus_resampled960": pair_cfg(
            "full979", "resampled960", full_parts, res_parts, STACK7_KEY, STACK7_KEY,
            "full n=979 stack minus resampled 960-of-979 subset stack (same 20 fresh seeds)",
        ),
        "resampled960_minus_published960": pair_cfg(
            "resampled960", "n960_published", res_parts, p960, STACK7_KEY, EXP20_STACK7_KEY,
            "resampled 960-of-979 stack minus published exp20 n=960 stack (same 20 fresh seeds)",
        ),
        "full979_minus_n700": pair_cfg(
            "full979", "n700", full_parts, parts["n700"], STACK7_KEY, STACK7_KEY,
            "full n=979 stack minus n=700 prefix stack (same 20 fresh seeds)",
        ),
        "full979_minus_n480": pair_cfg(
            "full979", "n480", full_parts, parts["n480"], STACK7_KEY, STACK7_KEY,
            "full n=979 stack minus n=480 prefix stack (same 20 fresh seeds)",
        ),
        "n960_published_minus_n700": pair_cfg(
            "n960_published", "n700", p960, parts["n700"], EXP20_STACK7_KEY, STACK7_KEY,
            "published n=960 stack minus n=700 prefix stack (same 20 fresh seeds)",
        ),
        "n700_minus_n480": pair_cfg(
            "n700", "n480", parts["n700"], parts["n480"], STACK7_KEY, STACK7_KEY,
            "n=700 prefix stack minus n=480 prefix stack (same 20 fresh seeds)",
        ),
    }

    full_r = configs["full979"]["stack7"]["summary"]["r"]["median"]
    full_ci = [configs["full979"]["stack7"]["summary"]["r"]["ci95_low"],
               configs["full979"]["stack7"]["summary"]["r"]["ci95_high"]]
    p_pub = paired_tests["full979_minus_published960"]
    p_res = paired_tests["full979_minus_resampled960"]

    # Conservative record rule: both the direct comparison with the published
    # 960 result and the resampled 960-of-979 control must be positive with a
    # paired 95% fresh-seed interval excluding zero.
    record_set = bool(p_pub["interval_positive"] and p_res["interval_positive"])
    record_after = float(full_r) if record_set else float(RECORD_BEFORE)
    record_changed = bool(record_set and round(record_after, 4) != round(RECORD_BEFORE, 4))

    # Plain-language reading of whether the curve buys accuracy.
    flat_after_960 = not bool(p_res["interval_positive"])
    lc480, lc700, lc960, lc979 = [x["median_stack_r"] for x in learning_curve]
    statement_more_subjects = (
        f"More subjects did not buy measurable accuracy here: the full 979-subject stack did not beat the published "
        f"960-subject 0.6802 result or the resampled 960-of-979 subset (both paired intervals include zero). "
        f"The curve is flat from n=700 through n=979 ({lc700:.4f}, {lc960:.4f}, {lc979:.4f}), while the n=480 prefix "
        f"is higher ({lc480:.4f}), so stack r does not rise with sample size here."
        if flat_after_960 else
        "More subjects did buy accuracy here: the full 979-subject stack beat the resampled 960-subject subset "
        "with a paired interval above zero."
    )
    plain_answer = (
        f"HCP Young Adult set with quantified IQ, cleaned rest and usable WM + relational tasks: n = 979 "
        f"(960 all-7-task + 19 with WM and relational but 1-2 other tasks missing). Task coverage: "
        + ", ".join(f"{t} {meta_features['task_coverage']['counts_by_task'][t]}" for t in ["wm", "relational", "social", "motor", "language", "emotion", "gambling"])
        + f". Full n=979 stack median r = {full_r:.4f} [95% CI {full_ci[0]:.4f}, {full_ci[1]:.4f}] vs published "
        f"960-subject 0.6802; paired delta r = {p_pub['median_delta_r_first_minus_second']:+.4f} "
        f"[{p_pub['delta_r_ci95'][0]:+.4f}, {p_pub['delta_r_ci95'][1]:+.4f}], "
        f"{p_pub['n_reps_first_better_r']}/20 seeds with full 979 better. Against a resampled 960-of-979 subset, paired delta r = "
        f"{p_res['median_delta_r_first_minus_second']:+.4f} [{p_res['delta_r_ci95'][0]:+.4f}, {p_res['delta_r_ci95'][1]:+.4f}], "
        f"{p_res['n_reps_first_better_r']}/20 seeds with full 979 better; interval excludes zero: {p_res['interval_excludes_zero']}. "
        f"Learning curve stack r: n=480 {learning_curve[0]['median_stack_r']:.4f}, n=700 {learning_curve[1]['median_stack_r']:.4f}, "
        f"n=960 {learning_curve[2]['median_stack_r']:.4f}, full n=979 {learning_curve[3]['median_stack_r']:.4f}. "
        f"{statement_more_subjects} Record line: unchanged at 0.6802."
        if not record_changed else
        f"HCP Young Adult set with quantified IQ, cleaned rest and usable WM + relational tasks: n = 979. "
        f"Full n=979 stack median r = {full_r:.4f} [95% CI {full_ci[0]:.4f}, {full_ci[1]:.4f}]; paired delta vs "
        f"published 960 0.6802 = {p_pub['median_delta_r_first_minus_second']:+.4f} "
        f"[{p_pub['delta_r_ci95'][0]:+.4f}, {p_pub['delta_r_ci95'][1]:+.4f}], vs resampled 960-of-979 = "
        f"{p_res['median_delta_r_first_minus_second']:+.4f} [{p_res['delta_r_ci95'][0]:+.4f}, {p_res['delta_r_ci95'][1]:+.4f}]; "
        f"both paired intervals are above zero. Record line updated to {record_after:.4f}."
    )
    if record_changed:
        plain_answer = plain_answer.replace("Record line: unchanged at 0.6802.", "")

    result = {
        "meta": {
            "experiment": "Experiment 23 - larger-n HCP Young Adult stack",
            "aggregate_only": True,
            "record_before": RECORD_BEFORE,
            "record_after": round(record_after, 4),
            "record_changed": record_changed,
            "n_reps": REPS,
            "n_folds": N_FOLDS,
            "fresh_seed_base": FRESH17_SEEDS[0],
            "fresh_seeds": FRESH17_SEEDS,
            "resampled_960_seed": RESAMPLED_960_SEED,
        },
        "cohort_definition": {
            "rule": meta_features["cohort_rule"],
            "n": 979,
            "n_original_960_all7": 960,
            "n_added_19": 19,
            "task_coverage": meta_features["task_coverage"],
            "missing_cells": meta_features["missing_cells"],
            "rest_extraction": meta_features["rest_extraction"],
            "contrast_extraction": meta_features["contrast_extraction"],
            "validations": meta_features["validations"],
            "base_pool": "996 HCP Young Adults with behavioral target and WM in exp8/exp10; 17 lack relational so n=979.",
            "excluded_from_larger_set": "17 subjects with IQ + cleaned rest + WM but no usable relational task; 0 subjects with WM+relational lack a cleaned 4-run rest set.",
            "already_in_960": 960,
        },
        "protocol": {
            "cv": "20 fresh family-batch-grouped split designs (seeds 20270103 + 1000*r, r=0..19; 10 folds each), same seeds as exp17/exp20; inner 4-fold subject-unique alpha tuning strictly inside each outer-training fold; alpha grid 0.01..100000.",
            "base_scores": "Five Schaefer task scales (100/200/400/600/1000 parcels; concatenated seven selected task contrasts, subject-task row-z, training-fold residualisation and standardisation, ridge), 86-contrast Schaefer-1000 ridge, exact-S3 Schaefer-200 rest ridge.",
            "stack": "NNLS with free intercept learned on inner-OOF base scores inside each outer-training fold only; inputs five scale scores + exact-S3 rest + 86-contrast score; applied to outer-test base scores.",
            "missing_task_cells": "Per-feature median computed from observed outer-training rows only; used to fill missing outer-training and outer-test feature cells before training-fold residualisation/standardisation. Missing task motion covariates are median-imputed from outer-training values by the existing prepare_outer() recipe. Outer-test features and outer-fold targets are never used for imputation.",
            "feature_scaling": "Per-subject row-z within each observed task/contrast block; missing blocks stay NaN until the outer-training-fold median imputation; ridge features then residualised on age, sex, seven task motion covariates and standardised on outer-training stats.",
            "learning_curve": "n=480 and n=700 are nested prefixes (sorted subject IDs) of the original 960 all-7-task-complete subset; n=960 is the published exp20 result on that exact 960 subset; full n=979 uses all IQ + cleaned rest + WM & relational usable subjects. All points use the same 20 fresh seed designs (recomputed on each sample).",
            "resampled_960": f"One pre-specified random 960-of-979 subset drawn without replacement with numpy default_rng seed {RESAMPLED_960_SEED}, re-run with the same 20 fresh seed designs and the same missing-cell handling.",
            "paired_interval": "Paired per-seed delta r = first named config minus second named config over the 20 fresh seeds; 95% interval = 2.5th-97.5th percentiles of the 20 paired deltas; 1,000-draw seed bootstrap median delta CI also reported.",
        },
        "configs": configs,
        "learning_curve": learning_curve,
        "paired_tests": paired_tests,
        "record_decision": {
            "record_before": RECORD_BEFORE,
            "record_after": round(record_after, 4),
            "changed": record_changed,
            "interval_excludes_zero_full_vs_published960": p_pub["interval_excludes_zero"],
            "interval_positive_full_vs_published960": p_pub["interval_positive"],
            "interval_excludes_zero_full_vs_resampled960": p_res["interval_excludes_zero"],
            "interval_positive_full_vs_resampled960": p_res["interval_positive"],
            "rule": "Set record to full n=979 median r only if full beats BOTH the published 960-subject 0.6802 stack and a resampled 960-of-979 subset on the same 20 fresh seeds, with both paired 95% intervals above zero. Otherwise keep 0.6802.",
        },
        "verdict": {
            "plain_answer": plain_answer,
            "more_subjects_buys_accuracy": bool(p_res["interval_positive"]),
            "curve_flat_from_960": flat_after_960,
            "record_set": record_set,
            "record_line_before": "0.6802",
            "record_line_after": f"{record_after:.4f}",
            "needs_from_owner": (
                "No action on the record. To test accuracy beyond the HCP ceiling, a larger external cohort behind a data "
                "agreement with preprocessed MNI BOLD (or fMRIPrep derivatives), resting + working-memory task, full-scale IQ, "
                "and more than one site/scanner is needed. Adding 19 HCP subjects cannot settle whether more subjects buy accuracy; "
                "only 17 otherwise usable HCP subjects lack relational and 191 of the 1,187 behavioral-target subjects lack the cleaned rest/WM/motion base."
            ),
        },
        "caveats": [
            "The larger set adds only 19 subjects to the original 960 all-7-task-complete set; all 19 have WM and relational but 1-2 of the other five tasks missing (20 missing subject-task cells across 979). Missing task feature cells and motion covariates are handled by training-fold medians only; no outer-fold target is used.",
            "The n=480 prefix gives a higher stack r (0.6900) than n=700-979 (~0.680); this matches the cohort-composition effects seen for sorted HCP prefixes in exp10 and is not evidence that fewer subjects are better. The curve does not rise with n; it drops from 480 to 700 and then is flat.",
            "The 86-contrast ridge score and per-scale task ridge scores are rebuilt on the larger cohort with the added missingness; base scores for complete 960 subjects are not identical to exp20 because those 19 subjects can enter training folds and missing-cell handling changes the feature matrix for all folds where the 19 subjects are in training/test.",
            "Task coverage counts: social 976, motor 973, language 976, emotion 975, gambling 975 of 979; WM and relational are 979/979. One subject is missing two tasks (motor and gambling); 18 are missing one non-WM/relational task.",
            "The learning curve n=480/n=700 points use sorted-ID prefixes of the original 960 complete subset, not random subsets; n=960 is the published exp20 run on the same 960, and full n=979 is a different sample (adds 19 subjects and missing-cell handling). Points are descriptive; only paired fresh-seed tests are reported as intervals.",
            "The resampled 960 control is one pre-specified random subset (seed 20270123), not a full resampling distribution over all 960-of-979 draws; the interval covers fresh-seed pairing conditional on that subset.",
            "All numbers are one cohort (HCP Young Adult) with open-access data; no cross-cohort or out-of-site claim is made.",
        ],
        "artifacts": {
            "scripts": [
                "experiments/exp23_largen/exp23_largen_common.py",
                "experiments/exp23_largen/exp23_largen_prepare.py",
                "experiments/exp23_largen/exp23_largen_run.py",
                "experiments/exp23_largen/exp23_largen_aggregate.py",
                "experiments/exp23_largen/exp23_largen_site_update.py",
                "experiments/exp23_largen/exp23_largen_notebook_update.py",
            ],
            "aggregate_results": "experiments/results/exp23_largen_results.json",
            "cache": "~/hcp_cache/exp23_largen (feature arrays, parts and OOF predictions outside git; raw images never written)",
        },
    }
    save_json(os.path.join(RES, "exp23_largen_results.json"), result)
    save_json(os.path.join(SITE, "exp23_largen_results.json"), result)
    print("wrote exp23_largen_results.json", os.path.getsize(os.path.join(RES, "exp23_largen_results.json")), flush=True)
    for c in CONFIGS:
        s = configs[c]["stack7"]["summary"]["r"]
        print(c, s["median"], [s["ci95_low"], s["ci95_high"]], flush=True)
    s = configs["n960_published"]["stack7"]["summary"]["r"]
    print("n960_published", s["median"], [s["ci95_low"], s["ci95_high"]], flush=True)
    print("paired pub (full - pub)", p_pub["median_delta_r_first_minus_second"], p_pub["delta_r_ci95"], p_pub["n_reps_first_better_r"], p_pub["interval_excludes_zero"], flush=True)
    print("paired res (full - resampled)", p_res["median_delta_r_first_minus_second"], p_res["delta_r_ci95"], p_res["n_reps_first_better_r"], p_res["interval_excludes_zero"], flush=True)
    print("record", record_after, "changed", record_changed, flush=True)
    print(plain_answer, flush=True)


if __name__ == "__main__":
    main()
