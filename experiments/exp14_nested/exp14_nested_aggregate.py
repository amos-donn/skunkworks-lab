"""Aggregate Experiment 14 nested-validation results (aggregate only)."""
from __future__ import annotations

import datetime
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public"
EXP14_PARTS = Path.home() / "hcp_cache" / "exp14_nested" / "parts"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp14_nested_common import (  # noqa: E402
    ALL_CONTRASTS, EXP13_CARRIER_INDICES, FRESH_SEED_BASE, N_CONTRASTS, N_FEATURES,
    N_PARCELS, OLD_SEED_BASE, REPS, REST_EDGES, SEED, TASKS, alpha_counts,
    paired_compare, summarize_model,
)


def load_parts(split_set: str):
    parts = []
    for r in range(REPS):
        p = EXP14_PARTS / f"{split_set}_rep{r:02d}.json"
        if not p.exists():
            raise RuntimeError(f"missing part {p}")
        parts.append(json.loads(p.read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def aggregate_split(split_set: str, parts: list[dict], n: int):
    model_names = ["baseline_exp11_7", "nested_lean", "nnls_nested_lean_plus_rest"]
    reps = {m: [p["metrics"][m] for p in parts] for m in model_names}
    per_fold = [f for p in parts for f in p["folds"]]
    sel_counts = np.array([f["n_selected"] for f in per_fold], dtype=int)
    features_per_fold = sel_counts * N_PARCELS
    alpha_base = [f["alpha_baseline"] for f in per_fold]
    alpha_lean = [f["alpha_lean"] for f in per_fold if f["alpha_lean"] is not None]
    alpha_rest = [f["alpha_rest"] for f in per_fold]
    w_task = np.array([f["stack_weights"][0] for f in per_fold], dtype=float)
    w_rest = np.array([f["stack_weights"][1] for f in per_fold], dtype=float)
    b_stack = np.array([f["stack_intercept"] for f in per_fold], dtype=float)
    runtime = sum(float(p.get("runtime_s", 0.0)) for p in parts)

    p_nested = int(np.median(features_per_fold))
    p_rest_plus = int(REST_EDGES + p_nested)
    models = {
        "baseline_exp11_7": {
            "meta": {
                "model": "baseline_exp11_7",
                "description": "Exp11 seven selected contrasts (one per task family), 6,986 features; recomputed on these rows and folds.",
                "n_features": 7 * N_PARCELS,
            },
            "summary": summarize_model(reps["baseline_exp11_7"], n, 7 * N_PARCELS, REPS, runtime),
            "replicates": reps["baseline_exp11_7"],
            "alpha_summary": alpha_counts(alpha_base),
        },
        "nested_lean": {
            "meta": {
                "model": "nested_lean",
                "description": "Ridge on contrasts selected by the exp13 leave-one-contrast-out carrier rule inside each outer-training fold only (inner 4-fold subject-unique CV, own inner-selected alpha per contrast); outer test fold never used for selection. Feature count varies by fold.",
                "n_features_median": p_nested,
                "n_features_per_fold": {
                    "median": float(np.median(features_per_fold)),
                    "q25": float(np.percentile(features_per_fold, 25)),
                    "q75": float(np.percentile(features_per_fold, 75)),
                    "min": int(features_per_fold.min()),
                    "max": int(features_per_fold.max()),
                    "mean": float(features_per_fold.mean()),
                },
                "n_selected_contrasts": {
                    "median": float(np.median(sel_counts)),
                    "q25": float(np.percentile(sel_counts, 25)),
                    "q75": float(np.percentile(sel_counts, 75)),
                    "min": int(sel_counts.min()),
                    "max": int(sel_counts.max()),
                    "mean": float(sel_counts.mean()),
                    "n_folds": int(len(sel_counts)),
                },
                "n_folds_zero_selected": int((sel_counts == 0).sum()),
            },
            "summary": summarize_model(reps["nested_lean"], n, p_nested, REPS, runtime),
            "replicates": reps["nested_lean"],
            "alpha_summary": alpha_counts(alpha_lean),
        },
        "nnls_nested_lean_plus_rest": {
            "meta": {
                "model": "nnls_nested_lean_plus_rest",
                "description": "NNLS stack of the nested-lean task ridge OOF score and a rest-only ridge score on the exp8/exp12 Glasser-360 rest block (64,620 edges, row-z-scored per subject), with free intercept; weights and intercept learned on inner-OOF scores inside each outer-training fold only. Same covariates as exp11-13 (age, sex, 7 task motions); no motion_rest used.",
                "n_features_rest_edges": REST_EDGES,
                "n_features_nested_lean_median": p_nested,
                "n_features": p_rest_plus,
            },
            "summary": summarize_model(reps["nnls_nested_lean_plus_rest"], n, p_rest_plus, REPS, runtime),
            "replicates": reps["nnls_nested_lean_plus_rest"],
            "rest_alpha_summary": alpha_counts(alpha_rest),
            "stack_weights_summary": {
                "order": ["nested_lean_task_score", "rest_block_ridge_score"],
                "nested_lean_task_score": {
                    "median": round(float(np.median(w_task)), 4),
                    "mean": round(float(w_task.mean()), 4),
                    "min": round(float(w_task.min()), 4),
                    "max": round(float(w_task.max()), 4),
                    "frac_nonzero": round(float((w_task > 1e-8).mean()), 3),
                },
                "rest_block_ridge_score": {
                    "median": round(float(np.median(w_rest)), 4),
                    "mean": round(float(w_rest.mean()), 4),
                    "min": round(float(w_rest.min()), 4),
                    "max": round(float(w_rest.max()), 4),
                    "frac_nonzero": round(float((w_rest > 1e-8).mean()), 3),
                },
                "intercept": {
                    "median": round(float(np.median(b_stack)), 3),
                    "mean": round(float(b_stack.mean()), 3),
                },
            },
        },
    }
    paired = {
        "nested_lean_vs_baseline_exp11_7": paired_compare(
            models["baseline_exp11_7"], models["nested_lean"], "nested_lean - baseline_exp11_7"),
        "nnls_nested_lean_plus_rest_vs_nested_lean": paired_compare(
            models["nested_lean"], models["nnls_nested_lean_plus_rest"],
            "nnls_nested_lean_plus_rest - nested_lean"),
        "nnls_nested_lean_plus_rest_vs_baseline_exp11_7": paired_compare(
            models["baseline_exp11_7"], models["nnls_nested_lean_plus_rest"],
            "nnls_nested_lean_plus_rest - baseline_exp11_7"),
    }
    return {
        "split_set": split_set,
        "n_reps": REPS,
        "n_folds_total": int(len(per_fold)),
        "models": models,
        "paired": paired,
        "selection_summary": {
            "n_selected_contrasts_median": float(np.median(sel_counts)),
            "n_selected_contrasts_mean": float(sel_counts.mean()),
            "n_selected_contrasts_min": int(sel_counts.min()),
            "n_selected_contrasts_max": int(sel_counts.max()),
            "n_selected_features_median": float(np.median(features_per_fold)),
            "n_selected_features_min": int(features_per_fold.min()),
            "n_selected_features_max": int(features_per_fold.max()),
        },
    }


def main():
    data_orig = load_parts("original")
    data_fresh = load_parts("fresh")
    n = 960
    orig = aggregate_split("original", data_orig, n)
    fresh = aggregate_split("fresh", data_fresh, n)

    # Baseline reproduction check against exp13 core results.
    exp13_core_path = RES / "exp13_contrasts_core.json"
    validation = {}
    if exp13_core_path.exists():
        core = json.loads(exp13_core_path.read_text())
        e13 = core["models"]["baseline_exp11_7"]["replicates"]
        o13 = orig["models"]["baseline_exp11_7"]["replicates"]
        validation["max_abs_r_diff_original_baseline_vs_exp13"] = float(
            max(abs(a["r"] - b["r"]) for a, b in zip(o13, e13))
        )
        validation["exp13_reference_median_r"] = core["models"]["baseline_exp11_7"]["summary"]["r"]["median"]
    validation["original_nested_lean_median_r"] = orig["models"]["nested_lean"]["summary"]["r"]["median"]
    validation["fresh_nested_lean_median_r"] = fresh["models"]["nested_lean"]["summary"]["r"]["median"]

    # Selection frequency across folds.
    def counts_for(parts):
        c = np.zeros(N_CONTRASTS, dtype=int)
        for p in parts:
            for f in p["folds"]:
                for ci in f["selected_indices"]:
                    c[int(ci)] += 1
        return c, int(sum(len(p["folds"]) for p in parts))

    c_orig, n_orig = counts_for(data_orig)
    c_fresh, n_fresh = counts_for(data_fresh)
    c_all = c_orig + c_fresh
    n_all = n_orig + n_fresh

    def row_for(c: dict, orig_count, fresh_count, all_count):
        ci = int(c["index"])
        return {
            "index": ci, "task": c["task"], "cope": c["cope"], "name": c["name"], "label": c["label"],
            "was_exp13_carrier": ci in set(EXP13_CARRIER_INDICES),
            "picked_original": int(orig_count),
            "picked_original_folds": n_orig,
            "picked_original_fraction": round(float(orig_count) / n_orig, 4),
            "picked_fresh": int(fresh_count),
            "picked_fresh_folds": n_fresh,
            "picked_fresh_fraction": round(float(fresh_count) / n_fresh, 4),
            "picked_combined": int(all_count),
            "picked_combined_folds": n_all,
            "picked_combined_fraction": round(float(all_count) / n_all, 4),
        }

    all_rows = [row_for(c, c_orig[c["index"]], c_fresh[c["index"]], c_all[c["index"]]) for c in ALL_CONTRASTS]
    all_rows_sorted = sorted(all_rows, key=lambda r: (-r["picked_combined"], -r["picked_original"], r["index"]))
    carrier_rows = [row_for(ALL_CONTRASTS[i], c_orig[i], c_fresh[i], c_all[i]) for i in EXP13_CARRIER_INDICES]
    carrier_rows_sorted = sorted(carrier_rows, key=lambda r: (-r["picked_combined"], r["index"]))
    carrier_freqs = np.array([r["picked_combined_fraction"] for r in carrier_rows], dtype=float)
    orig_freqs = np.array([r["picked_original_fraction"] for r in carrier_rows], dtype=float)
    fresh_freqs = np.array([r["picked_fresh_fraction"] for r in carrier_rows], dtype=float)
    instability = {
        "n_exp13_carriers": len(carrier_rows),
        "carriers_picked_zero_combined": int(sum(r["picked_combined"] == 0 for r in carrier_rows)),
        "carriers_picked_lt_25pct_combined": int(sum(r["picked_combined_fraction"] < 0.25 for r in carrier_rows)),
        "carriers_picked_ge_75pct_combined": int(sum(r["picked_combined_fraction"] >= 0.75 for r in carrier_rows)),
        "carriers_picked_ge_90pct_combined": int(sum(r["picked_combined_fraction"] >= 0.90 for r in carrier_rows)),
        "carrier_pick_fraction_combined": {
            "median": round(float(np.median(carrier_freqs)), 4),
            "min": round(float(carrier_freqs.min()), 4),
            "max": round(float(carrier_freqs.max()), 4),
            "q25": round(float(np.percentile(carrier_freqs, 25)), 4),
            "q75": round(float(np.percentile(carrier_freqs, 75)), 4),
            "mean": round(float(carrier_freqs.mean()), 4),
        },
        "carrier_pick_fraction_original": {
            "median": round(float(np.median(orig_freqs)), 4),
            "min": round(float(orig_freqs.min()), 4),
            "max": round(float(orig_freqs.max()), 4),
        },
        "carrier_pick_fraction_fresh": {
            "median": round(float(np.median(fresh_freqs)), 4),
            "min": round(float(fresh_freqs.min()), 4),
            "max": round(float(fresh_freqs.max()), 4),
        },
        "n_non_carrier_contrasts": int(N_CONTRASTS - len(carrier_rows)),
        "top_10_most_picked": [
            {"label": r["label"], "was_exp13_carrier": r["was_exp13_carrier"],
             "picked_original_fraction": r["picked_original_fraction"],
             "picked_fresh_fraction": r["picked_fresh_fraction"],
             "picked_combined_fraction": r["picked_combined_fraction"]}
            for r in all_rows_sorted[:10]
        ],
        "top_10_least_picked_exp13_carriers": [
            {"label": r["label"], "picked_original_fraction": r["picked_original_fraction"],
             "picked_fresh_fraction": r["picked_fresh_fraction"],
             "picked_combined_fraction": r["picked_combined_fraction"]}
            for r in sorted(carrier_rows, key=lambda x: (x["picked_combined_fraction"], x["index"]))[:10]
        ],
        "non_carriers_picked_more_than_some_carriers": int(sum(
            (not r["was_exp13_carrier"]) and r["picked_combined_fraction"] > min(carrier_freqs)
            for r in all_rows
        )),
    }

    # Stack condition: did the nested lean estimate hold above the same-fold baseline?
    p_orig = orig["paired"]["nested_lean_vs_baseline_exp11_7"]
    p_fresh = fresh["paired"]["nested_lean_vs_baseline_exp11_7"]
    stack_condition_original = bool(p_orig["median_delta_r_b_minus_a"] > 0)
    stack_condition_fresh = bool(p_fresh["median_delta_r_b_minus_a"] > 0)

    side = {
        "exp13_reference_baseline_r": 0.6444,
        "baseline_exp11_7": {
            "original": orig["models"]["baseline_exp11_7"]["summary"],
            "fresh": fresh["models"]["baseline_exp11_7"]["summary"],
        },
        "nested_lean": {
            "original": orig["models"]["nested_lean"]["summary"],
            "fresh": fresh["models"]["nested_lean"]["summary"],
        },
        "nnls_nested_lean_plus_rest": {
            "original": orig["models"]["nnls_nested_lean_plus_rest"]["summary"],
            "fresh": fresh["models"]["nnls_nested_lean_plus_rest"]["summary"],
        },
        "paired_nested_lean_vs_baseline": {
            "original": p_orig,
            "fresh": p_fresh,
        },
        "paired_nnls_stack_vs_nested_lean": {
            "original": orig["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"],
            "fresh": fresh["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"],
        },
        "paired_nnls_stack_vs_baseline": {
            "original": orig["paired"]["nnls_nested_lean_plus_rest_vs_baseline_exp11_7"],
            "fresh": fresh["paired"]["nnls_nested_lean_plus_rest_vs_baseline_exp11_7"],
        },
    }

    out = {
        "meta": {
            "experiment": "Experiment 14 - nested validation of the lean contrast set at Schaefer-1000",
            "built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target": "CogTotalComp_AgeAdj",
            "n": n,
            "n_reps_per_split_set": REPS,
            "headline_cv": "family-batch-grouped 10-fold (family10)",
            "split_seeds_original_base": OLD_SEED_BASE,
            "split_seeds_fresh_base": FRESH_SEED_BASE,
            "note": "Aggregate-only JSON: split-level metrics, paired split-design deltas, selection counts and stack weights; no subject rows, subject IDs, raw features or credentials.",
        },
        "protocol": {
            "cohort": "Same 960 all-7-task HCP Young Adult subjects and target as Experiments 11-13; same covariates (age, sex, 7 task motions).",
            "nested_selection": "Inside each outer-training fold only: inner 4-fold subject-unique CV; for the full 86-contrast model and each leave-one-contrast-out model, choose its own ridge alpha on those inner folds and form inner OOF predictions on the outer-training rows; carrier rule keeps a contrast if removing it lowers inner OOF r versus the full model (delta_removed_minus_full < 0). The outer test fold never enters selection, scaling, covariate fitting or alpha tuning. Lean ridge is then fit on the selected contrasts using the same inner folds and outer-fold preprocessing.",
            "fresh_splits": "20 new family-batch-grouped 10-fold split designs with seeds 20270101 + 1000*r (r=0..19); disjoint from the exp11-13 seeds 20261231 + 1000*r. Fresh splits use different partitions of the same 960 subjects, not new subjects.",
            "stack": "NNLS stack of the nested-lean task ridge OOF score and a rest-only ridge score on the exp8/exp12 Glasser-360 rest block (64,620 edges, row-z-scored per subject), with free intercept; stack weights and intercept learned on inner-OOF scores inside each outer-training fold only. Same covariates as exp11-13; motion_rest is not used and the covariate question is not rerun.",
            "preprocessing": "Same as exp13: 86 contrast maps x 998 Schaefer-1000 parcels, per-subject per-contrast row z-score; outer-training covariate residualisation and column standardisation; inner 4-fold alpha tuning grid 0.01..100000; rest block row-z-scored per subject and same outer-fold preprocessing.",
            "family_grouping_source": "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; 20 family-disjoint batches).",
            "n_contrasts": N_CONTRASTS,
            "n_parcels": N_PARCELS,
            "n_features_full": N_FEATURES,
            "n_features_baseline": 7 * N_PARCELS,
            "rest_edges": REST_EDGES,
            "reference_baseline_r": 0.6444,
        },
        "validation_vs_exp13": validation,
        "original": orig,
        "fresh": fresh,
        "side_by_side": side,
        "selection_frequencies": {
            "exp13_carriers_table": carrier_rows_sorted,
            "all_contrasts_table": all_rows_sorted,
            "instability_summary": instability,
        },
        "stack": {
            "condition_met_original_nested_above_baseline": stack_condition_original,
            "condition_met_fresh_nested_above_baseline": stack_condition_fresh,
            "condition_definition": "Point estimate: nested-lean median r > same-fold baseline median r. Both split sets meet this point condition, but the paired nested-vs-baseline interval includes zero, so the stack is a conditional point-estimate follow-up.",
            "note": "Stack results are reported only as the requested follow-up if the nested estimate holds above baseline on the same folds.",
            "summary_original": orig["models"]["nnls_nested_lean_plus_rest"]["summary"],
            "summary_fresh": fresh["models"]["nnls_nested_lean_plus_rest"]["summary"],
            "weights_original": orig["models"]["nnls_nested_lean_plus_rest"]["stack_weights_summary"],
            "weights_fresh": fresh["models"]["nnls_nested_lean_plus_rest"]["stack_weights_summary"],
        },
        "caveats": [
            "Single cohort (HCP Young Adult, n=960). The fresh split seeds test split-design variability, not subject-sampling or external-cohort replication.",
            "The nested selection uses inner 4-fold CV inside each outer-training fold; it never uses the outer test fold, but it uses the same inner folds for alpha tuning and the carrier-rule comparison, and it is still an exploratory procedure with 86 collinear contrasts.",
            "The 31 exp13 contrasts were selected on the original 20 split designs in exp13; exp14 selection frequencies show how unstable that set is across outer folds and fresh splits.",
            "All intervals are paired split-design intervals over 20 family-batch-grouped folds of the same subjects, not external-validation intervals; no multiplicity adjustment; no record claim on one cohort.",
            "The rest block is the same exp8/exp12 Glasser-360 rest FC block (64,620 edges) used in the block-stack experiment; no individual Schaefer-1000 rest connectome exists in the open release. Rest preprocessing caveat from exp12 applies.",
            "No motion_rest was used; covariates stay age, sex and seven task motions as in exp11-13. The covariate question belongs to the other chat and was not rerun here.",
            "Some contrasts are sign reversals or linear combinations of others; selected counts and coefficients are not unique biological importance.",
        ],
    }
    po = orig["paired"]["nested_lean_vs_baseline_exp11_7"]
    pf = fresh["paired"]["nested_lean_vs_baseline_exp11_7"]
    so = orig["models"]["nested_lean"]["summary"]
    sf = fresh["models"]["nested_lean"]["summary"]
    bo = orig["models"]["baseline_exp11_7"]["summary"]
    bf = fresh["models"]["baseline_exp11_7"]["summary"]
    pso = orig["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"]
    psf = fresh["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"]
    out["verdict"] = {
        "headline": (
            f"The honest nested-lean estimate is r = {so['r']['median']:.4f} on the 20 original split designs and "
            f"r = {sf['r']['median']:.4f} on the 20 fresh split designs. The exp13 post-selection lean figure did not survive nested "
            "selection: it was mostly selection optimism, with at most a small uncertain residual above the 0.6444 baseline."
        ),
        "where_the_honest_number_lands": (
            f"Nested lean lands at 0.649 on both split sets: original r = {so['r']['median']:.4f} "
            f"[{so['r']['ci95_low']:.4f}, {so['r']['ci95_high']:.4f}], fresh r = {sf['r']['median']:.4f} "
            f"[{sf['r']['ci95_low']:.4f}, {sf['r']['ci95_high']:.4f}]. Versus the same-fold baseline "
            f"(original {bo['r']['median']:.4f}, fresh {bf['r']['median']:.4f}), paired Δr = "
            f"{po['median_delta_r_b_minus_a']:+.4f} [{po['delta_r_ci95'][0]:+.4f}, {po['delta_r_ci95'][1]:+.4f}] original "
            f"({po['n_reps_b_better_r']}/20 improved), and {pf['median_delta_r_b_minus_a']:+.4f} "
            f"[{pf['delta_r_ci95'][0]:+.4f}, {pf['delta_r_ci95'][1]:+.4f}] fresh ({pf['n_reps_b_better_r']}/20 improved). "
            f"ΔR² = {po['median_delta_r2_b_minus_a']:+.4f} original and {pf['median_delta_r2_b_minus_a']:+.4f} fresh; "
            f"ΔMAE = {po['median_delta_mae_b_minus_a']:+.3f} and {pf['median_delta_mae_b_minus_a']:+.3f} (slightly worse error on original). "
            "Both paired intervals include zero."
        ),
        "selection_optimism": (
            f"The exp13 post-selection figure was mostly selection optimism, not fully real. The drop to the nested "
            f"{so['r']['median']:.4f} is about the size of the apparent exp13 gain over baseline. "
            f"The nested estimate is only {po['median_delta_r_b_minus_a']:+.4f} above the {bo['r']['median']:.4f} baseline, only "
            f"{po['n_reps_b_better_r']}/20 split designs improve, and the paired interval includes zero. At most a small part of the gain is real, "
            "but this experiment does not establish a gain above baseline; MAE is slightly worse and empirical high/low agreement is lower than baseline."
        ),
        "record_line": (
            f"Nested lean r = {so['r']['median']:.4f} (95% CI {so['r']['ci95_low']:.4f}–{so['r']['ci95_high']:.4f}); "
            f"Δr = {po['median_delta_r_b_minus_a']:+.4f} [{po['delta_r_ci95'][0]:+.4f}, {po['delta_r_ci95'][1]:+.4f}] vs baseline "
            f"{bo['r']['median']:.4f}, {po['n_reps_b_better_r']}/20 improved; fresh splits r = {sf['r']['median']:.4f} "
            f"(Δr = {pf['median_delta_r_b_minus_a']:+.4f} [{pf['delta_r_ci95'][0]:+.4f}, {pf['delta_r_ci95'][1]:+.4f}], "
            f"{pf['n_reps_b_better_r']}/20). Use 0.649, not the superseded exp13 post-selection figure, with baseline 0.644 and the paired interval."
        ),
        "owner_needs": (
            "Owner decision: replace the exp13 post-selection figure in the record line with the nested 0.649 "
            "(baseline 0.644, paired interval includes zero). No new data, service or implementation is needed from the owner. Do not claim a reliable "
            "task-only gain over baseline on this cohort. The conditional NNLS stack with the rest block adds "
            f"{pso['median_delta_r_b_minus_a']:+.4f} r [{pso['delta_r_ci95'][0]:+.4f}, {pso['delta_r_ci95'][1]:+.4f}] original and "
            f"{psf['median_delta_r_b_minus_a']:+.4f} [{psf['delta_r_ci95'][0]:+.4f}, {psf['delta_r_ci95'][1]:+.4f}] fresh vs nested lean alone, "
            "but the nested lean base itself is not clearly above baseline. No motion_rest was used; the covariate question stays with the other chat."
        ),
    }
    out_path = RES / "exp14_nested_results.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(out_path)
    SITE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, SITE / "exp14_nested_results.json")
    print("wrote", out_path, "and site copy")
    for split in ["original", "fresh"]:
        d = out[split]
        print(f"=== {split}")
        for m in ["baseline_exp11_7", "nested_lean", "nnls_nested_lean_plus_rest"]:
            s = d["models"][m]["summary"]
            print(f"  {m}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} hi={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}%")
        for k in ["nested_lean_vs_baseline_exp11_7", "nnls_nested_lean_plus_rest_vs_nested_lean", "nnls_nested_lean_plus_rest_vs_baseline_exp11_7"]:
            p = d["paired"][k]
            print(f"  {k}: delta={p['median_delta_r_b_minus_a']:+.4f} [{p['delta_r_ci95'][0]:+.4f},{p['delta_r_ci95'][1]:+.4f}] improved={p['n_reps_b_better_r']}/20 dR2={p['median_delta_r2_b_minus_a']:+.4f} dMAE={p['median_delta_mae_b_minus_a']:+.3f}")
        print("  selection median n:", d["selection_summary"])
    print("stack conditions", stack_condition_original, stack_condition_fresh)
    print("instability", json.dumps(instability, indent=1)[:1200])


if __name__ == "__main__":
    main()
