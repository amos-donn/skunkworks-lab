"""Aggregate Experiment 13 core, LOO and lean results into one aggregate-only JSON."""
from __future__ import annotations

import datetime
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public"
EXP13_CACHE = Path.home() / "hcp_cache" / "exp13_contrasts"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp13_contrasts_common import EXP13_CACHE as CACHE_DIR, paired_compare  # noqa: E402


def compact_model(entry, include_reps=False):
    out = {}
    for k in ["meta", "summary", "alpha_summary", "base_alpha_summary", "stack_weights_order",
              "stack_weights_summary", "stack_intercept_summary", "selected_k_summary"]:
        if k in entry:
            out[k] = entry[k]
    if include_reps and "replicates" in entry:
        out["replicates"] = entry["replicates"]
    return out


def main():
    core = json.loads((RES / "exp13_contrasts_core.json").read_text())
    loo = json.loads((RES / "exp13_contrasts_loo.json").read_text())
    lean = json.loads((RES / "exp13_contrasts_lean.json").read_text())
    feat_meta = json.loads((Path(CACHE_DIR) / "contrasts.json").read_text())

    baseline = core["models"]["baseline_exp11_7"]
    full = core["models"]["full_all_contrasts"]
    stack = core["models"]["family_nnls_stack"]
    lean_m = lean["models"]["lean_loo_selected"]

    paired = {
        "full_all_contrasts_vs_baseline_exp11_7": paired_compare(
            baseline, full, "full_all_contrasts - baseline_exp11_7"),
        "family_nnls_stack_vs_baseline_exp11_7": paired_compare(
            baseline, stack, "family_nnls_stack - baseline_exp11_7"),
        "lean_loo_selected_vs_baseline_exp11_7": paired_compare(
            baseline, lean_m, "lean_loo_selected - baseline_exp11_7"),
        "lean_loo_selected_vs_full_all_contrasts": paired_compare(
            full, lean_m, "lean_loo_selected - full_all_contrasts"),
    }

    # Paired interval statement: do any main comparisons exclude zero?
    excl = []
    for name, p in paired.items():
        if not p:
            continue
        lo, hi = p["delta_r_ci95"]
        if lo > 0:
            excl.append({"comparison": name, "direction": "positive", "median_delta_r": p["median_delta_r_b_minus_a"], "ci95": [lo, hi]})
        elif hi < 0:
            excl.append({"comparison": name, "direction": "negative", "median_delta_r": p["median_delta_r_b_minus_a"], "ci95": [lo, hi]})
    any_excl = bool(excl)
    excl_names = {x["comparison"] for x in excl}
    incl = []
    for name, p in paired.items():
        if not p:
            continue
        if name not in excl_names:
            incl.append({"comparison": name, "median_delta_r": p["median_delta_r_b_minus_a"], "ci95": p["delta_r_ci95"]})

    loo_rows = []
    for c in loo["contrasts"]:
        w = c.get("without_vs_full", {})
        loo_rows.append({
            "index": c["index"], "task": c["task"], "cope": c["cope"], "name": c["name"],
            "label": c["label"],
            "median_r_without": c["summary"]["r"]["median"],
            "r_ci95_without": [c["summary"]["r"]["ci95_low"], c["summary"]["r"]["ci95_high"]],
            "r2_without": c["summary"]["r2"]["median"],
            "mae_without": c["summary"]["mae"]["median"],
            "hi_lo_formula_without": c["summary"]["hi_lo_formula"]["median"],
            "hi_lo_empirical_without": c["summary"]["hi_lo_empirical"]["median"],
            "alpha_median": c.get("alpha_summary", {}).get("median"),
            "delta_r_removed_minus_full": w.get("median_delta_r_removed_minus_full"),
            "delta_r_ci95": w.get("delta_r_ci95"),
            "n_reps_removed_better_r": w.get("n_reps_removed_better_r"),
            "delta_r2_removed_minus_full": w.get("median_delta_r2_removed_minus_full"),
            "delta_mae_removed_minus_full": w.get("median_delta_mae_removed_minus_full"),
            "interval_excludes_zero": w.get("interval_excludes_zero"),
            "carries_signal_by_point_rule": w.get("carries_signal_by_point_rule"),
            "carries_signal_by_interval": w.get("carries_signal_by_interval"),
        })
    loo_rows_sorted = sorted(loo_rows, key=lambda r: (r["delta_r_removed_minus_full"] if r["delta_r_removed_minus_full"] is not None else 999))

    out = {
        "meta": {
            "experiment": "Experiment 13 - all HCP task contrast (cope) maps at Schaefer-1000",
            "built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target": "CogTotalComp_AgeAdj",
            "headline_cv": "family-batch-grouped 10-fold (family10)",
            "n": core["meta"]["n"],
            "row_count": core["meta"]["row_count"],
            "n_reps": core["meta"]["n_reps"],
            "seed": core["meta"]["seed"],
            "covariates": core["meta"]["covariates"],
            "reference_baseline_family10_r": 0.6444,
            "note": "Aggregate-only JSON: split-level metrics, paired split-design deltas, alpha/weight summaries and contrast metadata; no subject rows, subject IDs, raw features or credentials.",
        },
        "protocol": {
            "cohort": "Same 960 all-7-task-complete HCP Young Adult subjects as Experiment 11's Schaefer-1000 all-task model; same target CogTotalComp_AgeAdj.",
            "covariates": core["meta"]["covariates"],
            "outer_cv": core["meta"]["outer_cv"],
            "outer_cv_description": core["meta"]["outer_cv_description"],
            "inner_cv": "4-fold subject-unique CV inside each outer-training fold; ridge alpha grid 0.01..100000 chosen by MSE.",
            "preprocessing": core["meta"]["preprocessing"],
            "family_grouping_source": core["meta"]["family_grouping_source"],
            "family_batch_summary": core["meta"]["family_batch_summary"],
            "alpha_grid": core["meta"]["alphas"],
            "reference_baseline_family10_r": 0.6444,
            "reference_note": "The exp11 7-task reference model (one selected contrast per family) is recomputed in this runner on the same 20 fold designs and rows; it reproduces the .6444 reference.",
        },
        "feature_set": {
            "n_rows": feat_meta["n_rows"],
            "n_contrasts": feat_meta["n_contrasts"],
            "n_parcels": feat_meta["n_parcels"],
            "n_features": feat_meta["n_features"],
            "task_cope_counts": feat_meta["task_cope_counts"],
            "selected_7_reference": feat_meta["selected_7_reference"],
            "missing": feat_meta["missing"],
            "validation_vs_exp11": feat_meta["validation_vs_exp11"],
            "source": feat_meta["source"],
            "feature_layout": feat_meta["feature_layout"],
            "contrasts": [
                {"index": c["index"], "task": c["task"], "cope": c["cope"], "name": c["name"], "label": c["label"]}
                for c in feat_meta["contrasts"]
            ],
            "cope_numbers_note": "All 86 available level-2 MSMAll cope maps across the 7 families are included: WM copes 1-30, RELATIONAL 1-6, SOCIAL 1-6, MOTOR 1-26, LANGUAGE 1-6, EMOTION 1-6, GAMBLING 1-6. Contrast names are the Contrasts.txt labels in cope-number order.",
            "redundancy_note": "Several of the 86 maps are mathematically related (e.g., neg_* contrasts are sign reversals; subtraction pairs such as A-B and B-A are opposites; marginal and category means are linear combinations). They are retained because the request was all available cope maps; ridge handles the collinearity, and the LOO/lean analysis quantifies which contrasts carry signal.",
        },
        "models": {
            "baseline_exp11_7": compact_model(baseline, include_reps=True),
            "full_all_contrasts": compact_model(full, include_reps=True),
            "family_nnls_stack": compact_model(stack, include_reps=True),
            "lean_loo_selected": compact_model(lean_m, include_reps=True),
        },
        "paired_vs_baseline": paired,
        "paired_intervals_excluding_zero": {
            "any_main_comparison_excludes_zero": any_excl,
            "main_comparisons": excl,
            "main_comparisons_including_zero": incl,
        },
        "loo": {
            "meta": loo["meta"],
            "selection_rule": loo["meta"]["selection_rule"],
            "caveat": loo["meta"]["caveat"],
            "n_carrying_signal": len(loo["carrying_signal"]),
            "n_dropped_adds_nothing": len(loo["dropped_adds_nothing"]),
            "carrying_signal": loo["carrying_signal"],
            "dropped_adds_nothing": loo["dropped_adds_nothing"],
            "n_contrast_intervals_excluding_zero": int(sum(1 for r in loo_rows if r["interval_excludes_zero"])),
            "n_contrast_intervals_negative_excluding_zero": int(sum(1 for r in loo_rows if r["carries_signal_by_interval"])),
            "n_contrast_intervals_positive_excluding_zero": int(sum(1 for r in loo_rows if r["interval_excludes_zero"] and not r["carries_signal_by_interval"])),
            "table_sorted_by_delta_removed_minus_full": loo_rows_sorted,
        },
        "lean_form": {
            "meta": lean_m["meta"],
            "paired": lean.get("paired", {}),
        },
        "caveats": [
            "Single cohort (HCP Young Adult, n=960 all-7-task-complete); no cross-cohort or best-in-literature record claim.",
            "All intervals are paired split-design intervals over 20 family-batch-grouped folds of the same subjects, not subject-sampling or external-validation intervals.",
            "LOO contrast selection and the lean refit use the same 20 split designs and data; the lean estimate is post-selection and optimistic, not an independent validation.",
            "The 86-contrast set is highly collinear: many contrasts are sign reversals or linear combinations of others; individual LOO deltas are small and should not be read as unique biological importance.",
            "86 LOO comparisons and multiple model comparisons are exploratory and not multiplicity-adjusted; per-contrast intervals excluding zero are nominal.",
            "The family NNLS stack uses one ridge per task family over all family contrasts; the stack weights are learned on inner-OOF scores only, but the model is still one of several exploratory variants tested here.",
            "Same covariates as Experiment 11 (age, sex, 7 task motion) so the paired comparison holds; no rest motion was used and the pure task+rest stack was not rerun in this chat.",
            "The family-disjoint split designs come from the public Brainmarks batch file; exact leave-one-family-out is not available from restricted pedigree IDs.",
        ],
    }
    out_path = RES / "exp13_contrasts_results.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(out_path)
    SITE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, SITE / "exp13_contrasts_results.json")
    # Also copy intermediate aggregate files alongside (prefixed).
    for src_name in ["exp13_contrasts_core.json", "exp13_contrasts_loo.json", "exp13_contrasts_lean.json"]:
        shutil.copyfile(RES / src_name, SITE / src_name)
    print("wrote", out_path, "and site copies")
    print("any_main_excludes_zero", any_excl, excl)
    for k, m in out["models"].items():
        s = m["summary"]
        print(f"  {k}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} hi/lo={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}% p={s['n_features']}")
    for k, p in paired.items():
        if p:
            print(f"  {k}: delta={p['median_delta_r_b_minus_a']:+.4f} [{p['delta_r_ci95'][0]:+.4f},{p['delta_r_ci95'][1]:+.4f}] improved={p['n_reps_b_better_r']}/{p['n_paired_reps']} dR2={p['median_delta_r2_b_minus_a']:+.4f} dMAE={p['median_delta_mae_b_minus_a']:+.3f}")
    print("loo carrying", len(loo["carrying_signal"]), [c["label"] for c in loo["carrying_signal"]])
    print("loo dropped", len(loo["dropped_adds_nothing"]), [c["label"] for c in loo["dropped_adds_nothing"]])


if __name__ == "__main__":
    main()
