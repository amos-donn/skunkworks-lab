"""Append the Experiment 24 gating + CPM section to the lab notebook."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP24GT_NOTE_START -->"
END = "<!-- EXP24GT_NOTE_END -->"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def fmt_r(m):
    r = m["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_p(p):
    if not p:
        return "—"
    return (
        f"{p['median_delta_r_first_minus_second']:+.4f} "
        f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}] "
        f"({p['n_reps_first_better_r']}/20 first-named better; excludes zero: {p['interval_excludes_zero']})"
    )


def build_section(data: dict) -> str:
    meta = data["meta"]
    pr = data["protocol"]
    models = data["models"]
    pt = data["paired_tests"]
    w = data["weights"]
    rd = data["record_decision"]
    v = data["verdict"]
    pv = data.get("prepare_validation") or {}
    wg = w["gating_expert_weights"]
    w8 = w["stack8_weights"]
    w7 = w["stack7_weights"]
    cd = w["cpm_diagnostics"]

    L = [START]
    L.append("## Experiment 24 - Subject-similarity gating and CPM node-strength input")
    L.append("")
    L.append(
        "**Date:** 2027-01-01. **Status:** complete. **Cohort:** exact exp20/exp17 HCP Young Adult, n = 960. "
        "**Seeds:** the same 20 fresh family-batch-grouped split designs (20270103 + 1000*r; 10 folds; inner 4-fold "
        "subject-unique tuning). **Paired against:** 0.6802 seven-input stack. "
        f"**Record line:** {'updated to ' + str(rd['record_after']) if rd['changed'] else 'unchanged at 0.6802'}. "
        "**Aggregate-only JSON:** `experiments/results/exp24_gate_results.json`."
    )
    L.append("")
    L.append("### Plain answer")
    L.append("")
    L.append(f"- {v['plain_answer']}")
    L.append(f"- **One-line verdict:** {v['one_line']}")
    L.append(f"- **Honest ceiling:** {v['honest_ceiling']}")
    L.append(f"- **Needs from the owner:** {v['needs_from_owner']}")
    L.append("")
    L.append("### 1. Data, validation and protocol")
    L.append("")
    L.append(
        "- **Cohort and splits:** exact 960-subject exp20/exp17 HCP Young Adult cohort, same features and same 20 "
        "fresh family-batch-grouped split designs as exp20. Recomputed stack7 matches the published 0.6802 result "
        f"on every seed: median r = {models['stack7_exp20_recipe']['summary']['r']['median']:.4f}; paired delta vs "
        f"exp20 = {fmt_p(pt['stack7_minus_exp20_6802'])}."
    )
    L.append(
        "- **Schaefer-400 rest extraction:** no Schaefer-400 resting FC cache existed, so exact-S3 Schaefer-200 and "
        "Schaefer-400 rest edges were streamed for all 960 subjects from four cleaned MSMAll ICA-FIX runs (raw images "
        "not kept). Extracted Schaefer-200 edges reproduce the cached exp20 matrix: raw max abs "
        f"{pv.get('validation_200_raw_vs_exp20_max_abs')}; row-z max abs "
        f"{pv.get('validation_200_rowz_vs_exp20_max_abs')}; validation_ok = {pv.get('validation_ok')} "
        f"(n = {pv.get('n')})."
    )
    L.append(
        "- **Change 1 — subject-similarity gating:** connectivity space is exact-S3 Schaefer-200 resting FC row-z "
        "(19,900 edges) with mean squared edge difference. "
        f"{wg['n_experts']} local weighted-ridge experts (free intercept, fixed ridge alpha "
        f"{wg['ridge_alpha']:.1f}) have centres chosen deterministically by farthest-point sampling of training "
        "subjects (training medoid first). Each expert is weighted toward training subjects near its centre with a "
        "Gaussian in connectivity distance; a test subject is predicted by the Gaussian similarity-gated average "
        "of expert predictions. Features are the seven base inputs plus the full stack7 score (8 features). "
        f"Neighbourhood width is tuned from {len(wg['width_grid_multipliers'])} values (0.25-16x median pairwise "
        "RMS edge difference) by inner 4-fold subject-unique CV inside each outer-training fold only; no outer-test "
        "target enters."
    )
    L.append(
        "- **Change 2 — CPM-style edge selection:** resting FC at Schaefer-200 (19,900 edges) and Schaefer-400 "
        "(79,800 edges) is residualised on age, sex and seven task motions with training coefficients. In each "
        "outer-training fold, positive and negative networks are selected separately by Pearson correlation with "
        "the residualised target at two-sided p<0.01 (threshold fixed, not tuned). Node strength is the sum of "
        "selected residualised edge values incident to each parcel, separately for 200 positive, 200 negative, 400 "
        "positive and 400 negative networks (1,200 features, standardised on training rows). A nested ridge score "
        "on these features (inner 4-fold subject-unique alpha tuning) is one extra stack input (stack8). Outer-test "
        "CPM scores select edges on outer-training rows only; the outer-training OOF CPM score used to tune alpha "
        "and fit the stack re-selects edges inside each inner fold on inner-training rows only."
    )
    L.append("")
    L.append("### 2. Results on the 20 fresh seeds")
    L.append("")
    rows = []
    labels = [
        ("stack7_exp20_recipe", "Recomputed stack7 (five scales + rest + 86-contrast)"),
        ("gating_local_experts", "Change 1: subject-similarity gated local experts"),
        ("cpm_node_strength_score", "Change 2: CPM node-strength score alone"),
        ("stack8_five_scales_rest_full86_cpm", "Stack8 (seven inputs + CPM node-strength input)"),
    ]
    for key, lab in labels:
        sm = models[key]["summary"]
        rows.append([lab, fmt_r(sm), f"{sm['r2']['median']:.4f}", f"{sm['mae']['median']:.3f}"])
    L.append(md_table(["Model", "Median r [95% CI]", "R² median", "MAE median (IQ pts)"], rows))
    L.append("")
    L.append("### 3. Paired fresh-seed comparisons against 0.6802")
    L.append("")
    L.append(
        "Delta r, delta R² and delta MAE are first named config minus second named config, paired on the same 20 "
        "fresh seeds. Intervals are the 2.5th-97.5th percentiles of the 20 paired deltas. Seeds improved counts seeds "
        "where the first named config has higher r."
    )
    L.append("")
    pairs = [
        ("gating_minus_exp20_6802", "Gating local experts minus exp20 0.6802"),
        ("stack8_minus_exp20_6802", "Stack8 (+CPM input) minus exp20 0.6802"),
        ("cpm_score_minus_exp20_6802", "CPM score alone minus exp20 0.6802"),
        ("stack7_minus_exp20_6802", "Recomputed stack7 minus exp20 0.6802 (sanity)"),
        ("gating_minus_recomputed_stack7", "Gating minus recomputed stack7"),
        ("stack8_minus_gating", "Stack8 minus gating"),
    ]
    prow = []
    for k, lab in pairs:
        p = pt[k]
        if not p:
            continue
        prow.append([
            lab, f"{p['median_delta_r_first_minus_second']:+.4f}",
            f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
            f"{p['n_reps_first_better_r']}/20", "yes" if p["interval_excludes_zero"] else "no",
            f"{p['median_delta_r2_first_minus_second']:+.4f}",
            f"{p['median_delta_mae_first_minus_second']:+.3f}",
        ])
    L.append(md_table(
        ["Comparison", "Median Δr", "Paired 95% interval", "Seeds improved", "Excludes zero", "ΔR²", "ΔMAE"],
        prow,
    ))
    L.append("")
    L.append("### 4. Weights, chosen width and CPM selection")
    L.append("")
    L.append("**Gating expert weights** (standardised features; expert coefficient median and mean within fold, then across 200 outer folds):")
    L.append("")
    grow = []
    for f in wg["feature_names"]:
        d = wg["expert_coef_median_by_feature"][f]
        dm = wg["expert_coef_mean_by_feature"][f]
        grow.append([
            f, f"{d['median']:.4f}", f"{d['mean']:.4f}",
            f"{d['q25']:.4f}–{d['q75']:.4f}", f"{dm['median']:.4f}",
        ])
    grow.append([
        "intercept", f"{wg['expert_intercept_median']['median']:.3f}",
        f"{wg['expert_intercept_median']['mean']:.3f}", "—", "—",
    ])
    L.append(md_table(["Gating feature", "Median expert coef", "Mean expert coef", "Q25–Q75 of median", "Median of mean coef"], grow))
    L.append("")
    wcounts = wg["chosen_width_multiplier_counts"]
    wgrid = sorted(float(x) for x in wcounts.keys())
    n_folds = max(int(wg["n_outer_folds"]), 1)
    wrows = []
    for m in wgrid:
        wrows.append([
            f"{m:g}×",
            f"{wg['chosen_width_multiplier']['median']:.2f}×" if m == wgrid[0] else "—",
            wcounts[str(m)], f"{100.0 * wcounts[str(m)] / n_folds:.1f}%",
        ])
    L.append("**Chosen neighbourhood width** (multiplier of median pairwise RMS edge difference; tuned on inner folds only):")
    L.append("")
    L.append(md_table(["Width grid multiplier", "Median chosen multiplier", "Outer folds choosing", "Share of 200 folds"], wrows))
    L.append("")
    L.append(
        f"Chosen width summary: median {wg['chosen_width_multiplier']['median']:.2f}x "
        f"(Q25-Q75 {wg['chosen_width_multiplier']['q25']:.2f}-{wg['chosen_width_multiplier']['q75']:.2f}; "
        f"range {wg['chosen_width_multiplier']['min']:.2f}-{wg['chosen_width_multiplier']['max']:.2f}x); "
        f"chosen h median {wg['chosen_width_h']['median']:.4f} "
        f"(Q25-Q75 {wg['chosen_width_h']['q25']:.4f}-{wg['chosen_width_h']['q75']:.4f}); "
        f"gate effective N median {wg['gate_effective_n_test']['median']:.1f} "
        f"(Q25-Q75 {wg['gate_effective_n_test']['q25']:.1f}-{wg['gate_effective_n_test']['q75']:.1f}); "
        f"max gate weight median {wg['gate_max_weight_test']['median']:.3f}."
    )
    L.append("")
    L.append("**Stack8 NNLS weights** (200 outer folds; CPM node strength is the new input):")
    L.append("")
    w8rows = []
    for inp in w8["inputs"]:
        d = w8["by_input"][inp]
        w8rows.append([
            inp, f"{d['median']:.4f}", f"{d['mean']:.4f}", f"{d['q25']:.4f}–{d['q75']:.4f}",
            f"{d['fraction_nonzero']*100:.1f}%", f"{d['fraction_ge_0_05']*100:.1f}%",
            f"{d['fraction_ge_0_10']*100:.1f}%",
        ])
    w8rows.append([
        "intercept", f"{w8['intercept']['median']:.3f}", f"{w8['intercept']['mean']:.3f}", "—", "—", "—", "—",
    ])
    L.append(md_table(["Stack8 input", "Median weight", "Mean", "Q25–Q75", "Nonzero", "≥0.05", "≥0.10"], w8rows))
    L.append("")
    L.append(
        f"- **CPM input weight:** median {w8['by_input']['cpm_node_strength']['median']:.4f}, mean "
        f"{w8['by_input']['cpm_node_strength']['mean']:.4f}, nonzero in "
        f"{w8['by_input']['cpm_node_strength']['fraction_nonzero']*100:.1f}% of 200 outer folds; "
        f"at least 0.05 in {w8['by_input']['cpm_node_strength']['fraction_ge_0_05']*100:.1f}% and at least 0.10 "
        f"in {w8['by_input']['cpm_node_strength']['fraction_ge_0_10']*100:.1f}%."
    )
    L.append(
        f"- **CPM node-strength score:** {cd['n_node_strength_features']} features (200 positive, 200 negative, 400 "
        f"positive, 400 negative); edge-selection two-sided p threshold {cd['edge_p_threshold_two_sided']}; "
        f"inner edge selection: {cd['inner_edge_selection']}. Ridge alpha median {cd['ridge_alpha']['median']:.4g} "
        f"(Q25-Q75 {cd['ridge_alpha']['q25']:.4g}-{cd['ridge_alpha']['q75']:.4g})."
    )
    L.append("")
    srows = []
    for k in ["schaefer200_positive", "schaefer200_negative", "schaefer400_positive", "schaefer400_negative"]:
        d = cd["selected_edges_outer"][k]
        srows.append([
            k.replace("_positive", " positive").replace("_negative", " negative"),
            f"{d['median']:.0f}", f"{d['mean']:.1f}",
            f"{d['q25']:.0f}–{d['q75']:.0f}", f"{d['min']:.0f}–{d['max']:.0f}",
        ])
    L.append("**CPM selected edges per outer-training fold** (outer-test score edges):")
    L.append("")
    L.append(md_table(["Network", "Median selected edges", "Mean", "Q25–Q75", "Min–max"], srows))
    L.append("")
    L.append("### 5. Record decision and verdict")
    L.append("")
    L.append(f"- **Record set:** {'YES' if rd['changed'] else 'NO'}. Rule: {rd['rule']}")
    L.append(f"- **Record line:** before {rd['record_before']:.4f}; after {rd['record_after']:.4f}.")
    L.append(
        f"- **Intervals above zero:** gating {rd['gating_interval_above_zero']} (excludes zero: "
        f"{rd['gating_interval_excludes_zero']}); stack8 {rd['stack8_interval_above_zero']} (excludes zero: "
        f"{rd['stack8_interval_excludes_zero']}); qualifying models: {rd['qualifying_models']}; winner: {rd['winner']}."
    )
    L.append(f"- **What was found:** {v['plain_answer']}")
    L.append(f"- **Needs from the owner:** {v['needs_from_owner']}")
    L.append("")
    L.append("### 6. Caveats")
    L.append("")
    for c in data["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append(
        "**Aggregate JSON:** `experiments/results/exp24_gate_results.json` (also served at "
        "`/exp24_gate_results.json`). Aggregate metrics, intervals, weights and protocol metadata only; no subject "
        "rows, subject IDs, raw images or credentials."
    )
    L.append("")
    L.append(END)
    return "\n".join(L)


def main():
    data = json.loads((RES / "exp24_gate_results.json").read_text())
    nb = NB.read_text()
    text = build_section(data)
    pat = re.compile(re.escape(START) + ".*?" + re.escape(END), flags=re.S)
    if pat.search(nb):
        nb = pat.sub(text, nb, count=1)
    else:
        nb = nb.rstrip() + "\n\n" + text + "\n"
    NB.write_text(nb)
    print("updated", NB, "bytes", len(nb), "lines", nb.count("\n"))


if __name__ == "__main__":
    main()
