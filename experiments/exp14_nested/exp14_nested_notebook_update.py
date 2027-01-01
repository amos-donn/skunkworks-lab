"""Append/update the Experiment 14 nested-validation section in notebook/LAB_NOTEBOOK.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP14N_NOTE_START -->"
END = "<!-- EXP14N_NOTE_END -->"


def md_row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def md_header(cells):
    return md_row(cells) + "\n" + "| " + " | ".join(["---"] * len(cells)) + " |"


def pct(x):
    return f"{100.0 * x:.1f}%"


def paired_cells(p):
    if not p:
        return ["—"] * 5
    ci = p["delta_r_ci95"]
    return [f"{p['median_delta_r_b_minus_a']:+.4f}", f"[{ci[0]:+.4f}, {ci[1]:+.4f}]",
            f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
            f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}"]


def feat_label(key, m):
    if key == "nested_lean":
        meta = m["meta"]
        return f"median {meta['n_features_median']:,} (range {meta['n_features_per_fold']['min']:,}–{meta['n_features_per_fold']['max']:,})"
    if key == "nnls_nested_lean_plus_rest":
        meta = m["meta"]
        return f"2 scores (nested lean median {meta['n_features_nested_lean_median']:,} features + rest {meta['n_features_rest_edges']:,} edges)"
    return f"{m['summary']['n_features']:,}"


def build_section(data: dict) -> str:
    meta = data["meta"]
    proto = data["protocol"]
    side = data["side_by_side"]
    orig = data["original"]
    fresh = data["fresh"]
    sel = data["selection_frequencies"]
    inst = sel["instability_summary"]
    stack = data["stack"]
    show_stack = bool(stack["condition_met_original_nested_above_baseline"])
    lines = [START, ""]
    lines.append("## Experiment 14 - Nested validation of the lean contrast set at Schaefer-1000")
    lines.append("")
    lines.append(
        "**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. "
        f"**Cohort:** n={meta['n']} all-7-task-complete HCP Young Adult subjects, same rows as Experiments 11–13. "
        f"**Feature set:** {proto['n_contrasts']} task contrast maps × {proto['n_parcels']} Schaefer-1000 parcels = {proto['n_features_full']:,} features; "
        f"baseline = exp11 7 contrasts ({proto['n_features_baseline']:,} features); rest block = Glasser-360 {proto['rest_edges']:,} edges. "
        f"**Headline CV:** 20 original family-batch-grouped split designs (seeds {meta['split_seeds_original_base']}+1000·r) and "
        f"20 fresh split designs (seeds {meta['split_seeds_fresh_base']}+1000·r), 10 folds each. "
        "**Question:** does the exp13 lean estimate r = 0.6790 survive nested selection inside each outer-training fold only, and does it repeat on fresh seeds?"
    )
    lines.append("")
    lines.append("**Protocol.**")
    lines.append("")
    lines.append(
        "- **Nested selection (outer-test fold never seen):** inside each outer-training fold only, use inner 4-fold subject-unique CV. "
        "Fit the full 86-contrast ridge (own inner-selected alpha) and each leave-one-contrast-out model (remove its 998 features, own inner-selected alpha); "
        "compare inner-OOF r on the outer-training rows. Keep a contrast if removing it lowers inner-OOF r (Δr removed − full < 0). "
        "Then fit the lean ridge on the selected contrasts with the same inner folds and outer-fold preprocessing, and score the held-out outer fold. "
        "Selection, scaling, covariate fitting and alpha tuning never see the outer test fold."
    )
    lines.append(
        "- **Baseline:** exp11 seven selected contrasts recomputed on the same rows and folds. "
        f"Original baseline check vs exp13: max |Δr| = {data['validation_vs_exp13']['max_abs_r_diff_original_baseline_vs_exp13']:.6f}; "
        f"median r = {orig['models']['baseline_exp11_7']['summary']['r']['median']:.4f} (reference 0.6444)."
    )
    lines.append(
        f"- **Fresh splits:** seeds {meta['split_seeds_fresh_base']}+1000·r (r=0–19), disjoint from exp11–13 seeds {meta['split_seeds_original_base']}+1000·r. "
        "Same 960 subjects, rows, target and covariates; fresh splits test split-design variability, not new subjects or external replication."
    )
    lines.append(
        "- **Conditional stack:** if nested lean holds above baseline, NNLS stack of nested-lean task ridge OOF score and a rest-only ridge score on the "
        "exp8/exp12 Glasser-360 rest block (64,620 edges, row-z per subject), free intercept; weights/intercept learned on inner-OOF scores inside each "
        "outer-training fold only. Same covariates (age, sex, 7 task motions); no motion_rest; covariate question not rerun. "
        "All deltas are paired over the 20 split designs within each split set; aggregate only (no subject rows, IDs, raw features or credentials)."
    )
    lines.append("")

    # Verdict.
    v = data.get("verdict")
    if v:
        lines.append("### Honest answer and record-line number")
        lines.append("")
        for key, label in [("headline", "Plain answer"), ("where_the_honest_number_lands", "Where the honest number lands"),
                           ("selection_optimism", "Was 0.6790 selection optimism?"), ("record_line", "Number for the record line"),
                           ("owner_needs", "Needs from the owner")]:
            if v.get(key):
                lines.append(f"- **{label}:** {v[key]}")
        lines.append("")

    # Main table.
    lines.append("### 1. Nested lean vs same-fold baseline, original and fresh splits side by side")
    lines.append("")
    lines.append(
        "ΔR² and ΔMAE are nested lean minus baseline (negative ΔMAE = lower error); 95% ranges are 2.5–97.5 percentiles across 20 split designs. "
        "Nested-lean feature count varies by fold because selection is redone inside every outer-training fold."
    )
    lines.append("")
    hdr = ["Split set", "Model", "Features", "r", "95% CI", "R²", "MAE", "Formula high/low", "Empirical high/low",
           "Δr vs baseline", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr))
    for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
        d = data[split]
        for key, label in [("baseline_exp11_7", "Exp11 7-contrast baseline"),
                           ("nested_lean", "Nested lean ridge (selection inside outer-training fold only)")]:
            m = d["models"][key]
            s = m["summary"]
            r = s["r"]
            pc = ["—"] * 5 if key == "baseline_exp11_7" else paired_cells(d["paired"]["nested_lean_vs_baseline_exp11_7"])
            lines.append(md_row([
                sname, label, feat_label(key, m), f"{r['median']:.4f}", f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]",
                f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
                f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
            ] + pc))
    lines.append("")
    hdr_p = ["Split set", "n paired", "Baseline median r", "Nested-lean median r", "Δr", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr_p))
    for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
        p = side["paired_nested_lean_vs_baseline"][split]
        lines.append(md_row([
            sname, p["n_paired_reps"], f"{p['median_r_a']:.4f}", f"{p['median_r_b']:.4f}",
            f"{p['median_delta_r_b_minus_a']:+.4f}", f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
            f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
            f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}",
        ]))
    lines.append("")

    # Stack table.
    if show_stack:
        lines.append("### 2. NNLS stack of nested-lean task score with the rest block")
        lines.append("")
        lines.append(
            "NNLS stack of nested-lean task ridge OOF score and rest-only ridge score (exp8/exp12 Glasser-360 rest block, 64,620 edges, row-z per subject), "
            "free intercept; weights/intercept learned on inner-OOF scores inside each outer-training fold. Deltas are stack minus nested lean alone. "
            "Same covariates (age, sex, 7 task motions); no motion_rest."
        )
        lines.append("")
        hdr_s = ["Split set", "Model", "Features", "r", "95% CI", "R²", "MAE", "Formula high/low", "Empirical high/low",
                 "Δr vs nested lean", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
        lines.append(md_header(hdr_s))
        for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
            d = data[split]
            for key, label in [("nested_lean", "Nested lean ridge alone"),
                               ("nnls_nested_lean_plus_rest", "NNLS stack: nested lean + rest block")]:
                m = d["models"][key]
                s = m["summary"]
                r = s["r"]
                pc = ["—"] * 5 if key == "nested_lean" else paired_cells(d["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"])
                lines.append(md_row([
                    sname, label, feat_label(key, m), f"{r['median']:.4f}", f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]",
                    f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
                    f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
                ] + pc))
        lines.append("")
        lines.append("**Stack weights (median over outer folds).**")
        lines.append("")
        hdr_w = ["Split set", "Task score weight median", "Task mean", "Task nonzero fraction",
                 "Rest weight median", "Rest mean", "Rest nonzero fraction", "Intercept median"]
        lines.append(md_header(hdr_w))
        for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
            w = data[split]["models"]["nnls_nested_lean_plus_rest"]["stack_weights_summary"]
            t = w["nested_lean_task_score"]
            rb = w["rest_block_ridge_score"]
            lines.append(md_row([
                sname, f"{t['median']:+.4f}", f"{t['mean']:+.4f}", f"{t['frac_nonzero']:.3f}",
                f"{rb['median']:+.4f}", f"{rb['mean']:+.4f}", f"{rb['frac_nonzero']:.3f}",
                f"{w['intercept']['median']:+.3f}",
            ]))
        lines.append("")
    else:
        lines.append("### 2. NNLS stack not reported")
        lines.append("")
        lines.append("The nested-lean estimate did not hold above the same-fold baseline on the original split designs (condition not met), so the conditional stack is not presented as a result.")
        lines.append("")

    # Selection frequency.
    lines.append("### 3. How often each of the 31 exp13 carrier contrasts is picked by nested selection")
    lines.append("")
    lines.append(
        f"Counts are outer folds where a contrast survives the carrier rule inside that fold's training data: 200 original folds, 200 fresh folds, 400 combined. "
        f"Median contrasts selected per fold: original {orig['models']['nested_lean']['meta']['n_selected_contrasts']['median']:.0f} "
        f"(range {orig['models']['nested_lean']['meta']['n_selected_contrasts']['min']}–{orig['models']['nested_lean']['meta']['n_selected_contrasts']['max']}), "
        f"fresh {fresh['models']['nested_lean']['meta']['n_selected_contrasts']['median']:.0f} "
        f"(range {fresh['models']['nested_lean']['meta']['n_selected_contrasts']['min']}–{fresh['models']['nested_lean']['meta']['n_selected_contrasts']['max']}). "
        "Rows sorted by combined pick rate; all 86 contrasts are in the JSON."
    )
    lines.append("")
    hdr_c = ["Contrast (task cope number name)", "Original picked", "Original pick rate", "Fresh picked", "Fresh pick rate",
             "Combined picked", "Combined pick rate"]
    lines.append(md_header(hdr_c))
    for r in sel["exp13_carriers_table"]:
        lines.append(md_row([
            f"{r['task']} cope{r['cope']} {r['name']}",
            f"{r['picked_original']}/{r['picked_original_folds']}", pct(r["picked_original_fraction"]),
            f"{r['picked_fresh']}/{r['picked_fresh_folds']}", pct(r["picked_fresh_fraction"]),
            f"{r['picked_combined']}/{r['picked_combined_folds']}", pct(r["picked_combined_fraction"]),
        ]))
    lines.append("")
    lines.append(
        f"**Instability summary.** {inst['carriers_picked_zero_combined']}/31 exp13 carriers are never picked in any of the 400 folds; "
        f"{inst['carriers_picked_lt_25pct_combined']}/31 are picked in fewer than 25% of folds; "
        f"{inst['carriers_picked_ge_75pct_combined']}/31 in at least 75%; {inst['carriers_picked_ge_90pct_combined']}/31 in at least 90%. "
        f"Median pick rate over the 31 carriers = {pct(inst['carrier_pick_fraction_combined']['median'])} "
        f"(min {pct(inst['carrier_pick_fraction_combined']['min'])}, max {pct(inst['carrier_pick_fraction_combined']['max'])}, "
        f"q25 {pct(inst['carrier_pick_fraction_combined']['q25'])}, q75 {pct(inst['carrier_pick_fraction_combined']['q75'])}). "
        f"{inst['non_carriers_picked_more_than_some_carriers']} of the 55 non-carrier contrasts are picked more often than the least-picked exp13 carrier."
    )
    lines.append("")
    lines.append("**Top 10 most-picked contrasts across 400 nested folds.**")
    lines.append("")
    hdr_t = ["Contrast", "Was an exp13 carrier?", "Original rate", "Fresh rate", "Combined rate"]
    lines.append(md_header(hdr_t))
    for r in inst["top_10_most_picked"]:
        lines.append(md_row([
            r["label"], "yes" if r["was_exp13_carrier"] else "no",
            pct(r["picked_original_fraction"]), pct(r["picked_fresh_fraction"]), pct(r["picked_combined_fraction"]),
        ]))
    lines.append("")
    lines.append("**Least-picked 10 of the 31 exp13 carriers.**")
    lines.append("")
    hdr_u = ["Contrast", "Original rate", "Fresh rate", "Combined rate"]
    lines.append(md_header(hdr_u))
    for r in inst["top_10_least_picked_exp13_carriers"]:
        lines.append(md_row([
            r["label"], pct(r["picked_original_fraction"]), pct(r["picked_fresh_fraction"]),
            pct(r["picked_combined_fraction"]),
        ]))
    lines.append("")

    # Diagnostics.
    lines.append("### 4. Alpha and stack diagnostics")
    lines.append("")
    lines.append("Alpha grid 0.01–100,000, tuned by inner 4-fold subject-unique CV inside each outer-training fold.")
    lines.append("")
    hdr_a = ["Split set", "Baseline alpha median (most common)", "Nested-lean alpha median (most common)",
             "Rest alpha median (most common)"]
    lines.append(md_header(hdr_a))
    for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
        d = data[split]
        ab = d["models"]["baseline_exp11_7"]["alpha_summary"]
        al = d["models"]["nested_lean"]["alpha_summary"]
        ar = d["models"]["nnls_nested_lean_plus_rest"]["rest_alpha_summary"]
        lines.append(md_row([
            sname,
            f"{ab['median']:g} ({ab['most_common']:g}, {100*ab['most_common_fraction']:.0f}% of folds)",
            f"{al['median']:g} ({al['most_common']:g}, {100*al['most_common_fraction']:.0f}% of folds)",
            f"{ar['median']:g} ({ar['most_common']:g}, {100*ar['most_common_fraction']:.0f}% of folds)",
        ]))
    lines.append("")

    lines.append("### 5. Caveats and what remains unconfirmed")
    lines.append("")
    for c in data["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append(
        "**Aggregate JSON:** `experiments/results/exp14_nested_results.json` (also served at `/exp14_nested_results.json`). "
        "Contains split-level metrics, paired split-design summaries, selection counts for all 86 contrasts, alpha summaries and stack weights only; "
        "no subject rows, subject IDs, raw data or credentials."
    )
    lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main():
    data = json.loads((RES / "exp14_nested_results.json").read_text())
    nb = NB.read_text() if NB.exists() else ""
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
