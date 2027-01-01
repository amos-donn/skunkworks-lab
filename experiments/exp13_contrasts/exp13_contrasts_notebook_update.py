"""Append/update the Experiment 13 section in notebook/LAB_NOTEBOOK.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP13C_NOTE_START -->"
END = "<!-- EXP13C_NOTE_END -->"


def md_row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def md_header(cells):
    return md_row(cells) + "\n" + "| " + " | ".join(["---"] * len(cells)) + " |"


def sig_text(data: dict) -> str:
    pe = data["paired_intervals_excluding_zero"]
    main = pe["main_comparisons"]
    incl = pe.get("main_comparisons_including_zero", [])
    if not main:
        txt = "**Paired intervals:** no main paired 95% split-design interval excludes zero."
    else:
        parts = [f"{x['comparison']} ({x['direction']}, {x['median_delta_r']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}])" for x in main]
        txt = "**Paired intervals excluding zero:** " + "; ".join(parts) + "."
        if incl:
            txt += " Other main paired intervals include zero: " + "; ".join(
                f"{x['comparison']} ({x['median_delta_r']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}])" for x in incl
            ) + "."
    loo = data["loo"]
    txt += (
        f" In the exploratory 86-contrast leave-one-contrast-out table, {loo['n_contrast_intervals_excluding_zero']} of 86 "
        f"per-contrast paired 95% intervals exclude zero ({loo['n_contrast_intervals_negative_excluding_zero']} negative = removal lowered r; "
        f"{loo['n_contrast_intervals_positive_excluding_zero']} positive); these are nominal, unadjusted, and use the same splits."
    )
    return txt


def build_section(data: dict) -> str:
    meta = data["meta"]
    fs = data["feature_set"]
    models = data["models"]
    base = models["baseline_exp11_7"]
    paired = data["paired_vs_baseline"]
    loo = data["loo"]
    lines = [START, ""]
    lines.append("## Experiment 13 - All HCP task contrast (cope) maps at Schaefer-1000")
    lines.append("")
    lines.append(
        "**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. "
        f"**Cohort:** n={meta['n']} all-7-task-complete subjects, same rows as Experiment 11's all-task Schaefer-1000 model. "
        f"**Feature set:** {fs['n_contrasts']} HCP task contrast (cope) maps × {fs['n_parcels']} Schaefer-1000 parcels = {fs['n_features']:,} features. "
        "**Headline CV:** 20 family-batch-grouped 10-fold split designs (seeds 20261231+1000·rep); inner 4-fold subject-unique alpha tuning inside each outer-training fold; same covariates as Experiment 11 (age, sex, 7 task motions). "
        "**Reference:** Experiment 11 all-7-family baseline 0.6444, recomputed here on the same rows and folds."
    )
    lines.append("")
    lines.append(
        f"**Feature set and missingness.** All available level-2 MSMAll cope maps across the seven families are included: "
        f"WM copes 1–30, RELATIONAL 1–6, SOCIAL 1–6, MOTOR 1–26, LANGUAGE 1–6, EMOTION 1–6, GAMBLING 1–6 "
        f"({fs['task_cope_counts']['wm']}, {fs['task_cope_counts']['relational']}, {fs['task_cope_counts']['social']}, {fs['task_cope_counts']['motor']}, {fs['task_cope_counts']['language']}, {fs['task_cope_counts']['emotion']}, {fs['task_cope_counts']['gambling']} maps). "
        f"Exact cope numbers and Contrasts.txt names are in the 86-row table below and in the JSON. "
        f"Row count: {fs['n_rows']}. Missing subjects/contrast maps: {fs['missing']['subjects_with_any_missing_contrast']} subjects with any missing contrast; {fs['missing']['total_missing_subject_contrast_maps']} missing subject-contrast maps total. "
        f"Selected 7 contrasts vs Experiment 11 raw features: max abs diff {fs['validation_vs_exp11']['max_abs_diff_vs_exp11_raw_all7']}; row-z selected 7 max abs diff {fs['validation_vs_exp11']['selected7_rowz_max_abs_diff_vs_exp11_zscore']}. "
        "Each map is averaged into Schaefer-1000 parcels (998 populated parcels) and z-scored across parcels within each subject per contrast (row-z). "
        "Source: HCP level-2 MSMAll cope files tfMRI_<TASK>_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/cope<c>.feat/cope1.dtseries.nii, cortical grayordinates. "
        "Many of the 86 maps are mathematically related (negations, opposite subtraction pairs, marginal/category means), so the set is highly collinear; all were retained because the request was all available cope maps."
    )
    lines.append("")
    lines.append(
        "**Models.** (i) Full all-contrast ridge: one shared alpha across all 85,828 features. "
        "(ii) Family-wise ridge + NNLS stack: one ridge per task family over all contrasts in that family (7 family scores), then non-negative least-squares stack with free intercept, weights learned on inner-OOF family scores inside each outer-training fold. "
        "(iii) Lean form (a): leave-one-contrast-out on the full 86-contrast set — remove each contrast's 998 features, refit exact ridge, keep contrasts whose removal lowered median r (median Δr removed − full < 0), drop contrasts with Δr >= 0, refit ridge on the selected subset. "
        "Outer-test subjects never enter scaling, covariate fits, alpha tuning or stack weights. Results are aggregate only; no subject rows, IDs, raw data or credentials."
    )
    lines.append("")
    lines.append("### Main paired models (n=960)")
    lines.append("")
    lines.append(
        "Deltas are paired against the exp11 7-contrast baseline over the same 20 family-batch-grouped split designs. "
        "ΔR² and ΔMAE are model minus baseline (negative ΔMAE = lower error). 95% ranges are 2.5–97.5 percentiles across the 20 split designs. "
        "Formula high/low = 50 + degrees(arcsin(r))/π; empirical high/low = 100 × balanced high/low agreement at the training-fold target median. "
        "The lean model is post-selection on these same splits."
    )
    lines.append("")
    hdr = ["Model", "Features", "r", "95% CI", "R²", "MAE", "Formula high/low", "Empirical high/low", "Δr", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr))
    labels = {
        "baseline_exp11_7": "Exp11 7-contrast baseline (recomputed)",
        "full_all_contrasts": "Full all-contrast ridge (86 contrasts)",
        "family_nnls_stack": "Family-wise ridge + NNLS stack (7 families)",
        "lean_loo_selected": f"Lean LOO-selected ridge ({models['lean_loo_selected']['meta']['n_contrasts_selected']} contrasts)",
    }
    for key in ["baseline_exp11_7", "full_all_contrasts", "family_nnls_stack", "lean_loo_selected"]:
        m = models[key]
        s = m["summary"]
        r = s["r"]
        if key == "baseline_exp11_7":
            pc = ["—"] * 5
        elif key == "lean_loo_selected":
            p = paired["lean_loo_selected_vs_baseline_exp11_7"]
            pc = [f"{p['median_delta_r_b_minus_a']:+.4f}", f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
                  f"{p['n_reps_b_better_r']}/20", f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}"]
        else:
            p = paired[key + "_vs_baseline_exp11_7"]
            pc = [f"{p['median_delta_r_b_minus_a']:+.4f}", f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
                  f"{p['n_reps_b_better_r']}/20", f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}"]
        lines.append(md_row([
            labels[key], f"{s['n_features']:,}", f"{r['median']:.4f}", f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]",
            f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
            f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
        ] + pc))
    lines.append("")
    lines.append(
        f"**Baseline check:** exp11 reference 0.6444; recomputed 7-contrast baseline r = {base['summary']['r']['median']:.4f} "
        f"[{base['summary']['r']['ci95_low']:.4f}, {base['summary']['r']['ci95_high']:.4f}]."
    )
    lines.append("")
    st = models["family_nnls_stack"]
    lines.append("**Family NNLS stack weights (median over outer folds).** " + "; ".join(
        f"{t} {st['stack_weights_summary'][t]['median']:+.4f} (mean {st['stack_weights_summary'][t]['mean']:+.4f}, nonzero fraction {st['stack_weights_summary'][t]['frac_nonzero']:.3f})"
        for t in st["stack_weights_order"]
    ) + f"; intercept median {st['stack_intercept_summary']['median']:+.3f}. "
      "Base family alpha medians: " + "; ".join(
        f"{t} {st['base_alpha_summary'][t]['median']:g}" for t in st["stack_weights_order"]
      ) + ".")
    lines.append("")
    lines.append("### Leave-one-contrast-out (LOO) on the full 86-contrast set")
    lines.append("")
    lines.append(
        "Rule: remove one contrast (998 features), refit exact ridge on the remaining 85 contrasts with identical folds/covariates/preprocessing/inner alpha tuning. "
        "Δr = removed minus full; negative means the contrast carries signal (removal lowers r); positive means removal helps, i.e. the contrast adds nothing. "
        "Verdict uses the pre-registered point rule (median Δr < 0 carries signal); paired 95% intervals over the 20 split designs are reported as a nominal, unadjusted sensitivity check. "
        "LOO selection and the lean refit use the same splits, so the lean estimate is post-selection."
    )
    lines.append("")
    carry = loo["carrying_signal"]
    dropped = loo["dropped_adds_nothing"]
    lines.append(
        f"**Contrasts carrying signal by name ({len(carry)} of 86; task cope number name):** "
        + "; ".join(f"{c['label']}" for c in sorted(carry, key=lambda x: (x["task"], x["cope"]))) + "."
    )
    lines.append("")
    lines.append(
        f"**Contrasts that add nothing by the point rule ({len(dropped)} of 86; dropped from the lean set):** "
        + "; ".join(f"{c['label']}" for c in sorted(dropped, key=lambda x: (x["task"], x["cope"]))) + "."
    )
    lines.append("")
    hdr_l = ["Contrast (task cope number name)", "r without", "Δr removed − full", "Δr 95% range", "Removed better", "ΔR²", "ΔMAE", "Verdict"]
    lines.append(md_header(hdr_l))
    for r in loo["table_sorted_by_delta_removed_minus_full"]:
        verdict = "Carries signal" if r["carries_signal_by_point_rule"] else "Adds nothing"
        if r["interval_excludes_zero"]:
            verdict += " (CI excl. 0)"
        ci = r["delta_r_ci95"]
        lines.append(md_row([
            f"{r['task']} cope{r['cope']} {r['name']}", f"{r['median_r_without']:.4f}",
            f"{r['delta_r_removed_minus_full']:+.4f}", f"[{ci[0]:+.4f}, {ci[1]:+.4f}]",
            f"{r['n_reps_removed_better_r']}/20", f"{r['delta_r2_removed_minus_full']:+.4f}",
            f"{r['delta_mae_removed_minus_full']:+.3f}", verdict,
        ]))
    lines.append("")
    lines.append("### Paired interval statement")
    lines.append("")
    lines.append("- " + sig_text(data))
    lines.append("")
    lines.append("### Caveats and what remains unconfirmed")
    lines.append("")
    for c in data["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append(
        "**Aggregate JSON:** `experiments/results/exp13_contrasts_results.json` (also served at `/exp13_contrasts_results.json`; intermediate aggregate files `exp13_contrasts_core.json`, `exp13_contrasts_loo.json`, `exp13_contrasts_lean.json`). "
        "Contains split-level metrics, paired split-design summaries, alpha/weight summaries and contrast metadata only; no subject rows, subject IDs, raw data or credentials."
    )
    lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main():
    data = json.loads((RES / "exp13_contrasts_results.json").read_text())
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
