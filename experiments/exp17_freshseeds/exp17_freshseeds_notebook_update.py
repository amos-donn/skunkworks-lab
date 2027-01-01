"""Append/update the Experiment 17 fresh-seed validation section in notebook/LAB_NOTEBOOK.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP17FS_NOTE_START -->"
END = "<!-- EXP17FS_NOTE_END -->"
BASELINE_KEY = "scale1000_task_score"
STACK6 = "nnls_five_scales_plus_rest"
STACK7 = "nnls_five_scales_plus_full86_plus_rest"
LABELS = {
    BASELINE_KEY: "Task baseline: Schaefer-1000 all-7-task ridge score (same-fold)",
    "scale100_task_score": "Schaefer-100 task ridge score alone",
    "scale200_task_score": "Schaefer-200 task ridge score alone",
    "scale400_task_score": "Schaefer-400 task ridge score alone",
    "scale600_task_score": "Schaefer-600 task ridge score alone",
    "rest_block_score": "Rest-block ridge score alone",
    "full86_contrast_score": "86-contrast full task ridge score alone",
    STACK6: "NNLS stack: five Schaefer scales + rest block (6 inputs)",
    STACK7: "NNLS stack: five scales + 86-contrast score + rest block (7 inputs)",
}
INPUTS_LABELS = {
    "schaefer100_task": "Schaefer-100 task score",
    "schaefer200_task": "Schaefer-200 task score",
    "schaefer400_task": "Schaefer-400 task score",
    "schaefer600_task": "Schaefer-600 task score",
    "schaefer1000_task": "Schaefer-1000 task score",
    "rest_block": "Rest block",
    "full86_contrast": "86-contrast ridge score",
}


def md_row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def md_header(cells):
    return md_row(cells) + "\n| " + " | ".join(["---"] * len(cells)) + " |"


def fmt_interval(ci):
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def build_section(data: dict) -> str:
    models = data["models"]
    paired = data["paired"]
    sb = data["bootstrap"]
    stab = data["weight_stability_vs_exp16_original"]
    rec = data["record_decision"]
    v = data["verdict"]
    side = data["side_by_side_original_vs_fresh"]
    r_base = models[BASELINE_KEY]["summary"]["r"]
    r6 = models[STACK6]["summary"]["r"]
    r7 = models[STACK7]["summary"]["r"]
    p_base = paired["seven_vs_fresh_task_baseline"]
    p_six = paired["seven_vs_fresh_five_scales_plus_rest"]
    p6_base = paired["six_vs_fresh_task_baseline"]
    obase = paired["original_exp16_seven_vs_task_baseline"]
    osix = paired["original_exp16_seven_vs_five_scales_plus_rest"]
    bstrat = sb["stratified_by_split_design"]
    bunstrat = sb["unstratified_all_200_folds_sensitivity"]
    bsplit = sb["stack7_split_design_median_bootstrap_sensitivity"]
    w7 = data["weights_across_outer_folds"][STACK7]
    lines = [START, ""]
    lines.append("## Experiment 17 - Fresh-seed validation of the seven-input multi-atlas stack")
    lines.append("")
    sc = data["seed_disjointness"]
    lines.append(
        "**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. "
        f"**Cohort:** n={data['meta']['n']} all-7-task-complete HCP Young Adult subjects, same rows as Experiments 11–16. "
        f"**Headline CV:** 20 fresh family-batch-grouped 10-fold split designs (base {sc['fresh17_seed_base']}+1000·r; 200 outer folds). "
        "**Question:** Experiment 16 found a seven-input nested NNLS stack (five Schaefer task scales + rest block + 86-contrast ridge score) "
        "at median r = 0.6725 on the original 20 split seeds. Does it hold on 20 fresh family-batch-grouped split seeds that played no part "
        "in Experiments 11–16?"
    )
    lines.append("")
    lines.append("**Protocol.**")
    lines.append("")
    lines.append(
        f"- **Fresh seeds:** base {sc['fresh17_seed_base']} + 1000·r ({sc['fresh17_seeds'][0]}–{sc['fresh17_seeds'][-1]}), 10 folds each. "
        f"Overlap with original exp11–13/15–16 seeds: {sc['overlap_with_original']}; overlap with exp14 fresh seeds: "
        f"{sc['overlap_with_exp14_fresh']}. Same 960 subjects, target and covariates."
    )
    lines.append(
        "- **Base scores:** five Schaefer 7-network task ridge scores (100, 200, 400, 600, 1000 parcels; 700, 1,400, 2,800, 4,200, 6,986 "
        "features) rebuilt from exp11 raw matrices with the same row-z, covariates, outer-training residualisation and inner 4-fold alpha "
        "tuning; rest block from exp8/exp12 Glasser-360 rest FC (64,620 edges); 86-contrast score from the exp13 all-contrast Schaefer-1000 "
        "matrix (85,828 features). Same protocol as exp11–16."
    )
    lines.append(
        "- **Same-fold task baseline:** Schaefer-1000 all-7-task ridge score rebuilt from scratch on the fresh folds (exp11 baseline recipe; "
        "original-seed median r = 0.6444)."
    )
    lines.append(
        "- **Nested NNLS stacks:** for each fresh outer fold, base scores give inner-OOF predictions on outer-training rows and outer-test "
        "predictions from fits on the full outer-training fold. NNLS (non-negative weights, free intercept) is learned on inner-OOF scores "
        "inside the outer-training fold only, then applied to outer-test scores. Six-input stack = five scales + rest; seven-input stack = "
        "five scales + rest + 86-contrast score (six task scores plus rest). Outer test folds never enter scaling, alpha tuning, weights or intercept."
    )
    lines.append(
        "- **Fold bootstrap:** within each of the 20 fresh split designs, resample its 10 outer folds with replacement (10 draws per design; "
        "200 folds per draw), pool predictions and targets, compute pooled OOF Pearson r; 1,000 draws, RNG seed 20270103. Unstratified "
        "200-fold and split-design median bootstraps are sensitivity checks."
    )
    lines.append(
        "- **No motion_rest and aggregate only:** covariates stay age, sex and seven task motions; no motion_rest was used. Results are "
        "aggregate only: split-level metrics, paired deltas, per-fold weights and bootstrap summaries; no subject rows, IDs, raw features "
        "or credentials."
    )
    lines.append("")
    lines.append("### Plain answer and record decision")
    lines.append("")
    lines.append(f"- **Plain answer:** {v['plain_answer']}")
    lines.append(f"- **Record decision:** {rec['record_line']}")
    lines.append(f"- **Outer-fold bootstrap:** {v['bootstrap_plain']}")
    lines.append(f"- **Stack weights:** {v['weights_plain']}")
    lines.append(f"- **Needs from the owner:** {v['owner_needs']}")
    lines.append("")

    lines.append("### 1. Fresh scores and stacks (n=960, 20 fresh split designs)")
    lines.append("")
    lines.append("Every model is rebuilt on all 20 fresh family-batch-grouped split designs. 95% CIs are 2.5–97.5 percentiles across the 20 fresh split designs.")
    lines.append("")
    hdr = ["Model", "Inputs", "r", "95% CI", "R²", "MAE", "Formula high/low", "Empirical high/low"]
    lines.append(md_header(hdr))
    order = [BASELINE_KEY, "scale100_task_score", "scale200_task_score", "scale400_task_score", "scale600_task_score",
             "rest_block_score", "full86_contrast_score", STACK6, STACK7]
    inputs = {
        BASELINE_KEY: "1 score (6,986 features)", "scale100_task_score": "1 score (700 features)",
        "scale200_task_score": "1 score (1,400 features)", "scale400_task_score": "1 score (2,800 features)",
        "scale600_task_score": "1 score (4,200 features)", "rest_block_score": "1 score (64,620 edges)",
        "full86_contrast_score": "1 score (85,828 features)", STACK6: "6 inputs", STACK7: "7 inputs",
    }
    for m in order:
        s = models[m]["summary"]
        lines.append(md_row([
            LABELS[m], inputs[m], f"{s['r']['median']:.4f}", f"[{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}]",
            f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
            f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
        ]))
    lines.append("")

    lines.append("### 2. Required fresh-seed comparisons side by side")
    lines.append("")
    lines.append(
        "All deltas are model minus reference over the same 20 fresh split designs; ΔMAE negative means lower error than the reference. "
        "95% ranges are paired intervals across split designs. Improved counts split designs with higher r than the reference."
    )
    lines.append("")
    hdr_p = ["Comparison", "Reference median r", "Stack median r", "Δr", "95% interval", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr_p))
    for label, p in [
        ("Seven-input stack vs same-fold task baseline", p_base),
        ("Seven-input stack vs five-scale + rest stack", p_six),
        ("Six-input five-scale + rest stack vs task baseline (context)", p6_base),
    ]:
        lines.append(md_row([
            label, f"{p['median_r_a']:.4f}", f"{p['median_r_b']:.4f}", f"{p['median_delta_r_b_minus_a']:+.4f}",
            fmt_interval(p["delta_r_ci95"]), f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
            f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}",
        ]))
    lines.append("")
    lines.append("**Original exp16 seeds and fresh exp17 seeds side by side.**")
    lines.append("")
    hdr_s = ["Comparison", "Seed set", "Reference median r", "Stack median r", "Δr", "95% interval", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr_s))
    for comp_label, o, f in [
        ("Seven-input stack vs same-fold task baseline", obase, p_base),
        ("Seven-input stack vs five-scale + rest stack", osix, p_six),
    ]:
        for set_label, p in [("Original exp16 seeds (20)", o), ("Fresh exp17 seeds (20)", f)]:
            lines.append(md_row([
                comp_label, set_label, f"{p['median_r_a']:.4f}", f"{p['median_r_b']:.4f}",
                f"{p['median_delta_r_b_minus_a']:+.4f}", fmt_interval(p["delta_r_ci95"]),
                f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}", f"{p['median_delta_r2_b_minus_a']:+.4f}",
                f"{p['median_delta_mae_b_minus_a']:+.3f}",
            ]))
    lines.append("")
    lines.append(
        f"Original seed medians: task baseline {side['median_r']['task_baseline']['original_exp16']:.4f}, "
        f"five-scale + rest {side['median_r'][STACK6]['original_exp16']:.4f}, seven-input {side['median_r'][STACK7]['original_exp16']:.4f}. "
        f"Fresh seed medians: task baseline {side['median_r']['task_baseline']['fresh_exp17']:.4f}, "
        f"five-scale + rest {side['median_r'][STACK6]['fresh_exp17']:.4f}, seven-input {side['median_r'][STACK7]['fresh_exp17']:.4f}."
    )
    lines.append("")

    lines.append("### 3. Fresh seven-input stack weights per input and stability")
    lines.append("")
    lines.append(
        "NNLS weights across all 200 fresh outer folds. IQR is 25th–75th percentile across folds. A scale has a consistent nonzero weight "
        "if its weight is > 0 in at least 90% of folds and its median weight is at least 0.01. Exp16 original weights are shown beside the fresh weights."
    )
    lines.append("")
    hdr_w = ["Input", "Fresh median [IQR]", "Fresh nonzero folds", "Fresh weight >= 0.01", "Exp16 median", "Exp16 nonzero folds", "Median change"]
    lines.append(md_header(hdr_w))
    for inp in ["schaefer100_task", "schaefer200_task", "schaefer400_task", "schaefer600_task", "schaefer1000_task", "rest_block", "full86_contrast"]:
        a = w7["by_input"][inp]
        srow = stab[STACK7]["by_input"][inp]
        lines.append(md_row([
            INPUTS_LABELS[inp], f"{a['median']:.4f} [{a['q25']:.4f}, {a['q75']:.4f}]",
            f"{a['n_nonzero']}/{a['n_folds']} ({100*a['fraction_nonzero']:.0f}%)", f"{a['n_weight_ge_0_01']}/{a['n_folds']}",
            f"{srow['original_exp16_median']:.4f}",
            f"{srow['original_exp16_n_nonzero']}/{srow['original_exp16_n_folds']} ({100*srow['original_exp16_fraction_nonzero']:.0f}%)",
            f"{srow['delta_median_fresh_minus_original']:+.4f}",
        ]))
    lines.append("")
    lines.append(
        f"Fresh seven-input intercept median {w7['intercept']['median']:.2f} (IQR {w7['intercept']['q25']:.2f} to {w7['intercept']['q75']:.2f}); "
        f"sum of weights median {w7['sum_weights']['median']:.3f}. Consistent nonzero scales — fresh: "
        f"{', '.join(w7['consistent_nonzero_scales']) or 'none'}; exp16 original: "
        f"{', '.join(stab[STACK7]['original_exp16_consistent_nonzero_scales']) or 'none'}."
    )
    lines.append("")

    lines.append("### 4. Outer-fold bootstrap and caveats")
    lines.append("")
    lines.append(
        f"**Outer-fold bootstrap (headline stability check):** {bstrat['method']} Pooled OOF r on the actual 200 folds = "
        f"{sb['observed_pooled_r_all_folds']:.4f}; bootstrap median = {bstrat['median']:.4f}; 95% interval = "
        f"{bstrat['ci95'][0]:.4f}–{bstrat['ci95'][1]:.4f}. Unstratified sensitivity: 95% interval "
        f"{bunstrat['ci95'][0]:.4f}–{bunstrat['ci95'][1]:.4f}. Split-design median bootstrap sensitivity: "
        f"{bsplit['ci95'][0]:.4f}–{bsplit['ci95'][1]:.4f}."
    )
    lines.append("")
    for c in data["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append(
        "**Aggregate JSON:** `experiments/results/exp17_freshseeds_results.json` (also served at `/exp17_freshseeds_results.json`). "
        "Contains split-level metrics, paired split-design summaries, per-fold NNLS weights, bootstrap summaries and alpha summaries only; "
        "no subject rows, subject IDs, raw data or credentials."
    )
    lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main():
    data = json.loads((RES / "exp17_freshseeds_results.json").read_text())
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
