"""Append/update the Experiment 16 multi-atlas scale-stacking section in notebook/LAB_NOTEBOOK.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP16MA_NOTE_START -->"
END = "<!-- EXP16MA_NOTE_END -->"

LABELS = {
    "exp14_stack_reference": "Exp14 NNLS stack: nested-lean task + rest block (target to beat)",
    "exp14_nested_lean_reference": "Exp14 nested-lean task score alone (comparison)",
    "scale100_task_score": "Schaefer-100 task ridge score alone",
    "scale200_task_score": "Schaefer-200 task ridge score alone",
    "scale400_task_score": "Schaefer-400 task ridge score alone",
    "scale600_task_score": "Schaefer-600 task ridge score alone",
    "scale1000_task_score": "Schaefer-1000 task ridge score alone",
    "rest_block_score": "Rest-block ridge score alone",
    "full86_contrast_score": "86-contrast full task ridge score alone",
    "nnls_five_scales_plus_rest": "NNLS stack: five Schaefer scales + rest block (6 inputs)",
    "nnls_five_scales_plus_full86_plus_rest": "NNLS stack: five scales + 86-contrast score + rest block (7 inputs)",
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
INPUT_SHORT = {
    "scale100_task_score": "1 score (700 features)",
    "scale200_task_score": "1 score (1,400 features)",
    "scale400_task_score": "1 score (2,800 features)",
    "scale600_task_score": "1 score (4,200 features)",
    "scale1000_task_score": "1 score (6,986 features)",
    "rest_block_score": "1 score (64,620 edges)",
    "full86_contrast_score": "1 score (85,828 features)",
}


def md_row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def md_header(cells):
    return md_row(cells) + "\n" + "| " + " | ".join(["---"] * len(cells)) + " |"


def fmt_ci(r):
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_interval(ci):
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def build_section(data: dict) -> str:
    proto = data["protocol"]
    models = data["models"]
    p_stack = data["paired_vs_exp14_stack"]
    p_lean = data["paired_vs_exp14_nested_lean"]
    weights = data["weights_across_outer_folds"]
    val = data["validation"]
    beat = data["beat_summary"]
    v = data["verdict"]
    w6 = weights["nnls_five_scales_plus_rest"]
    w7 = weights["nnls_five_scales_plus_full86_plus_rest"]
    lines = [START, ""]
    lines.append("## Experiment 16 - Stacking the five Schaefer atlas scales plus the rest block")
    lines.append("")
    lines.append(
        "**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. "
        f"**Cohort:** n={data['meta']['n']} all-7-task-complete HCP Young Adult subjects, same rows as Experiments 11–15. "
        f"**Headline CV:** 20 original family-batch-grouped 10-fold split designs (seeds {data['meta']['split_seeds_base']}+1000·r; 200 outer folds). "
        "**Question:** rebuild the five Schaefer task scales from exp11 (100, 200, 400, 600 and 1000 parcels) on the same 960 rows with the "
        "same covariates, learn an NNLS stack of the five scale scores plus the rest block on inner folds only (nested), pair it against "
        "the exp14 task + rest stack (0.6526) and nested lean (0.6487), then repeat with the 86-contrast ridge score added."
    )
    lines.append("")
    lines.append("**Protocol.**")
    lines.append("")
    lines.append(
        "- **Rows, target and folds:** same 960 all-7-task-complete HCP Young Adult subjects, target and covariates as Experiments 11–15. "
        "20 original exp13/exp14 family-batch-grouped split designs (10 folds each; 200 outer folds). Fresh split seeds were not rerun."
    )
    lines.append(
        "- **Rebuilt per-scale task scores:** for each Schaefer 7-network atlas (100, 200, 400, 600, 1000; 998 populated parcels at 1000), "
        "7 task blocks are row-z-scored within each subject and concatenated (700, 1,400, 2,800, 4,200 and 6,986 features). Inside each "
        "outer fold, age, sex and seven task motions are residualised from features and target on outer-training rows only, columns are "
        "standardised, and ridge alpha is chosen by inner 4-fold subject-unique CV on the exp11 grid 0.01–100,000. Same protocol and seeds as exp11."
    )
    lines.append(
        f"- **Rest block and 86-contrast score:** rest is the exp8/exp12 Glasser-360 rest FC block ({proto['rest_edges']:,} edges, row-z per "
        "subject), same folds, covariates and inner alpha tuning as exp14. The 86-contrast score is the exp13 all-contrast matrix "
        f"({proto['n_features_full_contrast_matrix']:,} features), same folds, covariates and inner alpha tuning as exp13–15."
    )
    lines.append(
        "- **Nested NNLS stack:** for each outer fold, every base score gives inner-OOF predictions on outer-training rows and outer-test "
        "predictions from fits on the full outer-training fold. NNLS with non-negative weights and a free intercept is learned on the inner-OOF "
        "scores and target of outer-training rows only, then applied to outer-test scores. Stack 1 (6 inputs): five scale scores + rest block. "
        "Stack 2 (7 inputs): five scale scores + rest block + 86-contrast score (six task scores plus rest). The outer-test fold never enters "
        "scaling, alpha tuning, stack weights or the intercept."
    )
    lines.append(
        "- **No motion_rest and aggregate only:** covariates stay age, sex and seven task motions; no motion_rest was used. Results are aggregate "
        "only: split-level metrics, paired deltas and per-fold weights; no subject rows, subject IDs, raw features or credentials."
    )
    lines.append("")
    lines.append("### Plain answer, weights and whether another pass is worth it")
    lines.append("")
    lines.append(f"- **Plain answer:** {v['plain_answer']}")
    lines.append(f"- **Stack weights and consistent nonzero scales:** {v['weights_plain']}")
    lines.append(
        f"- **Does anything beat 0.6526 with an interval excluding zero?** Five scales + rest: "
        f"{'yes' if beat['five_scales_plus_rest_beats_0_6526_interval_excludes_zero'] else 'no'}. "
        f"Five scales + 86-contrast score + rest: "
        f"{'yes' if beat['five_scales_plus_full86_plus_rest_beats_0_6526_interval_excludes_zero'] else 'no'}. "
        f"Does the 86-contrast score add on top of the five scales + rest? "
        f"{'yes' if beat['full86_adds_on_top_of_five_scales_plus_rest'] else 'no'}."
    )
    lines.append(f"- **Is another pass worth it?** {v['worth_another_pass']}")
    lines.append(f"- **Needs from the owner:** {v['owner_needs']}")
    lines.append("")

    lines.append("### 1. Rebuilt scores and stacks (n=960, original 20 split designs)")
    lines.append("")
    lines.append(
        "Per-scale scores are rebuilt on the same 960 rows and folds as exp11; rest matches exp14 and the 86-contrast score matches exp15 "
        "exactly (validation below). 95% CIs are 2.5–97.5 percentiles across the 20 split designs."
    )
    lines.append("")
    hdr = ["Model", "Inputs", "r", "95% CI", "R²", "MAE", "Formula high/low", "Empirical high/low"]
    lines.append(md_header(hdr))
    order = ["exp14_stack_reference", "exp14_nested_lean_reference", "scale100_task_score", "scale200_task_score",
             "scale400_task_score", "scale600_task_score", "scale1000_task_score", "rest_block_score",
             "full86_contrast_score", "nnls_five_scales_plus_rest", "nnls_five_scales_plus_full86_plus_rest"]
    for m in order:
        s = models[m]["summary"]
        inp = INPUT_SHORT.get(m, f"{s['n_features']} inputs")
        lines.append(md_row([
            LABELS[m], inp, f"{s['r']['median']:.4f}", f"[{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}]",
            f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
            f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
        ]))
    lines.append("")

    lines.append("**Paired comparisons against the two exp14 references.**")
    lines.append("")
    lines.append(
        "All deltas are model minus reference over the same 20 split designs; ΔMAE negative means lower error than the reference. "
        "95% ranges are 2.5–97.5 percentiles across split designs. Improved counts split designs with higher r than the reference."
    )
    lines.append("")
    hdr_p = ["Model", "vs 0.6526 stack Δr", "95% interval", "Improved", "ΔR²", "ΔMAE",
             "vs 0.6487 lean Δr", "95% interval", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr_p))
    order_p = ["scale100_task_score", "scale200_task_score", "scale400_task_score", "scale600_task_score",
               "scale1000_task_score", "rest_block_score", "full86_contrast_score",
               "nnls_five_scales_plus_rest", "nnls_five_scales_plus_full86_plus_rest"]
    for m in order_p:
        p = p_stack[m]
        pl = p_lean[m]
        lines.append(md_row([
            LABELS[m], f"{p['median_delta_r_b_minus_a']:+.4f}", fmt_interval(p["delta_r_ci95"]),
            f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}", f"{p['median_delta_r2_b_minus_a']:+.4f}",
            f"{p['median_delta_mae_b_minus_a']:+.3f}", f"{pl['median_delta_r_b_minus_a']:+.4f}",
            fmt_interval(pl["delta_r_ci95"]), f"{pl['n_reps_b_better_r']}/{pl['n_paired_reps']}",
            f"{pl['median_delta_r2_b_minus_a']:+.4f}", f"{pl['median_delta_mae_b_minus_a']:+.3f}",
        ]))
    lines.append("")

    lines.append("### 2. Median stack weights per scale across outer folds")
    lines.append("")
    lines.append(
        "NNLS weights (non-negative) across all 200 outer folds. IQR is the 25th–75th percentile across folds. Weights are on the score "
        "scale; predictions are weight × score plus intercept. A scale has a consistent nonzero weight if its weight is > 0 in at least 90% "
        "of folds and its median weight is at least 0.01."
    )
    lines.append("")
    hdr_w = ["Input", "Stack 1 median [IQR]", "Stack 1 nonzero folds", "Stack 1 weight >= 0.01",
             "Stack 2 median [IQR]", "Stack 2 nonzero folds", "Stack 2 weight >= 0.01"]
    lines.append(md_header(hdr_w))
    for inp in ["schaefer100_task", "schaefer200_task", "schaefer400_task", "schaefer600_task", "schaefer1000_task", "rest_block", "full86_contrast"]:
        a = w6["by_input"].get(inp)
        b = w7["by_input"].get(inp)
        def cell(w):
            if w is None:
                return ["—", "—", "—"]
            return [
                f"{w['median']:.4f} [{w['q25']:.4f}, {w['q75']:.4f}]",
                f"{w['n_nonzero']}/{w['n_folds']} ({100*w['fraction_nonzero']:.0f}%)",
                f"{w['n_weight_ge_0_01']}/{w['n_folds']}",
            ]
        lines.append(md_row([INPUTS_LABELS[inp]] + cell(a) + cell(b)))
    lines.append("")
    lines.append(
        f"Stack 1 intercept median {w6['intercept']['median']:.2f} (IQR {w6['intercept']['q25']:.2f} to {w6['intercept']['q75']:.2f}); "
        f"sum of weights median {w6['sum_weights']['median']:.3f}. Stack 2 intercept median {w7['intercept']['median']:.2f} "
        f"(IQR {w7['intercept']['q25']:.2f} to {w7['intercept']['q75']:.2f}); sum of weights median {w7['sum_weights']['median']:.3f}. "
        f"Consistent nonzero scales: Stack 1 — {', '.join(w6['consistent_nonzero_scales']) or 'none'}; "
        f"Stack 2 — {', '.join(w7['consistent_nonzero_scales']) or 'none'}."
    )
    lines.append("")
    lines.append(
        "Median inner-selected ridge alphas across 200 outer folds: Schaefer-100/200/400 1,000; Schaefer-600 1,000 (range 1,000–10,000); "
        "Schaefer-1000 1,000 (range 1,000–10,000); rest 100,000; 86-contrast score 10,000 (range 100–10,000)."
    )
    lines.append("")

    lines.append("### 3. Rebuild validation against exp11, exp14 and exp15")
    lines.append("")
    ex = val["scale_scores_vs_exp11"]
    max_r = max(v["max_abs_r_diff_vs_exp11"] for v in ex.values())
    max_r2 = max(v["max_abs_r2_diff_vs_exp11"] for v in ex.values())
    max_mae = max(v["max_abs_mae_diff_vs_exp11"] for v in ex.values())
    max_alpha = max(v["max_abs_alpha_diff_vs_exp11"] for v in ex.values())
    f86 = val["full86_score_vs_exp15"]
    lines.append(
        f"- **Shared design check:** Schaefer-1000 rebuilt design versus exp13 selected-7 matrix max |Δ| = "
        f"{val['design_check_schaefer1000_vs_exp13_selected7_max_abs']:.8f}."
    )
    lines.append(
        f"- **Per-scale rebuilds versus exp11:** across all five scales and 20 split designs, max |Δr| = {max_r:.6f}, "
        f"max |ΔR²| = {max_r2:.6f}, max |ΔMAE| = {max_mae:.6f}, max |Δalpha| = {max_alpha:.6f}. Rebuilt medians: "
        + ", ".join(f"Schaefer-{r} {ex['schaefer'+str(r)]['rebuilt_median_r']:.4f}" for r in [100, 200, 400, 600, 1000]) + "."
    )
    lines.append(
        f"- **86-contrast score versus exp15 reference:** max |Δr| = {f86['max_abs_r_diff']:.6f}, "
        f"max |ΔR²| = {f86['max_abs_r2_diff']:.6f}, max |ΔMAE| = {f86['max_abs_mae_diff']:.6f}, "
        f"max |Δalpha| = {f86['max_abs_alpha_diff']:.6f}."
    )
    lines.append(
        f"- **Rest block alpha:** max |Δalpha| versus exp14 = {val['rest_alpha_max_abs_diff_vs_exp14']:.6f}; versus exp15 = "
        f"{val['rest_alpha_max_abs_diff_vs_exp15']:.6f}. Reference medians from exp14 parts: stack "
        f"{val['exp14_reference_replicates']['exp14_stack_median_r']:.4f}, nested lean "
        f"{val['exp14_reference_replicates']['exp14_nested_lean_median_r']:.4f}."
    )
    lines.append("")

    lines.append("### 4. Caveats and what remains unconfirmed")
    lines.append("")
    for c in data["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append(
        "**Aggregate JSON:** `experiments/results/exp16_multiatlas_results.json` (also served at `/exp16_multiatlas_results.json`). "
        "Contains split-level metrics, paired split-design summaries, per-fold NNLS weights and alpha summaries only; "
        "no subject rows, subject IDs, raw data or credentials."
    )
    lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main():
    data = json.loads((RES / "exp16_multiatlas_results.json").read_text())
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
