"""Append the Experiment 21 structural/diffusion block section to the notebook."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP21BL_NOTE_START -->"
END = "<!-- EXP21BL_NOTE_END -->"


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def r_ci(summary):
    r = summary["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fdelta(x, plus=True):
    if abs(x) < 5e-5:
        return "0.0000"
    return f"{x:+.4f}" if plus else f"{x:.4f}"


def fmt_pair(pair):
    ci = pair["delta_r_ci95"]
    return f"{fdelta(pair['median_delta_r_b_minus_a'])} [{fdelta(ci[0])}, {fdelta(ci[1])}]"


def build_section(data: dict) -> str:
    meta = data["meta"]
    sv = data["structural_rebuild"]
    occ = sv["old_exp8_comparison"]
    rep = data["record_baseline_reproduction"]
    rd = data["record_decision"]
    v = data["verdict"]
    bcorr = data["block_task_correlations"]["by_block"]
    diff_sens = data["diffusion_missing_sensitivity_n954"]
    L = []
    L.append(START)
    L.append("## Experiment 21 - Fixed structural blocks and diffusion block score on top of 0.6802")
    L.append("")
    L.append(
        f"**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adult, n = {meta['n']}, same 960 rows, "
        f"target CogTotalComp_AgeAdj and covariates as exp11-20. **Fresh seeds:** same 20 exp17 family-batch-grouped "
        f"10-fold seeds (20270103 + 1000·r). **Aggregate-only JSON:** `experiments/results/exp21_blocks_results.json`. "
        f"**Record line:** {'UPDATED' if rd['record_set'] else 'UNCHANGED at 0.6802'}."
    )
    L.append("")
    L.append("### Plain answer")
    L.append("")
    L.append(f"- **What was found:** {v['plain_answer']}")
    L.append(f"- **Structural finding:** {v['structural_finding']}")
    L.append(f"- **Diffusion finding:** {v['diffusion_finding']}")
    L.append(f"- **Block-task correlations:** {v['block_task_correlations_statement']}")
    L.append(f"- **Record line:** {rd['record_line_after']}")
    L.append(f"- **Needs from the owner:** {v['owner_needs']}")
    L.append("")
    L.append("### 1. Structural rebuild with the fixed parcel mapping")
    L.append("")
    L.append(
        f"Re-extracted all four Glasser-360 structural blocks from HCP S3 for all {sv['n']} record subjects with "
        f"the corrected exp7 `parcel_matrix()`: cortical thickness parcel means (360), surface area parcel sums "
        f"from midthickness meshes (360), T1w/T2w myelin parcel means (360), and 17 aseg subcortical volumes. "
        f"Shapes: thickness {sv['shape_thickness']}, area {sv['shape_area']}, myelin {sv['shape_myelin']}, "
        f"subcortical {sv['shape_subcortical']}. All finite = {str(sv['all_finite']).lower()}; all area positive = "
        f"{str(sv['all_area_positive']).lower()}; median total cortical area = {sv['area_total_median_mm2']:.1f} mm²."
    )
    L.append("")
    L.append(
        f"Old exp8 vs fixed rebuild: thickness profile r = "
        f"{occ['thickness_profile_pearson_sampled_mean_old_buggy_vs_fixed']:.4f} and myelin profile r = "
        f"{occ['myelin_profile_pearson_sampled_mean_old_buggy_vs_fixed']:.4f} (old thickness/myelin used the broken "
        f"parcel pairing); area profile r = {occ['area_profile_pearson_sampled_mean_old_vs_fixed']:.4f} "
        f"(max abs diff {occ['area_max_abs_diff_old_vs_fixed']:.6f} mm²) and subcortical profile r = "
        f"{occ['subcortical_profile_pearson_sampled_mean_old_vs_fixed']:.4f} "
        f"(max abs diff {occ['subcortical_max_abs_diff_old_vs_fixed']:.6f}), because exp8 area and subcortical "
        f"already used label-based paths."
    )
    L.append("")
    rows = []
    for b, label in [("thickness", "Cortical thickness (fixed Glasser-360)"),
                     ("area", "Surface area (fixed Glasser-360)"),
                     ("myelin", "Myelin T1w/T2w (fixed Glasser-360)"),
                     ("subcortical", "Subcortical volumes (17)")]:
        key = f"structural_{b}_score"
        s = data["new_block_scores"][key]["summary"]
        rows.append([label, r_ci(s), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.3f}"])
    s = data["new_block_scores"]["diffusion_connectome_score"]["summary"]
    rows.append(["Diffusion connectome block (Glasser-360, 64,620 edges)", r_ci(s),
                 f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.3f}"])
    L.append(md_table(["New block score (learned on training folds only)", "Median r [95% CI across 20 seeds]",
                       "R² median", "MAE median"], rows))
    L.append("")
    L.append("### 2. Additions to the seven-input 0.6802 record stack")
    L.append("")
    L.append(
        "Record basis: five Schaefer task scales (100/200/400/600/1000) + exact-S3 Schaefer-200 rest block + "
        "86-contrast ridge score. Each new block is added as an eighth input one at a time; all four structural "
        "blocks together form an eleven-input stack; all four structural plus diffusion form a twelve-input stack. "
        "Every block score is rebuilt inside each outer fold on training rows only with inner 4-fold alpha tuning; "
        "NNLS stack weights are learned on inner-OOF base scores in the outer-training fold only. Paired intervals "
        "compare the same 20 fresh seeds against the 0.6802 record."
    )
    L.append("")
    bs = data["record_baseline"]["summary"]
    rows = [["Record baseline: 7 inputs (same 20 fresh seeds)", r_ci(bs), f"{bs['r2']['median']:.4f}",
             f"{bs['mae']['median']:.3f}", "—", "—", "—", "—"]]
    labels = [
        ("stack8_record_plus_thickness", "Record + fixed thickness (8 inputs)"),
        ("stack8_record_plus_area", "Record + fixed area (8 inputs)"),
        ("stack8_record_plus_myelin", "Record + fixed myelin (8 inputs)"),
        ("stack8_record_plus_subcortical", "Record + subcortical volumes (8 inputs)"),
        ("stack8_record_plus_diffusion", "Record + diffusion block score (8 inputs)"),
        ("stack11_record_plus_all_four_structural_blocks", "Record + all four fixed structural blocks (11 inputs)"),
        ("stack12_record_plus_all_four_structural_blocks_plus_diffusion", "Record + all four structural + diffusion (12 inputs)"),
    ]
    for key, label in labels:
        c = data["candidate_stacks"][key]
        s = c["summary"]
        p = c["paired_vs_record"]
        rows.append([label, r_ci(s), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.3f}",
                     fmt_pair(p), f"{p['n_reps_b_better_r']}/20",
                     fdelta(p['median_delta_r2_b_minus_a']), f"{fdelta(p['median_delta_mae_b_minus_a'])[:-1]}"])
    L.append(md_table(["Stack", "Median r [95% CI]", "R² median", "MAE median",
                       "Paired Δr vs 0.6802 [95% CI]", "Improved", "ΔR²", "ΔMAE"], rows))
    L.append("")
    L.append(
        f"Baseline reproduction: exp21 record7 median r = {rep['exp21_record7_median_r']:.4f} "
        f"[{rep['exp21_record7_ci95'][0]:.4f}, {rep['exp21_record7_ci95'][1]:.4f}] vs published exp20 record "
        f"{rep['exp20_part2_stack7_median_r']:.4f}; max absolute OOF array difference across 20 reps = "
        f"{rep['max_abs_oof_array_difference_across_20_reps']:.2e}; max per-rep r difference = "
        f"{rep['max_abs_per_rep_r_difference_across_20_reps']:.2e}."
    )
    L.append("")
    L.append("### 3. Weights (200 outer folds)")
    L.append("")
    L.append("Record baseline weights and full weight tables for every candidate stack (including all original inputs):")
    L.append("")
    curl = []
    for key in [None, *data["candidate_stacks"].keys()]:
        if key is None:
            c = data["record_baseline"]
            label = "record7 (baseline)"
            inputs = c["weights"]["inputs"]
        else:
            c = data["candidate_stacks"][key]
            label = key
            inputs = c["inputs"]
        for inp in inputs:
            w = c["weights"]["by_input"][inp]
            curl.append([label, inp, f"{w['median']:.4f}", f"{w['q25']:.4f}", f"{w['q75']:.4f}",
                         f"{w['n_nonzero']}/{w['n']}", f"{w['fraction_nonzero']*100:.1f}%"])
    L.append(md_table(["Stack", "Input", "Median weight", "Q25", "Q75", "Nonzero folds", "Nonzero fraction"], curl))
    L.append("")
    L.append("### 4. Diffusion block score vs old raw-edge dilution")
    L.append("")
    L.append(v["diffusion_finding"])
    L.append("")
    L.append(
        f"Diffusion availability: {diff_sens['n_subjects_with_diffusion']}/960 record subjects; "
        f"{diff_sens['n_subjects_missing_diffusion']} missing. {diff_sens['imputation']} "
        f"954-subject sensitivity (observed diffusion subjects only): paired Δr diffusion add minus record = "
        f"{fdelta(diff_sens['paired_delta_r_diffusion_add_minus_record_on_954']['median'])} "
        f"[{fdelta(diff_sens['paired_delta_r_diffusion_add_minus_record_on_954']['ci95'][0])}, "
        f"{fdelta(diff_sens['paired_delta_r_diffusion_add_minus_record_on_954']['ci95'][1])}], "
        f"{diff_sens['paired_delta_r_diffusion_add_minus_record_on_954']['n_reps_diffusion_better']}/20 improved."
    )
    L.append("")
    L.append("### 5. Correlation of each new block score with the task score")
    L.append("")
    L.append(
        "Pearson correlation across the 960 out-of-fold predictions, computed separately in each of the 20 fresh "
        "seeds; median across seeds with Q25-Q75 for the primary task score. Primary task score = same-fold "
        "Schaefer-1000 task ridge score; other columns show full86, exact-S3 rest and record7 stack correlations."
    )
    L.append("")
    rows = []
    for b, label in [("thickness", "Fixed thickness"), ("area", "Fixed area"), ("myelin", "Fixed myelin"),
                     ("subcortical", "Subcortical volumes"), ("diffusion", "Diffusion block")]:
        x = bcorr[b]
        rows.append([label,
                     f"{x['vs_task_baseline_schaefer1000']['median']:.4f} "
                     f"[{x['vs_task_baseline_schaefer1000']['q25']:.4f}, {x['vs_task_baseline_schaefer1000']['q75']:.4f}]",
                     f"{x['vs_full86_contrast']['median']:.4f}",
                     f"{x['vs_exact_s3_rest']['median']:.4f}",
                     f"{x['vs_record7_stack']['median']:.4f}"])
    L.append(md_table(["Block score", "r with task baseline (median [Q25, Q75])",
                       "r with full86", "r with exact rest", "r with record7 stack"], rows))
    L.append("")
    L.append("### Record decision")
    L.append("")
    L.append(f"- **Record set:** **{'YES' if rd['record_set'] else 'NO'}**.")
    L.append(f"- **Rule:** {rd['rule_used']}")
    L.append(f"- **Positive candidate keys:** {rd['positive_candidate_keys'] if rd['positive_candidate_keys'] else 'none'}.")
    L.append(f"- **Record line after exp21:** {rd['record_line_after']}")
    L.append("")
    L.append("### Caveats")
    L.append("")
    for c in data["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append(END)
    return "\n".join(L)


def main():
    data = json.loads((RES / "exp21_blocks_results.json").read_text())
    nb = NB.read_text()
    nb = re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", nb, flags=re.S)
    section = build_section(data)
    nb = nb.rstrip() + "\n\n" + section + "\n"
    NB.write_text(nb)
    print("updated", NB, "section bytes", len(section))


if __name__ == "__main__":
    main()
