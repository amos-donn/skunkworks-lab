"""Append the Experiment 20 audit/exact-S3-rest section to notebook/LAB_NOTEBOOK.md."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP20RA_NOTE_START -->"
END = "<!-- EXP20RA_NOTE_END -->"


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def r_ci(summary):
    r = summary["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def build_section(data: dict) -> str:
    meta = data["meta"]
    p1 = data["part1_audit_and_rerun"]
    p2 = data["part2_exact_s3_rest_swap"]
    rd = data["record_decision"]
    v = data["verdict"]
    audit = p1["audit"]
    comb = p1["regenerated_rest_block"]
    pm = audit["parcel_matrix"]
    p1m = p1["model_part1_stack7_corrected_glasser_rest"]["summary"]
    p1pair = p1["paired_part1_stack7_vs_original_exp17_record"]
    p2m = p2["model_part2_stack7_exact_s3"]["summary"]
    p2pair = p2["paired_part2_stack7_vs_current_record"]
    p2six = p2["model_part2_stack6_exact_s3"]["summary"]
    csvm = p2["model_part2_sensitivity_stack7_fixed_csv"]["summary"]
    csvpair = p2["sensitivity_fixed_csv_paired_vs_current_record"]
    orig = p1["original_exp17_record_summary"]
    w = p2["weights_part2_stack7_exact_s3"]
    L = []
    L.append(START)
    L.append("## Experiment 20 - Record audit and exact-S3 rest swap")
    L.append("")
    L.append(
        f"**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adult, n = {meta['n']}, same 960 rows, "
        f"target CogTotalComp_AgeAdj and covariates as exp11-17. **Fresh seeds:** same 20 exp17 family-batch-grouped "
        f"10-fold seeds (20270103 + 1000·r). **Aggregate-only JSON:** `experiments/results/exp20_record_audit_results.json`. "
        f"**Record line:** {'UPDATED' if rd['record_set'] else 'UNCHANGED'}."
    )
    L.append("")
    L.append("### Plain answer")
    L.append("")
    L.append(f"- **What was found:** {v['plain_answer']}")
    L.append(f"- **Record line:** {rd['record_line_after']}")
    L.append(f"- **Needs from the owner:** {v['owner_needs']}")
    L.append("")
    L.append("### Part 1 - Audit of all seven inputs")
    L.append("")
    L.append(
        "The audit traced the five Schaefer scale task scores, the 86-contrast ridge score and the Glasser-360 "
        "rest block. Six of seven inputs are unaffected; the rest block is the sole affected input."
    )
    L.append("")
    rows = [
        ["Five Schaefer scale task scores (100/200/400/600/1000)", "exp11 label-based P_schaefer{res}.npz; rows = remap[labels], cols = arange(59412); extraction Ps[n] @ vals", "No", "No"],
        ["86-contrast Schaefer-1000 ridge score", "exp13 label-based P_schaefer1000.npz; X[c] = P @ vals", "No", "No"],
        ["Glasser-360 rest block (64,620 edges)", "exp8 X_rest_fc.npy via exp7_common.parcel_matrix()", "Yes", "Yes"],
    ]
    L.append(md_table(["Input", "Label-to-vertex path", "Passes parcel_matrix()", "Affected"], rows))
    L.append("")
    L.append(
        f"**Bug detail:** the old `parcel_matrix()` built `rows` as parcel-grouped contiguous chunks and paired them "
        f"with sorted vertex columns `cols = np.where(mapping >= 0)[0]`. Row 0 used vertices "
        f"{pm['old_row0']['min_vertex']}-{pm['old_row0']['max_vertex']} ({pm['old_row0']['n_vertices']} contiguous "
        f"vertices, contiguous = {str(pm['old_row0']['contiguous']).lower()}). After the fix, row 0 uses vertices "
        f"{pm['new_row0']['min_vertex']}-{pm['new_row0']['max_vertex']} (scattered, first five {pm['new_row0']['first_5']}); "
        f"only {pm['fraction_of_new_nonzero_entries_at_same_row_col']*100:.3f}% of nonzero entries keep the same "
        f"row/column position, and {pm['rows_identical_old_vs_new']} of 360 parcel rows are identical."
    )
    L.append("")
    L.append(
        "**Fix:** in `experiments/exp7_task/exp7_common.py`, `parcel_matrix()` now uses "
        "`cols = np.where(mapping >= 0)[0]`, `rows = mapping[cols]`, `vals = 1.0 / n_per[rows]`."
    )
    L.append("")
    L.append(
        f"**Regenerated rest block:** re-extracted the four MSMAll ICA-FIX hp2000_clean resting runs from HCP S3 "
        f"for all {comb['n_subjects']} subjects in one pass for corrected Glasser-360 ({comb['glasser_shape'][1]:,} edges) "
        f"and exact-S3 Schaefer-200 ({comb['exact_s3_schaefer200_shape'][1]:,} edges). Old buggy vs new corrected Glasser "
        f"edge profiles: mean profile r = {comb['glasser_vs_old_buggy_rest']['mean_edge_profile_pearson']:.4f}; sample mean "
        f"per-subject profile r = {comb['glasser_vs_old_buggy_rest']['per_subject_edge_profile_pearson_mean_sampled']:.4f}."
    )
    L.append("")
    L.append("### Part 1 rerun and record question")
    L.append("")
    rows = [
        ["Exp17 published record (7 inputs, old Glasser rest)", r_ci(orig), f"{orig['r2']['median']:.4f}", f"{orig['mae']['median']:.3f}"],
        ["Part 1 corrected Glasser rest (7 inputs)", r_ci(p1m), f"{p1m['r2']['median']:.4f}", f"{p1m['mae']['median']:.3f}"],
    ]
    L.append(md_table(["Model", "Median r [95% CI across 20 seeds]", "R² median", "MAE median"], rows))
    L.append("")
    L.append(
        f"Paired Δr vs published record = {p1pair['median_delta_r_b_minus_a']:+.4f} "
        f"[{p1pair['delta_r_ci95'][0]:+.4f}, {p1pair['delta_r_ci95'][1]:+.4f}], improved "
        f"{p1pair['n_reps_b_better_r']}/20. **Record stands: {'yes' if p1['record_stands'] else 'no'}.** "
        f"{p1['record_stand_statement']}"
    )
    L.append("")
    L.append("### Part 2 - Exact-S3 rest swap")
    L.append("")
    csv = p2["csv"]
    val = p2["exact_rest_validation"]
    L.append(
        f"The committed CSV `experiments/results/exp13_rest_only_oof_score.csv` (commit `{csv['commit']}`, columns "
        f"Subject,rest_only_score, {csv['rows']} rows) was merged from origin/main and joined on Subject: "
        f"{csv['n_joined']}/960 matched, missing {csv['n_missing']}. The CSV is a single rep-0 OOF vector (seed 20261231); "
        f"following its README, the exact-S3 Schaefer-200 rest block was re-extracted and rebuilt fold-wise on the fresh "
        f"exp17 seeds for the primary result. Rep-0 rebuild vs CSV validation: r = {val['pearson_vs_csv']:.8f}, max abs "
        f"diff = {val['max_abs_diff_vs_csv']:.8f}; rebuilt rep-0 r = {val['rebuilt_metrics']['r']:.6f}. "
        f"The literal fixed-CSV stack is a leaky sensitivity check only."
    )
    L.append("")
    rows = [
        ["Current exp17 record (7 inputs)", r_ci(orig), f"{orig['r2']['median']:.4f}", f"{orig['mae']['median']:.3f}"],
        ["Exact-S3 rest swap primary (7 inputs, fold-wise)", r_ci(p2m), f"{p2m['r2']['median']:.4f}", f"{p2m['mae']['median']:.3f}"],
        ["Exact-S3 six-input (five scales + exact rest)", r_ci(p2six), f"{p2six['r2']['median']:.4f}", f"{p2six['mae']['median']:.3f}"],
        ["Sensitivity only: literal fixed CSV rep-0 rest (7 inputs)", r_ci(csvm), f"{csvm['r2']['median']:.4f}", f"{csvm['mae']['median']:.3f}"],
    ]
    L.append(md_table(["Model", "Median r [95% CI across 20 seeds]", "R² median", "MAE median"], rows))
    L.append("")
    L.append(
        f"**Primary exact-S3 swap paired against current exp17 record:** median Δr = "
        f"{p2pair['median_delta_r_b_minus_a']:+.4f} [{p2pair['delta_r_ci95'][0]:+.4f}, {p2pair['delta_r_ci95'][1]:+.4f}], "
        f"improved {p2pair['n_reps_b_better_r']}/20; median ΔR² = {p2pair['median_delta_r2_b_minus_a']:+.4f}; median ΔMAE = "
        f"{p2pair['median_delta_mae_b_minus_a']:+.3f}. Paired interval excludes zero: "
        f"**{'yes' if rd['interval_excludes_zero'] else 'no'}**. Outer-fold bootstrap 95% CI = "
        f"{p2['bootstrap_part2_stack7_exact_s3']['stratified_by_split_design']['ci95_low']:.4f}-"
        f"{p2['bootstrap_part2_stack7_exact_s3']['stratified_by_split_design']['ci95_high']:.4f} "
        f"(pooled r {p2['bootstrap_part2_stack7_exact_s3']['observed_pooled_r_all_folds']:.4f}). "
        f"Literal fixed-CSV sensitivity paired Δr vs record = {csvpair['median_delta_r_b_minus_a']:+.4f} "
        f"[{csvpair['delta_r_ci95'][0]:+.4f}, {csvpair['delta_r_ci95'][1]:+.4f}], "
        f"improved {csvpair['n_reps_b_better_r']}/20."
    )
    L.append("")
    L.append("### New weights - exact-S3 seven-input stack (200 outer folds)")
    L.append("")
    rows = []
    for inp, x in w["by_input"].items():
        rows.append([inp, f"{x['median']:.4f}", f"{x['q25']:.4f}", f"{x['q75']:.4f}",
                     f"{x['n_nonzero']}/{x['n_outer_folds']}", f"{x['fraction_nonzero']*100:.1f}%"])
    L.append(md_table(["Input", "Median weight", "Q25", "Q75", "Nonzero folds", "Nonzero fraction"], rows))
    L.append("")
    L.append("### Record decision")
    L.append("")
    L.append(f"- **Record set:** **{'YES' if rd['record_set'] else 'NO'}**.")
    L.append(f"- **Rule:** {rd['rule_used']}")
    L.append(
        f"- Fresh-seed interval excludes zero: {'yes' if rd['interval_excludes_zero'] else 'no'}; positive: "
        f"{'yes' if rd['interval_positive'] else 'no'}; part 1 inputs sound: {'yes' if rd['part1_inputs_sound'] else 'no'}; "
        f"part 1 record stands: {'yes' if rd['part1_record_stands'] else 'no'}."
    )
    L.append(f"- **Record line after exp20:** {rd['record_line_after']}")
    L.append("")
    L.append("### Caveats")
    L.append("")
    for c in data["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append(END)
    return "\n".join(L)


def main():
    data = json.loads((RES / "exp20_record_audit_results.json").read_text())
    nb = NB.read_text()
    nb = re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", nb, flags=re.S)
    section = build_section(data)
    nb = nb.rstrip() + "\n\n" + section + "\n"
    NB.write_text(nb)
    print("updated", NB, "section bytes", len(section))


if __name__ == "__main__":
    main()
