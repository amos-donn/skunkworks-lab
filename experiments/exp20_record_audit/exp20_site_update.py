"""Insert the Experiment 20 audit/exact-S3-rest section into site/public/index.html."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP20RA_LOG_START -->"
END = "<!-- EXP20RA_LOG_END -->"
MISSION_START = "<!-- EXP20RA_MISSION_START -->"
MISSION_END = "<!-- EXP20RA_MISSION_END -->"
STAT_START = "<!-- EXP20RA_STAT_START -->"
STAT_END = "<!-- EXP20RA_STAT_END -->"


def e(x) -> str:
    return html.escape(str(x), quote=True)


def table(headers, rows) -> str:
    out = ["<table><thead><tr>"]
    out += [f"<th>{e(h)}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def r_ci(row):
    s = row["r"]
    return f"{s['median']:.4f} [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}]"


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

    out = [START]
    out.append("<h3>Experiment 20 — Record audit and exact-S3 rest swap</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult · n=960 · '
        'Same 20 fresh exp17 split seeds (20270103 + 1000·r) · Aggregate-only JSON · '
        f'Record line: {"UPDATED" if rd["record_set"] else "UNCHANGED"}</p>'
    )
    out.append(
        '<p><strong>Question.</strong> First audit every input of the 0.6711 seven-input exp17 stack for '
        'the exp7 <code>parcel_matrix()</code> bug. If any input is affected, fix the function, regenerate '
        'the input, rerun the seven-input stack on the 20 fresh exp17 seeds and say whether the record stands. '
        'Then swap the rest input to the committed exp13 exact-S3 rest score, rerun on the same 20 fresh seeds, '
        'pair against the current record, report median r, interval, improved count, ΔR², ΔMAE and new weights, '
        'and set the record only if the fresh-seed interval excludes zero and part 1 left the inputs sound.</p>'
    )
    out.append('<div class="box"><h3>Part 1 — Input audit</h3>')
    rows = [
        ["Five Schaefer scale task scores (100/200/400/600/1000 parcels)",
         "exp11 label-based <code>P_schaefer{res}.npz</code>", "No", "No"],
        ["86-contrast Schaefer-1000 ridge score",
         "exp13 label-based <code>P_schaefer1000.npz</code>", "No", "No"],
        ["Glasser-360 rest block (64,620 edges)",
         "exp8 via exp7 <code>parcel_matrix()</code>", "Yes", "Yes"],
    ]
    out.append(table(["Input", "Label-to-vertex path", "Passes parcel_matrix()", "Affected"], rows))
    out.append(
        f'<p>Six of seven inputs are sound. The rest block is the only affected input. '
        f'The old <code>parcel_matrix()</code> paired parcel-grouped row counts with sorted cortical vertex columns: '
        f'row 0 used vertices {pm["old_row0"]["min_vertex"]}–{pm["old_row0"]["max_vertex"]} '
        f'({pm["old_row0"]["n_vertices"]} contiguous vertices, contiguous = {str(pm["old_row0"]["contiguous"]).lower()}). '
        f'With the fix, row 0 uses vertices {pm["new_row0"]["min_vertex"]}–{pm["new_row0"]["max_vertex"]} '
        f'(scattered, first five {pm["new_row0"]["first_5"]}), and only '
        f'{pm["fraction_of_new_nonzero_entries_at_same_row_col"]*100:.3f}% of nonzero entries stay at the same '
        f'row/column position; {pm["rows_identical_old_vs_new"]} of 360 parcel rows are identical.</p>'
    )
    out.append(
        '<p><strong>Fix:</strong> in <code>experiments/exp7_task/exp7_common.py</code>, '
        '<code>parcel_matrix()</code> now sets <code>cols = np.where(mapping &gt;= 0)[0]</code>, '
        '<code>rows = mapping[cols]</code>, <code>vals = 1.0 / n_per[rows]</code>. '
        'The function fix is committed with exp20.</p>'
    )
    out.append(
        f'<p><strong>Regenerated rest block:</strong> streamed the four cleaned MSMAll resting runs from HCP S3 '
        f'for all {comb["n_subjects"]} record subjects ({comb["glasser_shape"][1]:,} corrected Glasser-360 edges; '
        f'{comb["exact_s3_schaefer200_shape"][1]:,} exact-S3 Schaefer-200 edges in the same pass). '
        f'Old vs new buggy Glasser edge-profile correlation: mean edge profile r = '
        f'{comb["glasser_vs_old_buggy_rest"]["mean_edge_profile_pearson"]:.4f}, per-subject edge-profile r (sample mean) = '
        f'{comb["glasser_vs_old_buggy_rest"]["per_subject_edge_profile_pearson_mean_sampled"]:.4f}.</p>'
    )
    out.append(
        f'<p><strong>Part 1 rerun (20 fresh seeds):</strong> with the corrected Glasser-360 rest block the seven-input '
        f'stack gives median r = {r_ci(p1m)} (R² {p1m["r2"]["median"]:.4f}, MAE {p1m["mae"]["median"]:.3f}); '
        f'published exp17 record median r = {r_ci(orig)}. Paired Δr vs published record = '
        f'{p1pair["median_delta_r_b_minus_a"]:+.4f} [{p1pair["delta_r_ci95"][0]:+.4f}, {p1pair["delta_r_ci95"][1]:+.4f}], '
        f'improved {p1pair["n_reps_b_better_r"]}/20. '
        f'<strong>Record stands: {"yes" if p1["record_stands"] else "no"}</strong> '
        f'({e(p1["record_stand_statement"])}).</p>'
    )
    out.append("</div>")

    out.append('<div class="box"><h3>Part 2 — Exact-S3 rest swap</h3>')
    csv = p2["csv"]
    val = p2["exact_rest_validation"]
    out.append(
        f'<p>Committed score <code>experiments/results/exp13_rest_only_oof_score.csv</code> '
        f'(commit <code>{e(csv["commit"])}</code>, columns Subject,rest_only_score, {csv["rows"]} rows) was merged from '
        f'origin/main and joined on Subject: {csv["n_joined"]}/960 matched, missing {csv["n_missing"]}. '
        f'It is one rep-0 OOF vector (seed 20261231), not fresh-seed OOF, so—following its README—the exact-S3 '
        f'Schaefer-200 rest block was re-extracted and the score was rebuilt fold-wise on the fresh exp17 seeds. '
        f'Validation of the rep-0 rebuild against the CSV: r = {val["pearson_vs_csv"]:.8f}, max abs diff = '
        f'{val["max_abs_diff_vs_csv"]:.8f}; rebuilt rep-0 r = {val["rebuilt_metrics"]["r"]:.6f}. '
        f'A literal fixed-CSV variant is reported only as a leaky sensitivity check.</p>'
    )
    rows = [
        ["Current exp17 record (7 inputs, old Glasser rest)", r_ci({"r": orig["r"]}),
         f"{orig['r2']['median']:.4f}", f"{orig['mae']['median']:.3f}"],
        ["Part 2 primary: exact-S3 rest swap (7 inputs, fold-wise)", r_ci(p2m),
         f"{p2m['r2']['median']:.4f}", f"{p2m['mae']['median']:.3f}"],
        ["Exact-S3 rest swap six-input stack (five scales + exact rest)", r_ci(p2six),
         f"{p2six['r2']['median']:.4f}", f"{p2six['mae']['median']:.3f}"],
        ["Sensitivity only: literal fixed CSV rep-0 rest (7 inputs)", r_ci(csvm),
         f"{csvm['r2']['median']:.4f}", f"{csvm['mae']['median']:.3f}"],
    ]
    out.append(table(["Model", "Median r [95% CI across 20 seeds]", "R² median", "MAE median"], rows))
    out.append(
        f'<p><strong>Primary exact-S3 swap paired against the current exp17 record:</strong> median Δr = '
        f'{p2pair["median_delta_r_b_minus_a"]:+.4f} [{p2pair["delta_r_ci95"][0]:+.4f}, {p2pair["delta_r_ci95"][1]:+.4f}], '
        f'improved {p2pair["n_reps_b_better_r"]}/20; median ΔR² = {p2pair["median_delta_r2_b_minus_a"]:+.4f}; '
        f'median ΔMAE = {p2pair["median_delta_mae_b_minus_a"]:+.3f}. '
        f'Paired interval excludes zero: <strong>{"yes" if rd["interval_excludes_zero"] else "no"}</strong>. '
        f'Outer-fold bootstrap 95% CI: {p2["bootstrap_part2_stack7_exact_s3"]["stratified_by_split_design"]["ci95_low"]:.4f}–'
        f'{p2["bootstrap_part2_stack7_exact_s3"]["stratified_by_split_design"]["ci95_high"]:.4f} '
        f'(pooled r {p2["bootstrap_part2_stack7_exact_s3"]["observed_pooled_r_all_folds"]:.4f}). '
        f'Literal fixed-CSV sensitivity paired Δr vs record = {csvpair["median_delta_r_b_minus_a"]:+.4f} '
        f'[{csvpair["delta_r_ci95"][0]:+.4f}, {csvpair["delta_r_ci95"][1]:+.4f}], '
        f'improved {csvpair["n_reps_b_better_r"]}/20.</p>'
    )
    out.append("<h4>New weights — exact-S3 seven-input stack (200 outer folds)</h4>")
    wrows = []
    for inp, x in w["by_input"].items():
        wrows.append([e(inp), f"{x['median']:.4f}", f"{x['q25']:.4f}", f"{x['q75']:.4f}",
                      f"{x['n_nonzero']}/{x['n_outer_folds']}", f"{x['fraction_nonzero']*100:.1f}%"])
    out.append(table(["Input", "Median weight", "Q25", "Q75", "Nonzero folds", "Nonzero fraction"], wrows))
    out.append("</div>")

    out.append('<div class="box"><h3>Record decision</h3>')
    out.append(
        f'<p><strong>Record set: {"YES" if rd["record_set"] else "NO"}</strong>. {e(rd["rule_used"])} '
        f'Fresh-seed interval excludes zero: {"yes" if rd["interval_excludes_zero"] else "no"}; '
        f'positive: {"yes" if rd["interval_positive"] else "no"}; part 1 inputs sound: '
        f'{"yes" if rd["part1_inputs_sound"] else "no"}; part 1 record stands: '
        f'{"yes" if rd["part1_record_stands"] else "no"}.</p>'
    )
    out.append(f'<p><strong>Record line after exp20:</strong> {e(rd["record_line_after"])}</p>')
    out.append(f'<p><strong>What was found:</strong> {e(v["plain_answer"])}</p>')
    out.append(f'<p><strong>Needs from the owner:</strong> {e(v["owner_needs"])}</p>')
    out.append("</div>")
    out.append("<h4>Caveats</h4><ul class=\"plain\">")
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append("</ul>")
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp20_record_audit_results.json</code> '
        '(also <code>experiments/results/exp20_record_audit_results.json</code>). Contains aggregate metrics, '
        'audit evidence, weights and split summaries only; no subject rows, subject IDs, raw data or credentials.</p>'
    )
    out.append(END)
    return "\n".join(out)


def update_hero(page: str, data: dict) -> str:
    rd = data["record_decision"]
    p2 = data["part2_exact_s3_rest_swap"]
    p1 = data["part1_audit_and_rerun"]
    p2m = p2["model_part2_stack7_exact_s3"]["summary"]
    p2pair = p2["paired_part2_stack7_vs_current_record"]
    p1m = p1["model_part1_stack7_corrected_glasser_rest"]["summary"]
    p1pair = p1["paired_part1_stack7_vs_original_exp17_record"]
    p1pair["delta_r_ci95"]
    if rd["record_set"]:
        sentence = (
            f'Experiment 20 audited the seven inputs, fixed the exp7 parcel_matrix() bug in the Glasser-360 rest block and '
            f'regenerated it, then swapped the rest input to exact-S3 Schaefer-200 rest: median r = {p2m["r"]["median"]:.4f} '
            f'[95% CI {p2m["r"]["ci95_low"]:.4f}–{p2m["r"]["ci95_high"]:.4f}], paired Δr vs the exp17 record '
            f'{p2pair["median_delta_r_b_minus_a"]:+.4f} [{p2pair["delta_r_ci95"][0]:+.4f}, {p2pair["delta_r_ci95"][1]:+.4f}], '
            f'{p2pair["n_reps_b_better_r"]}/20 improved; the record line is updated. Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim.'
        )
    else:
        sentence = (
            f'Experiment 20 audited the seven inputs and found the rest block used the broken exp7 parcel_matrix(); it fixed '
            f'the function and regenerated the Glasser-360 rest block (part 1 rerun median r = {p1m["r"]["median"]:.4f}, '
            f'paired Δr vs exp17 {p1pair["median_delta_r_b_minus_a"]:+.4f} [{p1pair["delta_r_ci95"][0]:+.4f}, {p1pair["delta_r_ci95"][1]:+.4f}]). '
            f'The exact-S3 rest swap gave median r = {p2m["r"]["median"]:.4f} [95% CI {p2m["r"]["ci95_low"]:.4f}–{p2m["r"]["ci95_high"]:.4f}], '
            f'paired Δr vs the exp17 record {p2pair["median_delta_r_b_minus_a"]:+.4f} [{p2pair["delta_r_ci95"][0]:+.4f}, {p2pair["delta_r_ci95"][1]:+.4f}], '
            f'{p2pair["n_reps_b_better_r"]}/20 improved; the record line is unchanged because the fresh-seed paired interval '
            f'did not exclude zero. Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim.'
        )
    # Remove any previous exp20 mission insert (including its leading space)
    page = re.sub(r"\s*" + re.escape(MISSION_START) + ".*?" + re.escape(MISSION_END), "", page, flags=re.S)
    # Append inside the mission paragraph
    m = re.search(r'(<div class="mission">\s*<p>.*?)(</p>)', page, flags=re.S)
    if m:
        insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
        page = page[: m.end(1)] + insert + page[m.end(1):]
    # Remove old stat insert
    page = re.sub(re.escape(STAT_START) + ".*?" + re.escape(STAT_END) + r"\n?", "", page, flags=re.S)
    if rd["record_set"]:
        # Mark the exp17 record sentence/card as previous, then add the new record.
        page = page.replace(
            "The record line now uses this seven-input fresh-seed stack;",
            "The previous record line used this seven-input fresh-seed stack;",
            1,
        )
        page = page.replace(
            '<div class="stat"><div class="num">0.6711</div><div class="lab">Record line · Exp 17 seven-input nested stack',
            '<div class="stat"><div class="num">0.6711</div><div class="lab">Previous record · Exp 17 seven-input nested stack',
            1,
        )
        boot = p2["bootstrap_part2_stack7_exact_s3"]["stratified_by_split_design"]
        card = (
            f'{STAT_START}\n'
            f'        <div class="stat"><div class="num">{p2m["r"]["median"]:.4f}</div>'
            f'<div class="lab">Record line · Exp 20 exact-S3 rest swap · median r '
            f'(95% CI {p2m["r"]["ci95_low"]:.4f}–{p2m["r"]["ci95_high"]:.4f}) · paired Δr vs exp17 record '
            f'{p2pair["median_delta_r_b_minus_a"]:+.4f} [{p2pair["delta_r_ci95"][0]:+.4f}, {p2pair["delta_r_ci95"][1]:+.4f}] · '
            f'{p2pair["n_reps_b_better_r"]}/20 improved · outer-fold bootstrap 95% CI '
            f'{boot["ci95_low"]:.4f}–{boot["ci95_high"]:.4f} · one cohort (HCP Young Adult, n=960)</div></div>\n'
            f'        {STAT_END}\n'
        )
        page = page.replace('<div class="stats">', '<div class="stats">\n' + card, 1)
    else:
        page = page.replace(
            '<div class="stat"><div class="num">0.6711</div><div class="lab">Previous record · Exp 17 seven-input nested stack',
            '<div class="stat"><div class="num">0.6711</div><div class="lab">Record line · Exp 17 seven-input nested stack',
            1,
        )
    return page


def main():
    data = json.loads((RES / "exp20_record_audit_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    anchor = "<!-- EXP19TR_LOG_START -->"
    if anchor in page:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    elif "<!-- EXP17FS_LOG_START -->" in page:
        page = page.replace("<!-- EXP17FS_LOG_START -->", section + "\n<!-- EXP17FS_LOG_START -->", 1)
    else:
        page = page.replace("</main>", section + "\n</main>", 1)
    page = update_hero(page, data)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section), "record_set", data["record_decision"]["record_set"])


if __name__ == "__main__":
    main()
