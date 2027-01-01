"""Insert the Experiment 21 structural/diffusion block section into the site."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP21BL_LOG_START -->"
END = "<!-- EXP21BL_LOG_END -->"
MISSION_START = "<!-- EXP21BL_MISSION_START -->"
MISSION_END = "<!-- EXP21BL_MISSION_END -->"
STAT_START = "<!-- EXP21BL_STAT_START -->"
STAT_END = "<!-- EXP21BL_STAT_END -->"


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


def r_ci(summary):
    r = summary["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fdelta(x, plus=True):
    if abs(x) < 5e-5:
        return "0.0000"
    return f"{x:+.4f}" if plus else f"{x:.4f}"


def fmt_pair(pair):
    ci = pair["delta_r_ci95"]
    return (
        f"{fdelta(pair['median_delta_r_b_minus_a'])} [{fdelta(ci[0])}, {fdelta(ci[1])}]"
    )


def weight_row(inp, w):
    return [
        e(inp),
        f"{w['median']:.4f}",
        f"{w['q25']:.4f}",
        f"{w['q75']:.4f}",
        f"{w['n_nonzero']}/{w['n']}",
        f"{w['fraction_nonzero']*100:.1f}%",
    ]


def build_section(data: dict) -> str:
    meta = data["meta"]
    sv = data["structural_rebuild"]
    occ = sv["old_exp8_comparison"]
    rep = data["record_baseline_reproduction"]
    rd = data["record_decision"]
    v = data["verdict"]
    base = data["record_baseline"]
    cands = data["candidate_stacks"]
    bcorr = data["block_task_correlations"]["by_block"]
    diff_sens = data["diffusion_missing_sensitivity_n954"]

    out = [START]
    out.append("<h3>Experiment 21 — Fixed structural blocks and diffusion block score on top of 0.6802</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult · n=960 · Same 20 fresh exp17 split seeds '
        '(20270103 + 1000·r) · Aggregate-only JSON · '
        f'Record line: {"UPDATED" if rd["record_set"] else "UNCHANGED at 0.6802"}</p>'
    )
    out.append(
        "<p><strong>Question.</strong> With the parcel mapping fixed, does the brain's physical structure "
        "or a properly learned diffusion connectome block add on top of the 0.6802 task + rest record? "
        "Rebuild the Glasser-360 structural blocks (cortical thickness, surface area, myelin, subcortical "
        "volumes), learn one ridge score per block on outer-training folds only, add each to the seven-input "
        "record basis one at a time and all together, then add the diffusion connectome block score the same way. "
        "Report median r, interval, improved count, ΔR², ΔMAE, weights and each new block's correlation with the "
        "task score. Set the record only if a paired fresh-seed interval excludes zero.</p>"
    )
    out.append('<div class="box"><h3>1. Structural rebuild with the fixed parcel mapping</h3>')
    out.append(
        f"<p>Re-extracted all four Glasser-360 structural blocks from HCP S3 for the {sv['n']} record subjects "
        f"with the corrected exp7 <code>parcel_matrix()</code>: thickness 360 parcels, area 360 parcels, "
        f"myelin 360 parcels, subcortical 17 volumes. All finite: {str(sv['all_finite']).lower()}; all area "
        f"positive: {str(sv['all_area_positive']).lower()}; median total cortical surface area "
        f"{sv['area_total_median_mm2']:.1f} mm².</p>"
    )
    out.append(
        f"<p><strong>Old vs fixed:</strong> thickness profile r = {occ['thickness_profile_pearson_sampled_mean_old_buggy_vs_fixed']:.4f} "
        f"and myelin profile r = {occ['myelin_profile_pearson_sampled_mean_old_buggy_vs_fixed']:.4f} "
        f"(the old exp8 Glasser thickness/myelin block was scrambled by the broken map). Area profile r = "
        f"{occ['area_profile_pearson_sampled_mean_old_vs_fixed']:.4f} (max abs diff "
        f"{occ['area_max_abs_diff_old_vs_fixed']:.6f} mm²) and subcortical profile r = "
        f"{occ['subcortical_profile_pearson_sampled_mean_old_vs_fixed']:.4f} (max abs diff "
        f"{occ['subcortical_max_abs_diff_old_vs_fixed']:.6f}), because those two paths were already label-based.</p>"
    )
    block_rows = []
    for b, label in [("thickness", "Cortical thickness (fixed Glasser-360)"),
                     ("area", "Surface area (fixed Glasser-360)"),
                     ("myelin", "Myelin T1w/T2w (fixed Glasser-360)"),
                     ("subcortical", "Subcortical volumes (17)")]:
        key = f"structural_{b}_score"
        s = data["new_block_scores"][key]["summary"]
        block_rows.append([label, r_ci(s), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.3f}"])
    s = data["new_block_scores"]["diffusion_connectome_score"]["summary"]
    block_rows.append(["Diffusion connectome block (Glasser-360, 64,620 edges)", r_ci(s),
                       f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.3f}"])
    out.append(table(["New block score (learned on training folds only)", "Median r [95% CI across 20 seeds]",
                      "R² median", "MAE median"], block_rows))
    out.append("</div>")

    out.append('<div class="box"><h3>2. Adding structural blocks to the 0.6802 record</h3>')
    out.append(
        "<p>The record basis is the seven-input exp20 stack: five Schaefer task scales (100/200/400/600/1000) "
        "+ exact-S3 Schaefer-200 rest block + 86-contrast ridge score. Each new block is added as an eighth input "
        "one at a time; all four structural blocks together form an eleven-input stack. Stack NNLS weights are "
        "learned on inner-OOF base scores in the outer-training fold only. Paired intervals are over the same "
        "20 fresh seeds against the 0.6802 record.</p>"
    )
    bs = base["summary"]
    rows = [[
        "Record baseline: 7 inputs (same 20 fresh seeds)",
        r_ci(bs), f"{bs['r2']['median']:.4f}", f"{bs['mae']['median']:.3f}",
        "—", "—", "—", "—",
    ]]
    labels = [
        ("thickness", "Record + fixed thickness (8 inputs)"),
        ("area", "Record + fixed area (8 inputs)"),
        ("myelin", "Record + fixed myelin (8 inputs)"),
        ("subcortical", "Record + subcortical volumes (8 inputs)"),
        ("diffusion", "Record + diffusion block score (8 inputs)"),
    ]
    for key, label in labels:
        c = cands["stack8_" + ("record_plus_diffusion" if key == "diffusion" else "record_plus_" + key)]
        s = c["summary"]
        p = c["paired_vs_record"]
        rows.append([
            e(label), r_ci(s), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.3f}",
            fmt_pair(p), f"{p['n_reps_b_better_r']}/20",
            fdelta(p['median_delta_r2_b_minus_a']), f"{fdelta(p['median_delta_mae_b_minus_a'])[:-1]}",
        ])
    for key, label in [
        ("stack11_record_plus_all_four_structural_blocks", "Record + all four structural blocks (11 inputs)"),
        ("stack12_record_plus_all_four_structural_blocks_plus_diffusion", "Record + all four structural + diffusion (12 inputs)"),
    ]:
        c = cands[key]
        s = c["summary"]
        p = c["paired_vs_record"]
        rows.append([
            e(label), r_ci(s), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.3f}",
            fmt_pair(p), f"{p['n_reps_b_better_r']}/20",
            fdelta(p['median_delta_r2_b_minus_a']), f"{fdelta(p['median_delta_mae_b_minus_a'])[:-1]}",
        ])
    out.append(table([
        "Stack", "Median r [95% CI]", "R² median", "MAE median",
        "Paired Δr vs 0.6802 [95% CI]", "Improved", "ΔR²", "ΔMAE",
    ], rows))
    out.append(
        f"<p><strong>Baseline reproduction:</strong> exp21 record7 median r = {rep['exp21_record7_median_r']:.4f} "
        f"[{rep['exp21_record7_ci95'][0]:.4f}, {rep['exp21_record7_ci95'][1]:.4f}]; published exp20 record = "
        f"{rep['exp20_part2_stack7_median_r']:.4f}; max absolute OOF array difference = "
        f"{rep['max_abs_oof_array_difference_across_20_reps']:.2e}. The pairing baseline is exact.</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>3. Weights of the added blocks (200 outer folds)</h3>')
    weight_rows = []
    for key in data["candidate_stacks"]:
        c = cands[key]
        for inp in c["inputs"]:
            if inp.startswith("structural_") or inp == "diffusion_connectome":
                weight_rows.append([e(key), *weight_row(inp, c["weights"]["by_input"][inp])])
    out.append(table(["Stack", "Added block input", "Median weight", "Q25", "Q75", "Nonzero folds", "Nonzero fraction"], weight_rows))
    out.append(
        f"<p>Record-basis weights in the 0.6802 baseline stay centred on full86 "
        f"({base['weights']['by_input']['full86_contrast']['median']:.4f}), exact-S3 rest "
        f"({base['weights']['by_input']['exact_s3_schaefer200_rest']['median']:.4f}) and Schaefer-1000 "
        f"({base['weights']['by_input']['schaefer1000_task']['median']:.4f}); full per-input weight tables for "
        f"every candidate stack, including all seven original inputs, are in the aggregate JSON and notebook.</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>4. Diffusion block score: is the old dilution still there?</h3>')
    diff_add = cands["stack8_record_plus_diffusion"]
    out.append(
        f"<p><strong>{e(v['diffusion_finding'])}</strong> The earlier raw-edge concatenation (7 task blocks at "
        "Schaefer-1000 plus 64,620 native Glasser diffusion edges in one ridge) dropped to median r = 0.4835 "
        "on 954 subjects (exp11/exp12). Here the diffusion block is a separately learned training-fold ridge score "
        "used as one stack input, not raw edges.</p>"
    )
    out.append(
        f"<p>Diffusion availability: {diff_sens['n_subjects_with_diffusion']}/960 record subjects; "
        f"{diff_sens['n_subjects_missing_diffusion']} missing rows are median-imputed per edge inside each outer "
        f"training fold only. Sensitivity on the 954 observed subjects: {e(diff_sens['imputation'])} "
        f"The 954-subject paired Δr (diffusion add minus record) is "
        f"{fdelta(diff_sens['paired_delta_r_diffusion_add_minus_record_on_954']['median'])} "
        f"[{fdelta(diff_sens['paired_delta_r_diffusion_add_minus_record_on_954']['ci95'][0])}, "
        f"{fdelta(diff_sens['paired_delta_r_diffusion_add_minus_record_on_954']['ci95'][1])}], "
        f"{diff_sens['paired_delta_r_diffusion_add_minus_record_on_954']['n_reps_diffusion_better']}/20 improved.</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>5. Correlation of each new block score with the task score</h3>')
    out.append(
        "<p>Pearson correlation across the 960 out-of-fold predictions in each of the 20 fresh seeds; "
        "table shows the median correlation across seeds. Primary task score = same-fold Schaefer-1000 task ridge "
        "score (the task baseline). Other columns show correlations with the 86-contrast score, the exact-S3 rest "
        "score and the full seven-input record stack.</p>"
    )
    crow = []
    for b, label in [("thickness", "Fixed thickness"), ("area", "Fixed area"), ("myelin", "Fixed myelin"),
                     ("subcortical", "Subcortical volumes"), ("diffusion", "Diffusion block")]:
        x = bcorr[b]
        crow.append([
            e(label),
            f"{x['vs_task_baseline_schaefer1000']['median']:.4f} [{x['vs_task_baseline_schaefer1000']['q25']:.4f}, {x['vs_task_baseline_schaefer1000']['q75']:.4f}]",
            f"{x['vs_full86_contrast']['median']:.4f}",
            f"{x['vs_exact_s3_rest']['median']:.4f}",
            f"{x['vs_record7_stack']['median']:.4f}",
        ])
    out.append(table(["Block score", "r with task baseline (median [Q25, Q75])",
                      "r with full86", "r with exact rest", "r with record7 stack"], crow))
    out.append(
        "<p>These correlations are descriptive; they show whether a block mostly repeats the task score or "
        "carries separate variance. None of the blocks is identical to the task score.</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>Record decision</h3>')
    out.append(f"<p><strong>Record set: {'YES' if rd['record_set'] else 'NO'}</strong>. {e(rd['rule_used'])}</p>")
    out.append(f"<p><strong>Record line after exp21:</strong> {e(rd['record_line_after'])}</p>")
    out.append(f"<p><strong>What was found:</strong> {e(v['plain_answer'])}</p>")
    out.append("</div>")

    out.append("<h4>Caveats</h4><ul class=\"plain\">")
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append("</ul>")
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp21_blocks_results.json</code> '
        '(also <code>experiments/results/exp21_blocks_results.json</code>). Contains aggregate metrics, '
        'paired comparisons, weights, correlations and split-design summaries only; no subject rows, subject IDs, '
        'raw data or credentials.</p>'
    )
    out.append(END)
    return "\n".join(out)


def update_hero(page: str, data: dict) -> str:
    rd = data["record_decision"]
    cands = data["candidate_stacks"]
    if rd["record_set"]:
        key = rd["best_candidate_key"]
        s = cands[key]["summary"]
        p = cands[key]["paired_vs_record"]
        sentence = (
            f"Experiment 21 rebuilt the Glasser-360 structural blocks with the fixed parcel map and tested each "
            f"structural block and the diffusion connectome block score on top of the 0.6802 record: the best "
            f"addition ({key}) gives median r = {s['r']['median']:.4f} "
            f"[95% CI {s['r']['ci95_low']:.4f}–{s['r']['ci95_high']:.4f}], paired Δr = "
            f"{p['median_delta_r_b_minus_a']:+.4f} [{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}], "
            f"{p['n_reps_b_better_r']}/20 improved; the record line is updated. Uses one cohort "
            f"(HCP Young Adult, n=960); no cross-cohort claim."
        )
    else:
        sentence = (
            "Experiment 21 rebuilt the Glasser-360 structural blocks (thickness, area, myelin, subcortical volumes) "
            "with the fixed parcel map and tested each structural block and the diffusion connectome block score on "
            "top of the 0.6802 record: no block or block set beats the record with a paired fresh-seed interval "
            "excluding zero; record line unchanged at 0.6802. Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim."
        )
    page = re.sub(r"\s*" + re.escape(MISSION_START) + ".*?" + re.escape(MISSION_END), "", page, flags=re.S)
    m = re.search(r'(<div class="mission">\s*<p>.*?)(</p>)', page, flags=re.S)
    if m:
        insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
        page = page[: m.end(1)] + insert + page[m.end(1):]
    page = re.sub(re.escape(STAT_START) + ".*?" + re.escape(STAT_END) + r"\n?", "", page, flags=re.S)
    if rd["record_set"]:
        key = rd["best_candidate_key"]
        s = cands[key]["summary"]
        p = cands[key]["paired_vs_record"]
        boot = data["bootstrap_by_model"][key]["stratified_by_split_design"]
        page = page.replace(
            '<div class="stat"><div class="num">0.6802</div><div class="lab">Record line · Exp 20 exact-S3 rest swap',
            '<div class="stat"><div class="num">0.6802</div><div class="lab">Previous record · Exp 20 exact-S3 rest swap',
            1,
        )
        card = (
            f"{STAT_START}\n"
            f'        <div class="stat"><div class="num">{s["r"]["median"]:.4f}</div>'
            f'<div class="lab">Record line · Exp 21 {e(key)} · median r '
            f'(95% CI {s["r"]["ci95_low"]:.4f}–{s["r"]["ci95_high"]:.4f}) · paired Δr vs exp20 record '
            f'{p["median_delta_r_b_minus_a"]:+.4f} [{p["delta_r_ci95"][0]:+.4f}, {p["delta_r_ci95"][1]:+.4f}] · '
            f'{p["n_reps_b_better_r"]}/20 improved · outer-fold bootstrap 95% CI '
            f'{boot["ci95_low"]:.4f}–{boot["ci95_high"]:.4f} · one cohort (HCP Young Adult, n=960)</div></div>\n'
            f"        {STAT_END}\n"
        )
        page = page.replace('<div class="stats">', '<div class="stats">\n' + card, 1)
    return page


def main():
    data = json.loads((RES / "exp21_blocks_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    anchor = "<!-- EXP20RA_LOG_START -->"
    if anchor in page:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    elif "</main>" in page:
        page = page.replace("</main>", section + "\n</main>", 1)
    else:
        raise RuntimeError("cannot find insertion anchor in site page")
    page = update_hero(page, data)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section), "record_set", data["record_decision"]["record_set"])


if __name__ == "__main__":
    main()
