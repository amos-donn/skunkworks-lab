"""Insert the Experiment 24 gating + CPM section into the site."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP24GT_LOG_START -->"
END = "<!-- EXP24GT_LOG_END -->"
MISSION_START = "<!-- EXP24GT_MISSION_START -->"
MISSION_END = "<!-- EXP24GT_MISSION_END -->"
STAT_START = "<!-- EXP24GT_STAT_START -->"
STAT_END = "<!-- EXP24GT_STAT_END -->"
PREV_MISSION_END = "<!-- EXP23LG_MISSION_END -->"
PREV_STAT_END = "<!-- EXP23LG_STAT_END -->"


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


def fmt_r(m):
    r = m["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_m(m):
    return f"{m['median']:.4f}"


def fmt_p(p):
    if not p:
        return "—"
    return (
        f"{p['median_delta_r_first_minus_second']:+.4f} "
        f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]"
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
    key_rows = [
        ("stack7_exp20_recipe", "Recomputed stack7 (five scales + rest + 86-contrast)"),
        ("gating_local_experts", "Change 1: subject-similarity gated local experts"),
        ("cpm_node_strength_score", "Change 2: CPM node-strength score alone"),
        ("stack8_five_scales_rest_full86_cpm", "Stack8 (seven inputs + CPM node-strength input)"),
    ]
    gate = models["gating_local_experts"]["summary"]
    s8 = models["stack8_five_scales_rest_full86_cpm"]["summary"]
    cpm = models["cpm_node_strength_score"]["summary"]
    s7 = models["stack7_exp20_recipe"]["summary"]
    pg = pt["gating_minus_exp20_6802"]
    p8 = pt["stack8_minus_exp20_6802"]
    pc = pt["cpm_score_minus_exp20_6802"]
    p7 = pt["stack7_minus_exp20_6802"]

    out = [START]
    out.append("<h3>Experiment 24 — Subject-similarity gating and CPM node-strength input</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult n=960, exact exp20 cohort · '
        '20 fresh family-batch-grouped seeds (20270103 + 1000·r) · paired against 0.6802 · '
        + (f"Record updated to {rd['record_after']:.4f}" if rd["changed"] else "HCP record line unchanged at 0.6802")
        + " · Aggregate-only JSON</p>"
    )
    out.append(
        "<p><strong>Question.</strong> Test two changes to the model itself on the same 20 fresh seeds as the "
        "0.6802 seven-input stack: (1) subject-similarity gating, with local experts weighted toward training "
        "subjects in connectivity neighbourhoods, using the full stacked score plus the seven inputs, with "
        "neighbourhood width tuned on inner folds only; and (2) CPM-style edge selection at Schaefer-200 and "
        "Schaefer-400, positive and negative networks separately, cross-validated node strength added as one "
        "extra stack input. The record changes only if a fresh-seed paired 95% interval against 0.6802 is above zero.</p>"
    )

    out.append('<div class="box"><h3>1. Data, validation and protocol</h3>')
    out.append(
        "<p><strong>Cohort and splits:</strong> the exact 960-subject exp20/exp17 HCP Young Adult all-7-task-complete "
        "cohort, features and 20 fresh family-batch-grouped split designs (seeds 20270103 + 1000·r, r=0..19; 10 folds "
        "each; inner 4-fold subject-unique tuning inside each outer-training fold). Recomputed stack7 matches the "
        f"published exp20 0.6802 result on every seed (median r = {s7['r']['median']:.4f}; paired delta vs exp20 = "
        f"{fmt_p(p7)}, {p7['n_reps_first_better_r']}/20 seeds improved).</p>"
    )
    out.append(
        "<p><strong>Schaefer-400 rest extraction:</strong> no Schaefer-400 resting FC cache existed, so exact-S3 "
        "Schaefer-200 and Schaefer-400 resting edges were streamed for all 960 subjects from four cleaned MSMAll "
        "ICA-FIX runs (raw images not kept). Extracted Schaefer-200 edges reproduce the cached exp20 matrix: "
        f"raw max abs {pv.get('validation_200_raw_vs_exp20_max_abs')}; row-z max abs "
        f"{pv.get('validation_200_rowz_vs_exp20_max_abs')}; validation_ok = {pv.get('validation_ok')} "
        f"({pv.get('n')} subjects).</p>"
    )
    out.append(
        "<p><strong>Change 1 — subject-similarity gating:</strong> connectivity distance is mean squared row-z edge "
        "difference in exact-S3 Schaefer-200 resting FC (19,900 edges). "
        f"{wg['n_experts']} local weighted-ridge experts (free intercept, fixed ridge alpha {wg['ridge_alpha']:.1f}) "
        "have centres chosen deterministically by farthest-point sampling of training subjects (training medoid "
        "first). Expert weights are Gaussian in connectivity distance to each centre; a test subject's prediction is "
        "the similarity-gated average of expert predictions using its Gaussian distance to the centres. Features "
        "are the seven base stack inputs plus the full stack7 score (8 features). The neighbourhood width is chosen "
        f"from {len(wg['width_grid_multipliers'])} grid values (0.25–16× the median pairwise RMS edge difference) "
        "by inner 4-fold subject-unique CV inside each outer-training fold only; no outer-test target enters.</p>"
    )
    out.append(
        "<p><strong>Change 2 — CPM-style edge selection:</strong> resting FC at Schaefer-200 (19,900 edges) and "
        "Schaefer-400 (79,800 edges) is residualised on age, sex and seven task motions using training coefficients. "
        "Within each outer-training fold, positive and negative networks are selected separately by Pearson "
        "correlation with the residualised target at two-sided p&lt;0.01 (edge threshold fixed, not tuned). "
        "Per-subject node strength is the sum of selected residualised edges incident to each parcel, separately for "
        "200 positive, 200 negative, 400 positive and 400 negative networks (1,200 features, standardised on training "
        "rows). A ridge score on these node-strength features (inner 4-fold subject-unique alpha tuning) is one extra "
        "input to the stack (stack8). The outer-test CPM score selects edges on outer-training rows only; the "
        "outer-training OOF CPM score used to tune alpha and fit the stack re-selects edges inside each inner fold on "
        "inner-training rows only.</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>2. Results on the 20 fresh seeds</h3>')
    rows = []
    for key, lab in key_rows:
        sm = models[key]["summary"]
        rr = sm["r"]
        rows.append([
            e(lab), f"{rr['median']:.4f}",
            f"[{rr['ci95_low']:.4f}, {rr['ci95_high']:.4f}]",
            f"{sm['r2']['median']:.4f}", f"{sm['mae']['median']:.3f}",
        ])
    out.append(table(["Model", "Median r", "95% CI (20 seeds)", "R² median", "MAE median (IQ pts)"], rows))
    out.append(
        f"<p><strong>Plain answer:</strong> {e(v['plain_answer'])}</p>"
    )
    out.append(
        f"<p><strong>Record line:</strong> {e(v['one_line'])} <strong>Honest ceiling:</strong> {e(v['honest_ceiling'])}</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>3. Paired fresh-seed comparisons against 0.6802</h3>')
    out.append(
        "<p>Δr and ΔR² and ΔMAE are first named config minus second named config, paired on the same 20 fresh seeds. "
        "Intervals are the 2.5th–97.5th percentiles of the 20 paired deltas. Seeds improved counts seeds where the "
        "first named config has higher r than the second.</p>"
    )
    pairs = [
        ("gating_minus_exp20_6802", "Gating local experts minus exp20 0.6802"),
        ("stack8_minus_exp20_6802", "Stack8 (+CPM input) minus exp20 0.6802"),
        ("cpm_score_minus_exp20_6802", "CPM score alone minus exp20 0.6802"),
        ("stack7_minus_exp20_6802", "Recomputed stack7 minus exp20 0.6802 (sanity)"),
        ("stack8_minus_gating", "Stack8 minus gating local experts"),
    ]
    prow = []
    for k, lab in pairs:
        p = pt[k]
        if not p:
            continue
        prow.append([
            e(lab), f"{p['median_delta_r_first_minus_second']:+.4f}",
            f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
            f"{p['n_reps_first_better_r']}/20",
            "yes" if p["interval_excludes_zero"] else "no",
            f"{p['median_delta_r2_first_minus_second']:+.4f}",
            f"{p['median_delta_mae_first_minus_second']:+.3f}",
        ])
    out.append(table(
        ["Comparison", "Median Δr", "Paired 95% interval", "Seeds improved", "Excludes zero", "ΔR² median", "ΔMAE median (IQ pts)"],
        prow,
    ))
    out.append("</div>")

    out.append('<div class="box"><h3>4. Weights, chosen width and CPM selection</h3>')
    out.append("<p><strong>Gating expert weights</strong> (standardised feature scale; median and mean over experts within fold, then summarised over 200 outer folds):</p>")
    grow = []
    for f in wg["feature_names"]:
        d = wg["expert_coef_median_by_feature"][f]
        dm = wg["expert_coef_mean_by_feature"][f]
        grow.append([
            e(f), f"{d['median']:.4f}", f"{d['mean']:.4f}",
            f"{d['q25']:.4f}–{d['q75']:.4f}", f"{dm['median']:.4f}",
        ])
    grow.append([
        "intercept", f"{wg['expert_intercept_median']['median']:.3f}",
        f"{wg['expert_intercept_median']['mean']:.3f}", "—", "—",
    ])
    out.append(table(["Gating feature", "Median expert coef", "Mean expert coef", "Q25–Q75 of median", "Median of mean coef"], grow))
    wcounts = wg["chosen_width_multiplier_counts"]
    wgrid = sorted(float(x) for x in wcounts.keys())
    n_folds = max(int(wg["n_outer_folds"]), 1)
    wrow = [[f"{m:g}×", f"{wg['chosen_width_multiplier']['median']:.2f}×" if i == 0 else "—",
             str(wcounts[str(m)]), f"{100.0 * wcounts[str(m)] / n_folds:.1f}%"]
            for i, m in enumerate(wgrid)]
    out.append("<p><strong>Chosen neighbourhood width</strong> (multiplier of median pairwise RMS edge difference; selected on inner folds only):</p>")
    out.append(table(["Width grid multiplier", "Median chosen multiplier", "Outer folds choosing width", "Share of 200 folds"], wrow))
    out.append(
        f"<p>Chosen width summary: median {wg['chosen_width_multiplier']['median']:.2f}× "
        f"(Q25–Q75 {wg['chosen_width_multiplier']['q25']:.2f}–{wg['chosen_width_multiplier']['q75']:.2f}; "
        f"min–max {wg['chosen_width_multiplier']['min']:.2f}–{wg['chosen_width_multiplier']['max']:.2f}×); "
        f"chosen h median {wg['chosen_width_h']['median']:.4f} "
        f"(Q25–Q75 {wg['chosen_width_h']['q25']:.4f}–{wg['chosen_width_h']['q75']:.4f}); "
        f"gate effective N median {wg['gate_effective_n_test']['median']:.1f} "
        f"(Q25–Q75 {wg['gate_effective_n_test']['q25']:.1f}–{wg['gate_effective_n_test']['q75']:.1f}); "
        f"max gate weight median {wg['gate_max_weight_test']['median']:.3f}.</p>"
    )
    out.append("<p><strong>Stack8 NNLS weights</strong> (200 outer folds; CPM input is the new one):</p>")
    w8row = []
    for inp in w8["inputs"]:
        d = w8["by_input"][inp]
        w8row.append([
            e(inp), f"{d['median']:.4f}", f"{d['mean']:.4f}", f"{d['q25']:.4f}–{d['q75']:.4f}",
            f"{d['fraction_nonzero']*100:.1f}%", f"{d['fraction_ge_0_05']*100:.1f}%",
            f"{d['fraction_ge_0_10']*100:.1f}%",
        ])
    w8row.append([
        "intercept", f"{w8['intercept']['median']:.3f}", f"{w8['intercept']['mean']:.3f}", "—", "—", "—", "—",
    ])
    out.append(table(["Stack8 input", "Median weight", "Mean", "Q25–Q75", "Nonzero", "≥0.05", "≥0.10"], w8row))
    out.append(
        f"<p><strong>CPM input:</strong> weight median {w8['by_input']['cpm_node_strength']['median']:.4f}, "
        f"mean {w8['by_input']['cpm_node_strength']['mean']:.4f}, nonzero in "
        f"{w8['by_input']['cpm_node_strength']['fraction_nonzero']*100:.1f}% of outer folds. "
        f"CPM node-strength features: {cd['n_node_strength_features']} (200 pos, 200 neg, 400 pos, 400 neg); "
        f"edge-selection p threshold two-sided {cd['edge_p_threshold_two_sided']}; inner edge selection: "
        f"{e(cd['inner_edge_selection'])}. CPM ridge alpha median {cd['ridge_alpha']['median']:.4g} "
        f"(Q25–Q75 {cd['ridge_alpha']['q25']:.4g}–{cd['ridge_alpha']['q75']:.4g}).</p>"
    )
    srow = []
    for k in ["schaefer200_positive", "schaefer200_negative", "schaefer400_positive", "schaefer400_negative"]:
        d = cd["selected_edges_outer"][k]
        srow.append([
            e(k.replace("_positive", " positive").replace("_negative", " negative")),
            f"{d['median']:.0f}", f"{d['mean']:.1f}",
            f"{d['q25']:.0f}–{d['q75']:.0f}", f"{d['min']:.0f}–{d['max']:.0f}",
        ])
    out.append("<p><strong>CPM selected edges per outer-training fold</strong> (outer-test score edges):</p>")
    out.append(table(["Network", "Median selected edges", "Mean", "Q25–Q75", "Min–max"], srow))
    out.append("</div>")

    out.append('<div class="box"><h3>5. Record decision and verdict</h3>')
    out.append(
        f"<p><strong>Record set: {'YES' if rd['changed'] else 'NO'}</strong>. Rule: {e(rd['rule'])} "
        f"Record line before {rd['record_before']:.4f}; after {rd['record_after']:.4f}. "
        f"Gating interval above zero: {rd['gating_interval_above_zero']} (excludes zero: {rd['gating_interval_excludes_zero']}). "
        f"Stack8 interval above zero: {rd['stack8_interval_above_zero']} (excludes zero: {rd['stack8_interval_excludes_zero']}). "
        f"Qualifying models: {e(rd['qualifying_models'])}; winner: {e(rd['winner'])}.</p>"
    )
    out.append(f"<p><strong>One-line verdict:</strong> {e(v['one_line'])}</p>")
    out.append(f"<p><strong>Honest ceiling:</strong> {e(v['honest_ceiling'])}</p>")
    out.append(f"<p><strong>Needs from the owner:</strong> {e(v['needs_from_owner'])}</p>")
    out.append("</div>")
    out.append("<h4>Caveats</h4><ul class=\"plain\">")
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append("</ul>")
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp24_gate_results.json</code> '
        '(also <code>experiments/results/exp24_gate_results.json</code>). Aggregate metrics, intervals, weights and '
        'protocol metadata only; no subject rows, subject IDs, raw images or credentials.</p>'
    )
    out.append(END)
    return "\n".join(out)


def update_hero(page: str, data: dict) -> str:
    rd = data["record_decision"]
    v = data["verdict"]
    pt = data["paired_tests"]
    g = data["models"]["gating_local_experts"]["summary"]["r"]
    s8 = data["models"]["stack8_five_scales_rest_full86_cpm"]["summary"]["r"]
    pg = pt["gating_minus_exp20_6802"]
    p8 = pt["stack8_minus_exp20_6802"]
    wg = data["weights"]["gating_expert_weights"]
    wcpm = data["weights"]["stack8_weights"]["by_input"]["cpm_node_strength"]
    sentence = (
        "Experiment 24 tested two model changes on the same 20 fresh seeds against the 0.6802 stack. "
        f"Subject-similarity gated local experts gave median r = {g['median']:.4f} [95% CI {g['ci95_low']:.4f}, "
        f"{g['ci95_high']:.4f}], paired Δr vs 0.6802 = {pg['median_delta_r_first_minus_second']:+.4f} "
        f"[{pg['delta_r_ci95'][0]:+.4f}, {pg['delta_r_ci95'][1]:+.4f}], {pg['n_reps_first_better_r']}/20 seeds improved; "
        f"chosen width median {wg['chosen_width_multiplier']['median']:.2f}×. "
        f"The CPM node-strength input (stack8) gave median r = {s8['median']:.4f} [95% CI {s8['ci95_low']:.4f}, "
        f"{s8['ci95_high']:.4f}], paired Δr vs 0.6802 = {p8['median_delta_r_first_minus_second']:+.4f} "
        f"[{p8['delta_r_ci95'][0]:+.4f}, {p8['delta_r_ci95'][1]:+.4f}], {p8['n_reps_first_better_r']}/20 seeds improved; "
        f"CPM input weight median {wcpm['median']:.4f}, nonzero {wcpm['fraction_nonzero']*100:.1f}% of folds. "
        + ("The record line moves to " + f"{rd['record_after']:.4f}." if rd["changed"]
           else "Neither paired interval is above zero, so the HCP record stays 0.6802.")
    )
    page = re.sub(re.escape(MISSION_START) + r".*?" + re.escape(MISSION_END) + r"\s*", "", page, flags=re.S)
    if PREV_MISSION_END in page:
        insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
        page = page.replace(PREV_MISSION_END, PREV_MISSION_END + insert, 1)
    else:
        m = re.search(r'(<div class="mission">\s*<p>.*?)(</p>)', page, flags=re.S)
        if m:
            insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
            page = page[: m.end(1)] + insert + page[m.end(1):]
    page = re.sub(re.escape(STAT_START) + r".*?" + re.escape(STAT_END) + r"\n?", "", page, flags=re.S)
    num = max(float(g["median"]), float(s8["median"]))
    card = (
        f"{STAT_START}\n"
        f'        <div class="stat"><div class="num">{num:.4f}</div>'
        f'<div class="lab">Exp 24 gating + CPM · HCP YA n=960 · gating median r {g["median"]:.4f} '
        f'(95% CI {g["ci95_low"]:.4f}–{g["ci95_high"]:.4f}); Δr vs 0.6802 {pg["median_delta_r_first_minus_second"]:+.4f} '
        f'[{pg["delta_r_ci95"][0]:+.4f}, {pg["delta_r_ci95"][1]:+.4f}] · stack8 (+CPM) median r {s8["median"]:.4f} '
        f'[{s8["ci95_low"]:.4f}–{s8["ci95_high"]:.4f}], Δr {p8["median_delta_r_first_minus_second"]:+.4f} '
        f'[{p8["delta_r_ci95"][0]:+.4f}, {p8["delta_r_ci95"][1]:+.4f}] · '
        f'{"record updated" if rd["changed"] else "not a record change; HCP record stays 0.6802"}</div></div>\n'
        f"        {STAT_END}\n"
    )
    if PREV_STAT_END in page:
        page = page.replace(PREV_STAT_END, PREV_STAT_END + "\n" + card, 1)
    elif "<!-- EXP20RA_STAT_END -->" in page:
        page = page.replace("<!-- EXP20RA_STAT_END -->", "<!-- EXP20RA_STAT_END -->\n" + card, 1)
    if rd["changed"]:
        new_card = (
            "<!-- EXP20RA_STAT_START -->\n"
            f'        <div class="stat"><div class="num">{rd["record_after"]:.4f}</div>'
            f'<div class="lab">Record line · Exp 24 gating + CPM · HCP Young Adult n=960 · '
            f'fresh-seed paired 95% interval vs 0.6802 above zero</div></div>\n'
            "        <!-- EXP20RA_STAT_END -->"
        )
        page = re.sub(
            re.escape("<!-- EXP20RA_STAT_START -->") + r".*?" + re.escape("<!-- EXP20RA_STAT_END -->"),
            new_card, page, count=1, flags=re.S,
        )
    return page


def main():
    data = json.loads((RES / "exp24_gate_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    anchor = "<!-- EXP23LG_LOG_START -->"
    if anchor in page:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    elif "</main>" in page:
        page = page.replace("</main>", section + "\n</main>", 1)
    else:
        raise RuntimeError("cannot find site insertion anchor")
    page = update_hero(page, data)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section))


if __name__ == "__main__":
    main()
