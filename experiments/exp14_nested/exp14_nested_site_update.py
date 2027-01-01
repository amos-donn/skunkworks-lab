"""Insert Experiment 14 nested-validation section into site/public/index.html (idempotent)."""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
sys.path.insert(0, str(ROOT / "experiments" / "exp11_hcp"))
from exp11_report_common import html_row, html_table  # noqa: E402

START = "<!-- EXP14N_LOG_START -->"
END = "<!-- EXP14N_LOG_END -->"


def strip_block(page: str) -> str:
    return re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)


def e(x) -> str:
    return html.escape(str(x), quote=True)


def fmt_ci(r) -> str:
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def pct(x) -> str:
    return f"{100.0 * x:.1f}%"


def paired_cells(p) -> list[str]:
    if not p:
        return ["—"] * 5
    ci = p["delta_r_ci95"]
    return [
        f"{p['median_delta_r_b_minus_a']:+.4f}",
        f"[{ci[0]:+.4f}, {ci[1]:+.4f}]",
        f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
        f"{p['median_delta_r2_b_minus_a']:+.4f}",
        f"{p['median_delta_mae_b_minus_a']:+.3f}",
    ]


def feat_label(split: str, key: str, m: dict) -> str:
    if key == "nested_lean":
        meta = m["meta"]
        return f"median {meta['n_features_median']:,} (range {meta['n_features_per_fold']['min']:,}–{meta['n_features_per_fold']['max']:,})"
    if key == "nnls_nested_lean_plus_rest":
        meta = m["meta"]
        return f"2 scores: nested lean (median {meta['n_features_nested_lean_median']:,}) + rest block ({meta['n_features_rest_edges']:,} edges)"
    return f"{m['summary']['n_features']:,}"


def verdict_html(data: dict) -> str:
    v = data.get("verdict")
    if not v:
        return ""
    parts = []
    for key in ["headline", "where_the_honest_number_lands", "selection_optimism", "record_line", "owner_needs"]:
        if v.get(key):
            parts.append(f"<p><strong>{e(label_for(key))}</strong> {e(v[key])}</p>")
    return "".join(parts)


def label_for(key: str) -> str:
    return {
        "headline": "Plain answer.",
        "where_the_honest_number_lands": "Where the honest number lands.",
        "selection_optimism": "Was the exp13 post-selection figure selection optimism?",
        "record_line": "Number for the record line.",
        "owner_needs": "Needs from the owner.",
    }.get(key, key)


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
    out = []
    out.append(START + "\n")
    out.append("<h3>Experiment 14 — Nested validation of the lean contrast set at Schaefer-1000</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult · n=960 · '
        f'{proto["n_contrasts"]} contrasts × {proto["n_parcels"]} parcels = {proto["n_features_full"]:,} features · '
        'Target CogTotalComp_AgeAdj · 20 original + 20 fresh family-batch-grouped 10-fold split designs · Aggregate-only JSON</p>'
    )
    out.append(
        '<p><strong>Question.</strong> Experiment 13 reported a lean ridge on 31 leave-one-contrast-out selected contrasts, '
        'but that selection used the same 20 split designs. Does the lean gain survive when the carrier rule '
        'is repeated inside each outer-training fold only, and does it repeat on 20 fresh split seeds? '
        'The exp13 post-selection figure is kept in the notebook only with its warning.</p>'
    )
    out.append('<div class="cols"><div class="box"><h3>Protocol</h3><ul class="plain">')
    out.append(
        '<li><strong>Nested selection (no test-fold leakage):</strong> inside each outer-training fold only, use inner 4-fold '
        'subject-unique CV. Fit the full 86-contrast ridge (own inner-selected alpha), then each leave-one-contrast-out model '
        '(remove its 998 features, own inner-selected alpha), and compare inner-OOF r on the outer-training rows. Keep a contrast '
        'if removing it lowers inner-OOF r (Δr removed − full &lt; 0). Fit the lean ridge on the selected contrasts using the same '
        'inner folds and outer-fold preprocessing, then score the held-out outer fold. Selection, scaling, covariate fitting and '
        'alpha tuning never see the outer test fold.</li>'
    )
    out.append(
        f'<li><strong>Baseline:</strong> the exp11 seven selected contrasts (6,986 features) recomputed on the same rows and folds. '
        f'Original baseline check against exp13: max |Δr| = {data["validation_vs_exp13"]["max_abs_r_diff_original_baseline_vs_exp13"]:.6f}; '
        f'median r = {orig["models"]["baseline_exp11_7"]["summary"]["r"]["median"]:.4f} (reference 0.6444).</li>'
    )
    out.append(
        f'<li><strong>Fresh splits:</strong> 20 new family-batch-grouped 10-fold split designs, seeds {meta["split_seeds_fresh_base"]} + 1000·r '
        f'(r = 0–19), disjoint from the exp11–13 seeds {meta["split_seeds_original_base"]} + 1000·r. '
        'Same 960 subjects, rows, target and covariates; fresh partitions test split-design variability, not new subjects or external replication.</li>'
    )
    out.append(
        '<li><strong>Stack:</strong> if the nested estimate holds above baseline, an NNLS stack of the nested-lean task ridge OOF score '
        'and a rest-only ridge score on the exp8/exp12 Glasser-360 rest block (64,620 edges, row-z-scored per subject), with free intercept; '
        'stack weights and intercept are learned on inner-OOF scores inside each outer-training fold only. Same covariates as exp11–13 '
        '(age, sex, 7 task motions); <strong>no motion_rest</strong>, and the covariate question is not rerun.</li>'
    )
    out.append(
        '<li><strong>Selection instability:</strong> the 31 exp13 contrasts are tracked across all 400 outer folds (200 original + 200 fresh); '
        'all 86 contrasts are counted too. Aggregate only; no subject rows, IDs, raw features or credentials.</li>'
    )
    out.append('</ul></div><div class="box"><h3>What the paired tests say</h3><ul class="plain">')
    for split, label in [("original", "Original 20 exp13 split designs"), ("fresh", "Fresh 20 split designs")]:
        d = data[split]
        b = d["models"]["baseline_exp11_7"]["summary"]
        n = d["models"]["nested_lean"]["summary"]
        p = d["paired"]["nested_lean_vs_baseline_exp11_7"]
        out.append(
            f'<li><strong>{e(label)}:</strong> baseline r = {fmt_ci(b["r"])}; nested-lean r = {fmt_ci(n["r"])}, '
            f'R² = {n["r2"]["median"]:.4f}, MAE = {n["mae"]["median"]:.2f}; vs same-fold baseline '
            f'Δr = {p["median_delta_r_b_minus_a"]:+.4f} [{p["delta_r_ci95"][0]:+.4f}, {p["delta_r_ci95"][1]:+.4f}], '
            f'ΔR² = {p["median_delta_r2_b_minus_a"]:+.4f}, ΔMAE = {p["median_delta_mae_b_minus_a"]:+.3f}, '
            f'improved {p["n_reps_b_better_r"]}/{p["n_paired_reps"]}.</li>'
        )
    out.append(
        f'<li><strong>Selection instability:</strong> across 400 nested outer folds, median contrasts selected per fold = '
        f'{orig["models"]["nested_lean"]["meta"]["n_selected_contrasts"]["median"]:.0f} (original) and '
        f'{fresh["models"]["nested_lean"]["meta"]["n_selected_contrasts"]["median"]:.0f} (fresh). Of the 31 exp13 carriers, '
        f'{inst["carriers_picked_zero_combined"]} are never picked in 400 folds, {inst["carriers_picked_lt_25pct_combined"]} are picked in fewer than 25%, '
        f'and {inst["carriers_picked_ge_90pct_combined"]} are picked in at least 90%. Median pick rate of the 31 carriers = '
        f'{pct(inst["carrier_pick_fraction_combined"]["median"])} (range {pct(inst["carrier_pick_fraction_combined"]["min"])}–'
        f'{pct(inst["carrier_pick_fraction_combined"]["max"])}).</li>'
    )
    if show_stack:
        ps = data["original"]["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"]
        psf = data["fresh"]["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"]
        so = data["original"]["models"]["nnls_nested_lean_plus_rest"]
        w = so["stack_weights_summary"]
        out.append(
            f'<li><strong>NNLS stack vs nested-lean alone:</strong> original Δr = {ps["median_delta_r_b_minus_a"]:+.4f} '
            f'[{ps["delta_r_ci95"][0]:+.4f}, {ps["delta_r_ci95"][1]:+.4f}], improved {ps["n_reps_b_better_r"]}/20; '
            f'fresh Δr = {psf["median_delta_r_b_minus_a"]:+.4f} [{psf["delta_r_ci95"][0]:+.4f}, {psf["delta_r_ci95"][1]:+.4f}], '
            f'improved {psf["n_reps_b_better_r"]}/20. Original median weights: nested-lean task score '
            f'{w["nested_lean_task_score"]["median"]:+.4f}, rest block {w["rest_block_ridge_score"]["median"]:+.4f}, '
            f'intercept {w["intercept"]["median"]:+.3f}.</li>'
        )
    out.append(
        '<li><strong>Single cohort:</strong> these are single-cohort HCP Young Adult estimates over split designs of the same 960 subjects; '
        'no cross-cohort or record claim.</li>'
    )
    out.append('</ul></div></div>')

    # Verdict box.
    vh = verdict_html(data)
    if vh:
        out.append('<div class="box"><h3>Honest answer and record-line number</h3>' + vh + '</div>')

    # Table 1: side by side nested lean vs baseline.
    out.append('<h3>1. Nested lean vs same-fold baseline, original and fresh splits side by side</h3>')
    out.append(
        '<p class="note">All deltas are paired over the 20 split designs within each split set. ΔR² and ΔMAE are nested lean minus baseline '
        '(negative ΔMAE = lower error). 95% ranges are 2.5–97.5 percentiles across the 20 split designs. '
        'The nested-lean feature count varies by fold because the selection is redone inside every outer-training fold.</p>'
    )
    hdr = ["Split set", "Model", "Features", "r [95% CI]", "R²", "MAE", "Formula high/low", "Empirical high/low",
           "Δr vs baseline", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    rows = []
    for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
        d = data[split]
        for key, label in [("baseline_exp11_7", "Exp11 7-contrast baseline"),
                           ("nested_lean", "Nested lean ridge (selection inside outer-training fold only)")]:
            m = d["models"][key]
            s = m["summary"]
            if key == "baseline_exp11_7":
                pc = ["—"] * 5
            else:
                pc = paired_cells(d["paired"]["nested_lean_vs_baseline_exp11_7"])
            cells = [
                feat_label(split, key, m), fmt_ci(s["r"]), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
                f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
            ] + pc
            first = f"<strong>{e(sname)}</strong><br><strong>{e(label)}</strong>"
            rows.append(html_row(cells, first))
    out.append(html_table(hdr, rows, numeric_from=2))

    out.append('<h4>Paired nested-lean minus baseline summary</h4>')
    hdr_p = ["Split set", "n paired", "Baseline median r", "Nested-lean median r", "Δr", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    rows_p = []
    for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
        p = side["paired_nested_lean_vs_baseline"][split]
        rows_p.append(html_row([
            str(p["n_paired_reps"]), f"{p['median_r_a']:.4f}", f"{p['median_r_b']:.4f}",
            f"{p['median_delta_r_b_minus_a']:+.4f}",
            f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
            f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
            f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}",
        ], f"<strong>{e(sname)}</strong>"))
    out.append(html_table(hdr_p, rows_p, numeric_from=1))

    # Table 2: stack.
    if show_stack:
        out.append('<h3>2. NNLS stack of nested-lean task score with the rest block (conditional follow-up)</h3>')
        out.append(
            '<p class="note">NNLS stack of the nested-lean task ridge OOF score and the rest-only ridge score on the exp8/exp12 Glasser-360 '
            'rest block (64,620 edges, row-z-scored per subject), free intercept; weights and intercept learned on inner-OOF scores inside '
            'each outer-training fold only. Deltas are paired stack minus nested-lean alone over the 20 split designs. Same covariates '
            '(age, sex, 7 task motions); motion_rest is not used.</p>'
        )
        hdr_s = ["Split set", "Model", "Features", "r [95% CI]", "R²", "MAE", "Formula high/low", "Empirical high/low",
                 "Δr vs nested lean", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
        rows_s = []
        for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
            d = data[split]
            for key, label in [("nested_lean", "Nested lean ridge alone"),
                               ("nnls_nested_lean_plus_rest", "NNLS stack: nested lean + rest block")]:
                m = d["models"][key]
                s = m["summary"]
                if key == "nested_lean":
                    pc = ["—"] * 5
                else:
                    pc = paired_cells(d["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"])
                cells = [
                    feat_label(split, key, m), fmt_ci(s["r"]), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
                    f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
                ] + pc
                first = f"<strong>{e(sname)}</strong><br><strong>{e(label)}</strong>"
                rows_s.append(html_row(cells, first))
        out.append(html_table(hdr_s, rows_s, numeric_from=2))
        hdr_w = ["Split set", "Task score weight median (mean, nonzero)", "Rest block weight median (mean, nonzero)", "Intercept median"]
        rows_w = []
        for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
            w = data[split]["models"]["nnls_nested_lean_plus_rest"]["stack_weights_summary"]
            rows_w.append(html_row([
                f"{w['nested_lean_task_score']['median']:+.4f} ({w['nested_lean_task_score']['mean']:+.4f}, {w['nested_lean_task_score']['frac_nonzero']:.3f})",
                f"{w['rest_block_ridge_score']['median']:+.4f} ({w['rest_block_ridge_score']['mean']:+.4f}, {w['rest_block_ridge_score']['frac_nonzero']:.3f})",
                f"{w['intercept']['median']:+.3f}",
            ], f"<strong>{e(sname)}</strong>"))
        out.append(html_table(hdr_w, rows_w, numeric_from=1))
    else:
        out.append('<h3>2. NNLS stack not reported</h3>')
        out.append(
            '<p class="note">The nested-lean estimate did not hold above the same-fold baseline on the original split designs '
            '(condition not met), so the requested conditional stack is not presented as a result.</p>'
        )

    # Selection frequency table.
    out.append('<h3>3. How often each of the 31 exp13 carrier contrasts is picked by nested selection</h3>')
    out.append(
        f'<p class="note">Counts are outer folds in which a contrast survives the carrier rule inside that fold\'s training data. '
        f'There are 200 original folds (20 designs × 10 folds), 200 fresh folds and 400 combined. '
        f'Median contrasts selected per fold: original {orig["models"]["nested_lean"]["meta"]["n_selected_contrasts"]["median"]:.0f} '
        f'(range {orig["models"]["nested_lean"]["meta"]["n_selected_contrasts"]["min"]}–{orig["models"]["nested_lean"]["meta"]["n_selected_contrasts"]["max"]}), '
        f'fresh {fresh["models"]["nested_lean"]["meta"]["n_selected_contrasts"]["median"]:.0f} '
        f'(range {fresh["models"]["nested_lean"]["meta"]["n_selected_contrasts"]["min"]}–{fresh["models"]["nested_lean"]["meta"]["n_selected_contrasts"]["max"]}). '
        'Rows are sorted by combined pick rate. All 86 contrasts are in the JSON.</p>'
    )
    hdr_c = ["Contrast (task cope number name)", "Original picked", "Original pick rate", "Fresh picked", "Fresh pick rate",
             "Combined picked", "Combined pick rate"]
    rows_c = []
    for r in sel["exp13_carriers_table"]:
        label = f"{r['task']} cope{r['cope']} {r['name']}"
        rows_c.append(html_row([
            f"{r['picked_original']}/{r['picked_original_folds']}", pct(r["picked_original_fraction"]),
            f"{r['picked_fresh']}/{r['picked_fresh_folds']}", pct(r["picked_fresh_fraction"]),
            f"{r['picked_combined']}/{r['picked_combined_folds']}", pct(r["picked_combined_fraction"]),
        ], f"<strong>{e(label)}</strong>"))
    out.append(html_table(hdr_c, rows_c, numeric_from=1))
    out.append(
        f'<p class="note"><strong>Instability summary:</strong> {inst["carriers_picked_zero_combined"]}/31 exp13 carriers are never picked in any of the 400 folds; '
        f'{inst["carriers_picked_lt_25pct_combined"]}/31 are picked in fewer than 25% of folds; '
        f'{inst["carriers_picked_ge_75pct_combined"]}/31 in at least 75%; {inst["carriers_picked_ge_90pct_combined"]}/31 in at least 90%. '
        f'Median pick rate over the 31 carriers = {pct(inst["carrier_pick_fraction_combined"]["median"])} '
        f'(min {pct(inst["carrier_pick_fraction_combined"]["min"])}, max {pct(inst["carrier_pick_fraction_combined"]["max"])}, '
        f'q25 {pct(inst["carrier_pick_fraction_combined"]["q25"])}, q75 {pct(inst["carrier_pick_fraction_combined"]["q75"])}). '
        f'{inst["non_carriers_picked_more_than_some_carriers"]} of the 55 non-carrier contrasts are picked more often than the least-picked exp13 carrier.</p>'
    )
    out.append('<h4>Top 10 most-picked contrasts across 400 nested folds</h4>')
    hdr_t = ["Contrast", "Was an exp13 carrier?", "Original rate", "Fresh rate", "Combined rate"]
    rows_t = []
    for r in inst["top_10_most_picked"]:
        rows_t.append(html_row([
            "yes" if r["was_exp13_carrier"] else "no",
            pct(r["picked_original_fraction"]), pct(r["picked_fresh_fraction"]), pct(r["picked_combined_fraction"]),
        ], f"<strong>{e(r['label'])}</strong>"))
    out.append(html_table(hdr_t, rows_t, numeric_from=2))
    out.append('<h4>Least-picked 10 of the 31 exp13 carriers</h4>')
    hdr_u = ["Contrast", "Original rate", "Fresh rate", "Combined rate"]
    rows_u = []
    for r in inst["top_10_least_picked_exp13_carriers"]:
        rows_u.append(html_row([
            pct(r["picked_original_fraction"]), pct(r["picked_fresh_fraction"]), pct(r["picked_combined_fraction"]),
        ], f"<strong>{e(r['label'])}</strong>"))
    out.append(html_table(hdr_u, rows_u, numeric_from=1))

    # Alpha notes.
    out.append('<h3>4. Alpha and stack diagnostics</h3>')
    hdr_a = ["Split set", "Baseline alpha median (most common)", "Nested-lean alpha median (most common)", "Rest alpha median (most common)"]
    rows_a = []
    for split, sname in [("original", "Original 20 exp13 seeds"), ("fresh", "Fresh 20 seeds")]:
        d = data[split]
        ab = d["models"]["baseline_exp11_7"]["alpha_summary"]
        al = d["models"]["nested_lean"]["alpha_summary"]
        ar = d["models"]["nnls_nested_lean_plus_rest"]["rest_alpha_summary"]
        rows_a.append(html_row([
            f"{ab['median']:g} ({ab['most_common']:g}, {100*ab['most_common_fraction']:.0f}% of folds)",
            f"{al['median']:g} ({al['most_common']:g}, {100*al['most_common_fraction']:.0f}% of folds)",
            f"{ar['median']:g} ({ar['most_common']:g}, {100*ar['most_common_fraction']:.0f}% of folds)",
        ], f"<strong>{e(sname)}</strong>"))
    out.append(html_table(hdr_a, rows_a, numeric_from=0))
    out.append(
        '<p class="note">Alpha grid 0.01–100,000, tuned by inner 4-fold subject-unique CV inside each outer-training fold. '
        'Stack weights and intercept come from NNLS on inner-OOF scores; for the rest block score, covariates are residualised '
        'and features are standardized using outer-training rows only.</p>'
    )

    # Caveats.
    out.append('<div class="box"><h3>5. Caveats and what remains unconfirmed</h3><ul class="plain">')
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append('</ul></div>')
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp14_nested_results.json</code>. '
        'Contains split-level metrics, paired split-design summaries, selection counts for all 86 contrasts and stack weights only; '
        'no subject rows, subject IDs, raw data or credentials.</p>'
    )
    out.append(END + "\n")
    return "".join(out)


def main():
    data = json.loads((RES / "exp14_nested_results.json").read_text())
    page = SITE.read_text()
    page = strip_block(page)
    section = build_section(data)
    anchors = ["<!-- EXP13C_LOG_START -->", "<!-- EXP12BS_LOG_START -->", "<!-- EXP11T_LOG_START -->", "<!-- EXP10_LOG_START -->"]
    anchor = next((a for a in anchors if a in page), None)
    if anchor is None:
        if "</main>" in page:
            page = page.replace("</main>", section + "\n</main>", 1)
        else:
            page = page.rstrip() + "\n" + section
    else:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section))


if __name__ == "__main__":
    main()
