"""Insert Experiment 13 section into site/public/index.html (idempotent)."""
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

START = "<!-- EXP13C_LOG_START -->"
END = "<!-- EXP13C_LOG_END -->"


def strip_block(page: str) -> str:
    return re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)


def e(x) -> str:
    return html.escape(str(x), quote=True)


def fmt_ci(r) -> str:
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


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


def sig_sentence(data: dict) -> str:
    pe = data["paired_intervals_excluding_zero"]
    main = [x for x in pe["main_comparisons"] if "lean" not in str(x.get("comparison", "")).lower()]
    incl = [x for x in pe.get("main_comparisons_including_zero", []) if "lean" not in str(x.get("comparison", "")).lower()]
    if not main:
        txt = "<strong>Paired intervals:</strong> no non-lean main paired 95% split-design interval excludes zero."
    else:
        parts = [f"{x['comparison']} ({x['direction']}, {x['median_delta_r']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}])" for x in main]
        txt = "<strong>Paired intervals excluding zero:</strong> " + "; ".join(parts) + "."
    if incl:
        txt += " Other main paired intervals include zero: " + "; ".join(
            f"{x['comparison']} ({x['median_delta_r']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}])" for x in incl
        ) + "."
    txt += (" The lean LOO-selected comparisons were post-selection on these same splits and are superseded by Experiment 14 "
            "nested validation; they are omitted from the site result here and the post-selection figure stays in the notebook only with its warning.")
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
    out = []
    out.append(START + "\n")
    out.append("<h3>Experiment 13 — All HCP task contrast (cope) maps at Schaefer-1000</h3>")
    out.append(
        '<div class="box"><p><strong>Correction (2027-01-01).</strong> The 31-contrast lean form was selected on the same 20 split designs, '
        'so its figure was post-selection and is not a site result. Experiment 14 nested validation superseded it: the honest nested lean '
        'estimate is r = 0.6487 (95% CI 0.6367–0.6603; baseline 0.6444; paired Δr +0.0065 [−0.0070, +0.0164], 15/20 improved). '
        'The post-selection figure and its warning remain in the notebook only.</p></div>'
    )
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult · n=960 (same rows as Experiment 11 all-task cohort) · '
        f'{fs["n_contrasts"]} contrasts × {fs["n_parcels"]} parcels = {fs["n_features"]:,} features · '
        'Target CogTotalComp_AgeAdj · 20 family-batch-grouped 10-fold split designs · Aggregate-only JSON</p>'
    )
    out.append(
        '<p><strong>Question.</strong> Experiment 11 fed one contrast per task family (7 blocks, 6,986 features). '
        'Does using all available HCP task contrast (cope) maps improve out-of-fold prediction of CogTotalComp_AgeAdj on the '
        'same 960 subjects, target, covariates and split designs, and what do the leaner forms retain?</p>'
    )
    out.append('<div class="cols"><div class="box"><h3>Protocol</h3><ul class="plain">')
    out.append(
        f'<li><strong>Feature set:</strong> the {fs["n_contrasts"]} available level-2 MSMAll cope maps across the 7 families — '
        f'WM copes 1–30, RELATIONAL 1–6, SOCIAL 1–6, MOTOR 1–26, LANGUAGE 1–6, EMOTION 1–6, GAMBLING 1–6 '
        f'({fs["task_cope_counts"]["wm"]}, {fs["task_cope_counts"]["relational"]}, {fs["task_cope_counts"]["social"]}, '
        f'{fs["task_cope_counts"]["motor"]}, {fs["task_cope_counts"]["language"]}, {fs["task_cope_counts"]["emotion"]}, '
        f'{fs["task_cope_counts"]["gambling"]} maps). Each map is averaged into Schaefer-1000 parcels (998 populated parcels) '
        f'and z-scored across parcels within each subject per contrast, giving {fs["n_features"]:,} features. '
        f'Row count n={fs["n_rows"]}; subjects with any missing contrast: {fs["missing"]["subjects_with_any_missing_contrast"]}; '
        f'total missing subject-contrast maps: {fs["missing"]["total_missing_subject_contrast_maps"]}; '
        f'selected 7 contrasts vs exp11 raw max abs diff: {fs["validation_vs_exp11"]["max_abs_diff_vs_exp11_raw_all7"]}. '
        'Contrast names below are exact Contrasts.txt labels in cope-number order; exact source is HCP level-2 '
        'tfMRI_&lt;TASK&gt;_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/cope&lt;c&gt;.feat/cope1.dtseries.nii cortical grayordinates.</li>'
    )
    out.append(
        '<li><strong>Models:</strong> (i) full all-contrast ridge, one shared alpha across all 85,828 features; '
        '(ii) one ridge per family over all contrasts in that family (7 family scores) then a non-negative least-squares stack with free intercept, weights learned on inner-OOF family scores inside each outer-training fold; '
        '(iii) lean form (a) drop contrasts that add nothing by leave-one-contrast-out on the full 86-contrast set (remove each contrast in turn, refit exact ridge, keep contrasts whose removal lowered median r; drop contrasts with removal Δr ≥ 0), then refit ridge on the selected subset. '
        'Same covariates as exp11 (age, sex, seven task motions), same outer folds/seeds, inner 4-fold subject-unique CV alpha tuning on grid 0.01–100,000, outer-training covariate residualisation and column standardisation. '
        'Outer-test subjects never enter scaling, covariate fits or tuning.</li>'
    )
    out.append(
        '<li><strong>No leakage:</strong> results are aggregate only; no subject rows, subject IDs, raw data or credentials are committed. '
        'The 86-contrast set is highly collinear because many maps are sign reversals or linear combinations of others; all are kept because the request was all available cope maps.</li>'
    )
    out.append('</ul></div><div class="box"><h3>What the paired tests say</h3><ul class="plain">')
    out.append(
        f'<li><strong>Baseline:</strong> exp11 7 selected contrasts recomputed on the same rows and folds: '
        f'r = {base["summary"]["r"]["median"]:.4f} [{base["summary"]["r"]["ci95_low"]:.4f}, {base["summary"]["r"]["ci95_high"]:.4f}] '
        f'(Experiment 11 reference 0.6444).</li>'
    )
    for key, label in [
        ("full_all_contrasts", "Full all-contrast ridge (85,828 features)"),
        ("family_nnls_stack", "Family-wise ridge + NNLS stack"),
        ("lean_loo_selected", f"Lean LOO-selected ridge ({models['lean_loo_selected']['meta']['n_contrasts_selected']} contrasts, {models['lean_loo_selected']['meta']['n_features']:,} features)"),
    ]:
        if key == "lean_loo_selected":
            out.append(
                '<li><strong>Lean LOO-selected ridge (31 contrasts, 30,938 features):</strong> post-selection on these same splits; '
                'superseded by Experiment 14 nested validation (nested lean r = 0.6487; baseline 0.6444; paired Δr +0.0065 '
                '[−0.0070, +0.0164], 15/20 improved). The post-selection figure and its warning are kept in the notebook only, not as a site result.</li>'
            )
            continue
        m = models[key]
        s = m["summary"]
        p = paired[key + "_vs_baseline_exp11_7"]
        out.append(
            f'<li><strong>{e(label)}:</strong> r = {fmt_ci(s["r"])}, R² = {s["r2"]["median"]:.4f}, MAE = {s["mae"]["median"]:.2f}, '
            f'formula high/low = {s["hi_lo_formula"]["median"]:.2f}%, empirical high/low = {s["hi_lo_empirical"]["median"]:.2f}%; '
            f'vs baseline Δr = {p["median_delta_r_b_minus_a"]:+.4f} [{p["delta_r_ci95"][0]:+.4f}, {p["delta_r_ci95"][1]:+.4f}], '
            f'ΔR² = {p["median_delta_r2_b_minus_a"]:+.4f}, ΔMAE = {p["median_delta_mae_b_minus_a"]:+.3f}, improved {p["n_reps_b_better_r"]}/{p["n_paired_reps"]}.</li>'
        )
    out.append('<li>' + sig_sentence(data) + '</li>')
    carry = loo["carrying_signal"]
    carry_names = "; ".join(f"{c['label']}" for c in sorted(carry, key=lambda x: (x["task"], x["cope"])))
    out.append(
        f'<li><strong>Contrasts carrying signal by leave-one-contrast-out (name, task cope number):</strong> {e(carry_names)}. '
        f'{len(carry)} of 86 contrasts carry point-estimate signal; {len(loo["dropped_adds_nothing"])} add nothing by the same rule. '
        'Full 86-contrast table with deltas, intervals and verdicts is below.</li>'
    )
    out.append(
        '<li><strong>Single cohort:</strong> these are single-cohort HCP Young Adult out-of-fold estimates; no cross-cohort or best-in-literature record claim.</li>'
    )
    out.append('</ul></div></div>')

    # Main models table.
    out.append('<h3>1. Main paired models (n=960, family-batch-grouped 10-fold, 20 split designs)</h3>')
    out.append(
        '<p class="note">All deltas are paired against the exp11 7-contrast baseline over the same 20 split designs. '
        'ΔR² and ΔMAE are model minus baseline; negative ΔMAE means lower error (better). 95% ranges are 2.5–97.5 percentiles across the 20 split designs. '
        'Formula high/low = 50 + degrees(arcsin(r))/π; empirical high/low = 100 × balanced high/low agreement at the training-fold target median. '
        'The lean model is post-selection (its contrast subset was chosen on these same splits).</p>'
    )
    hdr = ["Model", "Features", "r [95% CI]", "R²", "MAE", "Formula high/low", "Empirical high/low", "Δr", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    labels = {
        "baseline_exp11_7": "Exp11 7-contrast baseline (recomputed)",
        "full_all_contrasts": "Full all-contrast ridge (86 contrasts)",
        "family_nnls_stack": "Family-wise ridge + NNLS stack (7 families)",
        "lean_loo_selected": f"Lean LOO-selected ridge ({models['lean_loo_selected']['meta']['n_contrasts_selected']} contrasts)",
    }
    rows = []
    for key in ["baseline_exp11_7", "full_all_contrasts", "family_nnls_stack", "lean_loo_selected"]:
        s = models[key]["summary"]
        if key == "lean_loo_selected":
            cells = ["30,938", "superseded — see Experiment 14", "—", "—", "—", "—", "—", "—", "—", "—", "—"]
            rows.append(html_row(cells, f"<strong>{e(labels[key])}</strong>"))
            continue
        if key == "baseline_exp11_7":
            pc = ["—"] * 5
        else:
            pc = paired_cells(paired[key + "_vs_baseline_exp11_7"])
        cells = [
            f"{s['n_features']:,}", fmt_ci(s["r"]), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
            f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
        ] + pc
        rows.append(html_row(cells, f"<strong>{e(labels[key])}</strong>"))
    out.append(html_table(hdr, rows, numeric_from=1))

    # Family stack weights.
    st = models["family_nnls_stack"]
    out.append('<h4>Family NNLS stack: median weights over outer folds</h4>')
    hdr_w = ["Task family", "Median weight", "Mean weight", "Min", "Max", "Fraction nonzero"]
    rows_w = []
    for t in st["stack_weights_order"]:
        w = st["stack_weights_summary"][t]
        rows_w.append(html_row([f"{w['median']:+.4f}", f"{w['mean']:+.4f}", f"{w['min']:+.4f}", f"{w['max']:+.4f}", f"{w['frac_nonzero']:.3f}"], f"<strong>{e(t)}</strong>"))
    out.append(html_table(hdr_w, rows_w, numeric_from=1))
    out.append(
        f'<p class="note">Stack intercept median {st["stack_intercept_summary"]["median"]:+.3f}. '
        'Base family alphas (median): ' + "; ".join(
            f"{t} {st['base_alpha_summary'][t]['median']:g}" for t in st["stack_weights_order"]
        ) + '. Family ridge features use the same 86-contrast row-z matrix split by task family.</p>'
    )

    # LOO details.
    out.append('<h3>2. Leave-one-contrast-out on the full 86-contrast set</h3>')
    out.append(
        '<p class="note">For each contrast, its 998 features are removed and ridge is refitted on the remaining 85 contrasts with identical folds, covariates, preprocessing and inner alpha tuning. '
        'Δr is removed minus full (negative = contrast carries signal; positive = removal helps, so the contrast adds nothing). '
        '“Removed better” counts split designs where removing the contrast improved r. Verdict uses the pre-registered point rule (median Δr &lt; 0 carries signal); paired 95% intervals are reported as a sensitivity check and are nominal/unadjusted.</p>'
    )
    hdr_l = ["Contrast (task cope number name)", "r without", "Δr removed − full", "Δr 95% range", "Removed better", "ΔR²", "ΔMAE", "Verdict"]
    rows_l = []
    for r in loo["table_sorted_by_delta_removed_minus_full"]:
        verdict = "Carries signal" if r["carries_signal_by_point_rule"] else "Adds nothing"
        if r["interval_excludes_zero"]:
            verdict += " (CI excl. 0)"
        ci = r["delta_r_ci95"]
        cells = [
            f"{r['median_r_without']:.4f}",
            f"{r['delta_r_removed_minus_full']:+.4f}",
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}]",
            f"{r['n_reps_removed_better_r']}/20",
            f"{r['delta_r2_removed_minus_full']:+.4f}",
            f"{r['delta_mae_removed_minus_full']:+.3f}",
            verdict,
        ]
        first = f"<strong>{e(r['task'])} cope{r['cope']} {e(r['name'])}</strong>"
        rows_l.append(html_row(cells, first))
    out.append(html_table(hdr_l, rows_l, numeric_from=1))

    # Caveats.
    out.append('<div class="box"><h3>3. Caveats and what remains unconfirmed</h3><ul class="plain">')
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append('</ul></div>')
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp13_contrasts_results.json</code> '
        '(also <code>/exp13_contrasts_core.json</code>, <code>/exp13_contrasts_loo.json</code>, <code>/exp13_contrasts_lean.json</code>). '
        'Contains split-level metrics, paired split-design summaries, alpha/weight summaries and contrast metadata only; no subject rows, subject IDs, raw data or credentials.</p>'
    )
    out.append(END + "\n")
    return "".join(out)


def main():
    data = json.loads((RES / "exp13_contrasts_results.json").read_text())
    page = SITE.read_text()
    page = strip_block(page)
    section = build_section(data)
    anchors = ["<!-- EXP12BS_LOG_START -->", "<!-- EXP12_LOG_START -->", "<!-- EXP11T_LOG_START -->", "<!-- EXP10_LOG_START -->"]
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
