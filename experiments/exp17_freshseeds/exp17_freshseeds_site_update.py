"""Insert Experiment 17 fresh-seed validation section into site/public/index.html and set record if it holds."""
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

START = "<!-- EXP17FS_LOG_START -->"
END = "<!-- EXP17FS_LOG_END -->"
STATS_START = "<!-- EXP17FS_STATS_START -->"
STATS_END = "<!-- EXP17FS_STATS_END -->"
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


def strip_block(page: str) -> str:
    return re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)


def e(x) -> str:
    return html.escape(str(x), quote=True)


def fmt_ci(r) -> str:
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_interval(ci) -> str:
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
    w6 = data["weights_across_outer_folds"][STACK6]
    out = []
    out.append(START + "\n")
    out.append("<h3>Experiment 17 — Fresh-seed validation of the seven-input multi-atlas stack</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult · n=960 · '
        '20 fresh family-batch-grouped 10-fold split designs (seeds 20270103 + 1000·r; disjoint from exp11–16) · '
        'Target CogTotalComp_AgeAdj · Aggregate-only JSON</p>'
    )
    out.append(
        '<p><strong>Question.</strong> Experiment 16 found that a nested NNLS stack of the five Schaefer task scales + rest block + '
        '86-contrast ridge score reached median r = 0.6725 on the original 20 split seeds, beating the exp14 stack (0.6526). '
        'Does that hold on 20 new family-batch-grouped split seeds that played no part in Experiments 11–16? '
        'Report the seven-input stack against the same-fold task baseline and against the same-fold five-scale + rest stack, '
        'check weight stability, and bootstrap the outer fold predictions 1,000 times.</p>'
    )
    out.append('<div class="cols"><div class="box"><h3>Protocol</h3><ul class="plain">')
    sc = data["seed_disjointness"]
    out.append(
        f'<li><strong>Fresh seeds:</strong> 20 new family-batch-grouped 10-fold split seeds, base {sc["fresh17_seed_base"]} + 1000·r '
        f'({sc["fresh17_seeds"][0]}–{sc["fresh17_seeds"][-1]}), 10 folds each = 200 outer folds. Overlap with original exp11–13/15–16 seeds: '
        f'{sc["overlap_with_original"]}; overlap with exp14 fresh seeds: {sc["overlap_with_exp14_fresh"]}. '
        'Same 960 HCP Young Adult subjects, target and covariates (age, sex, seven task motions).</li>'
    )
    out.append(
        '<li><strong>Rebuilt base scores:</strong> five Schaefer 7-network task ridge scores (100, 200, 400, 600, 1000 parcels; 700, 1,400, '
        '2,800, 4,200, 6,986 features) rebuilt from exp11 raw matrices with the same row-z, covariates, outer-training residualisation '
        'and inner 4-fold alpha tuning. Rest is the exp8/exp12 Glasser-360 rest FC block (64,620 edges). The 86-contrast score is the '
        'exp13 all-contrast Schaefer-1000 matrix (85,828 features). Same protocol as exp11–16.</li>'
    )
    out.append(
        '<li><strong>Same-fold task baseline:</strong> the Schaefer-1000 all-7-task ridge score rebuilt from scratch on the fresh folds '
        '(exp11 baseline recipe; original-seed median r = 0.6444).</li>'
    )
    out.append(
        '<li><strong>Nested NNLS stacks:</strong> for each fresh outer fold, every base score gives inner-OOF predictions on outer-training '
        'rows and outer-test predictions from fits on the full outer-training fold. NNLS (non-negative weights, free intercept) is learned '
        'on inner-OOF scores inside the outer-training fold only, then applied to outer-test scores. Six-input stack = five scales + rest; '
        'seven-input stack = five scales + rest + 86-contrast score (six task scores plus rest). The outer test fold never enters scaling, '
        'alpha tuning, weights or intercept.</li>'
    )
    out.append(
        '<li><strong>Fold bootstrap:</strong> within each of the 20 fresh split designs, resample its 10 outer folds with replacement '
        '(10 draws per design; 200 folds per draw); pool predictions and targets and compute pooled OOF Pearson r. 1,000 draws, fixed '
        'RNG seed 20270103. Unstratified 200-fold and split-design median bootstraps are reported as sensitivity checks.</li>'
    )
    out.append(
        '<li><strong>No motion_rest and aggregate only:</strong> covariates stay age, sex and seven task motions; no motion_rest was used. '
        'Results contain split-level metrics, paired deltas, per-fold weights and bootstrap summaries only; no subject rows, IDs, raw features '
        'or credentials.</li>'
    )
    out.append('</ul></div><div class="box"><h3>What the fresh-seed checks say</h3><ul class="plain">')
    out.append(
        f'<li><strong>Fresh seeds (20 new split designs):</strong> task baseline r = {fmt_ci(r_base)}; five scales + rest stack '
        f'r = {fmt_ci(r6)}; seven-input stack r = {fmt_ci(r7)}, R² = {models[STACK7]["summary"]["r2"]["median"]:.4f}, '
        f'MAE = {models[STACK7]["summary"]["mae"]["median"]:.2f}.</li>'
    )
    out.append(
        f'<li><strong>Seven-input stack vs same-fold task baseline:</strong> Δr = {p_base["median_delta_r_b_minus_a"]:+.4f} '
        f'{fmt_interval(p_base["delta_r_ci95"])}, improved {p_base["n_reps_b_better_r"]}/20, '
        f'ΔR² = {p_base["median_delta_r2_b_minus_a"]:+.4f}, ΔMAE = {p_base["median_delta_mae_b_minus_a"]:+.3f}. '
        f'Interval excludes zero? <strong>{"yes" if p_base["beats_comparison_interval_excludes_zero"] else "no"}</strong>.</li>'
    )
    out.append(
        f'<li><strong>Seven-input stack vs fresh five-scale + rest stack:</strong> Δr = {p_six["median_delta_r_b_minus_a"]:+.4f} '
        f'{fmt_interval(p_six["delta_r_ci95"])}, improved {p_six["n_reps_b_better_r"]}/20, '
        f'ΔR² = {p_six["median_delta_r2_b_minus_a"]:+.4f}, ΔMAE = {p_six["median_delta_mae_b_minus_a"]:+.3f}. '
        f'Interval excludes zero? <strong>{"yes" if p_six["beats_comparison_interval_excludes_zero"] else "no"}</strong>.</li>'
    )
    out.append(
        f'<li><strong>Outer-fold bootstrap on fresh seven-input stack r:</strong> pooled OOF r = {sb["observed_pooled_r_all_folds"]:.4f}; '
        f'95% interval {bstrat["ci95"][0]:.4f}–{bstrat["ci95"][1]:.4f} (median {bstrat["median"]:.4f}; 1,000 stratified draws). '
        f'Sensitivity: unstratified 95% interval {bunstrat["ci95"][0]:.4f}–{bunstrat["ci95"][1]:.4f}; '
        f'split-design median bootstrap 95% interval {bsplit["ci95"][0]:.4f}–{bsplit["ci95"][1]:.4f}.</li>'
    )
    out.append(
        f'<li><strong>Weight pattern stable?</strong> Fresh consistent nonzero scales: '
        f'{", ".join(stab[STACK7]["fresh_consistent_nonzero_scales"]) or "none"}; exp16 original: '
        f'{", ".join(stab[STACK7]["original_exp16_consistent_nonzero_scales"]) or "none"}. '
        f'Same consistent nonzero scale set: {"yes" if stab[STACK7]["same_consistent_nonzero_scales"] else "no"}.</li>'
    )
    out.append(
        f'<li><strong>Record decision:</strong> {"record set to the fresh seven-input stack." if rec["record_set"] else "record not set; hero left unchanged."} '
        f'{e(rec["hero_action"])}</li>'
    )
    out.append('</ul></div></div>')

    out.append('<div class="box"><h3>Plain answer and record decision</h3>')
    out.append(f'<p><strong>Plain answer.</strong> {e(v["plain_answer"])}</p>')
    out.append(f'<p><strong>Record decision.</strong> {e(rec["record_line"])}</p>')
    out.append(f'<p><strong>Outer-fold bootstrap.</strong> {e(v["bootstrap_plain"])}</p>')
    out.append(f'<p><strong>Stack weights.</strong> {e(v["weights_plain"])}</p>')
    out.append(f'<p><strong>Needs from the owner.</strong> {e(v["owner_needs"])}</p>')
    out.append('</div>')

    out.append('<h3>1. Fresh scores and stacks (n=960, 20 fresh split designs)</h3>')
    out.append(
        '<p class="note">Every model is rebuilt on all 20 fresh family-batch-grouped split designs. 95% CIs are 2.5–97.5 percentiles '
        'across the 20 fresh split designs. The same-fold task baseline is the Schaefer-1000 7-task ridge score.</p>'
    )
    hdr = ["Model", "Inputs", "r [95% CI]", "R²", "MAE", "Formula high/low", "Empirical high/low"]
    rows = []
    order = [BASELINE_KEY, "scale100_task_score", "scale200_task_score", "scale400_task_score", "scale600_task_score",
             "rest_block_score", "full86_contrast_score", STACK6, STACK7]
    for m in order:
        s = models[m]["summary"]
        inp = "1 score (6,986 features)" if m == BASELINE_KEY else (
            "6 inputs" if m == STACK6 else ("7 inputs" if m == STACK7 else (
                "1 score (700 features)" if m == "scale100_task_score" else
                "1 score (1,400 features)" if m == "scale200_task_score" else
                "1 score (2,800 features)" if m == "scale400_task_score" else
                "1 score (4,200 features)" if m == "scale600_task_score" else
                "1 score (64,620 edges)" if m == "rest_block_score" else "1 score (85,828 features)")))
        rows.append(html_row([
            inp, fmt_ci(s["r"]), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
            f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
        ], f"<strong>{e(LABELS[m])}</strong>"))
    out.append(html_table(hdr, rows, numeric_from=2))

    out.append('<h3>2. Required fresh-seed comparisons side by side</h3>')
    out.append(
        '<p class="note">All deltas are model minus reference over the same 20 fresh split designs; ΔMAE negative means lower error '
        'than the reference. 95% ranges are paired intervals across split designs. Improved counts split designs with higher r than the reference.</p>'
    )
    hdr_p = ["Comparison", "Reference median r", "Stack median r", "Δr", "95% interval", "Improved", "ΔR²", "ΔMAE"]
    rows_p = []
    for label, p in [
        ("Seven-input stack vs same-fold task baseline", p_base),
        ("Seven-input stack vs five-scale + rest stack", p_six),
        ("Six-input five-scale + rest stack vs task baseline (context)", p6_base),
    ]:
        rows_p.append(html_row([
            f"{p['median_r_a']:.4f}", f"{p['median_r_b']:.4f}", f"{p['median_delta_r_b_minus_a']:+.4f}",
            fmt_interval(p["delta_r_ci95"]), f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
            f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}",
        ], f"<strong>{e(label)}</strong>"))
    out.append(html_table(hdr_p, rows_p, numeric_from=1))

    out.append('<h4>Original exp16 seeds and fresh exp17 seeds side by side</h4>')
    hdr_s = ["Comparison", "Seed set", "Reference median r", "Stack median r", "Δr", "95% interval", "Improved", "ΔR²", "ΔMAE"]
    rows_s = []
    for comp_label, o, f, ref_key in [
        ("Seven-input stack vs same-fold task baseline", obase, p_base, BASELINE_KEY),
        ("Seven-input stack vs five-scale + rest stack", osix, p_six, STACK6),
    ]:
        for set_label, p, orig_models in [
            ("Original exp16 seeds (20)", o, "orig"),
            ("Fresh exp17 seeds (20)", f, "fresh"),
        ]:
            rows_s.append(html_row([
                set_label, f"{p['median_r_a']:.4f}", f"{p['median_r_b']:.4f}",
                f"{p['median_delta_r_b_minus_a']:+.4f}", fmt_interval(p["delta_r_ci95"]),
                f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}", f"{p['median_delta_r2_b_minus_a']:+.4f}",
                f"{p['median_delta_mae_b_minus_a']:+.3f}",
            ], f"<strong>{e(comp_label)}</strong>"))
    out.append(html_table(hdr_s, rows_s, numeric_from=2))
    out.append(
        f'<p class="note">Original seed medians: task baseline {side["median_r"]["task_baseline"]["original_exp16"]:.4f}, '
        f'five-scale + rest {side["median_r"][STACK6]["original_exp16"]:.4f}, seven-input {side["median_r"][STACK7]["original_exp16"]:.4f}. '
        f'Fresh seed medians: task baseline {side["median_r"]["task_baseline"]["fresh_exp17"]:.4f}, '
        f'five-scale + rest {side["median_r"][STACK6]["fresh_exp17"]:.4f}, seven-input {side["median_r"][STACK7]["fresh_exp17"]:.4f}.</p>'
    )

    out.append('<h3>3. Fresh seven-input stack weights per input and stability</h3>')
    out.append(
        '<p class="note">NNLS weights across all 200 fresh outer folds. IQR is 25th–75th percentile across folds. A scale has a consistent '
        'nonzero weight if its weight is &gt; 0 in at least 90% of folds and its median weight is at least 0.01. Exp16 original weights are '
        'shown beside the fresh weights for stability.</p>'
    )
    hdr_w = ["Input", "Fresh median [IQR]", "Fresh nonzero folds", "Fresh weight ≥ 0.01",
             "Exp16 median", "Exp16 nonzero folds", "Median change"]
    rows_w = []
    for inp in ["schaefer100_task", "schaefer200_task", "schaefer400_task", "schaefer600_task", "schaefer1000_task", "rest_block", "full86_contrast"]:
        a = w7["by_input"][inp]
        srow = stab[STACK7]["by_input"][inp]
        rows_w.append(html_row([
            f"{a['median']:.4f} [{a['q25']:.4f}, {a['q75']:.4f}]",
            f"{a['n_nonzero']}/{a['n_folds']} ({100*a['fraction_nonzero']:.0f}%)",
            f"{a['n_weight_ge_0_01']}/{a['n_folds']}",
            f"{srow['original_exp16_median']:.4f}",
            f"{srow['original_exp16_n_nonzero']}/{srow['original_exp16_n_folds']} ({100*srow['original_exp16_fraction_nonzero']:.0f}%)",
            f"{srow['delta_median_fresh_minus_original']:+.4f}",
        ], f"<strong>{e(INPUTS_LABELS[inp])}</strong>"))
    out.append(html_table(hdr_w, rows_w, numeric_from=1))
    out.append(
        f'<p class="note">Fresh seven-input intercept median {w7["intercept"]["median"]:.2f} (IQR {w7["intercept"]["q25"]:.2f} to '
        f'{w7["intercept"]["q75"]:.2f}); sum of weights median {w7["sum_weights"]["median"]:.3f}. '
        f'Consistent nonzero scales — fresh: {", ".join(w7["consistent_nonzero_scales"]) or "none"}; '
        f'exp16 original: {", ".join(stab[STACK7]["original_exp16_consistent_nonzero_scales"]) or "none"}.</p>'
    )

    out.append('<h3>4. Outer-fold bootstrap and caveats</h3>')
    out.append(
        f'<p class="note"><strong>Outer-fold bootstrap (headline stability check):</strong> {e(bstrat["method"])} '
        f'Pooled OOF r on the actual 200 folds = {sb["observed_pooled_r_all_folds"]:.4f}; bootstrap median = {bstrat["median"]:.4f}; '
        f'95% interval = {bstrat["ci95"][0]:.4f}–{bstrat["ci95"][1]:.4f}. '
        f'Unstratified sensitivity: 95% interval {bunstrat["ci95"][0]:.4f}–{bunstrat["ci95"][1]:.4f}. '
        f'Split-design median bootstrap sensitivity: {bsplit["ci95"][0]:.4f}–{bsplit["ci95"][1]:.4f}.</p>'
    )
    out.append('<div class="box"><h3>Caveats and what remains unconfirmed</h3><ul class="plain">')
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append('</ul></div>')
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp17_freshseeds_results.json</code>. Contains split-level metrics, paired split-design '
        'summaries, per-fold NNLS weights, bootstrap summaries and alpha summaries only; no subject rows, subject IDs, raw data or credentials.</p>'
    )
    out.append(END + "\n")
    return "".join(out)


def build_record_mission(data: dict, exp14: dict, exp16: dict) -> str:
    so = exp14["original"]["models"]["nested_lean"]["summary"]
    st = exp14["original"]["models"]["nnls_nested_lean_plus_rest"]["summary"]
    pst = exp14["original"]["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"]
    m16 = exp16["models"]
    s16_6 = m16[STACK6]["summary"]
    s16_7 = m16[STACK7]["summary"]
    p16_7 = exp16["paired_vs_exp14_stack"][STACK7]
    models = data["models"]
    r7 = models[STACK7]["summary"]["r"]
    rb = models[BASELINE_KEY]["summary"]["r"]
    r6 = models[STACK6]["summary"]["r"]
    pb = data["paired"]["seven_vs_fresh_task_baseline"]
    ps = data["paired"]["seven_vs_fresh_five_scales_plus_rest"]
    bs = data["bootstrap"]["stratified_by_split_design"]
    return (
        '<p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. '
        'New owner target: median out-of-site r &gt;= 0.50 (published record 0.46); owner checkpoint: 65% high/low accuracy. '
        'Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, '
        'and scored on people the model has never seen. Owner cancelled site-harmonisation work after Experiment 4; '
        'Experiment 5 estimates the reliability ceiling and does not claim the 0.457 record is beaten. '
        'Experiments 8–12 scaled ridge and stacking to the full HCP Young Adult cohort, added task families, atlases, rest FC '
        'and non-task blocks, and kept family-batch-grouped folds as the headline. Experiment 13 mapped all 86 task contrasts. '
        f'Experiment 14 nested-validated the lean task score inside each training fold: nested lean r = {so["r"]["median"]:.4f} '
        f'(95% CI {so["r"]["ci95_low"]:.4f}–{so["r"]["ci95_high"]:.4f}); exp14 conditional stack with the rest block r = '
        f'{st["r"]["median"]:.4f} (Δr {pst["median_delta_r_b_minus_a"]:+.4f} [{pst["delta_r_ci95"][0]:+.4f}, {pst["delta_r_ci95"][1]:+.4f}] vs nested lean). '
        'The exp13 post-selection figure is not a result; it stays in the notebook only with its warning. '
        'Experiment 15 tested RBF kernel ridge, gradient boosting and a small MLP on the exp14 base scores and the 86-contrast '
        'ridge score against the 0.6526 stack: none beat it with a paired 95% interval excluding zero. '
        f'Experiment 16 rebuilt the five Schaefer task scales (100–1000 parcels) and stacked them with the rest block: r = '
        f'{s16_6["r"]["median"]:.4f}, not above 0.6526; adding the 86-contrast ridge score gave r = {s16_7["r"]["median"]:.4f} '
        f'[95% CI {s16_7["r"]["ci95_low"]:.4f}, {s16_7["r"]["ci95_high"]:.4f}], Δr {p16_7["median_delta_r_b_minus_a"]:+.4f} '
        f'[{p16_7["delta_r_ci95"][0]:+.4f}, {p16_7["delta_r_ci95"][1]:+.4f}] vs the exp14 stack, {p16_7["n_reps_b_better_r"]}/20 improved. '
        f'Experiment 17 repeated the seven-input stack on 20 fresh family-batch-grouped split seeds not used in exp11–16: median r = '
        f'{r7["median"]:.4f} (95% CI {r7["ci95_low"]:.4f}–{r7["ci95_high"]:.4f}; same-fold task baseline {rb["median"]:.4f}; '
        f'paired Δr {pb["median_delta_r_b_minus_a"]:+.4f} [{pb["delta_r_ci95"][0]:+.4f}, {pb["delta_r_ci95"][1]:+.4f}], '
        f'{pb["n_reps_b_better_r"]}/20 improved; outer-fold bootstrap 95% CI {bs["ci95"][0]:.4f}–{bs["ci95"][1]:.4f}). '
        f'The record line now uses this seven-input fresh-seed stack; it beats the fresh five-scale + rest stack ({r6["median"]:.4f}) '
        f'by Δr {ps["median_delta_r_b_minus_a"]:+.4f} [{ps["delta_r_ci95"][0]:+.4f}, {ps["delta_r_ci95"][1]:+.4f}], {ps["n_reps_b_better_r"]}/20 improved. '
        'This uses one cohort (HCP Young Adult, n=960); no cross-cohort claim.</p>'
    )


def update_record_hero(page: str, data: dict, exp14: dict, exp16: dict) -> str:
    if not data["record_decision"]["record_set"]:
        return page
    m = re.search(r'(<div class="mission">\s*)(<p>.*?</p>)(\s*</div>)', page, flags=re.S)
    if not m:
        raise RuntimeError("mission paragraph not found")
    para = build_record_mission(data, exp14, exp16)
    page = page[:m.start()] + m.group(1) + para + m.group(3) + page[m.end():]

    models = data["models"]
    r7 = models[STACK7]["summary"]["r"]
    rb = models[BASELINE_KEY]["summary"]["r"]
    r6 = models[STACK6]["summary"]["r"]
    pb = data["paired"]["seven_vs_fresh_task_baseline"]
    ps = data["paired"]["seven_vs_fresh_five_scales_plus_rest"]
    bs = data["bootstrap"]["stratified_by_split_design"]
    stats = (
        STATS_START + "\n"
        f'        <div class="stat"><div class="num">{r7["median"]:.4f}</div><div class="lab">Record line · Exp 17 seven-input nested stack on 20 fresh seeds · '
        f'median r (95% CI {r7["ci95_low"]:.4f}–{r7["ci95_high"]:.4f}) · same-fold task baseline {rb["median"]:.4f} (original exp11 0.6444) · '
        f'paired Δr {pb["median_delta_r_b_minus_a"]:+.4f} [{pb["delta_r_ci95"][0]:+.4f}, {pb["delta_r_ci95"][1]:+.4f}] · '
        f'{pb["n_reps_b_better_r"]}/20 improved · outer-fold bootstrap 95% CI {bs["ci95"][0]:.4f}–{bs["ci95"][1]:.4f} · one cohort (HCP Young Adult, n=960)</div></div>\n'
        f'        <div class="stat"><div class="num">{r7["median"]:.4f}</div><div class="lab">Exp 17 seven-input stack · vs fresh five-scale + rest stack {r6["median"]:.4f}: '
        f'Δr {ps["median_delta_r_b_minus_a"]:+.4f} [{ps["delta_r_ci95"][0]:+.4f}, {ps["delta_r_ci95"][1]:+.4f}], {ps["n_reps_b_better_r"]}/20 · '
        f'original exp16 seeds 0.6725 · fresh seeds 20270103 + 1000·r (disjoint from exp11–16)</div></div>\n'
        "        " + STATS_END
    )
    pat = re.compile(re.escape(STATS_START) + ".*?" + re.escape(STATS_END), flags=re.S)
    if pat.search(page):
        page = pat.sub(stats, page, count=1)
    else:
        page = page.replace('<div class="stats">', '<div class="stats">\n' + stats, 1)
    # Mark the old exp14 record line as previous so only one record line remains.
    page = page.replace("Record line · Exp 14 nested lean", "Previous record · Exp 14 nested lean")
    return page


def main():
    data = json.loads((RES / "exp17_freshseeds_results.json").read_text())
    exp14 = json.loads((RES / "exp14_nested_results.json").read_text())
    exp16 = json.loads((RES / "exp16_multiatlas_results.json").read_text())
    page = SITE.read_text()
    page = strip_block(page)
    page = re.sub(re.escape(STATS_START) + ".*?" + re.escape(STATS_END) + r"\n?", "", page, flags=re.S)
    page = update_record_hero(page, data, exp14, exp16)
    section = build_section(data)
    anchors = ["<!-- EXP16MA_LOG_START -->", "<!-- EXP15NL_LOG_START -->", "<!-- EXP14N_LOG_START -->", "<!-- EXP13C_LOG_START -->", "<!-- EXP12BS_LOG_START -->"]
    anchor = next((a for a in anchors if a in page), None)
    if anchor is None:
        page = page.replace("</main>", section + "\n</main>", 1)
    else:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section), "record_set", data["record_decision"]["record_set"])


if __name__ == "__main__":
    main()
