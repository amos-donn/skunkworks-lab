"""Insert Experiment 16 multi-atlas scale-stacking section into site/public/index.html (idempotent)."""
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

START = "<!-- EXP16MA_LOG_START -->"
END = "<!-- EXP16MA_LOG_END -->"
HERO_START = "<!-- EXP16MA_HERO_START -->"
HERO_END = "<!-- EXP16MA_HERO_END -->"
STATS_START = "<!-- EXP16MA_STATS_START -->"
STATS_END = "<!-- EXP16MA_STATS_END -->"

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


def strip_block(page: str) -> str:
    return re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)


def e(x) -> str:
    return html.escape(str(x), quote=True)


def fmt_ci(r) -> str:
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_interval(ci) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def paired_cells(p, pl) -> list[str]:
    out = [
        f"{p['median_delta_r_b_minus_a']:+.4f}", fmt_interval(p["delta_r_ci95"]),
        f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
        f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}",
        f"{pl['median_delta_r_b_minus_a']:+.4f}", fmt_interval(pl["delta_r_ci95"]),
        f"{pl['n_reps_b_better_r']}/{pl['n_paired_reps']}",
        f"{pl['median_delta_r2_b_minus_a']:+.4f}", f"{pl['median_delta_mae_b_minus_a']:+.3f}",
    ]
    return out


def verdict_html(data: dict) -> str:
    v = data.get("verdict") or {}
    b = data["beat_summary"]
    parts = []
    if v.get("plain_answer"):
        parts.append(f"<p><strong>Plain answer.</strong> {e(v['plain_answer'])}</p>")
    if v.get("weights_plain"):
        parts.append(f"<p><strong>Stack weights and consistent nonzero scales.</strong> {e(v['weights_plain'])}</p>")
    parts.append(
        "<p><strong>Does anything beat 0.6526 with an interval excluding zero?</strong> "
        f"Five scales + rest: {'yes' if b['five_scales_plus_rest_beats_0_6526_interval_excludes_zero'] else 'no'}. "
        f"Five scales + 86-contrast score + rest: {'yes' if b['five_scales_plus_full86_plus_rest_beats_0_6526_interval_excludes_zero'] else 'no'}. "
        f"Does the 86-contrast score add on top of the five scales + rest? "
        f"{'yes' if b['full86_adds_on_top_of_five_scales_plus_rest'] else 'no'}.</p>"
    )
    for key, label in [("worth_another_pass", "Is another pass worth it?"), ("owner_needs", "Needs from the owner")]:
        if v.get(key):
            parts.append(f"<p><strong>{e(label)}</strong> {e(v[key])}</p>")
    return "".join(parts)


def build_section(data: dict) -> str:
    proto = data["protocol"]
    models = data["models"]
    p_stack = data["paired_vs_exp14_stack"]
    p_lean = data["paired_vs_exp14_nested_lean"]
    weights = data["weights_across_outer_folds"]
    val = data["validation"]
    beat = data["beat_summary"]
    w6 = weights["nnls_five_scales_plus_rest"]
    w7 = weights["nnls_five_scales_plus_full86_plus_rest"]
    out = []
    out.append(START + "\n")
    out.append("<h3>Experiment 16 — Stacking the five Schaefer atlas scales plus the rest block</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult · n=960 · '
        '20 original family-batch-grouped 10-fold split designs · Target CogTotalComp_AgeAdj · '
        'Aggregate-only JSON</p>'
    )
    out.append(
        '<p><strong>Question.</strong> The five Schaefer task scales from Experiment 11 (100, 200, 400, 600 and 1000 parcels) '
        'each score about r = 0.60–0.644 alone. Nobody had stacked them. Rebuild the per-scale task scores on the same 960 rows '
        'with the same covariates, learn a non-negative least-squares (NNLS) stack of the five scale scores plus the rest block '
        'on inner folds only (nested), and pair it against the exp14 task + rest stack (0.6526) and the nested lean task score (0.6487). '
        'Then repeat the stack with the 86-contrast ridge score added to see whether the richest task set carries anything on top of the scales.</p>'
    )
    out.append('<div class="cols"><div class="box"><h3>Protocol</h3><ul class="plain">')
    out.append(
        '<li><strong>Rows, target and folds:</strong> same 960 all-7-task-complete HCP Young Adult subjects, target and covariates as '
        'Experiments 11–15. 20 original exp13/exp14 family-batch-grouped split designs '
        f'(seeds {data["meta"]["split_seeds_base"]}+1000·r; 10 folds each; 200 outer folds). Fresh split seeds were not rerun.</li>'
    )
    out.append(
        '<li><strong>Rebuilt per-scale task scores:</strong> for each Schaefer 7-network atlas (100, 200, 400, 600, 1000; 998 populated '
        'parcels at 1000), 7 task blocks are row-z-scored within each subject and concatenated (700, 1,400, 2,800, 4,200 and 6,986 features). '
        'Inside each outer fold, age, sex and seven task motions are residualised from features and target on outer-training rows only, '
        'columns are standardised, and ridge α is chosen by inner 4-fold subject-unique CV on the exp11 grid 0.01–100,000. '
        'Same protocol and seeds as exp11.</li>'
    )
    out.append(
        '<li><strong>Rest block and 86-contrast score:</strong> rest is the exp8/exp12 Glasser-360 rest FC block '
        f'({proto["rest_edges"]:,} edges, row-z per subject), same folds, covariates and inner α tuning as exp14. '
        f'The 86-contrast score is the exp13 all-contrast matrix ({proto["n_features_full_contrast_matrix"]:,} features), '
        'same folds, covariates and inner α tuning as exp13–15.</li>'
    )
    out.append(
        '<li><strong>Nested NNLS stack:</strong> for each outer fold, every base score gives inner-OOF predictions on outer-training rows '
        'and outer-test predictions from fits on the full outer-training fold. NNLS with non-negative weights and a free intercept is '
        'learned on the inner-OOF scores and target of outer-training rows only, then applied to outer-test scores. '
        'Stack 1 (6 inputs): five scale scores + rest block. Stack 2 (7 inputs): five scale scores + rest block + 86-contrast score '
        '(six task scores plus rest). The outer-test fold never enters scaling, α tuning, stack weights or the intercept.</li>'
    )
    out.append(
        '<li><strong>No motion_rest and aggregate only:</strong> covariates stay age, sex and seven task motions; no motion_rest was used. '
        'Results contain split-level metrics, paired deltas and per-fold weights only; no subject rows, IDs, raw features or credentials.</li>'
    )
    out.append('</ul></div><div class="box"><h3>What the paired tests say</h3><ul class="plain">')
    s_ref = models["exp14_stack_reference"]["summary"]
    s_lean = models["exp14_nested_lean_reference"]["summary"]
    s6 = models["nnls_five_scales_plus_rest"]["summary"]
    s7 = models["nnls_five_scales_plus_full86_plus_rest"]["summary"]
    p6 = p_stack["nnls_five_scales_plus_rest"]
    p7 = p_stack["nnls_five_scales_plus_full86_plus_rest"]
    pl6 = p_lean["nnls_five_scales_plus_rest"]
    pl7 = p_lean["nnls_five_scales_plus_full86_plus_rest"]
    padd = data["paired_stack_full86_added_minus_five_scales_plus_rest"]
    out.append(
        f'<li><strong>Targets:</strong> exp14 task + rest stack r = {fmt_ci(s_ref["r"])}, R² = {s_ref["r2"]["median"]:.4f}, '
        f'MAE = {s_ref["mae"]["median"]:.2f}; exp14 nested lean r = {fmt_ci(s_lean["r"])}, R² = {s_lean["r2"]["median"]:.4f}, '
        f'MAE = {s_lean["mae"]["median"]:.2f}.</li>'
    )
    out.append(
        f'<li><strong>Five scales + rest (6 inputs):</strong> median r = {fmt_ci(s6["r"])}, R² = {s6["r2"]["median"]:.4f}, '
        f'MAE = {s6["mae"]["median"]:.2f}. Versus 0.6526 stack: Δr = {p6["median_delta_r_b_minus_a"]:+.4f} '
        f'{fmt_interval(p6["delta_r_ci95"])}, improved {p6["n_reps_b_better_r"]}/20, ΔR² = {p6["median_delta_r2_b_minus_a"]:+.4f}, '
        f'ΔMAE = {p6["median_delta_mae_b_minus_a"]:+.3f}. Versus 0.6487 nested lean: Δr = {pl6["median_delta_r_b_minus_a"]:+.4f} '
        f'{fmt_interval(pl6["delta_r_ci95"])}, improved {pl6["n_reps_b_better_r"]}/20, ΔR² = {pl6["median_delta_r2_b_minus_a"]:+.4f}, '
        f'ΔMAE = {pl6["median_delta_mae_b_minus_a"]:+.3f}. '
        f'Beats 0.6526 with an interval excluding zero? <strong>{"yes" if beat["five_scales_plus_rest_beats_0_6526_interval_excludes_zero"] else "no"}</strong>.</li>'
    )
    out.append(
        f'<li><strong>Five scales + 86-contrast score + rest (7 inputs):</strong> median r = {fmt_ci(s7["r"])}, '
        f'R² = {s7["r2"]["median"]:.4f}, MAE = {s7["mae"]["median"]:.2f}. Versus 0.6526 stack: '
        f'Δr = {p7["median_delta_r_b_minus_a"]:+.4f} {fmt_interval(p7["delta_r_ci95"])}, improved {p7["n_reps_b_better_r"]}/20, '
        f'ΔR² = {p7["median_delta_r2_b_minus_a"]:+.4f}, ΔMAE = {p7["median_delta_mae_b_minus_a"]:+.3f}. '
        f'Versus 0.6487 nested lean: Δr = {pl7["median_delta_r_b_minus_a"]:+.4f} {fmt_interval(pl7["delta_r_ci95"])}, '
        f'improved {pl7["n_reps_b_better_r"]}/20, ΔR² = {pl7["median_delta_r2_b_minus_a"]:+.4f}, '
        f'ΔMAE = {pl7["median_delta_mae_b_minus_a"]:+.3f}. '
        f'Beats 0.6526 with an interval excluding zero? <strong>{"yes" if beat["five_scales_plus_full86_plus_rest_beats_0_6526_interval_excludes_zero"] else "no"}</strong>.</li>'
    )
    out.append(
        f'<li><strong>Does the 86-contrast score add on top of the scales?</strong> Stack 2 minus Stack 1: '
        f'Δr = {padd["median_delta_r_b_minus_a"]:+.4f} {fmt_interval(padd["delta_r_ci95"])}, '
        f'improved {padd["n_reps_b_better_r"]}/20, ΔR² = {padd["median_delta_r2_b_minus_a"]:+.4f}, '
        f'ΔMAE = {padd["median_delta_mae_b_minus_a"]:+.3f}.</li>'
    )
    out.append(
        '<li><strong>Single cohort:</strong> all intervals are paired split-design intervals over 20 family-batch-grouped folds of the same '
        '960 subjects, not subject-sampling or external-validation intervals. No cross-cohort or record claim.</li>'
    )
    out.append('</ul></div></div>')

    out.append('<div class="box"><h3>Plain answer and whether another pass is worth it</h3>' + verdict_html(data) + '</div>')

    out.append('<h3>1. Rebuilt scores and stacks (n=960, original 20 split designs)</h3>')
    out.append(
        '<p class="note">Per-scale scores are rebuilt on the same 960 rows and folds as exp11; rest matches exp14 and the 86-contrast '
        'score matches exp15 exactly (validation box below). 95% CIs are 2.5–97.5 percentiles across the 20 split designs.</p>'
    )
    hdr = ["Model", "Inputs", "r [95% CI]", "R²", "MAE", "Formula high/low", "Empirical high/low"]
    rows = []
    order = ["exp14_stack_reference", "exp14_nested_lean_reference", "scale100_task_score", "scale200_task_score",
             "scale400_task_score", "scale600_task_score", "scale1000_task_score", "rest_block_score",
             "full86_contrast_score", "nnls_five_scales_plus_rest", "nnls_five_scales_plus_full86_plus_rest"]
    for m in order:
        s = models[m]["summary"]
        inp = INPUT_SHORT.get(m, f"{s['n_features']} inputs")
        rows.append(html_row([
            inp, fmt_ci(s["r"]), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
            f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
        ], f"<strong>{e(LABELS[m])}</strong>"))
    out.append(html_table(hdr, rows, numeric_from=2))

    out.append('<h4>Paired comparisons against the two exp14 references</h4>')
    out.append(
        '<p class="note">All deltas are model minus reference over the same 20 split designs; ΔMAE negative means lower error than '
        'the reference. 95% ranges are 2.5–97.5 percentiles across split designs. "Improved" counts split designs with higher r than '
        'the reference.</p>'
    )
    hdr_p = ["Model", "vs 0.6526 stack Δr", "95% interval", "Improved", "ΔR²", "ΔMAE",
             "vs 0.6487 lean Δr", "95% interval", "Improved", "ΔR²", "ΔMAE"]
    rows_p = []
    order_p = ["scale100_task_score", "scale200_task_score", "scale400_task_score", "scale600_task_score",
               "scale1000_task_score", "rest_block_score", "full86_contrast_score",
               "nnls_five_scales_plus_rest", "nnls_five_scales_plus_full86_plus_rest"]
    for m in order_p:
        rows_p.append(html_row(paired_cells(p_stack[m], p_lean[m]), f"<strong>{e(LABELS[m])}</strong>"))
    out.append(html_table(hdr_p, rows_p, numeric_from=1))

    out.append('<h3>2. Median stack weights per scale across outer folds</h3>')
    out.append(
        '<p class="note">NNLS weights (non-negative) across all 200 outer folds. IQR is the 25th–75th percentile across folds. '
        'Weights are on the score scale; predictions are weight × score plus intercept. A scale has a consistent nonzero weight if '
        'its weight is &gt; 0 in at least 90% of folds and its median weight is at least 0.01.</p>'
    )
    hdr_w = ["Input", "Stack 1 median [IQR]", "Stack 1 nonzero folds", "Stack 1 weight ≥ 0.01",
             "Stack 2 median [IQR]", "Stack 2 nonzero folds", "Stack 2 weight ≥ 0.01"]
    rows_w = []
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
        ca = cell(a)
        cb = cell(b)
        rows_w.append(html_row(ca + cb, f"<strong>{e(INPUTS_LABELS[inp])}</strong>"))
    out.append(html_table(hdr_w, rows_w, numeric_from=1))
    out.append(
        f'<p class="note">Stack 1 intercept median {w6["intercept"]["median"]:.2f} (IQR {w6["intercept"]["q25"]:.2f} to {w6["intercept"]["q75"]:.2f}); '
        f'sum of weights median {w6["sum_weights"]["median"]:.3f}. Stack 2 intercept median {w7["intercept"]["median"]:.2f} '
        f'(IQR {w7["intercept"]["q25"]:.2f} to {w7["intercept"]["q75"]:.2f}); sum of weights median {w7["sum_weights"]["median"]:.3f}. '
        f'Consistent nonzero scales: Stack 1 — {", ".join(w6["consistent_nonzero_scales"]) or "none"}; '
        f'Stack 2 — {", ".join(w7["consistent_nonzero_scales"]) or "none"}.</p>'
    )
    out.append(
        '<p class="note">Median inner-selected ridge alphas across 200 outer folds: Schaefer-100/200/400 1,000; Schaefer-600 1,000 (range '
        '1,000–10,000); Schaefer-1000 1,000 (range 1,000–10,000); rest 100,000; 86-contrast score 10,000 (range 100–10,000).</p>'
    )

    out.append('<div class="box"><h3>3. Rebuild validation against exp11, exp14 and exp15</h3><ul class="plain">')
    ex = val["scale_scores_vs_exp11"]
    max_r = max(v["max_abs_r_diff_vs_exp11"] for v in ex.values())
    max_r2 = max(v["max_abs_r2_diff_vs_exp11"] for v in ex.values())
    max_mae = max(v["max_abs_mae_diff_vs_exp11"] for v in ex.values())
    max_alpha = max(v["max_abs_alpha_diff_vs_exp11"] for v in ex.values())
    f86 = val["full86_score_vs_exp15"]
    out.append(
        f'<li><strong>Shared design check:</strong> Schaefer-1000 rebuilt design versus exp13 selected-7 matrix max |Δ| = '
        f'{val["design_check_schaefer1000_vs_exp13_selected7_max_abs"]:.8f}.</li>'
    )
    out.append(
        f'<li><strong>Per-scale rebuilds versus exp11:</strong> across all five scales and 20 split designs, max |Δr| = {max_r:.6f}, '
        f'max |ΔR²| = {max_r2:.6f}, max |ΔMAE| = {max_mae:.6f}, max |Δalpha| = {max_alpha:.6f}. '
        'Rebuilt medians: ' + ", ".join(f"Schaefer-{r} {ex['schaefer'+str(r)]['rebuilt_median_r']:.4f}" for r in [100, 200, 400, 600, 1000]) + '.</li>'
    )
    out.append(
        f'<li><strong>86-contrast score versus exp15 reference:</strong> max |Δr| = {f86["max_abs_r_diff"]:.6f}, '
        f'max |ΔR²| = {f86["max_abs_r2_diff"]:.6f}, max |ΔMAE| = {f86["max_abs_mae_diff"]:.6f}, '
        f'max |Δalpha| = {f86["max_abs_alpha_diff"]:.6f}.</li>'
    )
    out.append(
        f'<li><strong>Rest block alpha:</strong> max |Δalpha| versus exp14 = {val["rest_alpha_max_abs_diff_vs_exp14"]:.6f}; '
        f'versus exp15 = {val["rest_alpha_max_abs_diff_vs_exp15"]:.6f}. Reference medians from exp14 parts: '
        f'stack {val["exp14_reference_replicates"]["exp14_stack_median_r"]:.4f}, nested lean '
        f'{val["exp14_reference_replicates"]["exp14_nested_lean_median_r"]:.4f}.</li>'
    )
    out.append('</ul></div>')

    out.append('<div class="box"><h3>4. Caveats and what remains unconfirmed</h3><ul class="plain">')
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append('</ul></div>')
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp16_multiatlas_results.json</code>. Contains split-level metrics, paired split-design '
        'summaries, per-fold NNLS weights and alpha summaries only; no subject rows, subject IDs, raw data or credentials.</p>'
    )
    out.append(END + "\n")
    return "".join(out)


def exp16_hero_sentence(data: dict) -> str:
    m = data["models"]
    ps = data["paired_vs_exp14_stack"]
    pl = data["paired_vs_exp14_nested_lean"]
    s6 = m["nnls_five_scales_plus_rest"]["summary"]
    s7 = m["nnls_five_scales_plus_full86_plus_rest"]["summary"]
    p6 = ps["nnls_five_scales_plus_rest"]
    p7 = ps["nnls_five_scales_plus_full86_plus_rest"]
    l7 = pl["nnls_five_scales_plus_full86_plus_rest"]
    if data["beat_summary"]["five_scales_plus_full86_plus_rest_beats_0_6526_interval_excludes_zero"]:
        middle = (
            f"Adding the 86-contrast ridge score as a sixth task score gives median r = {s7['r']['median']:.4f} "
            f"[{s7['r']['ci95_low']:.4f}, {s7['r']['ci95_high']:.4f}], Δr {p7['median_delta_r_b_minus_a']:+.4f} "
            f"[{p7['delta_r_ci95'][0]:+.4f}, {p7['delta_r_ci95'][1]:+.4f}] vs the exp14 stack and "
            f"{l7['median_delta_r_b_minus_a']:+.4f} [{l7['delta_r_ci95'][0]:+.4f}, {l7['delta_r_ci95'][1]:+.4f}] vs nested lean "
            f"({p7['n_reps_b_better_r']}/20 improved for both); this needs fresh-seed and external validation before any record decision."
        )
    else:
        middle = (
            f"Adding the 86-contrast ridge score gives median r = {s7['r']['median']:.4f}, not above the 0.6526 stack with an interval excluding zero."
        )
    return (
        HERO_START
        + f" Experiment 16 rebuilt the five Schaefer task scale scores (100–1000 parcels) and stacked them with the rest block: "
        f"median r = {s6['r']['median']:.4f}, not above the exp14 0.6526 stack (Δr {p6['median_delta_r_b_minus_a']:+.4f} "
        f"[{p6['delta_r_ci95'][0]:+.4f}, {p6['delta_r_ci95'][1]:+.4f}], {p6['n_reps_b_better_r']}/20 improved). "
        + middle
        + HERO_END
    )


def update_hero(page: str, data: dict) -> str:
    m = re.search(r'(<div class="mission">\s*)(<p>.*?</p>)(\s*</div>)', page, flags=re.S)
    if m:
        para = m.group(2)
        sentence = exp16_hero_sentence(data)
        pat = re.compile(re.escape(HERO_START) + ".*?" + re.escape(HERO_END), flags=re.S)
        if pat.search(para):
            para = pat.sub(sentence, para, count=1)
        elif "These are single-cohort HCP Young Adult estimates" in para:
            para = para.replace("These are single-cohort HCP Young Adult estimates", sentence + " These are single-cohort HCP Young Adult estimates", 1)
        else:
            para = para[:-4] + " " + sentence + "</p>"
        page = page[:m.start()] + m.group(1) + para + m.group(3) + page[m.end():]
    else:
        raise RuntimeError("mission paragraph not found")

    m6 = data["models"]["nnls_five_scales_plus_rest"]["summary"]
    m7 = data["models"]["nnls_five_scales_plus_full86_plus_rest"]["summary"]
    p6 = data["paired_vs_exp14_stack"]["nnls_five_scales_plus_rest"]
    p7 = data["paired_vs_exp14_stack"]["nnls_five_scales_plus_full86_plus_rest"]
    l7 = data["paired_vs_exp14_nested_lean"]["nnls_five_scales_plus_full86_plus_rest"]
    stats = (
        STATS_START + "\n"
        f'        <div class="stat"><div class="num">{m6["r"]["median"]:.4f}</div><div class="lab">Exp 16 five Schaefer scales + rest stack · '
        f'median r [{m6["r"]["ci95_low"]:.4f}, {m6["r"]["ci95_high"]:.4f}] · vs exp14 stack 0.6526 Δr '
        f'{p6["median_delta_r_b_minus_a"]:+.4f} [{p6["delta_r_ci95"][0]:+.4f}, {p6["delta_r_ci95"][1]:+.4f}], '
        f'{p6["n_reps_b_better_r"]}/20 · does not beat 0.6526 with interval excluding zero</div></div>\n'
        f'        <div class="stat"><div class="num">{m7["r"]["median"]:.4f}</div><div class="lab">Exp 16 five scales + 86-contrast score + rest stack · '
        f'median r [{m7["r"]["ci95_low"]:.4f}, {m7["r"]["ci95_high"]:.4f}] · vs exp14 stack Δr '
        f'{p7["median_delta_r_b_minus_a"]:+.4f} [{p7["delta_r_ci95"][0]:+.4f}, {p7["delta_r_ci95"][1]:+.4f}], '
        f'{p7["n_reps_b_better_r"]}/20 · vs nested lean Δr {l7["median_delta_r_b_minus_a"]:+.4f} '
        f'[{l7["delta_r_ci95"][0]:+.4f}, {l7["delta_r_ci95"][1]:+.4f}], {l7["n_reps_b_better_r"]}/20 · needs fresh-seed and external validation</div></div>\n'
        "        " + STATS_END
    )
    pat_s = re.compile(re.escape(STATS_START) + ".*?" + re.escape(STATS_END), flags=re.S)
    if pat_s.search(page):
        page = pat_s.sub(stats, page, count=1)
    elif "<!-- EXP15NL_STATS_END -->" in page:
        page = page.replace("<!-- EXP15NL_STATS_END -->", "<!-- EXP15NL_STATS_END -->\n" + stats, 1)
    else:
        page = page.replace('<div class="stats">', '<div class="stats">\n' + stats, 1)
    return page


def main():
    data = json.loads((RES / "exp16_multiatlas_results.json").read_text())
    page = SITE.read_text()
    page = strip_block(page)
    page = update_hero(page, data)
    section = build_section(data)
    anchors = ["<!-- EXP15NL_LOG_START -->", "<!-- EXP14N_LOG_START -->", "<!-- EXP13C_LOG_START -->", "<!-- EXP12BS_LOG_START -->", "<!-- EXP10_LOG_START -->"]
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
