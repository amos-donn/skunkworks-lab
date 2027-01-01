"""Insert Experiment 15 nonlinear-model section into site/public/index.html (idempotent)."""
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

START = "<!-- EXP15NL_LOG_START -->"
END = "<!-- EXP15NL_LOG_END -->"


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


LABELS = {
    "exp14_stack_reference": "Exp14 NNLS stack: nested-lean task + rest block (target to beat)",
    "nested_lean_score_linear": "Linear nested-lean task score alone (reference)",
    "full86_ridge_score_linear": "Linear 86-contrast ridge score alone (reference)",
    "kernel_ridge_rbf_task_rest": "Kernel ridge RBF — task score + rest block",
    "gradient_boosting_task_rest": "Gradient boosting — task score + rest block",
    "mlp_task_rest": "Small MLP (2 hidden layers) — task score + rest block",
    "kernel_ridge_rbf_full86": "Kernel ridge RBF — 86-contrast ridge score alone",
    "gradient_boosting_full86": "Gradient boosting — 86-contrast ridge score alone",
    "mlp_full86": "Small MLP (2 hidden layers) — 86-contrast ridge score alone",
}
FEATURE_LABELS = {
    "exp14_stack_reference": "2 base scores",
    "nested_lean_score_linear": "1 task score",
    "full86_ridge_score_linear": "1 task score",
    "kernel_ridge_rbf_task_rest": "2 base scores",
    "gradient_boosting_task_rest": "2 base scores",
    "mlp_task_rest": "2 base scores",
    "kernel_ridge_rbf_full86": "1 task score",
    "gradient_boosting_full86": "1 task score",
    "mlp_full86": "1 task score",
}


def verdict_html(data: dict) -> str:
    v = data.get("verdict") or {}
    parts = []
    for key, label in [
        ("plain_answer", "Plain answer"),
        ("models_beating_stack", "Which models beat the linear stack?"),
        ("worth_another_pass", "Is another pass worth it?"),
        ("owner_needs", "Needs from the owner"),
    ]:
        if v.get(key):
            parts.append(f"<p><strong>{e(label)}.</strong> {e(v[key])}</p>")
    return "".join(parts)


def build_section(data: dict) -> str:
    proto = data["protocol"]
    models = data["models"]
    paired = data["paired_vs_exp14_stack"]
    beat = data["beat_summary"]
    hyper = data["hyperparameters"]
    val = data["validation_vs_exp14"]
    out = []
    out.append(START + "\n")
    out.append("<h3>Experiment 15 — Nonlinear models on the exp14 base scores</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult · n=960 · '
        '20 original family-batch-grouped 10-fold split designs · Target CogTotalComp_AgeAdj · '
        'Aggregate-only JSON</p>'
    )
    out.append(
        '<p><strong>Question.</strong> Linear stacking has run out of room. Does nonlinearity buy anything on the features '
        'we already have? Three models — RBF kernel ridge, gradient boosting and a small two-hidden-layer MLP — are tested '
        'on the exp14 base scores (nested-lean task score + rest-block ridge score) and on the 86-contrast ridge score alone. '
        'The number to beat is the exp14 nested-lean + rest NNLS stack, median r = 0.6526 on the original seeds.</p>'
    )
    out.append('<div class="cols"><div class="box"><h3>Protocol</h3><ul class="plain">')
    out.append(
        '<li><strong>Rows and target:</strong> same 960 HCP Young Adult subjects, target and covariates as Experiments 11–14. '
        f'20 original exp14 split designs (seeds {data["meta"]["split_seeds_base"]}+1000·r, 10 family-batch-grouped folds each). '
        'Fresh split seeds were not rerun; the target to beat is the exp14 original-seed stack.</li>'
    )
    out.append(
        '<li><strong>Base feature set (task score + rest block):</strong> concatenated exp14 base scores — '
        f'({proto["n_features_task_rest"]} columns) the nested-lean task ridge score (exp14 saved fold selections, exact ridge refit) '
        f'and the rest-block ridge score (Glasser-360 rest FC block, {proto["rest_edges"]:,} edges, row-z per subject; inner alpha tuning). '
        'For outer-training rows these are inner-OOF scores; for outer-test rows they are predictions from models fit on the full outer-training fold. '
        'This matches the exp14 stack inputs.</li>'
    )
    out.append(
        '<li><strong>Feature set (86-contrast ridge score alone):</strong> the full 86-contrast ridge score '
        f'({proto["n_features_full_contrast_matrix"]:,} features; inner alpha tuning inside each outer fold) as a single feature. '
        'This tests whether nonlinearity helps the single task score without the rest block.</li>'
    )
    out.append(
        '<li><strong>Kernel ridge RBF:</strong> RBF kernel on training-fold-standardized features, with intercept via training-fold target mean. '
        f'Inner 4-fold CV tunes kernel width σ (grid 0.25, 0.5, 1, 2, 4, 8; γ = 1/(2σ²)) and ridge α (grid 0.01–100,000) by validation MSE. '
        'Final fit on outer-training rows; outer test fold touches none of this.</li>'
    )
    out.append(
        '<li><strong>Gradient boosting:</strong> histogram gradient boosting, squared error, learning rate 0.05, max depth 3, '
        'min samples per leaf 10, max 300 trees. Inner 4-fold early stopping (patience 25 trees on validation MSE) chooses the tree count; '
        'the median inner choice is refit on outer-training rows. Outer test fold untouched.</li>'
    )
    out.append(
        '<li><strong>Small MLP:</strong> two hidden layers (16, 8), ReLU, full-batch Adam (learning rate 0.01, weight decay 0.0001), '
        'standardized features and target. Inner 4-fold early stopping (patience 20 epochs on validation MSE) chooses the epoch count; '
        'the median inner choice is refit on outer-training rows. Outer test fold untouched.</li>'
    )
    out.append(
        '<li><strong>No leakage and covariates:</strong> base scores carry the same covariate component as exp11–14 (age, sex, 7 task motions). '
        '<strong>No motion_rest</strong>; the covariate question was not rerun. All results are aggregate only; no subject rows, IDs, raw features or credentials.</li>'
    )
    out.append('</ul></div><div class="box"><h3>What the paired tests say</h3><ul class="plain">')
    s_ref = models["exp14_stack_reference"]["summary"]
    out.append(
        f'<li><strong>Target to beat:</strong> exp14 NNLS stack r = {fmt_ci(s_ref["r"])}, R² = {s_ref["r2"]["median"]:.4f}, '
        f'MAE = {s_ref["mae"]["median"]:.2f}. Reconstruction check against exp14 parts: max |Δr| = '
        f'{val["max_abs_r_diff_reconstructed_stack_vs_exp14_stack"]:.6f}.</li>'
    )
    out.append(
        f'<li><strong>Which nonlinear models beat it:</strong> {e(beat["plain_statement"])} '
        f'Point-estimate improvements (no interval requirement): '
        f'{"none" if not beat["models_with_positive_point_delta_r"] else ", ".join(e(x) for x in beat["models_with_positive_point_delta_r"])}.</li>'
    )
    nonlinear_names = ["kernel_ridge_rbf_task_rest", "gradient_boosting_task_rest", "mlp_task_rest",
                       "kernel_ridge_rbf_full86", "gradient_boosting_full86", "mlp_full86"]
    best_model = max(nonlinear_names, key=lambda m: data["models"][m]["summary"]["r"]["median"])
    sb = models[best_model]["summary"]
    pb = paired[best_model]
    out.append(
        f'<li><strong>Best nonlinear model by median r:</strong> {e(LABELS.get(best_model, best_model))} r = {fmt_ci(sb["r"])}, '
        f'vs stack Δr = {pb["median_delta_r_b_minus_a"]:+.4f} [{pb["delta_r_ci95"][0]:+.4f}, {pb["delta_r_ci95"][1]:+.4f}], '
        f'improved {pb["n_reps_b_better_r"]}/20.</li>'
    )
    out.append(
        '<li><strong>Single cohort:</strong> these are single-cohort HCP Young Adult estimates over split designs of the same 960 subjects; '
        'no cross-cohort or record claim.</li>'
    )
    out.append('</ul></div></div>')

    vh = verdict_html(data)
    if vh:
        out.append('<div class="box"><h3>Plain answer and whether another pass is worth it</h3>' + vh + '</div>')

    out.append('<h3>1. Nonlinear models versus the exp14 linear stack (n=960, original 20 split designs)</h3>')
    out.append(
        '<p class="note">All deltas are paired against the exp14 NNLS stack over the same 20 family-batch-grouped split designs. '
        'ΔR² and ΔMAE are model minus stack (negative ΔMAE = lower error). 95% ranges are 2.5–97.5 percentiles across the 20 split designs. '
        'The nonlinear models use only 2 base score features or 1 task score feature; they do not use the raw rest edges or raw contrast features as nonlinear inputs.</p>'
    )
    hdr = ["Feature set", "Model", "Features", "r [95% CI]", "R²", "MAE", "Formula high/low", "Empirical high/low",
           "Δr vs stack", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    rows = []
    order = ["exp14_stack_reference", "nested_lean_score_linear", "full86_ridge_score_linear",
             "kernel_ridge_rbf_task_rest", "gradient_boosting_task_rest", "mlp_task_rest",
             "kernel_ridge_rbf_full86", "gradient_boosting_full86", "mlp_full86"]
    for m in order:
        s = models[m]["summary"]
        pc = ["—"] * 5 if m == "exp14_stack_reference" else paired_cells(paired[m])
        cells = [
            FEATURE_LABELS[m], f"{s['n_features']}", fmt_ci(s["r"]), f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
            f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
        ] + pc
        rows.append(html_row(cells, f"<strong>{e(LABELS[m])}</strong>"))
    out.append(html_table(hdr, rows, numeric_from=2))

    out.append('<h4>Interval test against the linear stack</h4>')
    hdr_b = ["Nonlinear model", "Median Δr vs stack", "95% interval", "Improved", "Interval excludes zero?", "Beats stack?"]
    rows_b = []
    for m in ["kernel_ridge_rbf_task_rest", "gradient_boosting_task_rest", "mlp_task_rest",
              "kernel_ridge_rbf_full86", "gradient_boosting_full86", "mlp_full86"]:
        p = paired[m]
        rows_b.append(html_row([
            f"{p['median_delta_r_b_minus_a']:+.4f}",
            f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
            f"{p['n_reps_b_better_r']}/20",
            "yes" if p["interval_excludes_zero"] else "no",
            "yes" if p["beats_linear_stack_interval_excludes_zero"] else "no",
        ], f"<strong>{e(LABELS[m])}</strong>"))
    out.append(html_table(hdr_b, rows_b, numeric_from=1))

    out.append('<h3>2. Hyperparameter choices across outer folds</h3>')
    out.append(
        '<p class="note">All tuning and early stopping use inner 4-fold splits of the outer-training rows only. '
        'Values are medians (min–max) across 200 outer folds.</p>'
    )
    hdr_h = ["Model", "Setting", "Median (min–max)", "Most common"]
    rows_h = []
    for m in ["kernel_ridge_rbf_task_rest", "kernel_ridge_rbf_full86"]:
        h = hyper[m]
        gc = h["gamma_counts"]
        g_mode = max(gc, key=gc.get) if gc else "—"
        ac = h["alpha_counts"]
        a_mode = max(ac, key=ac.get) if ac else "—"
        rows_h.append(html_row([
            f"σ {h['sigma']['median']:.3f} ({h['sigma']['min']:.3f}–{h['sigma']['max']:.3f})",
            f"α {h['alpha']['median']:g} ({h['alpha']['min']:g}–{h['alpha']['max']:g})",
            f"σ {float(g_mode):g}, α {float(a_mode):g}",
        ], f"<strong>{e(LABELS[m])}</strong> · RBF kernel ridge"))
    for m in ["gradient_boosting_task_rest", "gradient_boosting_full86"]:
        h = hyper[m]
        nc = h["n_estimators_counts"]
        mode = max(nc, key=nc.get) if nc else "—"
        rows_h.append(html_row([
            f"trees {h['n_estimators']['median']:.0f} ({h['n_estimators']['min']:.0f}–{h['n_estimators']['max']:.0f})",
            f"learning rate {h['learning_rate']}, depth {h['max_depth']}, min leaf {h['min_samples_leaf']}",
            f"trees {mode}",
        ], f"<strong>{e(LABELS[m])}</strong> · gradient boosting"))
    for m in ["mlp_task_rest", "mlp_full86"]:
        h = hyper[m]
        ec = h["epochs_counts"]
        mode = max(ec, key=ec.get) if ec else "—"
        rows_h.append(html_row([
            f"epochs {h['epochs']['median']:.0f} ({h['epochs']['min']:.0f}–{h['epochs']['max']:.0f})",
            f"hidden {h['hidden_layers']}, learning rate {h['learning_rate']}, weight decay {h['weight_decay']}",
            f"epochs {mode}",
        ], f"<strong>{e(LABELS[m])}</strong> · small MLP"))
    out.append(html_table(hdr_h, rows_h, numeric_from=0))

    out.append('<div class="box"><h3>3. Caveats and what remains unconfirmed</h3><ul class="plain">')
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append('</ul></div>')
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp15_nonlinear_results.json</code>. '
        'Contains split-level metrics, paired split-design summaries and hyperparameter summaries only; '
        'no subject rows, subject IDs, raw data or credentials.</p>'
    )
    out.append(END + "\n")
    return "".join(out)


def _hero_paragraph(data: dict, exp14: dict) -> str:
    so = exp14["original"]["models"]["nested_lean"]["summary"]
    po = exp14["original"]["paired"]["nested_lean_vs_baseline_exp11_7"]
    bo = exp14["original"]["models"]["baseline_exp11_7"]["summary"]
    st = exp14["original"]["models"]["nnls_nested_lean_plus_rest"]["summary"]
    pst = exp14["original"]["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"]
    beat = data["beat_summary"]
    if beat["any_model_beats_linear_stack_interval_excludes_zero"]:
        exp15_txt = e(beat["plain_statement"])
    else:
        exp15_txt = "none of the six nonlinear models beats the 0.6526 linear stack with a paired 95% interval excluding zero."
    return (
        '<p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. '
        'New owner target: median out-of-site r &gt;= 0.50 (published record 0.46); owner checkpoint: 65% high/low accuracy. '
        'Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, '
        'and scored on people the model has never seen. Owner cancelled site-harmonisation work after Experiment 4; '
        'Experiment 5 estimates the reliability ceiling and does not claim the 0.457 record is beaten. '
        'Experiments 8–12 scaled ridge and stacking to the full HCP Young Adult cohort, added task families, atlases, rest FC '
        'and non-task blocks, and kept family-batch-grouped folds as the headline. Experiment 13 mapped all 86 task contrasts. '
        'Experiment 14 nested-validated the lean task score inside each training fold: the record line uses nested lean '
        f'r = {so["r"]["median"]:.4f} (95% CI {so["r"]["ci95_low"]:.4f}–{so["r"]["ci95_high"]:.4f}; '
        f'baseline {bo["r"]["median"]:.4f}; paired Δr {po["median_delta_r_b_minus_a"]:+.4f} '
        f'[{po["delta_r_ci95"][0]:+.4f}, {po["delta_r_ci95"][1]:+.4f}], {po["n_reps_b_better_r"]}/20 improved; fresh splits 0.6485), '
        f'and a conditional NNLS stack with the rest block reaches r = {st["r"]["median"]:.4f} '
        f'[{st["r"]["ci95_low"]:.4f}, {st["r"]["ci95_high"]:.4f}] (Δr {pst["median_delta_r_b_minus_a"]:+.4f} '
        f'[{pst["delta_r_ci95"][0]:+.4f}, {pst["delta_r_ci95"][1]:+.4f}] vs nested lean, {pst["n_reps_b_better_r"]}/20). '
        'The exp13 post-selection figure is not a result; it stays in the notebook only with its warning. '
        'Experiment 15 tests RBF kernel ridge, gradient boosting and a small MLP on the exp14 base scores and the '
        f'86-contrast ridge score alone against the 0.6526 stack: {exp15_txt} '
        'These are single-cohort HCP Young Adult estimates; no cross-cohort or record claim.</p>'
    )


def update_hero(page: str, data: dict, exp14: dict) -> str:
    m = re.search(r'(<div class="mission">\s*)(<p>.*?</p>)(\s*</div>)', page, flags=re.S)
    if m:
        page = page[:m.start()] + m.group(1) + _hero_paragraph(data, exp14) + m.group(3) + page[m.end():]
    page = page.replace('Exp 11 new best · Schaefer-1000', 'Exp 11 all-7-task reference · Schaefer-1000')
    beat = data["beat_summary"]
    po = exp14["original"]["paired"]["nested_lean_vs_baseline_exp11_7"]
    so = exp14["original"]["models"]["nested_lean"]["summary"]
    bo = exp14["original"]["models"]["baseline_exp11_7"]["summary"]
    st = exp14["original"]["models"]["nnls_nested_lean_plus_rest"]["summary"]
    pst = exp14["original"]["paired"]["nnls_nested_lean_plus_rest_vs_nested_lean"]
    best_line = (
        "none beats the 0.6526 linear stack with a paired 95% interval excluding zero"
        if not beat["any_model_beats_linear_stack_interval_excludes_zero"]
        else e(beat["plain_statement"])
    )
    stats = (
        "<!-- EXP15NL_STATS_START -->\n"
        f'        <div class="stat"><div class="num">{so["r"]["median"]:.4f}</div><div class="lab">Record line · Exp 14 nested lean median r '
        f'(95% CI {so["r"]["ci95_low"]:.4f}–{so["r"]["ci95_high"]:.4f}) · baseline {bo["r"]["median"]:.4f} · '
        f'Δr {po["median_delta_r_b_minus_a"]:+.4f} [{po["delta_r_ci95"][0]:+.4f}, {po["delta_r_ci95"][1]:+.4f}] · '
        f'{po["n_reps_b_better_r"]}/20 improved · fresh splits 0.6485</div></div>\n'
        f'        <div class="stat"><div class="num">{st["r"]["median"]:.4f}</div><div class="lab">Exp 14 conditional NNLS stack · nested lean + rest block · '
        f'median r [{st["r"]["ci95_low"]:.4f}, {st["r"]["ci95_high"]:.4f}] · vs nested lean '
        f'Δr {pst["median_delta_r_b_minus_a"]:+.4f} [{pst["delta_r_ci95"][0]:+.4f}, {pst["delta_r_ci95"][1]:+.4f}], '
        f'{pst["n_reps_b_better_r"]}/20</div></div>\n'
        f'        <div class="stat"><div class="num">{data["models"]["exp14_stack_reference"]["summary"]["r"]["median"]:.4f}</div>'
        f'<div class="lab">Exp 15 target to beat · nonlinear models on exp14 base scores and 86-contrast ridge score · {best_line}</div></div>\n'
        "        <!-- EXP15NL_STATS_END -->"
    )
    pat = re.compile(r"<!-- EXP15NL_STATS_START -->.*?<!-- EXP15NL_STATS_END -->", flags=re.S)
    if pat.search(page):
        page = pat.sub(stats, page, count=1)
    else:
        page = page.replace('<div class="stats">', '<div class="stats">\n' + stats, 1)
    return page


def main():
    data = json.loads((RES / "exp15_nonlinear_results.json").read_text())
    exp14 = json.loads((RES / "exp14_nested_results.json").read_text())
    page = SITE.read_text()
    page = strip_block(page)
    page = update_hero(page, data, exp14)
    section = build_section(data)
    anchors = ["<!-- EXP14N_LOG_START -->", "<!-- EXP13C_LOG_START -->", "<!-- EXP12BS_LOG_START -->", "<!-- EXP10_LOG_START -->"]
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
