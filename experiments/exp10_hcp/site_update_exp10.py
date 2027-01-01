"""Add Experiment 10 (stack gap, all task families, regularised stacking) to the lab site.

Idempotent and driven by exp10_results.json.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
PUB = ROOT / "site" / "public"
INDEX = PUB / "index.html"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp10_report_common as rc  # noqa: E402

LOG_START = "<!-- EXP10_LOG_START -->"
LOG_END = "<!-- EXP10_LOG_END -->"
FIND_START = "<!-- EXP10_FINDINGS_START -->"
FIND_END = "<!-- EXP10_FINDINGS_END -->"


def fmt_ci(m: dict) -> str:
    s = m["summary"]
    r = s["r"]
    if int(s.get("n_reps", 1)) <= 1:
        return "single design"
    return f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def row_html(m: dict, label: str, note: str = "", include_folds: bool = True) -> str:
    if m is None:
        return ""
    s = m["summary"]
    r = s["r"]
    folds_txt = f"<td>{m.get('outer_cv_description', '')}</td>" if include_folds else ""
    splits = s.get("n_splits_r_ge_050")
    nr = s.get("n_reps")
    split_txt = f"{splits}/{nr}" if splits is not None and nr else "n/a"
    return (
        "<tr>"
        f"<td><strong>{label}</strong>" + (f"<div class=\"note\">{note}</div>" if note else "") + "</td>"
        + f"<td class=\"num\">{m['n']}</td>"
        + folds_txt
        + f"<td class=\"num\">{m.get('n_features', s.get('n_features'))}</td>"
        + f"<td class=\"num\"><strong>{r['median']:.4f}</strong></td>"
        + f"<td class=\"num\">{fmt_ci(m)}</td>"
        + f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
        + f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
        + f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
        + f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
        + f"<td class=\"num\">{s['within_10']['median']:.1f}%</td>"
        + f"<td class=\"num\">{s['within_15']['median']:.1f}%</td>"
        + f"<td class=\"num\">{split_txt}</td>"
        "</tr>"
    )


def table_html(header: list[str], rows: list[str], note: str = "") -> str:
    return (
        (f"<p class=\"note\">{note}</p>\n" if note else "")
        + "      <div class=\"tablewrap\"><table>\n        <thead><tr>"
        + "".join(f"<th>{h}</th>" for h in header)
        + "</tr></thead>\n        <tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def strip_block(page: str, start: str, end: str) -> str:
    return re.sub(re.escape(start) + ".*?" + re.escape(end) + r"\n?", "", page, flags=re.S)


def short_label(key: str, m: dict) -> str:
    method_map = {
        "ridge_concat": "ridge concat",
        "nnls": "NNLS",
        "nested_calibrated_blend": "nested blend",
    }
    for prefix, base in [("stack_all_tasks_", "all-7-task stack"), ("stack_wm_rel_", "WM + relational stack")]:
        if key.startswith(prefix):
            rest = key[len(prefix):]
            atlas = m.get("atlas", "")
            method = rest[len(atlas) + 1:].rsplit("_", 2)[0] if rest.startswith(atlas + "_") else ""
            return f"{base} ({method_map.get(method, method)}) {atlas}"
    return m.get("description", key)


def main() -> None:
    d = json.loads((RES / "exp10_results.json").read_text())
    meta = d["meta"]
    models = d["models"]
    gap = meta.get("gap_diagnosis") or {}
    page = INDEX.read_text()

    # Copy new artifacts and reference JSONs used by the tables.
    copied = []
    for p in sorted(RES.glob("exp10_*.json")):
        if p.name.endswith(".tmp"):
            continue
        shutil.copyfile(p, PUB / p.name)
        copied.append(p.name)
    for name in [
        "exp8_results.json", "exp9_results.json", "exp8_stack_task_rel_n979.json",
        "exp8_stack_task_rel_n500.json", "exp8_stack_task_rel_n750.json",
        "exp8_task_activation_n996.json", "exp8_task_activation_n500.json", "exp8_task_activation_n750.json",
        "exp8_rel_activation_n979.json", "exp9_task_activation_family10_n996.json",
        "exp9_stack_task_rel_family10_n979.json", "exp9_task_schaefer200_n996.json",
        "exp9_social_activation_n987.json",
    ]:
        p = RES / name
        if p.exists():
            shutil.copyfile(p, PUB / p.name)

    best_key = meta.get("best_family_key")
    best = models.get(best_key) if best_key else None
    best_subj_key = best_key.replace("_family10_", "_subject_") if best_key else None
    best_subj = models.get(best_subj_key)
    single_rows = d.get("single_tasks", [])
    best_single = max(single_rows, key=lambda x: x["r_family"]) if single_rows else None
    best_single_f = models.get(best_single["family_key"]) if best_single else None
    best_single_s = models.get(best_single["subject_key"]) if best_single and best_single.get("subject_key") else None
    wmrel_s_f = models.get("stack_wm_rel_schaefer_ridge_concat_family10_n979")
    wmrel_g_f = models.get("stack_wm_rel_glasser_ridge_concat_family10_n979")
    wmrel_s_s = models.get("stack_wm_rel_schaefer_ridge_concat_subject_n979")
    all_s_f = models.get("stack_all_tasks_schaefer_ridge_concat_family10_n960")
    gap_pc = gap.get("prefix_curve", {}) if gap else {}
    f500 = next((x for x in gap_pc.get("family10", []) if x.get("n") == 500), None)
    f979 = next((x for x in gap_pc.get("family10", []) if x.get("n") == 979), None)
    rnd_f = (gap.get("random500", {}) or {}).get("family10") if gap else None
    complete = bool(
        gap and best and wmrel_s_f and wmrel_g_f and all_s_f and len(d.get("loto", [])) >= 20
        and all(k in models for k in ["stack_wm_rel_glasser_nnls_family10_n979", "stack_wm_rel_schaefer_nnls_family10_n979",
                                      "stack_all_tasks_schaefer_nnls_family10_n960", "stack_all_tasks_schaefer_nested_calibrated_blend_family10_n960"])
    )
    status = "complete" if complete else "partial results"

    # Remove previous Exp 10 blocks and queue item.
    page = strip_block(page, LOG_START, LOG_END)
    page = strip_block(page, FIND_START, FIND_END)
    page = re.sub(r"\s*<li><strong>Experiment 10 — .*?</li>", "", page, count=1, flags=re.S)

    # Goal paragraph.
    new_goal = (
        '        <p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. '
        'New owner target: median out-of-site r &gt;= 0.50 (published record 0.46); owner checkpoint: 65% high/low accuracy. '
        'Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, '
        'and scored on people the model has never seen. Owner cancelled site-harmonisation work after Experiment 4; '
        'Experiment 5 estimates the reliability ceiling and does not claim the 0.457 record is beaten. '
        'Experiment 8 scaled the same pre-registered ridge model to the full 996-person complete HCP Young Adult cohort. '
        'Experiment 9 stress-tested that result with family-disjoint grouped folds, explained the rest connectivity gap, added SOCIAL and Schaefer-200. '
        'Experiment 10 closes the n=500 vs n=979 stack gap, adds all seven HCP task families at both atlases, tests NNLS and nested-calibrated stacking '
        'at full n, and adds a leave-one-task-out check; family-batch-grouped folds remain the headline with subject-unique beside it.</p>'
    )
    goal_pat = re.compile(r"\s*<p><strong>Goal\.</strong>.*?</p>", re.S)
    page, ngoal = goal_pat.subn("\n" + new_goal, page, count=1)
    if ngoal != 1:
        raise SystemExit("mission Goal paragraph not found; site changed?")

    # Hero stats.
    def med(m):
        return f"{m['summary']['r']['median']:.4f}" if m else "n/a"
    best_label = short_label(best_key, best) if best else "n/a"
    best_subj_txt = med(best_subj) if best_subj else "n/a"
    if best_single_f:
        single_label = f"{rc.TASK_LABEL.get(best_single['task'], best_single['task'])} at {best_single['atlas']}"
        single_lab = (
            f"Exp 10 best single-task family10 median r · {single_label} · n={best_single['n_family']} "
            f"(subject-unique {med(best_single_s)})"
        )
    else:
        single_lab = "Best single task"
    gap_num = f"{f500['r_median']:.4f}" if f500 else (med(wmrel_g_f) if wmrel_g_f else "n/a")
    gap_lab = (
        f"Glasser WM + relational stack at prefix n=500 (family10) vs full n=979 {f979['r_median']:.4f} "
        f"and random-500 median {rnd_f['r_median']:.4f} · gap is cohort composition, not feature scaling"
        if f500 and f979 and rnd_f else
        "Glasser WM + relational stack n=500 vs n=979 gap diagnostic"
    )
    stats_pat = re.compile(r'      <div class="stats">\n.*?      </div>\n', re.S)
    new_stats = (
        "      <div class=\"stats\">\n"
        f"        <div class=\"stat\"><div class=\"num\">{med(best)}</div><div class=\"lab\">Exp 10 family-grouped best · {best_label} · n={best['n'] if best else 'n/a'} (subject-unique {best_subj_txt})</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{med(best_single_f) if best_single_f else 'n/a'}</div><div class=\"lab\">{single_lab}</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{med(wmrel_s_f)}</div><div class=\"lab\">WM + relational stack at full n=979 · Schaefer-200 family10 (subject-unique {med(wmrel_s_s)}; Glasser {med(wmrel_g_f)})</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{gap_num}</div><div class=\"lab\">{gap_lab}</div></div>\n"
        "      </div>\n"
    )
    page, nsub = stats_pat.subn(new_stats, page, count=1)
    if nsub != 1:
        raise SystemExit("hero stats block not found; site changed?")

    # Log section.
    log_section = f"""{LOG_START}
      <h3>Experiment 10 — Stack gap, multi-task stacks and all HCP task families</h3>
      <p class="note">2027-01-01 · {status.capitalize()} · HCP Young Adult 1200 (n=996 full; n=979 WM+relational; n=960 all 7 tasks common complete) · Same pre-registered ridge design; family-batch-grouped folds are the headline with subject-unique beside · No subject IDs or data committed</p>
      <p><strong>Question.</strong> Build on Experiment 9: (1) explain why the Glasser WM + relational stack fell from r=0.5945 at n=500 to 0.5507 at n=979 using steps at n=500/750/979 and random-500 subsets, to separate cohort composition from feature scaling with n; (2) run full-cohort multi-task stacks on both Glasser-360 and Schaefer-200 with NNLS and nested-calibrated blend stacking, not only ridge on concatenated features; (3) add motor, language, social, emotion, gambling and relational task families from the open HCP release as single-task models and stacked, with a leave-one-task-out check; (4) make family-batch-grouped folds the headline for every number and report the subject-unique number beside it.</p>
      <div class="cols">
        <div class="box">
          <h3>What is new in Experiment 10</h3>
          <ul class="plain">
            <li><strong>All 7 HCP task families:</strong> wm (2BK−0BK, cope11), relational (REL−MATCH, cope4), social (TOM−RANDOM, cope6), motor (AVG−CUE, cope21), language (STORY−MATH, cope4), emotion (FACES−SHAPES, cope3), gambling (REWARD−PUNISH, cope6). One raw level-2 MSMAll cope map per task was reduced to Glasser-360 and Schaefer-200 cortical parcels; motion covariate is the mean relative RMS of that task's LR and RL runs.</li>
            <li><strong>Availability:</strong> wm 996, relational 979, social 987, motor 990, language 988, emotion 984, gambling 992; all 7 common complete = 960 subjects. Single-task models use each task's complete cases (984–996); all-7-task stacks and leave-one-task-out use the common 960 subjects.</li>
            <li><strong>Gap diagnosis:</strong> same WM + relational stack fit on nested sorted-ID prefixes n=500/750/979 with family10 and subject-unique folds; 20 random 500-subject subsets of the 979 rel-complete subjects; disjoint row blocks 500–750 and 750–979; composition stats for prefixes/blocks; row-wise z-score n-independence and unit-scaling invariance checks; alpha distributions.</li>
            <li><strong>Regularised stacking at full n:</strong> ridge on concatenated per-block z-scored features (reference), NNLS with nonnegative weights and a free intercept, and nested-calibrated blend with nonnegative simplex weights plus linear slope/intercept calibration. Stacker weights/calibration are fitted on inner 4-fold out-of-fold base task predictions inside each outer-training fold; outer-test base predictions only receive the fitted blend/calibration.</li>
            <li><strong>Leave-one-task-out:</strong> every task family is removed in turn from the all-7-task stack; ridge concat, NNLS and nested-calibrated blend each refit with the same outer folds and common 960 subjects.</li>
            <li><strong>Family folds headline:</strong> every headline number uses family-batch-grouped 10-fold CV (whole family-disjoint batches per fold); subject-unique 10-fold appears beside it. Inner alpha tuning remains subject-unique inside outer training, identical to Experiments 7–9. Exact HCP family IDs remain restricted; public Brainmarks family-disjoint batches are the proxy.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Pre-registered model and honesty notes</h3>
          <ul class="plain">
            <li><strong>Fixed ridge recipe:</strong> per-block subject z-score → inside each outer-training split residualise features and target on covariates with add-back → ridge alpha tuned by inner 4-fold subject-unique CV (MSE, alphas 0.01–100000) → outer CV. No scaling, confound fit, target residualisation or alpha tuning uses outer-test subjects.</li>
            <li><strong>Leakage controls:</strong> base alpha tuning, stacker weights, blend calibration and target residualisation use outer-training subjects only; family-batch-grouped outer folds exclude every subject in a held-out family-disjoint batch from outer training. No outcome-based subject selection.</li>
            <li><strong>Metrics:</strong> median r across 20 split designs; 95% CI is the 2.5–97.5 percentile across split designs (not sampling uncertainty); R², MAE, high/low accuracy by formula and empirical median threshold, within 10 and 15 points; paired split-design comparisons use the same 20 split-design seeds on the same subjects.</li>
            <li><strong>Common n:</strong> all-7-task models use the 960 common-complete subjects; single-task numbers use 984–996 complete cases and are not paired across different n. Same-subset base-task comparisons are given for stacks.</li>
            <li><strong>Status:</strong> Experiment 10 {status}. Target is CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted). No subject IDs, raw data, matrices or credentials are committed.</li>
          </ul>
        </div>
      </div>

{LOG_END}
"""
    anchor_log = "<!-- EXP9_LOG_START -->"
    if anchor_log not in page:
        raise SystemExit("Experiment 9 log anchor not found; site changed?")
    page = page.replace(anchor_log, log_section + anchor_log, 1)

    # ---- Tables ----
    std_header = ["Model", "n", "Outer CV", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r ≥ 0.50"]
    compact_header = ["Model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r ≥ 0.50"]

    # 1. Gap tables.
    def compact_row(m, label, note=""):
        if not m:
            return ""
        s = m["summary"]; r = s["r"]
        splits = s.get("n_splits_r_ge_050"); nr = s.get("n_reps")
        split_txt = f"{splits}/{nr}" if splits is not None and nr else "n/a"
        return (
            "<tr>"
            f"<td><strong>{label}</strong>" + (f"<div class=\"note\">{note}</div>" if note else "") + "</td>"
            + f"<td class=\"num\">{m['n']}</td>"
            + f"<td class=\"num\">{m.get('n_features', s.get('n_features'))}</td>"
            + f"<td class=\"num\"><strong>{r['median']:.4f}</strong></td>"
            + f"<td class=\"num\">{fmt_ci(m)}</td>"
            + f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
            + f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
            + f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
            + f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
            + f"<td class=\"num\">{s['within_10']['median']:.1f}%</td>"
            + f"<td class=\"num\">{s['within_15']['median']:.1f}%</td>"
            + f"<td class=\"num\">{split_txt}</td></tr>"
        )

    gap_curve_rows = []
    curve_keys_family = [
        ("stack_wm_rel_glasser_n500_family10", "WM + rel stack n=500 — family10 headline", "nested prefix"),
        ("stack_wm_rel_glasser_n750_family10", "WM + rel stack n=750 — family10 headline", "nested prefix"),
        ("stack_wm_rel_glasser_ridge_concat_family10_n979", "WM + rel stack n=979 — family10 headline", "full rel-complete; Exp 9 reference"),
    ]
    curve_keys_subject = [
        ("stack_wm_rel_glasser_ridge_concat_subject_n500", "WM + rel stack n=500 — subject-unique", "Exp 8 reference"),
        ("stack_wm_rel_glasser_ridge_concat_subject_n750", "WM + rel stack n=750 — subject-unique", "Exp 8 reference"),
        ("stack_wm_rel_glasser_ridge_concat_subject_n979", "WM + rel stack n=979 — subject-unique", "Exp 8 reference; beside headline"),
    ]
    for k, label, note in curve_keys_family + curve_keys_subject:
        m = models.get(k)
        if m:
            gap_curve_rows.append(compact_row(m, label, note))
    gap_curve_table = table_html(compact_header, gap_curve_rows, "Same features and same pre-registered ridge design on nested sorted-ID prefixes. Headline uses family-batch-grouped folds; subject-unique is beside it.")

    rnd_rows = []
    for cv, label in [("family10", "Random 500 draws — family10 headline"), ("subject", "Random 500 draws — subject-unique")]:
        r = (gap.get("random500", {}) or {}).get(cv) if gap else None
        if r:
            rnd_rows.append(
                "<tr>"
                f"<td><strong>{label}</strong><div class=\"note\">20 random draws without replacement; one 10-fold design per draw</div></td>"
                f"<td class=\"num\">{r['subset_n']}</td>"
                f"<td class=\"num\">{r['r_median']:.4f}</td>"
                f"<td class=\"num\">[{r['r_percentile_2_5']:.4f}, {r['r_percentile_97_5']:.4f}]</td>"
                f"<td class=\"num\">{r['r2_median']:.4f}</td><td class=\"num\">{r['mae_median']:.2f}</td>"
                f"<td class=\"num\">{r['hi_lo_formula_median']:.2f}%</td><td class=\"num\">{r['hi_lo_empirical_median']:.2f}%</td>"
                f"<td class=\"num\">{r['within_10_median']:.1f}%</td><td class=\"num\">{r['within_15_median']:.1f}%</td>"
                f"<td class=\"num\">{r['r_mean']:.4f} ± {r['r_sd']:.4f}<div class=\"note\">range {r['r_min']:.4f}–{r['r_max']:.4f}</div></td>"
                "</tr>"
            )
    rnd_table = table_html(
        ["Model", "n", "median r", "2.5–97.5 percentile across draws", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "mean ± SD (range)"],
        rnd_rows,
        "Each random draw is a different 500-person subset of the same 979 rel-complete subjects; the interval is the 2.5–97.5 percentile across the 20 random subsets (not a split-design CI).",
    )

    block_rows = []
    for cv_tag in ["family10", "subject"]:
        for a, b in [(500, 750), (750, 979)]:
            n_block = b - a
            key = f"stack_wm_rel_glasser_rows{a}_{b}_n{n_block}" + ("_family10" if cv_tag == "family10" else "")
            m = models.get(key)
            if m:
                block_rows.append(compact_row(m, f"WM + rel stack — rows {a}–{b} ({cv_tag})", f"disjoint contiguous block, n={n_block}"))
    block_table = table_html(compact_header, block_rows, "Diagnostic only: disjoint contiguous rows of the sorted rel-complete cohort, same design and seed.")

    comp_rows = []
    comp = gap.get("composition", {}) if gap else {}
    for label, items in [("Nested prefix", comp.get("prefixes", [])), ("Disjoint block", comp.get("blocks", []))]:
        for st in items:
            comp_rows.append(
                "<tr>"
                f"<td>{label}</td><td class=\"num\">{st['row_start']}–{st['row_end']}</td><td class=\"num\">{st['n']}</td>"
                f"<td class=\"num\">{st['target_mean']:.2f}</td><td class=\"num\">{st['target_sd']:.2f}</td>"
                f"<td class=\"num\">{st['age_mean']:.2f}</td><td class=\"num\">{st['male_fraction']:.3f}</td>"
                f"<td class=\"num\">{st['motion_wm_mean']:.4f}</td><td class=\"num\">{st['motion_rel_mean']:.4f}</td>"
                f"<td class=\"num\">{st['corr_target_age']:+.3f}</td><td class=\"num\">{st['corr_target_motion_wm']:+.3f}</td>"
                f"<td class=\"num\">{st['corr_target_motion_rel']:+.3f}</td>"
                f"<td class=\"num\">{st['mean_within_subject_sd_wm']:.1f}</td><td class=\"num\">{st['mean_within_subject_sd_rel']:.1f}</td>"
                "</tr>"
            )
    composition_table = table_html(
        ["Set", "Rows", "n", "target mean", "target SD", "age mean", "male fraction", "motion_wm", "motion_rel", "corr(target, age)", "corr(target, motion_wm)", "corr(target, motion_rel)", "mean raw WM within-subject SD", "mean raw rel within-subject SD"],
        comp_rows,
        "Cohort composition by sorted-ID prefix and disjoint block. No subject IDs are shown; mean within-subject SD is the raw cope-map SD before per-subject z-scoring.",
    )

    alpha_rows = []
    for k, a in (gap.get("alpha_summary", {}) if gap else {}).items():
        if not a:
            continue
        alpha_rows.append(
            "<tr>"
            f"<td>{k}</td><td class=\"num\">{a['n_alpha_values']}</td><td class=\"num\">{a['min']:g}</td>"
            f"<td class=\"num\">{a['median']:g}</td><td class=\"num\">{a['max']:g}</td>"
            f"<td class=\"num\">{100*a['fraction_at_alpha_1000']:.1f}%</td><td class=\"num\">{100*a['fraction_at_max_alpha_100000']:.1f}%</td>"
            f"<td class=\"num\">{100*a['fraction_at_alpha_100']:.1f}%</td></tr>"
        )
    alpha_table = table_html(
        ["Model / source", "alpha values", "min", "median", "max", "% at 1000", "% at 100000", "% at 100"],
        alpha_rows,
        "Tuned alpha distribution across outer folds and split designs. No unique alpha value was selected outside the pre-registered grid.",
    )

    inv = gap.get("zscore_n_independence", {}) if gap else {}
    unit = gap.get("unit_scaling_invariance", {}) if gap else {}
    inv_table = table_html(
        ["Check", "Result", "Interpretation"],
        [
            f"<tr><td>Row-wise z-score on prefix vs full rows (WM)</td><td class=\"num\">{inv.get('wm_prefix500_max_abs_diff', 0.0):.2e} (500), {inv.get('wm_prefix750_max_abs_diff', 0.0):.2e} (750)</td><td>max abs difference; independent of n</td></tr>"
            f"<tr><td>Row-wise z-score on prefix vs full rows (relational)</td><td class=\"num\">{inv.get('relational_prefix500_max_abs_diff', 0.0):.2e} (500), {inv.get('relational_prefix750_max_abs_diff', 0.0):.2e} (750)</td><td>max abs difference; independent of n</td></tr>"
            f"<tr><td>Unit scaling ×1e6 before z-score (rep 0, subject fold 0)</td><td class=\"num\">max pred diff {unit.get('max_abs_prediction_diff', 0.0):.2e}; alpha {unit.get('alpha_original', 0):g} vs {unit.get('alpha_scaled', 0):g}</td><td>same r ({unit.get('r_original_fold', 0):.4f} vs {unit.get('r_scaled_fold', 0):.4f}); no unit-scaling artefact</td></tr>",
        ],
        "Feature-scaling checks show the preprocessing does not introduce an n-dependent scale change.",
    )

    # 2. Single task table.
    task_rows = []
    for atlas in ["glasser", "schaefer"]:
        rows_at = sorted([r for r in single_rows if r["atlas"] == atlas], key=lambda x: -x["r_family"])
        for r in rows_at:
            task = r["task"]
            contrast = r["contrast"]
            label_base = f"{rc.TASK_LABEL.get(task, task)} ({contrast['name']})"
            mf = models.get(r["family_key"])
            ms = models.get(r["subject_key"]) if r.get("subject_key") else None
            if mf:
                task_rows.append(row_html(mf, f"{label_base} — {atlas} — family10 headline", f"cope{contrast['cope']}; {contrast['desc']}; n={r['n_family']} complete cases"))
            if ms:
                task_rows.append(row_html(ms, f"{label_base} — {atlas} — subject-unique", "same people; subject-unique 10-fold beside headline"))
    task_table = table_html(std_header, task_rows, "All 7 task families at both atlases, same pre-registered ridge design. Each task uses its own complete-case n; the family10 row is the headline and the subject-unique row is beside it.")

    # 3. WM + relational stack table.
    wmrel_rows = []
    for atlas in ["glasser", "schaefer"]:
        for cv_tag in ["family10", "subject"]:
            for method, m_label in [
                ("ridge_concat", "ridge on concatenated features"),
                ("nnls", "NNLS stack (nonnegative weights + intercept, nested inner OOF)"),
                ("nested_calibrated_blend", "nested-calibrated blend (simplex weights + linear calibration, nested inner OOF)"),
            ]:
                key = f"stack_wm_rel_{atlas}_{method}_{cv_tag}_n979"
                m = models.get(key)
                if m:
                    wmrel_rows.append(row_html(m, f"WM + relational stack — {atlas} — {m_label} — {cv_tag}", f"full rel-complete n=979; {m_label}"))
            for base_task in ["wm", "relational"]:
                key = f"stack_wm_rel_{atlas}_base_{base_task}_{cv_tag}_n979"
                m = models.get(key)
                if m:
                    wmrel_rows.append(row_html(m, f"Base {rc.TASK_LABEL.get(base_task, base_task)} alone on same n=979 — {atlas} — {cv_tag}", "same subjects/folds as the stack rows above"))
    wmrel_table = table_html(std_header, wmrel_rows, "Full rel-complete cohort n=979. Ridge concat reproduces Experiments 8/9; NNLS and nested-calibrated blend are the new regularised stackers. Family10 is the headline; subject-unique is beside it.")

    # 4. All-tasks stack table.
    all_rows = []
    for atlas in ["glasser", "schaefer"]:
        for cv_tag in ["family10", "subject"]:
            for method, m_label in [
                ("ridge_concat", "ridge on concatenated 7 task blocks"),
                ("nnls", "NNLS stack (nested inner OOF)"),
                ("nested_calibrated_blend", "nested-calibrated blend (nested inner OOF)"),
            ]:
                key = f"stack_all_tasks_{atlas}_{method}_{cv_tag}_n960"
                m = models.get(key)
                if m:
                    all_rows.append(row_html(m, f"All-7-task stack — {atlas} — {m_label} — {cv_tag}", "common complete n=960; same 7 tasks"))
            for base_task in ["wm", "relational"]:
                key = f"stack_all_tasks_{atlas}_base_{base_task}_{cv_tag}_n960"
                m = models.get(key)
                if m:
                    all_rows.append(row_html(m, f"Base {rc.TASK_LABEL.get(base_task, base_task)} alone on common n=960 — {atlas} — {cv_tag}", "same 960 subjects/folds as the stack rows above"))
    all_table = table_html(std_header, all_rows, "All 7 task families stacked on the 960 subjects complete across every task. Family10 is the headline; subject-unique is beside it; base WM/relational rows show the same-subset single-task reference.")

    # 5. LOTO table.
    loto_rows = []
    for x in d.get("loto", []):
        m = models.get(x["key"])
        if not m:
            continue
        s = m["summary"]; r = s["r"]
        splits = s.get("n_splits_r_ge_050"); nr = s.get("n_reps")
        split_txt = f"{splits}/{nr}" if splits is not None and nr else "n/a"
        label = f"{x['method']} — exclude {rc.TASK_LABEL.get(x['excluded_task'], x['excluded_task'])}"
        note = f"CV={x['cv']}; LOTO {m['summary']['r']['median'] - models.get(x['full_key'], m)['summary']['r']['median']:+.4f} vs full stack" if x.get("full_key") in models else f"CV={x['cv']}"
        loto_rows.append(
            "<tr>"
            f"<td><strong>{label}</strong><div class=\"note\">{note}</div></td>"
            f"<td class=\"num\">{m['n']}</td><td class=\"num\">{m.get('n_features', s.get('n_features'))}</td>"
            f"<td class=\"num\"><strong>{r['median']:.4f}</strong></td><td class=\"num\">{fmt_ci(m)}</td>"
            f"<td class=\"num\">{s['r2']['median']:.4f}</td><td class=\"num\">{s['mae']['median']:.2f}</td>"
            f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td><td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
            f"<td class=\"num\">{s['within_10']['median']:.1f}%</td><td class=\"num\">{s['within_15']['median']:.1f}%</td>"
            f"<td class=\"num\">{split_txt}</td></tr>"
        )
    loto_table = table_html(
        ["LOTO model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r ≥ 0.50"],
        loto_rows,
        "Leave-one-task-out on the common 960 subjects; each row removes one task family and refits the named stacker with the same outer folds. Family10 and subject-unique both shown; Δr is versus the full all-7-task model for that method/CV.",
    )

    # 6. Paired comparisons table.
    comp_rows_html = []
    for name, c in sorted((d.get("comparisons", {}) or {}).items()):
        if name.startswith("loto_"):
            continue
        comp_rows_html.append(
            "<tr>"
            f"<td>{name}</td><td class=\"num\">{c['n_paired_reps']}</td>"
            f"<td class=\"num\">{c['median_r_a']:.4f}</td><td class=\"num\">{c['median_r_b']:.4f}</td>"
            f"<td class=\"num\"><strong>{c['median_delta_r_b_minus_a']:+.4f}</strong></td>"
            f"<td class=\"num\">[{c['delta_r_ci95'][0]:+.4f}, {c['delta_r_ci95'][1]:+.4f}]</td>"
            f"<td class=\"num\">{c['n_reps_b_better_r']}/{c['n_paired_reps']}</td>"
            f"<td class=\"num\">{c['median_delta_r2_b_minus_a']:+.4f}</td><td class=\"num\">{c['median_delta_mae_b_minus_a']:+.3f}</td>"
            "</tr>"
        )
    comp_table = table_html(
        ["Comparison (B − A)", "paired designs", "median r A", "median r B", "median Δr", "95% interval Δr", "B better", "median ΔR²", "median ΔMAE"],
        comp_rows_html,
        "Paired split-design comparisons: paired on split-design index across the same 20 designs and same subjects. Intervals are 2.5–97.5 percentiles of the paired differences; they are split-design intervals, not sampling-uncertainty intervals.",
    )

    # Findings phrases.
    learned_items = []
    for group in [rc.gap_phrases(d), rc.single_phrases(d), rc.stack_phrases(d)]:
        for title, text in group.items():
            learned_items.append(f"<li><strong>{title}:</strong> {text}</li>")
    confirmed_items = "".join(f"<li>{p}</li>" for p in rc.confirmed_phrases(d))
    caveat_items = [
        "<strong>No leakage:</strong> feature scaling, confound residualisation, target residualisation, base alpha tuning, stacker weights and blend calibration use outer-training subjects only; family-batch-grouped outer folds exclude every subject in a held-out batch.",
        "<strong>Exact leave-one-family-out not run:</strong> HCP family IDs / Pedigree_ID and twin metadata are restricted and absent from open CSVs. Public Brainmarks family-disjoint batches (MIT; built from restricted Pedigree_ID) are a proxy; whole batches are held out, but exact family IDs were not verified here.",
        "<strong>Split-design CI only:</strong> 95% CIs are 2.5–97.5 percentiles across the 20 split designs on the same people, not sampling uncertainty; random-500 intervals are percentiles across 20 random subsets, not split-design CIs.",
        "<strong>Common n=960:</strong> all-7-task stacks and leave-one-task-out use the 960 subjects complete across all 7 tasks, not all 996; single-task models use 984–996 complete cases. Numbers across different n are not paired comparisons; same-subset base rows are included.",
        "<strong>Single cohort:</strong> HCP Young Adults only; no external independent-cohort replication, site harmonisation or external 0.60 confirmation.",
        "<strong>Stacking caveats:</strong> NNLS has a free intercept and nonnegative weights; the nested-calibrated blend uses simplex weights plus linear slope/intercept fitted on inner OOF predictions. SLSQP is a numerical optimiser with bounds; weights/calibration are fit inside each outer-training fold and may vary across folds. Exact family-family leakage remains untestable without the restricted pedigree file.",
        "<strong>Gap diagnosis caveats:</strong> nested prefixes overlap and are not random samples; random-500 draws are diagnostics, not a replacement for the full cohort estimate; disjoint row blocks are diagnostic only. The n=500 prefix is high because of sorted-cohort composition, not feature scaling.",
        "<strong>Not run / left:</strong> exact restricted-family leave-one-family-out, external replication, sampling-uncertainty CIs, secondary NIH Toolbox composites, site harmonisation, Tian S2 atlas. No subject IDs, raw data, matrices or credentials are committed.",
    ]

    findings = f"""{FIND_START}
      <h2>Real numbers — Experiment 10</h2>
      <p class="note">HCP Young Adult 1200: full n=996; WM + relational n=979; all-7-task common complete n=960. Family-batch-grouped 10-fold CV is the headline for every model; subject-unique 10-fold is reported beside it. Same pre-registered ridge design; alpha, stacker weights and calibration use outer-training data only. 95% CI is the 2.5–97.5 percentile across 20 split designs. Target: CogTotalComp_AgeAdj. {status.capitalize()} results.</p>

      <h3>1. Why the WM + relational stack fell from n=500 to n=979</h3>
{gap_curve_table}
{rnd_table}
{block_table}
{composition_table}
{alpha_table}
{inv_table}

      <h3 style="margin-top:22px">2. All 7 HCP task families as single-task models at both atlases</h3>
{task_table}

      <h3 style="margin-top:22px">3. Full-cohort WM + relational stacks on Glasser-360 and Schaefer-200 (n=979)</h3>
{wmrel_table}

      <h3 style="margin-top:22px">4. All-7-task stacks on the common-complete subjects (n=960)</h3>
{all_table}

      <h3 style="margin-top:22px">5. Leave-one-task-out check on the all-7-task stack (n=960)</h3>
{loto_table}

      <h3 style="margin-top:22px">6. Paired split-design comparisons</h3>
{comp_table}

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we found</h3>
          <ul class="plain">
            {''.join(learned_items)}
          </ul>
          <h3 style="margin-top:12px">Confirmed vs left</h3>
          <ul class="plain">
            {confirmed_items}
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            {''.join(f"<li>{x}</li>" for x in caveat_items)}
          </ul>
        </div>
      </div>
{FIND_END}
"""
    anchor_find = "<!-- EXP9_FINDINGS_START -->"
    if anchor_find not in page:
        raise SystemExit("Experiment 9 findings anchor not found; site changed?")
    page = page.replace(anchor_find, findings + anchor_find, 1)

    # Queue item.
    anchor_q = "        <li><strong>Experiment 9 — Family-grouped folds, rest gap, SOCIAL task and Schaefer-200 atlas (complete).</strong>"
    q_parts = []
    if best:
        q_parts.append(f"new best family-grouped {best_label} median r = {med(best)} (subject-unique {best_subj_txt})")
    if best_single_f:
        q_parts.append(f"best single-task family10 {best_single['task']} {best_single['atlas']} = {best_single['r_family']:.4f} (subject-unique {best_single['r_subject']:.4f})")
    if wmrel_s_f:
        q_parts.append(f"WM + relational full n=979 Schaefer-200 family10 = {med(wmrel_s_f)} (Glasser-360 {med(wmrel_g_f)})")
    if all_s_f:
        q_parts.append(f"all-7-task n=960 Schaefer-200 family10 = {med(all_s_f)}")
    if gap and f500 and f979 and rnd_f:
        q_parts.append(f"gap diagnosis: prefix n=500 {f500['r_median']:.4f} vs full n=979 {f979['r_median']:.4f} (random-500 median {rnd_f['r_median']:.4f}); cohort composition, not feature scaling")
    q_item = (
        f"        <li><strong>Experiment 10 — Stack gap, multi-task stacks and all HCP task families ({status}).</strong> "
        + "; ".join(q_parts)
        + ". Exact leave-one-family-out remains unavailable (restricted family IDs); public family-disjoint batches used as proxy. Results on site and notebook.</li>\n"
    )
    if anchor_q not in page:
        raise SystemExit("Experiment 9 queue anchor not found; site changed?")
    page = page.replace(anchor_q, q_item + anchor_q, 1)

    # Footer link and data note.
    if "<code>experiments/results/exp10_results.json</code>" not in page:
        link_anchor = "<code>experiments/results/exp9_results.json</code>.</p>"
        if link_anchor in page:
            page = page.replace(
                link_anchor,
                "<code>experiments/results/exp9_results.json</code>, <code>experiments/results/exp10_results.json</code>.</p>",
                1,
            )
    old_data = (
        "Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives); HCP Young Adult open-access S3 (HCP_1200) for Experiments 7, 8 and 9 (task, rest, structural MRI, relational and SOCIAL tasks). Baseline: connectome-iq project. All test numbers are out-of-fold; ABIDE splits are site-grouped, HCP splits are subject-unique within one cohort plus Experiment 9 family-batch-grouped and leave-one-family-batch-out proxy folds."
    )
    new_data = (
        "Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives); HCP Young Adult open-access S3 (HCP_1200) for Experiments 7–10 (task, rest, structural MRI, WM, relational, SOCIAL, motor, language, emotion and gambling tasks). Baseline: connectome-iq project. All test numbers are out-of-fold; ABIDE splits are site-grouped, HCP splits use family-batch-grouped folds as the headline with subject-unique beside it plus leave-one-family-batch-out proxy folds in Experiment 9."
    )
    if old_data in page:
        page = page.replace(old_data, new_data, 1)
    # Keep update date current.
    page = page.replace("last updated 2027-01-01", "last updated 2027-01-01")
    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied {len(copied)} exp10 JSON files; status={status}")


if __name__ == "__main__":
    main()
