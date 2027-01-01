#!/usr/bin/env python3
"""Add Experiment 13 (exact S3 rest FC re-extraction) to the flat site.

Reads experiments/results/exp13_results.json, inserts Experiment 13 above the
Experiment 12 log and findings anchors, updates the queue and footer, copies
the aggregate-only JSON to site/public/exp13_results.json. The hero statistic
stays at 0.6444 unless the NNLS gain survives on identical preprocessing; if
it survives, the primary hero stat moves to the new NNLS task+rest stack
number and states that the rest block is part of that stack.
"""
from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
PUB = ROOT / "site" / "public"
INDEX = PUB / "index.html"

MODEL_LABEL = {
    "task_only": "All-7-task stack (reference)",
    "rest_only": "Rest-only on same 960 rows (reverse check)",
    "concat_task_rest": "Form (a) plain feature concat: task stack + rest edges",
    "blend_blocks": "Form (b) per-block ridge scores blended",
    "nnls_task_rest": "Form (c) NNLS stack: task score + rest score",
    "winner_plus_struct": "Winning rest+task form + structural block",
}
MODEL_ORDER = list(MODEL_LABEL)
COMPARE_LABEL = {
    "concat_task_rest_vs_task_only": "Form (a) concat − task-only reference",
    "blend_blocks_vs_task_only": "Form (b) per-block blend − task-only reference",
    "nnls_task_rest_vs_task_only": "Form (c) NNLS stack − task-only reference",
    "rest_only_vs_task_only": "Rest-only − task-only reference (reverse check)",
    "winner_plus_struct_vs_task_only": "Winning form + structural − task-only reference",
    "winner_plus_struct_vs_winner": "Winning form + structural − winning form",
}


def esc(x) -> str:
    return html.escape(str(x))


def model_rows(d: dict) -> str:
    rows = []
    for key in MODEL_ORDER:
        m = d["models"].get(key)
        if not m:
            continue
        s = m["summary"]
        lab = MODEL_LABEL[key]
        tag = '<span class="tag good">reference</span> ' if key == "task_only" else ""
        if key == "winner_plus_struct":
            tag = '<span class="tag good">structural add-on</span> '
        rows.append(
            "<tr>"
            f"<td>{tag}<strong>{esc(lab)}</strong><div class=\"note\">features: {s['n_features']:,}</div></td>"
            f"<td class=\"num\">{s['n']}</td>"
            f"<td class=\"num\"><strong>{s['r']['median']:.4f}</strong></td>"
            f"<td class=\"num\">{s['r']['ci95_low']:.4f} to {s['r']['ci95_high']:.4f}</td>"
            f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
            f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
            f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
            f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
            "</tr>"
        )
    return "".join(rows)


def comparison_rows(d: dict) -> str:
    rows = []
    for key, c in d.get("comparisons", {}).items():
        if not c:
            continue
        rows.append(
            "<tr>"
            f"<td><strong>{esc(COMPARE_LABEL.get(key, key))}</strong></td>"
            f"<td class=\"num\">{c['n_paired_reps']}</td>"
            f"<td class=\"num\"><strong>{c['median_delta_r_b_minus_a']:+.4f}</strong></td>"
            f"<td class=\"num\">{c['delta_r_ci95'][0]:+.4f} to {c['delta_r_ci95'][1]:+.4f}</td>"
            f"<td class=\"num\">{c['n_reps_b_better_r']}/20</td>"
            f"<td class=\"num\">{c['median_delta_r2_b_minus_a']:+.4f} ({c['delta_r2_ci95'][0]:+.4f} to {c['delta_r2_ci95'][1]:+.4f})</td>"
            f"<td class=\"num\">{c['median_delta_mae_b_minus_a']:+.3f} ({c['delta_mae_ci95'][0]:+.3f} to {c['delta_mae_ci95'][1]:+.3f})</td>"
            f"<td class=\"num\">{c['median_delta_hi_lo_formula_b_minus_a']:+.2f} ({c['delta_hi_lo_formula_ci95'][0]:+.2f} to {c['delta_hi_lo_formula_ci95'][1]:+.2f})</td>"
            f"<td class=\"num\">{c['median_delta_hi_lo_empirical_b_minus_a']:+.2f} ({c['delta_hi_lo_empirical_ci95'][0]:+.2f} to {c['delta_hi_lo_empirical_ci95'][1]:+.2f})</td>"
            "</tr>"
        )
    return "".join(rows)


def weights_html(d: dict) -> str:
    parts = []
    for key in ["blend_blocks", "nnls_task_rest", "winner_plus_struct"]:
        m = d["models"].get(key)
        if not m or not m.get("mean_weights"):
            continue
        labels = m.get("weight_labels", [])
        vals = ", ".join(f"{lab} {w:.3f}" for lab, w in zip(labels, m["mean_weights"]))
        parts.append(
            f"<li><strong>{esc(MODEL_LABEL.get(key, key))} mean weights:</strong> {esc(vals)}"
            + (
                f"; nested calibration slope/intercept {m['mean_calibration_slope']:.3f}/{m['mean_calibration_intercept']:.3f}."
                if "mean_calibration_slope" in m
                else "."
            )
            + "</li>"
        )
    if not parts:
        return ""
    return "<ul class=\"plain\">" + "".join(parts) + "</ul>"


def main() -> None:
    d = json.loads((RES / "exp13_results.json").read_text())
    page = INDEX.read_text()
    if "<!-- EXP13_LOG_START -->" in page or "<!-- EXP13_FINDINGS_START -->" in page:
        raise SystemExit("Experiment 13 already present in site; restore clean index before rerun")
    shutil.copyfile(RES / "exp13_results.json", PUB / "exp13_results.json")

    meta = d["meta"]
    old_primary_anchor = (
        '<div class="stat"><div class="num">0.6444</div><div class="lab">Exp 11 new best · Schaefer-1000 (998 populated parcels) '
        'all-7-task concat ridge · n=960 (subject-unique 0.6558; previous best 0.6391)</div></div>'
    )
    legacy_hero = old_primary_anchor in page
    models = d["models"]
    comps = d["comparisons"]
    concl = d["conclusions"]
    task_s = models["task_only"]["summary"]
    rest_s = models["rest_only"]["summary"]
    win_s = models["winner_plus_struct"]["summary"]
    nnls_s = models["nnls_task_rest"]["summary"]
    winner = meta["winner"]["form"]
    repro = meta["reference_reproduction"]
    rest = meta["rest_source"]
    val_pub = rest.get("validation_vs_exp12_public_bandpassed_release")
    val_ex = rest.get("validation_vs_full_file_exact_sample")
    survival = meta.get("gain_survival")
    comp12 = meta.get("exp12_comparison") or {}
    n = meta["n"]

    def delta_sentence(key):
        c = comps[key]
        direction = "higher" if c["median_delta_r_b_minus_a"] > 0 else "lower"
        excl = "interval excludes zero" if (c["delta_r_ci95"][0] > 0 or c["delta_r_ci95"][1] < 0) else "interval includes zero"
        return (
            f"paired median Δr = {c['median_delta_r_b_minus_a']:+.4f} "
            f"(95% split-design interval {c['delta_r_ci95'][0]:+.4f} to {c['delta_r_ci95'][1]:+.4f}), "
            f"{direction} in {c['n_reps_b_better_r']}/20 split designs, {excl}; "
            f"ΔR² = {c['median_delta_r2_b_minus_a']:+.4f}, ΔMAE = {c['median_delta_mae_b_minus_a']:+.3f}, "
            f"Δ high/low formula = {c['median_delta_hi_lo_formula_b_minus_a']:+.2f} points, "
            f"Δ high/low empirical = {c['median_delta_hi_lo_empirical_b_minus_a']:+.2f} points."
        )

    repro_line = (
        f"Exp 10 published all-7-task Schaefer-200 family-batch reference (n={repro['exp10_reference']['n']}): "
        f"median r = {repro['exp10_reference']['median_r']:.4f}. "
        f"Exp 13 task-only reference on the same {n} rows: median r = {task_s['r']['median']:.4f} "
        f"(95% split-design range {task_s['r']['ci95_low']:.4f} to {task_s['r']['ci95_high']:.4f}); "
        f"Δr vs Exp 10 = {repro['delta_r_our_minus_exp10']:+.6f}. {repro['note']}"
    )
    val_parts = []
    if val_pub:
        val_parts.append(
            f"Compared with the Experiment 12 public bandpassed release on the same {val_pub['n_subjects']} subjects: "
            f"aggregate edge Pearson r = {val_pub['aggregate_edge_pearson_r']:.4f}, per-subject median r = "
            f"{val_pub['per_subject_edge_pearson_r_median']:.4f}, mean |edge difference| = "
            f"{val_pub['mean_abs_edge_diff']:.4f}; mean Fisher-z {val_pub['mean_edge_fisher_z_exact_s3']:.4f} exact S3 vs "
            f"{val_pub['mean_edge_fisher_z_public_bandpassed']:.4f} public bandpassed."
        )
    if val_ex:
        val_parts.append(
            f"Streaming check against full-file nibabel extraction on {val_ex['n_subjects']} subjects: "
            f"edge Pearson r = {val_ex['edge_pearson_r_mean']:.8f}, max |edge difference| = {val_ex['max_abs_edge_diff']:.6f}."
        )
    val_line = " ".join(val_parts)
    run_note = ", ".join(f"{k} run(s): {v}" for k, v in rest["run_counts"].items())
    surv_stmt = survival["statement"] if survival else "Experiment 12 comparison unavailable."
    surv_ok = bool(survival and survival.get("survives"))

    exp13_log = f'''<!-- EXP13_LOG_START -->
      <h3>Experiment 13 — Exact S3 rest FC re-extraction on the all-7-task Schaefer-200 stack</h3>
      <p class="note">2027-01-01 · Complete · HCP Young Adult n={n} (same 960 as Experiments 10 and 12) · 20 family-batch-grouped 10-fold split designs · Exact Experiment 11 S3 pipeline at Schaefer-200, no extra bandpass · No subject rows or raw data committed</p>
      <p><strong>Question.</strong> Experiment 12 found that an NNLS stack of the task-stack score and a rest-only score improved median r by +0.0199 over the 0.6391 task-only reference, but its rest FC came from a public release with an extra 0.009–0.08 Hz bandpass. Experiment 13 re-extracts rest FC for the same 960 subjects straight from HCP S3 with the exact Experiment 11 pipeline and repeats the full Experiment 12 protocol.</p>
      <div class="cols">
        <div class="box">
          <h3>What changed: rest FC straight from S3</h3>
          <ul class="plain">
            <li><strong>Cohort:</strong> same {n} HCP-YA subjects as Experiments 10 and 12 (target mean {meta['target_mean']:.4f}, SD {meta['target_sd']:.4f}; age mean {meta['age_mean']:.2f}; male fraction {meta['male_fraction']:.3f}).</li>
            <li><strong>Rest FC:</strong> four MSMAll ICA-FIX resting runs (<code>Atlas_MSMAll_hp2000_clean.dtseries.nii</code>) streamed directly from HCP open-access S3 with S3 Range requests over the 59,412 cortical grayordinates, reduced to parcel means with the same cached Schaefer-200 matrix and label-0 fill as Experiment 12, then per-run Pearson r clipped ±0.9999, Fisher-z, mean over runs, upper triangle 19,900 edges. No extra bandpass filter. Run counts: {esc(run_note)}.</li>
            <li><strong>Raw data handling:</strong> each run was streamed in chunks and discarded; only one 19,900-edge vector per subject is cached outside git in <code>~/hcp_cache/exp13</code>.</li>
            <li><strong>Everything else identical to Experiment 12:</strong> same task stack (1,400 features), same structural block (617 features), same covariates (age, sex, 7 task motion summaries), same 20 family-batch-grouped 10-fold split designs and seeds, same nested alpha tuning, blend calibration and NNLS fitting inside outer-training folds only.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Validation and protocol</h3>
          <ul class="plain">
            <li><strong>Exactness:</strong> {esc(val_line)}</li>
            <li><strong>Task-only reference:</strong> {esc(repro_line)}</li>
            <li><strong>Forms:</strong> (a) plain feature concat of the 7 task blocks and 19,900 rest edges; (b) per-block ridge scores blended (7 task base scores + rest score, nested convex blend with slope/intercept calibration); (c) NNLS stack of the task-stack ridge score and rest-only ridge score with a free intercept. Rest-only reverse check on the same 960 rows. Structural block added to whichever rest+task form wins.</li>
            <li><strong>Paired deltas:</strong> candidate minus baseline on identical split designs; 95% interval is the 2.5–97.5 percentile across the 20 split designs (split-design spread, not a subject-sampling CI).</li>
            <li><strong>Owner decision rule:</strong> {esc('The primary hero statistic moves from 0.6444 to the new NNLS task+rest stack number because the gain survives on this identical-preprocessing rest block.' if legacy_hero else 'The 0.6444 Exp 11 hero was held until this re-extraction. The NNLS gain survived; concurrent Experiments 14–17 have since advanced the site record hero to 0.6711 (Exp 17 seven-input stack), so this pass keeps that higher record and adds the Exp 13 exact-S3 result stat card and section.')}</li>
          </ul>
        </div>
      </div>

'''
    anchor_log = "<!-- EXP12_LOG_START -->"
    if anchor_log not in page:
        raise SystemExit("EXP12 log anchor not found; site changed?")
    page = page.replace(anchor_log, exp13_log + anchor_log, 1)

    exp13_findings = f'''<!-- EXP13_FINDINGS_START -->
      <h2>Real numbers — Experiment 13</h2>
      <p class="note">All rows are medians over 20 family-batch-grouped 10-fold split designs on n={n} HCP Young Adults. 95% ranges are the 2.5–97.5 percentiles across split designs. Formula high/low accuracy = 50% + arcsin(r)/π from each split's r; empirical high/low uses the fold-training median threshold. Target: CogTotalComp_AgeAdj. Rest FC is exact S3 MSMAll hp2000_clean at Schaefer-200; no subject rows are stored.</p>

      <p style="margin-top:10px"><strong>Did the NNLS gain survive?</strong> {esc(surv_stmt)} Exp 12 public-release NNLS median r = {comp12.get('nnls_median_r_exp12', float('nan')):.4f} (Δr {comp12.get('nnls_delta_r_exp12', float('nan')):+.4f}); Exp 13 exact-S3 NNLS median r = {comp12.get('nnls_median_r_exp13', float('nan')):.4f} (Δr {comp12.get('nnls_delta_r_exp13', float('nan')):+.4f}).</p>

      <h3>1. Task-only reference, rest forms, reverse check and structural add-on</h3>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Model</th><th class="num">n</th><th class="num">median r</th><th class="num">95% split-design range r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low formula</th><th class="num">high/low empirical</th></tr></thead>
          <tbody>{model_rows(d)}</tbody>
        </table>
      </div>

      <h3 style="margin-top:26px">2. Paired deltas against the task-only reference (and structural add-on vs winner)</h3>
      <p class="note">Positive Δr/ΔR²/Δ high-low means the second named model is higher/better; negative ΔMAE means lower error. Paired by identical split design.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Contrast (B − A)</th><th class="num">paired designs</th><th class="num">median Δr</th><th class="num">95% split-design interval Δr</th><th class="num">B better</th><th class="num">median ΔR² (95% range)</th><th class="num">median ΔMAE (95% range)</th><th class="num">Δ high/low formula (95% range)</th><th class="num">Δ high/low empirical (95% range)</th></tr></thead>
          <tbody>{comparison_rows(d)}</tbody>
        </table>
      </div>

      <h3 style="margin-top:26px">3. Blend / NNLS weights (mean over 200 outer folds)</h3>
      {weights_html(d)}

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">
            <li><strong>Rest on top of the task stack:</strong> {esc(concl['rest_on_top_of_task_detail'])} Winner form: <code>{esc(winner)}</code> (median r = {concl['winner_median_r']:.4f}).</li>
            <li><strong>Form (a) concat vs task-only:</strong> {esc(delta_sentence('concat_task_rest_vs_task_only'))}</li>
            <li><strong>Form (b) per-block blend vs task-only:</strong> {esc(delta_sentence('blend_blocks_vs_task_only'))}</li>
            <li><strong>Form (c) NNLS task+rest vs task-only:</strong> {esc(delta_sentence('nnls_task_rest_vs_task_only'))}</li>
            <li><strong>Rest-only reverse check:</strong> median r = {rest_s['r']['median']:.4f} vs task-only {task_s['r']['median']:.4f}; {esc(delta_sentence('rest_only_vs_task_only'))}</li>
            <li><strong>Structural add-on to winning form:</strong> winner+structural median r = {win_s['r']['median']:.4f}; {esc(delta_sentence('winner_plus_struct_vs_winner'))} Versus task-only: {esc(delta_sentence('winner_plus_struct_vs_task_only'))}</li>
            <li><strong>Interval check:</strong> any rest form interval excluding zero = {esc(concl['any_rest_form_interval_excludes_zero'])}; per form {esc(concl['intervals_excluding_zero_by_form'])}. Structural add-on interval excluding zero = {esc(concl['structural_addon']['interval_excludes_zero'])}.</li>
            <li><strong>Exp 12 context:</strong> task-only 0.6391 in both; rest-only {comp12.get('rest_only_median_r_exp12', float('nan')):.4f} → {comp12.get('rest_only_median_r_exp13', float('nan')):.4f}; concat {comp12.get('concat_median_r_exp12', float('nan')):.4f} → {comp12.get('concat_median_r_exp13', float('nan')):.4f}; blend {comp12.get('blend_median_r_exp12', float('nan')):.4f} → {comp12.get('blend_median_r_exp13', float('nan')):.4f}; NNLS {comp12.get('nnls_median_r_exp12', float('nan')):.4f} → {comp12.get('nnls_median_r_exp13', float('nan')):.4f}; structural-on-winner {comp12.get('structural_plus_winner_median_r_exp12', float('nan')):.4f} → {comp12.get('structural_plus_winner_median_r_exp13', float('nan')):.4f}.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and what is still unconfirmed</h3>
          <ul class="plain">
            <li><strong>One cohort only:</strong> HCP Young Adults only; no external replication. No record claim is made.</li>
            <li><strong>Rest preprocessing:</strong> rest FC is now exact S3 MSMAll ICA-FIX hp2000_clean at Schaefer-200 with no extra bandpass. {esc(val_line)}</li>
            <li><strong>Run coverage:</strong> {esc(run_note)}; all available runs were averaged in Fisher-z. The same 960 subjects as Experiments 10 and 12 are kept.</li>
            <li><strong>Family proxy:</strong> public Brainmarks family-disjoint batches, not exact Pedigree_ID leave-one-family-out (restricted).</li>
            <li><strong>Uncertainty:</strong> 20 split designs share the same subjects and batches; ranges measure split-design spread, not sampling uncertainty across people.</li>
            <li><strong>Structural block:</strong> Exp 8 structural recipe remapped to Schaefer-200 parcels; only one structural recipe was tested.</li>
            <li><strong>Rest-only covariates:</strong> uses the task-stack covariate set (age, sex, 7 task motion summaries), not Experiment 11's rest-motion covariate, so the pair isolates feature blocks under identical covariates.</li>
            <li><strong>Scope:</strong> ridge-based models only; elastic net, kernel ridge, nonlinear models and diffusion blocks were not tested here.</li>
            <li>Aggregate JSON: <a href="exp13_results.json">exp13_results.json</a> · scripts <code>experiments/exp13_hcp_rest_s3/exp13_common.py</code>, <code>extract_exp13.py</code>, <code>run_exp13.py</code>, <code>aggregate_exp13.py</code>, <code>site_update_exp13.py</code>, <code>notebook_update_exp13.py</code>.</li>
          </ul>
        </div>
      </div>

'''
    anchor_find = "<!-- EXP12_FINDINGS_START -->"
    if anchor_find not in page:
        raise SystemExit("EXP12 findings anchor not found; site changed?")
    page = page.replace(anchor_find, exp13_findings + anchor_find, 1)

    # Queue
    q_open = '<ol class="queue">\n'
    if q_open not in page:
        raise SystemExit("queue anchor not found; site changed?")
    q_item = (
        f'        <li><strong>Experiment 13 — Exact S3 rest FC re-extraction on the all-7-task Schaefer-200 stack (complete).</strong> '
        f'n={n}, 20 family-batch-grouped 10-fold split designs, exact Experiment 11 S3 pipeline at Schaefer-200 (no extra bandpass). '
        f'Task-only reference median r = {task_s["r"]["median"]:.4f}; winner {esc(winner)} median r = {meta["winner"]["median_r"]:.4f}; '
        f'NNLS Δr vs task-only = {comps["nnls_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f} '
        f'(95% interval {comps["nnls_task_rest_vs_task_only"]["delta_r_ci95"][0]:+.4f} to {comps["nnls_task_rest_vs_task_only"]["delta_r_ci95"][1]:+.4f}, '
        f'{comps["nnls_task_rest_vs_task_only"]["n_reps_b_better_r"]}/20 better); '
        f'concat {comps["concat_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f}, blend {comps["blend_blocks_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f}; '
        f'rest-only r = {rest_s["r"]["median"]:.4f}; structural add-on Δr vs winner = {comps["winner_plus_struct_vs_winner"]["median_delta_r_b_minus_a"]:+.4f}. '
        f'Gain survived = {surv_ok}. Single cohort; no record claim.</li>\n'
    )
    page = page.replace(q_open, q_open + q_item, 1)

    # Footer links and notes.
    old_link = "<code>experiments/results/exp12_results.json</code>.</p>"
    new_link = "<code>experiments/results/exp12_results.json</code>, <code>experiments/results/exp13_results.json</code>.</p>"
    if old_link not in page:
        raise SystemExit("footer link anchor not found; site changed?")
    page = page.replace(old_link, new_link, 1)
    old_data = "Experiment 12 rest FC from public LLNL/UCSD HCP-YA Schaefer-200 connectomes (bandpassed release; caveat noted above)."
    new_data = (
        "Experiment 12 rest FC from public LLNL/UCSD HCP-YA Schaefer-200 connectomes (bandpassed release; caveat noted above); "
        "Experiment 13 re-extracts rest FC straight from HCP S3 with the exact Experiment 11 pipeline (no extra bandpass) on the same 960 subjects."
    )
    if old_data not in page:
        raise SystemExit("footer data anchor not found; site changed?")
    page = page.replace(old_data, new_data, 1)
    old_footer = "Experiment 12 tests rest FC on top of the all-7-task Schaefer-200 task stack with concat, per-block blend, NNLS, a rest-only reverse check and one structural block."
    new_footer = (
        "Experiment 12 tests rest FC on top of the all-7-task Schaefer-200 task stack with concat, per-block blend, NNLS, "
        "a rest-only reverse check and one structural block; Experiment 13 repeats that protocol on exact S3 hp2000_clean rest FC."
    )
    if old_footer not in page:
        raise SystemExit("footer family anchor not found; site changed?")
    page = page.replace(old_footer, new_footer, 1)

    # Hero statistic: move the held 0.6444 primary only if the NNLS gain survives.
    # If concurrent experiments already advanced the site record, keep the higher
    # record and add Experiment 13 as its own stat cards below the record cards.
    hero_changed = False
    hero_cards_added = False
    if surv_ok:
        if legacy_hero:
            new_primary = (
                f'<div class="stat"><div class="num">{nnls_s["r"]["median"]:.4f}</div><div class="lab">Exp 13 new best · all-7-task '
                f'Schaefer-200 stack + resting-state FC (NNLS stack; the rest block is part of this stack) · exact S3 hp2000_clean rest FC, '
                f'n={n} · task-only reference {task_s["r"]["median"]:.4f}, paired Δr '
                f'{comps["nnls_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f} (95% interval '
                f'{comps["nnls_task_rest_vs_task_only"]["delta_r_ci95"][0]:+.4f} to {comps["nnls_task_rest_vs_task_only"]["delta_r_ci95"][1]:+.4f}, '
                f'{comps["nnls_task_rest_vs_task_only"]["n_reps_b_better_r"]}/20 designs better)</div></div>'
            )
            page = page.replace(old_primary_anchor, new_primary, 1)
            hero_changed = True
        else:
            stat_marker = "<!-- EXP12_STATS_START -->"
            if stat_marker not in page:
                raise SystemExit("stats anchor not found; site changed?")
            if "<!-- EXP13_STATS_START -->" not in page:
                val_r = val_ex["edge_pearson_r_mean"] if val_ex else float("nan")
                cards = (
                    "<!-- EXP13_STATS_START -->\n"
                    f'        <div class="stat"><div class="num">{nnls_s["r"]["median"]:.4f}</div><div class="lab">Exp 13 exact-S3 rest re-extraction · all-7-task '
                    f'Schaefer-200 stack + rest block (NNLS stack; the rest block is part of this stack) · task-only reference {task_s["r"]["median"]:.4f} · paired Δr '
                    f'{comps["nnls_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f} '
                    f'[{comps["nnls_task_rest_vs_task_only"]["delta_r_ci95"][0]:+.4f}, {comps["nnls_task_rest_vs_task_only"]["delta_r_ci95"][1]:+.4f}], '
                    f'{comps["nnls_task_rest_vs_task_only"]["n_reps_b_better_r"]}/20 · n={n}</div></div>\n'
                    f'        <div class="stat"><div class="num">{comps["nnls_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f}</div><div class="lab">Exp 13 NNLS gain vs Exp 12 +0.0199 '
                    f'(change {survival["change_in_nnls_gain"]:+.4f}) · survives on exact S3 hp2000_clean rest FC with no extra bandpass · '
                    f'streaming validation r = {val_r:.6f} vs full-file extraction</div></div>\n'
                    "        <!-- EXP13_STATS_END -->\n"
                )
                page = page.replace(stat_marker, cards + stat_marker, 1)
                hero_cards_added = True

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied exp13_results.json; hero_changed={hero_changed}; hero_cards_added={hero_cards_added}")


if __name__ == "__main__":
    main()
