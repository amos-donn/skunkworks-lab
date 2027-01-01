#!/usr/bin/env python3
"""Add Experiment 12 (rest FC on top of the all-7-task Schaefer-200 stack) to the flat site.

Reads experiments/results/exp12_results.json, inserts Experiment 12 above the
Experiment 11 log and findings anchors, updates hero, mission, queue and footer,
and copies the aggregate-only JSON to site/public/exp12_results.json.
Fails loudly if anchors are missing. No subject rows are copied.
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
            + ("; nested calibration slope/intercept "
               f"{m['mean_calibration_slope']:.3f}/{m['mean_calibration_intercept']:.3f}."
               if "mean_calibration_slope" in m else ".")
            + "</li>"
        )
    if not parts:
        return ""
    return "<ul class=\"plain\">" + "".join(parts) + "</ul>"


def main() -> None:
    d = json.loads((RES / "exp12_results.json").read_text())
    page = INDEX.read_text()
    if "<!-- EXP12_LOG_START -->" in page or "<!-- EXP12_FINDINGS_START -->" in page:
        raise SystemExit("Experiment 12 already present in site; restore clean index before rerun")
    shutil.copyfile(RES / "exp12_results.json", PUB / "exp12_results.json")

    meta = d["meta"]
    models = d["models"]
    comps = d["comparisons"]
    concl = d["conclusions"]
    task_s = models["task_only"]["summary"]
    rest_s = models["rest_only"]["summary"]
    win_s = models["winner_plus_struct"]["summary"]
    winner = meta["winner"]["form"]
    repro = meta["reference_reproduction"]
    rest = meta["rest_source"]
    validation = rest.get("spot_check_vs_exact_s3_pipeline")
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
        f"Exp 12 task-only reference on the same {n} rows: median r = {task_s['r']['median']:.4f} "
        f"(95% split-design range {task_s['r']['ci95_low']:.4f} to {task_s['r']['ci95_high']:.4f}); "
        f"Δr vs Exp 10 = {repro['delta_r_our_minus_exp10']:+.6f}. {repro['note']}"
    )
    val_line = ""
    if validation:
        val_line = (
            f"Spot-check on {validation['n_subjects']} subjects against exact S3 MSMAll hp2000_clean extraction: "
            f"edge Pearson r = {validation['edge_pearson_r_mean']:.4f}; mean |edge difference| = "
            f"{validation['mean_abs_edge_diff']:.4f}. The public release's extra bandpass raises mean edge magnitude "
            f"(mean Fisher-z {validation['mean_edge_fisher_z_public_release']:.4f} vs "
            f"{validation['mean_edge_fisher_z_exact']:.4f}), so this rest block is not identical to a raw "
            "Experiment 11-style extraction; downstream deltas must be read with that caveat."
        )
    run_note = ", ".join(f"{k} run(s): {v}" for k, v in rest["run_counts"].items())

    exp12_log = f'''<!-- EXP12_LOG_START -->
      <h3>Experiment 12 — Does resting-state FC add anything on top of the all-7-task Schaefer-200 task stack?</h3>
      <p class="note">2027-01-01 · Complete · HCP Young Adult n={n} (all 7 task families complete, all four rest runs, CogTotalComp_AgeAdj) · 20 family-batch-grouped 10-fold split designs · No subject rows or raw data committed</p>
      <p><strong>Question.</strong> Experiment 10's all-7-task Schaefer-200 concatenated task stack reached family-batch-grouped median r = 0.6391 on 960 HCP subjects. Does resting-state FC add anything on top of that stack? Test three forms — plain feature concat, per-block ridge score blend, and NNLS stack of task and rest scores — plus a rest-only reverse check on the same rows and one structural block on the winning combination.</p>
      <div class="cols">
        <div class="box">
          <h3>Cohort, data and protocol</h3>
          <ul class="plain">
            <li><strong>Cohort:</strong> n={n} HCP-YA subjects with all 7 task families, finite <code>CogTotalComp_AgeAdj</code>, and all four resting runs extracted. This matches Exp 10's 960-row reference cohort (target mean {meta['target_mean']:.4f}, SD {meta['target_sd']:.4f}; age mean {meta['age_mean']:.2f}; male fraction {meta['male_fraction']:.3f}).</li>
            <li><strong>Task stack:</strong> 7 task activation contrasts (wm, relational, social, motor, language, emotion, gambling) at Schaefer-200 cortical parcels, 1,400 features; subject block z-scored and concatenated exactly as Exp 10.</li>
            <li><strong>Rest FC:</strong> 19,900 Schaefer-200 upper-triangle edges, all available rest runs averaged in Fisher-z (clip ±0.9999, Fisher-z, mean over runs; same post-correlation edge treatment as Exp 11). Run counts in the public release: {esc(run_note)}. <strong>Caveat:</strong> the public LLNL/UCSD release adds a 0.009–0.08 Hz bandpass filter; {esc(val_line)}</li>
            <li><strong>Structural block:</strong> 617 features in four measurement blocks — cortical thickness (200), midthickness surface area (200), T1w/T2w myelin (200), 17 FreeSurfer aseg subcortical volumes — using the Exp 8 recipe remapped to Schaefer-200 parcels.</li>
            <li><strong>Outer CV:</strong> 20 family-batch-grouped 10-fold split designs (whole family-disjoint Brainmarks batches per fold; seeds 20261231 + 1000×rep). Covariates for every model: age, sex and 7 task motion summaries. Inner alpha tuning is subject-unique 4-fold CV inside outer-training folds only.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Three rest forms, reverse check and structural add-on</h3>
          <ul class="plain">
            <li><strong>Task-only reference:</strong> ridge on concatenated 7 task blocks (summed residualised block Grams), identical to Exp 10's ridge concat.</li>
            <li><strong>Form (a) plain feature concat:</strong> ridge on the 7 task blocks plus 19,900 rest edges (one shared alpha, inner 4-fold CV).</li>
            <li><strong>Form (b) per-block ridge scores blended:</strong> fit a base ridge score for each of the 7 task blocks and for rest alone; blend the 8 scores with nonnegative simplex weights plus linear slope/intercept calibration fitted on inner out-of-fold scores inside each outer-training fold.</li>
            <li><strong>Form (c) NNLS stack:</strong> nonnegative least-squares blend of the task-stack ridge score and the rest-only ridge score, with a free intercept, fitted on inner out-of-fold scores inside each outer-training fold.</li>
            <li><strong>Rest-only reverse check:</strong> ridge on rest edges alone with the same 960 rows, same covariates, same edge treatment and same 20 split designs.</li>
            <li><strong>Structural add-on:</strong> the winning rest+task form gets the structural block using the same nested protocol (concat Gram sum, extra blend score, or extra NNLS score).</li>
            <li><strong>Paired deltas:</strong> candidate minus baseline on identical split designs; 95% interval is the 2.5–97.5 percentile across the 20 split designs (split-design spread, not a subject-sampling CI).</li>
          </ul>
        </div>
      </div>
      <p class="note" style="margin-top:10px"><strong>Reference reproduction:</strong> {esc(repro_line)}</p>

'''
    anchor_log = "<!-- EXP11_LOG_START -->"
    if anchor_log not in page:
        raise SystemExit("EXP11 log anchor not found; site changed?")
    page = page.replace(anchor_log, exp12_log + anchor_log, 1)

    exp12_findings = f'''<!-- EXP12_FINDINGS_START -->
      <h2>Real numbers — Experiment 12</h2>
      <p class="note">All rows are medians over 20 family-batch-grouped 10-fold split designs on n={n} HCP Young Adults. 95% ranges are the 2.5–97.5 percentiles across split designs. Formula high/low accuracy = 50% + arcsin(r)/π from each split's r; empirical high/low uses the fold-training median threshold. Target: CogTotalComp_AgeAdj. No subject rows are stored.</p>

      <h3>1. Task-only reference, rest forms, reverse check and structural add-on</h3>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Model</th><th class="num">n</th><th class="num">median r</th><th class="num">95% split-design range r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low formula</th><th class="num">high/low empirical</th></tr></thead>
          <tbody>{model_rows(d)}</tbody>
        </table>
      </div>
      <p class="note" style="margin-top:8px">{esc(repro_line)}</p>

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
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and what is still unconfirmed</h3>
          <ul class="plain">
            <li><strong>One cohort only:</strong> HCP Young Adults only; no external replication. No record claim is made.</li>
            <li><strong>Rest preprocessing caveat:</strong> rest FC comes from the public LLNL/UCSD Schaefer-200 connectome release (non-GSR) with an extra 0.009–0.08 Hz bandpass; Experiment 11 used HCP MSMAll ICA-FIX hp2000_clean without that extra bandpass. The same post-correlation edge treatment was applied. {esc(val_line)}</li>
            <li><strong>Run coverage:</strong> {esc(run_note)}; all available runs were averaged in Fisher-z. The three subjects with three release runs were kept to preserve the Exp 10 960-row cohort.</li>
            <li><strong>Family proxy:</strong> public Brainmarks family-disjoint batches, not exact Pedigree_ID leave-one-family-out (restricted).</li>
            <li><strong>Uncertainty:</strong> 20 split designs share the same subjects and batches; ranges measure split-design spread, not sampling uncertainty across people.</li>
            <li><strong>Structural block:</strong> Exp 8 structural recipe remapped to Schaefer-200 parcels; only one structural recipe was tested.</li>
            <li><strong>Rest-only covariates:</strong> uses the task-stack covariate set (age, sex, 7 task motion summaries), not Experiment 11's rest-motion covariate, so the pair isolates feature blocks under identical covariates.</li>
            <li><strong>Scope:</strong> ridge-based models only; elastic net, kernel ridge, nonlinear models and diffusion blocks were not tested here.</li>
            <li>Aggregate JSON: <a href="exp12_results.json">exp12_results.json</a> · scripts <code>experiments/exp12_hcp_rest_stack/extract_exp12.py</code>, <code>run_exp12.py</code>, <code>aggregate_exp12.py</code>, <code>site_update_exp12.py</code>, <code>notebook_update_exp12.py</code>.</li>
          </ul>
        </div>
      </div>

'''
    anchor_find = "<!-- EXP11_FINDINGS_START -->"
    if anchor_find not in page:
        raise SystemExit("EXP11 findings anchor not found; site changed?")
    page = page.replace(anchor_find, exp12_findings + anchor_find, 1)

    # Mission sentence: append to the end of the mission paragraph.
    old_mission_end = "subject-unique beside it.</p>\n      </div>\n      <div class=\"stats\">"
    new_mission_end = (
        "subject-unique beside it. Experiment 12 tests whether resting-state FC adds anything on top of the "
        "all-7-task Schaefer-200 task stack on the same 960 HCP subjects, using concat, per-block blend and NNLS "
        "forms, a rest-only reverse check, one structural block, and paired split-design deltas.</p>\n"
        "      </div>\n      <div class=\"stats\">"
    )
    if old_mission_end not in page:
        raise SystemExit("mission anchor not found; site changed?")
    page = page.replace(old_mission_end, new_mission_end, 1)

    # Hero stats: add an Experiment 12 stat group beside the existing stats
    # without removing the other chat's Experiment 11 sweep stats.
    start_stats = page.index('      <div class="stats">')
    end_stats = page.index("\n      </div>", start_stats)
    win_c = comps["winner_plus_struct_vs_winner"]
    best_c = comps.get(f"{winner}_vs_task_only", comps["blend_blocks_vs_task_only"])
    new_stats = (
        "\n        <!-- EXP12_STATS_START -->\n"
        f"        <div class=\"stat\"><div class=\"num\">{task_s['r']['median']:.4f}</div><div class=\"lab\">Exp 12 task-only reference median r · all-7-task Schaefer-200 stack, HCP n={n}, family-batch-grouped folds · range {task_s['r']['ci95_low']:.4f} to {task_s['r']['ci95_high']:.4f}</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{best_c['median_delta_r_b_minus_a']:+.4f}</div><div class=\"lab\">Exp 12 winning rest form ({esc(winner)}) − task-only paired median Δr · 95% split-design interval {best_c['delta_r_ci95'][0]:+.4f} to {best_c['delta_r_ci95'][1]:+.4f}</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{win_c['median_delta_r_b_minus_a']:+.4f}</div><div class=\"lab\">Exp 12 structural block − winning rest+task form paired median Δr · 95% split-design interval {win_c['delta_r_ci95'][0]:+.4f} to {win_c['delta_r_ci95'][1]:+.4f}</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{rest_s['r']['median']:.4f}</div><div class=\"lab\">Exp 12 rest-only reverse check median r · same {n} rows, covariates and 20 split designs</div></div>\n"
        "        <!-- EXP12_STATS_END -->"
    )
    page = page[:end_stats] + new_stats + page[end_stats:]

    # Queue
    q_open = '<ol class="queue">\n'
    if q_open not in page:
        raise SystemExit("queue anchor not found; site changed?")
    q_item = (
        f'        <li><strong>Experiment 12 — Rest FC on top of the all-7-task Schaefer-200 stack (complete).</strong> '
        f'n={n}, 20 family-batch-grouped 10-fold split designs. Task-only reference median r = {task_s["r"]["median"]:.4f}; '
        f'winning rest form ({esc(winner)}) median r = {meta["winner"]["median_r"]:.4f}; '
        f'rest forms vs task-only paired Δr: concat {comps["concat_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f}, '
        f'blend {comps["blend_blocks_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f}, '
        f'NNLS {comps["nnls_task_rest_vs_task_only"]["median_delta_r_b_minus_a"]:+.4f}; '
        f'rest-only reverse check r = {rest_s["r"]["median"]:.4f}; structural add-on Δr vs winner = '
        f'{win_c["median_delta_r_b_minus_a"]:+.4f} (95% interval {win_c["delta_r_ci95"][0]:+.4f} to {win_c["delta_r_ci95"][1]:+.4f}). '
        f'Rest preprocessing caveat and single-cohort limits on site and notebook; no record claim.</li>\n'
    )
    page = page.replace(q_open, q_open + q_item, 1)

    # Footer links and notes
    old_link = "<code>experiments/results/exp11_results.json</code>.</p>"
    new_link = "<code>experiments/results/exp11_results.json</code>, <code>experiments/results/exp12_results.json</code>.</p>"
    if old_link not in page:
        raise SystemExit("footer link anchor not found; site changed?")
    page = page.replace(old_link, new_link, 1)
    old_data = "full 1,079-subject rest checks in Experiment 11)."
    new_data = (
        "full 1,079-subject rest checks in Experiment 11); Experiment 12 rest FC from public LLNL/UCSD "
        "HCP-YA Schaefer-200 connectomes (bandpassed release; caveat noted above)."
    )
    if old_data not in page:
        raise SystemExit("footer data anchor not found; site changed?")
    page = page.replace(old_data, new_data, 1)
    old_footer = "Experiment 11 task/atlas sweep adds Schaefer-100/200/400/600/1000, structural blocks and diffusion connectivity (diffusion native Glasser-360)."
    new_footer = (
        "Experiment 11 task/atlas sweep adds Schaefer-100/200/400/600/1000, structural blocks and diffusion "
        "connectivity (diffusion native Glasser-360). Experiment 12 tests rest FC on top of the all-7-task "
        "Schaefer-200 task stack with concat, per-block blend, NNLS, a rest-only reverse check and one structural block."
    )
    if old_footer not in page:
        raise SystemExit("footer family anchor not found; site changed?")
    page = page.replace(old_footer, new_footer, 1)

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied exp12_results.json")


if __name__ == "__main__":
    main()
