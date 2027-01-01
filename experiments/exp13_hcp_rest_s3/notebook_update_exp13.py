#!/usr/bin/env python3
"""Append Experiment 13 section (with tables) to notebook/LAB_NOTEBOOK.md."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"

MODEL_LABEL = {
    "task_only": "All-7-task stack (reference, Schaefer-200 ridge concat)",
    "rest_only": "Rest-only on same 960 rows (reverse check)",
    "concat_task_rest": "Form (a) plain feature concat: task stack + rest edges",
    "blend_blocks": "Form (b) per-block ridge scores blended",
    "nnls_task_rest": "Form (c) NNLS stack: task score + rest score",
    "winner_plus_struct": "Winning rest+task form + structural block",
}
COMPARE_LABEL = {
    "concat_task_rest_vs_task_only": "Form (a) concat − task-only reference",
    "blend_blocks_vs_task_only": "Form (b) per-block blend − task-only reference",
    "nnls_task_rest_vs_task_only": "Form (c) NNLS stack − task-only reference",
    "rest_only_vs_task_only": "Rest-only − task-only reference (reverse check)",
    "winner_plus_struct_vs_task_only": "Winning form + structural − task-only reference",
    "winner_plus_struct_vs_winner": "Winning form + structural − winning form",
}


def main() -> None:
    d = json.loads((RES / "exp13_results.json").read_text())
    meta = d["meta"]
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

    model_rows = []
    for key in MODEL_LABEL:
        m = models.get(key)
        if not m:
            continue
        s = m["summary"]
        model_rows.append(
            f"| {MODEL_LABEL[key]} | {s['n_features']:,} | {s['r']['median']:.4f} ({s['r']['ci95_low']:.4f} to {s['r']['ci95_high']:.4f}) | "
            f"{s['r2']['median']:.4f} | {s['mae']['median']:.2f} | {s['hi_lo_formula']['median']:.2f}% | "
            f"{s['hi_lo_empirical']['median']:.2f}% |"
        )
    comp_rows = []
    for key, c in comps.items():
        if not c:
            continue
        comp_rows.append(
            f"| {COMPARE_LABEL.get(key, key)} | {c['n_paired_reps']} | {c['median_delta_r_b_minus_a']:+.4f} | "
            f"{c['delta_r_ci95'][0]:+.4f} to {c['delta_r_ci95'][1]:+.4f} | {c['n_reps_b_better_r']}/20 | "
            f"{c['median_delta_r2_b_minus_a']:+.4f} ({c['delta_r2_ci95'][0]:+.4f} to {c['delta_r2_ci95'][1]:+.4f}) | "
            f"{c['median_delta_mae_b_minus_a']:+.3f} ({c['delta_mae_ci95'][0]:+.3f} to {c['delta_mae_ci95'][1]:+.3f}) | "
            f"{c['median_delta_hi_lo_formula_b_minus_a']:+.2f} ({c['delta_hi_lo_formula_ci95'][0]:+.2f} to {c['delta_hi_lo_formula_ci95'][1]:+.2f}) | "
            f"{c['median_delta_hi_lo_empirical_b_minus_a']:+.2f} ({c['delta_hi_lo_empirical_ci95'][0]:+.2f} to {c['delta_hi_lo_empirical_ci95'][1]:+.2f}) |"
        )
    weight_lines = []
    for key in ["blend_blocks", "nnls_task_rest", "winner_plus_struct"]:
        m = models.get(key)
        if not m or not m.get("mean_weights"):
            continue
        labels = m.get("weight_labels", [])
        vals = ", ".join(f"{lab} {w:.3f}" for lab, w in zip(labels, m["mean_weights"]))
        weight_lines.append(f"- **{MODEL_LABEL.get(key, key)} mean weights:** {vals}.")
        if "mean_calibration_slope" in m:
            weight_lines.append(
                f"- **{MODEL_LABEL.get(key, key)} calibration (mean slope/intercept):** "
                f"{m['mean_calibration_slope']:.3f} / {m['mean_calibration_intercept']:.3f}."
            )
        if "mean_intercept" in m:
            weight_lines.append(f"- **{MODEL_LABEL.get(key, key)} mean intercept:** {m['mean_intercept']:.3f}.")
    weight_text = "\n".join(weight_lines) if weight_lines else "No blend weights for concat/ridge-only forms."

    def delta_sentence(key, name):
        c = comps[key]
        direction = "higher" if c["median_delta_r_b_minus_a"] > 0 else "lower"
        excl = "interval excludes zero" if (c["delta_r_ci95"][0] > 0 or c["delta_r_ci95"][1] < 0) else "interval includes zero"
        return (
            f"**{name}:** paired median Δr = {c['median_delta_r_b_minus_a']:+.4f} "
            f"(95% split-design interval {c['delta_r_ci95'][0]:+.4f} to {c['delta_r_ci95'][1]:+.4f}); "
            f"{direction} in {c['n_reps_b_better_r']}/20 split designs; {excl}; "
            f"ΔR² = {c['median_delta_r2_b_minus_a']:+.4f}, ΔMAE = {c['median_delta_mae_b_minus_a']:+.3f}, "
            f"Δ high/low formula = {c['median_delta_hi_lo_formula_b_minus_a']:+.2f} points, "
            f"Δ high/low empirical = {c['median_delta_hi_lo_empirical_b_minus_a']:+.2f} points."
        )

    repro_text = (
        f"Exp 10 published all-7-task Schaefer-200 family-batch reference (n={repro['exp10_reference']['n']}): "
        f"median r = {repro['exp10_reference']['median_r']:.4f}; Exp 13 task-only reference on the same {n} rows: "
        f"median r = {task_s['r']['median']:.4f} (95% split-design range {task_s['r']['ci95_low']:.4f} to "
        f"{task_s['r']['ci95_high']:.4f}); Δr vs Exp 10 = {repro['delta_r_our_minus_exp10']:+.6f}. {repro['note']}"
    )
    run_note = ", ".join(f"{k} run(s): {v}" for k, v in rest["run_counts"].items())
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
    val_text = " ".join(val_parts)
    surv_stmt = survival["statement"] if survival else "Experiment 12 comparison unavailable."
    ctx = (
        f"Exp 12 public-bandpassed release medians: rest-only {comp12.get('rest_only_median_r_exp12', float('nan')):.4f}, "
        f"concat {comp12.get('concat_median_r_exp12', float('nan')):.4f}, blend {comp12.get('blend_median_r_exp12', float('nan')):.4f}, "
        f"NNLS {comp12.get('nnls_median_r_exp12', float('nan')):.4f}, structural-on-winner "
        f"{comp12.get('structural_plus_winner_median_r_exp12', float('nan')):.4f}. "
        f"Exp 13 exact-S3 medians: rest-only {comp12.get('rest_only_median_r_exp13', float('nan')):.4f}, "
        f"concat {comp12.get('concat_median_r_exp13', float('nan')):.4f}, blend {comp12.get('blend_median_r_exp13', float('nan')):.4f}, "
        f"NNLS {comp12.get('nnls_median_r_exp13', float('nan')):.4f}, structural-on-winner "
        f"{comp12.get('structural_plus_winner_median_r_exp13', float('nan')):.4f}."
    )
    caveats = "\n".join(f"- {esc}" for esc in d["what_is_unconfirmed"])

    text = f"""

## Experiment 13 - Exact S3 rest FC re-extraction on the all-7-task Schaefer-200 task stack

**Date:** 2027-01-01. **Status:** complete. **Cohort:** same {n} HCP Young Adults as Experiments 10 and 12. **Target:** CogTotalComp_AgeAdj. **Outer CV:** 20 family-batch-grouped 10-fold split designs (whole family-disjoint batches per fold), seeds 20261231 + 1000×rep. **No subject rows, matrices or credentials are committed.**

**Question.** Experiment 12 found that NNLS stacking of the task-stack score and a rest-only score improved median r by +0.0199 over the 0.6391 task-only reference, but the rest FC came from a public release with an extra 0.009–0.08 Hz bandpass. Experiment 13 re-extracts rest FC for the same 960 subjects straight from HCP S3 with the exact Experiment 11 pipeline and repeats the full Experiment 12 protocol.

**Rest extraction.** Four MSMAll ICA-FIX resting runs (`rfMRI_REST{{1,2}}_{{LR,RL}}_Atlas_MSMAll_hp2000_clean.dtseries.nii`) were streamed directly from HCP open-access S3 with HTTP Range requests over the 59,412 cortical grayordinates (about 285 MB per run instead of the 439 MB full file); raw runs were processed in chunks and discarded. Parcel means used the same cached Schaefer-200 matrix and label-0 fill as Experiment 12; each run's Pearson r was clipped to ±0.9999, Fisher-z transformed, averaged over the four runs and reduced to the upper triangle (19,900 edges). No extra bandpass filter. Run counts: {run_note}. Only one 19,900-edge vector per subject is cached outside git in `~/hcp_cache/exp13`.

**Validation.** {val_text}

**Protocol.** Identical to Experiment 12: same 7 task activation blocks (1,400 features), same structural block (617 features), same covariates (age, sex, 7 task motion summaries), same nested alpha tuning, blend calibration and NNLS fitting inside outer-training folds only, same 20 family-batch-grouped 10-fold split designs. Three rest forms — (a) plain feature concat, (b) per-block ridge scores blended (7 task base scores + rest score, nested convex blend with slope/intercept calibration), (c) NNLS stack of task-stack score + rest-only score with intercept — plus rest-only reverse check on the same rows and one structural block on the winning form.

**Reference reproduction.** {repro_text}

### Table 1 — Task-only reference, rest forms, reverse check and structural add-on (medians over 20 family-batch-grouped split designs)

95% range is the 2.5–97.5 percentile across the 20 split designs (split-design spread, not a subject-sampling CI). Formula high/low accuracy = 50% + arcsin(r)/π computed from each split's r; empirical high/low uses the fold-training median threshold.

| Model | Features | median r (95% split-design range) | R² | MAE | high/low formula | high/low empirical |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(model_rows)}

### Table 2 — Paired comparisons across the 20 split designs

Positive Δr/ΔR²/Δ high-low means the second named model is higher/better; negative ΔMAE means lower error. Paired by identical split design.

| Contrast (B − A) | paired designs | median Δr | 95% split-design interval Δr | B better | median ΔR² (95% range) | median ΔMAE (95% range) | Δ high/low formula (95% range) | Δ high/low empirical (95% range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(comp_rows)}

### Table 3 — Blend and NNLS weights (mean over 200 outer folds)

{weight_text}

### Plain reading

- **Did the NNLS gain survive?** {surv_stmt}
- **Rest on top of the task stack:** {concl['rest_on_top_of_task_detail']} Winner form: `{winner}` (median r = {concl['winner_median_r']:.4f}).
- {delta_sentence('concat_task_rest_vs_task_only', 'Form (a) concat vs task-only')}
- {delta_sentence('blend_blocks_vs_task_only', 'Form (b) per-block blend vs task-only')}
- {delta_sentence('nnls_task_rest_vs_task_only', 'Form (c) NNLS task+rest vs task-only')}
- **Rest-only reverse check:** median r = {rest_s['r']['median']:.4f} vs task-only {task_s['r']['median']:.4f}; {delta_sentence('rest_only_vs_task_only', 'Rest-only vs task-only')}
- **Structural add-on to winning form:** winner+structural median r = {win_s['r']['median']:.4f}; {delta_sentence('winner_plus_struct_vs_winner', 'Winning form + structural vs winning form')} {delta_sentence('winner_plus_struct_vs_task_only', 'Winning form + structural vs task-only')}
- **Interval check:** any rest form interval excluding zero = {concl['any_rest_form_interval_excludes_zero']}; per form {concl['intervals_excluding_zero_by_form']}. Structural add-on interval excluding zero = {concl['structural_addon']['interval_excludes_zero']}.
- **Exp 12 vs Exp 13 medians:** {ctx}
- **Hero statistic:** the 0.6444 Exp 11 primary was held until this re-extraction; the NNLS gain survived (survived = {bool(survival and survival.get('survives'))}). Concurrent Experiments 14–17 have since advanced the site record hero to 0.6711 (Exp 17 seven-input stack), so this pass keeps the higher record and adds the Exp 13 exact-S3 result as a hero stat card and section.
- **No record claim:** one HCP-YA cohort only, no external replication; results are not a record.

### What is confirmed and what is still unconfirmed

{caveats}

#### Artifacts

- Scripts: `experiments/exp13_hcp_rest_s3/exp13_common.py`, `extract_exp13.py`, `run_exp13.py`, `aggregate_exp13.py`, `site_update_exp13.py`, `notebook_update_exp13.py`.
- Results JSON (aggregate only): `experiments/results/exp13_results.json`.
- Site: `site/public/index.html` (Experiment 13 section, tables and paired comparisons); JSON copy in `site/public/exp13_results.json`.
- Runtime data and matrices stay in `~/hcp_cache/exp13` outside the repository.

## Queue update after Experiment 13

- **Experiment 13 — Exact S3 rest FC re-extraction (complete).** n={n}, 20 family-batch-grouped 10-fold split designs, exact Experiment 11 S3 pipeline at Schaefer-200 (no extra bandpass). Task-only reference median r = {task_s['r']['median']:.4f}; winner ({winner}) median r = {meta['winner']['median_r']:.4f}; NNLS Δr vs task-only = {comps['nnls_task_rest_vs_task_only']['median_delta_r_b_minus_a']:+.4f} (95% interval {comps['nnls_task_rest_vs_task_only']['delta_r_ci95'][0]:+.4f} to {comps['nnls_task_rest_vs_task_only']['delta_r_ci95'][1]:+.4f}, {comps['nnls_task_rest_vs_task_only']['n_reps_b_better_r']}/20 better); concat {comps['concat_task_rest_vs_task_only']['median_delta_r_b_minus_a']:+.4f}, blend {comps['blend_blocks_vs_task_only']['median_delta_r_b_minus_a']:+.4f}; rest-only r = {rest_s['r']['median']:.4f}; structural add-on Δr vs winner = {comps['winner_plus_struct_vs_winner']['median_delta_r_b_minus_a']:+.4f}. {surv_stmt} Single cohort only; no record claim.
"""
    nb = NB.read_text()
    if "## Experiment 13 - Exact S3 rest FC re-extraction" in nb:
        raise SystemExit("Experiment 13 section already present")
    NB.write_text(nb.rstrip() + text)
    print("appended Experiment 13 section to", NB)


if __name__ == "__main__":
    main()
