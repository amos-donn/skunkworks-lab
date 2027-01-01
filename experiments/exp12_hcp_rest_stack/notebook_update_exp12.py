#!/usr/bin/env python3
"""Append Experiment 12 section (with tables) to notebook/LAB_NOTEBOOK.md."""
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
    d = json.loads((RES / "exp12_results.json").read_text())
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
        f"median r = {repro['exp10_reference']['median_r']:.4f}; Exp 12 task-only reference on the same {n} rows: "
        f"median r = {task_s['r']['median']:.4f} (95% split-design range {task_s['r']['ci95_low']:.4f} to "
        f"{task_s['r']['ci95_high']:.4f}); Δr vs Exp 10 = {repro['delta_r_our_minus_exp10']:+.6f}. {repro['note']}"
    )
    run_note = ", ".join(f"{k} run(s): {v}" for k, v in rest["run_counts"].items())
    val_text = ""
    if validation:
        val_text = (
            f"Spot-check on {validation['n_subjects']} subjects against exact S3 MSMAll hp2000_clean extraction: "
            f"edge Pearson r = {validation['edge_pearson_r_mean']:.4f}; mean |edge difference| = "
            f"{validation['mean_abs_edge_diff']:.4f}; mean Fisher-z {validation['mean_edge_fisher_z_public_release']:.4f} "
            f"in the public release vs {validation['mean_edge_fisher_z_exact']:.4f} exact. The release's extra bandpass "
            "changes edge magnitudes, so this rest block is not identical to an Experiment 11-style raw extraction."
        )
    caveats = "\n".join(f"- {esc}" for esc in d["what_is_unconfirmed"])

    text = f"""

## Experiment 12 - Does resting-state FC add anything on top of the all-7-task Schaefer-200 task stack?

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adults, n={n} (all 7 task families complete, all four extracted rest runs, finite CogTotalComp_AgeAdj). **Target:** CogTotalComp_AgeAdj. **Features:** 7 task activation blocks at Schaefer-200 (1,400 features) + 19,900 resting-state Schaefer-200 upper-triangle edges + one structural block (617 features: thickness, surface area, myelin, 17 subcortical volumes). **Outer CV:** 20 random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold), seeds 20261231 + 1000×rep. **No subject rows, matrices or credentials are committed.**

**Question.** Experiment 10's all-7-task Schaefer-200 concatenated task stack reached family-batch-grouped median r = 0.6391 on 960 HCP subjects. Does resting-state FC add anything on top of that stack? Test three forms — (a) plain feature concat, (b) per-block ridge scores blended, (c) NNLS stack of the task score and rest score — plus a rest-only reverse check on the same rows and one structural block on the winning combination, with paired deltas against the task-only reference.

**Cohort selection and reference.** The 1,079-subject rest cohort contains 990 subjects complete on all 7 tasks; {n} of them have all four extracted resting runs. Those {n} match Exp 10's 960-row reference cohort (target mean {meta['target_mean']:.4f}, SD {meta['target_sd']:.4f}; age mean {meta['age_mean']:.2f}; male fraction {meta['male_fraction']:.3f}) and reproduce the Experiment 10 task-only reference on the same rows.

{repro_text}

**Protocol.** Each feature block is z-scored within subject (row-wise) before modelling; the four structural measurement blocks are z-scored separately. Inside each outer-training fold, features and target are residualised on covariates (age, sex, 7 task motion summaries) with an intercept (training rows only), residual features are standardised on training rows, ridge is fitted on the residual target with alpha chosen by inner 4-fold subject-unique CV (MSE, alphas 0.01–100,000), and the linear covariate part is added back. No outer-test subject enters scaling, residualisation, alpha tuning, stack weights or calibration.

**Rest data and caveat.** Rest edges come from the public LLNL/UCSD Derived Products from HCP-YA fMRI release (Schaefer parcellation 200, non-GSR), first 200 cortical rows/cols of the 214×214 release matrices. Per-run Pearson r was clipped to ±0.9999, Fisher-z transformed, averaged over available runs and reduced to the upper triangle (19,900 edges) — the same post-correlation edge treatment as Experiment 11. Run counts in the release: {run_note}. {val_text} The release adds a 0.009–0.08 Hz bandpass filter that Experiment 11 did not use; this is a preprocessing difference, not just an edge-treatment difference.

**Structural block.** Exp 8 structural recipe remapped from Glasser-360 to Schaefer-200 parcels: cortical thickness (200), midthickness surface area (200), T1w/T2w myelin (200), 17 FreeSurfer aseg subcortical volumes.

**Three forms and reverse check:**
- **Form (a) plain feature concat:** ridge on summed residualised block Grams of the 7 task blocks + 19,900 rest edges (one shared alpha, inner 4-fold CV).
- **Form (b) per-block ridge scores blended:** base ridge score for each of the 7 task blocks and for rest alone; nonnegative simplex blend weights plus linear slope/intercept calibration fitted on inner out-of-fold scores inside each outer-training fold.
- **Form (c) NNLS stack:** nonnegative least-squares blend of the task-stack ridge score and the rest-only ridge score, with a free intercept, fitted on inner out-of-fold scores inside each outer-training fold.
- **Rest-only reverse check:** ridge on rest edges alone with the same {n} rows, same covariates (age, sex, 7 task motion summaries), same edge treatment and same 20 split designs.
- **Structural add-on:** the winning rest+task form gets the structural block using the same nested protocol.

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

- **Rest on top of the task stack:** {concl['rest_on_top_of_task_detail']} Winner form: `{winner}` (median r = {concl['winner_median_r']:.4f}).
- {delta_sentence('concat_task_rest_vs_task_only', 'Form (a) concat vs task-only')}
- {delta_sentence('blend_blocks_vs_task_only', 'Form (b) per-block blend vs task-only')}
- {delta_sentence('nnls_task_rest_vs_task_only', 'Form (c) NNLS task+rest vs task-only')}
- **Rest-only reverse check:** median r = {rest_s['r']['median']:.4f} vs task-only {task_s['r']['median']:.4f}; {delta_sentence('rest_only_vs_task_only', 'Rest-only vs task-only')}
- **Structural add-on to winning form:** winner+structural median r = {win_s['r']['median']:.4f}; {delta_sentence('winner_plus_struct_vs_winner', 'Winning form + structural vs winning form')} {delta_sentence('winner_plus_struct_vs_task_only', 'Winning form + structural vs task-only')}
- **Interval check:** any rest form interval excluding zero = {concl['any_rest_form_interval_excludes_zero']}; per form {concl['intervals_excluding_zero_by_form']}. Structural add-on interval excluding zero = {concl['structural_addon']['interval_excludes_zero']}.
- **No record claim:** one HCP-YA cohort only, no external replication; results are not a record.

### What is confirmed and what is still unconfirmed

{caveats}

#### Artifacts

- Scripts: `experiments/exp12_hcp_rest_stack/exp12_common.py`, `extract_exp12.py`, `run_exp12.py`, `aggregate_exp12.py`, `site_update_exp12.py`, `notebook_update_exp12.py`.
- Results JSON (aggregate only): `experiments/results/exp12_results.json`.
- Site: `site/public/index.html` (Experiment 12 section, tables and paired comparisons); JSON copy in `site/public/exp12_results.json`.
- Runtime data and matrices stay in `~/hcp_cache/exp12` outside the repository.

## Queue update after Experiment 12

- **Experiment 12 — Rest FC on top of the all-7-task Schaefer-200 task stack (complete).** n={n}, target CogTotalComp_AgeAdj, 20 family-batch-grouped 10-fold split designs. Task-only reference median r = {task_s['r']['median']:.4f}; winning rest form ({winner}) median r = {meta['winner']['median_r']:.4f}; rest forms vs task-only paired Δr: concat {comps['concat_task_rest_vs_task_only']['median_delta_r_b_minus_a']:+.4f}, blend {comps['blend_blocks_vs_task_only']['median_delta_r_b_minus_a']:+.4f}, NNLS {comps['nnls_task_rest_vs_task_only']['median_delta_r_b_minus_a']:+.4f}; rest-only reverse check median r = {rest_s['r']['median']:.4f}; structural add-on Δr vs winner = {comps['winner_plus_struct_vs_winner']['median_delta_r_b_minus_a']:+.4f} (95% interval {comps['winner_plus_struct_vs_winner']['delta_r_ci95'][0]:+.4f} to {comps['winner_plus_struct_vs_winner']['delta_r_ci95'][1]:+.4f}). Single cohort only; rest preprocessing caveat noted; no record claim.
"""
    nb = NB.read_text()
    if "## Experiment 12 - Does resting-state FC add anything" in nb:
        raise SystemExit("Experiment 12 section already present")
    NB.write_text(nb.rstrip() + text)
    print("appended Experiment 12 section to", NB)


if __name__ == "__main__":
    main()
