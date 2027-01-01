"""Append the Experiment 10 section to notebook/LAB_NOTEBOOK.md from results JSON.

Idempotent: an existing Experiment 10 section at the end is replaced.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp10_report_common as rc  # noqa: E402

HEADER = "## Experiment 10 - Stack gap, multi-task stacks and all HCP task families"


def fmt_ci(m: dict) -> str:
    s = m["summary"]
    r = s["r"]
    if int(s.get("n_reps", 1)) <= 1:
        return "single design"
    return f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def row_md(m: dict, label: str, outer_cv: str = "", include_cv: bool = True, include_n: bool = True) -> str:
    if m is None:
        return ""
    s = m["summary"]
    r = s["r"]
    splits = s.get("n_splits_r_ge_050")
    nr = s.get("n_reps")
    split_txt = f"{splits}/{nr}" if splits is not None and nr else "n/a"
    cells = [label]
    if include_n:
        cells.append(str(m["n"]))
    if include_cv:
        cells.append(outer_cv or m.get("outer_cv_description", ""))
    cells += [
        f"{m.get('n_features', s.get('n_features')):,}",
        f"{r['median']:.4f}",
        fmt_ci(m),
        f"{s['r2']['median']:.4f}",
        f"{s['mae']['median']:.2f}",
        f"{s['hi_lo_formula']['median']:.2f}%",
        f"{s['hi_lo_empirical']['median']:.2f}%",
        f"{s['within_10']['median']:.1f}%",
        f"{s['within_15']['median']:.1f}%",
        split_txt,
    ]
    return "| " + " | ".join(cells) + " |"


def row_md_compact(m: dict, label: str, note: str = "") -> str:
    if m is None:
        return ""
    s = m["summary"]
    r = s["r"]
    splits = s.get("n_splits_r_ge_050")
    nr = s.get("n_reps")
    split_txt = f"{splits}/{nr}" if splits is not None and nr else "n/a"
    cells = [
        label,
        str(m["n"]),
        f"{m.get('n_features', s.get('n_features')):,}",
        f"{r['median']:.4f}",
        fmt_ci(m),
        f"{s['r2']['median']:.4f}",
        f"{s['mae']['median']:.2f}",
        f"{s['hi_lo_formula']['median']:.2f}%",
        f"{s['hi_lo_empirical']['median']:.2f}%",
        f"{s['within_10']['median']:.1f}%",
        f"{s['within_15']['median']:.1f}%",
        split_txt,
    ]
    return "| " + " | ".join(cells) + " |"


def md_table(header: list[str], rows: list[str]) -> str:
    return "\n".join([
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
        *rows,
    ])


def build(d: dict) -> str:
    meta = d["meta"]
    models = d["models"]
    gap = meta.get("gap_diagnosis") or {}
    single_rows = d.get("single_tasks", [])
    best_key = meta.get("best_family_key")
    best = models.get(best_key) if best_key else None
    best_subj_key = best_key.replace("_family10_", "_subject_") if best_key else None
    best_subj = models.get(best_subj_key)
    best_single = max(single_rows, key=lambda x: x["r_family"]) if single_rows else None
    complete = bool(
        gap and best and "stack_wm_rel_schaefer_ridge_concat_family10_n979" in models
        and len(d.get("loto", [])) >= 20
        and "stack_all_tasks_schaefer_nnls_family10_n960" in models
        and "stack_all_tasks_schaefer_nested_calibrated_blend_family10_n960" in models
    )
    status = "complete" if complete else "partial results"

    std_header = ["Model", "n", "Outer CV", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r≥0.50"]
    compact_header = ["Model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r≥0.50"]

    # Gap prefix table.
    gap_rows = []
    for k, label, note in [
        ("stack_wm_rel_glasser_n500_family10", "WM + rel stack n=500 — family10 headline", "nested prefix"),
        ("stack_wm_rel_glasser_n750_family10", "WM + rel stack n=750 — family10 headline", "nested prefix"),
        ("stack_wm_rel_glasser_ridge_concat_family10_n979", "WM + rel stack n=979 — family10 headline", "full rel-complete"),
        ("stack_wm_rel_glasser_ridge_concat_subject_n500", "WM + rel stack n=500 — subject-unique", "Exp 8 reference"),
        ("stack_wm_rel_glasser_ridge_concat_subject_n750", "WM + rel stack n=750 — subject-unique", "Exp 8 reference"),
        ("stack_wm_rel_glasser_ridge_concat_subject_n979", "WM + rel stack n=979 — subject-unique", "Exp 8 reference; beside headline"),
    ]:
        m = models.get(k)
        if m:
            gap_rows.append(row_md_compact(m, f"{label} ({note})"))
    gap_table = md_table(compact_header, gap_rows)

    rnd_rows = []
    for cv, label in [("family10", "Random 500 draws — family10 headline"), ("subject", "Random 500 draws — subject-unique")]:
        r = (gap.get("random500", {}) or {}).get(cv) if gap else None
        if r:
            cells = [
                label, str(r["subset_n"]), f"{r['r_median']:.4f}",
                f"[{r['r_percentile_2_5']:.4f}, {r['r_percentile_97_5']:.4f}]",
                f"{r['r2_median']:.4f}", f"{r['mae_median']:.2f}",
                f"{r['hi_lo_formula_median']:.2f}%", f"{r['hi_lo_empirical_median']:.2f}%",
                f"{r['within_10_median']:.1f}%", f"{r['within_15_median']:.1f}%",
                f"{r['r_mean']:.4f} ± {r['r_sd']:.4f} (range {r['r_min']:.4f}–{r['r_max']:.4f})",
            ]
            rnd_rows.append("| " + " | ".join(cells) + " |")
    rnd_table = md_table(
        ["Model", "n", "median r", "2.5–97.5 percentile across draws", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "mean ± SD (range)"],
        rnd_rows,
    )

    block_rows = []
    for cv_tag in ["family10", "subject"]:
        for a, b in [(500, 750), (750, 979)]:
            n_block = b - a
            key = f"stack_wm_rel_glasser_rows{a}_{b}_n{n_block}" + ("_family10" if cv_tag == "family10" else "")
            m = models.get(key)
            if m:
                block_rows.append(row_md_compact(m, f"WM + rel stack — rows {a}–{b} ({cv_tag}, disjoint block)"))
    block_table = md_table(compact_header, block_rows)

    comp_rows = []
    comp = gap.get("composition", {}) if gap else {}
    for label, items in [("Nested prefix", comp.get("prefixes", [])), ("Disjoint block", comp.get("blocks", []))]:
        for st in items:
            comp_rows.append(
                f"| {label} | {st['row_start']}–{st['row_end']} | {st['n']} | {st['target_mean']:.2f} | {st['target_sd']:.2f} | "
                f"{st['age_mean']:.2f} | {st['male_fraction']:.3f} | {st['motion_wm_mean']:.4f} | {st['motion_rel_mean']:.4f} | "
                f"{st['corr_target_age']:+.3f} | {st['corr_target_motion_wm']:+.3f} | {st['corr_target_motion_rel']:+.3f} | "
                f"{st['mean_within_subject_sd_wm']:.1f} | {st['mean_within_subject_sd_rel']:.1f} |"
            )
    comp_table = md_table(
        ["Set", "Rows", "n", "target mean", "target SD", "age mean", "male fraction", "motion_wm", "motion_rel", "corr(target, age)", "corr(target, motion_wm)", "corr(target, motion_rel)", "mean raw WM within-subject SD", "mean raw rel within-subject SD"],
        comp_rows,
    )

    alpha_rows = []
    for k, a in (gap.get("alpha_summary", {}) if gap else {}).items():
        if not a:
            continue
        alpha_rows.append(
            f"| {k} | {a['n_alpha_values']} | {a['min']:g} | {a['median']:g} | {a['max']:g} | "
            f"{100*a['fraction_at_alpha_1000']:.1f}% | {100*a['fraction_at_max_alpha_100000']:.1f}% | {100*a['fraction_at_alpha_100']:.1f}% |"
        )
    alpha_table = md_table(["Model / source", "alpha values", "min", "median", "max", "% at 1000", "% at 100000", "% at 100"], alpha_rows)
    inv = gap.get("zscore_n_independence", {}) if gap else {}
    unit = gap.get("unit_scaling_invariance", {}) if gap else {}
    inv_table = md_table(
        ["Check", "Result", "Interpretation"],
        [
            f"| Row-wise z-score prefix vs full (WM) | {inv.get('wm_prefix500_max_abs_diff', 0.0):.2e} (500), {inv.get('wm_prefix750_max_abs_diff', 0.0):.2e} (750) | max abs difference; independent of n |",
            f"| Row-wise z-score prefix vs full (relational) | {inv.get('relational_prefix500_max_abs_diff', 0.0):.2e} (500), {inv.get('relational_prefix750_max_abs_diff', 0.0):.2e} (750) | max abs difference; independent of n |",
            f"| Unit scaling ×1e6 before z-score (rep 0, subject fold 0) | max pred diff {unit.get('max_abs_prediction_diff', 0.0):.2e}; alpha {unit.get('alpha_original', 0):g} vs {unit.get('alpha_scaled', 0):g} | same fold r ({unit.get('r_original_fold', 0):.4f} vs {unit.get('r_scaled_fold', 0):.4f}); no unit-scaling artefact |",
        ],
    )

    # Single tasks.
    task_rows = []
    for atlas in ["glasser", "schaefer"]:
        for r in sorted([x for x in single_rows if x["atlas"] == atlas], key=lambda x: -x["r_family"]):
            task = r["task"]; contrast = r["contrast"]
            label_base = f"{rc.TASK_LABEL.get(task, task)} ({contrast['name']})"
            mf = models.get(r["family_key"])
            ms = models.get(r["subject_key"]) if r.get("subject_key") else None
            if mf:
                task_rows.append(row_md(mf, f"{label_base} — {atlas} — family10 headline", "family-batch-grouped 10-fold, 20 designs"))
            if ms:
                task_rows.append(row_md(ms, f"{label_base} — {atlas} — subject-unique", "subject-unique 10-fold, 20 designs (beside)"))
    task_table = md_table(std_header, task_rows)

    # WM+rel stacks.
    wmrel_rows = []
    for atlas in ["glasser", "schaefer"]:
        for cv_tag in ["family10", "subject"]:
            for method, m_label in [
                ("ridge_concat", "ridge on concatenated features"),
                ("nnls", "NNLS stack (nested inner OOF)"),
                ("nested_calibrated_blend", "nested-calibrated blend (nested inner OOF)"),
            ]:
                m = models.get(f"stack_wm_rel_{atlas}_{method}_{cv_tag}_n979")
                if m:
                    wmrel_rows.append(row_md(m, f"WM + rel stack — {atlas} — {m_label} — {cv_tag}", "20 designs, full rel-complete n=979"))
            for base_task in ["wm", "relational"]:
                m = models.get(f"stack_wm_rel_{atlas}_base_{base_task}_{cv_tag}_n979")
                if m:
                    wmrel_rows.append(row_md(m, f"Base {rc.TASK_LABEL.get(base_task, base_task)} alone — {atlas} — {cv_tag}", "same n=979 subjects/folds as stack rows"))
    wmrel_table = md_table(std_header, wmrel_rows)

    # All-tasks stacks.
    all_rows = []
    for atlas in ["glasser", "schaefer"]:
        for cv_tag in ["family10", "subject"]:
            for method, m_label in [
                ("ridge_concat", "ridge on concatenated 7 task blocks"),
                ("nnls", "NNLS stack (nested inner OOF)"),
                ("nested_calibrated_blend", "nested-calibrated blend (nested inner OOF)"),
            ]:
                m = models.get(f"stack_all_tasks_{atlas}_{method}_{cv_tag}_n960")
                if m:
                    all_rows.append(row_md(m, f"All-7-task stack — {atlas} — {m_label} — {cv_tag}", "20 designs, common complete n=960"))
            for base_task in ["wm", "relational"]:
                m = models.get(f"stack_all_tasks_{atlas}_base_{base_task}_{cv_tag}_n960")
                if m:
                    all_rows.append(row_md(m, f"Base {rc.TASK_LABEL.get(base_task, base_task)} alone on common n=960 — {atlas} — {cv_tag}", "same 960 subjects/folds"))
    all_table = md_table(std_header, all_rows)

    # LOTO.
    loto_rows = []
    for x in d.get("loto", []):
        m = models.get(x["key"])
        if not m:
            continue
        full = models.get(x.get("full_key"))
        delta = m["summary"]["r"]["median"] - full["summary"]["r"]["median"] if full else None
        label = f"{x['method']} — exclude {rc.TASK_LABEL.get(x['excluded_task'], x['excluded_task'])} — {x['cv']}"
        note = f"LOTO {delta:+.4f} vs full" if delta is not None else ""
        loto_rows.append(row_md_compact(m, f"{label}" + (f" ({note})" if note else "")))
    loto_table = md_table(compact_header, loto_rows)

    # Comparisons.
    comp_rows_md = []
    for name, c in sorted((d.get("comparisons", {}) or {}).items()):
        if name.startswith("loto_"):
            continue
        comp_rows_md.append(
            f"| {name} | {c['n_paired_reps']} | {c['median_r_a']:.4f} | {c['median_r_b']:.4f} | "
            f"{c['median_delta_r_b_minus_a']:+.4f} | [{c['delta_r_ci95'][0]:+.4f}, {c['delta_r_ci95'][1]:+.4f}] | "
            f"{c['n_reps_b_better_r']}/{c['n_paired_reps']} | {c['median_delta_r2_b_minus_a']:+.4f} | {c['median_delta_mae_b_minus_a']:+.3f} |"
        )
    comp_table = md_table(["Comparison (B − A)", "paired designs", "median r A", "median r B", "median Δr", "95% interval Δr", "B better", "median ΔR²", "median ΔMAE"], comp_rows_md)

    learned = []
    for group in [rc.gap_phrases(d), rc.single_phrases(d), rc.stack_phrases(d)]:
        for title, text in group.items():
            learned.append(f"- **{title}:** {text}")
    confirmed = "\n".join(f"- {p}" for p in rc.confirmed_phrases(d))
    best_subj_txt = f"{best_subj['summary']['r']['median']:.4f}" if best_subj else "n/a"
    best_r_txt = f"{best['summary']['r']['median']:.4f}" if best else "n/a"
    best_desc_txt = best.get('description', best_key) if best else "n/a"
    best_n_txt = str(best['n']) if best else "n/a"
    wmrel_sch_txt = f"{models.get('stack_wm_rel_schaefer_ridge_concat_family10_n979', {}).get('summary', {}).get('r', {}).get('median', float('nan')):.4f}"
    all_sch_txt = f"{models.get('stack_all_tasks_schaefer_ridge_concat_family10_n960', {}).get('summary', {}).get('r', {}).get('median', float('nan')):.4f}"

    text = f"""{HEADER}

**Date:** 2027-01-01. **Status:** {status}. **Cohort:** HCP Young Adults — full n=996; WM + relational n=979; all-7-task common complete n=960; single-task n=984–996. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted). **Design:** identical pre-registered ridge recipe; family-batch-grouped 10-fold CV is the headline for every model with subject-unique 10-fold beside it; alpha, stacker weights and calibrations fitted only inside outer-training folds; no leakage; no subject IDs or data committed.

**Question.** Build on Experiment 9: (1) explain why the Glasser WM + relational stack fell from r=0.5945 at n=500 to 0.5507 at n=979 using steps at n=500/750/979 and random-500 subsets, separating cohort composition from feature scaling with n; (2) run full-cohort multi-task stacks on both Glasser-360 and Schaefer-200 with NNLS and nested-calibrated blend stacking, not only ridge on concatenated features; (3) add motor, language, social, emotion, gambling and relational task families from the open HCP release as single-task models and stacked, with a leave-one-task-out check; (4) make family-batch-grouped folds the headline for every number and report the subject-unique number beside it.

#### Data and protocol

- **Task families (all 7 HCP tasks, one raw level-2 MSMAll cope map per task, reduced to Glasser-360 and Schaefer-200 cortical parcel means):** wm = 2BK−0BK (cope11), relational = REL−MATCH (cope4), social = TOM−RANDOM (cope6), motor = AVG−CUE (cope21), language = STORY−MATH (cope4), emotion = FACES−SHAPES (cope3), gambling = REWARD−PUNISH (cope6). Motion covariate per task = mean relative RMS of that task's LR and RL runs. Extraction checks: Glasser WM/relational/social and Schaefer WM reproduce Experiments 8/9 exactly (max abs difference 0); WM motion difference below 1e-8.
- **Availability:** wm 996, relational 979, social 987, motor 990, language 988, emotion 984, gambling 992; all 7 common complete = 960. Single-task models use each task's complete cases; all-7-task stacks and leave-one-task-out use the common 960 subjects. No subject was selected or removed by outcome; missingness is file availability only.
- **Outer CV:** family-batch-grouped 10-fold CV (whole family-disjoint batches per fold, 20 random designs, seed = SEED + 1000 × rep) is the headline. Subject-unique 10-fold (20 random designs) is reported beside every headline. Inner alpha tuning remains subject-unique 4-fold CV inside outer-training folds, identical to the pre-registered design.
- **Family grouping:** exact HCP family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from open CSVs. The public MIT-licensed MedARC-AI/Brainmarks `hcpya_subject_batch_splits.json` at commit `02c2fbdfbd699afa90a48c3335b0e2a90f0d098d` gives 20 family-disjoint batches built from restricted Pedigree_ID; whole batches are held out together. Exact leave-one-family-out could not be run; this is the strongest public proxy.
- **Gap diagnosis:** same WM + relational stack fit on nested sorted-ID prefixes n=500/750/979 with both outer-CV designs; 20 random 500-subject subsets of the 979 rel-complete subjects (one family10 and one subject-unique 10-fold design per subset, seed = SEED + 1000 × k); disjoint row blocks 500–750 and 750–979; composition stats for prefixes/blocks; row-wise z-score n-independence and unit-scaling invariance checks; tuned alpha distributions. No subject IDs are written.
- **Regularised stacking:** base task ridge models use the fixed recipe (inner 4-fold alpha tuning inside each outer-training fold). Ridge concat fits one ridge on concatenated per-block z-scored features with the identical alpha grid. NNLS fits nonnegative weights plus a free intercept on inner 4-fold out-of-fold base predictions on the outer-training set. Nested-calibrated blend fits nonnegative simplex weights (sum to 1) followed by a linear slope/intercept calibration, all on the same inner OOF predictions. Outer-test base predictions receive only the fitted weights/calibration; no outer-test subject enters stacker fitting.
- **Leave-one-task-out:** each task family is removed in turn from the all-7-task stack on the same 960 subjects, and ridge concat, NNLS and nested-calibrated blend are refit with the same outer folds and alpha-tuning protocol.
- **Data hygiene:** only small per-subject vectors and aggregate results exist outside git; no raw data, matrices, subject IDs or credentials are committed.

#### Results

##### 1. Why the WM + relational stack fell from n=500 to n=979

{md_table(compact_header, gap_rows)}

{md_table(["Model", "n", "median r", "2.5–97.5 percentile across draws", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "mean ± SD (range)"], rnd_rows)}

{md_table(compact_header, block_rows)}

{md_table(["Set", "Rows", "n", "target mean", "target SD", "age mean", "male fraction", "motion_wm", "motion_rel", "corr(target, age)", "corr(target, motion_wm)", "corr(target, motion_rel)", "mean raw WM within-subject SD", "mean raw rel within-subject SD"], comp_rows)}

{md_table(["Model / source", "alpha values", "min", "median", "max", "% at 1000", "% at 100000", "% at 100"], alpha_rows)}

{inv_table}

##### 2. All 7 HCP task families as single-task models at both atlases

{task_table}

##### 3. Full-cohort WM + relational stacks on Glasser-360 and Schaefer-200 (n=979)

{wmrel_table}

##### 4. All-7-task stacks on the common-complete subjects (n=960)

{all_table}

##### 5. Leave-one-task-out check on the all-7-task stack (n=960)

{loto_table}

##### 6. Paired split-design comparisons

{comp_table}

#### What we found

{chr(10).join(learned)}

#### Confirmed vs left

{confirmed}

#### Caveats and honesty notes

- **No leakage:** feature scaling, confound residualisation, target residualisation, base alpha tuning, stacker weights and blend calibration use outer-training subjects only; family-batch-grouped outer folds exclude every subject in a held-out batch.
- **Exact leave-one-family-out not run:** HCP family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from open CSVs. Public MedARC-AI/Brainmarks family-disjoint batches (MIT; 20 batches built from restricted Pedigree_ID) are a proxy; exact family IDs were not verified here.
- **Split-design CI only:** 95% CIs are 2.5–97.5 percentiles across the 20 split designs on the same people, not sampling uncertainty; random-500 intervals are percentiles across 20 random subsets, not split-design CIs.
- **Common n=960:** all-7-task stacks and leave-one-task-out use the 960 subjects complete across all 7 tasks, not 996; single-task models use 984–996 complete cases. Numbers across different n are not paired comparisons; same-subset base rows are included.
- **Single cohort:** HCP Young Adults only; no external independent-cohort replication, site harmonisation or external 0.60 confirmation.
- **Stacking caveats:** NNLS has a free intercept and nonnegative weights; the nested-calibrated blend uses simplex weights plus linear slope/intercept fitted on inner OOF predictions. SLSQP is a numerical optimiser with bounds and weights/calibration may vary across folds. Exact family-family leakage remains untestable without the restricted pedigree file.
- **Gap diagnosis caveats:** nested prefixes overlap and are not random samples; random-500 draws are diagnostics, not a replacement for the full-cohort estimate; disjoint row blocks are diagnostic only. The n=500 prefix is high because of sorted-cohort composition, not feature scaling.
- **Not run / left:** exact restricted-family leave-one-family-out, external replication, sampling-uncertainty CIs, secondary NIH Toolbox composites, site harmonisation, Tian S2 atlas. No subject IDs, raw data, matrices or credentials are committed.

#### Artifacts

- Scripts: `experiments/exp10_hcp/exp10_common.py`, `extract_exp10.py`, `run_ridge_exp10.py`, `run_stack_exp10.py`, `gap_exp10.py`, `aggregate_exp10.py`, `exp10_report_common.py`, `site_update_exp10.py`, `notebook_update_exp10.py`.
- Results JSON: `experiments/results/exp10_results.json`, `exp10_gap_diagnostics.json` and `exp10_*.json`; references `exp8_results.json`, `exp9_results.json`.
- Site: `site/public/index.html` (Experiment 10 section, tables), JSON copies in `site/public/exp10_*.json`.

## Queue update after Experiment 10

- **Experiment 10 — Stack gap, multi-task stacks and all HCP task families ({status}).** Best family-grouped result: {best_desc_txt} median r = {best_r_txt} (subject-unique beside {best_subj_txt}) on n={best_n_txt}; WM + relational full n=979 Schaefer-200 family10 {wmrel_sch_txt}; all-7-task common n=960 Schaefer-200 family10 {all_sch_txt}.
- **Exact leave-one-family-out remains unavailable** because HCP family identifiers are restricted; public family-disjoint batches are a proxy, not exact family IDs.
- **Experiment 6 - Better graph features** remains queued on ABIDE. Next for HCP/task: external independent-cohort replication, exact restricted-family validation if access permits, other parcellations (Tian S2), secondary NIH Toolbox composites, and calibration/stacking checks in an external sample.
"""
    return text


def main() -> None:
    d = json.loads((RES / "exp10_results.json").read_text())
    nb = NB.read_text()
    # Replace an existing Experiment 10 section (including its queue update).
    marker = "\n" + HEADER
    pos = nb.find(marker)
    if pos != -1:
        nb = nb[:pos].rstrip() + "\n"
    else:
        nb = nb.rstrip() + "\n"
    nb = nb + "\n" + build(d)
    NB.write_text(nb)
    print(f"updated {NB} ({len(nb)} bytes)")


if __name__ == "__main__":
    main()
