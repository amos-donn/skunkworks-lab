"""Append the Experiment 8 section to notebook/LAB_NOTEBOOK.md from results JSON.

Idempotent: if an Experiment 8 section exists at the end of the notebook it is
replaced; otherwise the new section is appended.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
HEADER = "## Experiment 8 - Full HCP cohort, structural MRI and second task stack"

FULL_ORDER = [
    ("task_activation_n996", "Task activation (WM 2-back minus 0-back, 360 parcels)"),
    ("rest_fc_n996", "Rest connectivity (4 runs, 64,620 edges)"),
    ("struct_n996", "Structural MRI alone (thickness + area + myelin + subcortical)"),
    ("struct_thickness_n996", "Structural: cortical thickness only"),
    ("struct_area_n996", "Structural: surface area only"),
    ("struct_myelin_n996", "Structural: T1w/T2w myelin only"),
    ("struct_subcortical_n996", "Structural: subcortical volumes only"),
    ("stack_task_struct_n996", "Task + structural stack (concatenated features, ridge)"),
    ("stack_task_rest_n996", "Task + rest stack (concatenated features, ridge)"),
    ("stack_task_struct_rest_n996", "Task + structural + rest stack (concatenated features, ridge)"),
    ("task_fc_n996", "Task connectivity (2 WM runs, 64,620 edges)"),
    ("stack_all_n996", "All-three stack: task activation + task FC + rest FC (ridge)"),
    ("stack_all_struct_n996", "All-three + structural stack (ridge)"),
    ("rel_activation_n979", "Relational activation (REL-MATCH, 360 parcels, n=979)"),
    ("task_activation_rel979", "WM task activation on the n=979 relational subset"),
    ("stack_task_rel_n979", "WM + relational task stack (concatenated features, ridge)"),
    ("full_stack_n979", "Full feature stack: WM + relational + structural + task FC + rest FC (n=979)"),
]

CURVE_ORDER = [
    ("task_activation", "Task activation (WM 2-back minus 0-back)"),
    ("rest_fc", "Rest connectivity (4 runs)"),
    ("struct", "Structural MRI alone"),
    ("stack_task_struct", "WM task + structural stack"),
    ("stack_task_rest", "WM task + rest stack"),
    ("stack_task_struct_rest", "WM task + structural + rest stack"),
    ("task_fc", "Task connectivity (2 WM runs)"),
    ("rel_activation", "Relational activation (REL-MATCH)"),
    ("stack_task_rel", "WM + relational task stack"),
    ("stack_all", "WM task + task FC + rest FC stack"),
    ("stack_all_struct", "WM task + task FC + structural + rest FC stack"),
    ("full_stack", "Full feature stack (all blocks)"),
]


def nfeat(m: dict) -> int:
    if m.get("n_features") is not None:
        return int(m["n_features"])
    if m.get("meta", {}).get("n_features") is not None:
        return int(m["meta"]["n_features"])
    return int(m["summary"].get("n_features", 0))


def mval(m: dict | None, key: str, default=""):
    if m is None:
        return default
    if key in m and m[key] is not None:
        return m[key]
    return m.get("meta", {}).get(key, default)


def result_row(models: dict, key: str, label: str) -> str:
    if key not in models:
        return ""
    m = models[key]
    s = m["summary"]
    r = s["r"]
    return (
        f"| {label} | {m['n']} | {nfeat(m):,} | {r['median']:.4f} | "
        f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | {s['r2']['median']:.4f} | "
        f"{s['mae']['median']:.2f} | {s['hi_lo_formula']['median']:.2f}% | "
        f"{s['hi_lo_empirical']['median']:.2f}% | {s['within_10']['median']:.1f}% | "
        f"{s['within_15']['median']:.1f}% |"
    )


def build(results: dict) -> str:
    meta = results["meta"]
    models = results["models"]
    curves = results.get("curves", {})
    n_full = meta.get("n_full", 996)
    n_rel = meta.get("n_relational", 979)
    task = models.get("task_activation_n996")
    rest = models.get("rest_fc_n996")
    if task is None or rest is None:
        raise SystemExit("task_activation_n996 / rest_fc_n996 missing")
    ts, rs = task["summary"], rest["summary"]
    t_r, rest_r = ts["r"], rs["r"]
    struct = models.get("struct_n996")
    stack_ts = models.get("stack_task_struct_n996")
    stack_tr = models.get("stack_task_rest_n996")
    stack_tsr = models.get("stack_task_struct_rest_n996")
    rel = models.get("rel_activation_n979")
    task_rel_sub = models.get("task_activation_rel979")
    stack_trel = models.get("stack_task_rel_n979")
    full_stack = models.get("full_stack_n979")
    task_fc = models.get("task_fc_n996")

    rows_full = [row for k, label in FULL_ORDER if (row := result_row(models, k, label))]
    full_table = "\n".join(
        [
            "| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows_full,
        ]
    )

    curve_rows = []
    for model, label in CURVE_ORDER:
        items = curves.get(model, [])
        if not items:
            continue
        for it in sorted(items, key=lambda x: x["n"]):
            key = it["key"]
            if key not in models:
                continue
            m = models[key]
            s = m["summary"]
            r = s["r"]
            curve_rows.append(
                f"| {label} | {it['n']} | {nfeat(m):,} | {r['median']:.4f} | "
                f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | {s['r2']['median']:.4f} | "
                f"{s['mae']['median']:.2f} | {s['hi_lo_formula']['median']:.2f}% | "
                f"{s['hi_lo_empirical']['median']:.2f}% | {s['within_10']['median']:.1f}% | "
                f"{s['within_15']['median']:.1f}% |"
            )
    curve_table = "\n".join(
        [
            "| Model | n | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *curve_rows,
        ]
    )

    # Best stack among full-cohort and n=979 full feature stacks.
    stack_candidates = []
    for key, label in [
        ("stack_task_struct_n996", "WM task + structural stack (n=996)"),
        ("stack_task_rest_n996", "WM task + rest stack (n=996)"),
        ("stack_task_struct_rest_n996", "WM task + structural + rest stack (n=996)"),
        ("stack_all_n996", "Task + task FC + rest FC stack (n=996)"),
        ("stack_all_struct_n996", "Task + task FC + structural + rest FC stack (n=996)"),
        ("stack_task_rel_n979", "WM + relational task stack (n=979)"),
        ("full_stack_n979", "Full feature stack (n=979)"),
    ]:
        if key in models:
            stack_candidates.append((label, models[key]))
    best_label, best = max(stack_candidates, key=lambda x: x[1]["summary"]["r"]["median"]) if stack_candidates else ("n/a", None)

    compare = (
        f"- **Task vs rest on the same {n_full} people:** WM task activation median r = {t_r['median']:.4f} "
        f"(95% CI [{t_r['ci95_low']:.4f}, {t_r['ci95_high']:.4f}]) versus rest connectivity "
        f"r = {rest_r['median']:.4f} (95% CI [{rest_r['ci95_low']:.4f}, {rest_r['ci95_high']:.4f}]), "
        f"Δr = {t_r['median'] - rest_r['median']:.4f}. "
        + ("The split-design intervals do not overlap. " if t_r["ci95_low"] > rest_r["ci95_high"] else "The split-design intervals overlap. ")
        + "Both use the same pre-registered model and the same people."
    )
    struct_txt = ""
    if struct:
        s = struct["summary"]
        struct_txt = (
            f"- **Structural MRI alone (n={n_full}):** median r = {s['r']['median']:.4f} "
            f"(95% CI [{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}]), R² = {s['r2']['median']:.4f}, "
            f"MAE = {s['mae']['median']:.2f}, high/low formula {s['hi_lo_formula']['median']:.2f}% and empirical "
            f"{s['hi_lo_empirical']['median']:.2f}%."
        )
    stack_txt = ""
    if stack_ts:
        s = stack_ts["summary"]
        stack_txt = (
            f"- **Task + structural stack (n={n_full}, concatenated features):** median r = {s['r']['median']:.4f} "
            f"(95% CI [{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}]), R² = {s['r2']['median']:.4f}, "
            f"MAE = {s['mae']['median']:.2f}, high/low formula {s['hi_lo_formula']['median']:.2f}% and empirical "
            f"{s['hi_lo_empirical']['median']:.2f}%."
        )
    rel_txt = ""
    if rel:
        ss = rel["summary"]
        extra = ""
        if task_rel_sub:
            trs = task_rel_sub["summary"]
            extra = f" On the same {n_rel} subjects, WM task activation alone reached median r = {trs['r']['median']:.4f}."
        if stack_trel:
            sts = stack_trel["summary"]
            extra += (
                f" The WM + relational task feature stack reached median r = {sts['r']['median']:.4f} "
                f"(95% CI [{sts['r']['ci95_low']:.4f}, {sts['r']['ci95_high']:.4f}]), R² = {sts['r2']['median']:.4f}, "
                f"MAE = {sts['mae']['median']:.2f}, high/low formula {sts['hi_lo_formula']['median']:.2f}% and empirical "
                f"{sts['hi_lo_empirical']['median']:.2f}%."
            )
        rel_txt = (
            f"- **Second task family — RELATIONAL REL-MATCH (n={n_rel}):** relational activation alone median r = "
            f"{ss['r']['median']:.4f} (95% CI [{ss['r']['ci95_low']:.4f}, {ss['r']['ci95_high']:.4f}]), "
            f"R² = {ss['r2']['median']:.4f}, MAE = {ss['mae']['median']:.2f}." + extra
        )
    best_txt = ""
    if best is not None:
        bs = best["summary"]
        best_txt = (
            f"- **Best regularised feature stack:** {best_label} median r = {bs['r']['median']:.4f} "
            f"(95% CI [{bs['r']['ci95_low']:.4f}, {bs['r']['ci95_high']:.4f}]), R² = {bs['r2']['median']:.4f}, "
            f"MAE = {bs['mae']['median']:.2f}, high/low formula {bs['hi_lo_formula']['median']:.2f}% and empirical "
            f"{bs['hi_lo_empirical']['median']:.2f}%."
        )
    tradeoff_txt = ""
    if task and rest and stack_ts and stack_tr and rel and stack_trel and full_stack:
        tmed = task["summary"]["r"]["median"]
        rmed = rest["summary"]["r"]["median"]
        stmed = stack_ts["summary"]["r"]["median"]
        strmed = stack_tr["summary"]["r"]["median"]
        relmed = rel["summary"]["r"]["median"]
        st_rel_med = stack_trel["summary"]["r"]["median"]
        full_med = full_stack["summary"]["r"]["median"]
        tradeoff_txt = (
            f"- **Stack trade-off:** concatenating all columns into one ridge did not beat the best single task block. "
            f"Task + structural stack reached {stmed:.4f} vs {tmed:.4f} for WM activation alone (n={n_full}); "
            f"task + rest stack reached {strmed:.4f} vs {rmed:.4f} for rest alone; "
            f"the full {full_stack['n_features']:,}-feature stack reached {full_med:.4f} (n={n_rel}). "
            f"The one positive stack was WM + relational: {st_rel_med:.4f} vs {relmed:.4f} for relational alone"
        )
        if task_rel_sub:
            trs = task_rel_sub["summary"]
            tradeoff_txt += f" and {trs['r']['median']:.4f} for WM activation alone on the same {n_rel} people (Δr = +{st_rel_med - trs['r']['median']:.4f})"
        tradeoff_txt += ". Less equal-sized feature blocks survive ridge dilution better than 64,620-edge FC or 1,097-column structural blocks."
    feature_rows = "".join(
        f"<li><strong>{label}:</strong> {m['description']} (features {m['n_features']:,}; covariates {', '.join(m['covariates'])}).</li>"
        for label, m in [
            ("Structural", models.get("struct_n996")),
            ("Relational", models.get("rel_activation_n979")),
            ("Full stack", models.get("full_stack_n979")),
        ]
        if m is not None
    )
    extra_meta = meta.get("extra_meta", {})
    subcort_names = extra_meta.get("subcortical_names", [])
    rel_missing = n_full - n_rel
    text = f"""

{HEADER}

**Date:** 2027-01-01. **Status:** complete. **Cohort:** all {n_full} HCP Young Adults with complete 3T WM task, four rest runs, two WM task runs, six motion files and CogTotalComp_AgeAdj; relational task models use the {n_rel} complete cases. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted).

**Question.** Scale Experiment 7 from 300 to the full complete HCP Young Adult cohort; add structural MRI per subject; add a second task family (RELATIONAL REL-MATCH); and test regularised regression on concatenated features so the 0.60-style stack is properly tested. Report median r, 95% CI, R², MAE and both high/low accuracy numbers at n = 500, n = 750 and full.

#### Data and cohort protocol

- **Source:** HCP open-access S3, bucket `hcp-openaccess`, prefix `HCP_1200/`, region us-east-1. The S3 key file stayed outside the repository (`~/hcp-s3.txt`, chmod 600) and is never printed or committed.
- **Cohort selection:** 1,187 of 1,206 behavioral subjects had `CogTotalComp_AgeAdj`; 996 had complete WM level-2 cope11 (MSMAll), four cleaned MSMAll rest runs, two MSMAll WM task runs and all six motion files. All {n_full} were used. n=500 and n=750 are the first 500/750 sorted subject IDs (nested prefixes); full is all {n_full}.
- **Cohort summary:** target mean {mval(task, 'target_mean')}, SD {mval(task, 'target_sd')}; age mean {mval(task, 'age_mean')}; male fraction {mval(task, 'male_fraction')}; mean relative RMS motion task {mval(task, 'motion_task_mean')}, rest {mval(task, 'motion_rest_mean')}.
- **Structural MRI (complete for all {n_full}):** MSMAll 32k_fs_LR cortical thickness and T1w/T2w myelin (`MyelinMap_BC_MSMAll`) dscalar maps reduced from 59,412 cortical grayordinate values to 360 Glasser parcels; parcel surface area computed from the subject's MSMAll 32k midthickness surf GIFTI triangle areas (each vertex gets one third of adjacent face areas, summed by parcel using the atlasroi mask and MMP labels); 17 FreeSurfer `aseg.stats` subcortical volumes (8 bilateral pairs + brainstem: {', '.join(subcort_names) if subcort_names else 'thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens, ventral DC, brainstem'}). The structural block has 1,097 columns in four separately per-subject z-scored blocks: thickness 360, area 360, myelin 360, subcortical 17.
- **Relational task (n={n_rel}):** `tfMRI_RELATIONAL` level-2 MSMAll activation contrast `REL-MATCH` (contrast list line 4, cope4), mean over 360 Glasser cortical parcels; motion_rel is the mean relative RMS of the two RELATIONAL runs. {rel_missing} cohort subjects had no relational cope file and were excluded from relational models only; the complete-case list was fixed by file availability before modelling. Structural derivatives were complete for all {n_full}.
- **Streaming:** structural files (thickness/myelin dscalar ~0.6 MB each, two midthickness surfaces ~0.7 MB each, two atlasroi masks, aseg.stats) and relational cope (~1 MB) were read over S3, reduced in memory to small per-subject vectors, and raw files were never saved. The WM/rest/task-FC features came from the same Range-streamed extraction as Experiment 7 (grayordinate-major chunks of 6,000; raw dtseries never saved). No data, matrices or subject-level files are committed.
- **Target and covariates:** CogTotalComp_AgeAdj. Covariates: task activation/task FC: age, sex, motion_task; rest FC: age, sex, motion_rest; structural alone: age, sex, mean(task, rest) motion; task+structural and all HRF feature stacks: age, sex, motion_task, motion_rest; relational alone: age, sex, motion_rel; WM+relational stack: age, sex, motion_task, motion_rel; full stack: age, sex, motion_task, motion_rest, motion_rel.

#### Pre-registered model (same design, no leakage)

- Subject z-score per feature block (structural measurements are four separate blocks), then inside each outer-training split residualise both features and target on covariates with an intercept, fit ridge on residualised features and target, add the covariate part back; alpha chosen by inner 4-fold subject-unique CV (MSE, alphas 0.01–100000); 20 random subject-unique 10-fold outer partitions. Feature scaling, confound models, target residualisation and alpha tuning use outer-training subjects only.
- **Exact computation:** Exp 8 uses the dual-kernel equivalent of Exp 7's ridge: outer Gram G = Xtr Xtr^T and cross-Gram K = Xte Xtr^T; inner folds centre G blocks with P = I − 11^T/m and eigendecompose the centred inner Gram once for all alphas; outer fit solves (G + alpha I)c = yres. A 300-subject pilot reproduced Experiment 7's rep-0 result exactly (r = 0.516258, identical alphas), confirming the implementation is mathematically the same pre-registered model.
- **Stacks:** all feature-level stacks concatenate the per-block subject-z-scored blocks and fit one ridge with alpha tuned inside outer folds. This is regularised regression on concatenated features, not NNLS on predictions. Exp 7's NNLS prediction stack (n=300) was not rerun at full n.

#### Results

##### Full-cohort and full-stack table

Values are medians across 20 random subject-unique 10-fold splits; 95% CI is the 2.5–97.5 percentile of r across split designs. Target: `CogTotalComp_AgeAdj`.

{full_table}

##### Sample-size curve: n = 500, n = 750 and full

{curve_table}

#### What we learned

{compare}
{struct_txt}
{stack_txt}
{rel_txt}
{best_txt}
{tradeoff_txt}
- **Full-cohort task activation accuracy/error:** R² = {ts['r2']['median']:.4f}, MAE = {ts['mae']['median']:.2f} NIH Toolbox points, high/low formula {ts['hi_lo_formula']['median']:.2f}% and empirical {ts['hi_lo_empirical']['median']:.2f}%, within 10 points {ts['within_10']['median']:.1f}%, within 15 points {ts['within_15']['median']:.1f}% (n={n_full}).
- **Confirmed on this cohort:** the full-cohort WM task-activation result, the rest comparison, the structural-alone and task+structural stack results, the regularised concatenated-feature stack results, the n=500/750/full curve, and the relational-activation and WM+relational stack results on the {n_rel} complete cases. All use the fixed pre-registered model with tuning strictly inside training folds.
- **Not confirmed / not available:** the external 2025 ~0.60 stack is a published anchor on a different cohort/feature set and is not directly replicated; reaching or not reaching 0.60 here does not confirm or refute that study. The 17 subjects without relational cope have no second-task result. NNLS prediction stacking at full n, other task contrasts/parcellations, secondary NIH Toolbox composites, site harmonisation and independent-cohort replication were not run.

#### Caveats and honesty notes

- **Cohort completeness and rule:** {n_full} is every complete subject among the 1,187 with CogTotalComp_AgeAdj. No subject was included or excluded based on outcomes. Structural data were complete for all {n_full}; relational cope4 was available for {n_rel} and missing for {rel_missing}.
- **Curve interpretation:** n=500 and n=750 are nested prefixes of the sorted cohort, not independent samples; the curve shows stability with sample size, not external validation.
- **CI meaning:** the 95% CI is split-design variability across the 20 random 10-fold designs on these same people, not sampling uncertainty across people or cohorts (roughly ±{1.0 / (n_full - 3) ** 0.5:.2f} for r at n={n_full}).
- **Single site:** all subjects are HCP Young Adults; folds are subject-unique random 10-fold, not site-grouped.
- **Related subjects:** HCP Young Adults include twins and siblings. Folds are subject-unique random 10-fold, not family-grouped; family IDs were not available in the open behavioral table used, so related people can fall in training and test. This is a potential source of optimism in the high-dimensional FC and structural models and was not tuned after seeing results.
- **Rest result above the anchor:** full-cohort rest connectivity r = {rest_r['median']:.4f} is higher than Experiment 7's n=300 subset (0.2268) and the external ~0.26 anchor. The n=500 point is already 0.4121; a diagnostic fit on rows 300-500 alone gave rest r about 0.53 (not part of the main curve), while the first 300 gave 0.2268. Treat this as cohort-composition/sample heterogeneity observed on this cohort, not an outcome-based cohort change or external confirmation.
- **Structural approximation:** surface area is computed from the MSMAll 32k midthickness mesh triangle areas and atlasroi masks rather than an HCP-provided area map; thickness and myelin are parcel means of the corresponding MSMAll dscalar maps; subcortical volumes come from FreeSurfer aseg.stats.
- **Second-task choice:** RELATIONAL REL-MATCH (cope4) was chosen as the second task family; SOCIAL TOM-RANDOM was not run. The 979-person relational subset is smaller than the 996-person structural/task/rest cohort by 17 subjects.
- **Stack dilution and block sizes:** feature-level ridge treats columns equally, so 64,620-edge FC blocks and 1,097 structural columns can dominate 360-column activation blocks; the full stack has 131,057 features. Alpha is still tuned strictly inside outer-training folds.
- **No data or matrices committed:** only code, small aggregate JSON results and site/notebook text are in the repository.

#### Artifacts

- Scripts: `experiments/exp8_hcp/exp8_common.py`, `extract_extra.py`, `combine_fmri.py`, `run_model_exp8.py`, `aggregate_exp8.py`, `site_update_exp8.py`, `notebook_update_exp8.py` (cohort selection reused `experiments/exp7_task/select_cohort.py` with a new cache directory).
- Results JSON: `experiments/results/exp8_results.json` and `experiments/results/exp8_*.json`.
- Site: `site/public/index.html` (Experiment 8 section, full table and sample-size curve table), JSON copies in `site/public/exp8_*.json`.

## Queue update after Experiment 8

- **Experiment 8 complete:** scaled to all {n_full} complete HCP Young Adults, added structural MRI (all {n_full}) and relational task activation (n={n_rel}), and tested regularised concatenated-feature stacks. Full-cohort WM task activation median r = {t_r['median']:.4f}; rest = {rest_r['median']:.4f}; structural alone = {struct['summary']['r']['median'] if struct else float('nan'):.4f}; task+structural stack = {stack_ts['summary']['r']['median'] if stack_ts else float('nan'):.4f}; relational activation = {rel['summary']['r']['median'] if rel else float('nan'):.4f}; best regularised stack = {best['summary']['r']['median'] if best else float('nan'):.4f}.
- **Experiment 6 - Better graph features** remains queued on ABIDE.
- **Next for HCP/task:** check secondary NIH Toolbox composites, other task contrasts/parcellations, calibrated stacking and independent-cohort replication; NNLS prediction stacking at full n was not rerun.
"""
    return text


def main() -> None:
    results = json.loads((RES / "exp8_results.json").read_text())
    text = NB.read_text()
    if HEADER in text:
        idx = text.index(HEADER)
        text = text[:idx].rstrip() + "\n"
    section = build(results)
    with open(NB, "w") as f:
        f.write(text.rstrip() + "\n" + section)
    print(f"wrote Experiment 8 section to {NB} ({len(section)} chars)")


if __name__ == "__main__":
    main()
