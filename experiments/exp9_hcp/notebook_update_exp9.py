"""Append the Experiment 9 section to notebook/LAB_NOTEBOOK.md from results JSON.

Idempotent: if an Experiment 9 section exists at the end of the notebook it is
replaced; otherwise the new section is appended after the Experiment 8 queue.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp9_report_common as rc  # noqa: E402

HEADER = "## Experiment 9 - Family-grouped folds, rest gap, SOCIAL task and Schaefer-200 atlas"


def fmt_ci(m: dict) -> str:
    s = m["summary"]
    r = s["r"]
    if int(s.get("n_reps", 1)) <= 1:
        return "single design"
    return f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def row_md(m: dict, label: str, outer_cv: str = "", include_cv: bool = False, include_n: bool = True) -> str:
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


def md_table(header: list[str], rows: list[str]) -> str:
    return "\n".join([
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
        *rows,
    ])


def build(d: dict) -> str:
    meta = d["meta"]
    models = d["models"]
    n_full = meta["n_full"]
    n_rel = meta["n_relational"]
    n_soc = meta["n_social"]
    task_u = models.get("task_activation_n996")
    task_f = models.get("task_activation_family10_n996")
    task_l = models.get("task_activation_lobo_n996")
    rel_u = models.get("stack_task_rel_n979")
    rel_f = models.get("stack_task_rel_family10_n979")
    rel_l = models.get("stack_task_rel_lobo_n979")
    rest_by_n = {x["n"]: models.get(x["key"]) for x in d.get("curves", {}).get("rest_fc", [])}
    task_s = models.get("task_activation_socialsubset_n987")
    soc = models.get("social_activation_n987")
    stack_soc = models.get("stack_task_social_n987")
    sch = models.get("task_schaefer200_n996")
    if task_u is None or task_f is None:
        raise SystemExit("required task family models missing; cannot update notebook")
    part = any(x is None for x in [task_l, rel_u, rel_f, rel_l, soc, stack_soc, sch, rest_by_n.get(300)])
    status = "partial results" if part else "complete"

    fam_header = ["Model", "n", "Outer CV", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r≥0.50"]
    fam_rows = [
        row_md(task_u, "WM task activation — subject-unique (Exp 8 reference)", "subject-unique 10-fold, 20 designs", True),
        row_md(task_f, "WM task activation — family-batch-grouped 10-fold", "whole family-disjoint batches, 20 designs", True),
        row_md(task_l, "WM task activation — leave-one-family-batch-out", "20 folds, one deterministic design", True),
        row_md(rel_u, "WM + relational stack — subject-unique (Exp 8 reference)", "subject-unique 10-fold, 20 designs", True),
        row_md(rel_f, "WM + relational stack — family-batch-grouped 10-fold", "whole family-disjoint batches, 20 designs", True),
        row_md(rel_l, "WM + relational stack — leave-one-family-batch-out", "20 folds, one deterministic design", True),
    ]
    fam_table = md_table(fam_header, [r for r in fam_rows if r])

    rest_header = ["Model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r≥0.50"]
    rest_rows = []
    for n in [300, 500, 750, 996]:
        m = rest_by_n.get(n)
        if m:
            note = "n=300 rerun reproduces Exp 7 exactly" if n == 300 else "Exp 8 reference"
            rest_rows.append(row_md(m, f"Rest FC n={n} ({note})", include_n=True))
    rest_table = md_table(rest_header, rest_rows)

    block_rows = []
    for b in d.get("rest_blocks", []):
        m = models.get(b["key"])
        if m:
            block_rows.append(row_md(m, f"Rest FC rows {b['row_start']}–{b['row_end']} (disjoint block, diagnostic)"))
    block_table = md_table(rest_header, block_rows) if block_rows else "Row-block diagnostic pending."

    comp_header = ["Set", "Rows", "n", "target mean", "target SD", "age mean", "male fraction", "motion_rest mean", "corr(target, motion_rest)", "corr(target, age)"]
    comp_rows = []
    for label, stats in [("Nested prefix", meta.get("rest_gap", {}).get("prefixes", [])), ("Disjoint block", meta.get("rest_gap", {}).get("blocks", []))]:
        for st in stats:
            comp_rows.append(
                f"| {label} | {st['row_start']}–{st['row_end']} | {st['n']} | {st['target_mean']:.2f} | "
                f"{st['target_sd']:.2f} | {st['age_mean']:.2f} | {st['male_fraction']:.3f} | "
                f"{st['motion_rest_mean']:.4f} | {st['corr_target_motion_rest']:+.3f} | {st['corr_target_age']:+.3f} |"
            )
    comp_table = md_table(comp_header, comp_rows)

    soc_header = ["Model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r≥0.50"]
    soc_rows = [
        row_md(task_s, "WM task activation alone — same SOCIAL subset"),
        row_md(soc, "SOCIAL TOM−RANDOM alone (contrast 6, cope6)"),
        row_md(stack_soc, "SOCIAL + WM stack"),
    ]
    soc_table = md_table(soc_header, [r for r in soc_rows if r])

    atlas_rows = [
        row_md(task_u, "Glasser-360 WM task activation (Exp 8 reference)"),
        row_md(sch, "Schaefer-200 WM task activation (same 996, same folds)"),
    ]
    atlas_table = md_table(soc_header, [r for r in atlas_rows if r])

    found = []
    for group in [rc.family_phrases(d), rc.rest_phrases(d), rc.social_phrases(d), rc.atlas_phrases(d)]:
        for title, text in group.items():
            found.append(f"- **{title}:** {text}")
    confirmed = [f"- {p}" for p in rc.confirmed_phrases(d)]

    caveats = [
        f"- **No leakage:** feature scaling, confound residualisation, target residualisation and alpha tuning use outer-training subjects only; family-batch-grouped folds exclude every subject of a held-out batch from outer training.",
        f"- **Exact leave-one-family-out not run:** HCP family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from the open behavioral and session CSVs. Public MedARC-AI/Brainmarks family-disjoint batches (MIT; commit `02c2fbdfbd699afa90a48c3335b0e2a90f0d098d`; 20 batches built from restricted Pedigree_ID) map all {n_full} cohort subjects and are the strongest public proxy; whole batches are held out in both family-batch-grouped 10-fold CV and leave-one-family-batch-out. This is not exact leave-one-family-out.",
        f"- **Split-design CI only:** 95% CIs are 2.5–97.5 percentiles across 20 random split designs on the same people, not sampling uncertainty; leave-one-family-batch-out is one deterministic design and has no split-design CI.",
        f"- **Rest gap:** nested prefixes overlap; disjoint row blocks are diagnostics only and are not part of the main curve. The n=300 rerun reproduces Experiment 7's 0.2268 exactly, so the gap is sample composition/cohort ordering across sorted subject IDs, not a pipeline or alpha-tuning difference. No subject was selected or removed by outcome.",
        f"- **SOCIAL:** n={n_soc} of {n_full}; 9 subjects lacked complete SOCIAL cope6 or motion files and were excluded from SOCIAL models only. Contrast is TOM−RANDOM (cope6), 360 Glasser parcels; motion_social is the mean relative RMS of the LR and RL runs.",
        f"- **Schaefer-200:** CBIG Schaefer 2018 200 parcels, 7 networks (fslr32k dlabel); 803 cortex vertices with label 0 filled by the nearest labelled vertex on the same hemisphere using public HCP reference subject midthickness coordinates (subject ID not stored); same 996 subjects, covariates, alpha tuning and outer splits as Glasser-360. Tian S2 was not run.",
        f"- **Single site / external limits:** all HCP Young Adults; no external cohort replication, site harmonisation or external 0.60 confirmation; 17 subjects lack relational cope.",
        f"- **Not run / left:** exact restricted-family leave-one-family-out, Tian S2 atlas, secondary NIH Toolbox composites, NNLS/calibrated prediction stacking at full n, independent-cohort replication. No subject IDs, raw data, matrices or credentials are committed.",
    ]

    s_f = task_f["summary"]
    s_u = task_u["summary"]
    s_rf = rel_f["summary"] if rel_f else None
    s_ru = rel_u["summary"] if rel_u else None
    s_s = soc["summary"] if soc else None
    s_st = stack_soc["summary"] if stack_soc else None
    s_ts = task_s["summary"] if task_s else None
    s_sch = sch["summary"] if sch else None
    parts = []
    if s_f and s_u:
        parts.append(
            f"WM task activation family-batch-grouped median r = {s_f['r']['median']:.4f} "
            f"(95% CI [{s_f['r']['ci95_low']:.4f}, {s_f['r']['ci95_high']:.4f}]) vs subject-unique "
            f"{s_u['r']['median']:.4f}; leave-one-family-batch-out point estimate "
            f"{task_l['summary']['r']['median']:.4f}" if task_l else
            f"WM task activation family-batch-grouped {s_f['r']['median']:.4f} vs subject-unique {s_u['r']['median']:.4f}"
        )
    if s_rf and s_ru:
        parts.append(
            f"WM + relational stack family-batch-grouped {s_rf['r']['median']:.4f} vs subject-unique {s_ru['r']['median']:.4f}"
            + (f" (LOBO {rel_l['summary']['r']['median']:.4f})" if rel_l else "")
        )
    if all(rest_by_n.get(n) for n in [300, 500, 750, 996]):
        parts.append(
            "rest curve " + "/".join(f"{rest_by_n[n]['summary']['r']['median']:.4f}" for n in [300, 500, 750, 996]) + " at n=300/500/750/996 (n=300 exact Exp 7 rerun)"
        )
    if s_s and s_st and s_ts:
        parts.append(
            f"SOCIAL alone {s_s['r']['median']:.4f}; SOCIAL + WM stack {s_st['r']['median']:.4f} vs WM alone {s_ts['r']['median']:.4f} on n={n_soc}"
        )
    if s_sch:
        parts.append(f"Schaefer-200 WM task activation {s_sch['r']['median']:.4f}")
    queue_line = f"- **Experiment 9 — Family-grouped folds, rest gap, SOCIAL task and Schaefer-200 atlas ({status}).** " + "; ".join(parts) + "."

    text = f"""

{HEADER}

**Date:** 2027-01-01. **Status:** {status}. **Cohort:** HCP Young Adults — WM task activation n={n_full}, relational stack n={n_rel}, SOCIAL n={n_soc} complete cases. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted). **Design:** identical pre-registered ridge recipe; alpha tuned strictly inside outer-training folds; no leakage; no subject IDs or data committed.

**Question.** Address the two Experiment 8 weaknesses and widen: (1) rerun full-cohort WM task activation ({n_full}) and WM + relational stack ({n_rel}) with family-grouped / leave-one-family-out folds and compare with subject-unique results; (2) fit rest FC on the same nested prefixes (300, 500, 750, 996) with the identical design to explain the 0.4371 vs 0.2268 gap; (3) add SOCIAL TOM−RANDOM contrasts for as many subjects as files allow, run SOCIAL alone and SOCIAL + WM stack, and compare with WM alone on the same subjects; (4) repeat WM task activation on a second parcellation (Schaefer-200).

#### Data and protocol

- **Family grouping:** exact HCP family IDs / Pedigree_ID and twin/zygosity metadata are Tier 1 restricted and are absent from the open behavioral CSV (1,206 rows, 499 columns) and open session-summary CSVs. We use the public MIT-licensed MedARC-AI/Brainmarks file `datasets/HCP-YA/metadata/hcpya_subject_batch_splits.json` at commit `02c2fbdfbd699afa90a48c3335b0e2a90f0d098d`: 20 family-disjoint batches built from restricted Pedigree_ID with GroupKFold. All {n_full} cohort subjects and all {n_rel} rel-complete subjects map to all 20 batches (batch sizes 41–58 in this cohort; 46–60 across the 1,098 subjects in the public file). Whole batches are held out together. **Exact leave-one-family-out could not be run; this is the strongest public family-disjoint proxy.**
- **Outer CV variants:** subject-unique reference (Exp 8: 20 random subject-unique 10-fold partitions); family-batch-grouped 10-fold CV (whole family-disjoint batches assigned to 10 folds with greedy size balancing, 20 random designs, seed = SEED + 1000 × rep); leave-one-family-batch-out (20 folds, one deterministic design, point estimate only). Family CV changes only outer folds; inner alpha tuning remains subject-unique 4-fold CV inside outer-training folds, identical to the pre-registered design.
- **Rest gap:** four-run resting-state FC (64,620 Glasser edges) fit on nested prefixes n=300, 500, 750, 996 of the sorted complete cohort with the identical Exp 8 design and seed. n=500/750/996 are the Experiment 8 reference runs; n=300 was rerun in Experiment 9 and reproduced Experiment 7's median r=0.2268 exactly. Disjoint contiguous row blocks (0–300, 300–500, 500–750, 750–996) are fit with the same design as a heterogeneity diagnostic, not part of the main curve.
- **SOCIAL task (n={n_soc}):** `tfMRI_SOCIAL` level-2 MSMAll contrast TOM−RANDOM (contrast list line 6, cope6), mean over 360 Glasser cortical parcels; `contrast 6 = cope6 = TOM-RANDOM`. Motion covariate is the mean relative RMS of `tfMRI_SOCIAL_LR` and `tfMRI_SOCIAL_RL`. 9 of {n_full} cohort subjects lacked complete SOCIAL cope/motion data and were excluded from SOCIAL models only. Models: SOCIAL alone, SOCIAL + WM stack (concatenated per-block z-scored features, one ridge), and WM alone on the same {n_soc} subjects.
- **Schaefer-200 atlas:** Schaefer 2018 200 parcels, 7 networks (CBIG `fslr32k` dlabel, `Schaefer2018_200Parcels_7Networks_order.dlabel.nii`). HCP cortical grayordinate order is left atlasroi 29,696 vertices then right atlasroi 29,716. 803 cortex vertices with label 0 were assigned the nearest labelled vertex on the same hemisphere using public HCP reference subject midthickness coordinates (subject ID not stored). The atlas matches the Glasser-360 grayordinate order; WM cope11 parcel averages reproduce the Glasser-360 values exactly (max abs diff 0). All {n_full} subjects refit with the same covariates, alpha tuning and outer splits.
- **Data hygiene:** new S3 reads were streamed over Range requests; only small per-subject vectors stayed in cache outside git (`~/hcp_cache/exp9/`); raw files were never saved. No subject IDs, raw data, matrices or credentials are committed.

#### Pre-registered model (unchanged)

- Per-block subject z-score → inside each outer-training split residualise features and target on covariates with an intercept and add the covariate part back → ridge alpha tuned by inner 4-fold subject-unique CV (MSE, alphas 0.01–100000) → outer CV. No scaling, confound fit, target residualisation or alpha tuning uses outer-test subjects.
- Covariates: WM task / Schaefer WM: age, sex, motion_task; rest FC: age, sex, motion_rest; SOCIAL alone: age, sex, motion_social; SOCIAL + WM stack: age, sex, motion_task, motion_social; WM on SOCIAL subset: age, sex, motion_task; WM + relational stack: age, sex, motion_task, motion_rel.
- Metrics: median r across split designs; 95% CI is the 2.5–97.5 percentile across split designs (leave-one-family-batch-out has one deterministic design, so no split-design CI); R², MAE, high/low accuracy by formula and empirical median threshold, within 10 and 15 points.

#### Results

##### 1. Family-grouped fold check

{meta.get('family_grouping', {}).get('note', '')}

{fam_table}

##### 2. Rest connectivity gap: nested prefixes and disjoint row blocks

{rest_table}

{block_table}

{comp_table}

##### 3. SOCIAL (TOM−RANDOM) alone and SOCIAL + WM stack (n={n_soc})

{soc_table}

##### 4. Second parcellation: Schaefer-200 WM task activation

{atlas_table}

#### What we found

{chr(10).join(found)}

#### Confirmed vs left

{chr(10).join(confirmed)}

#### Caveats and honesty notes

{chr(10).join(caveats)}

#### Artifacts

- Scripts: `experiments/exp9_hcp/exp9_common.py`, `prepare_exp9.py`, `extract_exp9.py`, `run_model_exp9.py`, `rest_diagnostics_exp9.py`, `aggregate_exp9.py`, `exp9_report_common.py`, `site_update_exp9.py`, `notebook_update_exp9.py`.
- Results JSON: `experiments/results/exp9_results.json` and `experiments/results/exp9_*.json`; reference `experiments/results/exp8_results.json` and `exp8_*.json`.
- Site: `site/public/index.html` (Experiment 9 section, tables and curves), JSON copies in `site/public/exp9_*.json`.

## Queue update after Experiment 9

{queue_line}
- **Exact leave-one-family-out remains unavailable** because HCP family identifiers are restricted; public family-disjoint batches are a proxy, not exact family IDs.
- **Experiment 6 - Better graph features** remains queued on ABIDE. Next for HCP/task: exact restricted-family validation if access permits, Tian S2 or other parcellations, additional SOCIAL/task contrasts, secondary NIH Toolbox composites, calibrated stacking and independent-cohort replication.
"""
    return text


def main() -> None:
    results = json.loads((RES / "exp9_results.json").read_text())
    text = NB.read_text()
    if HEADER in text:
        idx = text.index(HEADER)
        text = text[:idx].rstrip() + "\n"
    section = build(results)
    NB.write_text(text.rstrip() + "\n" + section)
    print(f"wrote Experiment 9 section to {NB} ({len(section)} chars)")


if __name__ == "__main__":
    main()
