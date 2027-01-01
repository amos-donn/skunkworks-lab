#!/usr/bin/env python3
"""Append Experiment 11 section (with tables) to notebook/LAB_NOTEBOOK.md."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"

MODEL_LABEL = {
    "ridge_age_sex_motion": ("Pre-registered ridge (primary)", "age, sex, motion"),
    "ridge_age_sex": ("Ridge, motion removed", "age, sex"),
    "ridge_age_sex_motion_icv": ("Ridge, brain volume added", "age, sex, motion, ICV"),
    "ridge_age_sex_icv": ("Ridge, motion removed + brain volume", "age, sex, ICV"),
    "enet_age_sex_motion": ("Elastic net sensitivity", "age, sex, motion"),
    "rbf_age_sex_motion": ("RBF kernel ridge sensitivity", "age, sex, motion"),
}
COMPARE_LABEL = {
    "rbf_vs_ridge": "RBF kernel ridge − pre-registered ridge",
    "enet_vs_ridge": "Elastic net − pre-registered ridge",
    "ridge_no_motion_vs_primary": "Ridge without head motion − primary",
    "ridge_add_icv_vs_primary": "Ridge + brain volume (ICV) − primary",
    "ridge_no_motion_add_icv_vs_primary": "Ridge without head motion + ICV − primary",
    "ridge_add_icv_vs_no_motion": "Ridge + ICV (no motion) − ridge without motion",
}


def main() -> None:
    d = json.loads((RES / "exp11_results.json").read_text())
    models = d["models"]
    ps = models["ridge_age_sex_motion"]["summary"]
    ref = (d.get("gap_vs_exp9_996") or {}).get("reference") or {}
    gap = (d.get("gap_vs_exp9_996") or {}).get("gap_r_full_minus_ref")
    comps = d.get("comparisons", {})
    meta = d["meta"]
    cohort = meta["cohort"]
    fam = meta["family_grouping"]

    rows = []
    for key in MODEL_LABEL:
        m = models.get(key)
        if not m:
            continue
        lab, cov = MODEL_LABEL[key]
        s = m["summary"]
        rows.append(
            f"| {lab} | {cov} | {s['n']} | {s['r']['median']:.4f} ({s['r']['ci95_low']:.4f} to {s['r']['ci95_high']:.4f}) | "
            f"{s['r2']['median']:.4f} | {s['mae']['median']:.2f} | {s['hi_lo_formula']['median']:.2f}% |"
        )
    comp_rows = []
    for key, c in comps.items():
        if not c:
            continue
        comp_rows.append(
            f"| {COMPARE_LABEL.get(key, key)} | {c['n_paired_reps']} | {c['median_delta_r_b_minus_a']:+.4f} | "
            f"{c['delta_r_ci95'][0]:+.4f} to {c['delta_r_ci95'][1]:+.4f} | {c['n_reps_b_better_r']}/{c['n_paired_reps']} | "
            f"{c['median_delta_r2_b_minus_a']:+.4f} | {c['median_delta_mae_b_minus_a']:+.3f} |"
        )
    r_med = ps["r"]["median"]
    r_lo, r_hi = ps["r"]["ci95_low"], ps["r"]["ci95_high"]
    if r_lo > 0.457:
        rec = f"above the published 0.457 benchmark with the split-design range above 0.457 on this protocol"
    elif r_med > 0.457:
        rec = f"above 0.457 at the median, but the split-design range reaches below 0.457, so not a confirmed beat"
    else:
        rec = "below the published 0.457 benchmark"
    target = (
        "0.50 owner target met (range at/above 0.50)"
        if r_lo >= 0.50
        else ("0.50 target not confirmed (range reaches below 0.50)" if r_med >= 0.50 else "0.50 owner target not met")
    )

    def delta_sentence(key, name):
        c = comps.get(key)
        if not c:
            return f"{name}: not available."
        direction = "improved" if c["median_delta_r_b_minus_a"] > 0 else "did not improve"
        return (
            f"{name}: paired median Δr = {c['median_delta_r_b_minus_a']:+.4f} "
            f"(95% split-design interval {c['delta_r_ci95'][0]:+.4f} to {c['delta_r_ci95'][1]:+.4f}); "
            f"{direction} in {c['n_reps_b_better_r']}/{c['n_paired_reps']} split designs; "
            f"ΔR² = {c['median_delta_r2_b_minus_a']:+.4f}, ΔMAE = {c['median_delta_mae_b_minus_a']:+.3f}."
        )

    gap_text = (
        f"Full n={ps['n']} family-batch primary median r = {r_med:.4f} vs Exp 9 n={ref.get('n', 996)} "
        f"subject-unique rest median r = {ref.get('median_r', 0.437073):.4f}; gap = {gap:+.4f} r. "
        "This gap is not paired: the sample and the outer-fold grouping both differ. "
        "The 996 result is valid for its protocol and cohort; the full result is not a direct replication of it."
    ) if gap is not None and ref else "Gap not available."

    text = f"""

## Experiment 11 - Full-cohort HCP-YA rest FC: family-batch folds, elastic net, RBF kernel and covariate checks

**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adults, n={cohort['n']} extracted resting-state matrices (all available runs averaged: 1,005 with 4 runs, 11 with 3, 57 with 2, 6 with 1). **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted), same as Experiments 7–9. **Features:** Glasser MMP1.0 360 cortical parcels, 64,620 Fisher-z edges. **Outer CV:** 20 random family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold), seeds 20261231 + 1000×rep. **No subject rows, matrices or credentials are committed.**

**Question.** What does the pre-registered rest model give on all {cohort['n']} extracted HCP-YA resting-state matrices with family-batch-grouped folds, and what is the gap against the 996-subject rest result (0.4371)? Are elastic net or RBF kernel ridge better than ridge? How do brain volume (ICV) and head motion affect the rest model when added or removed?

**Protocol.** Subject-level edge z-scoring → inside each outer-training fold, residualise edges and target on an intercept plus covariates (training rows only) → standardise residual edges on training rows → fit the model on the residual target → add the linear covariate part back. All scaling, confound fits, feature screening and hyperparameter tuning use outer-training rows only. Inner tuning is subject-unique 4-fold CV. Primary ridge uses covariates age, sex and head motion (mean relative RMS), alpha grid 0.01–100,000, MSE objective.

**Sensitivity models (same folds, target and pre-processing):**
- **Elastic net:** top 2,000 edges by absolute correlation with the outer-training residual target; ElasticNetCV with l1_ratio 0.1/0.5/0.9 and a 10-point alpha grid from 0.005×alpha_max to 0.8×alpha_max, tuned by inner 4-fold subject-unique CV.
- **RBF kernel ridge:** Gaussian kernel on standardised residual edges; gamma 0.25/0.5/1/2 × (1/median squared distance) and alpha 0.01–100,000 tuned by inner 4-fold CV on outer-training rows only.
- **Covariate variants:** ridge without head motion (age, sex); ridge with brain volume added (age, sex, motion, FS_IntraCranial_Vol); ridge with head motion removed and brain volume added (age, sex, ICV).

**Family proxy.** {fam['source']}. Family-batch summary: {fam['family_batch_summary']['n_batches']} batches, sizes {fam['family_batch_summary']['batch_size_min']}–{fam['family_batch_summary']['batch_size_max']} (median {fam['family_batch_summary']['batch_size_median']:.1f}), {fam['family_batch_summary']['n_subjects_mapped']}/{cohort['n']} subjects mapped. Exact family IDs / Pedigree_ID and twin metadata are restricted; exact leave-one-family-out remains unavailable. Whole batches are held out per outer fold.

### Table 1 — Primary and sensitivity models (median over 20 family-batch-grouped split designs)

95% range is the 2.5–97.5 percentile across the 20 split designs (split-design spread, not a subject-sampling CI). High/low accuracy = 50% + arcsin(r)/π computed from each split's r.

| Model | Covariates | n | median r (95% split-design range) | R² | MAE | high/low accuracy |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

### Table 2 — Gap against the 996-subject rest result

| Result | n | median r (95% split-design range) | R² | MAE | high/low accuracy |
|---|---:|---:|---:|---:|---:|
| Exp 9 / Exp 8 rest reference (20 subject-unique splits) | {ref.get('n', 996)} | {ref.get('median_r', 0.437073):.4f} ({ref.get('r_ci95_across_splits', [0.425066, 0.454812])[0]:.4f} to {ref.get('r_ci95_across_splits', [0.425066, 0.454812])[1]:.4f}) | {ref.get('median_r2', 0.190843):.4f} | {ref.get('median_mae', 14.798557):.2f} | {ref.get('median_hi_lo_formula', 58.2497):.2f}% |
| Exp 11 full rest primary (20 family-batch-grouped splits) | {ps['n']} | {r_med:.4f} ({r_lo:.4f} to {r_hi:.4f}) | {ps['r2']['median']:.4f} | {ps['mae']['median']:.2f} | {ps['hi_lo_formula']['median']:.2f}% |

{gap_text}

### Table 3 — Paired comparisons across the 20 split designs

Positive Δr/ΔR² means the second named model is higher; negative ΔMAE means lower error. Paired by identical split design.

| Contrast (B − A) | paired designs | median Δr | 95% split-design interval Δr | B better | median ΔR² | median ΔMAE |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(comp_rows)}

**Plain reading.**
- **Primary full-cohort result:** median r = {r_med:.4f} (95% split-design range {r_lo:.4f} to {r_hi:.4f}), R² = {ps['r2']['median']:.4f}, MAE = {ps['mae']['median']:.2f}, high/low accuracy {ps['hi_lo_formula']['median']:.2f}%. {rec[0].upper() + rec[1:]}; {target}.
- **Gap vs 996:** {gap_text}
- **{delta_sentence('enet_vs_ridge', 'Elastic net vs ridge')}**
- **{delta_sentence('rbf_vs_ridge', 'RBF kernel ridge vs ridge')}**
- **{delta_sentence('ridge_no_motion_vs_primary', 'Head motion removed')}**
- **{delta_sentence('ridge_add_icv_vs_primary', 'Brain volume added')}**
- **{delta_sentence('ridge_no_motion_add_icv_vs_primary', 'Head motion removed + brain volume added')}**

### What is confirmed and what is still unconfirmed

- **Confirmed on this protocol:** on all {cohort['n']} extracted resting-state matrices with 20 family-batch-grouped 10-fold split designs, the pre-registered ridge model has median r = {r_med:.4f} (range {r_lo:.4f} to {r_hi:.4f}), with R² = {ps['r2']['median']:.4f}, MAE = {ps['mae']['median']:.2f}, high/low accuracy {ps['hi_lo_formula']['median']:.2f}%. Elastic net, RBF kernel ridge, brain volume (ICV) and head motion variants are reported as sensitivity checks with their paired split-design deltas above; they do not replace the primary model.
- **Not confirmed:** exact leave-one-family-out and twin-pair validation (HCP Pedigree_ID restricted; public 20 family-disjoint batches are a proxy); a paired gap against the 996-subject rest result (that reference used subject-unique folds and a complete-case cohort of 996, while the full result adds 83 subjects and uses family-batch folds); subject-sampling confidence intervals (all ranges are split-design percentiles across 20 designs that share the same subjects and batches); other sparse penalties or screening sizes, other kernels/gamma grids, other NIH Toolbox composites, other parcellations, site harmonisation and independent-cohort replication.
- **Single cohort:** HCP Young Adults only; {'all available resting runs were averaged (1,005 of 1,079 have four runs; 69 have fewer)'}. No subject IDs, raw data, matrices or credentials are in the repository.

#### Artifacts

- Scripts: `experiments/exp11_hcp_rest/prepare_exp11.py`, `run_exp11.py`, `aggregate_exp11.py`, `site_update_exp11.py`, `notebook_update_exp11.py`; extraction provenance `experiments/exp11_hcp_rest/extract_hcp.py`.
- Results JSON (aggregate only): `experiments/results/exp11_results.json`, `experiments/results/exp10_ridge_age_sex_motion.json`, and the other `exp11_*` model JSONs.
- Site: `site/public/index.html` (Experiment 11 section, tables and paired comparisons); JSON copies in `site/public/exp11_*.json`.
- Runtime data and matrices stay in `~/hcp_cache/exp10` outside the repository.

## Queue update after Experiment 11

- **Experiment 11 — Full-cohort HCP-YA rest FC with family-batch folds and model/covariate checks (complete).** n={cohort['n']}, target CogTotalComp_AgeAdj, 20 family-batch-grouped 10-fold split designs; primary ridge median r = {r_med:.4f} ({r_lo:.4f} to {r_hi:.4f}); gap vs 996 rest result 0.4371 = {gap:+.4f} r (not paired); elastic net and RBF kernel ridge paired comparisons and brain-volume / head-motion covariate checks reported separately. Exact restricted-family validation, paired 996-vs-1,079 comparison on identical folds and independent-cohort replication remain unconfirmed.
"""
    nb = NB.read_text()
    if "## Experiment 11 - Full-cohort HCP-YA rest FC" in nb:
        raise SystemExit("Experiment 11 section already present")
    NB.write_text(nb.rstrip() + text)
    print("appended Experiment 11 section to", NB)


if __name__ == "__main__":
    main()
