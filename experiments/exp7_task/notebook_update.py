"""Append the Experiment 7 section to notebook/LAB_NOTEBOOK.md from results JSON.

Fails loudly if an Experiment 7 section already exists, so reruns do not duplicate.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
HEADER = "## Experiment 7 - HCP task fMRI vs rest for NIH Toolbox cognition"


def main() -> None:
    d = json.loads((RES / "exp7_results.json").read_text())
    meta = d["meta"]
    models = d["models"]
    n = meta["n"]
    text = NB.read_text()
    if HEADER in text:
        raise SystemExit("Experiment 7 section already in notebook; not appending twice")
    task = models["task_activation"]["summary"]
    rest = models["rest_fc"]["summary"]
    stack_keys = [k for k in ("stack_task_rest", "stack_task_rest_pred", "stack_all") if k in models]
    stack_best_key = max(stack_keys, key=lambda k: models[k]["summary"]["r"]["median"])
    stack_best = models[stack_best_key]["summary"]
    labels = {
        "task_activation": "Task activation (2BK-0BK, 360 parcels)",
        "rest_fc": "Rest connectivity (4 runs, 64,620 edges)",
        "stack_task_rest": "Task + rest stack (concatenated features)",
        "stack_task_rest_pred": "Task + rest stack (NNLS predictions)",
        "task_fc": "Task connectivity (2 WM runs, 64,620 edges)",
        "stack_all": "All-three stack (features)",
    }
    order = ["task_activation", "rest_fc", "stack_task_rest", "stack_task_rest_pred", "task_fc", "stack_all"]
    rows = []
    for k in order:
        if k not in models:
            continue
        s = models[k]["summary"]
        r = s["r"]
        rows.append(
            f"| {labels[k]} | {s['n_features']:,} | {r['median']:.4f} | [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | "
            f"{s['r2']['median']:.4f} | {s['mae']['median']:.2f} | {s['hi_lo_formula']['median']:.2f}% | "
            f"{s['hi_lo_empirical']['median']:.2f}% | {s['within_10']['median']:.1f}% | {s['within_15']['median']:.1f}% |"
        )
    table = "\n".join(
        [
            "| Model | Features | median r | 95% CI r | R² | MAE | high/low formula | high/low empirical | within 10 | within 15 |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows,
        ]
    )
    rel = meta.get("run_reliability", {})
    rest_rel = rel.get("rest_run_to_run_edge_r_median")
    task_rel = rel.get("task_run_to_run_edge_r_median")
    task_r, rest_r = task["r"]["median"], rest["r"]["median"]
    stack_r = stack_best["r"]["median"]
    w_task = w_rest = None
    if "stack_task_rest_pred" in models:
        mw = [r["mean_weights"] for r in models["stack_task_rest_pred"].get("replicates", []) if "mean_weights" in r]
        if mw:
            w_task = sum(x[0] for x in mw) / len(mw)
            w_rest = sum(x[1] for x in mw) / len(mw)
    weight_txt = f"; mean NNLS weights task {w_task:.2f}, rest {w_rest:.2f}" if w_task is not None else ""
    task_anchor = "reached the published ~0.50 task anchor" if task_r >= 0.47 else "was below the published ~0.50 task anchor"
    if rest_r >= 0.25:
        rest_anchor = "matched the published ~0.26 rest anchor"
    elif rest_r >= 0.22:
        rest_anchor = "was close to the published ~0.26 rest anchor"
    else:
        rest_anchor = "was below the published ~0.26 rest anchor"
    if task_r > rest_r:
        compare = (
            f"- **Task beat rest on the same {n} people:** task activation median r = {task_r:.4f} "
            f"(95% CI [{task['r']['ci95_low']:.4f}, {task['r']['ci95_high']:.4f}]) versus rest connectivity "
            f"r = {rest_r:.4f} (95% CI [{rest['r']['ci95_low']:.4f}, {rest['r']['ci95_high']:.4f}]), "
            f"difference Δr = {task_r - rest_r:.4f}. "
            + ("The split-design intervals do not overlap. " if task['r']['ci95_low'] > rest['r']['ci95_high'] else "The split-design intervals overlap. ")
            + "Both use the same pre-registered model and the same people."
        )
    else:
        compare = (
            f"- **Task did not beat rest on the same {n} people:** task activation median r = {task_r:.4f} "
            f"(95% CI [{task['r']['ci95_low']:.4f}, {task['r']['ci95_high']:.4f}]) versus rest connectivity "
            f"r = {rest_r:.4f} (95% CI [{rest['r']['ci95_low']:.4f}, {rest['r']['ci95_high']:.4f}])."
        )
    stack_bits = []
    if "stack_task_rest" in models:
        stack_bits.append(f"feature concatenation {models['stack_task_rest']['summary']['r']['median']:.4f}")
    if "stack_task_rest_pred" in models:
        stack_bits.append(f"NNLS prediction stack {models['stack_task_rest_pred']['summary']['r']['median']:.4f}")
    if "stack_all" in models:
        stack_bits.append(f"all-three feature stack {models['stack_all']['summary']['r']['median']:.4f}")
    tfc = models.get("task_fc", {}).get("summary")
    section = f"""

{HEADER}

**Date:** 2026-12-31. **Status:** complete. **Cohort:** HCP Young Adult 1200 (3T), first {n} complete subjects sorted by ID. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted).

**Question.** Does a working-memory task fMRI scan beat resting-state connectivity on the same people for predicting NIH Toolbox cognition? Published anchors from the methods review: HCP 2-back vs 0-back r = 0.50 on 967 people, rest r = 0.26, 2025 stack of task contrasts, task connectivity, rest connectivity and structural MRI about 0.60.

#### Data and cohort protocol

- **Source:** HCP open-access S3, bucket `hcp-openaccess`, prefix `HCP_1200/`, region us-east-1. The S3 key file was kept outside the repository (`~/hcp-s3.txt`, chmod 600) and is never printed or committed.
- **Behavior:** public open-access mirror of the HCP unrestricted behavioral CSV (`unrestricted_HCP_behavioral.csv`, 1,206 unique subjects). Age was banded (`22-25`, `26-30`, `31-35`, `36+`); we used band midpoints and coded `36+` as 38. Sex was M/F.
- **Availability:** 1,187 subjects had `CogTotalComp_AgeAdj`; 996 of them also had WM `cope11` (MSMAll), four cleaned MSMAll rest runs, two MSMAll WM task runs and all six motion files. We selected the first {n} by sorted subject ID.
- **Selected cohort:** n = {n}; target mean {meta['outcome_mean']:.2f}, SD {meta['outcome_sd']:.2f}; age mean {meta['age_mean']:.1f}; male fraction {meta['male_fraction']:.2f}; mean relative RMS motion {meta['motion_task_mean']:.4f} (task) and {meta['motion_rest_mean']:.4f} (rest).
- **Scaling:** a first pass on the first 200 complete subjects gave task activation median r = 0.4310 and rest connectivity 0.1297; the task estimate rose with sample size, so before final evaluation we extended the cohort to the first {n} complete subjects. The first 200 rows are unchanged in the {n}-person cohort.
- **Task activation:** level-2 2-back minus 0-back `cope11` from `tfMRI_WM_hp200_s2_level2_MSMAll.feat`, mean over the 360 Glasser MMP cortical parcels. Cortical grayordinates only (59,412 of 91,282; subcortical, cerebellar and brainstem grayordinates excluded).
- **Rest connectivity:** four cleaned MSMAll resting-state runs (`rfMRI_REST{{1,2}}_{{LR,RL}}_Atlas_MSMAll_hp2000_clean.dtseries.nii`), 360 parcel mean time series, Pearson correlation, Fisher-z, averaged over the four runs; 64,620 edges.
- **Task connectivity:** two MSMAll WM task runs (`tfMRI_WM_{{LR,RL}}_Atlas_MSMAll.dtseries.nii`), same 360-parcel Fisher-z FC averaged over the two runs; 64,620 edges. No `hp2000_clean` task dtseries exists.
- **Motion:** mean relative RMS per run from `Movement_RelativeRMS_mean.txt`; task motion is the mean of the two WM runs, rest motion the mean of the four rest runs.
- **Streaming:** raw dtseries files were never saved. S3 HTTP Range requests read grayordinate-major chunks of 6,000 grayordinates in parallel, reduced them to parcel means with a sparse parcel-averaging matrix, and discarded each chunk after use. Only small per-subject vectors were written under `~/hcp_cache/exp7/` (outside git). The CIFTI dtseries layout is grayordinate-major (`[91282, T]` row-major; nibabel exposes it transposed as `(T, 91282)`); an initial time-major read was caught by a run-to-run edge correlation of 0.99 and implausible parcel variance and fixed before extraction.
- **Run reliability:** median run-to-run edge correlation {rest_rel:.3f} for rest (4 runs) and {task_rel:.3f} for task (2 WM runs).

#### Pre-registered model

- Same recipe as Experiments 2/3, unchanged: subject z-score → inside each outer-training split, residualise both features and target on covariates (age, sex, motion) with an intercept, fit ridge on the residualised features and target, add the linear covariate part back → ridge alpha chosen by inner 4-fold subject-unique CV (MSE, alphas 0.01 to 100000) → 20 random subject-unique 10-fold CV partitions.
- **One-site adaptation:** ABIDE used site-grouped folds; HCP is one scanning cohort, so inner and outer folds are subject-unique (GroupKFold groups = subject ID inside each outer-training set; outer random balanced 10-fold partitions).
- **Target scaling, feature scaling, confound model and alpha tuning** use outer-training subjects only.
- **Feature-level stacks** subject-z-score each block separately and concatenate the z-scored blocks; **NNLS prediction stack** uses the lab Experiment 1 stacking convention: inside each outer-training split, task and rest base models produce inner 4-fold subject-unique OOF predictions and outer-train test predictions; non-negative weights are fitted on the inner-OOF predictions only.
- **Metrics:** out-of-fold Pearson r, 95% CI = 2.5–97.5 percentile of r over the 20 split designs, R², MAE, high/low accuracy by formula 50 + degrees(arcsin(r))/π and empirical train-fold median threshold, within 10 and 15 points.

#### Results

Target: `CogTotalComp_AgeAdj`, n = {n}, 20 random subject-unique 10-fold splits per model. Values are medians over splits unless noted. 95% CI is the split-design interval.

{table}

- Task + rest best stack: {labels.get(stack_best_key, stack_best_key)} median r = {stack_r:.4f}.

#### What we learned

{compare}
- **Task + rest stacks:** {'; '.join(stack_bits)}{weight_txt}; task activation alone {task_r:.4f}; best stack {stack_r:.4f}. At n = {n} no stack beat task activation alone; feature concatenation is dominated by the 64,620 rest edges against 360 task activation columns, and the NNLS stack gives rest connectivity only a small weight.
- **Task accuracy and error:** R² = {task['r2']['median']:.4f}, MAE = {task['mae']['median']:.2f} NIH Toolbox points, high/low formula {task['hi_lo_formula']['median']:.2f}% and empirical {task['hi_lo_empirical']['median']:.2f}%, within 10 points {task['within_10']['median']:.1f}%, within 15 points {task['within_15']['median']:.1f}%.
- **Task connectivity:** median r = {tfc['r']['median']:.4f} (95% CI [{tfc['r']['ci95_low']:.4f}, {tfc['r']['ci95_high']:.4f}]) alone; all-three feature stack median r = {models['stack_all']['summary']['r']['median']:.4f}.
- **Published anchors:** at n = {n}, task activation median r = {task_r:.4f} {task_anchor} (0.50 on 967 people) and rest connectivity = {rest_r:.4f} {rest_anchor} (0.26). The 2025 stack ~0.60 also included structural MRI and other task/connectivity blocks we did not run; our best task + rest stack reached {stack_r:.4f}, so ~0.60 is not confirmed here. What is confirmed is the within-cohort ordering: on these {n} HCP Young Adults the 2-back vs 0-back contrast predicts NIH Toolbox total cognition better than rest connectivity alone; stacks did not beat the task contrast.

#### Caveats and honesty notes

- **Subset and CI meaning:** n = {n} subset of 996 complete subjects; 95% CI is split-design variability on these same people, not sampling uncertainty across people/cohorts (roughly ±{1.0 / (n - 3) ** 0.5:.2f} for r at n = {n}).
- **Single site:** all subjects are from one HCP Young Adult cohort; outer folds are subject-unique random 10-fold, not site-grouped.
- **Target differs from ABIDE:** CogTotalComp_AgeAdj in healthy young adults, not ABIDE FIQ; age (band midpoint; 36+ as 38) remains in the confound model.
- **Preprocessing as provided:** rest cleaned MSMAll hp2000 runs; task connectivity from MSMAll WM runs (noisier: run-to-run edge r median {task_rel:.3f} vs rest {rest_rel:.3f}); task activation level-2 MSMAll cope11. No extra global-signal regression was added.
- **No structural MRI, no other task contrasts:** the 2025 stack ~0.60 cannot be directly tested here.
- **Stack dilution:** ridge on concatenated features weights features equally; with 360 task columns against 64,620 rest edges the rest block dominates. NNLS prediction stack weights are honest (inner-OOF only) but noisy at n = {n}.
- **No data or matrices committed:** only code and small aggregate JSON results are in the repository.

#### Artifacts

- Scripts: `experiments/exp7_task/exp7_common.py`, `select_cohort.py`, `extract_features.py`, `run_model.py`, `site_update.py`, `notebook_update.py`
- Results JSON: `experiments/results/exp7_results.json` and `experiments/results/exp7_*.json`
- Site: `site/public/index.html` (Experiment 7 section and real-numbers table), JSON copies in `site/public/exp7_*.json`

## Queue update after Experiment 7

- **Experiment 7 complete:** on the first {n} complete HCP Young Adults, the 2-back vs 0-back activation contrast beat 4-run rest connectivity under the fixed pre-registered model (median r {task_r:.4f} vs {rest_r:.4f}); task + rest stacks did not beat the task contrast; task activation {task_anchor}, rest {rest_anchor}, and the 2025 ~0.60 stack (which includes structural MRI) was not tested and is not claimed.
- **Experiment 6 - Better graph features** remains queued on ABIDE.
- **Next for HCP/task:** scale the HCP cohort toward the published 967 (subject-unique streaming extraction is the bottleneck, about 10 s per subject for four rest runs plus two task runs), add structural MRI and other task contrasts for a real 2025-style stack, and test other task contrasts/parcellations and additional NIH Toolbox composites as secondary outcomes.
"""
    with open(NB, "a") as f:
        f.write(section)
    print(f"appended Experiment 7 section to {NB} ({len(section)} chars)")


if __name__ == "__main__":
    main()
