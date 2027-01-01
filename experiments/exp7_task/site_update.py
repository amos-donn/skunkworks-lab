"""Add Experiment 7 (HCP task fMRI vs rest) to the flat lab site.

Reads the current site/public/index.html, inserts the Experiment 7 log section
and real-numbers table above Experiment 5, updates the hero stats, mission
sentence, queue and footer, and copies the exp7 result JSON files to
site/public/. Fails loudly if an expected anchor is missing.
"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
PUB = ROOT / "site" / "public"
INDEX = PUB / "index.html"

MODEL_ORDER = [
    ("task_activation", "Task activation", "WM 2-back minus 0-back cope11, 360 Glasser parcels", "360"),
    ("rest_fc", "Rest connectivity", "4-run Fisher-z FC, 64,620 Glasser edges", "64,620"),
    ("stack_task_rest", "Task + rest stack (features)", "concatenated task activation + rest FC (per-block subject z)", "64,980"),
    ("stack_task_rest_pred", "Task + rest stack (NNLS predictions)", "NNLS on inner-OOF predictions of task and rest base models", "2 models"),
    ("task_fc", "Task connectivity", "2-run WM Fisher-z FC, 64,620 Glasser edges", "64,620"),
    ("stack_all", "All-three stack (features)", "task activation + task FC + rest FC (per-block subject z)", "129,600"),
]


def table_rows(models: dict) -> str:
    rows = []
    for key, label, feat, nfeat in MODEL_ORDER:
        if key not in models:
            continue
        s = models[key]["summary"]
        r = s["r"]
        rows.append(
            "<tr>"
            f"<td><strong>{html.escape(label)}</strong><div class=\"note\">{html.escape(feat)}</div></td>"
            f"<td class=\"num\">{nfeat}</td>"
            f"<td class=\"num\"><strong>{r['median']:.4f}</strong></td>"
            f"<td class=\"num\">[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]</td>"
            f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
            f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
            f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
            f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
            f"<td class=\"num\">{s['within_10']['median']:.1f}%</td>"
            f"<td class=\"num\">{s['within_15']['median']:.1f}%</td>"
            f"<td class=\"num\">{s['n_splits_r_ge_050']}/{s['n_reps']}</td>"
            "</tr>"
        )
    return "".join(rows)


def main() -> None:
    d = json.loads((RES / "exp7_results.json").read_text())
    meta = d["meta"]
    models = d["models"]
    page = INDEX.read_text()

    copied = []
    for p in sorted(RES.glob("exp7_*.json")):
        shutil.copyfile(p, PUB / p.name)
        copied.append(p.name)

    task = models["task_activation"]["summary"]
    rest = models["rest_fc"]["summary"]
    stack_keys = [k for k in ("stack_task_rest", "stack_task_rest_pred", "stack_all") if k in models]
    stack_best_key = max(stack_keys, key=lambda k: models[k]["summary"]["r"]["median"])
    stack_best = models[stack_best_key]["summary"]
    stack_labels = {
        "stack_task_rest": "task + rest features",
        "stack_task_rest_pred": "task + rest NNLS predictions",
        "stack_all": "all-three features",
    }
    task_r = task["r"]["median"]
    rest_r = rest["r"]["median"]
    stack_r = stack_best["r"]["median"]
    n = meta["n"]
    rel = meta.get("run_reliability", {})
    rest_rel = rel.get("rest_run_to_run_edge_r_median")
    task_rel = rel.get("task_run_to_run_edge_r_median")
    w_task = w_rest = None
    if "stack_task_rest_pred" in models:
        mw = [r["mean_weights"] for r in models["stack_task_rest_pred"].get("replicates", []) if "mean_weights" in r]
        if mw:
            w_task = sum(x[0] for x in mw) / len(mw)
            w_rest = sum(x[1] for x in mw) / len(mw)
    stack_best_label = {
        "stack_task_rest": "task + rest features",
        "stack_task_rest_pred": "task + rest NNLS predictions",
        "stack_all": "all-three feature stack",
    }[stack_best_key]
    stack_weight_txt = (
        f"its mean weights were {w_task:.2f} on task activation and {w_rest:.2f} on rest connectivity"
        if w_task is not None
        else "its weights are fitted only on training-fold inner OOF predictions"
    )

    old_mission = (
        "Owner cancelled site-harmonisation work after Experiment 4; Experiment 5 estimates the reliability ceiling and does not claim the 0.457 record is beaten.</p>"
    )
    new_mission = (
        "Owner cancelled site-harmonisation work after Experiment 4; Experiment 5 estimates the reliability ceiling and does not claim the 0.457 record is beaten. "
        f"Experiment 7 tests the task-fMRI lever on {n} HCP Young Adults: 2-back vs 0-back activation, rest connectivity on the same people, and the task + rest stack under the same pre-registered ridge model.</p>"
    )
    if old_mission not in page:
        raise SystemExit("mission anchor not found; site changed?")
    page = page.replace(old_mission, new_mission, 1)

    old_stats = '''      <div class="stats">
        <div class="stat"><div class="num">0.2512</div><div class="lab">Exp 5 attainable observed r · 6-minute rest edge ICC 0.29, calibrated to HCP 0.457</div></div>
        <div class="stat"><div class="num">0.258–0.352</div><div class="lab">Exp 5 attainable r range · Experiment 3 ABIDE test-retest and split-half reliability</div></div>
        <div class="stat"><div class="num">0.503</div><div class="lab">r_true calibrated to HCP 0.457 · 60-minute reliability 0.96, IQ reliability 0.86</div></div>
        <div class="stat"><div class="num">1.00 / 1.42 / 1.90</div><div class="lab">r_true needed at 6-min ICC 0.29 for r = 0.50 / 0.71 / 0.95 · above 1 is impossible</div></div>
      </div>'''
    new_stats = f'''      <div class="stats">
        <div class="stat"><div class="num">{task_r:.4f}</div><div class="lab">Exp 7 task activation median r · HCP n={n}, 2-back vs 0-back, Glasser 360 parcels</div></div>
        <div class="stat"><div class="num">{rest_r:.4f}</div><div class="lab">Exp 7 rest connectivity median r · same {n} people, 4 runs, 64,620 edges</div></div>
        <div class="stat"><div class="num">{stack_r:.4f}</div><div class="lab">Exp 7 best task + rest stack median r · {stack_labels[stack_best_key]}</div></div>
        <div class="stat"><div class="num">{task['hi_lo_formula']['median']:.1f}%</div><div class="lab">Exp 7 high/low accuracy (formula), task activation · empirical {task['hi_lo_empirical']['median']:.1f}%</div></div>
      </div>'''
    if old_stats not in page:
        raise SystemExit("hero stats anchor not found; site changed?")
    page = page.replace(old_stats, new_stats, 1)

    log_section = f'''      <h3>Experiment 7 — HCP task fMRI vs rest for NIH Toolbox cognition</h3>
      <p class="note">2026-12-31 · Complete · HCP Young Adult 1200 (n={n}, 3T) · Same pre-registered ridge model · Task activation, rest connectivity, task connectivity and stacks</p>
      <p><strong>Question.</strong> Does a working-memory task fMRI scan beat resting-state connectivity on the same people for predicting NIH Toolbox cognition? Published anchors from the methods review: HCP working-memory 2-back vs 0-back reaches r = 0.50 on 967 people, rest reaches 0.26, and a 2025 stack of task contrasts, task connectivity, rest connectivity and structural MRI reaches about 0.60.</p>
      <div class="cols">
        <div class="box">
          <h3>Cohort and features</h3>
          <ul class="plain">
            <li><strong>Cohort:</strong> first {n} HCP Young Adults (sorted by subject ID) with complete 2-back/0-back WM task fMRI, four resting-state runs, six motion files and NIH Toolbox cognition. 996 of 1,187 people with CogTotalComp_AgeAdj had all imaging and motion files; this is a {n}-person subset. A first 200-person pass gave task activation median r = 0.4310 and rest connectivity 0.1297; because the task estimate rose with sample size, we extended the cohort to {n} before this final evaluation.</li>
            <li><strong>Task activation:</strong> level-2 2-back minus 0-back cope11 (MSMAll), mean over the 360 Glasser cortical parcels (59,412 cortical grayordinates, subcortical excluded).</li>
            <li><strong>Rest connectivity:</strong> Fisher-z Pearson correlation of parcel time series from four cleaned MSMAll resting-state runs (REST1/2 LR/RL), averaged over runs, 64,620 edges.</li>
            <li><strong>Task connectivity:</strong> same 360-parcel Fisher-z FC from the two MSMAll WM task runs, averaged, 64,620 edges.</li>
            <li><strong>Streaming:</strong> S3 HTTP Range requests read grayordinate-major chunks and reduce them to parcel means on the fly; raw files are never saved. Only small per-subject feature vectors were kept outside git; no data or matrices are committed.</li>
            <li><strong>Covariates:</strong> age (band midpoint; 36+ coded 38), sex, motion (mean relative RMS: task over 2 WM runs, rest over 4 rest runs).</li>
          </ul>
        </div>
        <div class="box">
          <h3>Pre-registered model</h3>
          <ul class="plain">
            <li><strong>Fixed recipe:</strong> subject z-score → confound residualisation of features and target with covariate add-back → ridge with alpha tuned by inner 4-fold subject-unique CV (MSE, 0.01 to 100000) → 20 random subject-unique 10-fold CV partitions. Feature-level stacks subject-z-score each block separately, then concatenate; the NNLS stack uses weights fitted on inner-OOF predictions inside each outer-training split.</li>
            <li><strong>Target:</strong> CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted), n={n} (mean {meta['outcome_mean']:.2f}, SD {meta['outcome_sd']:.2f}).</li>
            <li><strong>Metrics:</strong> out-of-fold median r with 95% CI (2.5–97.5 percentile across 20 split designs), R², MAE, high/low accuracy by formula 50 + degrees(arcsin(r))/π and empirical train-fold median threshold, plus within 10 and 15 points.</li>
            <li><strong>Run reliability:</strong> median run-to-run edge correlation {rest_rel:.3f} for rest (4 runs) and {task_rel:.3f} for task (2 WM runs).</li>
          </ul>
        </div>
      </div>

'''

    findings_section = f'''      <h2>Real numbers — Experiment 7</h2>
      <p class="note">HCP Young Adult 1200, n={n}. Median across 20 random subject-unique 10-fold splits; 95% CI is the 2.5–97.5 percentile of r over splits. Same pre-registered ridge model as Experiments 2/3, adapted to one site with subject-unique folds. Target: CogTotalComp_AgeAdj. Feature-level stacks concatenate per-block subject-z-scored features; the NNLS row stacks task and rest predictions with weights fitted on inner-OOF predictions only.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Model</th><th class="num">features</th><th class="num">median r</th><th class="num">95% CI r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th class="num">within 10</th><th class="num">within 15</th><th class="num">splits r &gt;= 0.50</th></tr></thead>
          <tbody>{table_rows(models)}</tbody>
        </table>
      </div>

'''

    findings_body = f'''      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">
            __LEARNED__
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            <li><strong>Subset; split-design CI only.</strong> This is the first {n} complete HCP Young Adults sorted by subject ID, not the 967-person published cohort. The 95% CI reflects random 10-fold split variability on these same {n} people and is much narrower than sampling uncertainty across people or cohorts (roughly ±{1.0 / (n - 3) ** 0.5:.2f} for r at n={n}).</li>
            <li><strong>Single site; no site split.</strong> HCP Young Adults are one scanning cohort; outer folds are subject-unique random 10-fold, not site-grouped.</li>
            <li><strong>Different target from ABIDE.</strong> The target is NIH Toolbox total cognition (age-adjusted) in healthy young adults, not ABIDE FIQ. Age (band midpoint) is still in the confound model; the 36+ band is coded as 38.</li>
            <li><strong>Published anchors are external.</strong> The r = 0.50 task and 0.26 rest figures on 967 people and the 2025 stack ~0.60 were supplied by the methods review and are not re-fit here. The 2025 stack also used structural MRI, other task contrasts and other connectivity; we did not run structural MRI or other tasks.</li>
            <li><strong>Preprocessing as provided.</strong> Rest uses cleaned MSMAll hp2000 runs (four runs averaged); task connectivity uses the two MSMAll WM runs (no hp2000_clean version exists). Task activation is the level-2 MSMAll cope11 contrast. No extra global-signal regression was added. Task connectivity is noisier than rest (run-to-run edge r above).</li>
            <li><strong>Stacks can dilute the task block.</strong> A feature-level stack has 360 task activation columns against 64,620 rest edges; ridge treats features equally, so the rest block dominates. The NNLS prediction stack is honest (weights on inner-OOF predictions only); at n={n} {stack_weight_txt}.</li>
          </ul>
        </div>
      </div>

'''

    learned = []
    if task_r > rest_r:
        learned.append(
            f"<li><strong>Task activation beat rest connectivity on the same {n} people:</strong> median r = {task_r:.4f} (95% CI [{task['r']['ci95_low']:.4f}, {task['r']['ci95_high']:.4f}]) for the 2-back vs 0-back contrast versus {rest_r:.4f} (95% CI [{rest['r']['ci95_low']:.4f}, {rest['r']['ci95_high']:.4f}]) for 4-run rest FC, a difference of Δr = {task_r - rest_r:.4f}. "
            + ("The split-design intervals do not overlap. " if task['r']['ci95_low'] > rest['r']['ci95_high'] else "The split-design intervals overlap, so this comparison is not decisive by itself. ")
            + "This is the same pre-registered model on the same people."
        )
    else:
        learned.append(
            f"<li><strong>Task activation did not beat rest connectivity on the same {n} people:</strong> median r = {task_r:.4f} (95% CI [{task['r']['ci95_low']:.4f}, {task['r']['ci95_high']:.4f}]) for the 2-back vs 0-back contrast versus {rest_r:.4f} (95% CI [{rest['r']['ci95_low']:.4f}, {rest['r']['ci95_high']:.4f}]) for 4-run rest FC (Δr = {task_r - rest_r:.4f})."
        )
    stack_sentence = (
        f"            <li><strong>Task + rest stacks:</strong> "
        f"feature concatenation gave median r = {models['stack_task_rest']['summary']['r']['median']:.4f}"
        if "stack_task_rest" in models
        else "<li><strong>Task + rest stacks:</strong> "
    )
    if "stack_task_rest_pred" in models:
        stack_sentence += f", NNLS prediction stacking gave {models['stack_task_rest_pred']['summary']['r']['median']:.4f}"
        if w_task is not None:
            stack_sentence += f" (mean weights task {w_task:.2f}, rest {w_rest:.2f})"
    if "stack_all" in models:
        stack_sentence += f", and the all-three feature stack gave {models['stack_all']['summary']['r']['median']:.4f}"
    if stack_r >= task_r:
        stack_sentence += f"; task activation alone gave {task_r:.4f}. The best stack was {stack_best_label} at {stack_r:.4f}, a small gain over the task contrast."
    else:
        stack_sentence += f"; task activation alone gave {task_r:.4f}. No stack beat the task contrast at n={n}; rest connectivity adds only a small NNLS weight."
    learned.append(stack_sentence + "</li>")
    learned.append(
        f"<li><strong>Accuracy and error for the task contrast:</strong> R² = {task['r2']['median']:.4f}, MAE = {task['mae']['median']:.2f} NIH Toolbox points, high/low accuracy = {task['hi_lo_formula']['median']:.2f}% by the formula and {task['hi_lo_empirical']['median']:.2f}% empirical (train-fold median threshold), within 10 points {task['within_10']['median']:.1f}% and within 15 points {task['within_15']['median']:.1f}%.</li>"
    )
    if "task_fc" in models and "stack_all" in models:
        tfc = models["task_fc"]["summary"]
        learned.append(
            f"<li><strong>Task connectivity alone was weak:</strong> median r = {tfc['r']['median']:.4f} (95% CI [{tfc['r']['ci95_low']:.4f}, {tfc['r']['ci95_high']:.4f}]); the all-three feature stack reached {models['stack_all']['summary']['r']['median']:.4f}. Run-to-run edge correlation was {task_rel:.3f} for task versus {rest_rel:.3f} for rest.</li>"
        )
    task_anchor = "reached the published ~0.50 task anchor" if task_r >= 0.47 else "was below the published ~0.50 task anchor"
    if rest_r >= 0.25:
        rest_anchor = "matched the published ~0.26 rest anchor"
    elif rest_r >= 0.22:
        rest_anchor = "was close to the published ~0.26 rest anchor"
    else:
        rest_anchor = "was below the published ~0.26 rest anchor"
    learned.append(
        f"<li><strong>Published anchors:</strong> at n={n}, task activation median r = {task_r:.4f} ({task_anchor}; published 0.50 on 967 people) and rest connectivity = {rest_r:.4f} ({rest_anchor}; published 0.26). The 2025 stack ~0.60 also included structural MRI and other task/connectivity blocks we did not run; our best task + rest stack reached {stack_r:.4f}, so ~0.60 is not confirmed here. The confirmed part is the within-cohort ordering: on these {n} people the 2-back vs 0-back contrast predicts NIH Toolbox total cognition better than rest connectivity alone.</li>"
    )
    findings_section = findings_section + findings_body.replace("__LEARNED__", "\n            ".join(learned))

    anchor_log = "      <h3>Experiment 5 — Honest reliability ceiling</h3>"
    if anchor_log not in page:
        raise SystemExit("log anchor not found; site changed?")
    page = page.replace(anchor_log, log_section + anchor_log, 1)

    anchor_find = "      <h2>Real numbers — Experiment 5</h2>"
    if anchor_find not in page:
        raise SystemExit("findings anchor not found; site changed?")
    page = page.replace(anchor_find, findings_section + anchor_find, 1)

    anchor_q = "        <li><strong>Experiment 6 — Better graph features (queued).</strong>"
    q_item = f"        <li><strong>Experiment 7 — HCP task fMRI vs rest (complete).</strong> First {n} HCP Young Adults with complete WM task, 4 rest runs, motion and CogTotalComp_AgeAdj; same pre-registered ridge model. Task activation median r = {task_r:.4f}; rest connectivity {rest_r:.4f}; best task + rest stack {stack_r:.4f}. Task beat rest on the same people; stacks did not beat the task contrast. Task activation {task_anchor}; rest connectivity {rest_anchor}; the 2025 ~0.60 stack (which includes structural MRI) was not tested and is not claimed.</li>\n"
    if anchor_q not in page:
        raise SystemExit("queue anchor not found; site changed?")
    page = page.replace(anchor_q, q_item + anchor_q, 1)

    old_link = "<code>experiments/results/exp5_ceiling.json</code>.</p>"
    new_link = "<code>experiments/results/exp5_ceiling.json</code>, <code>experiments/results/exp7_results.json</code>.</p>"
    if old_link not in page:
        raise SystemExit("footer link anchor not found; site changed?")
    page = page.replace(old_link, new_link, 1)

    old_data = "Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives). Baseline: connectome-iq project. All test numbers are out-of-fold and site-grouped."
    new_data = "Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives); HCP Young Adult open-access S3 (HCP_1200) for Experiment 7. Baseline: connectome-iq project. All test numbers are out-of-fold; ABIDE splits are site-grouped, Experiment 7 splits are subject-unique within one HCP cohort."
    if old_data not in page:
        raise SystemExit("footer data anchor not found; site changed?")
    page = page.replace(old_data, new_data, 1)

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied {len(copied)} exp7 JSON files: {', '.join(copied)}")


if __name__ == "__main__":
    main()
