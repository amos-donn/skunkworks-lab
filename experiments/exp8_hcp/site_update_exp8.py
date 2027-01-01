"""Add Experiment 8 (full HCP cohort, structural MRI, relational task, ridge stacks)
to the flat lab site.

Idempotent: removes and re-inserts marked Exp 8 log/findings blocks and updates
hero stats, mission, queue and footer. Copies exp8 result JSON files to site/public.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
PUB = ROOT / "site" / "public"
INDEX = PUB / "index.html"

LOG_START = "<!-- EXP8_LOG_START -->"
LOG_END = "<!-- EXP8_LOG_END -->"
FIND_START = "<!-- EXP8_FINDINGS_START -->"
FIND_END = "<!-- EXP8_FINDINGS_END -->"

FULL_ORDER = [
    ("task_activation_n996", "Task activation", "WM 2-back minus 0-back cope11, 360 Glasser parcels", "360"),
    ("rest_fc_n996", "Rest connectivity", "4-run Fisher-z FC, 64,620 Glasser edges", "64,620"),
    ("struct_n996", "Structural MRI alone", "thickness + surface area + myelin + subcortical volumes (4 separately z-scored blocks)", "1,097"),
    ("stack_task_struct_n996", "Task + structural stack", "concatenated WM activation + structural MRI (feature-level ridge)", "1,457"),
    ("stack_task_rest_n996", "Task + rest stack", "concatenated WM activation + rest FC (feature-level ridge)", "64,980"),
    ("stack_task_struct_rest_n996", "Task + structural + rest stack", "concatenated WM activation + structural MRI + rest FC", "66,077"),
    ("task_fc_n996", "Task connectivity", "2-run WM Fisher-z FC, 64,620 Glasser edges", "64,620"),
    ("stack_all_n996", "All-three stack (no structure)", "WM activation + WM task FC + rest FC, feature-level ridge", "129,600"),
    ("stack_all_struct_n996", "All + structural stack", "WM activation + WM task FC + structural MRI + rest FC, feature-level ridge", "130,697"),
    ("rel_activation_n979", "Relational activation", "REL-MATCH (cope4), 360 Glasser parcels, n=979 rel-complete", "360"),
    ("task_activation_rel979", "WM task activation (rel subset)", "same 979 rel-complete subjects as relational models", "360"),
    ("stack_task_rel_n979", "WM + relational task stack", "concatenated WM activation + relational activation (feature-level ridge)", "720"),
    ("full_stack_n979", "Full stack (all blocks)", "WM activation + relational activation + task FC + structural MRI + rest FC, feature-level ridge", "131,057"),
    ("struct_thickness_n996", "Thickness only", "Glasser 360 cortical thickness", "360"),
    ("struct_area_n996", "Surface area only", "Glasser 360 midthickness surface area", "360"),
    ("struct_myelin_n996", "Myelin only", "Glasser 360 T1w/T2w myelin map", "360"),
    ("struct_subcortical_n996", "Subcortical only", "17 FreeSurfer aseg subcortical volumes", "17"),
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


def fmt_pct(x: float) -> str:
    return f"{x:.2f}%"


def nfeat(m: dict) -> int:
    if m.get("n_features") is not None:
        return int(m["n_features"])
    if m.get("meta", {}).get("n_features") is not None:
        return int(m["meta"]["n_features"])
    return int(m["summary"].get("n_features", 0))


def model_row(models: dict, key: str, label: str, note: str, nfeat: str) -> str:
    if key not in models:
        return ""
    m = models[key]
    s = m["summary"]
    r = s["r"]
    return (
        "<tr>"
        f"<td><strong>{label}</strong><div class=\"note\">{note}</div></td>"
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


def full_table(models: dict) -> str:
    rows = "".join(model_row(models, k, label, note, nf) for k, label, note, nf in FULL_ORDER)
    return f"""      <div class="tablewrap">
        <table>
          <thead><tr><th>Model</th><th class="num">features</th><th class="num">median r</th><th class="num">95% CI r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th class="num">within 10</th><th class="num">within 15</th><th class="num">splits r &gt;= 0.50</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </div>"""


def curve_table(curves: dict, models: dict) -> str:
    rows = []
    for model, label in CURVE_ORDER:
        items = curves.get(model, [])
        if not items:
            continue
        first = True
        for it in sorted(items, key=lambda x: x["n"]):
            key = it["key"]
            if key not in models:
                continue
            m = models[key]
            s = m["summary"]
            r = s["r"]
            label_cell = f"<td rowspan=\"{len(items)}\"><strong>{label}</strong></td>" if first else ""
            rows.append(
                "<tr>"
                + label_cell
                + f"<td class=\"num\">{it['n']}</td>"
                + f"<td class=\"num\">{nfeat(m):,}</td>"
                + f"<td class=\"num\"><strong>{r['median']:.4f}</strong></td>"
                + f"<td class=\"num\">[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]</td>"
                + f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
                + f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
                + f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
                + f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
                + f"<td class=\"num\">{s['within_10']['median']:.1f}%</td>"
                + f"<td class=\"num\">{s['within_15']['median']:.1f}%</td>"
                + "</tr>"
            )
            first = False
    if not rows:
        return "<p>Curve results pending.</p>"
    return f"""      <div class="tablewrap">
        <table>
          <thead><tr><th>Model</th><th class="num">n</th><th class="num">features</th><th class="num">median r</th><th class="num">95% CI r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th class="num">within 10</th><th class="num">within 15</th></tr></thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>"""


def strip_block(page: str, start: str, end: str) -> str:
    pat = re.compile(re.escape(start) + ".*?" + re.escape(end) + r"\n?", re.S)
    return pat.sub("", page)


def get(models: dict, key: str):
    return models.get(key)


def main() -> None:
    d = json.loads((RES / "exp8_results.json").read_text())
    meta = d["meta"]
    models = d["models"]
    curves = d.get("curves", {})
    n_full = int(meta.get("n_full", 996))
    rel_available = int(meta.get("n_relational", 979))
    page = INDEX.read_text()

    # Copy all exp8 JSON artifacts to the public site directory.
    copied = []
    for p in sorted(RES.glob("exp8_*.json")):
        shutil.copyfile(p, PUB / p.name)
        copied.append(p.name)

    task = get(models, "task_activation_n996")
    rest = get(models, "rest_fc_n996")
    struct = get(models, "struct_n996")
    stack_ts = get(models, "stack_task_struct_n996")
    stack_tr = get(models, "stack_task_rest_n996")
    stack_tsr = get(models, "stack_task_struct_rest_n996")
    task_fc = get(models, "task_fc_n996")
    stack_all = get(models, "stack_all_n996")
    stack_all_struct = get(models, "stack_all_struct_n996")
    rel = get(models, "rel_activation_n979")
    stack_trel = get(models, "stack_task_rel_n979")
    full_stack = get(models, "full_stack_n979")
    task_rel_sub = get(models, "task_activation_rel979")
    if task is None or rest is None:
        raise SystemExit("task_activation_n996 / rest_fc_n996 missing; cannot update site")
    t_r = task["summary"]["r"]
    rest_r = rest["summary"]["r"]
    struct_r = struct["summary"]["r"] if struct else None
    stack_ts_r = stack_ts["summary"]["r"] if stack_ts else None
    stack_tr_r = stack_tr["summary"]["r"] if stack_tr else None
    stack_tsr_r = stack_tsr["summary"]["r"] if stack_tsr else None
    rel_r = rel["summary"]["r"] if rel else None
    stack_trel_r = stack_trel["summary"]["r"] if stack_trel else None
    full_stack_r = full_stack["summary"]["r"] if full_stack else None

    # Best full-cohort feature stack (including n=979 relational stacks).
    full_stacks = [
        ("task + structural stack", stack_ts, 996),
        ("task + rest stack", stack_tr, 996),
        ("task + structural + rest stack", stack_tsr, 996),
        ("all-three stack", stack_all, 996),
        ("all + structural stack", stack_all_struct, 996),
        ("WM + relational task stack (n=979)", stack_trel, 979),
        ("full stack (n=979)", full_stack, 979),
    ]
    full_stacks = [(label, m, n) for label, m, n in full_stacks if m is not None]
    best_stack_label, best_stack, best_stack_n = max(full_stacks, key=lambda x: x[1]["summary"]["r"]["median"]) if full_stacks else ("", None, 0)

    # Remove previous Exp 8 sections, then rebuild.
    page = strip_block(page, LOG_START, LOG_END)
    page = strip_block(page, FIND_START, FIND_END)
    page = re.sub(r"\s*<li><strong>Experiment 8 — .*?</li>", "", page, count=1, flags=re.S)

    # Kicker date and footer date.
    page = page.replace("lab log · 2026-12-31", "lab log · 2027-01-01", 1)
    page = page.replace("flat lab log · last updated 2026-12-31", "flat lab log · last updated 2027-01-01", 1)

    # Mission paragraph: rebuild the Goal paragraph so reruns are idempotent.
    new_goal = (
        '        <p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. '
        'New owner target: median out-of-site r &gt;= 0.50 (published record 0.46); owner checkpoint: 65% high/low accuracy. '
        'Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, '
        'and scored on people the model has never seen. Owner cancelled site-harmonisation work after Experiment 4; '
        'Experiment 5 estimates the reliability ceiling and does not claim the 0.457 record is beaten. '
        f'Experiment 8 scales the same pre-registered model to the full {n_full}-person complete HCP Young Adult cohort, adds structural MRI '
        '(thickness, surface area, myelin, subcortical volumes) and relational task activation, and tests regularised feature-level stacks '
        'including the full 0.60-style combination.</p>'
    )
    goal_pat = re.compile(r"\s*<p><strong>Goal\.</strong>.*?</p>", re.S)
    page, ngoal = goal_pat.subn("\n" + new_goal, page, count=1)
    if ngoal != 1:
        raise SystemExit("mission Goal paragraph not found; site changed?")

    # Hero stats block: replace the first stats block.
    stats_pat = re.compile(r'      <div class="stats">\n.*?      </div>\n', re.S)
    stat_task = f"{t_r['median']:.4f}"
    stat_rest = f"{rest_r['median']:.4f}"
    if best_stack is not None:
        stat_stack = f"{best_stack['summary']['r']['median']:.4f}"
        stat_stack_lab = f"Exp 8 best feature stack median r · {best_stack_label}"
    else:
        stat_stack = f"{stack_ts_r['median']:.4f}" if stack_ts_r else "n/a"
        stat_stack_lab = "Exp 8 best feature stack median r"
    new_stats = (
        "      <div class=\"stats\">\n"
        f"        <div class=\"stat\"><div class=\"num\">{stat_task}</div><div class=\"lab\">Exp 8 task activation median r · HCP n=996, WM 2-back vs 0-back, Glasser 360 parcels</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{stat_rest}</div><div class=\"lab\">Exp 8 rest connectivity median r · same 996 people, 4 runs, 64,620 edges</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{stat_stack}</div><div class=\"lab\">{stat_stack_lab}</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{task['summary']['hi_lo_formula']['median']:.1f}%</div><div class=\"lab\">Exp 8 task high/low accuracy (formula) · empirical {task['summary']['hi_lo_empirical']['median']:.1f}%</div></div>\n"
        "      </div>\n"
    )
    page, nsub = stats_pat.subn(new_stats, page, count=1)
    if nsub != 1:
        raise SystemExit("hero stats block not found; site changed?")

    # Log section.
    extra = meta.get("extra_meta", {})
    rel_missing_n = n_full - rel_available
    part_ts = ""
    if stack_ts_r:
        part_ts = f"task + structural stack median r = {stack_ts_r['median']:.4f} (95% CI [{stack_ts_r['ci95_low']:.4f}, {stack_ts_r['ci95_high']:.4f}]). "
    part_trel = ""
    if stack_trel_r and rel_r:
        part_trel = f"WM + relational task stack median r = {stack_trel_r['median']:.4f} (relational alone {rel_r['median']:.4f}). "
    part_full = ""
    if full_stack_r:
        part_full = f"Full feature stack (all blocks) median r = {full_stack_r['median']:.4f}. "
    log_section = f"""{LOG_START}
      <h3>Experiment 8 — Full HCP cohort, structural MRI, relational task and feature stacks</h3>
      <p class="note">2027-01-01 · Complete · HCP Young Adult 1200 (n={n_full}, 3T) · Same pre-registered ridge model, no leakage, alpha tuned inside folds · Curve at n=500, n=750 and full</p>
      <p><strong>Question.</strong> Scale the working-memory task-fMRI experiment from 300 to every complete HCP Young Adult; add structural MRI and a second task family; and test regularised regression on concatenated features so the 0.60-style stack is properly tested.</p>
      <div class="cols">
        <div class="box">
          <h3>Cohort and features</h3>
          <ul class="plain">
            <li><strong>Cohort:</strong> all {n_full} HCP Young Adults with complete 3T WM task (2-back minus 0-back cope11), four cleaned rest runs, two WM task runs, six motion files and CogTotalComp_AgeAdj, sorted by subject ID. This is every complete subject from the 1,187 with the behavioral target; the n=500 and n=750 curve points are the first 500 and 750 subjects in this sorted order.</li>
            <li><strong>Structural MRI (all {n_full}):</strong> Glasser-360 cortical thickness and T1w/T2w myelin (MSMAll dscalar parcel means), Glasser-360 surface area summed from the subject's MSMAll 32k midthickness mesh, and 17 FreeSurfer aseg subcortical volumes (8 bilateral pairs plus brainstem). Cortical maps were reduced from the 59,412 cortical grayordinate values to 360 parcels; surface area used triangle areas from the midthickness surf GIFTI and atlasroi masks. Four structural blocks are z-scored separately per subject.</li>
            <li><strong>Second task (n={rel_available}):</strong> tfMRI_RELATIONAL level-2 MSMAll activation contrast REL-MATCH (contrast 4, cope4), 360 Glasser parcels. {rel_missing_n} of the {n_full} cohort subjects lack this file; relational models use the {rel_available} complete cases in sorted order. Structural data were complete for all {n_full}.</li>
            <li><strong>Stacks:</strong> every feature-level stack concatenates per-block subject-z-scored features and fits one ridge with alpha tuned inside the outer-training folds. Structural blocks are thickness (360), area (360), myelin (360) and subcortical (17). The full stack concatenates WM activation (360), relational activation (360), WM task FC (64,620), structural (1,097) and rest FC (64,620) = 131,057 features. Exp 7's NNLS prediction stack (n=300) was not rerun at full n; Exp 8 tests the regularised concatenated-feature stacks requested.</li>
            <li><strong>Streaming:</strong> structural maps, surfaces, aseg stats and relational cope were downloaded individually (about 2.6 MB per subject) and reduced in memory; raw files were never saved. Only small per-subject vectors were kept outside git; no data or matrices are committed.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Pre-registered model (unchanged)</h3>
          <ul class="plain">
            <li><strong>Fixed recipe:</strong> subject z-score per block → inside each outer-training split, residualise features and target on covariates (age, sex, motion) with an intercept, fit ridge, add the covariate part back → alpha tuned by inner 4-fold subject-unique CV (MSE, 0.01–100000) → 20 random subject-unique 10-fold outer partitions.</li>
            <li><strong>Covariates:</strong> WM task / task FC: age, sex, motion_task; rest FC: age, sex, motion_rest; structural alone: age, sex, mean of task and rest motion; WM + structural / task + rest / all stacks: age, sex, motion_task, motion_rest; relational alone: age, sex, motion_rel; WM + relational stack: age, sex, motion_task, motion_rel; full stack: age, sex, motion_task, motion_rest, motion_rel.</li>
            <li><strong>Exact computation:</strong> exp8 uses a dual-kernel equivalent of exp7's ridge (outer Gram G and cross-Gram K; centred inner-fold Gram eigendecomposition for all alphas; outer solve (G + alpha I)c = yres). A 300-subject pilot reproduced exp7's rep-0 result exactly (r = 0.516258, identical alphas).</li>
            <li><strong>No leakage:</strong> feature scaling, confound residualisation, target residualisation and alpha tuning use outer-training subjects only; n=500/750/full are fixed prefix subsets; relational n=979 is fixed by file availability, not outcome.</li>
            <li><strong>Metrics:</strong> out-of-fold median r with 95% CI (2.5–97.5 percentile across 20 split designs), R², MAE, high/low accuracy by formula 50 + degrees(arcsin(r))/π and empirical train-fold median threshold, within 10 and 15 points.</li>
          </ul>
        </div>
      </div>

{LOG_END}
"""
    anchor_log = "      <h3>Experiment 7 — HCP task fMRI vs rest for NIH Toolbox cognition</h3>"
    if anchor_log not in page:
        raise SystemExit("Experiment 7 log anchor not found; site changed?")
    page = page.replace(anchor_log, log_section + anchor_log, 1)

    # Findings section.
    learned = []
    ts = task["summary"]
    rs = rest["summary"]
    learned.append(
        f"<li><strong>Full-cohort task activation:</strong> median r = {t_r['median']:.4f} (95% CI [{t_r['ci95_low']:.4f}, {t_r['ci95_high']:.4f}]), R² = {ts['r2']['median']:.4f}, MAE = {ts['mae']['median']:.2f}, high/low formula {ts['hi_lo_formula']['median']:.2f}% and empirical {ts['hi_lo_empirical']['median']:.2f}%, within 10 points {ts['within_10']['median']:.1f}% and within 15 points {ts['within_15']['median']:.1f}% (n={n_full}).</li>"
    )
    learned.append(
        f"<li><strong>Rest connectivity on the same {n_full} people:</strong> median r = {rest_r['median']:.4f} (95% CI [{rest_r['ci95_low']:.4f}, {rest_r['ci95_high']:.4f}]), R² = {rs['r2']['median']:.4f}, MAE = {rs['mae']['median']:.2f}, high/low formula {rs['hi_lo_formula']['median']:.2f}% and empirical {rs['hi_lo_empirical']['median']:.2f}%. Δr (task − rest) = {t_r['median'] - rest_r['median']:.4f}.</li>"
    )
    if struct:
        ss = struct["summary"]
        learned.append(
            f"<li><strong>Structural MRI alone:</strong> median r = {struct_r['median']:.4f} (95% CI [{struct_r['ci95_low']:.4f}, {struct_r['ci95_high']:.4f}]), R² = {ss['r2']['median']:.4f}, MAE = {ss['mae']['median']:.2f}, high/low formula {ss['hi_lo_formula']['median']:.2f}% and empirical {ss['hi_lo_empirical']['median']:.2f}% (n={n_full}; thickness + area + myelin + subcortical).</li>"
        )
    if stack_ts:
        sts = stack_ts["summary"]
        learned.append(
            f"<li><strong>Task + structural stack (feature-level ridge):</strong> median r = {stack_ts_r['median']:.4f} (95% CI [{stack_ts_r['ci95_low']:.4f}, {stack_ts_r['ci95_high']:.4f}]), R² = {sts['r2']['median']:.4f}, MAE = {sts['mae']['median']:.2f}, high/low formula {sts['hi_lo_formula']['median']:.2f}% and empirical {sts['hi_lo_empirical']['median']:.2f}% (n={n_full}).</li>"
        )
    if rel and stack_trel:
        rels = rel["summary"]
        st = stack_trel["summary"]
        learned.append(
            f"<li><strong>Second task family (RELATIONAL REL-MATCH, n={rel_available}):</strong> relational activation alone median r = {rel_r['median']:.4f} (95% CI [{rel_r['ci95_low']:.4f}, {rel_r['ci95_high']:.4f}]); WM + relational task feature stack median r = {stack_trel_r['median']:.4f} (95% CI [{stack_trel_r['ci95_low']:.4f}, {stack_trel_r['ci95_high']:.4f}]), R² = {st['r2']['median']:.4f}, MAE = {st['mae']['median']:.2f}. Compare with WM activation alone on the same {rel_available} people in the curve table.</li>"
        )
    if best_stack is not None:
        bs = best_stack["summary"]
        learned.append(
            f"<li><strong>Best regularised feature stack:</strong> {best_stack_label} median r = {bs['r']['median']:.4f} (95% CI [{bs['r']['ci95_low']:.4f}, {bs['r']['ci95_high']:.4f}]), R² = {bs['r2']['median']:.4f}, MAE = {bs['mae']['median']:.2f}, high/low formula {bs['hi_lo_formula']['median']:.2f}% and empirical {bs['hi_lo_empirical']['median']:.2f}% (n={best_stack_n}).</li>"
        )
    if stack_ts_r and rel_r and stack_trel_r and full_stack_r:
        tradeoff = (
            f"<li><strong>Stack trade-off:</strong> concatenating all columns into one ridge did not beat the best single task block. "
            f"Task + structural reached {stack_ts_r['median']:.4f} vs {t_r['median']:.4f} for WM activation alone (n={n_full}); "
            f"task + rest reached {stack_tr_r['median']:.4f} vs {rest_r['median']:.4f} for rest alone; "
            f"the full {full_stack['n_features']:,}-feature stack reached {full_stack_r['median']:.4f} (n={rel_available}). "
            f"The one positive stack was WM + relational: {stack_trel_r['median']:.4f} vs {rel_r['median']:.4f} for relational alone"
        )
        if task_rel_sub:
            trs = task_rel_sub["summary"]
            tradeoff += f" and {trs['r']['median']:.4f} for WM activation alone on the same {rel_available} people (Δr = +{stack_trel_r['median'] - trs['r']['median']:.4f})"
        tradeoff += ". Less equal-sized feature blocks survive ridge dilution better than 64,620-edge FC or 1,097-column structural blocks.</li>"
        learned.append(tradeoff)
    # Confirmed vs not confirmed.
    learned.append(
        "<li><strong>Confirmed on this cohort:</strong> the full-cohort task-activation result, the rest comparison, the structural-alone result and the feature-stack comparisons in the tables above, all under the same pre-registered model with alpha tuned inside folds. The n=500/n=750/full curve is reported in the table below. The second-task result is confirmed on the 979 complete-case subjects; it is not available for the 17 subjects without a relational cope file.</li>"
    )
    learned.append(
        "<li><strong>Not confirmed / limits:</strong> the external 2025 ~0.60 stack is a published anchor on a different cohort and feature set; reaching or not reaching 0.60 here does not directly replicate that study. The 95% CIs reflect split-design variability across 20 random 10-fold designs, not sampling uncertainty across people or sites. This is one HCP site and a healthy young-adult sample. Surface area is computed from the MSMAll 32k midthickness mesh rather than an HCP-provided area map. NNLS prediction stacking at full n was not rerun; the full-cohort stacks here are regularised ridge on concatenated features.</li>"
    )
    findings = f"""{FIND_START}
      <h2>Real numbers — Experiment 8</h2>
      <p class="note">HCP Young Adult 1200 full complete cohort (n={n_full}; relational n={rel_available}). Median across 20 random subject-unique 10-fold splits; 95% CI is the 2.5–97.5 percentile of r over splits. Same pre-registered ridge model, alpha tuned only inside outer-training folds. Target: CogTotalComp_AgeAdj. All feature-level stacks concatenate per-block subject-z-scored features and fit one ridge (not NNLS on predictions).</p>
      <h3>Full-cohort model table</h3>
{full_table(models)}
      <h3 style="margin-top:22px">Sample-size curve: n = 500, n = 750 and full</h3>
      <p class="note">n=500 and n=750 are the first 500/750 sorted subject IDs; full is all {n_full} complete subjects. Relational models use the first 500/750/full of the {rel_available} rel-complete subjects.</p>
{curve_table(curves, models)}
      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">
            {''.join(learned)}
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            <li><strong>Complete-cohort rule:</strong> {n_full} is every HCP Young Adult with complete WM cope11, four rest runs, two WM task runs, six motion files and CogTotalComp_AgeAdj (of 1,187 with the behavioral target). No subject was added or removed based on outcomes. Structural derivatives were complete for all {n_full}; relational cope4 was present for {rel_available} ({rel_missing_n} missing).</li>
            <li><strong>Curve subsets:</strong> n=500 and n=750 are nested prefixes of the sorted cohort, not independent samples. The curve shows stability with n, not external validation.</li>
            <li><strong>Split-design CI only:</strong> roughly ±{1.0 / (n_full - 3) ** 0.5:.2f} sampling uncertainty for r at n={n_full} is not in the 95% CI shown; all intervals are across split designs on the same people.</li>
            <li><strong>Single site:</strong> all subjects are HCP Young Adults; outer folds are subject-unique random 10-fold, not site-grouped.</li>
            <li><strong>Related subjects:</strong> HCP Young Adults include twins and siblings. Folds are subject-unique random 10-fold, not family-grouped; family IDs were not available in the open behavioral table used, so related people can fall in training and test. This is a potential source of optimism in the high-dimensional FC and structural models and was not tuned after seeing results.</li>
            <li><strong>Rest result above the anchor:</strong> full-cohort rest connectivity r = {rest_r['median']:.4f} is higher than Experiment 7's n=300 subset (0.2268) and the external ~0.26 anchor. The n=500 point is already 0.4121; a diagnostic fit on rows 300–500 alone gave rest r about 0.53 (not part of the main curve), while the first 300 gave 0.2268. Treat this as cohort-composition/sample heterogeneity observed on this cohort, not an outcome-based cohort change or external confirmation.</li>
            <li><strong>Target and covariates:</strong> CogTotalComp_AgeAdj (age-adjusted NIH Toolbox total cognition), healthy young adults. Age (band midpoint; 36+ coded 38), sex and motion are the pre-registered confounds; structural-alone uses mean task/rest motion since T1w/T2w structural scans are not fMRI runs.</li>
            <li><strong>Feature blocks:</strong> thickness (MSMAll dscalar parcel mean, mm), surface area (midthickness mesh triangle area per parcel, mm²), myelin (MyelinMap_BC MSMAll dscalar parcel mean, T1w/T2w ratio), subcortical (FreeSurfer aseg.stats volume_mm3, 17 structures: bilateral thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens, ventral DC + brainstem).</li>
            <li><strong>Relational contrast:</strong> REL-MATCH = contrast line 4 (cope4) in tfMRI_RELATIONAL_hp200_s2_level2_MSMAll.feat; motion_rel is the mean relative RMS of the two RELATIONAL runs. The 17 subjects lacking relational cope are excluded from relational models only.</li>
            <li><strong>Not run here:</strong> NNLS prediction stacking at full n, other task contrasts/parcellations, secondary NIH Toolbox composites, site harmonisation, and independent-cohort replication.</li>
          </ul>
        </div>
      </div>
{FIND_END}
"""
    anchor_find = "      <h2>Real numbers — Experiment 7</h2>"
    if anchor_find not in page:
        raise SystemExit("Experiment 7 findings anchor not found; site changed?")
    page = page.replace(anchor_find, findings + anchor_find, 1)

    # Queue item.
    anchor_q = "        <li><strong>Experiment 7 — HCP task fMRI vs rest (complete).</strong>"
    q_parts = [
        f"        <li><strong>Experiment 8 — Full HCP cohort, structural MRI, relational task and feature stacks (complete).</strong> All {n_full} complete HCP Young Adults; WM task activation median r = {t_r['median']:.4f}; rest connectivity {rest_r['median']:.4f}",
    ]
    if struct_r:
        q_parts.append(f"structural MRI alone {struct_r['median']:.4f}")
    if stack_ts_r:
        q_parts.append(f"task + structural stack {stack_ts_r['median']:.4f}")
    if stack_tr_r:
        q_parts.append(f"task + rest stack {stack_tr_r['median']:.4f}")
    if stack_tsr_r:
        q_parts.append(f"task + structural + rest stack {stack_tsr_r['median']:.4f}")
    if rel_r:
        q_parts.append(f"relational activation (n={rel_available}) {rel_r['median']:.4f}")
    if stack_trel_r:
        q_parts.append(f"WM + relational stack {stack_trel_r['median']:.4f}")
    if full_stack_r:
        q_parts.append(f"full feature stack (n={rel_available}) {full_stack_r['median']:.4f}")
    q_item = "; ".join(q_parts) + ". Curve at n=500, n=750 and full reported on the site and notebook.</li>\n"
    if anchor_q not in page:
        raise SystemExit("queue anchor not found; site changed?")
    page = page.replace(anchor_q, q_item + anchor_q, 1)

    # Footer link and data note.
    link_anchor = "<code>experiments/results/exp7_results.json</code>.</p>"
    link_new = "<code>experiments/results/exp7_results.json</code>, <code>experiments/results/exp8_results.json</code>.</p>"
    if link_anchor in page:
        page = page.replace(link_anchor, link_new, 1)
    else:
        # if exp8 link already there, leave it
        pass
    old_data = "Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives); HCP Young Adult open-access S3 (HCP_1200) for Experiment 7. Baseline: connectome-iq project. All test numbers are out-of-fold; ABIDE splits are site-grouped, Experiment 7 splits are subject-unique within one HCP cohort."
    new_data = "Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives); HCP Young Adult open-access S3 (HCP_1200) for Experiments 7 and 8 (task, rest, structural MRI and relational task). Baseline: connectome-iq project. All test numbers are out-of-fold; ABIDE splits are site-grouped, HCP splits are subject-unique within one cohort."
    if old_data in page:
        page = page.replace(old_data, new_data, 1)

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied {len(copied)} exp8 JSON files")


if __name__ == "__main__":
    main()
