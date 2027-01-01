"""Add Experiment 11 (full 1,079-subject HCP-YA rest FC: family-batch folds,
elastic net, RBF kernel ridge and covariate checks) to the flat site.

Reads experiments/results/exp11_results.json, inserts Experiment 11 above
Experiment 11, updates hero, queue and footer, and copies the aggregate JSON
and per-model JSON files to site/public/. Fails loudly if anchors are missing.
No subject rows are copied; all JSON files are aggregate only.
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

MODEL_LABEL = {
    "ridge_age_sex_motion": ("Pre-registered ridge", "age, sex, motion"),
    "ridge_age_sex": ("Ridge, motion removed", "age, sex"),
    "ridge_age_sex_motion_icv": ("Ridge, brain volume added", "age, sex, motion, ICV"),
    "ridge_age_sex_icv": ("Ridge, motion removed + brain volume", "age, sex, ICV"),
    "enet_age_sex_motion": ("Elastic net", "age, sex, motion"),
    "rbf_age_sex_motion": ("RBF kernel ridge", "age, sex, motion"),
}
COMPARE_LABEL = {
    "rbf_vs_ridge": "RBF kernel ridge − pre-registered ridge",
    "enet_vs_ridge": "Elastic net − pre-registered ridge",
    "ridge_no_motion_vs_primary": "Ridge without head motion − primary",
    "ridge_add_icv_vs_primary": "Ridge + brain volume (ICV) − primary",
    "ridge_no_motion_add_icv_vs_primary": "Ridge without head motion + ICV − primary",
    "ridge_add_icv_vs_no_motion": "Ridge + ICV (no motion) − ridge without motion",
}
MODEL_ORDER = list(MODEL_LABEL)


def esc(x) -> str:
    return html.escape(str(x))


def r_cell(m: dict) -> str:
    s = m["summary"]["r"]
    return f"{s['median']:.4f} (95% split-design range {s['ci95_low']:.4f} to {s['ci95_high']:.4f})"


def model_rows(d: dict) -> str:
    rows = []
    for key in MODEL_ORDER:
        m = d["models"].get(key)
        if not m:
            continue
        s = m["summary"]
        lab, cov = MODEL_LABEL[key]
        tag = '<span class="tag good">primary</span>' if key == "ridge_age_sex_motion" else '<span class="tag">sensitivity</span>'
        rows.append(
            "<tr>"
            f"<td>{tag}<strong>{esc(lab)}</strong><div class=\"note\">{esc(cov)}</div></td>"
            f"<td class=\"num\">{s['n']}</td>"
            f"<td class=\"num\"><strong>{s['r']['median']:.4f}</strong></td>"
            f"<td class=\"num\">{s['r']['ci95_low']:.4f} to {s['r']['ci95_high']:.4f}</td>"
            f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
            f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
            f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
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
            f"<td class=\"num\">{c['n_reps_b_better_r']}/{c['n_paired_reps']}</td>"
            f"<td class=\"num\">{c['median_delta_r2_b_minus_a']:+.4f}</td>"
            f"<td class=\"num\">{c['median_delta_mae_b_minus_a']:+.3f}</td>"
            f"<td class=\"num\">{c['median_delta_hi_lo_formula_b_minus_a']:+.2f}</td>"
            "</tr>"
        )
    return "".join(rows)


def main() -> None:
    d = json.loads((RES / "exp11_results.json").read_text())
    page = INDEX.read_text()
    shutil.copyfile(RES / "exp11_results.json", PUB / "exp11_results.json")
    for p in sorted(RES.glob("exp11_*.json")):
        if p.name == "exp11_results.json":
            continue
        shutil.copyfile(p, PUB / p.name)

    meta = d["meta"]
    models = d["models"]
    primary = models["ridge_age_sex_motion"]
    ps = primary["summary"]
    ref = (d.get("gap_vs_exp9_996") or {}).get("reference") or {}
    gap = (d.get("gap_vs_exp9_996") or {}).get("gap_r_full_minus_ref")
    comps = d.get("comparisons", {})
    enet = models.get("enet_age_sex_motion")
    rbf = models.get("rbf_age_sex_motion")
    nom = models.get("ridge_age_sex")
    icv = models.get("ridge_age_sex_motion_icv")
    both = models.get("ridge_age_sex_icv")
    cohort = meta["cohort"]
    fam = meta["family_grouping"]

    r_med = ps["r"]["median"]
    r_lo, r_hi = ps["r"]["ci95_low"], ps["r"]["ci95_high"]
    if r_lo > 0.457:
        rec_line = (
            f"The full-cohort primary median r = {r_med:.4f} (95% split-design range {r_lo:.4f} to {r_hi:.4f}) "
            f"is above the published 0.457 benchmark, with the split-design range above 0.457 on this protocol."
        )
    elif r_med > 0.457:
        rec_line = (
            f"The full-cohort primary median r = {r_med:.4f} (95% split-design range {r_lo:.4f} to {r_hi:.4f}) "
            f"is above 0.457, but the range reaches below 0.457; this is not a confirmed beat."
        )
    else:
        rec_line = (
            f"The full-cohort primary median r = {r_med:.4f} (95% split-design range {r_lo:.4f} to {r_hi:.4f}) "
            f"is below the published 0.457 benchmark."
        )
    if r_lo >= 0.50:
        target_line = "The 0.50 owner target is met with the split-design range at or above 0.50."
    elif r_med >= 0.50:
        target_line = "The 0.50 owner target is not confirmed: the median is at or above 0.50 but the range reaches below 0.50."
    else:
        target_line = "The 0.50 owner target is not met."

    gap_line = "n/a"
    if gap is not None and ref:
        gap_line = (
            f"Full n={ps['n']} family-batch primary median r = {r_med:.4f} versus Exp 9 n={ref['n']} "
            f"subject-unique rest median r = {ref['median_r']:.4f}; gap = {gap:+.4f} r. "
            "This gap is not paired: the sample (1,079 vs 996 complete cases) and the outer-fold "
            "grouping (family-batch-grouped vs subject-unique) both differ, so it is not a pure sample-size effect."
        )

    def delta_sentence(c, name):
        if not c:
            return ""
        direction = "improved" if c["median_delta_r_b_minus_a"] > 0 else "did not improve"
        return (
            f"{name}: paired median Δr = {c['median_delta_r_b_minus_a']:+.4f} "
            f"(95% split-design interval {c['delta_r_ci95'][0]:+.4f} to {c['delta_r_ci95'][1]:+.4f}); "
            f"{direction} in {c['n_reps_b_better_r']}/{c['n_paired_reps']} split designs; "
            f"ΔR² = {c['median_delta_r2_b_minus_a']:+.4f}, ΔMAE = {c['median_delta_mae_b_minus_a']:+.3f}."
        )

    exp10_log = f'''<!-- EXP11_LOG_START -->
      <h3>Experiment 11 — Full-cohort HCP-YA rest FC: family-batch folds, elastic net, RBF kernel and covariate checks</h3>
      <p class="note">2027-01-01 · Complete · HCP Young Adult n={cohort['n']} resting-state matrices · Target CogTotalComp_AgeAdj · 20 family-batch-grouped 10-fold split designs (whole family-disjoint batches held out) · No subject rows or data committed</p>
      <p><strong>Question.</strong> What does the pre-registered rest model give on all {cohort['n']} extracted HCP-YA resting-state matrices with family-batch-grouped folds, and how large is the gap against the 996-subject rest result (0.4371)? Are elastic net or RBF kernel ridge better than ridge? How do brain volume (ICV) and head motion affect the rest model when added or removed?</p>
      <div class="cols">
        <div class="box">
          <h3>Cohort, family proxy and protocol</h3>
          <ul class="plain">
            <li><strong>Rest FC:</strong> {meta['n_features']:,} Glasser-360 Fisher-z edges per subject; all available resting runs averaged (1,005 with 4 runs, 11 with 3, 57 with 2, 6 with 1).</li>
            <li><strong>Target:</strong> NIH Toolbox total cognition, age-adjusted (<code>CogTotalComp_AgeAdj</code>); same target as Experiments 7–9.</li>
            <li><strong>Family proxy:</strong> {esc(fam['source'].split('(')[0].strip())} — {esc(fam['family_batch_summary']['n_batches'])} family-disjoint batches, sizes {fam['family_batch_summary']['batch_size_min']} to {fam['family_batch_summary']['batch_size_max']} (median {fam['family_batch_summary']['batch_size_median']:.1f}), all {fam['family_batch_summary']['n_subjects_mapped']} subjects mapped. Whole batches are held out per fold. Exact <code>Pedigree_ID</code> leave-one-family-out remains unavailable.</li>
            <li><strong>Outer CV:</strong> 20 random family-batch-grouped 10-fold partitions (seeds 20261231 + 1000×rep). Inner alpha tuning is subject-unique 4-fold CV inside outer-training folds only; no test labels enter scaling, confound fits, screening or tuning.</li>
            <li><strong>Pre-processing:</strong> subject-level edge z-scoring → training-fold confound residualisation of edges and target (intercept + covariates) → training-fold edge standardisation → model on residual target → linear covariate add-back.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Primary and sensitivity models, paired checks</h3>
          <ul class="plain">
            <li><strong>Pre-registered ridge (primary):</strong> covariates age, sex and head motion (mean relative RMS). Alpha grid 0.01 to 100,000, MSE inner CV, dual-kernel ridge.</li>
            <li><strong>Elastic net sensitivity:</strong> same folds, target, covariates and pre-processing. Top 2,000 edges by absolute correlation with the outer-training residual target; <code>ElasticNetCV</code> with l1_ratio 0.1/0.5/0.9 and a 10-point alpha grid from 0.005×alpha_max to 0.8×alpha_max, tuned by inner 4-fold subject-unique CV.</li>
            <li><strong>RBF kernel ridge sensitivity:</strong> same folds, target, covariates and pre-processing. Gaussian kernel on standardised residual edges; gamma 0.25/0.5/1/2 × (1/median squared distance) and alpha 0.01 to 100,000 tuned by inner 4-fold CV on outer-training rows only.</li>
            <li><strong>Covariate checks:</strong> ridge with head motion removed (age, sex); ridge with brain volume added (age, sex, motion, <code>FS_IntraCranial_Vol</code>); ridge with head motion removed and brain volume added (age, sex, ICV).</li>
            <li><strong>Paired comparisons:</strong> every model uses the identical 20 split designs; deltas are paired by split design with the 2.5–97.5 percentile interval across designs.</li>
          </ul>
        </div>
      </div>

'''
    anchor_log = "<!-- EXP10_LOG_START -->"
    if anchor_log not in page:
        raise SystemExit("EXP10 log anchor not found; site changed?")
    page = page.replace(anchor_log, exp10_log + anchor_log, 1)

    exp10_findings = f'''<!-- EXP11_FINDINGS_START -->
      <h2>Real numbers — Experiment 11</h2>
      <p class="note">All rows are medians over 20 family-batch-grouped 10-fold split designs on n={cohort['n']} HCP Young Adults. 95% ranges are the 2.5–97.5 percentiles across split designs (not subject-sampling CIs). High/low accuracy = 50% + arcsin(r)/π computed from each split's r. Target: CogTotalComp_AgeAdj. No subject rows are stored.</p>

      <h3>1. Primary and sensitivity models — one number per model</h3>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Model</th><th class="num">n</th><th class="num">median r</th><th class="num">95% split-design range r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low accuracy</th></tr></thead>
          <tbody>{model_rows(d)}</tbody>
        </table>
      </div>

      <h3 style="margin-top:26px">2. Gap against the 996-subject rest result</h3>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Result</th><th class="num">n</th><th class="num">median r</th><th class="num">95% split-design range r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low accuracy</th></tr></thead>
          <tbody>
            <tr><td><strong>Exp 9 / Exp 8 rest reference</strong><div class="note">20 subject-unique 10-fold split designs; complete-case cohort</div></td><td class="num">{ref.get('n', 996)}</td><td class="num"><strong>{ref.get('median_r', 0.437073):.4f}</strong></td><td class="num">{ref.get('r_ci95_across_splits', [0.425066, 0.454812])[0]:.4f} to {ref.get('r_ci95_across_splits', [0.425066, 0.454812])[1]:.4f}</td><td class="num">{ref.get('median_r2', 0.190843):.4f}</td><td class="num">{ref.get('median_mae', 14.798557):.2f}</td><td class="num">{ref.get('median_hi_lo_formula', 58.2497):.2f}%</td></tr>
            <tr><td><span class="tag good">full</span><strong>Exp 11 full rest primary</strong><div class="note">n=1,079 extracted rest matrices; 20 family-batch-grouped 10-fold split designs</div></td><td class="num">{ps['n']}</td><td class="num"><strong>{r_med:.4f}</strong></td><td class="num">{r_lo:.4f} to {r_hi:.4f}</td><td class="num">{ps['r2']['median']:.4f}</td><td class="num">{ps['mae']['median']:.2f}</td><td class="num">{ps['hi_lo_formula']['median']:.2f}%</td></tr>
          </tbody>
        </table>
      </div>
      <p class="note" style="margin-top:8px">{esc(gap_line)}</p>

      <h3 style="margin-top:26px">3. Paired comparisons across the 20 split designs</h3>
      <p class="note">Positive Δr/ΔR²/Δ high-low means model B (the second named model) is higher/better; negative ΔMAE means lower error. Paired by identical split design.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Contrast</th><th class="num">paired designs</th><th class="num">median Δr (B−A)</th><th class="num">95% split-design interval Δr</th><th class="num">B better</th><th class="num">median ΔR²</th><th class="num">median ΔMAE</th><th class="num">Δ high/low accuracy</th></tr></thead>
          <tbody>{comparison_rows(d)}</tbody>
        </table>
      </div>

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">
            <li><strong>Primary full-cohort result:</strong> median r = {r_med:.4f} (95% split-design range {r_lo:.4f} to {r_hi:.4f}), R² = {ps['r2']['median']:.4f}, MAE = {ps['mae']['median']:.2f}, high/low accuracy {ps['hi_lo_formula']['median']:.2f}%. {esc(rec_line)} {esc(target_line)}</li>
            <li><strong>Gap vs 996:</strong> {esc(gap_line)}</li>
            <li><strong>Elastic net vs ridge:</strong> {esc(delta_sentence(comps.get('enet_vs_ridge'), 'Elastic net minus ridge'))}</li>
            <li><strong>RBF kernel ridge vs ridge:</strong> {esc(delta_sentence(comps.get('rbf_vs_ridge'), 'RBF kernel ridge minus ridge'))}</li>
            <li><strong>Head motion removed:</strong> {esc(delta_sentence(comps.get('ridge_no_motion_vs_primary'), 'Ridge without motion minus primary'))}</li>
            <li><strong>Brain volume added:</strong> {esc(delta_sentence(comps.get('ridge_add_icv_vs_primary'), 'Ridge + ICV minus primary'))} With motion also removed: {esc(delta_sentence(comps.get('ridge_no_motion_add_icv_vs_primary'), 'Ridge without motion + ICV minus primary'))}</li>
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and what is still unconfirmed</h3>
          <ul class="plain">
            <li><strong>Family proxy, not exact family IDs:</strong> the public 20 family-disjoint batches come from HCP restricted Pedigree_ID; exact leave-one-family-out and twin-pair checks remain unavailable.</li>
            <li><strong>Gap is not paired:</strong> the 996 reference used subject-unique folds and a complete-case cohort; the full result adds 83 subjects and uses family-batch folds. The difference combines sample composition and fold grouping.</li>
            <li><strong>Split-design uncertainty only:</strong> the 20 designs share the same subjects and batches; the 2.5–97.5 percentile range measures split-design spread, not sampling uncertainty across people.</li>
            <li><strong>Elastic net is one sparse variant:</strong> training-fold top-2,000 screening and a restricted alpha grid were used for tractability; other feature-selection or sparse penalties were not tested.</li>
            <li><strong>RBF grid is finite:</strong> four gamma scales and the lab alpha grid were tuned inside outer-training folds; other kernels or nonlinear feature maps were not tested.</li>
            <li><strong>Single cohort:</strong> HCP Young Adults only; no external replication, no site harmonisation, and 69 subjects have fewer than four resting runs (all available runs averaged).</li>
            <li><strong>Target and composite:</strong> only CogTotalComp_AgeAdj; other NIH Toolbox composites were not tested here.</li>
            <li>Aggregate JSON: <a href="exp11_results.json">exp11_results.json</a> · scripts <code>experiments/exp11_hcp_rest/prepare_exp11.py</code>, <code>run_exp11.py</code>, <code>aggregate_exp11.py</code>.</li>
          </ul>
        </div>
      </div>

'''
    anchor_find = "<!-- EXP10_FINDINGS_START -->"
    if anchor_find not in page:
        raise SystemExit("EXP10 findings anchor not found; site changed?")
    page = page.replace(anchor_find, exp10_findings + anchor_find, 1)

    # Mission sentence
    old_mission_end = "family-batch-grouped folds remain the headline with subject-unique beside it.</p>"
    new_mission_end = (
        "family-batch-grouped folds remain the headline with subject-unique beside it. Experiment 11 fits the "
        "pre-registered rest model to all 1,079 extracted HCP-YA resting-state matrices with family-batch-grouped "
        "folds, checks elastic net, RBF kernel ridge, brain volume and head motion, and reports the gap against "
        "the 996-subject rest result (0.4371).</p>"
    )
    if old_mission_end not in page:
        raise SystemExit("mission anchor not found; site changed?")
    page = page.replace(old_mission_end, new_mission_end, 1)

    # Hero stats (current Exp 9 block)
    old_stats = (
        "      <div class=\"stats\">\n"
        "        <div class=\"stat\"><div class=\"num\">0.6391</div><div class=\"lab\">Exp 10 family-grouped best · all-7-task stack (ridge concat) schaefer · n=960 (subject-unique 0.6477)</div></div>\n"
        "        <div class=\"stat\"><div class=\"num\">0.5548</div><div class=\"lab\">Exp 10 best single-task family10 median r · WM 2BK-0BK at schaefer · n=996 (subject-unique 0.5605)</div></div>\n"
        "        <div class=\"stat\"><div class=\"num\">0.5781</div><div class=\"lab\">WM + relational stack at full n=979 · Schaefer-200 family10 (subject-unique 0.5878; Glasser 0.5443)</div></div>\n"
        "        <div class=\"stat\"><div class=\"num\">0.5882</div><div class=\"lab\">Glasser WM + relational stack at prefix n=500 (family10) vs full n=979 0.5443 and random-500 median 0.5206 · gap is cohort composition, not feature scaling</div></div>\n"
        "      </div>"
    )
    enet_d = comps.get("enet_vs_ridge", {})
    rbf_d = comps.get("rbf_vs_ridge", {})
    new_stats = (
        "      <div class=\"stats\">\n"
        f"        <div class=\"stat\"><div class=\"num\">{r_med:.4f}</div><div class=\"lab\">Exp 11 full-cohort rest FC median r · HCP n={cohort['n']}, family-batch-grouped folds · range {r_lo:.4f} to {r_hi:.4f}</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{gap:+.4f}</div><div class=\"lab\">Exp 11 gap vs 996-subject rest result (0.4371) · full n={cohort['n']} family-batch primary</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{rbf_d.get('median_delta_r_b_minus_a', 0):+.4f}</div><div class=\"lab\">Exp 11 RBF kernel ridge − ridge paired median Δr · same 20 family-batch split designs</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{enet_d.get('median_delta_r_b_minus_a', 0):+.4f}</div><div class=\"lab\">Exp 11 elastic net − ridge paired median Δr · same 20 family-batch split designs</div></div>\n"
        "      </div>"
    )
    if old_stats not in page:
        raise SystemExit("hero stats anchor not found; site changed?")
    page = page.replace(old_stats, new_stats, 1)

    # Queue: insert Experiment 11 item right after <ol class="queue">
    q_open = '<ol class="queue">\n'
    if q_open not in page:
        raise SystemExit("queue open anchor not found; site changed?")
    q_item = (
        f'        <li><strong>Experiment 11 — Full-cohort HCP-YA rest FC: family-batch folds, model and covariate checks (complete).</strong> '
        f'All {cohort["n"]} extracted rest matrices, target CogTotalComp_AgeAdj, 20 family-batch-grouped 10-fold split designs. '
        f'Primary ridge median r = {r_med:.4f} (range {r_lo:.4f} to {r_hi:.4f}); R² {ps["r2"]["median"]:.4f}, MAE {ps["mae"]["median"]:.2f}, '
        f'high/low {ps["hi_lo_formula"]["median"]:.2f}%. '
        f'Gap vs 996 rest result (0.4371) = {gap:+.4f} r (not paired). '
        f'Elastic net Δr = {enet_d.get("median_delta_r_b_minus_a", 0):+.4f}, RBF kernel ridge Δr = {rbf_d.get("median_delta_r_b_minus_a", 0):+.4f}; '
        'brain volume and head-motion covariate checks and paired split-design intervals on the site and notebook. Exact family IDs remain restricted.</li>\n'
    )
    page = page.replace(q_open, q_open + q_item, 1)

    # Footer links and data note
    old_link = '<code>experiments/results/exp9_results.json</code>, <code>experiments/results/exp10_results.json</code>.</p>'
    new_link = '<code>experiments/results/exp9_results.json</code>, <code>experiments/results/exp10_results.json</code>, <code>experiments/results/exp11_results.json</code>.</p>'
    if old_link not in page:
        raise SystemExit("footer link anchor not found; site changed?")
    page = page.replace(old_link, new_link, 1)
    old_data = 'HCP Young Adult open-access S3 (HCP_1200) for Experiments 7–10 (task, rest, structural MRI, WM, relational, SOCIAL, motor, language, emotion and gambling tasks).'
    new_data = 'HCP Young Adult open-access S3 (HCP_1200) for Experiments 7–11 (task, rest, structural MRI, WM, relational, SOCIAL, motor, language, emotion and gambling tasks; full 1,079-subject rest checks in Experiment 11).'
    if old_data not in page:
        raise SystemExit("footer data anchor not found; site changed?")
    page = page.replace(old_data, new_data, 1)
    old_footer = 'HCP splits use family-batch-grouped folds as the headline with subject-unique beside it plus leave-one-family-batch-out proxy folds in Experiment 9.'
    new_footer = 'HCP splits use family-batch-grouped folds as the headline with subject-unique beside it plus leave-one-family-batch-out proxy folds in Experiment 9; Experiment 11 adds full 1,079-subject rest model, elastic net, RBF kernel ridge and covariate checks on those family-batch folds.'
    if old_footer in page:
        page = page.replace(old_footer, new_footer, 1)

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied exp11_results.json + per-model JSONs")


if __name__ == "__main__":
    main()
