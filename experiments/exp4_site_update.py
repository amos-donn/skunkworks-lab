"""Update the existing flat Skunkworks Lab site with Experiment 4 results.

This script reads the current site/public/index.html, inserts the Experiment 4
section and tables, updates the hero and queue text, and copies the exp4_*
result JSON files into site/public/. It leaves Experiments 1-3 content intact
and does not touch site/build.py or other experiments' files. It fails loudly
if an expected anchor is missing, so another chat's site changes are not
silently reverted.
"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"
PUB = ROOT / "site" / "public"
INDEX = PUB / "index.html"

DS_ORDER = ["cc200", "cc400", "abide2_hcp", "abide2_gordon"]
DS_LABEL = {
    "cc200": "ABIDE I · CC200",
    "cc400": "ABIDE I · CC400",
    "abide2_hcp": "ABIDE II · HCP2016",
    "abide2_gordon": "ABIDE II · Gordon2014",
}
MODE_LABEL = {
    "raw": ("Raw FIQ reference", "best target; carried into the full model"),
    "type_z": ("FIQ z-scored inside test-type family", "training-family mean/SD only; mapped back with training family stats"),
    "site_z": ("FIQ z-scored inside scanning site", "training-site mean/SD only; held-out sites map back with training global stats"),
}


def target_rows(d: dict) -> str:
    rows = []
    for ds in DS_ORDER:
        meta = d["datasets"][ds]
        for mode in ("raw", "type_z", "site_z"):
            s = meta["results"][mode]
            label, note = MODE_LABEL[mode]
            if mode == "raw":
                tag = '<span class="tag good">best</span>'
            else:
                tag = '<span class="tag">tested</span>'
            rows.append(
                "<tr>"
                f"<td><strong>{DS_LABEL[ds]}</strong><div class=\"note\">n={meta['n']} · {meta['n_sites']} sites · {meta['n_edges']:,} edges</div></td>"
                f"<td>{tag}{html.escape(label)}<div class=\"note\">{html.escape(note)}</div></td>"
                f"<td class=\"num\"><strong>{s['r']['median']:.4f}</strong></td>"
                f"<td class=\"num\">{s['r']['q25']:.4f} to {s['r']['q75']:.4f}</td>"
                f"<td class=\"num\">{s['r']['min']:.4f} to {s['r']['max']:.4f}</td>"
                f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
                f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
                f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
                f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
                f"<td class=\"num\">{s['n_splits_r_gt_020']}/{s['n_reps']}</td>"
                f"<td class=\"num\">{s['n_splits_r_ge_050']}/{s['n_reps']}</td>"
                "</tr>"
            )
    return "".join(rows)


def type_rows(d: dict, grouping: str) -> str:
    rows = []
    for ds in DS_ORDER:
        ts = d["type_splits"][ds]
        for g, v in ts["groups"][grouping].items():
            s = v["summary"]
            star = "*" if s["n_sites"] <= 6 else ""
            design = "leave-one-site-out*" if s["n_sites"] <= 6 else "5 site-grouped designs"
            rows.append(
                "<tr>"
                f"<td><strong>{DS_LABEL[ds]}</strong></td>"
                f"<td>{html.escape(g)}{star}</td>"
                f"<td class=\"num\">{s['n']}</td>"
                f"<td class=\"num\">{s['n_sites']}</td>"
                f"<td class=\"num\"><strong>{s['r']['median']:.4f}</strong></td>"
                f"<td class=\"num\">{s['r']['min']:.4f} to {s['r']['max']:.4f}</td>"
                f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
                f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
                f"<td class=\"num\">{design}</td>"
                "</tr>"
            )
    return "".join(rows)


def main() -> None:
    d = json.loads((RES / "exp4_results.json").read_text())
    page = INDEX.read_text()

    # Copy result assets.
    copied = []
    for p in sorted(RES.glob("exp4_*.json")):
        shutil.copyfile(p, PUB / p.name)
        copied.append(p.name)

    old_mission = (
        '<div class="mission">\n'
        '        <p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. Owner checkpoint: 65% high/low accuracy. Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, and scored on people the model has never seen.</p>\n'
        '      </div>'
    )
    new_mission = (
        '<div class="mission">\n'
        '        <p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. New owner target: median out-of-site r &gt;= 0.50 (published record 0.46); owner checkpoint: 65% high/low accuracy. Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, and scored on people the model has never seen.</p>\n'
        '      </div>'
    )
    if old_mission not in page:
        raise SystemExit("mission anchor not found; site changed?")
    page = page.replace(old_mission, new_mission, 1)

    old_stats = '''      <div class="stats">
        <div class="stat"><div class="num">0.3955</div><div class="lab">Exp 3 best median out-of-site r · ABIDE II · HCP2016 · Motion scrubbing, 5 splits</div></div>
        <div class="stat"><div class="num">0.3787</div><div class="lab">Exp 3 median r · ABIDE II Gordon2014 raw Fisher-z (second atlas)</div></div>
        <div class="stat"><div class="num">0.3906</div><div class="lab">Exp 3 median r · ABIDE II HCP2016 raw Fisher-z, 5 splits</div></div>
        <div class="stat"><div class="num">57.4%</div><div class="lab">best median high/low accuracy (formula) · target 65%</div></div>
      </div>'''
    new_stats = '''      <div class="stats">
        <div class="stat"><div class="num">0.3906</div><div class="lab">Exp 4 best full-cohort median r · raw FIQ · ABIDE II HCP2016, 5 splits</div></div>
        <div class="stat"><div class="num">0.4055</div><div class="lab">Exp 4 best feasible test-type subgroup · ABIDE II Gordon2014 WISC-IV (4 sites)*</div></div>
        <div class="stat"><div class="num">0.2527</div><div class="lab">Exp 4 median r · ABIDE I CC200 raw FIQ, 5 splits</div></div>
        <div class="stat"><div class="num">57.3%</div><div class="lab">Exp 4 best high/low accuracy (formula) · target r &gt;= 0.50 and 65% not met</div></div>
      </div>'''
    if old_stats not in page:
        raise SystemExit("hero stats anchor not found; site changed?")
    page = page.replace(old_stats, new_stats, 1)

    exp4_section = '''      <h3>Experiment 4 — Target harmonisation and FIQ test-type splits</h3>
      <p class="note">2026-12-31 · Complete · Fixed Experiment 2 model, 5 random site-grouped 6-fold splits per dataset (first 5 Experiment 2 designs)</p>
      <p><strong>Question.</strong> Does mixing FIQ test types (different IQ scales) add noise to out-of-site IQ prediction? Does predicting a training-site-standardised FIQ, using training-site statistics only, improve prediction? New owner target: median r &gt;= 0.50 (published record 0.46).</p>
      <div class="cols">
        <div class="box">
          <h3>Target modes and protocol</h3>
          <ul class="plain">
            <li><strong>Fixed model:</strong> the Experiment 2/3 winner, unchanged. Subject edge z-scoring → confound residualisation of edges and target → ridge (alpha tuned by inner 4-fold site-grouped CV on training data only) → covariate add-back. Every split is grouped by site.</li>
            <li><strong>raw:</strong> raw FIQ reference.</li>
            <li><strong>type_z:</strong> FIQ z-scored inside each FIQ test-type family (WASI, WISC, WAIS, OTHER, UNKNOWN) with outer-training mean/SD only. Test predictions map back to raw FIQ with training family stats (global training stats if fewer than 10 training subjects or invalid SD).</li>
            <li><strong>site_z:</strong> FIQ z-scored inside each scanning site with outer-training mean/SD only (minimum 5 training subjects and valid SD, otherwise global). Held-out test sites have no site stats, so they map back with global training mean/SD.</li>
            <li><strong>Splits:</strong> same first 5 Experiment 2 site-grouped 6-fold designs for every mode. Raw mode reproduces Experiment 3's raw reference exactly (CC200 0.2527, CC400 0.2373, HCP2016 0.3906, Gordon2014 0.3787).</li>
          </ul>
        </div>
        <div class="box">
          <h3>FIQ test-type splits and site confounding</h3>
          <ul class="plain">
            <li><strong>Sources:</strong> ABIDE I test type from the PCP phenotype <code>FIQ_TEST_TYPE</code> keyed by <code>FILE_ID</code>; ABIDE II baseline test type from a public ABIDE II phenotype table whose FIQ values match all 866 cohort values exactly.</li>
            <li><strong>Families:</strong> ABIDE I: WASI 504, WISC 176, WAIS 59, OTHER 92, UNKNOWN 131. ABIDE II: WASI 344, WISC 326, WAIS 96, OTHER 100.</li>
            <li><strong>Confounded with site:</strong> only 9 of 19 ABIDE I sites and 5 of 16 ABIDE II sites have more than one family. Several raw test types exist at only one site. A test-type split is also close to a site split.</li>
            <li><strong>Split rule:</strong> fixed raw-FIQ model ran inside each family and raw test type with n &gt;= 30 and &gt;= 3 sites. Groups with 6 or fewer sites are leave-one-site-out*: each site is its own fold, and repeated seeds only permute fold labels.</li>
            <li><strong>Honesty:</strong> target stats, feature scaling, confound models and alpha tuning use outer-training data only; no test-site labels enter any fit. Small groups have extreme covariate extrapolation and unstable negative r/MAE.</li>
          </ul>
        </div>
      </div>

'''
    anchor_log = "      <h2>Experiment log</h2>\n\n"
    if anchor_log not in page:
        raise SystemExit("experiment log anchor not found; site changed?")
    page = page.replace(anchor_log, anchor_log + exp4_section, 1)

    type_family = type_rows(d, "family")
    type_raw = type_rows(d, "raw_type")
    exp4_findings = f'''      <h2>Real numbers — Experiment 4</h2>
      <p class="note">Median across the first 5 random site-grouped 6-fold split designs from Experiment 2. r = out-of-site Pearson correlation between mapped-back prediction and raw FIQ; high/low formula = 50% + arcsin(r)/π; empirical high/low uses each outer-training fold's median FIQ. Target statistics and tuning use outer-training data only. Raw rows are the reference; neither harmonised target helped.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Dataset</th><th>Target</th><th class="num">median r</th><th class="num">IQR r</th><th class="num">range r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th class="num">splits r &gt; 0.20</th><th class="num">splits r &gt;= 0.50</th></tr></thead>
          <tbody>{target_rows(d)}</tbody>
        </table>
      </div>

      <h3 style="margin-top:26px">FIQ test-type family splits (fixed raw-FIQ model within group)</h3>
      <p class="note">Higher is better. Only groups with n &gt;= 30 and &gt;= 3 sites were fitted. * Groups with 6 or fewer sites are leave-one-site-out: one unique design, repeated seeds only permute fold labels. Small WAIS/OTHER groups have unstable covariate extrapolation on held-out sites (for example ABIDE II OTHER MAE 59.84, R² -31.76); their negative r is not evidence that within-scale IQ is unpredictable. No fitted group had any split with r &gt;= 0.50.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Dataset</th><th>Family</th><th class="num">n</th><th class="num">sites</th><th class="num">median r</th><th class="num">range r</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th>design</th></tr></thead>
          <tbody>{type_family}</tbody>
        </table>
      </div>

      <h3 style="margin-top:26px">Raw FIQ test-type splits</h3>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Dataset</th><th>Raw test type</th><th class="num">n</th><th class="num">sites</th><th class="num">median r</th><th class="num">range r</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th>design</th></tr></thead>
          <tbody>{type_raw}</tbody>
        </table>
      </div>

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">
            <li><strong>Neither target helped; raw FIQ stays.</strong> Relative to raw, type_z loses 0.020 to 0.098 r and site_z loses 0.005 to 0.009 r on all four datasets. No harmonised target beats raw on any dataset, so raw FIQ is carried into the full model; the reference rows above are the full-model numbers in the usual format.</li>
            <li><strong>Harmonised-scale check.</strong> In the training-family z space, type_z median r is 0.2517 (CC200), 0.2379 (CC400), 0.3908 (HCP2016) and 0.3698 (Gordon2014), essentially the raw baseline or slightly worse (raw: 0.2527, 0.2373, 0.3906, 0.3787). Mixing IQ scales is not the main ceiling in this fixed model.</li>
            <li><strong>Within-type models are mostly below the mixed cohort.</strong> ABIDE I CC200 full raw 0.2527 vs WASI 0.1580 and WISC 0.0730; ABIDE II HCP2016 full raw 0.3906 vs WASI 0.2988, WISC 0.3346 and WISC-IV 0.3565. Only ABIDE II Gordon WISC-IV is above its full-cohort raw value (0.4055 vs 0.3787) but it is one leave-one-site-out design on 4 sites, does not replicate on HCP2016, and has 0/5 splits at r &gt;= 0.50.</li>
            <li><strong>Owner targets remain unmet.</strong> New target r &gt;= 0.50 and the published record 0.46 were not beaten. Best Experiment 4 full-cohort median r is 0.3906 (ABIDE II HCP2016 raw); best feasible type-split median r is 0.4055 (Gordon2014 WISC-IV, 4 sites*). Best Experiment 4 high/low is 57.32% by the formula (HCP2016 raw) and 63.16% empirically (HCP2016 site_z); the 65% checkpoint and 90% goal are not met. The lab's overall best formula high/low remains Experiment 3 motion scrubbing at 57.42% (63.51% empirical).</li>
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            <li><strong>5 splits, not 20.</strong> Experiment 4 uses the first 5 Experiment 2 site-grouped designs; raw reproduces Experiment 3's first-5 reference. Experiment 2's 20-split medians (0.2462 CC200, 0.2368 CC400, 0.3902 HCP2016) remain the pre-registered results.</li>
            <li><strong>Test-type source.</strong> ABIDE I comes from PCP phenotype <code>FIQ_TEST_TYPE</code> keyed by <code>FILE_ID</code>. ABIDE II comes from a public ABIDE II phenotype table (not NITRC, which is behind a bot challenge); baseline rows matched all 866 cohort FIQ values exactly, and duplicate run rows had identical FIQ/test type. We did not independently re-verify every row against NITRC.</li>
            <li><strong>Thresholds fixed in advance.</strong> type_z falls back to global training stats when a family has fewer than 10 training subjects or invalid SD; site_z falls back when a training site has fewer than 5 subjects or invalid SD. Held-out sites always map back with global training stats.</li>
            <li><strong>Repeated seeds are not independent for small groups.</strong> With 6 or fewer sites, every site is its own fold; repeated seeds only reorder fold labels and give identical out-of-fold predictions.</li>
            <li><strong>Small groups are unstable.</strong> WAIS and OTHER have few sites and tiny/singleton held-out sites; the fixed model extrapolates covariates outside the training range (ABIDE II OTHER MAE 59.84, R² -31.76). We report these rows but do not use them to claim IQ is unpredictable within a test type. We did not clip covariates or change the model after seeing this.</li>
            <li><strong>No test labels in scaling.</strong> type_z and site_z use outer-training mean/SD only; mapped-back test predictions use training statistics only. All numbers are out-of-site and out-of-fold.</li>
            <li>Raw JSON: <a href="exp4_results.json">exp4_results.json</a> · <code>exp4_model.py</code> · <code>exp4_type_splits.py</code> · <code>exp4_combine.py</code>.</li>
          </ul>
        </div>
      </div>

'''
    anchor_find = "      <h2>Real numbers — Experiment 3</h2>"
    if anchor_find not in page:
        raise SystemExit("findings anchor not found; site changed?")
    page = page.replace(anchor_find, exp4_findings + anchor_find, 1)

    old_q4 = '<li><strong>Experiment 4 — Target harmonisation (next).</strong> Split the cohort by FIQ test type (WASI vs WISC vs others, as connectome-iq did) and test whether mixing IQ scales adds noise. Also test predicting a training-site-standardised IQ (using training-site statistics only). Why next: Experiment 3 shows denoising variants and a second atlas do not move the ceiling; the next lever is the target and site-mixed IQ scale.</li>'
    new_q4 = '<li><strong>Experiment 4 — Target harmonisation (complete).</strong> Split ABIDE I and ABIDE II by FIQ test type and tested training-only type_z and site_z targets. Neither target beat raw FIQ (type_z 0.1547 to 0.3706 r; site_z 0.2282 to 0.3857; raw 0.2373 to 0.3906). Test-type splits were mostly below the mixed cohort and confounded with site. New owner target r &gt;= 0.50, 65% checkpoint and 90% goal not met.</li>'
    if old_q4 not in page:
        raise SystemExit("queue item 4 anchor not found; site changed?")
    page = page.replace(old_q4, new_q4, 1)
    old_q5 = '<li><strong>Experiment 5 — Domain-general harmonisation.</strong> Try stronger unsupervised site-invariance methods'
    new_q5 = '<li><strong>Experiment 5 — Domain-general harmonisation (next).</strong> Try stronger unsupervised site-invariance methods'
    if old_q5 not in page:
        raise SystemExit("queue item 5 anchor not found; site changed?")
    page = page.replace(old_q5, new_q5, 1)

    old_link = '<code>experiments/results/exp3_results.json</code>.</p>'
    new_link = '<code>experiments/results/exp3_results.json</code>, <code>experiments/results/exp4_results.json</code>.</p>'
    if old_link not in page:
        raise SystemExit("footer link anchor not found; site changed?")
    page = page.replace(old_link, new_link, 1)

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied {len(copied)} exp4 JSON files: {', '.join(copied)}")


if __name__ == "__main__":
    main()
