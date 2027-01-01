"""Build the flat Skunkworks Lab site from Experiments 1, 2 and 3 result JSON."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "public"
RES = ROOT / "experiments" / "results"
RES1 = RES / "exp1_results.json"
RES2 = {
    "cc200": RES / "exp2_cc200.json",
    "cc400": RES / "exp2_cc400.json",
    "abide2": RES / "exp2_abide2.json",
}
RES3 = RES / "exp3_results.json"
EX3_FILES = [
    "exp3_results.json",
    "exp3_cc200_partial_corr.json",
    "exp3_cc200_cov_shrinkage.json",
    "exp3_cc200_motion_scrub.json",
    "exp3_cc400_partial_corr.json",
    "exp3_cc400_cov_shrinkage.json",
    "exp3_cc400_motion_scrub.json",
    "exp3_abide2_hcp_partial_corr.json",
    "exp3_abide2_hcp_cov_shrinkage.json",
    "exp3_abide2_hcp_motion_scrub.json",
    "exp3_abide2_gordon_raw_fisher.json",
    "exp3_abide2_gordon_partial_corr.json",
    "exp3_abide2_gordon_cov_shrinkage.json",
    "exp3_abide2_gordon_motion_scrub.json",
    "reliability_cc200_split_half.json",
    "reliability_cc400_split_half.json",
    "reliability_abide2_split_half.json",
    "reliability_abide2_test_retest.json",
]

LABELS1 = [
    ("baseline_ridge_reproduced", "Baseline ridge (reproduced)", "exact connectome-iq splits and alphas"),
    ("ridge_confound_xy", "Confound residualisation (edges and FIQ) + covariate add-back + ridge", "best single model; exploratory"),
    ("ridge_subject_z", "Subject-level edge z-scoring + ridge", "harmonisation without site labels"),
    ("stack", "Stacking (NNLS on inner-OOF predictions)", "honest, but below best single"),
    ("ridge_subject_center", "Subject-level edge centering + ridge", "removes a global offset"),
    ("ridge_site_subspace_k1", "Site-subspace removal, k=1 + ridge", "small gain"),
    ("ridge_edges_tuned", "Ridge on edges, tuned", "about baseline"),
    ("ridge_covariates", "Covariates only (age, sex, motion, diagnosis)", "no brain scan at all"),
    ("ridge_site_subspace_k3", "Site-subspace removal, k=3 + ridge", "no gain"),
    ("ridge_site_subspace_k5", "Site-subspace removal, k=5 + ridge", "no gain"),
    ("topk_ridge", "Top-k edges selected in train + ridge", "feature selection hurts"),
    ("pls_edges", "PLS on edges", "worse"),
    ("svr_pca100", "SVR on 100 principal components", "worse"),
    ("ridge_confound_removed", "Confound removal from X only (FIQ kept raw)", "removes useful age signal"),
    ("ridge_graph", "Ridge on graph summary features", "too coarse"),
]

DATASET_NAMES = {
    "cc200": "ABIDE I · CC200",
    "cc400": "ABIDE I · CC400",
    "abide2": "ABIDE II · HCP2016",
}

DS3_ORDER = ["cc200", "cc400", "abide2_hcp", "abide2_gordon"]
VN = {
    "raw_fisher": ("Raw Fisher-z", "Pearson correlation on all frames; Experiment 2 reference"),
    "cov_shrinkage": ("Covariance shrinkage", "Ledoit-Wolf shrunk covariance to correlation, then Fisher-z"),
    "partial_corr": ("Partial correlation", "Inverse of shrunk covariance (ridge 1e-6), then Fisher-z"),
    "motion_scrub": ("Motion scrubbing", "Drop frames with FD > 0.5 mm; keep at least 50 frames"),
}
V_ORDER = ["raw_fisher", "cov_shrinkage", "partial_corr", "motion_scrub"]


def main() -> None:
    d1 = json.loads(RES1.read_text())
    m1 = d1["models"]
    base = m1["baseline_ridge_reproduced"]
    best1 = m1["ridge_confound_xy"]
    d2 = {k: json.loads(p.read_text()) for k, p in RES2.items()}
    s2 = {k: v["summary"] for k, v in d2.items()}
    d3 = json.loads(RES3.read_text())
    e3 = d3["datasets"]
    sh = d3["split_half"]
    tr = d3["test_retest"]
    n3 = d3["meta"]["n_splits"]

    # ---------- Experiment 1 table (kept for the record) ----------
    rows1 = []
    for key, label, note in LABELS1:
        v = m1[key]
        cls = "good" if key in ("ridge_confound_xy", "ridge_subject_z") else ""
        tag = f'<span class="tag {cls}">{"best" if key == "ridge_confound_xy" else "baseline" if key == "baseline_ridge_reproduced" else "tested"}</span>'
        rows1.append(
            "<tr>"
            f"<td>{tag}{html.escape(label)}<div class=\"note\">{html.escape(note)}</div></td>"
            f"<td class=\"num\"><strong>{v['r']:.4f}</strong></td>"
            f"<td class=\"num\">{v['ci_subject'][0]:.4f} to {v['ci_subject'][1]:.4f}</td>"
            f"<td class=\"num\">{v['ci_site_cluster'][0]:.4f} to {v['ci_site_cluster'][1]:.4f}</td>"
            f"<td class=\"num\">{v['r2']:.4f}</td>"
            f"<td class=\"num\">{v['mae']:.2f}</td>"
            "</tr>"
        )
    fold_names = {
        "0": "NYU", "1": "CMU, SDSU, UM_1",
        "2": "OLIN, SBL, STANFORD, UCLA_1",
        "3": "LEUVEN_1, TRINITY, USM",
        "4": "KKI, PITT, UCLA_2, UM_2",
        "5": "CALTECH, MAX_MUN, OHSU, YALE",
    }
    fold_rows1 = []
    for i in range(6):
        k = str(i)
        fold_rows1.append(
            f"<tr><td>{i}</td><td>{fold_names[k]}</td>"
            f"<td class=\"num\">{base['fold_r'][k]:.3f}</td>"
            f"<td class=\"num\">{best1['fold_r'][k]:.3f}</td></tr>"
        )

    # ---------- Experiment 2 tables ----------
    rows2 = []
    for key in ("cc200", "cc400", "abide2"):
        s = s2[key]
        r = s["r"]
        rows2.append(
            "<tr>"
            f"<td><strong>{DATASET_NAMES[key]}</strong>"
            f"<div class=\"note\">{s['n']} people · {s['n_sites']} sites · {s['n_edges']:,} edges</div></td>"
            f"<td class=\"num\"><strong>{r['median']:.4f}</strong></td>"
            f"<td class=\"num\">{r['q25']:.4f} to {r['q75']:.4f}</td>"
            f"<td class=\"num\">{r['min']:.4f} to {r['max']:.4f}</td>"
            f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
            f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
            f"<td class=\"num\">{s['hi_lo_formula']['median']:.1f}%</td>"
            f"<td class=\"num\">{s['hi_lo_empirical']['median']:.1f}%</td>"
            f"<td class=\"num\">{s['within_10']['median']:.1f}%</td>"
            f"<td class=\"num\">{s['n_splits_r_gt_020']}/{s['n_reps']}</td>"
            "</tr>"
        )
    split_rows = []
    for i in range(min(len(d2[k]["replicates"]) for k in d2)):
        cells = "".join(
            f"<td class=\"num\">{d2[k]['replicates'][i]['r']:.4f}</td>"
            for k in ("cc200", "cc400", "abide2")
        )
        split_rows.append(f"<tr><td>{i+1}</td>{cells}</tr>")

    cc200, cc400, ab2 = s2["cc200"], s2["cc400"], s2["abide2"]
    cc200_r = cc200["r"]["median"]
    cc400_r = cc400["r"]["median"]
    ab2_r = ab2["r"]["median"]
    cc200_hi = cc200["hi_lo_formula"]["median"]
    cc400_hi = cc400["hi_lo_formula"]["median"]
    ab2_hi = ab2["hi_lo_formula"]["median"]
    bar_ok = (cc200_r > 0.20) and (cc400_r > 0.20)
    ab2_ok = ab2_r > 0.20

    # ---------- Experiment 3 tables and summaries ----------
    rows3 = []
    best_by_ds = {}
    for ds in DS3_ORDER:
        meta = e3[ds]
        res = meta["results"]
        best_v = max(res, key=lambda v: res[v]["r"]["median"])
        best_by_ds[ds] = best_v
        for v in V_ORDER:
            if v not in res:
                continue
            s = res[v]
            r = s["r"]
            label, note = VN[v]
            if v == "raw_fisher":
                tag = '<span class="tag">raw reference</span>'
            elif v == best_v:
                tag = '<span class="tag good">best</span>'
            else:
                tag = ""
            rows3.append(
                "<tr>"
                f"<td><strong>{html.escape(meta['label'])}</strong>"
                f"<div class=\"note\">{meta['n']} people · {meta['sites']} sites · {meta['edges']:,} edges</div></td>"
                f"<td>{tag}{html.escape(label)}<div class=\"note\">{html.escape(note)}</div></td>"
                f"<td class=\"num\"><strong>{r['median']:.4f}</strong></td>"
                f"<td class=\"num\">{r['q25']:.4f} to {r['q75']:.4f}</td>"
                f"<td class=\"num\">{r['min']:.4f} to {r['max']:.4f}</td>"
                f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
                f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
                f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
                f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
                f"<td class=\"num\">{s['n_splits_r_gt_020']}/{s['n_reps']}</td>"
                "</tr>"
            )

    rel_rows = []
    for ds in DS3_ORDER:
        cells = "".join(
            f"<td class=\"num\">{sh[ds][v]['median']:.4f}</td>" for v in V_ORDER
        )
        rel_rows.append(
            f"<tr><td><strong>{html.escape(e3[ds]['label'])}</strong></td>{cells}</tr>"
        )
    tr_rows = []
    for key, lab in (("abide2_hcp", "ABIDE II · HCP2016"), ("abide2_gordon", "ABIDE II · Gordon2014")):
        cells = "".join(
            f"<td class=\"num\">{tr[key][v]['median']:.4f}</td>" for v in V_ORDER
        )
        tr_rows.append(f"<tr><td><strong>{lab}</strong></td>{cells}</tr>")

    all_metrics = [
        (ds, v, e3[ds]["results"][v])
        for ds in DS3_ORDER
        for v in e3[ds]["results"]
    ]
    best_r_entry = max(all_metrics, key=lambda t: t[2]["r"]["median"])
    best_hi_entry = max(all_metrics, key=lambda t: t[2]["hi_lo_formula"]["median"])
    best_emp_entry = max(all_metrics, key=lambda t: t[2]["hi_lo_empirical"]["median"])
    best_r_ds, best_r_v, best_r_s = best_r_entry
    best_hi_ds, best_hi_v, best_hi_s = best_hi_entry
    best_emp_ds, best_emp_v, best_emp_s = best_emp_entry

    hcp_raw = e3["abide2_hcp"]["results"]["raw_fisher"]
    gordon_raw = e3["abide2_gordon"]["results"]["raw_fisher"]
    hcp_r = hcp_raw["r"]["median"]
    gordon_r = gordon_raw["r"]["median"]
    gordon_holds = gordon_r > 0.20

    # Per-dataset best sentences.
    best_parts = []
    for ds in DS3_ORDER:
        bv = best_by_ds[ds]
        bs = e3[ds]["results"][bv]
        best_parts.append(
            f"{e3[ds]['label']}: {VN[bv][0]} (r = {bs['r']['median']:.4f}, "
            f"high/low {bs['hi_lo_formula']['median']:.1f}% formula, "
            f"{bs['hi_lo_empirical']['median']:.1f}% empirical)"
        )
    best_sentence = "; ".join(best_parts) + "."

    raw_r = {ds: e3[ds]["results"]["raw_fisher"]["r"]["median"] for ds in DS3_ORDER}
    gains = [
        (ds, v, e3[ds]["results"][v]["r"]["median"] - raw_r[ds])
        for ds in DS3_ORDER
        for v in e3[ds]["results"]
        if v != "raw_fisher"
    ]
    max_gain_ds, max_gain_v, max_gain = max(gains, key=lambda t: t[2])
    ss_gains = [g for _, v, g in gains if v in ("cov_shrinkage", "motion_scrub")]
    ss_min, ss_max = min(ss_gains), max(ss_gains)
    partial_gains = [g for _, v, g in gains if v == "partial_corr"]
    partial_loss = -min(partial_gains)
    gordon_res = e3["abide2_gordon"]["results"]
    gordon_best_v = max(gordon_res, key=lambda v: gordon_res[v]["r"]["median"])
    gordon_best_s = gordon_res[gordon_best_v]

    sh_raw = [sh[ds]["raw_fisher"]["median"] for ds in DS3_ORDER]
    sh_partial = [sh[ds]["partial_corr"]["median"] for ds in DS3_ORDER]
    sh_shrink = [sh[ds]["cov_shrinkage"]["median"] for ds in DS3_ORDER]
    sh_scrub = [sh[ds]["motion_scrub"]["median"] for ds in DS3_ORDER]
    sh_raw_range = f"{min(sh_raw):.4f} to {max(sh_raw):.4f}"
    sh_partial_range = f"{min(sh_partial):.4f} to {max(sh_partial):.4f}"
    tr_hcp_raw = tr["abide2_hcp"]["raw_fisher"]["median"]
    tr_hcp_partial = tr["abide2_hcp"]["partial_corr"]["median"]
    tr_g_raw = tr["abide2_gordon"]["raw_fisher"]["median"]
    tr_g_partial = tr["abide2_gordon"]["partial_corr"]["median"]

    denoise_line = (
        f"The largest median-r gain from any non-raw variant is {max_gain:+.4f} "
        f"({VN[max_gain_v][0]} on {e3[max_gain_ds]['label']}). Covariance shrinkage and motion "
        f"scrubbing stay within {ss_min:+.4f} to {ss_max:+.4f} r of raw Fisher-z across all datasets; "
        f"partial correlation loses up to {partial_loss:.4f} r. The gain is small relative to the "
        f"gap to r ≈ 0.45, so changing the edge estimator did not move the prediction ceiling in this fixed model."
    )

    checkpoint_line = (
        f"The best median high/low accuracy in Experiment 3 is {best_hi_s['hi_lo_formula']['median']:.1f}% "
        f"by the formula ({e3[best_hi_ds]['label']} · {VN[best_hi_v][0]}) and "
        f"{best_emp_s['hi_lo_empirical']['median']:.1f}% empirically "
        f"({e3[best_emp_ds]['label']} · {VN[best_emp_v][0]}). "
        f"The 65% checkpoint needs r ≈ 0.45; the best median r is {best_r_s['r']['median']:.4f}. "
        f"Not met on the median. The 90% goal needs r ≈ 0.95; not met."
    )
    hero_r = best_r_s["r"]["median"]
    hero_label = f"{e3[best_r_ds]['label']} · {VN[best_r_v][0]}"
    hero_hi = best_hi_s["hi_lo_formula"]["median"]

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Skunkworks Lab</title>
<meta name="description" content="Skunkworks Lab: honest experiments on predicting traits from brain scans.">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="style.css">
</head>
<body>

<header class="top">
  <div class="wrap topbar">
    <div class="brand">Skunkworks Lab</div>
    <nav>
      <a href="#mission">Mission</a>
      <a href="#experiments">Experiments</a>
      <a href="#findings">Findings</a>
      <a href="#queue">Queue</a>
    </nav>
  </div>
</header>

<main>
  <section class="hero" id="mission">
    <div class="wrap">
      <p class="kicker">Skunkworks Lab · lab log · 2026-12-31</p>
      <h1>Skunkworks Lab</h1>
      <p class="lede">An autonomous research lab. We run experiments day and night, write down the real numbers, and keep the next question in the queue. Honest tests, including the ones that fail.</p>
      <div class="mission">
        <p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. Owner checkpoint: 65% high/low accuracy. Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, and scored on people the model has never seen.</p>
      </div>
      <div class="stats">
        <div class="stat"><div class="num">{hero_r:.4f}</div><div class="lab">Exp 3 best median out-of-site r · {html.escape(hero_label)}, {n3} splits</div></div>
        <div class="stat"><div class="num">{gordon_r:.4f}</div><div class="lab">Exp 3 median r · ABIDE II Gordon2014 raw Fisher-z (second atlas)</div></div>
        <div class="stat"><div class="num">{hcp_r:.4f}</div><div class="lab">Exp 3 median r · ABIDE II HCP2016 raw Fisher-z, {n3} splits</div></div>
        <div class="stat"><div class="num">{hero_hi:.1f}%</div><div class="lab">best median high/low accuracy (formula) · target 65%</div></div>
      </div>
    </div>
  </section>

  <section id="experiments">
    <div class="wrap">
      <h2>Experiment log</h2>

      <h3>Experiment 3 — Denoising ceiling and reliability</h3>
      <p class="note">2026-12-31 · Complete · Fixed Experiment 2 model, {n3} random site-grouped 6-fold splits per dataset (first {n3} Experiment 2 designs)</p>
      <p><strong>Question.</strong> Which denoising step moves the fixed Experiment 2 model's out-of-site IQ prediction: raw Fisher-z edges, partial correlation, covariance shrinkage or motion scrubbing? How reliable are the edges (split-half and test-retest), and does ABIDE II's higher r hold on a second atlas (Gordon2014)?</p>

      <div class="cols">
        <div class="box">
          <h3>Fixed model and variants</h3>
          <ul class="plain">
            <li><strong>Fixed model:</strong> the pre-registered Experiment 2 winner, unchanged. Subject edge z-scoring → inner-training confound residualisation of edges and FIQ → ridge (alpha tuned by inner 4-fold site-grouped CV on training data only) → covariate add-back. Every split is grouped by site; no test-site labels or test-fold tuning.</li>
            <li><strong>raw_fisher:</strong> Fisher-z Pearson edges on all frames. Reference from Experiment 2, recomputed on the same first {n3} split designs.</li>
            <li><strong>cov_shrinkage:</strong> standardise ROIs, Ledoit-Wolf shrunk covariance, correlation matrix, Fisher-z.</li>
            <li><strong>partial_corr:</strong> inverse of the Ledoit-Wolf shrunk covariance with ridge 1e-6 × trace(C)/p, normalised off-diagonals, Fisher-z.</li>
            <li><strong>motion_scrub:</strong> keep frames with FD ≤ 0.5 mm; if fewer than 50 remain, keep the 50 lowest-FD frames in time order; compute Pearson Fisher-z edges on retained frames. ABIDE I uses CPAC FD.1D; ABIDE II uses the DCAN motion mask at 0.5 mm.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Reliability and second atlas</h3>
          <ul class="plain">
            <li><strong>Split-half reliability:</strong> Pearson r between edge vectors from the first and second halves of each person's usable frames; median across people. Same variants and people as the model tables.</li>
            <li><strong>Test-retest reliability:</strong> Pearson r between edge vectors from baseline and follow-up sessions for the {tr['n_pairs']} ABIDE II DCAN pairs with both sessions, both atlases. Only 1 of the {tr['n_pairs']} pairs is in the 866-person model cohort; the other 17 are additional UPSMLong subjects outside it. ABIDE I has no repeated scans in this 962-person cohort.</li>
            <li><strong>Second atlas:</strong> all four variants on ABIDE II with Gordon2014 (352 ROIs, 61,776 edges) vs HCP2016 (379 ROIs, 71,631 edges), same 16 sites, same fixed model. Reliability was measured for all four variants on both atlases.</li>
            <li><strong>Why this matters:</strong> the 65% checkpoint needs r ≈ 0.45. Experiment 2 reached r = 0.39 on HCP2016 and r ≈ 0.24 on ABIDE I. If denoising does not move r, the limit is not edge estimation noise.</li>
          </ul>
        </div>
      </div>

      <h3 style="margin-top:26px">Experiment 2 — Pre-registered replication and ABIDE II</h3>
      <p class="note">2026-12-31 · Complete · One pre-registered model, 20 random site-grouped 6-fold splits per dataset</p>
      <p><strong>Question.</strong> Does the Experiment 1 winner replicate as <em>one pre-registered model</em> on 20 random site-grouped splits of ABIDE I CC200 and CC400, and does it hold on the open ABIDE II cohort? Owner checkpoint: 65% high/low accuracy. Goal: 90%.</p>

      <div class="cols">
        <div class="box">
          <h3>Pre-registered model (one model)</h3>
          <ul class="plain">
            <li>Subject-level edge z-scoring: subtract each person's mean edge and divide by its SD.</li>
            <li>Inside each outer-training split: residualise both the z-scored edges and FIQ on age, sex, mean FD and autism diagnosis, with an intercept.</li>
            <li>Standardise residualised edges on training subjects only, fit ridge on the residualised FIQ, then add the linear covariate part back.</li>
            <li>Ridge alpha chosen by inner 4-fold site-grouped CV inside each outer training set (MSE), grid 0.01 to 100,000.</li>
            <li>Outer CV: 20 random site-grouped 6-fold partitions of the 19 sites (same designs for CC200 and CC400); ABIDE II uses the same recipe with its own 16 sites.</li>
            <li>No test-site labels, no test-fold tuning and no variant search. Test sites never enter any fit.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Success bar and owner targets</h3>
          <ul class="plain">
            <li><strong>Success bar:</strong> median out-of-site r &gt; 0.20 on both ABIDE I parcellations. Result: CC200 {cc200_r:.4f}, CC400 {cc400_r:.4f} → <strong>{'PASS' if bar_ok else 'FAIL'}</strong>.</li>
            <li><strong>65% checkpoint:</strong> high/low accuracy = 50% + arcsin(r)/π. It needs r ≈ 0.45. Our CC200 median is {cc200_r:.4f} → {cc200_hi:.1f}% ({'meets' if cc200_hi >= 65 else 'below'} 65%); CC400 is {cc400_r:.4f} → {cc400_hi:.1f}%; ABIDE II is {ab2_r:.4f} → {ab2_hi:.1f}%.</li>
            <li><strong>90% goal:</strong> needs r ≈ 0.95. Current r is far below that; the goal is not met.</li>
            <li>All 20 split r values are listed below so one lucky split cannot hide the spread.</li>
          </ul>
        </div>
      </div>
    </div>
  </section>

  <section id="findings">
    <div class="wrap">
      <h2>Real numbers — Experiment 3</h2>
      <p class="note">Median across the same {n3} random site-grouped 6-fold split designs (first {n3} Experiment 2 designs). r = out-of-site Pearson correlation; high/low formula = 50% + arcsin(r)/π; empirical high/low uses each outer-training fold's median FIQ. Raw Fisher-z rows are the Experiment 2 reference restricted to the same {n3} designs. All four variants were tested on both ABIDE II atlases, and reliability covers all variants on both atlases.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Dataset</th><th>Variant</th><th class="num">median r</th><th class="num">IQR r</th><th class="num">range r</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th class="num">R²</th><th class="num">MAE</th><th class="num">splits r &gt; 0.20</th></tr></thead>
          <tbody>{''.join(rows3)}</tbody>
        </table>
      </div>

      <h3 style="margin-top:26px">Reliability — split-half and test-retest</h3>
      <p class="note">Median Pearson r of edge vectors across people. Split-half uses first vs second half of usable frames; test-retest uses baseline vs follow-up sessions for {tr['n_pairs']} ABIDE II DCAN pairs. Only 1 of the 18 test-retest pairs is in the 866-person model cohort; 17 are additional UPSMLong subjects outside it. Higher is better.</p>
      <div class="cols">
        <div class="box">
          <h3>Split-half reliability (median r)</h3>
          <div class="tablewrap">
            <table>
              <thead><tr><th>Dataset</th><th class="num">Raw Fisher-z</th><th class="num">Covariance shrinkage</th><th class="num">Partial correlation</th><th class="num">Motion scrubbing</th></tr></thead>
              <tbody>{''.join(rel_rows)}</tbody>
            </table>
          </div>
        </div>
        <div class="box">
          <h3>Test-retest reliability (median r, {tr['n_pairs']} pairs)</h3>
          <div class="tablewrap">
            <table>
              <thead><tr><th>Atlas</th><th class="num">Raw Fisher-z</th><th class="num">Covariance shrinkage</th><th class="num">Partial correlation</th><th class="num">Motion scrubbing</th></tr></thead>
              <tbody>{''.join(tr_rows)}</tbody>
            </table>
          </div>
          <p class="note" style="margin-top:10px">ABIDE I has no repeated scans in the 962-person cohort. Test-retest uses 18 ABIDE II pairs with complete baseline and follow-up sessions; only 1 of the 18 is in the 866-person model cohort, and the other 17 are additional UPSMLong subjects outside it.</p>
        </div>
      </div>

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">
            <li><strong>Denoising ceiling.</strong> {denoise_line}</li>
            <li><strong>Best variant per dataset (fixed model).</strong> {html.escape(best_sentence)}</li>
            <li><strong>Reliability was modest, and partial correlation was lowest.</strong> Split-half median r ranged {sh_raw_range} for raw Fisher-z, {min(sh_shrink):.4f} to {max(sh_shrink):.4f} for covariance shrinkage, {min(sh_scrub):.4f} to {max(sh_scrub):.4f} for motion scrubbing, and only {sh_partial_range} for partial correlation. Test-retest on 18 ABIDE II pairs was lower still: HCP2016 raw {tr_hcp_raw:.4f}, partial {tr_hcp_partial:.4f}; Gordon2014 raw {tr_g_raw:.4f}, partial {tr_g_partial:.4f}. A noisier edge estimate did not buy better IQ prediction.</li>
            <li><strong>ABIDE II second atlas:</strong> raw Fisher-z median r is {gordon_r:.4f} on Gordon2014 (range {gordon_raw['r']['min']:.4f} to {gordon_raw['r']['max']:.4f}; {gordon_raw['n_splits_r_gt_020']}/{gordon_raw['n_reps']} splits above 0.20; high/low {gordon_raw['hi_lo_formula']['median']:.2f}% formula, {gordon_raw['hi_lo_empirical']['median']:.2f}% empirical) vs {hcp_r:.4f} on HCP2016. All four variants were tested: the best Gordon2014 row is {VN[gordon_best_v][0]} at {gordon_best_s['r']['median']:.4f} (high/low {gordon_best_s['hi_lo_formula']['median']:.2f}% formula, {gordon_best_s['hi_lo_empirical']['median']:.2f}% empirical); partial correlation is {gordon_res['partial_corr']['r']['median']:.4f}. The ABIDE II result {'holds above the 0.20 bar' if gordon_holds else 'does not hold above the 0.20 bar'} on a second atlas, with a raw gap of {gordon_r - hcp_r:+.4f} r.</li>
            <li><strong>Owner targets.</strong> {html.escape(checkpoint_line)}</li>
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            <li>Experiment 3 uses the first {n3} random site-grouped split designs from Experiment 2, and the raw Fisher-z reference is recomputed on those same {n3} designs. The medians are not directly the 20-split Experiment 2 medians.</li>
            <li>The fixed model is unchanged, including subject z-scoring, confound residualisation of edges and FIQ, inner-tuning of ridge alpha and covariate add-back. No test sites enter any fit.</li>
            <li>Partial correlation uses a regularised inverse (ridge 1e-6 × trace(C)/p) and covariance shrinkage uses Ledoit-Wolf. Different shrinkage or threshold settings could change the numbers; we did not tune them on test folds.</li>
            <li>Motion scrubbing thresholds at FD 0.5 mm. ABIDE I uses CPAC <code>FD.1D</code>; 7 of 962 people had fewer than 50 retained frames and used the 50-lowest-FD fallback. ABIDE II uses the DCAN motion mask at 0.5 mm; scrubbing reduces frames and can lower reliability.</li>
            <li>Split-half reliability is computed on first vs second halves of usable frames and does not equal day-to-day reliability. Test-retest has only {tr['n_pairs']} ABIDE II pairs (one ONRC, 17 UPSMLong), and only 1 of the 18 pairs is in the 866-person model cohort; the other 17 are additional UPSMLong subjects outside it. ABIDE I has no repeated scans in this cohort, so ABIDE I test-retest is not claimed.</li>
            <li>Gordon2014 is a DCAN second atlas on the same 16 ABIDE II sites, not an independent cohort. All four variants were tested there, and reliability was measured for all four on both atlases. Atlas, preprocessing and cohort differences remain confounded in the ABIDE II vs ABIDE I gap.</li>
            <li>All numbers are out-of-site and out-of-fold. The 65% checkpoint and 90% goal are not met.</li>
          </ul>
        </div>
      </div>

      <details style="margin-top:18px">
        <summary><strong>All Experiment 2 split r values</strong> (20 random site-grouped 6-fold designs)</summary>
        <div class="tablewrap">
          <table>
            <thead><tr><th>Split</th><th class="num">CC200 r</th><th class="num">CC400 r</th><th class="num">ABIDE II r</th></tr></thead>
            <tbody>{''.join(split_rows)}</tbody>
          </table>
        </div>
      </details>

      <h2 style="margin-top:40px">Real numbers — Experiment 2</h2>
      <p class="note">Median across 20 random site-grouped 6-fold split designs. r = out-of-site Pearson correlation; high/low formula = 50% + arcsin(r)/π; empirical high/low uses each training fold's median FIQ; ±10 uses absolute error ≤ 10 IQ points. Higher is better.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Dataset</th><th class="num">median r</th><th class="num">IQR r</th><th class="num">range r</th><th class="num">R²</th><th class="num">MAE</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th class="num">within ±10</th><th class="num">splits r &gt; 0.20</th></tr></thead>
          <tbody>{''.join(rows2)}</tbody>
        </table>
      </div>

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">
            <li><strong>Replication passed its own bar.</strong> The pre-registered model median out-of-site r is {cc200_r:.4f} on CC200 (range {cc200['r']['min']:.4f} to {cc200['r']['max']:.4f}; {cc200['n_splits_r_gt_020']}/20 splits above 0.20) and {cc400_r:.4f} on CC400 (range {cc400['r']['min']:.4f} to {cc400['r']['max']:.4f}; {cc400['n_splits_r_gt_020']}/20 above 0.20). The result is not tied to one lucky split.</li>
            <li><strong>But the 65% checkpoint is not met on the median.</strong> The best median high/low accuracy from the brief's formula is {max(cc200_hi, cc400_hi, ab2_hi):.1f}% (ABIDE II), below 65%. Empirical thresholding at the training-fold median gives {ab2['hi_lo_empirical']['median']:.1f}% on ABIDE II, with a range of {ab2['hi_lo_empirical']['min']:.1f}% to {ab2['hi_lo_empirical']['max']:.1f}% across the 20 splits. Reaching 65% by the formula needs r ≈ 0.45; our medians are {cc200_r:.4f} (CC200), {cc400_r:.4f} (CC400) and {ab2_r:.4f} (ABIDE II).</li>
            <li><strong>ABIDE II external check:</strong> on {ab2['n']} new people from {ab2['n_sites']} sites, median out-of-site r = {ab2_r:.4f} (range {ab2['r']['min']:.4f} to {ab2['r']['max']:.4f}; {ab2['n_splits_r_gt_020']}/20 splits above 0.20). The model {'holds above the 0.20 bar' if ab2_ok else 'does not hold above the 0.20 bar'} on this independent cohort, though with a different atlas and pipeline.</li>
            <li><strong>Calibration and error:</strong> median R² is {cc200['r2']['median']:.4f} on CC200 and {cc400['r2']['median']:.4f} on CC400; MAE is about {cc200['mae']['median']:.2f} and {cc400['mae']['median']:.2f} IQ points. Predictions remain strongly shrunk toward the mean.</li>
            <li><strong>Within ±10 IQ points</strong> is {cc200['within_10']['median']:.1f}% on CC200, {cc400['within_10']['median']:.1f}% on CC400 and {ab2['within_10']['median']:.1f}% on ABIDE II. Treat this against the trivial mean-predictor rate, not as high/low accuracy.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            <li>The 20 split designs resample the same cohort; their spread measures split-design sensitivity, not independent-sample uncertainty. The median is the pre-registered summary.</li>
            <li>CC400 ROI files from PCP have 392 non-empty columns (76,636 edges), not 400 columns. We report what the public files contain.</li>
            <li>ABIDE II is an independent cohort, but it uses a different atlas (DCAN HCP2016, 379 ROIs, 71,631 edges) and preprocessing, and its motion covariate is a proxy (remaining-frame mean FD at the 0.5 mm threshold from DCAN motion masks). It is a recipe replication, not a direct transfer of CC200/CC400 model weights.</li>
            <li>ABIDE II FIQ, age, sex and diagnostic target come from a public copy of the ABIDE II composite phenotype table; only people with FIQ &gt; 50 and usable HCP2016 time series are included.</li>
            <li>No model reached the 90% goal. The gap to the 65% checkpoint is r ≈ 0.45 vs our r ≈ 0.23 to 0.39 (ABIDE I parcellations 0.237 to 0.246; ABIDE II 0.390).</li>
          </ul>
        </div>
      </div>

      <details style="margin-top:18px">
        <summary><strong>Experiment 1 — Predict IQ from ABIDE I CC200 connectomes</strong> (exploratory, 6 fixed folds)</summary>
        <p class="note">2026-12-31 · Complete · Exploratory result, superseded by the pre-registered Experiment 2 test above</p>
        <p><strong>Question.</strong> Can a resting-state functional connectome predict full-scale IQ better than the connectome-iq baseline r = 0.20 when test people come from sites the model has never seen?</p>
        <ul class="plain">
          <li>Public PCP ABIDE I release, CPAC pipeline, band-pass filtered, no global signal regression, CC200 atlas. 962 people, 19 sites, 19,900 edges.</li>
          <li>6 outer folds grouped by site, the same folds as connectome-iq. 15 variants were compared; the best exploratory model was confound residualisation + add-back + ridge (r = {best1['r']:.4f}), against baseline r = {base['r']:.4f}.</li>
          <li>Because 15 variants were tried, Experiment 2 tested the proposed combination once, pre-registered, on 20 random splits and CC400.</li>
        </ul>
        <div class="tablewrap">
          <table>
            <thead><tr><th>Model and test</th><th class="num">r</th><th class="num">95% CI (subject)</th><th class="num">95% CI (site cluster)</th><th class="num">R²</th><th class="num">MAE</th></tr></thead>
            <tbody>{''.join(rows1)}</tbody>
          </table>
        </div>
        <div class="tablewrap" style="margin-top:16px">
          <table>
            <thead><tr><th>Fold</th><th>Held-out sites</th><th class="num">Baseline ridge</th><th class="num">Confound residualisation + add-back</th></tr></thead>
            <tbody>{''.join(fold_rows1)}</tbody>
          </table>
        </div>
        <p class="note" style="margin-top:12px">Experiment 1 also showed: subject z-scoring r = {m1['ridge_subject_z']['r']:.4f}; stacking r = {m1['stack']['r']:.4f}; PLS, top-k selection, SVR and graph summaries all did worse; covariates only r = {m1['ridge_covariates']['r']:.4f}.</p>
      </details>
    </div>
  </section>

  <section id="queue">
    <div class="wrap">
      <h2>Queue of next experiments</h2>
      <ol class="queue">
        <li><strong>Experiment 4 — Target harmonisation (next).</strong> Split the cohort by FIQ test type (WASI vs WISC vs others, as connectome-iq did) and test whether mixing IQ scales adds noise. Also test predicting a training-site-standardised IQ (using training-site statistics only). Why next: Experiment 3 shows denoising variants and a second atlas do not move the ceiling; the next lever is the target and site-mixed IQ scale.</li>
        <li><strong>Experiment 5 — Domain-general harmonisation.</strong> Try stronger unsupervised site-invariance methods (CORAL, invariant risk penalties, adversarial site classifier) that do not need test-site labels, and compare against subject z-scoring.</li>
        <li><strong>Experiment 6 — Better graph features.</strong> Test spectral and thresholded graph summaries plus node-level features with elastic net, and check whether they add anything on top of the confound-removal model.</li>
        <li><strong>After that — External replication.</strong> Recheck the best pre-registered recipe on an independent cohort with repeated scans, since ABIDE II remains the strongest result and test-retest had only {tr['n_pairs']} pairs.</li>
      </ol>
      <p class="note" style="margin-top:18px">Full notebook and code live in the repository: <code>notebook/LAB_NOTEBOOK.md</code>, <code>experiments/exp1_iq_connectome.py</code>, <code>experiments/exp2_replication.py</code>, <code>experiments/exp3_model.py</code>, <code>experiments/exp3_features_abide1.py</code>, <code>experiments/exp3_features_abide2.py</code>, <code>experiments/results/exp3_results.json</code>.</p>
    </div>
  </section>
</main>

<footer>
  <div class="wrap">
    <p><strong>Skunkworks Lab</strong> · flat lab log · last updated 2026-12-31</p>
    <p>Data were provided [in part] by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the McDonnell Center for Systems Neuroscience at Washington University. <a href="/DATA_USE.md">Data use terms</a>.</p>
    <p>Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives). Baseline: connectome-iq project. All test numbers are out-of-fold and site-grouped.</p>
  </div>
</footer>

</body>
</html>
"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(page)
    (OUT / "exp1_results.json").write_text(RES1.read_text())
    for key, p in RES2.items():
        (OUT / f"exp2_{key}.json").write_text(p.read_text())
    for fn in EX3_FILES:
        src = RES / fn
        if not src.exists():
            raise SystemExit(f"missing asset {src}")
        (OUT / fn).write_text(src.read_text())
    print(f"wrote {OUT / 'index.html'} ({len(page)} bytes)")


if __name__ == "__main__":
    main()
