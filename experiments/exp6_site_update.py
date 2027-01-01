"""Update the flat Skunkworks Lab site with Experiment 6 results.

Reads site/public/index.html, inserts the Experiment 6 log section and the
Real numbers - Experiment 6 section above Experiments 5, updates the mission,
hero stats, queue item and footer link, and copies the exp6_* result JSON
files into site/public/. Leaves Experiments 1-5 content intact and fails
loudly if an expected anchor is missing.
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

DS_ORDER = [("cc200", "ABIDE I · CC200"), ("abide2_hcp", "ABIDE II · HCP2016")]
MODEL_ORDER = [
    "ridge_edges",
    "krr_edges",
    "enet_edges",
    "gbm_edges",
    "mlp_edges",
    "ridge_compact",
    "krr_compact",
    "enet_compact",
    "gbm_compact",
    "mlp_compact",
]
SHORT_LABEL = {
    "ridge_edges": "Ridge (full edges) — reference",
    "krr_edges": "RBF kernel ridge (full edges)",
    "enet_edges": "Elastic net (full edges)",
    "gbm_edges": "Gradient boosting (top 100 edge PCs)",
    "mlp_edges": "Small MLP (top 100 edge PCs)",
    "ridge_compact": "Ridge (compact features)",
    "krr_compact": "RBF kernel ridge (compact features)",
    "enet_compact": "Elastic net (compact features)",
    "gbm_compact": "Gradient boosting (compact features)",
    "mlp_compact": "Small MLP (compact features)",
}
SHORT_INPUT = {
    "ridge_edges": "19,900 / 71,631 edges",
    "krr_edges": "19,900 / 71,631 edges",
    "enet_edges": "19,900 / 71,631 edges",
    "gbm_edges": "100 edge PCs",
    "mlp_edges": "100 edge PCs",
    "ridge_compact": "258 / 437 compact",
    "krr_compact": "258 / 437 compact",
    "enet_compact": "258 / 437 compact",
    "gbm_compact": "258 / 437 compact",
    "mlp_compact": "258 / 437 compact",
}


def f4(x: float) -> str:
    return f"{x:.4f}"


def pct(x: float) -> str:
    return f"{x:.2f}%"


def main() -> None:
    d = json.loads((RES / "exp6_results.json").read_text())
    page = INDEX.read_text()

    copied = []
    for p in sorted(RES.glob("exp6_*.json")):
        shutil.copyfile(p, PUB / p.name)
        copied.append(p.name)

    c_hcp = d["comparison"]["abide2_hcp"]
    c_cc = d["comparison"]["cc200"]
    c_ridge = d["comparison"]["cc200"]["ridge_edges_median_r"]
    best_any_nonlin_beats = bool(
        c_hcp["any_nonlinear_beats_ridge_edges"] or c_cc["any_nonlinear_beats_ridge_edges"]
    )
    if best_any_nonlin_beats:
        mission_tail = (
            " Experiment 6 tests RBF kernel ridge, elastic net, gradient boosting, a small MLP "
            "and a compact interpretable feature set; a nonlinear model beat ridge on at least one dataset, "
            "but no model reached r &gt;= 0.50."
        )
    else:
        mission_tail = (
            " Experiment 6 tests RBF kernel ridge, elastic net, gradient boosting, a small MLP "
            "and a compact interpretable feature set; nonlinear models did not beat ridge and no model reached r &gt;= 0.50."
        )
    old_mission_tail = (
        " Owner cancelled site-harmonisation work after Experiment 4; Experiment 5 estimates the reliability "
        "ceiling and does not claim the 0.457 record is beaten.</p>"
    )
    new_mission_tail = (
        " Owner cancelled site-harmonisation work after Experiment 4; Experiment 5 estimates the reliability "
        "ceiling and does not claim the 0.457 record is beaten." + mission_tail + "</p>"
    )
    if old_mission_tail not in page:
        raise SystemExit("mission anchor not found; site changed?")
    page = page.replace(old_mission_tail, new_mission_tail, 1)

    old_stats = '''      <div class="stats">
        <div class="stat"><div class="num">0.2512</div><div class="lab">Exp 5 attainable observed r · 6-minute rest edge ICC 0.29, calibrated to HCP 0.457</div></div>
        <div class="stat"><div class="num">0.258–0.352</div><div class="lab">Exp 5 attainable r range · Experiment 3 ABIDE test-retest and split-half reliability</div></div>
        <div class="stat"><div class="num">0.503</div><div class="lab">r_true calibrated to HCP 0.457 · 60-minute reliability 0.96, IQ reliability 0.86</div></div>
        <div class="stat"><div class="num">1.00 / 1.42 / 1.90</div><div class="lab">r_true needed at 6-min ICC 0.29 for r = 0.50 / 0.71 / 0.95 · above 1 is impossible</div></div>
      </div>'''
    new_stats = f'''      <div class="stats">
        <div class="stat"><div class="num">{f4(c_hcp['best_median_r'])}</div><div class="lab">Exp 6 best median r · ABIDE II HCP2016 · {html.escape(SHORT_LABEL[c_hcp['best_model']])}</div></div>
        <div class="stat"><div class="num">{f4(c_hcp['ridge_edges_median_r'])}</div><div class="lab">Exp 6 ridge reference · ABIDE II HCP2016 · best nonlinear {f4(c_hcp['best_nonlinear_median_r'])} ({html.escape(SHORT_LABEL[c_hcp['best_nonlinear_model']])})</div></div>
        <div class="stat"><div class="num">{f4(c_cc['best_median_r'])}</div><div class="lab">Exp 6 best median r · ABIDE I CC200 · {html.escape(SHORT_LABEL[c_cc['best_model']])}</div></div>
        <div class="stat"><div class="num">{pct(c_hcp['best_hi_lo_formula'])}</div><div class="lab">Exp 6 best high/low accuracy (formula) · target r &gt;= 0.50 and 65% not met</div></div>
      </div>'''
    if old_stats not in page:
        raise SystemExit("hero stats anchor not found; site changed?")
    page = page.replace(old_stats, new_stats, 1)

    exp6_section = f'''      <h3>Experiment 6 — Nonlinear models and compact interpretable features</h3>
      <p class="note">2026-12-31 · Complete · 5 random site-grouped 6-fold splits (first 5 Experiment 2 designs) · Target: raw FIQ · No result beats ridge or reaches r &gt;= 0.50</p>
      <p><strong>Question.</strong> Do RBF kernel ridge, elastic net, gradient boosting or a small MLP beat the fixed ridge model on ABIDE II HCP2016 (ridge about 0.39) and ABIDE I CC200 (ridge about 0.25)? Does a compact interpretable feature set carry the signal: functional network block means, node strength, global efficiency, modularity and top edge principal components?</p>
      <div class="cols">
        <div class="box">
          <h3>Data, splits and honesty rules</h3>
          <ul class="plain">
            <li><strong>Datasets:</strong> ABIDE I CC200 ({d['datasets']['cc200']['n']} people, {d['datasets']['cc200']['n_sites']} sites, {d['datasets']['cc200']['n_edges']:,} edges) and ABIDE II HCP2016 ({d['datasets']['abide2_hcp']['n']} people, {d['datasets']['abide2_hcp']['n_sites']} sites, {d['datasets']['abide2_hcp']['n_edges']:,} edges). Raw FIQ target, same as Experiment 4.</li>
            <li><strong>Splits:</strong> first 5 random site-grouped 6-fold designs from Experiment 2, identical folds for every model and feature set. The ridge reference reproduces the Experiment 3/4 numbers on these folds (CC200 0.2527, HCP2016 0.3906).</li>
            <li><strong>Fixed preprocessing:</strong> subject edge z-scoring → outer-training covariate residualisation of features and FIQ (age, sex, mean FD, autism diagnosis) → training standardisation → model on residualised FIQ → linear covariate add-back.</li>
            <li><strong>Tuning and leakage:</strong> every hyperparameter is chosen by inner 4-fold site-grouped CV on MSE inside the outer-training set. Feature scaling, covariates, network assignment, PCA bases and target residualisation use outer-training subjects only. No test-site labels and no test-fold tuning.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Models and feature sets</h3>
          <ul class="plain">
            <li><strong>Full edges:</strong> ridge reference; RBF kernel ridge on all standardised residualised edges; elastic net on all edges. For gradient boosting and the small MLP, the edge input is the top 100 training-only edge PCs (direct tree/MLP fits on 71,631 edges are not tractable here).</li>
            <li><strong>Compact interpretable features</strong> (inside each outer fold): 8 data-driven functional networks from KMeans on outer-training mean raw ROI connectivity profiles → 36 network block means of subject-z edges; node strength (one per ROI, {d['datasets']['cc200']['n_rois']} / {d['datasets']['abide2_hcp']['n_rois']}); weighted global efficiency (unweighted shortest paths on the top 10% strongest edges); weighted Newman modularity of positive edges under the training partition; top 20 edge PCs. Total {d['datasets']['cc200']['n_compact_features']} / {d['datasets']['abide2_hcp']['n_compact_features']} features.</li>
            <li><strong>Model grids:</strong> ridge alpha [0.01..100000]; KRR RBF gamma = [0.25, 1, 4] × (1 / median training squared distance), alpha [0.001..100]; elastic net l1_ratio in {{0.1, 0.5, 0.9}}, 8 log-spaced alphas from alpha_max; gradient boosting 2 configs; MLP one hidden layer of 32 ReLU units, 3 L2 alphas.</li>
            <li><strong>Metrics:</strong> out-of-site Pearson r, R², MAE, high/low accuracy by formula 50% + arcsin(r)/π and empirical training-median threshold, within ±10 / ±15 IQ points. 95% CI is subject and site-cluster bootstrap (2,000 resamples) on the median-r replicate's out-of-fold predictions.</li>
          </ul>
        </div>
      </div>

'''

    anchor_log = "      <h2>Experiment log</h2>\n\n"
    if anchor_log not in page:
        raise SystemExit("experiment log anchor not found; site changed?")
    page = page.replace(anchor_log, anchor_log + exp6_section, 1)

    rows = []
    for key, ds_label in DS_ORDER:
        ds = d["datasets"][key]
        best = d["comparison"][key]["best_model"]
        for m in MODEL_ORDER:
            s = ds["models"][m]
            cell = f"<strong>{f4(s['r']['median'])}</strong>" if m == best else f4(s["r"]["median"])
            ci_s = f"{f4(s['ci_subject_95_median_rep'][0])} to {f4(s['ci_subject_95_median_rep'][1])}"
            ci_g = f"{f4(s['ci_site_cluster_95_median_rep'][0])} to {f4(s['ci_site_cluster_95_median_rep'][1])}"
            rows.append(
                "<tr>"
                f"<td><strong>{ds_label}</strong></td>"
                f"<td>{html.escape(SHORT_LABEL[m])}</td>"
                f"<td class=\"num\">{s['n_features']:,}</td>"
                f"<td class=\"num\">{cell}</td>"
                f"<td class=\"num\">{f4(s['r']['q25'])} to {f4(s['r']['q75'])}</td>"
                f"<td class=\"num\">{ci_s}</td>"
                f"<td class=\"num\">{ci_g}</td>"
                f"<td class=\"num\">{f4(s['r2']['median'])}</td>"
                f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
                f"<td class=\"num\">{pct(s['within_10']['median'])}</td>"
                f"<td class=\"num\">{pct(s['hi_lo_formula']['median'])}</td>"
                f"<td class=\"num\">{pct(s['hi_lo_empirical']['median'])}</td>"
                f"<td class=\"num\">{s['n_splits_r_ge_050']}/{s['n_reps']}</td>"
                "</tr>"
            )

    def learned_bullets():
        bullets = []
        for key, label in DS_ORDER:
            c = d["comparison"][key]
            ds = d["datasets"][key]
            best_s = ds["models"][c["best_model"]]
            bullets.append(
                f"<li><strong>{label}:</strong> best median r = {f4(c['best_median_r'])} "
                f"({html.escape(SHORT_LABEL[c['best_model']])}); ridge reference {f4(c['ridge_edges_median_r'])}; "
                f"best nonlinear {f4(c['best_nonlinear_median_r'])} ({html.escape(SHORT_LABEL[c['best_nonlinear_model']])}, "
                f"delta {c['any_nonlinear_delta_vs_ridge_edges']:+.4f} vs ridge); "
                f"best R² {f4(c['best_median_r2'])}, MAE {c['best_median_mae']:.2f}, "
                f"high/low {pct(c['best_hi_lo_formula'])} formula / {pct(c['best_hi_lo_empirical'])} empirical.</li>"
            )
        if not (c_hcp["any_nonlinear_beats_ridge_edges"] or c_cc["any_nonlinear_beats_ridge_edges"]):
            extra = ""
            if c_cc["best_model"] != "ridge_edges" and c_hcp["best_model"] == "ridge_edges":
                en_cc = d["datasets"]["cc200"]["models"]["enet_edges"]
                en_hcp = d["datasets"]["abide2_hcp"]["models"]["enet_edges"]
                extra = (
                    f" The only row above ridge on either dataset is elastic net (a linear model) on ABIDE I CC200: "
                    f"median r = {f4(en_cc['r']['median'])} vs ridge {f4(c_cc['ridge_edges_median_r'])}, but it falls to "
                    f"{f4(en_hcp['r']['median'])} vs ridge {f4(c_hcp['ridge_edges_median_r'])} on HCP2016 and the CIs overlap."
                )
            bullets.append(
                "<li><strong>Clean negative on nonlinear models.</strong> No nonlinear model (RBF kernel ridge, "
                "gradient boosting, MLP) beat the ridge reference on the median on either dataset." + extra + "</li>"
            )
        else:
            bullets.append(
                "<li><strong>A nonlinear model beat ridge on at least one dataset.</strong> See the table rows above; deltas are small and should be checked against the 5-split spread and the bootstrap CIs.</li>"
            )
        # Compact-feature takeaway.
        comp_hcp = max(MODEL_ORDER[5:], key=lambda m: d["datasets"]["abide2_hcp"]["models"][m]["r"]["median"])
        comp_cc = max(MODEL_ORDER[5:], key=lambda m: d["datasets"]["cc200"]["models"][m]["r"]["median"])
        bullets.append(
            f"<li><strong>Compact interpretable features:</strong> the {d['datasets']['cc200']['n_compact_features']} / "
            f"{d['datasets']['abide2_hcp']['n_compact_features']} features carry signal but sit below full edges. "
            f"Best compact model is {html.escape(SHORT_LABEL[comp_hcp])} on HCP2016 (median r = "
            f"{f4(d['datasets']['abide2_hcp']['models'][comp_hcp]['r']['median'])}) and {html.escape(SHORT_LABEL[comp_cc])} on CC200 "
            f"(median r = {f4(d['datasets']['cc200']['models'][comp_cc]['r']['median'])}), against ridge on full edges "
            f"{f4(c_hcp['ridge_edges_median_r'])} and {f4(c_cc['ridge_edges_median_r'])}.</li>"
        )
        best_hi = max(
            d["datasets"][k]["models"][m]["hi_lo_formula"]["median"]
            for k, _ in DS_ORDER
            for m in MODEL_ORDER
        )
        n_splits_ge = sum(
            d["datasets"][k]["models"][m]["n_splits_r_ge_050"]
            for k, _ in DS_ORDER
            for m in MODEL_ORDER
        )
        total_evals = sum(d["datasets"][k]["models"][m]["n_reps"] for k, _ in DS_ORDER for m in MODEL_ORDER)
        split_text = (
            "no split reached r &gt;= 0.50 (0 of " + str(total_evals) + " model-split evaluations)"
            if n_splits_ge == 0
            else f"{n_splits_ge} of {total_evals} model-split evaluations reached r &gt;= 0.50"
        )
        bullets.append(
            f"<li><strong>Owner targets still not met:</strong> no model reached median out-of-site r &gt;= 0.50 or beat the published record 0.46 on either dataset; {split_text}. "
            f"Best high/low accuracy by the formula is {pct(best_hi)}, below the 65% checkpoint; the 90% goal is far above. "
            f"The best single-split r in any row is {f4(max(c_hcp['max_single_split_r'], c_cc['max_single_split_r']))}. "
            f"This matches the Experiment 5 ceiling (about 0.26 to 0.35 at 6-minute ABIDE reliability).</li>"
        )
        return "".join(bullets)

    exp6_findings = f'''      <h2>Real numbers — Experiment 6</h2>
      <p class="note">Median across the first 5 random site-grouped 6-fold split designs from Experiment 2. r = out-of-site Pearson correlation between prediction and raw FIQ. 95% CI = subject and site-cluster bootstrap (2,000 resamples) on the median-r replicate's out-of-fold predictions; IQR r = q25 to q75 across the 5 splits. High/low formula = 50% + arcsin(r)/π at median r; empirical high/low uses the outer-training median FIQ. The ridge (full edges) rows reproduce the Experiment 3/4 fixed-model reference on these folds.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Dataset</th><th>Model</th><th class="num">inputs</th><th class="num">median r</th><th class="num">IQR r</th><th class="num">95% CI (subject)</th><th class="num">95% CI (site cluster)</th><th class="num">R²</th><th class="num">MAE</th><th class="num">within ±10</th><th class="num">high/low (formula)</th><th class="num">high/low (empirical)</th><th class="num">splits r &gt;= 0.50</th></tr></thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">{learned_bullets()}</ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            <li><strong>5 splits, not 20.</strong> Experiment 6 uses the first 5 Experiment 2 site-grouped designs, so medians are noisier than the 20-split Experiment 2 results. The ridge reference reproduces Experiment 3/4 on the same folds (CC200 0.2527, HCP2016 0.3906).</li>
            <li><strong>Edge input for trees and the MLP.</strong> Gradient boosting and the MLP on the edge side use the top 100 training-only edge PCs, not all 19,900 / 71,631 edges; RBF kernel ridge and elastic net use all edges. The full-edge and PCA-edge labels in the table say which input was used.</li>
            <li><strong>Compact features are coarse and data-driven.</strong> The 8 networks come from KMeans on the outer-training mean raw Fisher-z ROI profiles. Block means use subject-z edges. Global efficiency uses an unweighted binary graph of the top 10% strongest edges per person. Modularity uses positive subject-z edges and the training partition. These definitions were fixed in advance.</li>
            <li><strong>No test leakage.</strong> Covariate models, scaling, target residualisation, network detection, PCA bases and all inner 4-fold CV tuning use outer-training subjects only. Test sites never enter any fit or hyperparameter choice.</li>
            <li><strong>Bootstrap CIs are per median replicate.</strong> The 5 split designs resample the same cohort; their spread measures sensitivity to random site grouping, not independent-sample uncertainty. Subject and site-cluster bootstrap CIs describe the median-r replicate's out-of-fold predictions.</li>
            <li><strong>Stochastic learners.</strong> Gradient boosting and the MLP use fixed random_state=0; other seeds may move them slightly. No data, matrices or caches are committed to the repository.</li>
            <li>Raw JSON: <a href="exp6_results.json">exp6_results.json</a> · <a href="exp6_cc200.json">exp6_cc200.json</a> · <a href="exp6_abide2_hcp.json">exp6_abide2_hcp.json</a> · <code>exp6_common.py</code> · <code>exp6_nonlinear.py</code> · <code>exp6_features.py</code> · <code>exp6_combine.py</code>.</li>
          </ul>
        </div>
      </div>

'''
    anchor_find = "      <h2>Real numbers — Experiment 5</h2>"
    if anchor_find not in page:
        raise SystemExit("findings anchor not found; site changed?")
    page = page.replace(anchor_find, exp6_findings + anchor_find, 1)

    old_q6 = '<li><strong>Experiment 6 — Better graph features (queued).</strong> Test spectral and thresholded graph summaries plus node-level features with elastic net, and check whether they add anything on top of the confound-removal model.</li>'
    new_q6 = (
        '<li><strong>Experiment 6 — Nonlinear models and compact interpretable features (complete).</strong> '
        f"Tested RBF kernel ridge, elastic net, gradient boosting and a small MLP on full edges and on a compact "
        f"interpretable set (network block means, node strength, global efficiency, modularity, top 20 edge PCs) on "
        f"ABIDE II HCP2016 and ABIDE I CC200 with the same 5 site-grouped splits, inner-CV tuning and no leakage. "
        f"Best median r is {f4(c_hcp['best_median_r'])} on HCP2016 ({SHORT_LABEL[c_hcp['best_model']]}) and "
        f"{f4(c_cc['best_median_r'])} on CC200 ({SHORT_LABEL[c_cc['best_model']]}). "
        f"Best nonlinear median r is {f4(c_hcp['best_nonlinear_median_r'])} on HCP2016 and {f4(c_cc['best_nonlinear_median_r'])} on CC200; "
        f"nonlinear models did not beat ridge. "
        f"Elastic net edged above ridge on CC200 only ({f4(d['datasets']['cc200']['models']['enet_edges']['r']['median'])} vs "
        f"{f4(c_cc['ridge_edges_median_r'])}) and lost on HCP2016 ({f4(d['datasets']['abide2_hcp']['models']['enet_edges']['r']['median'])} vs "
        f"{f4(c_hcp['ridge_edges_median_r'])}). No model reached r &gt;= 0.50, 65% high/low accuracy or the 90% goal.</li>"
    )
    if old_q6 not in page:
        raise SystemExit("queue item 6 anchor not found; site changed?")
    page = page.replace(old_q6, new_q6, 1)

    old_link = '<code>experiments/results/exp5_ceiling.json</code>.</p>'
    new_link = '<code>experiments/results/exp5_ceiling.json</code>, <code>experiments/results/exp6_results.json</code>.</p>'
    if old_link not in page:
        raise SystemExit("footer link anchor not found; site changed?")
    page = page.replace(old_link, new_link, 1)

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied {len(copied)} exp6 JSON files: {', '.join(copied)}")


if __name__ == "__main__":
    main()
