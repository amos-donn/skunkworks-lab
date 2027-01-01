"""Insert the Experiment 18 external-cohort section into site/public/index.html.

The hero, record line and stats are deliberately left unchanged.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP18EX_LOG_START -->"
END = "<!-- EXP18EX_LOG_END -->"


def e(x) -> str:
    return html.escape(str(x), quote=True)


def table(headers, rows) -> str:
    out = ["<table><thead><tr>"]
    out += [f"<th>{e(h)}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def ci_r(boot):
    return f"{boot['r']['ci95_low']:.4f} to {boot['r']['ci95_high']:.4f}"


def ci_r2(boot):
    return f"{boot['r2']['ci95_low']:.4f} to {boot['r2']['ci95_high']:.4f}"


def ci_mae(boot):
    return f"{boot['mae']['ci95_low']:.3f} to {boot['mae']['ci95_high']:.3f}"


def build_section(data: dict) -> str:
    cross = data["cross_cohort_rest"]
    within = data["within_abide_rest"]
    stack = data["block_stack"]
    comp = data["comparison"]
    verdict = data["verdict"]
    hm = cross["hcp_model"]
    ac = cross["abide_cohort"]
    raw = cross["quantified_iq"]
    zf = cross["z_within_cohort"]
    wr = within["quantified_iq"]["aggregate"]
    wz = within["z_within_cohort"]["aggregate"]
    hs = stack["hcp_stack"]
    sm = stack["models"]
    w = hs["nnls_weights"]
    out = []
    out.append(START)
    out.append(
        "<h3>Experiment 18 — External-cohort transfer check on ABIDE II</h3>"
    )
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult training cohort (n=996) → ABIDE II external cohort '
        f'(n={ac["n"]}, {ac["n_sites"]} sites) · 360 Glasser cortical parcels · 20 site-held-out ABIDE reference designs · '
        'Aggregate-only JSON · Record line unchanged</p>'
    )
    out.append(
        '<p><strong>Question.</strong> The record line comes from one cohort (HCP Young Adult, n=960). '
        'Does the HCP rest-only model transfer to an independent cohort, ABIDE II, when trained with the exp11 recipe and applied with no refitting? '
        'How much of the change is cohort shift rather than model fit? Do the raw quantified IQ and within-cohort Z-standardised forms agree? '
        'Does the best stack built from ABIDE features that overlap HCP blocks (rest FC and cortical thickness) transfer?</p>'
    )
    out.append('<div class="box"><h3>Protocol</h3><ul class="plain">')
    out.append(
        f'<li><strong>HCP training model:</strong> rest-only Glasser-360 ridge, {hm["n_train"]} HCP subjects, '
        f'{hm["n_features"]:,} edges, target {hm["target"]} (mean {hm["target_mean"]:.2f}, SD {hm["target_sd"]:.2f}). '
        'Subject edge z-scoring, training-fold covariate residualisation (age, sex, motion_rest), training standardisation, '
        'ridge alpha tuned by inner 4-fold subject-unique CV, covariate add-back. The retained HCP cache has 996 complete 4-run subjects; '
        'the exp11 n=1,079 rest matrix was not present, so the identical exp11 recipe was refitted on n=996.</li>'
    )
    out.append(
        '<li><strong>ABIDE II:</strong> public fcp-indi DCAN derivatives. Phenotype table FIQ &gt; 50, age present, baseline-preferred scan, '
        'at least 100 frames, fewer than 20 flat ROIs, motion mask available. The HCP2016FreeSurferSubcortical timeseries has 379 ROIs; '
        'the 360 cortical parcels were reordered by name to the HCP Glasser feature order and 19 subcortical ROIs were excluded. '
        'Covariates matched to the HCP transferable set: age, sex, mean FD proxy (no autism diagnosis; HCP has no diagnosis variable). '
        'The HCP covariate mean/SD and feature residualisation/standardisation were fixed from training and applied to ABIDE with no refitting.</li>'
    )
    out.append(
        '<li><strong>Within-ABIDE reference:</strong> same 360 edges and exp11 recipe (age, sex, mean FD), 20 random site-grouped 6-fold '
        'outer designs (whole sites held out) with inner 4-fold site-grouped alpha tuning. Earlier exp2 anchor 0.3902 used 379 ROIs and '
        'included autism diagnosis, so it is not the like-for-like reference here.</li>'
    )
    out.append(
        '<li><strong>Two IQ forms:</strong> quantified IQ = train HCP on raw CogTotalComp_AgeAdj and evaluate raw ABIDE FIQ in IQ points; '
        'Z within cohort = z-score the target inside each cohort (HCP mean/SD for training, ABIDE mean/SD for evaluation). '
        'The Z form is the honest comparison for R² and MAE because the cohorts use different IQ scales; r is unchanged by linear target rescaling.</li>'
    )
    out.append(
        '<li><strong>Bootstrap:</strong> 1,000 subject resamples of the ABIDE evaluation cohort, fixed seed 20270104, '
        '2.5–97.5 percentile interval for r, R² and MAE.</li>'
    )
    out.append("</ul></div>")

    out.append("<h4>1. Cross-cohort HCP → ABIDE rest-only model (no refitting)</h4>")
    out.append(
        f'<p class="note">n={ac["n"]} ABIDE subjects, {ac["n_sites"]} sites. Target mean/SD: HCP {hm["target_mean"]:.2f}/{hm["target_sd"]:.2f}; '
        f'ABIDE {ac["target_mean"]:.2f}/{ac["target_sd"]:.2f}. Predicted mean/SD on ABIDE raw scale {raw["point"]["pred_mean"]:.2f}/{raw["point"]["pred_sd"]:.2f}; '
        f'calibration slope (FIQ on prediction) {raw["calibration"]["slope_y_on_pred"]:.3f}. The HCP model predicts a narrow HCP-scale range, not ABIDE FIQ.</p>'
    )
    rows = []
    for label, x in [("Quantified IQ (raw HCP → raw ABIDE FIQ)", raw), ("Z-standardised within cohort (honest form)", zf)]:
        p, b = x["point"], x["bootstrap"]
        rows.append([
            e(label), str(p["n"]), f"{p['r']:.4f}", ci_r(b),
            f"{p['r2']:.4f}", ci_r2(b),
            f"{p['mae']:.3f}" if "z" in label.lower() or "Z-standardised" in label else f"{p['mae']:.2f}",
            ci_mae(b),
        ])
    out.append(table(["Form", "n", "r", "Bootstrap 95% CI r", "R²", "Bootstrap 95% CI R²", "MAE", "Bootstrap 95% CI MAE"], rows))
    out.append(
        f'<p class="note">Z-form units: r = {zf["point"]["r"]:.4f}; R² = {zf["point"]["r2"]:.4f}; MAE = {zf["point"]["mae"]:.3f} ABIDE SD '
        f'(1 SD = {ac["target_sd"]:.2f} FIQ points). Raw-form MAE is in FIQ points. Both forms give the same r: the low correlation is not a scale artefact.</p>'
    )

    out.append("<h4>2. Within-ABIDE reference: same 360 features, site-held-out folds</h4>")
    out.append(
        f'<p class="note">20 random site-grouped 6-fold designs; whole sites held out in every outer fold. n={within["n"]}, {within["n_sites"]} sites; '
        f'inner alpha tuning also holds out whole sites. 95% intervals are the 2.5–97.5 percentiles across the 20 split designs, not a subject bootstrap.</p>'
    )
    rows = []
    for label, agg, unit in [("Quantified IQ (raw FIQ)", wr, "FIQ points"), ("Z-standardised within ABIDE", wz, "ABIDE SD")]:
        rr, r2, mae = agg["r"], agg["r2"], agg["mae"]
        rows.append([
            e(label),
            f"{rr['median']:.4f}",
            f"[{rr['ci95_low']:.4f}, {rr['ci95_high']:.4f}]",
            f"{r2['median']:.4f} [{r2['ci95_low']:.4f}, {r2['ci95_high']:.4f}]",
            f"{mae['median']:.3f} [{mae['ci95_low']:.3f}, {mae['ci95_high']:.3f}] {unit}",
        ])
    out.append(table(["Form", "Median r", "95% split interval r", "R² [95% split interval]", "MAE [95% split interval]"], rows))
    out.append(
        f'<p><strong>Drop from cohort shift:</strong> cross-cohort Z-form r = {comp["cross_cohort_z_r"]:.4f} sits far below the within-ABIDE median '
        f'r = {comp["within_abide_median_r"]:.4f} (gap {comp["drop_cross_minus_within_r"]:+.4f}); cross-cohort Z R² = {zf["point"]["r2"]:.4f} vs '
        f'within-ABIDE R² = {wz["r2"]["median"]:.4f}. The same model recipe works inside ABIDE (r = {comp["within_abide_median_r"]:.4f}), '
        'so the loss is cohort shift / preprocessing and covariate mismatch, not an absent ABIDE signal or a broken model recipe.</p>'
    )

    out.append("<h4>3. Overlapping HCP blocks: rest FC + cortical thickness stack</h4>")
    out.append(
        '<p class="note">ABIDE II DCAN has resting-state ROI timeseries in the HCP2016 atlas (360 cortical Glasser parcels match the HCP rest block) '
        'and fsLR32k cortical thickness parcellated into the same 360 Glasser parcels. It has no task contrast maps, diffusion connectomes, '
        'surface area, myelin or subcortical volumes, so the exp12 best four-block stack (task + structural + diffusion + rest, r = 0.6478) cannot be applied. '
        'The best transferable stack among overlapping blocks is rest FC + thickness.</p>'
    )
    out.append(
        f'<p class="note">HCP stack trained on n={hs["n_train"]}: rest block OOF r = {hs["hcp_oof_r_rest"]:.4f}, thickness block OOF r = {hs["hcp_oof_r_thickness"]:.4f}; '
        f'NNLS weights rest {w["rest_fc"]:.4f}, thickness {w["cortical_thickness"]:.4f}, intercept {hs["nnls_intercept"]:.3f} '
        f'(weights learned on HCP out-of-fold block scores only; descriptive HCP OOF stack r = {hs["hcp_oof_r_stack"]:.4f}). '
        f'Final HCP block models applied to ABIDE n={stack["abide_stack_subset"]["n"]} with no refitting.</p>'
    )
    labels = {
        "rest_only": "Rest FC alone (Glasser-360)",
        "thickness_only": "Cortical thickness alone (Glasser-360)",
        "rest_plus_thickness": "HCP NNLS stack: rest FC + thickness",
    }
    rows = []
    for key in ["rest_only", "thickness_only", "rest_plus_thickness"]:
        m = sm[key]
        rp, rz = m["quantified_iq"]["point"], m["z_within_cohort"]["point"]
        br, bz = m["quantified_iq"]["bootstrap"], m["z_within_cohort"]["bootstrap"]
        rows.append([
            e(labels[key]),
            f"{rp['r']:.4f} [{br['r']['ci95_low']:.4f}, {br['r']['ci95_high']:.4f}]",
            f"{rp['r2']:.4f} / {rp['mae']:.2f}",
            f"{rz['r2']:.4f} / {rz['mae']:.3f}",
            f"{br['r2']['ci95_low']:.4f} to {br['r2']['ci95_high']:.4f}",
        ])
    out.append(table(["Model", "r [bootstrap 95% CI r]", "Raw FIQ R² / MAE", "Z-form R² / MAE", "Raw R² bootstrap 95% CI"], rows))
    out.append(
        f'<p class="note">Z-form stack r = {sm["rest_plus_thickness"]["z_within_cohort"]["point"]["r"]:.4f} '
        f'[bootstrap 95% CI {sm["rest_plus_thickness"]["z_within_cohort"]["bootstrap"]["r"]["ci95_low"]:.4f}, '
        f'{sm["rest_plus_thickness"]["z_within_cohort"]["bootstrap"]["r"]["ci95_high"]:.4f}]; thickness alone r = '
        f'{sm["thickness_only"]["z_within_cohort"]["point"]["r"]:.4f} '
        f'[{sm["thickness_only"]["z_within_cohort"]["bootstrap"]["r"]["ci95_low"]:.4f}, '
        f'{sm["thickness_only"]["z_within_cohort"]["bootstrap"]["r"]["ci95_high"]:.4f}]. '
        'All bootstrap r intervals include zero; the stack does not rescue cross-cohort transfer.</p>'
    )

    out.append('<div class="box"><h3>Plain answer and caveats</h3>')
    out.append(f'<p><strong>Does the signal transfer?</strong> {e(verdict["plain_answer"])}</p>')
    out.append(
        '<p><strong>Honest comparison:</strong> Use the Z-standardised within-cohort form for R² and MAE because HCP CogTotalComp_AgeAdj and ABIDE FIQ '
        'have different means, SDs and IQ-test scales. The raw quantified form is reported beside it and shows poor absolute calibration '
        '(predicted mean 101.51 vs true ABIDE mean 110.61 FIQ points). Both forms give r = 0.0576, so the transfer answer does not depend on the form.</p>'
    )
    out.append(
        f'<p><strong>Record line:</strong> {e(verdict["record_line"])}</p>'
    )
    out.append(f'<p><strong>Needs from the owner:</strong> {e(verdict["owner_needs"])}</p>')
    out.append('<ul class="plain">')
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append("</ul></div>")
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp18_external_results.json</code>. Contains aggregate metrics, bootstrap intervals, '
        'block weights and protocol metadata only; no subject rows, subject IDs, raw features or credentials.</p>'
    )
    out.append(END)
    return "\n".join(out)


def main():
    data = json.loads((RES / "exp18_external_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    anchor = "<!-- EXP17FS_LOG_START -->"
    if anchor in page:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    else:
        page = page.replace("</main>", section + "\n</main>", 1)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section))


if __name__ == "__main__":
    main()
