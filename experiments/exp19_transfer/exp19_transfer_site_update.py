"""Insert the Experiment 19 transfer-fix section into site/public/index.html.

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
START = "<!-- EXP19TR_LOG_START -->"
END = "<!-- EXP19TR_LOG_END -->"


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


def build_section(data: dict) -> str:
    meta = data["meta"]
    a1 = data["attempts"]["attempt_1_feature_harmonisation"]
    a2 = data["attempts"]["attempt_2_scalar_calibration"]
    a3 = data["attempts"]["attempt_3_bandpassed_public_release"]
    ref = data["within_reference_exp18"]
    verdict = data["verdict"]
    summ = data["summary"]
    ceil = meta["within_abide_ceiling_r"]
    out = []
    out.append(START)
    out.append("<h3>Experiment 19 — Transfer fixes in order: harmonisation, calibration, bandpassed public HCP release</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · Record line unchanged · Aggregate-only JSON · '
        'Reference: within-ABIDE site-held-out ceiling r = 0.3330 (not HCP 0.6711) · '
        f'First working step: {e(meta.get("first_working_step") or "none")}</p>'
    )
    out.append(
        '<p><strong>Question.</strong> Experiment 18 found no clear HCP → ABIDE II resting transfer (r = 0.0576). '
        'Can the transfer be fixed, in order, by (1) feature-wise site/cohort harmonisation, (2) one scalar calibration '
        'fitted on ABIDE training folds only, or (3) swapping the HCP rest feature source to the public bandpassed release '
        'and rerunning rest-only, thickness-only and rest+thickness stack? Stop at the first step that works.</p>'
    )
    out.append('<div class="box"><h3>Protocol and reference</h3><ul class="plain">')
    out.append(
        f'<li><strong>Reference ceiling:</strong> within-ABIDE site-held-out median r = {ceil:.4f} '
        f'[{ref["quantified_iq"]["r"]["ci95_low"]:.4f}, {ref["quantified_iq"]["r"]["ci95_high"]:.4f}] '
        f'(raw FIQ R² median {ref["quantified_iq"]["r2"]["median"]:.4f}, MAE {ref["quantified_iq"]["mae"]["median"]:.2f}; '
        f'Z R² {ref["z_within_cohort"]["r2"]["median"]:.4f}, MAE {ref["z_within_cohort"]["mae"]["median"]:.3f} SD). '
        'Every attempt is judged against this ceiling, not against the HCP within-cohort 0.6711.</li>'
    )
    out.append(
        f'<li><strong>Operational bar:</strong> {e(meta["success_criterion"]["note"])} '
        'This is a transparent, predeclared working threshold, not an external standard.</li>'
    )
    out.append(
        '<li><strong>Attempt 1 — feature harmonisation:</strong> every rest feature is standardised inside each ABIDE site '
        'using that whole site\'s mean and SD (computed on the held-out site\'s own subjects, no target values), and inside '
        'the whole HCP cohort the same way before ridge weights are learned. Subject row-z (exp11 recipe), age/sex/FD '
        'covariates, no refitting on ABIDE.</li>'
    )
    out.append(
        '<li><strong>Attempt 2 — scalar calibration:</strong> one slope and intercept fitted on ABIDE training folds only '
        'and applied to the held-out site. Primary is leave-one-site-out calibration (calibrator fitted on the other 15 '
        'sites for each held-out site), plus 20 site-grouped 6-fold sensitivity designs. '
        '<strong>Legitimate under site-held-out folds:</strong> yes — the held-out site\'s targets never enter slope or '
        'intercept. It does change the question from zero-shot HCP transfer to labelled ABIDE multi-site calibration.</li>'
    )
    out.append(
        '<li><strong>Attempt 3 — bandpassed public HCP release:</strong> HCP rest features from the public LLNL/UCSD '
        'bandpassed release (Schaefer-200 connectomes, non-GSR, 0.009–0.08 Hz; 19,900 edges), with ABIDE rest features '
        'recomputed on the same Schaefer-200 parcels from each subject\'s DCAN desc-filtered dense resting timeseries. '
        'Harmonisation and scalar calibration are kept; rest-only, thickness-only and rest+thickness NNLS stack are rerun.</li>'
    )
    out.append("</ul></div>")

    out.append("<h4>1–3. Attempts with the within-ABIDE ceiling beside every one</h4>")
    rows = []
    for r in summ["attempt_rows"]:
        rows.append([
            e(r["attempt"]),
            str(r["n"]),
            f"{r['r']:.4f} [{r['r_ci95'][0]:.4f}, {r['r_ci95'][1]:.4f}]",
            f"{r['r2']:.4f}",
            f"{r['mae_sd']:.3f} SD",
            f"{r['within_cohort_ceiling_r']:.4f}",
            f"{r['gap_vs_within_r']:+.4f}",
        ])
    out.append(table(["Attempt / model (Z form)", "n", "r [bootstrap 95% CI]", "R²", "MAE", "Within-ABIDE ceiling r", "Gap vs ceiling"], rows))
    out.append(
        '<p class="note">Bootstrap: 1,000 subject resamples of ABIDE, fixed seed. Z form is the honest cross-cohort comparison '
        '(HCP and ABIDE IQ scales differ); raw quantified IQ r is the same because r is invariant to linear target rescaling. '
        'Step-3 matched within-ABIDE ceiling on the same Schaefer-200 features is reported in the JSON; the table compares each '
        'attempt to the requested 0.3330 reference.</p>'
    )

    if a1 is not None:
        out.append("<h4>Attempt 1 — feature harmonisation</h4>")
        p, b = a1["z_within_cohort"]["point"], a1["z_within_cohort"]["bootstrap"]
        out.append(
            f'<p>Z-form r = {p["r"]:.4f} [{b["r"]["ci95_low"]:.4f}, {b["r"]["ci95_high"]:.4f}]; '
            f'R² = {p["r2"]:.4f} [{b["r2"]["ci95_low"]:.4f}, {b["r2"]["ci95_high"]:.4f}]; '
            f'MAE = {p["mae"]:.3f} [{b["mae"]["ci95_low"]:.3f}, {b["mae"]["ci95_high"]:.3f}] SD. '
            f'Raw FIQ: r = {a1["quantified_iq"]["point"]["r"]:.4f}, R² = {a1["quantified_iq"]["point"]["r2"]:.4f}, '
            f'MAE = {a1["quantified_iq"]["point"]["mae"]:.2f}. '
            f'Within-ABIDE ceiling {ceil:.4f}; gap {a1["gap_vs_within_reference_r"]:+.4f}. '
            f'Works: <strong>{"yes" if a1["works"] else "no"}</strong>.</p>'
        )
    if a2 is not None:
        out.append("<h4>Attempt 2 — scalar calibration on ABIDE training folds</h4>")
        p, b = a2["z_within_cohort"]["point"], a2["z_within_cohort"]["bootstrap"]
        lo = a2["loso_calibration"]
        out.append(
            f'<p>Leave-one-site-out calibrated Z-form r = {p["r"]:.4f} [{b["r"]["ci95_low"]:.4f}, {b["r"]["ci95_high"]:.4f}]; '
            f'R² = {p["r2"]:.4f} [{b["r2"]["ci95_low"]:.4f}, {b["r2"]["ci95_high"]:.4f}]; '
            f'MAE = {p["mae"]:.3f} [{b["mae"]["ci95_low"]:.3f}, {b["mae"]["ci95_high"]:.3f}] SD. '
            f'Raw FIQ: r = {a2["quantified_iq"]["point"]["r"]:.4f}, R² = {a2["quantified_iq"]["point"]["r2"]:.4f}, '
            f'MAE = {a2["quantified_iq"]["point"]["mae"]:.2f}. '
            f'20 site-grouped 6-fold sensitivity median r = '
            f'{a2["site_grouped_6fold_sensitivity"]["z_within_cohort"]["aggregate"]["r"]["median"]:.4f} '
            f'[{a2["site_grouped_6fold_sensitivity"]["z_within_cohort"]["aggregate"]["r"]["ci95_low"]:.4f}, '
            f'{a2["site_grouped_6fold_sensitivity"]["z_within_cohort"]["aggregate"]["r"]["ci95_high"]:.4f}]. '
            f'Within-ABIDE ceiling {ceil:.4f}; gap {a2["gap_vs_within_reference_r"]:+.4f}. '
            f'Legitimate under site-held-out folds: <strong>{e(a2["legitimacy"]["plain_statement"])}</strong> '
            f'Works: <strong>{"yes" if a2["works"] else "no"}</strong>.</p>'
        )
    if a3 is not None:
        out.append("<h4>Attempt 3 — public bandpassed HCP release (Schaefer-200) + matched ABIDE features</h4>")
        out.append(
            f'<p class="note">{e(a3["sources"]["note"])}</p>'
        )
        if a3.get("within_reference_matched_schaefer"):
            wm = a3["within_reference_matched_schaefer"]
            out.append(
                f'<p class="note">Matched within-ABIDE ceiling recomputed on the same Schaefer-200 features '
                f'(n={wm["n"]}, {wm["n_sites"]} sites, {wm["n_features"]:,} edges, {wm["n_reps"]} site-grouped 6-fold designs): '
                f'median r = {wm["quantified_iq"]["aggregate"]["r"]["median"]:.4f} '
                f'[{wm["quantified_iq"]["aggregate"]["r"]["ci95_low"]:.4f}, {wm["quantified_iq"]["aggregate"]["r"]["ci95_high"]:.4f}], '
                f'R² {wm["quantified_iq"]["aggregate"]["r2"]["median"]:.4f}, raw MAE {wm["quantified_iq"]["aggregate"]["mae"]["median"]:.2f}. '
                f'The primary comparison remains the requested 0.3330 reference.</p>'
            )
        rows = []
        labels = {
            "rest_only": "Rest only (bandpassed public HCP + matched ABIDE)",
            "thickness_only": "Cortical thickness only (exp18 block)",
            "rest_plus_thickness": "Rest + thickness NNLS stack",
        }
        for key in ["rest_only", "thickness_only", "rest_plus_thickness"]:
            m = a3["models"][key]
            p, b = m["z_within_cohort"]["point"], m["z_within_cohort"]["bootstrap"]
            rp, bp = m["quantified_iq"]["point"], m["quantified_iq"]["bootstrap"]
            rows.append([
                e(labels[key]), str(p["n"]),
                f"{p['r']:.4f} [{b['r']['ci95_low']:.4f}, {b['r']['ci95_high']:.4f}]",
                f"{p['r2']:.4f} / {p['mae']:.3f} SD",
                f"{rp['r']:.4f} / {rp['r2']:.4f} / {rp['mae']:.2f}",
                f"{ceil:.4f}", f"{m['gap_vs_within_reference_r']:+.4f}",
            ])
        out.append(table(["Model", "n", "r [bootstrap 95% CI r]", "Z R² / MAE", "Raw r / R² / MAE", "Within-ABIDE ceiling r", "Gap"], rows))
        cr = a3["calibrated_rest_only"]
        out.append(
            f'<p class="note">Step-3 calibrated rest-only Z-form r = {cr["z_within_cohort"]["point"]["r"]:.4f} '
            f'[{cr["z_within_cohort"]["bootstrap"]["r"]["ci95_low"]:.4f}, {cr["z_within_cohort"]["bootstrap"]["r"]["ci95_high"]:.4f}] '
            f'(legitimate LOSO calibration on the other 15 ABIDE sites; works: {"yes" if cr["works"] else "no"}). '
            f'HCP NNLS weights rest {a3["hcp_stack"]["nnls_weights"]["rest_fc_schaefer200"]:.4f}, '
            f'thickness {a3["hcp_stack"]["nnls_weights"]["cortical_thickness_glasser360"]:.4f}, '
            f'intercept {a3["hcp_stack"]["nnls_intercept"]:.3f}.</p>'
        )

    out.append("<h4>Per-site r for the best attempt</h4>")
    psb = data["summary"].get("per_site_r_best")
    if psb:
        out.append(
            f'<p>Best attempt by Z-form point r: <strong>{e(psb["attempt"])} / {e(psb["model"])}</strong> '
            f'(r = {data["summary"]["best_attempt"]["r"]:.4f}, bootstrap 95% CI '
            f'[{data["summary"]["best_attempt"]["ci95"][0]:.4f}, {data["summary"]["best_attempt"]["ci95"][1]:.4f}]). '
            f'{e(psb["preprocessing"])}. '
            f'Sites positive: {psb["n_sites_positive"]}/{psb["n_sites"]}; among sites with n ≥ 10: '
            f'{psb.get("n_sites_positive_stable", psb["n_sites_positive"])}/{psb["n_sites_stable"]} positive. '
            f'UCLA_1 has n = 2 and is not interpretable.</p>'
        )
        rows = []
        for s in psb["sites"]:
            rr = "—" if s["r"] is None else f"{s['r']:.4f}"
            rows.append([e(s["site"]), str(s["n"]), rr, "yes" if s["stable_n_ge_10"] else "no (n < 10)"])
        out.append(table(["ABIDE site", "n", "r", "Stable sample"], rows))
        out.append(f'<p class="note">{e(psb["preprocessing_shared"])}</p>')
    else:
        out.append('<p class="note">No per-site result available.</p>')

    out.append('<div class="box"><h3>Plain answer and caveats</h3>')
    out.append(f'<p><strong>What was found:</strong> {e(verdict["plain_answer"])}</p>')
    out.append(f'<p><strong>Record line:</strong> {e(verdict["record_statement"])}</p>')
    out.append(f'<p><strong>Needs from the owner:</strong> {e(verdict["owner_needs"])}</p>')
    out.append('<ul class="plain">')
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append("</ul></div>")
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp19_transfer_results.json</code>. Contains aggregate metrics, bootstrap intervals, '
        'per-site aggregate r and protocol metadata only; no subject rows, subject IDs, raw features or credentials.</p>'
    )
    out.append(END)
    return "\n".join(out)


def main():
    data = json.loads((RES / "exp19_transfer_results.json").read_text())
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
