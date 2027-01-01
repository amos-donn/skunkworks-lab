"""Append the Experiment 19 transfer-fix section to notebook/LAB_NOTEBOOK.md."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP19TR_NOTE_START -->"
END = "<!-- EXP19TR_NOTE_END -->"


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def build_section(data: dict) -> str:
    meta = data["meta"]
    a1 = data["attempts"]["attempt_1_feature_harmonisation"]
    a2 = data["attempts"]["attempt_2_scalar_calibration"]
    a3 = data["attempts"]["attempt_3_bandpassed_public_release"]
    ref = data["within_reference_exp18"]
    verdict = data["verdict"]
    summ = data["summary"]
    ceil = meta["within_abide_ceiling_r"]
    L = []
    L.append(START)
    L.append("## Experiment 19 - Transfer fixes in order: harmonisation, scalar calibration, bandpassed public HCP release")
    L.append("")
    L.append(
        f"**Date:** 2027-01-01. **Status:** complete. **Question:** can the exp18 HCP → ABIDE II transfer failure be fixed, "
        f"in order, by (1) feature-wise site/cohort harmonisation, (2) one scalar calibration fitted on ABIDE training folds only, "
        f"or (3) swapping the HCP rest source to the public bandpassed release and rerunning the same three models? "
        f"**Reference:** within-ABIDE site-held-out ceiling r = {ceil:.4f}, not HCP 0.6711. "
        f"**Record line:** unchanged. **Aggregate-only JSON:** `experiments/results/exp19_transfer_results.json`."
    )
    L.append("")
    L.append("### Plain answer")
    L.append("")
    L.append(f"- **What was found:** {verdict['plain_answer']}")
    L.append(f"- **Record line:** {verdict['record_statement']}")
    L.append(f"- **Needs from the owner:** {verdict['owner_needs']}")
    L.append("")
    L.append("### Protocol")
    L.append("")
    L.append(
        f"- **Reference ceiling:** within-ABIDE site-held-out median r = {ceil:.4f} "
        f"[{ref['quantified_iq']['r']['ci95_low']:.4f}, {ref['quantified_iq']['r']['ci95_high']:.4f}], "
        f"raw FIQ R² median {ref['quantified_iq']['r2']['median']:.4f}, MAE {ref['quantified_iq']['mae']['median']:.2f} FIQ points; "
        f"Z R² {ref['z_within_cohort']['r2']['median']:.4f}, MAE {ref['z_within_cohort']['mae']['median']:.3f} SD. "
        "Every attempt is judged against this ceiling, not against the HCP within-cohort 0.6711."
    )
    L.append(f"- **Operational bar:** {meta['success_criterion']['note']} This is a transparent working threshold.")
    L.append(
        "- **Attempt 1 — feature harmonisation:** subject row-z (exp11 recipe), then every rest edge was centred and scaled "
        "inside each ABIDE site using that whole site's mean/SD (including the held-out site's own subjects; no target), "
        "and inside the whole HCP cohort the same way before ridge weights were learned. Age/sex/FD covariates, no ABIDE refitting."
    )
    L.append(
        "- **Attempt 2 — scalar calibration:** one slope and intercept fitted on ABIDE training folds only, applied to the held-out "
        "site. Primary is leave-one-site-out calibration (other 15 sites). **Legitimate under site-held-out folds: yes** — "
        "held-out site targets never enter slope/intercept; it changes the question from zero-shot HCP transfer to labelled "
        "ABIDE multi-site calibration. 20 random site-grouped 6-fold designs are a sensitivity check."
    )
    L.append(
        "- **Attempt 3 — bandpassed public HCP release:** public LLNL/UCSD bandpassed HCP-YA release (Schaefer-200, non-GSR, "
        "0.009–0.08 Hz; 19,900 edges). ABIDE rest features were recomputed on the same Schaefer-200 parcels from the DCAN "
        "desc-filtered dense resting timeseries. Harmonisation and scalar calibration kept; rest-only, thickness-only and "
        "rest+thickness NNLS stack rerun."
    )
    L.append("")
    L.append("### 1–3. Attempts with the within-ABIDE ceiling beside every one")
    L.append("")
    rows = []
    for rr in summ["attempt_rows"]:
        rows.append([
            rr["attempt"], rr["n"],
            f"{rr['r']:.4f} [{rr['r_ci95'][0]:.4f}, {rr['r_ci95'][1]:.4f}]",
            f"{rr['r2']:.4f}", f"{rr['mae_sd']:.3f} SD",
            f"{rr['within_cohort_ceiling_r']:.4f}", f"{rr['gap_vs_within_r']:+.4f}",
        ])
    L.append(md_table(["Attempt / model (Z form)", "n", "r [bootstrap 95% CI]", "R²", "MAE", "Within-ABIDE ceiling r", "Gap"], rows))
    L.append("")
    L.append("Bootstrap: 1,000 subject resamples of ABIDE, fixed seed. The Z form is the honest cross-cohort comparison for R²/MAE; raw r is the same.")
    L.append("")
    if a1 is not None:
        p, b = a1["z_within_cohort"]["point"], a1["z_within_cohort"]["bootstrap"]
        L.append(
            f"**Attempt 1:** Z r = {p['r']:.4f} [{b['r']['ci95_low']:.4f}, {b['r']['ci95_high']:.4f}], "
            f"R² = {p['r2']:.4f} [{b['r2']['ci95_low']:.4f}, {b['r2']['ci95_high']:.4f}], "
            f"MAE = {p['mae']:.3f} [{b['mae']['ci95_low']:.3f}, {b['mae']['ci95_high']:.3f}] SD; "
            f"raw r = {a1['quantified_iq']['point']['r']:.4f}, R² = {a1['quantified_iq']['point']['r2']:.4f}, "
            f"MAE = {a1['quantified_iq']['point']['mae']:.2f}. Gap vs ceiling {a1['gap_vs_within_reference_r']:+.4f}. Works: **{'yes' if a1['works'] else 'no'}**."
        )
        L.append("")
    if a2 is not None:
        p, b = a2["z_within_cohort"]["point"], a2["z_within_cohort"]["bootstrap"]
        sens = a2["site_grouped_6fold_sensitivity"]["z_within_cohort"]["aggregate"]["r"]
        L.append(
            f"**Attempt 2 (LOSO calibrated):** Z r = {p['r']:.4f} [{b['r']['ci95_low']:.4f}, {b['r']['ci95_high']:.4f}], "
            f"R² = {p['r2']:.4f} [{b['r2']['ci95_low']:.4f}, {b['r2']['ci95_high']:.4f}], "
            f"MAE = {p['mae']:.3f} [{b['mae']['ci95_low']:.3f}, {b['mae']['ci95_high']:.3f}] SD; "
            f"raw r = {a2['quantified_iq']['point']['r']:.4f}, R² = {a2['quantified_iq']['point']['r2']:.4f}, "
            f"MAE = {a2['quantified_iq']['point']['mae']:.2f}. 20 site-grouped 6-fold sensitivity median r = "
            f"{sens['median']:.4f} [{sens['ci95_low']:.4f}, {sens['ci95_high']:.4f}]. "
            f"Gap vs ceiling {a2['gap_vs_within_reference_r']:+.4f}. Legitimate under site-held-out folds: yes. Works: **{'yes' if a2['works'] else 'no'}**."
        )
        L.append("")
    if a3 is not None:
        L.append(
            f"**Attempt 3 sources:** {a3['sources']['hcp_public_release']}. ABIDE: {a3['sources']['abide_features']}."
        )
        L.append("")
        L.append(f"**Bug found during step 3:** {a3['sources']['note']}")
        L.append("")
        if a3.get("within_reference_matched_schaefer"):
            wm = a3["within_reference_matched_schaefer"]
            L.append(
                f"**Matched within-ABIDE ceiling (Schaefer-200, {wm['n_reps']} designs):** median r = "
                f"{wm['quantified_iq']['aggregate']['r']['median']:.4f} "
                f"[{wm['quantified_iq']['aggregate']['r']['ci95_low']:.4f}, {wm['quantified_iq']['aggregate']['r']['ci95_high']:.4f}], "
                f"R² {wm['quantified_iq']['aggregate']['r2']['median']:.4f}, raw MAE {wm['quantified_iq']['aggregate']['mae']['median']:.2f}. "
                "The primary comparison remains the requested 0.3330 reference."
            )
            L.append("")
        rows = []
        labels = {
            "rest_only": "Rest only (bandpassed public HCP + matched ABIDE)",
            "thickness_only": "Cortical thickness only (exp18 block)",
            "rest_plus_thickness": "Rest + thickness NNLS stack",
        }
        for key in ["rest_only", "thickness_only", "rest_plus_thickness"]:
            m = a3["models"][key]
            p, b = m["z_within_cohort"]["point"], m["z_within_cohort"]["bootstrap"]
            rp = m["quantified_iq"]["point"]
            rows.append([
                labels[key], p["n"],
                f"{p['r']:.4f} [{b['r']['ci95_low']:.4f}, {b['r']['ci95_high']:.4f}]",
                f"{p['r2']:.4f} / {p['mae']:.3f} SD",
                f"{rp['r']:.4f} / {rp['r2']:.4f} / {rp['mae']:.2f}",
                f"{ceil:.4f}", f"{m['gap_vs_within_reference_r']:+.4f}",
            ])
        L.append(md_table(["Model", "n", "r [bootstrap 95% CI]", "Z R² / MAE", "Raw r / R² / MAE", "Within-ABIDE ceiling r", "Gap"], rows))
        L.append("")
        cr = a3["calibrated_rest_only"]
        L.append(
            f"Step-3 calibrated rest-only Z r = {cr['z_within_cohort']['point']['r']:.4f} "
            f"[{cr['z_within_cohort']['bootstrap']['r']['ci95_low']:.4f}, {cr['z_within_cohort']['bootstrap']['r']['ci95_high']:.4f}]; works: "
            f"**{'yes' if cr['works'] else 'no'}**. HCP NNLS weights: rest {a3['hcp_stack']['nnls_weights']['rest_fc_schaefer200']:.4f}, "
            f"thickness {a3['hcp_stack']['nnls_weights']['cortical_thickness_glasser360']:.4f}, intercept {a3['hcp_stack']['nnls_intercept']:.3f}."
        )
        L.append("")
    psb = summ.get("per_site_r_best")
    L.append("### Per-site r for the best attempt")
    L.append("")
    if psb:
        ba = summ["best_attempt"]
        L.append(
            f"Best attempt by Z-form point r: **{psb['attempt']} / {psb['model']}** "
            f"(r = {ba['r']:.4f}, bootstrap 95% CI [{ba['ci95'][0]:.4f}, {ba['ci95'][1]:.4f}]). "
            f"{psb['preprocessing']}. Positive sites: {psb['n_sites_positive']}/{psb['n_sites']}; among sites with n ≥ 10: "
            f"{psb.get('n_sites_positive_stable', psb['n_sites_positive'])}/{psb['n_sites_stable']} positive; UCLA_1 has n = 2 and is not interpretable."
        )
        L.append("")
        rows = []
        for s in psb["sites"]:
            rows.append([s["site"], s["n"], "—" if s["r"] is None else f"{s['r']:.4f}", "yes" if s["stable_n_ge_10"] else "no (n < 10)"])
        L.append(md_table(["ABIDE site", "n", "r", "Stable sample"], rows))
        L.append("")
        L.append(psb["preprocessing_shared"])
    else:
        L.append("No per-site result available.")
    L.append("")
    L.append("### Caveats")
    L.append("")
    for c in data["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append(END)
    return "\n".join(L)


def main():
    data = json.loads((RES / "exp19_transfer_results.json").read_text())
    nb = NB.read_text()
    nb = re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", nb, flags=re.S)
    section = build_section(data)
    nb = nb.rstrip() + "\n\n" + section + "\n"
    NB.write_text(nb)
    print("updated", NB, "section bytes", len(section))


if __name__ == "__main__":
    main()
