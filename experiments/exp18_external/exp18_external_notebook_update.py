"""Append the Experiment 18 external-cohort section to notebook/LAB_NOTEBOOK.md."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP18EX_NOTE_START -->"
END = "<!-- EXP18EX_NOTE_END -->"


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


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
    L = []
    L.append(START)
    L.append("## Experiment 18 - External-cohort transfer check on ABIDE II")
    L.append("")
    L.append(
        f"**Date:** 2027-01-01. **Status:** complete. **Question:** does the HCP rest-only model with the exp11 recipe "
        f"transfer to an independent cohort (ABIDE II) with no refitting, and how much of the change is cohort shift? "
        f"**Training cohort:** HCP Young Adult, n={hm['n_train']} with paired 4-run rest FC and Glasser-360 thickness "
        f"(the exp11 n=1,079 rest matrix was not retained in this workspace; same exp11 recipe and target). "
        f"**External cohort:** ABIDE II DCAN derivatives, n={ac['n']}, {ac['n_sites']} sites, 360 Glasser cortical parcels. "
        f"**Record line:** unchanged (external check only). **Aggregate-only JSON:** `experiments/results/exp18_external_results.json`."
    )
    L.append("")
    L.append("### Plain answer")
    L.append("")
    L.append(f"- **Does the signal transfer?** {verdict['plain_answer']}")
    L.append(
        f"- **Honest comparison:** Use the Z-standardised within-cohort form for R² and MAE because HCP CogTotalComp_AgeAdj and ABIDE FIQ "
        f"use different IQ scales and cohort means/SDs. Both forms give the same r = {zf['point']['r']:.4f}, so the transfer answer does not depend on the form. "
        f"The raw form shows poor absolute calibration (predicted mean {raw['point']['pred_mean']:.2f} vs true ABIDE mean {ac['target_mean']:.2f} FIQ points)."
    )
    L.append(f"- **Record line:** {verdict['record_line']}")
    L.append(f"- **Needs from the owner:** {verdict['owner_needs']}")
    L.append("")
    L.append("### Protocol")
    L.append("")
    L.append(
        f"- **HCP rest model:** Glasser MMP1.0 360 cortical parcels, {hm['n_features']:,} edges; target {hm['target']} "
        f"(mean {hm['target_mean']:.2f}, SD {hm['target_sd']:.2f}); covariates age, sex, motion_rest. Subject edge z-scoring, "
        "training-fold covariate residualisation of edges and target, training standardisation, ridge alpha tuned by inner 4-fold "
        f"subject-unique CV (MSE; alphas 0.01..100000; selected alpha raw={hm['alpha_raw']:.0f}, z={hm['alpha_z']:.0f}), covariate add-back. "
        f"Training n={hm['n_train']} because the retained HCP cache has 996 subjects with complete 4-run rest FC and paired thickness."
    )
    L.append(
        f"- **ABIDE II:** public fcp-indi DCAN derivatives (no private key needed). Phenotype handling follows the earlier ABIDE pipeline: "
        "FIQ > 50, age present, baseline-preferred scan, at least 100 frames, fewer than 20 flat ROIs, motion mask available. "
        "HCP2016FreeSurferSubcortical has 379 ROIs (180 right cortical, 180 left cortical, 19 subcortical); the 360 cortical parcels were reordered "
        "by parcel name to the HCP Glasser feature order, and 19 subcortical ROIs excluded. Covariates were matched to the HCP transferable set "
        "(age, sex, mean FD proxy); autism diagnosis was not used because HCP has no diagnosis variable. HCP covariate means/SDs, feature residualisation "
        "and feature standardisation were fixed from HCP training and applied to ABIDE with no refitting."
    )
    L.append(
        f"- **Within-ABIDE reference:** same 360 cortical edges and exp11 recipe (age, sex, mean FD; no diagnosis), 20 random site-grouped 6-fold "
        "outer designs (whole sites held out) with inner 4-fold site-grouped alpha tuning. Earlier exp2 anchor 0.3902 used 379 ROIs and included "
        "autism diagnosis, so it is not the like-for-like reference here."
    )
    L.append(
        "- **IQ forms:** quantified IQ = train HCP on raw CogTotalComp_AgeAdj and evaluate raw ABIDE FIQ in IQ points; "
        "Z within cohort = z-score target within each cohort (HCP mean/SD for training, ABIDE mean/SD for evaluation). "
        "The Z form is the honest comparison for R²/MAE; Pearson r is invariant to linear target rescaling."
    )
    L.append(
        "- **Bootstrap:** 1,000 subject resamples of the ABIDE evaluation cohort, fixed seed 20270104; 2.5–97.5 percentile intervals for r, R² and MAE. "
        "This is subject-sampling uncertainty for the evaluation cohort, not HCP training or scanner uncertainty."
    )
    L.append("")
    L.append("### 1. Cross-cohort HCP → ABIDE rest-only model (no refitting)")
    L.append("")
    L.append(
        f"n = {ac['n']} ABIDE subjects, {ac['n_sites']} sites. Target mean/SD: HCP {hm['target_mean']:.2f}/{hm['target_sd']:.2f}; "
        f"ABIDE {ac['target_mean']:.2f}/{ac['target_sd']:.2f}. Predicted mean/SD on ABIDE raw scale: {raw['point']['pred_mean']:.2f}/{raw['point']['pred_sd']:.2f}; "
        f"calibration slope (FIQ on prediction) {raw['calibration']['slope_y_on_pred']:.3f}. The HCP model predicts a narrow HCP-scale range."
    )
    L.append("")
    rows = []
    for label, x, unit in [
        ("Quantified IQ (raw HCP → raw ABIDE FIQ)", raw, "FIQ points"),
        ("Z-standardised within cohort (honest form)", zf, "ABIDE SD"),
    ]:
        p, b = x["point"], x["bootstrap"]
        mae = f"{p['mae']:.3f}" if unit == "ABIDE SD" else f"{p['mae']:.2f}"
        maeci = f"{b['mae']['ci95_low']:.3f} to {b['mae']['ci95_high']:.3f}" if unit == "ABIDE SD" else f"{b['mae']['ci95_low']:.2f} to {b['mae']['ci95_high']:.2f}"
        rows.append([
            label, p["n"], f"{p['r']:.4f}", f"[{b['r']['ci95_low']:.4f}, {b['r']['ci95_high']:.4f}]",
            f"{p['r2']:.4f}", f"[{b['r2']['ci95_low']:.4f}, {b['r2']['ci95_high']:.4f}]",
            f"{mae} {unit}", f"[{maeci}]",
        ])
    L.append(md_table(["Form", "n", "r", "Bootstrap 95% CI r", "R²", "Bootstrap 95% CI R²", "MAE", "Bootstrap 95% CI MAE"], rows))
    L.append("")
    L.append(
        f"Z-form point values: r = {zf['point']['r']:.4f}, R² = {zf['point']['r2']:.4f}, MAE = {zf['point']['mae']:.3f} ABIDE SD "
        f"(1 SD = {ac['target_sd']:.2f} FIQ points). Raw-form MAE is in FIQ points. The cross-cohort r bootstrap interval includes zero."
    )
    L.append("")
    L.append("### 2. Within-ABIDE reference: same features, site-held-out folds")
    L.append("")
    L.append(
        f"n = {within['n']}, {within['n_sites']} sites, 360 cortical edges. 20 random site-grouped 6-fold designs; whole sites held out in each outer fold; "
        "inner 4-fold alpha tuning also holds out whole sites. Intervals below are 2.5–97.5 percentiles across the 20 split designs, not a subject bootstrap."
    )
    L.append("")
    rows = []
    for label, agg, unit in [("Quantified IQ (raw FIQ)", wr, "FIQ points"), ("Z-standardised within ABIDE", wz, "ABIDE SD")]:
        rr, r2, mae = agg["r"], agg["r2"], agg["mae"]
        rows.append([
            label,
            f"{rr['median']:.4f} [{rr['ci95_low']:.4f}, {rr['ci95_high']:.4f}]",
            f"{r2['median']:.4f} [{r2['ci95_low']:.4f}, {r2['ci95_high']:.4f}]",
            f"{mae['median']:.3f} [{mae['ci95_low']:.3f}, {mae['ci95_high']:.3f}] {unit}",
        ])
    L.append(md_table(["Form", "Median r [95% split interval]", "R² [95% split interval]", "MAE [95% split interval]"], rows))
    L.append("")
    L.append(
        f"**Drop from cohort shift:** cross-cohort Z-form r = {comp['cross_cohort_z_r']:.4f} vs within-ABIDE median r = "
        f"{comp['within_abide_median_r']:.4f} (gap {comp['drop_cross_minus_within_r']:+.4f}); cross-cohort Z R² = {zf['point']['r2']:.4f} vs "
        f"within-ABIDE Z R² = {wz['r2']['median']:.4f}. The same recipe works inside ABIDE (r = {comp['within_abide_median_r']:.4f}), "
        "so the loss is cohort shift and preprocessing/covariate mismatch, not an absent ABIDE signal or a broken model recipe."
    )
    L.append("")
    L.append("### 3. Overlapping HCP blocks: rest FC + cortical thickness stack")
    L.append("")
    L.append(
        "ABIDE II DCAN has resting-state ROI timeseries in the HCP2016 atlas (360 cortical Glasser parcels match the HCP rest block) and fsLR32k "
        "cortical thickness parcellated with the same 360 Glasser parcel matrix. It has no task contrast maps, diffusion connectomes, surface area, "
        "myelin or subcortical volumes. The exp12 best four-block stack (task + structural + diffusion + rest, r = 0.6478) therefore cannot be applied; "
        "rest FC + thickness is the best stack built from overlapping blocks."
    )
    L.append("")
    L.append(
        f"HCP stack trained on n={hs['n_train']}: rest block OOF r = {hs['hcp_oof_r_rest']:.4f}, thickness block OOF r = {hs['hcp_oof_r_thickness']:.4f}; "
        f"NNLS weights rest {w['rest_fc']:.4f}, thickness {w['cortical_thickness']:.4f}, intercept {hs['nnls_intercept']:.3f} "
        f"(weights fitted on HCP out-of-fold block scores only; descriptive HCP OOF stack r = {hs['hcp_oof_r_stack']:.4f}, not an independent test). "
        f"Final HCP block models were applied to ABIDE n={stack['abide_stack_subset']['n']} with no refitting."
    )
    L.append("")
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
            labels[key],
            f"{rp['r']:.4f} [{br['r']['ci95_low']:.4f}, {br['r']['ci95_high']:.4f}]",
            f"{rp['r2']:.4f} / {rp['mae']:.2f}",
            f"{rz['r2']:.4f} / {rz['mae']:.3f}",
            f"[{bz['r']['ci95_low']:.4f}, {bz['r']['ci95_high']:.4f}]",
        ])
    L.append(md_table(["Model", "r [bootstrap 95% CI r]", "Raw FIQ R² / MAE", "Z-form R² / MAE", "Z r bootstrap 95% CI"], rows))
    L.append("")
    L.append(
        f"All bootstrap r intervals include zero. The stack Z-form r = {sm['rest_plus_thickness']['z_within_cohort']['point']['r']:.4f} "
        f"[{sm['rest_plus_thickness']['z_within_cohort']['bootstrap']['r']['ci95_low']:.4f}, "
        f"{sm['rest_plus_thickness']['z_within_cohort']['bootstrap']['r']['ci95_high']:.4f}] and thickness-only r = "
        f"{sm['thickness_only']['z_within_cohort']['point']['r']:.4f} "
        f"[{sm['thickness_only']['z_within_cohort']['bootstrap']['r']['ci95_low']:.4f}, "
        f"{sm['thickness_only']['z_within_cohort']['bootstrap']['r']['ci95_high']:.4f}]; the stack does not rescue cross-cohort transfer."
    )
    L.append("")
    L.append("### 4. Caveats")
    L.append("")
    for c in data["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append(
        "**Aggregate JSON:** `experiments/results/exp18_external_results.json` (also served at `/exp18_external_results.json`). "
        "Contains aggregate metrics, bootstrap intervals, block weights and protocol metadata only; no subject rows, subject IDs, raw features or credentials."
    )
    L.append("")
    L.append(END)
    return "\n".join(L)


def main():
    data = json.loads((RES / "exp18_external_results.json").read_text())
    nb = NB.read_text()
    text = build_section(data)
    pat = re.compile(re.escape(START) + ".*?" + re.escape(END), flags=re.S)
    if pat.search(nb):
        nb = pat.sub(text, nb, count=1)
    else:
        nb = nb.rstrip() + "\n\n" + text + "\n"
    NB.write_text(nb)
    print("updated", NB, "bytes", len(nb), "lines", nb.count("\n"))


if __name__ == "__main__":
    main()
