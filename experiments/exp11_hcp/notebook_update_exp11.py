"""Append the Experiment 11 section to notebook/LAB_NOTEBOOK.md from results JSON.

Idempotent: an existing Experiment 11 section at the end is replaced.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp11_report_common import md_header, md_row, metrics_cells, paired_desc  # noqa: E402

HEADER = "## Experiment 11 - Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness"


def mrow_standard(m: dict, first: str, include_splits: bool = True) -> str:
    c = metrics_cells(m)
    cells = [first, f"{m['n']}", f"{m['n_features']:,}"] + c
    return md_row(cells)


def main() -> None:
    data = json.loads((RES / "exp11_task_atlas_results.json").read_text())
    best = data["best"]
    res = data["resolution_curve"]
    res_pairs = data["resolution_paired"]
    gap = data["glasser_gap"]
    nt = data["non_task_blocks"]
    rob = data["robustness_r500"]
    lines = [HEADER, ""]
    lines.append("2027-01-01 · Complete · HCP Young Adult 1200 (n=960 all-7-task; n=954 all-task with diffusion) · Same pre-registered ridge model · Family-batch-grouped headline with subject-unique beside it")
    lines.append("")
    lines.append(
        "**Question.** Experiment 10 reached family-grouped r = 0.6391 with all seven task blocks at Schaefer-200, but 200 parcels also beat Glasser-360 (0.5659). "
        "Why do more Glasser parcels do worse, and can the design go further? Experiment 11 sweeps Schaefer resolutions 100/200/400/600/1000, matches Glasser feature count and alpha grid, "
        "adds structural MRI and diffusion connectivity at the best atlas alone/stacked with leave-one-block-out, and reports 20 random n=500 subject-subset medians beside full-cohort numbers."
    )
    lines.append("")
    lines.append("### Data, design and guardrails")
    lines.append("")
    lines.append(
        "- **Same recipe:** ridge on concatenated per-subject block z-scored features; age, sex and seven task motions as covariates; alpha tuned by inner 4-fold subject-unique CV strictly inside each outer-training fold; fixed alpha grid 0.01–100000; 20 random family-batch-grouped 10-fold splits for the headline and 20 subject-unique 10-fold splits beside it; no leakage."
    )
    lines.append(
        "- **Resolution sweep:** one raw cope map per task per subject reduced onto Schaefer-100/200/400/600/1000; n=960 all-7-task complete; Schaefer-200 reuses the exact Experiment 9 matrix so Experiment 10 reproduces exactly. The public CBIG Schaefer-1000 7-network file has 998 populated labels (labels 533 and 903 are empty); all 998 populated parcels are used."
    )
    lines.append(
        "- **Glasser matched comparison:** same 200 random Glasser parcels across all seven task blocks (1,400 features; primary draw seed 20261231), same 20 family10 splits and same alpha grid; 9 extra parcel draws (seeds 20261231 + 50000·k) as sensitivity."
    )
    lines.append(
        "- **Non-task blocks (n=954):** structural thickness, surface area, T1w/T2w myelin and 17 FreeSurfer subcortical volumes at Schaefer-1000; diffusion connectivity from Rosen & Halgren (2021) individual raw streamline counts (Zenodo 4060485, CC BY 4.0), symmetrised, log1p, strict upper-triangle edges. No individual Schaefer-1000 connectome exists in the open release, so diffusion is native Glasser-360 (64,620 edges) while task/structural blocks are Schaefer-1000. All block models use the same 954 subjects and identical covariates."
    )
    lines.append(
        "- **n=500 robustness:** for every model, 20 random subsets of 500 subjects without replacement from its eligible cohort, each with one family10 and one subject-unique 10-fold design (seed SEED + 1000·k), same ridge recipe."
    )
    lines.append("- **Metrics:** out-of-fold median r with 95% split-design CI, R², MAE, high/low accuracy by formula 50 + degrees(arcsin(r))/π and empirical train-fold median, within 10/15 points; paired split-design comparisons subtract the same split design.")
    lines.append("")

    # Best.
    lines.append("### Headline result")
    lines.append("")
    lines.append(
        f"- **New best:** {best['label']} ({best['populated_parcels']} populated parcels), all-7-task concat ridge, family10 r = **{best['family10_r']['median']:.4f}** "
        f"(95% CI [{best['family10_r']['ci95_low']:.4f}, {best['family10_r']['ci95_high']:.4f}]); subject-unique beside **{best['subject_r']['median']:.4f}** "
        f"(95% CI [{best['subject_r']['ci95_low']:.4f}, {best['subject_r']['ci95_high']:.4f}]), n={best['n']}, {best['n_features']:,} features."
    )
    bs = best["family10_summary"]
    lines.append(
        f"- **New best other metrics (family10):** R² = {bs['r2']['median']:.4f}, MAE = {bs['mae']['median']:.2f}, high/low formula {bs['hi_lo_formula']['median']:.2f}% and empirical {bs['hi_lo_empirical']['median']:.2f}%, "
        f"within 10 points {bs['within_10']['median']:.1f}% and within 15 points {bs['within_15']['median']:.1f}%; splits r≥0.50 = {bs['n_splits_r_ge_050']}/{bs['n_reps']}. "
        f"Improvement over Experiment 10 Schaefer-200: +{best['improvement_vs_previous_best_family10']:.4f} family10 and +{best['improvement_vs_previous_best_subject']:.4f} subject-unique."
    )
    lines.append("")

    # 1. Resolution curve.
    lines.append("### 1. Schaefer resolution sweep (all 7 task blocks, n=960)")
    lines.append("")
    hdr = ["Model", "Populated parcels", "Features", "family10 r", "95% CI", "R²", "MAE", "hi/lo formula", "hi/lo empirical", "within 10", "within 15", "splits ≥0.5", "subject r", "subject 95% CI", "subject R²", "subject MAE"]
    lines.append(md_header(hdr))
    for r in ["schaefer100", "schaefer200", "schaefer400", "schaefer600", "schaefer1000"]:
        d = res[r]
        fc = metrics_cells(d["family10"])
        sc = metrics_cells(d["subject"])
        label = d["label"] + (" (998/1000 populated; 533, 903 empty)" if d["missing_parcel_labels"] else "")
        cells = [label, str(d["populated_parcels"]), f"{d['n_features']:,}"] + fc + sc[:4]
        lines.append(md_row(cells))
    lines.append("")
    lines.append("Paired split-design resolution comparisons (family10; subject in the JSON/site tables):")
    for c in res_pairs["family10"]:
        if c.get("label") in ("Schaefer-200 - Schaefer-100", "Schaefer-400 - Schaefer-200",
                              "Schaefer-600 - Schaefer-400", "Schaefer-1000 - Schaefer-600",
                              "Schaefer-1000 - Schaefer-200"):
            lines.append(f"- **{c['label']}:** {paired_desc(c)}")
    lines.append("")

    # 2. Glasser gap.
    lines.append("### 2. Schaefer vs Glasser — feature count, alpha grid or atlas?")
    lines.append("")
    hdr2 = ["Model", "Features", "family10 r", "95% CI", "R²", "MAE", "hi/lo formula", "hi/lo empirical", "within 10", "within 15", "splits ≥0.5", "subject r", "subject 95% CI", "subject R²", "subject MAE"]
    lines.append(md_header(hdr2))
    for key, label in [("glasser360", "Glasser-360"), ("glasser_matched200", "Glasser-360 matched 200 parcels (draw 0)"),
                       ("schaefer200", "Schaefer-200"), ("schaefer1000", "Schaefer-1000 (best)")]:
        d = gap[key]
        fc = metrics_cells(d["family10"])
        sc = metrics_cells(d["subject"])
        lines.append(md_row([label, f"{d['family10']['n_features']:,}"] + fc + sc[:4]))
    lines.append("")
    sens = gap["matched_sensitivity"]
    extra = sorted(x["r_median"] for x in sens["draws_excluding_primary"])
    lines.append(
        f"- **Matched-sensitivity (9 extra parcel draws, family10):** median {extra[len(extra)//2]:.4f}, range {min(extra):.4f}–{max(extra):.4f}; all 10 draws including primary median {sens['family10_r_median_including_primary']:.4f} "
        f"(range {sens['family10_r_min']:.4f}–{sens['family10_r_max']:.4f}). Every draw stays far below Schaefer-200 ({gap['schaefer200']['family10']['summary']['r']['median']:.4f})."
    )
    lines.append("")
    lines.append("Paired split-design comparisons:")
    for cv in ["family10", "subject"]:
        for c in gap["paired"][cv]:
            lines.append(f"- **{cv} {c['label']}:** {paired_desc(c)}")
    lines.append("")
    lines.append("Fixed-alpha diagnostic (no inner tuning; same 20 family10 splits):")
    lines.append("")
    curves = gap["alpha_diag"]["curves"]
    p1 = {float(x["alpha"]): x for x in gap["alpha_diag"]["paired_by_alpha"].get("schaefer200_minus_glasser360", [])}
    p2 = {float(x["alpha"]): x for x in gap["alpha_diag"]["paired_by_alpha"].get("schaefer1000_minus_glasser_matched200", [])}
    lines.append(md_header(["Alpha", "Glasser-360", "Glasser matched200", "Schaefer-200", "Schaefer-1000", "Schaefer-200 − Glasser-360 Δr [CI]", "Schaefer-1000 − matched200 Δr [CI]"]))
    for i in range(len(curves["schaefer200"])):
        a = curves["schaefer200"][i]["alpha"]
        def dtx(c):
            if not c:
                return "n/a"
            ci = c["delta_r_ci95"]
            return f"{c['median_delta_r_b_minus_a']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] ({c['n_reps_b_better']}/20)"
        lines.append(md_row([
            f"{a:g}",
            f"{curves['glasser360'][i]['r_median']:.4f}",
            f"{curves['glasser_matched200'][i]['r_median']:.4f}",
            f"{curves['schaefer200'][i]['r_median']:.4f}",
            f"{curves['schaefer1000'][i]['r_median']:.4f}",
            dtx(p1.get(float(a))), dtx(p2.get(float(a))),
        ]))
    lines.append("")
    lines.append(
        "- **Tuned alpha distributions (family10 full runs):** "
        + "; ".join(
            f"{label}: median {src['median']:g}, mode {src['most_common']:g} ({src['most_common_fraction']*100:.1f}% of folds)"
            for label, src in [
                ("Glasser-360", gap["glasser360"]["alpha_summary"]["family10"]),
                ("Glasser matched200", gap["glasser_matched200"]["alpha_summary"]["family10"]),
                ("Schaefer-200", res["schaefer200"]["alpha_summary"]["family10"]),
                ("Schaefer-1000", res["schaefer1000"]["alpha_summary"]["family10"]),
            ] if src
        )
        + "."
    )
    lines.append(f"- **Conclusion:** {gap['conclusion']}")
    lines.append("")

    # 3. Blocks.
    lines.append("### 3. Non-task blocks at the best atlas (Schaefer-1000 task/structural; diffusion Glasser-360 native; n=954)")
    lines.append("")
    lines.append(
        "All 19 models use the same 954 subjects with matched diffusion and identical covariates. Diffusion is native Glasser-360 (64,620 edges) because no individual Schaefer-1000 connectome exists in the public release; it contributes about 9× the standardized variance of the seven task blocks (6,986 features) in naive concatenated ridge. "
        "`lobo_diffusion` is the same block set as `task_plus_struct`."
    )
    lines.append("")
    for cv, title in [("family10", "Family-batch-grouped headline (family10)"), ("subject", "Subject-unique beside")]:
        lines.append(f"**{title}**")
        lines.append("")
        hdr_b = ["Model", "Features", "r", "95% CI", "R²", "MAE", "hi/lo formula", "hi/lo empirical", "within 10", "within 15", "splits ≥0.5"]
        lines.append(md_header(hdr_b))
        for key in nt["labels"]:
            d = nt[cv][key]
            c = metrics_cells(d)
            lines.append(md_row([nt["labels"][key], f"{d['n_features']:,}"] + c))
        lines.append("")
    lines.append("Paired comparisons vs task stack and leave-one-block-out:")
    for cv in ["family10", "subject"]:
        for c in nt["paired_vs_task_stack"][cv]:
            if c["b"].startswith("task_plus_") or c["b"] in ("struct_all", "diffusion"):
                lines.append(f"- **{cv} {c['label']}:** {paired_desc(c)}")
        for c in nt["paired_leave_one_block_out"][cv]:
            lines.append(f"- **{cv} {c['label']}:** {paired_desc(c)}")
    lines.append("")
    lines.append(
        "- **Reading:** structural blocks are individually weak and structural-only is below the task stack; adding structural blocks to the task stack gives little or no gain (paired intervals show the uncertainty). "
        "Diffusion alone reaches about 0.32, but adding 64,620 diffusion edges to 6,986 task features lowers r to about 0.48–0.49 under the pre-registered equal-feature concatenated ridge — a dilution/regularisation cost of naive stacking, not evidence that diffusion has no signal. No block was dropped to improve the headline."
    )
    lines.append("")

    # 4. Robustness.
    lines.append("### 4. Robustness — 20 random n=500 subject subsets beside the full-cohort number")
    lines.append("")
    lines.append(
        "Each model has 20 random subsets of 500 subjects without replacement, each with one family10 and one subject-unique 10-fold design (seed SEED + 1000·k). "
        "The table shows full-cohort r and the median over subsets with its 2.5th–97.5th percentile interval, plus subset R², MAE, high/low accuracy and within-10/15 medians. "
        "The subset median is a robustness summary, not a replacement for the full-cohort estimate."
    )
    lines.append("")
    hdr4 = ["Model", "Group", "n full", "Full family10 r [95% CI]", "n=500 median r [2.5–97.5]", "r500 R²", "r500 MAE",
            "r500 hi/lo formula", "r500 hi/lo empirical", "r500 within 10", "r500 within 15", "Full subject r", "n=500 subject median r [2.5–97.5]"]
    lines.append(md_header(hdr4))
    for k in rob["order"]:
        m = rob["models"][k]
        ff, fs = m["full_family10"], m["full_subject"]
        f10, s10 = m["family10"], m["subject"]
        lines.append(md_row([
            m["label"], m["group"], str(ff["n"]),
            f"{ff['r_median']:.4f} [{ff['r_ci95'][0]:.4f}, {ff['r_ci95'][1]:.4f}]",
            f"{f10['r_median']:.4f} [{f10['r_percentile_2_5']:.4f}, {f10['r_percentile_97_5']:.4f}]",
            f"{f10['r2_median']:.4f}", f"{f10['mae_median']:.2f}",
            f"{f10['hi_lo_formula_median']:.2f}%", f"{f10['hi_lo_empirical_median']:.2f}%",
            f"{f10['within_10_median']:.1f}%", f"{f10['within_15_median']:.1f}%",
            f"{fs['r_median']:.4f}",
            f"{s10['r_median']:.4f} [{s10['r_percentile_2_5']:.4f}, {s10['r_percentile_97_5']:.4f}]",
        ]))
    lines.append("")
    if rob.get("missing"):
        lines.append(f"- **Missing robustness files:** {', '.join(rob['missing'])}")
        lines.append("")
    if rob.get("not_run_optional_lobo"):
        lines.append("- Leave-one-block-out models have full-cohort numbers in section 3; the n=500 robustness table covers the headline resolution/Glasser models and the main block models.")
        lines.append("")

    # 5. Caveats.
    lines.append("### What remains unconfirmed")
    lines.append("")
    lines.append("- **Exact anatomy of the atlas gap:** matching feature count and alpha grid rules out those two explanations, but this experiment does not prove which Schaefer parcel geometry or boundary property causes the advantage. The 600-parcel dip and 1000-parcel recovery are empirical and need independent replication.")
    lines.append("- **Diffusion at Schaefer-1000:** no individual Schaefer-1000 diffusion connectome exists in the open HCP release; the diffusion block is native Glasser-360. A Schaefer-1000 connectome, block-weighted/regularised stacking (per-block alpha or NNLS), or network-level diffusion summary could change the diffusion result and remains untested.")
    lines.append("- **Diffusion dilution:** the drop when adding 64,620 diffusion edges to 6,986 task features is a property of naive equal-feature concatenated ridge here; a block-weighted stack was not run in Experiment 11 and is not claimed.")
    lines.append("- **Schaefer-1000 release quirk:** labels 533 and 903 are empty in the public 7-network dlabel, so the best model uses 998 populated parcels, not 1000. Whether other label sets or medial-wall rules change the result is unconfirmed.")
    lines.append("- **External/generalisation:** all numbers are HCP Young Adult single-cohort out-of-fold estimates; n=500 subset medians are resampling diagnostics, not external replication. Family identifiers remain restricted, so exact leave-one-family-out is unavailable and public family-disjoint batches are used.")
    lines.append("- **Multiple comparisons:** the resolution sweep and block models are exploratory families; paired intervals are split-design intervals, not multiplicity-adjusted confirmatory tests.")
    lines.append("")

    # Queue update.
    lines.append("## Queue update after Experiment 11 (task/atlas sweep)")
    lines.append("")
    lines.append(
        f"- **Experiment 11 — Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness (complete).** New best family-grouped all-7-task concat ridge at Schaefer-1000 (998 populated parcels): "
        f"r = {best['family10_r']['median']:.4f} (95% CI [{best['family10_r']['ci95_low']:.4f}, {best['family10_r']['ci95_high']:.4f}]; subject-unique {best['subject_r']['median']:.4f}) on n=960; "
        f"+{best['improvement_vs_previous_best_family10']:.4f} over Experiment 10 Schaefer-200 (0.6391). Resolution family10 curve: 100 {res['schaefer100']['family10']['summary']['r']['median']:.4f}, 200 {res['schaefer200']['family10']['summary']['r']['median']:.4f}, 400 {res['schaefer400']['family10']['summary']['r']['median']:.4f}, 600 {res['schaefer600']['family10']['summary']['r']['median']:.4f}, 1000 {res['schaefer1000']['family10']['summary']['r']['median']:.4f}. "
        f"Glasser gap: Glasser-360 {gap['glasser360']['family10']['summary']['r']['median']:.4f}, matched 200 parcels {gap['glasser_matched200']['family10']['summary']['r']['median']:.4f}, Schaefer-200 {gap['schaefer200']['family10']['summary']['r']['median']:.4f}; same alpha grid and fixed-alpha curves leave a 0.049–0.079 gap at the best fixed alpha (Glasser-360 0.5903, matched200 0.5695, Schaefer-200 0.6391, Schaefer-1000 0.6486), so the main gap is atlas/parcel geometry rather than feature count or the grid; per-fold alpha tuning adds about 0.024 for Glasser-360. "
        f"Blocks n=954: task baseline {nt['family10']['task_stack']['summary']['r']['median']:.4f}, task + structural {nt['family10']['task_plus_struct']['summary']['r']['median']:.4f}, task + structural + diffusion {nt['family10']['task_plus_all_non_task']['summary']['r']['median']:.4f} (diffusion native Glasser-360 64,620 edges; naive concat dilution). "
        "20× n=500 subset medians reported beside every full number. Schaefer-1000 has two empty labels (533, 903); 998 populated parcels used. Results on site and notebook."
    )
    lines.append("- **Unconfirmed:** exact anatomical cause of the atlas gap; diffusion connectivity at Schaefer-1000 (no individual open connectome); block-weighted stacking/diffusion feature engineering; independent-cohort replication; exact leave-one-family-out (restricted family IDs).")
    lines.append("- **Experiment 6 - Better graph features** remains queued on ABIDE. Next for HCP/task: block-weighted or regularised diffusion stacks, other parcellations (e.g. Tian S2), external replication, secondary NIH Toolbox composites.")
    lines.append("")

    text = "\n".join(lines)
    nb = NB.read_text() if NB.exists() else ""
    marker = "\n" + HEADER
    pos = nb.find(marker)
    if pos != -1:
        nb = nb[:pos].rstrip() + "\n"
    nb = nb.rstrip() + "\n\n" + text
    NB.write_text(nb)
    print("updated", NB, "bytes", len(nb), "lines", nb.count("\n"))


if __name__ == "__main__":
    main()
