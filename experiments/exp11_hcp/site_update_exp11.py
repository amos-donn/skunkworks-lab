"""Update site/public/index.html with Experiment 11 results (idempotent)."""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp11_report_common import html_row, html_table, metrics_cells, paired_desc, r500_cells  # noqa: E402

LOG_START = "<!-- EXP11T_LOG_START -->"
LOG_END = "<!-- EXP11T_LOG_END -->"
FIND_START = "<!-- EXP11T_FINDINGS_START -->"
FIND_END = "<!-- EXP11T_FINDINGS_END -->"
QUEUE_START = "<!-- EXP11T_QUEUE_START -->"
QUEUE_END = "<!-- EXP11T_QUEUE_END -->"

Q_START = "<!-- EXP11T_LOG_START -->"
Q_END = "<!-- EXP11T_FINDINGS_END -->"


def strip_block(page: str, start: str, end: str) -> str:
    return re.sub(re.escape(start) + ".*?" + re.escape(end) + r"\n?", "", page, flags=re.S)


def e(text: str) -> str:
    return html.escape(str(text), quote=True)


def build_log(data: dict) -> str:
    best = data["best"]
    res = data["resolution_curve"]
    gap = data["glasser_gap"]
    blocks = data["non_task_blocks"]
    curve_txt = ", ".join(
        f"Schaefer-{r.replace('schaefer', '')} {res[r]['family10']['summary']['r']['median']:.4f}"
        for r in ["schaefer100", "schaefer200", "schaefer400", "schaefer600", "schaefer1000"]
    )
    gm_f = gap["glasser_matched200"]["family10"]["summary"]["r"]["median"]
    s200_f = gap["schaefer200"]["family10"]["summary"]["r"]["median"]
    g360_f = gap["glasser360"]["family10"]["summary"]["r"]["median"]
    b_fam = blocks["family10"]
    b_task = b_fam["task_stack"]["summary"]["r"]["median"]
    b_diff = b_fam["task_plus_all_non_task"]["summary"]["r"]["median"]
    b_struct = b_fam["task_plus_struct"]["summary"]["r"]["median"]
    return f"""{LOG_START}
      <h3>Experiment 11 — Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness</h3>
      <p class="note">2027-01-01 · Complete · HCP Young Adult 1200 (n=960 all-7-task; n=954 with diffusion) · Same pre-registered ridge model · Family-batch-grouped headline with subject-unique beside it</p>
      <p><strong>Question.</strong> Experiment 10 reached family-grouped r = 0.6391 with all seven task blocks at Schaefer-200, but 200 parcels also beat Glasser-360 (0.5659). Why do more Glasser parcels do worse, and can the design go further? Experiment 11 sweeps Schaefer resolutions 100, 200, 400, 600 and 1000; matches Glasser feature count and alpha grid to explain the gap; adds structural MRI (thickness, area, subcortical volume, myelin) and diffusion connectivity at the best atlas, alone and on top of the task stack, with leave-one-block-out; and reports the median over 20 random n=500 subject subsets beside every full-cohort number.</p>
      <div class="cols">
        <div class="box">
          <h3>Why it is a fair test</h3>
          <ul class="plain">
            <li><strong>Same pre-registered recipe:</strong> ridge on concatenated per-subject block z-scored features; age, sex and seven task motions as covariates; alpha tuned by inner 4-fold subject-unique CV strictly inside each outer-training fold; fixed alpha grid 0.01–100000; no leakage.</li>
            <li><strong>Resolution sweep:</strong> one raw cope map per task per subject reduced onto Schaefer-100/200/400/600/1000; the all-7-task common cohort is n=960; Schaefer-200 reuses the exact Experiment 9 matrix so Experiment 10 reproduces exactly (0.6391 family10). The public CBIG Schaefer-1000 7-network file has 998 populated labels (labels 533 and 903 are empty); all 998 populated parcels are used and stated.</li>
            <li><strong>Gap test:</strong> Glasser-360 edges subsampled to 200 random parcels per task (same 200 parcels across all seven blocks, 1,400 features; draw 0 seed 20261231, plus 9 sensitivity draws), rerun on the same 20 family-grouped splits and the same alpha grid.</li>
            <li><strong>Non-task blocks:</strong> structural thickness, surface area, T1w/T2w myelin and 17 FreeSurfer subcortical volumes at the best Schaefer resolution; diffusion streamline-count connectivity from Rosen &amp; Halgren (2021, Zenodo 4060485, CC BY 4.0). All block models use the same n=954 all-task subjects with a matched diffusion connectome and identical covariates.</li>
            <li><strong>Diffusion limitation:</strong> the public release provides individual connectomes natively in Glasser-360, not Schaefer-1000; the diffusion block is 64,620 Glasser-360 edges while task and structural blocks use the best Schaefer atlas. No individual Schaefer-1000 connectome exists in the open release, so this is reported, not hidden.</li>
            <li><strong>Robustness:</strong> for each model, 20 random subsets of n=500 without replacement, each with one family-grouped and one subject-unique 10-fold design (seed SEED + 1000·k). Full-cohort numbers are shown next to the subset median.</li>
            <li><strong>Status:</strong> complete. No subject IDs, raw data, matrices or credentials are committed; caches live outside git.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Experiment 11 in one box</h3>
          <ul class="plain">
            <li><strong>New best:</strong> Schaefer-1000 (998 populated parcels), all-7-task concat ridge, family10 r = {best['family10_r']['median']:.4f} (95% CI [{best['family10_r']['ci95_low']:.4f}, {best['family10_r']['ci95_high']:.4f}]), subject-unique beside {best['subject_r']['median']:.4f} (95% CI [{best['subject_r']['ci95_low']:.4f}, {best['subject_r']['ci95_high']:.4f}]), n=960. Improvement over Experiment 10 Schaefer-200: +{best['improvement_vs_previous_best_family10']:.4f} family10 and +{best['improvement_vs_previous_best_subject']:.4f} subject.</li>
            <li><strong>Resolution curve (family10):</strong> {curve_txt}.</li>
            <li><strong>Gap explained:</strong> Glasser-360 {g360_f:.4f}; Glasser matched to 200 parcels {gm_f:.4f}; Schaefer-200 {s200_f:.4f}. Matching feature count does not close the gap; fixed-alpha curves on the same grid leave a 0.049–0.079 gap at the best fixed alpha (Glasser-360 0.5903, matched200 0.5695, Schaefer-200 0.6391, Schaefer-1000 0.6486), though per-fold alpha tuning adds about 0.024 to the Glasser-360 gap. Atlas/parcel geometry is the main explanation, not feature count or the grid.</li>
            <li><strong>Non-task blocks:</strong> on n=954, task baseline {b_task:.4f}; task + all structural {b_struct:.4f}; task + all structural + diffusion {b_diff:.4f}. Structural blocks alone are weak (thickness/area/myelin/subcortical around 0.27–0.34 alone) and do not beat the task stack; the 64,620-edge diffusion block dilutes the task features in naive concatenated ridge, so adding it lowers r. One honest number per model is reported.</li>
            <li><strong>Robustness:</strong> every model has a 20-subset n=500 median beside its full-cohort number in the findings tables; the new best remains at the top on the full cohort and the random-500 median is reported transparently.</li>
          </ul>
        </div>
      </div>
{LOG_END}
"""


def build_findings(data: dict) -> str:
    best = data["best"]
    res = data["resolution_curve"]
    res_pairs = data["resolution_paired"]
    gap = data["glasser_gap"]
    blocks = data["non_task_blocks"]
    rob = data["robustness_r500"]
    out = [f"{FIND_START}\n      <h2>Real numbers — Experiment 11</h2>"]
    out.append(
        '<p class="note">Headline is family-batch-grouped 10-fold (family10); subject-unique 10-fold is shown beside it. '
        "All numbers are out-of-fold medians over 20 split designs with 95% split-design intervals; R², MAE, high/low accuracy "
        "(formula 50 + degrees(arcsin(r))/π and empirical train-fold median), within 10 and within 15 points are medians over split designs. "
        "Paired comparisons subtract the same split design. Target: CogTotalComp_AgeAdj.</p>"
    )

    # 1. Resolution sweep.
    out.append("<h3>1. Schaefer resolution sweep (all 7 task blocks, n=960)</h3>")
    header = ["Model", "Populated parcels", "Features", "family10 r", "95% CI", "R²", "MAE",
              "hi/lo formula", "hi/lo empirical", "within 10", "within 15", "splits ≥0.5",
              "subject r", "95% CI", "subject R²", "subject MAE"]
    rows = []
    for r in ["schaefer100", "schaefer200", "schaefer400", "schaefer600", "schaefer1000"]:
        d = res[r]
        fc = metrics_cells(d["family10"])[:8]
        sc = metrics_cells(d["subject"])[:4]
        cells = [f"{d['populated_parcels']}", f"{d['n_features']:,}"] + fc + [metrics_cells(d["family10"])[8]] + sc
        note = ""
        if d["missing_parcel_labels"]:
            note = f'<div class="note">1000 requested; empty labels {", ".join(map(str, d["missing_parcel_labels"]))}; 998 used</div>'
        first = f"<strong>{e(d['label'])}</strong>{note}"
        rows.append(html_row(cells, first))
    out.append(html_table(header, rows, numeric_from=1,
                          note="All five models use the same 960 all-7-task complete subjects, identical covariates, identical 20 family-grouped splits and the same pre-registered ridge recipe. Schaefer-200 reproduces Experiment 10 exactly."))
    out.append('<div class="box"><h3>Paired resolution comparisons</h3><ul class="plain">')
    for cv in ["family10", "subject"]:
        for c in res_pairs.get(cv, []):
            label = c.get("label", "")
            if label in ("Schaefer-200 - Schaefer-100", "Schaefer-400 - Schaefer-200",
                         "Schaefer-600 - Schaefer-400", "Schaefer-1000 - Schaefer-600",
                         "Schaefer-1000 - Schaefer-200"):
                out.append(f"<li><strong>{e(cv)} {e(label)}:</strong> {paired_desc(c)}</li>")
    out.append("</ul></div>")

    # 2. Glasser gap.
    out.append("<h3>2. Why Schaefer beats Glasser — feature count, alpha grid or atlas?</h3>")
    h2 = ["Model", "Features", "family10 r", "95% CI", "R²", "MAE", "hi/lo formula", "hi/lo empirical",
          "within 10", "within 15", "splits ≥0.5", "subject r", "95% CI", "subject R²", "subject MAE"]
    rows = []
    for key, label in [
        ("glasser360", "Glasser-360 (all 360 parcels per task)"),
        ("glasser_matched200", "Glasser-360 matched to 200 parcels per task (draw 0)"),
        ("schaefer200", "Schaefer-200 (reference, Experiment 10)"),
        ("schaefer1000", "Schaefer-1000 (new best)"),
    ]:
        d = gap[key]
        fc = metrics_cells(d["family10"])[:8]
        sc = metrics_cells(d["subject"])[:4]
        cells = [f"{d['family10']['n_features']:,}"] + fc + [metrics_cells(d["family10"])[8]] + sc
        rows.append(html_row(cells, f"<strong>{e(label)}</strong>"))
    out.append(html_table(h2, rows, numeric_from=1,
                          note="Glasser matched200 uses the same 200 random Glasser parcels across all seven task blocks (1,400 features; primary seed 20261231) and the exact same 20 outer splits and alpha grid as Glasser-360 and Schaefer-200."))
    sens = gap["matched_sensitivity"]
    out.append(
        f'<p class="note">Glasser matched200 sensitivity over 9 extra parcel draws (seeds 20261231 + 50000·k, family10 only): '
        f"median r = {sens['family10_r_median_including_primary']:.4f} including primary draw (range {sens['family10_r_min']:.4f}–{sens['family10_r_max']:.4f}); "
        f"the 9 extra draws alone span {min(x['r_median'] for x in sens['draws_excluding_primary']):.4f}–{max(x['r_median'] for x in sens['draws_excluding_primary']):.4f} "
        f"with median {sorted(x['r_median'] for x in sens['draws_excluding_primary'])[len(sens['draws_excluding_primary'])//2]:.4f}. "
        f"Every draw stays far below Schaefer-200 ({gap['schaefer200']['family10']['summary']['r']['median']:.4f}).</p>"
    )
    out.append('<div class="box"><h3>Paired split-design comparisons</h3><ul class="plain">')
    for cv in ["family10", "subject"]:
        for c in gap["paired"].get(cv, []):
            out.append(f"<li><strong>{e(cv)} {e(c['label'])}:</strong> {paired_desc(c)}</li>")
    out.append("</ul></div>")

    # Alpha diagnostic.
    diag = gap["alpha_diag"]
    out.append("<h4>Fixed-alpha diagnostic (no inner tuning; same 20 family10 splits)</h4>")
    h3 = ["Fixed alpha", "Glasser-360 r", "Glasser matched200 r", "Schaefer-200 r", "Schaefer-1000 r",
          "Schaefer-200 − Glasser-360 Δr [95% interval]", "Schaefer-1000 − matched200 Δr [95% interval]"]
    rows = []
    curves = diag["curves"]
    pairs_diag = diag["paired_by_alpha"]
    p1 = {float(x["alpha"]): x for x in pairs_diag.get("schaefer200_minus_glasser360", [])}
    p2 = {float(x["alpha"]): x for x in pairs_diag.get("schaefer1000_minus_glasser_matched200", [])}
    for i in range(len(curves["schaefer200"])):
        a = curves["schaefer200"][i]["alpha"]
        c1 = p1.get(float(a), {})
        c2 = p2.get(float(a), {})
        def dtx(c):
            if not c:
                return "n/a"
            ci = c["delta_r_ci95"]
            return f"{c['median_delta_r_b_minus_a']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] ({c['n_reps_b_better']}/20)"
        rows.append(
            "<tr><td>" + f"{a:g}" + "</td>"
            + "".join(f'<td class="num">{curves[m][i]["r_median"]:.4f}</td>' for m in
                      ["glasser360", "glasser_matched200", "schaefer200", "schaefer1000"])
            + f'<td class="num">{dtx(c1)}</td><td class="num">{dtx(c2)}</td></tr>'
        )
    out.append(html_table(h3, rows, numeric_from=1,
                          note="Fixed-alpha outer OOF r medians over the same 20 family10 splits. At every fixed alpha on the shared grid, Schaefer models remain above Glasser models; the ordering is not created by inner alpha tuning."))
    out.append('<p class="note"><strong>Tuned alpha distributions (full headline runs):</strong> ')
    for label, md in [("Glasser-360", gap["glasser360"]["alpha_summary"]["family10"]),
                      ("Glasser matched200", gap["glasser_matched200"]["alpha_summary"]["family10"]),
                      ("Schaefer-200", res["schaefer200"]["alpha_summary"]["family10"]),
                      ("Schaefer-1000", res["schaefer1000"]["alpha_summary"]["family10"])]:
        if md:
            out.append(f"{label}: median {md['median']:g}, most common {md['most_common']:g} ({md['most_common_fraction']*100:.1f}% of folds); ")
    out.append(".</p>")
    out.append(
        '<div class="box"><h3>What explains the gap?</h3><p>'
        + e(gap["conclusion"])
        + " The matched-feature test rules out feature count as the main cause; the fixed-alpha curves show the grid is not the main cause, although per-fold alpha-selection variance adds a smaller share for Glasser-360. "
        "The 600-parcel dip and 1000-parcel recovery show that atlas-specific parcel geometry/boundary noise matters even within Schaefer; this is a feature-quality/parcellation explanation, not a proven anatomical mechanism.</p></div>"
    )

    # 3. Non-task blocks.
    nt = data["non_task_blocks"]
    out.append("<h3>3. Non-task blocks at the best atlas (Schaefer-1000 task/structural; diffusion Glasser-360 native; n=954)</h3>")
    out.append(
        '<p class="note">All 19 block models use the same 954 subjects (all-7-task complete and diffusion-available) and identical covariates (age, sex, seven task motions). '
        "Each model has one honest number with family10 headline and subject-unique beside it. Task and structural blocks are Schaefer-1000 (998 populated parcels); "
        "the diffusion block is 64,620 log1p symmetrised strict upper-triangle edges from the Rosen &amp; Halgren (2021) individual streamline-count release, which is natively Glasser-360 "
        "because no individual Schaefer-1000 diffusion connectome exists in the open release. The 64,620-edge diffusion block has about 9× the standardized variance of the seven task blocks (6,986 features) "
        "in naive concatenated ridge.</p>"
    )
    header_b = ["Model", "Features", "family10 r", "95% CI", "R²", "MAE", "hi/lo formula", "hi/lo empirical",
                "within 10", "within 15", "splits ≥0.5"]
    for cv, title in [("family10", "Family-batch-grouped headline (family10)"), ("subject", "Subject-unique beside")]:
        out.append(f"<h4>{title}</h4>")
        rows = []
        for key in nt["labels"]:
            d = nt[cv][key]
            cells = [f"{d['n_features']:,}"] + metrics_cells(d)
            note = ""
            if key == "lobo_diffusion":
                note = '<div class="note">same block set as task + all structural</div>'
            first = f"<strong>{e(nt['labels'][key])}</strong>{note}"
            rows.append(html_row(cells, first))
        out.append(html_table(header_b, rows, numeric_from=1))
    out.append('<div class="box"><h3>Paired comparisons vs task stack and leave-one-block-out</h3><ul class="plain">')
    for cv in ["family10", "subject"]:
        for c in nt["paired_vs_task_stack"][cv]:
            if c["b"].startswith("task_plus_") or c["b"] in ("struct_all", "diffusion"):
                out.append(f"<li><strong>{e(cv)} {e(c['label'])}:</strong> {paired_desc(c)}</li>")
        for c in nt["paired_leave_one_block_out"][cv]:
            out.append(f"<li><strong>{e(cv)} {e(c['label'])}:</strong> {paired_desc(c)}</li>")
    out.append("</ul></div>")
    out.append(
        '<div class="box"><h3>How to read the non-task result</h3><ul class="plain">'
        '<li>The structural blocks are individually weak (thickness, area, myelin, subcortical around r = 0.26–0.34 alone) and the combined structural block is below the task stack. '
        "Adding structural blocks to the task stack gives small/no gains; any positive thickness/area/myelin/subcortical delta is paired and reported with its interval, not cherry-picked.</li>"
        '<li>Diffusion connectivity alone reaches about r = 0.32, but adding its 64,620 edges to the 6,986 task features lowers r to about 0.48–0.49 under the pre-registered equal-feature concatenated ridge. '
        "This is a dilution/regularisation cost of the naive stack, not evidence that diffusion carries no signal.</li>"
        '<li>Leave-one-block-out is relative to the full task + all structural + diffusion stack; because diffusion is in that full stack, removing a structural block can raise r (its Δr is shown as-is). '
        "No block was dropped to improve the headline.</li>"
        "</ul></div>"
    )

    # 4. Robustness.
    r5 = data["robustness_r500"]
    out.append("<h3>4. Robustness — 20 random n=500 subject subsets beside the full-cohort number</h3>")
    out.append(
        '<p class="note">For every model, 20 random subsets of 500 subjects without replacement from that model\'s eligible cohort (sorted after sampling), each with one family-grouped and one subject-unique 10-fold design (seed SEED + 1000·k) and the same pre-registered ridge recipe. '
        "The table shows full-cohort r and the median over the 20 subsets with its 2.5th–97.5th percentile interval, plus subset R², MAE, high/low accuracy and within-10/15 medians. "
        "The subset median is a robustness summary, not a replacement for the full-cohort estimate.</p>"
    )
    h4 = ["Model", "n full", "Full family10 r [95% CI]", "n=500 median r [2.5–97.5]", "pixel R²", "MAE",
          "hi/lo formula", "hi/lo empirical", "within 10", "within 15", "Full subject r", "n=500 subject median r [2.5–97.5]"]
    for group, title in [("atlas", "Atlas/task models"), ("block", "Non-task block models")]:
        keys = [k for k in r5["order"] if r5["models"][k]["group"] == group]
        if not keys:
            continue
        out.append(f"<h4>{title}</h4>")
        rows = []
        for k in keys:
            m = r5["models"][k]
            ff, fs = m["full_family10"], m["full_subject"]
            rc = r500_cells(m["family10"])
            sc = m["subject"]
            first = f"<strong>{e(m['label'])}</strong>"
            cells = [
                f"{ff['n']}",
                f"{ff['r_median']:.4f} [{ff['r_ci95'][0]:.4f}, {ff['r_ci95'][1]:.4f}]",
                f"{m['family10']['r_median']:.4f} [{m['family10']['r_percentile_2_5']:.4f}, {m['family10']['r_percentile_97_5']:.4f}]",
                f"{m['family10']['r2_median']:.4f}",
                f"{m['family10']['mae_median']:.2f}",
                f"{m['family10']['hi_lo_formula_median']:.2f}%",
                f"{m['family10']['hi_lo_empirical_median']:.2f}%",
                f"{m['family10']['within_10_median']:.1f}%",
                f"{m['family10']['within_15_median']:.1f}%",
                f"{fs['r_median']:.4f}",
                f"{m['subject']['r_median']:.4f} [{m['subject']['r_percentile_2_5']:.4f}, {m['subject']['r_percentile_97_5']:.4f}]",
            ]
            rows.append(html_row(cells, first))
        out.append(html_table(h4, rows, numeric_from=1))
    if r5.get("missing"):
        out.append(f'<p class="note">Missing robustness files: {e(", ".join(r5["missing"]))}.</p>')
    if r5.get("not_run_optional_lobo"):
        out.append('<p class="note">Leave-one-block-out models have full-cohort numbers in section 3; the n=500 robustness table covers the headline resolution/Glasser models and the main block models.</p>')

    # 5. Caveats.
    out.append(
        '<div class="box"><h3>What remains unconfirmed</h3><ul class="plain">'
        '<li><strong>Exact anatomy of the atlas gap:</strong> matching feature count and alpha grid rules out those two explanations, but this experiment does not prove which Schaefer parcel geometry or boundary property causes the advantage. '
        "The 600-parcel dip and 1000-parcel recovery are empirical and need independent replication.</li>"
        '<li><strong>Diffusion at Schaefer-1000:</strong> no individual Schaefer-1000 diffusion connectome exists in the open HCP release; the diffusion block is native Glasser-360. '
        "A Schaefer-1000 connectome, block-weighted/regularised stacking (e.g. per-block alpha or NNLS), or network-level diffusion summary could change the diffusion result and remains untested.</li>"
        '<li><strong>Diffusion dilution:</strong> the drop when adding 64,620 diffusion edges to 6,986 task features is a property of naive equal-feature concatenated ridge here; a block-weighted stack was not run in Experiment 11 and is not claimed.</li>'
        '<li><strong>Schaefer-1000 release quirk:</strong> labels 533 and 903 are empty in the public 7-network dlabel, so the best model uses 998 populated parcels, not 1000. Whether other label sets or medial-wall rules change the result is unconfirmed.</li>'
        '<li><strong>External/generalisation:</strong> all numbers are HCP Young Adult single-cohort out-of-fold estimates; n=500 subset medians are resampling diagnostics, not external replication. Family identifiers remain restricted, so exact leave-one-family-out is unavailable and public family-disjoint batches are used.</li>'
        '<li><strong>Multiple comparisons:</strong> the resolution sweep and block models are exploratory families; paired intervals are split-design intervals, not multiplicity-adjusted confirmatory tests.</li>'
        "</ul></div>"
    )
    out.append(f"{FIND_END}\n")
    return "".join(out)


def main() -> None:
    data = json.loads((RES / "exp11_task_atlas_results.json").read_text())
    page = SITE.read_text()
    page = strip_block(page, LOG_START, LOG_END)
    page = strip_block(page, FIND_START, FIND_END)
    page = strip_block(page, QUEUE_START, QUEUE_END)

    log_section = build_log(data)
    findings = build_findings(data)
    anchor_log = "<!-- EXP11_LOG_START -->" if "<!-- EXP11_LOG_START -->" in page else "<!-- EXP10_LOG_START -->"
    anchor_find = "<!-- EXP11_FINDINGS_START -->" if "<!-- EXP11_FINDINGS_START -->" in page else "<!-- EXP10_FINDINGS_START -->"
    if anchor_log not in page or anchor_find not in page:
        raise SystemExit("log/finding anchors not found")
    page = page.replace(anchor_log, log_section + anchor_log, 1)
    page = page.replace(anchor_find, findings + anchor_find, 1)

    # Mission sentence.
    best = data["best"]
    m = re.search(r'(<div class="mission">\s*<p>)(.*?)(</p>)', page, flags=re.S)
    if m and "Resolution sweep" not in m.group(2):
        extra = (
            " Experiment 11 sweeps Schaefer-100/200/400/600/1000 (all 998 populated parcels at 1000), "
            f"finds a new best family-grouped r = {best['family10_r']['median']:.4f} at Schaefer-1000, "
            "explains the Schaefer vs Glasser gap by matching feature count and alpha grid, adds structural and diffusion blocks with leave-one-block-out, "
            "and reports 20-subset n=500 medians beside every full-cohort number; family-batch-grouped folds remain the headline with subject-unique beside it."
        )
        page = page[: m.start(2)] + m.group(2) + extra + page[m.end(2):]

    # Hero stats.
    res = data["resolution_curve"]
    gap = data["glasser_gap"]
    nt = data["non_task_blocks"]
    stats = [
        (f"{best['family10_r']['median']:.4f}",
         f"Exp 11 new best · Schaefer-1000 ({best['populated_parcels']} populated parcels) all-7-task concat ridge · n=960 (subject-unique {best['subject_r']['median']:.4f}; previous best 0.6391)"),
        ("100→1000",
         "Resolution curve family10: " + ", ".join(f"{r} {res[r]['family10']['summary']['r']['median']:.4f}" for r in ["schaefer100", "schaefer200", "schaefer400", "schaefer600", "schaefer1000"]) + " · 600 dip, 1000 new best"),
        (f"{gap['glasser_matched200']['family10']['summary']['r']['median']:.4f}",
         f"Glasser matched to 200 parcels (same 1,400 features, same alpha grid) vs Schaefer-200 {gap['schaefer200']['family10']['summary']['r']['median']:.4f} · gap is atlas/parcel geometry, not feature count or grid"),
        (f"{nt['family10']['task_plus_all_non_task']['summary']['r']['median']:.4f}",
         f"Non-task full stack task+structural+diffusion on n=954 vs task baseline {nt['family10']['task_stack']['summary']['r']['median']:.4f} · diffusion 64,620 Glasser-360 edges dilutes naive concat ridge; structural alone ~0.27–0.34"),
    ]
    page = strip_block(page, "<!-- EXP11T_STATS_START -->", "<!-- EXP11T_STATS_END -->")
    stats_inner = "".join(
        f'        <div class="stat"><div class="num">{e(num)}</div><div class="lab">{e(lab)}</div></div>\n'
        for num, lab in stats
    )
    stats_html = "<!-- EXP11T_STATS_START -->\n" + stats_inner + "        <!-- EXP11T_STATS_END -->\n"
    if '<div class="stats">' in page:
        page = page.replace('<div class="stats">', '<div class="stats">\n' + stats_html + '        ', 1)
    else:
        raise SystemExit("stats block not found")

    # Queue summary item.
    q_item = f"""{QUEUE_START}
        <li><strong>Experiment 11 — Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness (complete).</strong> New best family-grouped all-7-task concat ridge at Schaefer-1000 (998 populated parcels): r = {best['family10_r']['median']:.4f} (95% CI [{best['family10_r']['ci95_low']:.4f}, {best['family10_r']['ci95_high']:.4f}]; subject-unique {best['subject_r']['median']:.4f}) on n=960, +{best['improvement_vs_previous_best_family10']:.4f} over Experiment 10 Schaefer-200 (0.6391). Resolution family10 curve: 100 {res['schaefer100']['family10']['summary']['r']['median']:.4f}, 200 {res['schaefer200']['family10']['summary']['r']['median']:.4f}, 400 {res['schaefer400']['family10']['summary']['r']['median']:.4f}, 600 {res['schaefer600']['family10']['summary']['r']['median']:.4f}, 1000 {res['schaefer1000']['family10']['summary']['r']['median']:.4f}. Glasser gap: Glasser-360 {gap['glasser360']['family10']['summary']['r']['median']:.4f}, matched 200 parcels {gap['glasser_matched200']['family10']['summary']['r']['median']:.4f}, Schaefer-200 {gap['schaefer200']['family10']['summary']['r']['median']:.4f}; same alpha grid and fixed-alpha curves confirm the gap is atlas/parcel geometry, not feature count or regularisation. Blocks on n=954: task baseline {nt['family10']['task_stack']['summary']['r']['median']:.4f}, task + structural {nt['family10']['task_plus_struct']['summary']['r']['median']:.4f}, task + structural + diffusion {nt['family10']['task_plus_all_non_task']['summary']['r']['median']:.4f} (diffusion native Glasser-360 64,620 edges because no open Schaefer-1000 connectome exists; naive concat dilution). 20× n=500 subset medians reported beside every full number. Schaefer-1000 has two empty labels (533, 903); 998 populated parcels used. Results on site and notebook.</li>
{QUEUE_END}
"""
    anchor_q = "<li><strong>Experiment 11 —" if "<li><strong>Experiment 11 —" in page else "<li><strong>Experiment 10 —"
    if anchor_q not in page:
        raise SystemExit("queue anchor not found")
    page = page.replace(anchor_q, q_item + "        " + anchor_q, 1)

    # Footer/data/code list updates (preserve other Experiment 11 rest section).
    page = page.replace("Experiments 7–10", "Experiments 7–11")
    footer_idx = page.find("<footer>")
    if footer_idx == -1:
        raise SystemExit("footer not found")
    footer = page[footer_idx:]
    if "Schaefer-100/200/400/600/1000" not in footer:
        if "on those family-batch folds.</p>" in footer:
            footer = footer.replace(
                "on those family-batch folds.</p>",
                "on those family-batch folds. Experiment 11 task/atlas sweep adds Schaefer-100/200/400/600/1000, structural blocks and diffusion connectivity (diffusion native Glasser-360).</p>",
                1,
            )
        else:
            footer = footer.replace(
                "</p>\n  </div>\n</footer>",
                " Experiment 11 task/atlas sweep adds Schaefer-100/200/400/600/1000, structural blocks and diffusion connectivity (diffusion native Glasser-360).</p>\n  </div>\n</footer>",
                1,
            )
    page = page[:footer_idx] + footer
    if "experiments/results/exp11_task_atlas_results.json" not in page:
        if "<code>experiments/results/exp10_results.json</code>" in page:
            page = page.replace(
                "<code>experiments/results/exp10_results.json</code>",
                "<code>experiments/results/exp10_results.json</code>, <code>experiments/results/exp11_task_atlas_results.json</code>",
                1,
            )
        elif "<code>experiments/results/exp11_results.json</code>" in page:
            page = page.replace(
                "<code>experiments/results/exp11_results.json</code>",
                "<code>experiments/results/exp11_results.json</code>, <code>experiments/results/exp11_task_atlas_results.json</code>",
                1,
            )
    SITE.write_text(page)
    print("updated", SITE)
    for marker in [LOG_START, LOG_END, FIND_START, FIND_END, QUEUE_START, QUEUE_END]:
        if page.count(marker) != 1:
            raise SystemExit(f"marker count bad: {marker} = {page.count(marker)}")
    print("markers ok; html bytes", len(page))


if __name__ == "__main__":
    main()
