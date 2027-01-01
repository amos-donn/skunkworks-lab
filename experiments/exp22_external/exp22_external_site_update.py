"""Insert the Experiment 22 external-cohort section into the site."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP22EX_LOG_START -->"
END = "<!-- EXP22EX_LOG_END -->"
MISSION_START = "<!-- EXP22EX_MISSION_START -->"
MISSION_END = "<!-- EXP22EX_MISSION_END -->"
STAT_START = "<!-- EXP22EX_STAT_START -->"
STAT_END = "<!-- EXP22EX_STAT_END -->"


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


def r_ci(m):
    p = m["primary_mean_oof_across_20_repeats"]
    b = m["bootstrap_ci"]["r"]
    return f"{p['r']:.4f} [{b['ci95_low']:.4f}, {b['ci95_high']:.4f}]"


def rep_ci(m):
    r = m["repeats"]["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def build_section(data: dict) -> str:
    da = data["dataset_audit"]
    cc = da["cohort_counts"]
    fr = data["feature_recipe"]
    models = data["models"]
    pt = data["primary_tests"]
    paired = pt["paired_ceiling_minus_stack"]
    v = data["verdict"]
    w = models["hcp_stack_recipe"]["stacks"]["weights_summary"]
    gb = data["site_scanner_breakdown"]["by_group_sensitivity_descriptive"]

    out = [START]
    out.append("<h3>Experiment 22 — External task + rest + IQ cohort (OpenNeuro ds004469)</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · External cohort: ds004469 (n=42; 23 healthy, 19 TLE; one site/scanner) · '
        'Fixed Schaefer-200/1000 parcels · Aggregate-only JSON · HCP record line unchanged at 0.6802</p>'
    )
    out.append(
        "<p><strong>Question.</strong> Find a real external cohort with resting-state fMRI, a working-memory task and "
        "full-scale IQ, stream only what is needed, build Schaefer-200/1000 task scores plus a rest score with the same "
        "ridge recipe and covariates, and run two tests: the within-cohort ceiling and the HCP 0.6802 stack recipe "
        "rebuilt on the new cohort's own folds. Report bootstrap intervals and per-site/scanner breakdown if present. "
        "The HCP record must not change.</p>"
    )

    out.append('<div class="box"><h3>1. Dataset check: ds000030 did not fit; ds004469 was picked</h3>')
    out.append(
        "<p><strong>ds000030 is not Enhanced NKI Rockland.</strong> Its README and title identify it as the "
        "<strong>UCLA Consortium for Neuropsychiatric Phenomics LA5c Study</strong>. Over HTTP it has 272 participants, "
        "268 with rest runs and 268 with the SCAP spatial working-memory task, but no full-scale IQ: "
        "<code>phenotype/wais.tsv</code> has 57 raw subtest/timing columns, and none of the 52 phenotype TSV headers "
        "contains an FSIQ, IQ or full-scale column. It has no derivatives in its S3 bucket (raw NIfTI only). "
        "Enhanced NKI Rockland's full phenotype needs a data use agreement; HCP-Development and HCP-Aging also need an "
        "NDA data use agreement. Those were not downloaded.</p>"
    )
    ch = da["chosen_dataset"]
    out.append(
        f"<p><strong>Chosen: OpenNeuro {e(ch['openneuro_id'])} — {e(ch['name'])}</strong> ({e(ch['license'])}; "
        "no data use agreement). It has resting-state fMRI, one Sternberg working-memory task run and WAIS-IV Global "
        "IQ in <code>participants.tsv</code>. Of 74 participants, 46 have the dataset's rest flag, 62 have the task flag, "
        "60 have IQ, and <strong>42</strong> have nonmissing IQ, age, sex and both dataset usability flags; all 42 have "
        "rest, task, events and sidecar files verified over HTTP. Only resting run, one working-memory run, events and "
        f"phenotype were downloaded ({ch['download_size_gb_rest_task_events_pheno']} GB; raw images stayed in cache and "
        "were removed after feature extraction).</p>"
    )
    out.append(
        table(
            ["Cohort quantity", "Value"],
            [
                ["Participants in participants.tsv", "74"],
                ["Rest flag = 1", "46"],
                ["Task (task_fmri_vw) flag = 1", "62"],
                ["IQ nonmissing", "60"],
                ["Usable with rest + task + IQ + age + sex", f"<strong>{cc['n']}</strong>"],
                ["Group", f"Healthy {cc['group'].get('Healthy', 0)}; TLE patients {cc['group'].get('Patient', 0)}"],
                ["Sex", f"M {cc['sex_M']}; F {cc['sex_F']}"],
                ["Age mean (SD), range", f"{cc['age_mean_sd'][0]} ({cc['age_mean_sd'][1]}), {cc['age_range'][0]}–{cc['age_range'][1]} y"],
                ["WAIS-IV Global IQ mean (SD), range", f"{cc['iq_mean_sd'][0]} ({cc['iq_mean_sd'][1]}), {cc['iq_range'][0]}–{cc['iq_range'][1]}"],
                ["Sites / scanners", f"{cc['n_sites']} site / {cc['n_scanners']} scanner ({e(cc['scanner'])})"],
                ["Derivatives / raw access", "No derivatives; raw BOLD only, streamed from OpenNeuro S3"],
            ],
        )
    )
    out.append("</div>")

    out.append('<div class="box"><h3>2. Fixed-parcel features, recipe and covariates</h3>')
    out.append(
        "<p>Fixed Schaefer-2018 7-network atlases at 200 and 1000 parcels (FSL MNI152 2 mm, nearest-neighbour resampled "
        "to each native EPI grid). Rest score: Schaefer-200 resting FC, 19,900 strict upper-triangle Fisher-z edges after "
        "nuisance regression (intercept, linear/quadratic trend, 6 motion parameters + derivatives) and 0.01–0.08 Hz "
        "bandpass. Task scores: Schaefer-200 and Schaefer-1000 parcel betas for the Sternberg <strong>Retention &gt; "
        "implicit baseline</strong> contrast (Coding/Retention/Test HRF-convolved event regressors, canonical double-gamma "
        "HRF; motion/trend nuisance). Each subject's feature block is z-scored across features before ridge modelling "
        "(same HCP exp11/exp18 recipe). Covariates are age, sex and the run's mean FD (task scores use task-run FD; rest "
        "score uses rest-run FD; the ceiling uses both). The paper's events files do not label digit load, so a load "
        "contrast could not be built.</p>"
    )
    out.append(
        "<p>Raw ds004469 has no shared C-PAC/fMRIPrep derivatives, so a compact raw-BOLD pipeline was used: affine "
        "mutual-information EPI-to-MNI registration, rigid per-volume motion estimation on 2×2×2 block-averaged EPI "
        "(applied to full-resolution volumes), parcel mean time series; no T1w downloaded, no WM/CSF aCompCor, no "
        "slice-timing correction, no spatial smoothing. This differs from HCP minimal preprocessing and UNAM's paper "
        "pipeline; absolute levels may be lower for preprocessing reasons.</p>"
    )
    out.append(
        table(
            ["Feature block", "Features", "Recipe"],
            [
                ["Schaefer-200 task score", "200", "Ridge on Retention &gt; baseline parcel betas, covariates age/sex/task FD"],
                ["Schaefer-1000 task score", "1000", "Ridge on Retention &gt; baseline parcel betas, covariates age/sex/task FD"],
                ["Schaefer-200 rest score", "19,900 edges", "Ridge on resting FC edges, covariates age/sex/rest FD"],
                ["Within-cohort ceiling", "21,100", "Direct ridge on concatenated task200 + task1000 + rest200 features; age/sex/both FD"],
                ["HCP 0.6802 stack recipe", "3 scores", "NNLS weights + free intercept on inner OOF base scores inside each outer-training fold"],
            ],
        )
    )
    cov = fr["parcel_coverage"]
    out.append(
        "<p>Native 33/34-slice EPI slabs do not cover every cortical parcel: rest Sch-200 min "
        f"{cov['rest_min_present']}/200 ({cov['rest_missing_parcel_cells']} missing cell), task Sch-200 min "
        f"{cov['task200_min_present']}/200, task Sch-1000 min {cov['task1000_min_present']}/1000 (mean "
        f"{cov['task1000_mean_present']}). Missing parcels are neutral 0 after within-subject row-z; the one missing/flat "
        "rest parcel series is zero, so its FC edges are 0. No subject was excluded for coverage.</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>3. Two tests that matter</h3>')
    out.append(
        "<p>20 repeated 6-fold subject-unique outer splits (seeds 20270105 + 1000·rep); inner 4-fold subject-unique "
        "alpha tuning strictly inside each outer-training fold; alpha grid 0.01–100000. Primary point = each subject's "
        "mean OOF prediction over the 20 repeats; 95% CI = 1,000 subject-bootstrap resamples (seed 20270106); repeat "
        "median and 2.5–97.5 percentiles across the 20 repeats are also shown.</p>"
    )
    labels = [
        ("within_cohort_ceiling", "Within-cohort ceiling (direct ridge on all 21,100 features)"),
        ("hcp_stack_recipe", "HCP 0.6802 stack recipe rebuilt on external folds (NNLS of 3 base scores)"),
        ("task200", "Base: Schaefer-200 task score"),
        ("task1000", "Base: Schaefer-1000 task score"),
        ("rest200", "Base: Schaefer-200 rest score"),
    ]
    rows = []
    for key, label in labels:
        m = models[key]
        p = m["primary_mean_oof_across_20_repeats"]
        rows.append([
            e(label), r_ci(m), rep_ci(m), f"{p['r2']:.4f}", f"{p['mae']:.3f}",
        ])
    out.append(
        table(["Model", "r [subject-bootstrap 95% CI]", "Repeat median r [2.5–97.5%]", "R²", "MAE (IQ pts)"], rows)
    )
    out.append(
        f"<p><strong>Paired ceiling minus stack:</strong> median per-repeat Δr = {paired['median_delta_r']:+.4f} "
        f"[{paired['ci95_low']:+.4f}, {paired['ci95_high']:+.4f}], {paired['n_reps_ceiling_better']}/20 repeats ceiling "
        f"better; mean-OOF Δr = {paired['delta_r_mean_oof']:+.4f}.</p>"
    )
    out.append(
        "<p><strong>What the two tests mean.</strong> The within-cohort ceiling is the upper reference for these three "
        "available feature blocks (not a universal ceiling). The second test is the HCP 0.6802 stack recipe rebuilt "
        "on the new cohort's own folds: no HCP subject or HCP model weight enters. HCP weights cannot be applied "
        "unchanged because the HCP record stack uses five task scales across seven tasks plus an 86-contrast score and "
        "exact-S3 rest, while ds004469 has one working-memory task and Schaefer-200/1000 only. This is therefore "
        "recipe-level transfer, as requested, not weight-level zero-shot transfer.</p>"
    )
    out.append(
        table(
            ["Stack input", "Median NNLS weight", "Mean", "Fraction positive across folds"],
            [
                ["task200", f"{w['task200']['median']:.4f}", f"{w['task200']['mean']:.4f}", f"{w['fraction_positive']['task200']*100:.1f}%"],
                ["task1000", f"{w['task1000']['median']:.4f}", f"{w['task1000']['mean']:.4f}", f"{w['fraction_positive']['task1000']*100:.1f}%"],
                ["rest200", f"{w['rest200']['median']:.4f}", f"{w['rest200']['mean']:.4f}", f"{w['fraction_positive']['rest200']*100:.1f}%"],
                ["intercept", f"{w['intercept']['median']:.3f}", f"{w['intercept']['mean']:.3f}", "—"],
            ],
        )
    )
    out.append("</div>")

    out.append('<div class="box"><h3>4. Site/scanner and group breakdown</h3>')
    out.append(
        "<p><strong>One site and one scanner:</strong> all 42 usable subjects are from the single UNAM Juriquilla "
        "3T Philips Achieva scanner. No multi-site or multi-scanner breakdown exists. Group-stratified correlations "
        "below are descriptive only (n=23 healthy, n=19 patients) and unstable.</p>"
    )
    grows = []
    for g, b in gb.items():
        grows.append([
            e(g), b["n"], f"{b['iq_mean']:.1f} ({b['iq_sd']:.1f})",
            f"{b['within_cohort_ceiling']['r']:.4f}", f"{b['hcp_stack_recipe']['r']:.4f}",
        ])
    out.append(table(["Group (descriptive only)", "n", "IQ mean (SD)", "Ceiling r", "HCP recipe stack r"], grows))
    out.append("</div>")

    out.append('<div class="box"><h3>Record decision</h3>')
    out.append("<p><strong>Record set: NO</strong>. Experiment 22 is an external-cohort check only; no block hunting on the 960 HCP subjects was done. The HCP record line is <strong>unchanged at 0.6802</strong>.</p>")
    out.append(f"<p><strong>What was found:</strong> {e(v['plain_answer'])}</p>")
    out.append(f"<p><strong>Needs from the owner:</strong> {e(v['needs_from_owner'])}</p>")
    out.append("</div>")
    out.append("<h4>Caveats</h4><ul class=\"plain\">")
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append("</ul>")
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp22_external_results.json</code> '
        '(also <code>experiments/results/exp22_external_results.json</code>). Contains aggregate metrics, bootstrap '
        'intervals, weights and protocol metadata only; no subject rows, subject IDs, raw images or credentials.</p>'
    )
    out.append(END)
    return "\n".join(out)


def update_hero(page: str, data: dict) -> str:
    ceil = data["primary_tests"]["within_cohort_ceiling"]
    stack = data["primary_tests"]["hcp_06802_stack_recipe_rebuilt_on_external_folds"]
    sentence = (
        f"Experiment 22 checked an external cohort with task, rest and full-scale IQ: ds000030 was the UCLA LA5c Study "
        f"and lacked full-scale IQ, so OpenNeuro ds004469 (UNAM; 42 usable; one site/scanner) was streamed. The "
        f"within-cohort ceiling was r = {ceil['point_r']:.4f} [95% CI {ceil['bootstrap_ci95'][0]:.4f}, "
        f"{ceil['bootstrap_ci95'][1]:.4f}]; the HCP 0.6802 stack recipe rebuilt on its own folds gave r = "
        f"{stack['point_r']:.4f} [{stack['bootstrap_ci95'][0]:.4f}, {stack['bootstrap_ci95'][1]:.4f}]. The HCP record "
        f"stays 0.6802."
    )
    page = re.sub(re.escape(MISSION_START) + r".*?" + re.escape(MISSION_END) + r"\s*", "", page, flags=re.S)
    # Insert after exp21 mission marker if present, otherwise before closing </p> of the mission paragraph.
    if "<!-- EXP21BL_MISSION_END -->" in page:
        insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
        page = page.replace("<!-- EXP21BL_MISSION_END -->", "<!-- EXP21BL_MISSION_END -->" + insert, 1)
    else:
        m = re.search(r'(<div class="mission">\s*<p>.*?)(</p>)', page, flags=re.S)
        if m:
            insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
            page = page[: m.end(1)] + insert + page[m.end(1):]
    # Add an external-check stat card after the record card; do not change the record card.
    page = re.sub(re.escape(STAT_START) + r".*?" + re.escape(STAT_END) + r"\n?", "", page, flags=re.S)
    card = (
        f"{STAT_START}\n"
        f'        <div class="stat"><div class="num">{ceil["point_r"]:.4f}</div>'
        f'<div class="lab">External check only · Exp 22 ds004469 (n=42, one site/scanner) · within-cohort ceiling r '
        f'(95% CI {ceil["bootstrap_ci95"][0]:.4f}–{ceil["bootstrap_ci95"][1]:.4f}) · HCP 0.6802 stack recipe rebuilt on '
        f'external folds r = {stack["point_r"]:.4f} [{stack["bootstrap_ci95"][0]:.4f}, {stack["bootstrap_ci95"][1]:.4f}] '
        f'· not a record claim; HCP record stays 0.6802</div></div>\n'
        f"        {STAT_END}\n"
    )
    if "<!-- EXP20RA_STAT_END -->" in page:
        page = page.replace("<!-- EXP20RA_STAT_END -->", "<!-- EXP20RA_STAT_END -->\n" + card, 1)
    return page


def main():
    data = json.loads((RES / "exp22_external_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    anchor = "<!-- EXP21BL_LOG_START -->"
    if anchor in page:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    elif "</main>" in page:
        page = page.replace("</main>", section + "\n</main>", 1)
    else:
        raise RuntimeError("cannot find site insertion anchor")
    page = update_hero(page, data)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section))


if __name__ == "__main__":
    main()
