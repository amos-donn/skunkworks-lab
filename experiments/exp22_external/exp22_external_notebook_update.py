"""Append the Experiment 22 external-cohort section to the lab notebook."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP22EX_NOTE_START -->"
END = "<!-- EXP22EX_NOTE_END -->"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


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
    ch = da["chosen_dataset"]
    fr = data["feature_recipe"]
    models = data["models"]
    pt = data["primary_tests"]
    paired = pt["paired_ceiling_minus_stack"]
    v = data["verdict"]
    w = models["hcp_stack_recipe"]["stacks"]["weights_summary"]
    gb = data["site_scanner_breakdown"]["by_group_sensitivity_descriptive"]

    L = [START]
    L.append("## Experiment 22 - External task + rest + IQ cohort (OpenNeuro ds004469)")
    L.append("")
    L.append(
        "**Date:** 2027-01-01. **Status:** complete. **External cohort:** OpenNeuro ds004469 (Temporal Lobe Epilepsy - "
        "UNAM; CC0), n = 42 with resting run, Sternberg working-memory run and WAIS-IV Global IQ; 23 healthy and 19 "
        "TLE patients; one site/scanner. **Fixed parcels:** Schaefer-200 and Schaefer-1000 task scores plus "
        "Schaefer-200 rest score. **Record line:** unchanged at 0.6802 (external cohort only; no HCP block hunting). "
        "**Aggregate-only JSON:** `experiments/results/exp22_external_results.json`."
    )
    L.append("")
    L.append("### Plain answer")
    L.append("")
    L.append(f"- {v['plain_answer']}")
    L.append("- **Record line:** unchanged at 0.6802. Experiment 22 is an external-cohort check only and does not alter the HCP within-cohort record.")
    L.append(f"- **Needs from the owner:** {v['needs_from_owner']}")
    L.append("")
    L.append("### Dataset audit: why OpenNeuro ds000030 did not fit")
    L.append("")
    L.append(
        "- **ds000030 identity:** OpenNeuro ds000030 is the **UCLA Consortium for Neuropsychiatric Phenomics LA5c Study**, "
        "not the Enhanced NKI Rockland Sample. Its README/title says so. Over HTTP: 272 participants; 268 with resting "
        "runs and 268 with the SCAP spatial working-memory task; two scanner serial numbers (35343 n=180, 35426 n=92); CC0."
    )
    L.append(
        "- **No full-scale IQ in ds000030:** `phenotype/wais.tsv` has 57 raw WAIS subtest and timing columns; no FSIQ, IQ "
        "or full-scale column is present in any of the 52 phenotype TSV headers. The S3 bucket has no derivatives, and "
        "legacy derivative URLs returned HTTP 404. Raw NIfTI only; the cohort does not meet the full-scale IQ requirement."
    )
    L.append(
        "- **Other sources:** Enhanced NKI Rockland's full phenotype requires a data use agreement (the open Lite release "
        "has no cognitive IQ); HCP-Development and HCP-Aging also require NDA data use agreements. No credentialed source "
        "was downloaded. OpenNeuro ds004469 is openly downloadable (CC0, no DUA) and has rest, working memory and WAIS-IV Global IQ."
    )
    L.append("")
    L.append("### Chosen cohort: OpenNeuro ds004469 (Temporal Lobe Epilepsy - UNAM)")
    L.append("")
    L.append(
        f"- **License / DOI:** {ch['license']}; {ch['doi']}. **Downloaded files:** resting run, one Sternberg working-memory "
        f"run, events TSV, sidecar JSON and phenotype table only; {ch['download_size_gb_rest_task_events_pheno']} GB. "
        "No T1w images, no raw data and no subject-level rows enter git; raw BOLD was kept in the cache during feature "
        "extraction and removed afterwards."
    )
    L.append(
        "- **Counts over HTTP:** 74 participants in `participants.tsv`; 46 with `rs_analysis_fc_conition = 1` (rest), "
        "62 with `task_fmri_vw = 1` (task), 60 with nonmissing `IQ`; 42 have nonmissing IQ + age + sex + both dataset "
        "usability flags, and all 42 have rest/task/events/sidecar files verified over HTTP."
    )
    L.append(
        f"- **Cohort:** n = {cc['n']}; Healthy {cc['group'].get('Healthy', 0)}, Patient {cc['group'].get('Patient', 0)}; "
        f"sex M {cc['sex_M']}, F {cc['sex_F']}; age mean (SD) {cc['age_mean_sd'][0]} ({cc['age_mean_sd'][1]}) y, "
        f"range {cc['age_range'][0]}–{cc['age_range'][1]}; WAIS-IV Global IQ mean (SD) {cc['iq_mean_sd'][0]} "
        f"({cc['iq_mean_sd'][1]}), range {cc['iq_range'][0]}–{cc['iq_range'][1]}; one site and one scanner "
        f"({cc['scanner']})."
    )
    L.append("")
    L.append("### Features, recipe and covariates")
    L.append("")
    L.append(
        "- **Parcels:** fixed Schaefer-2018 7-network atlases at 200 and 1000 parcels (FSL MNI152 2 mm, nearest-neighbour "
        "resampled to each native EPI grid)."
    )
    L.append(
        "- **Task scores:** Sternberg working-memory run (190 volumes, TR 2.0 s, 34 slices); events Coding, Retention and "
        "Test. The task score is the **Retention > implicit baseline** beta (canonical double-gamma HRF, Coding/Retention/Test "
        "regressors plus intercept/trend/6 motion + derivatives nuisance), computed on Schaefer-200 and Schaefer-1000 "
        "parcel mean time series. Events files do not label digit load, so a load contrast cannot be built."
    )
    L.append(
        "- **Rest score:** resting run (200 volumes, TR 2.0 s, 33 slices); nuisance OLS (intercept, linear/quadratic trend, "
        "6 motion parameters + derivatives), 0.01–0.08 Hz Butterworth bandpass, Pearson r on 200 Schaefer parcels, Fisher z, "
        "19,900 strict upper-triangle edges."
    )
    L.append(
        "- **Raw-data preprocessing:** ds004469 has no shared C-PAC/fMRIPrep derivatives. Compact pipeline: affine "
        "mutual-information EPI-mean-to-MNI152NLin6Asym registration; per-volume rigid motion estimation on 2×2×2 "
        "block-averaged EPI (correlation metric, regular-step gradient descent; transform applied to full-resolution "
        "volumes); parcel means. No T1w downloaded, no WM/CSF aCompCor, no slice-timing correction, no spatial smoothing. "
        "This is simpler than HCP minimal preprocessing and UNAM's C-PAC/fMRIPrep pipelines."
    )
    cov = fr["parcel_coverage"]
    L.append(
        "- **Scaling and covariates:** each subject's feature block is z-scored across present features before ridge "
        "modelling (HCP exp11/exp18 recipe). Parcel coverage: rest Sch-200 min "
        f"{cov['rest_min_present']}/200 ({cov['rest_missing_parcel_cells']} missing cell); task Sch-200 min "
        f"{cov['task200_min_present']}/200 ({cov['task200_missing_parcel_cells']} missing cells); task Sch-1000 min "
        f"{cov['task1000_min_present']}/1000, mean {cov['task1000_mean_present']} ({cov['task1000_missing_parcel_cells']} "
        "missing cells). Missing parcels are set to 0 after within-subject row-z (neutral in standardized feature "
        "space); the one missing/flat rest parcel time series is zero, so its FC edges are 0. Covariates: age and sex; "
        "task scores add task mean FD; rest score adds rest mean FD; ceiling adds both mean FDs."
    )
    L.append("")
    labels = [
        ("within_cohort_ceiling", "Within-cohort ceiling (direct ridge on 21,100 features)"),
        ("hcp_stack_recipe", "HCP 0.6802 stack recipe rebuilt on external folds (NNLS of 3 base scores)"),
        ("task200", "Base: Schaefer-200 task score"),
        ("task1000", "Base: Schaefer-1000 task score"),
        ("rest200", "Base: Schaefer-200 rest score"),
    ]
    L.append("### 1. Primary tests and base scores")
    L.append("")
    L.append(
        "Protocol: 20 repeated 6-fold subject-unique outer splits (seeds 20270105 + 1000·rep); inner 4-fold subject-unique "
        "alpha tuning strictly inside each outer-training fold; alpha grid 0.01–100000, MSE selection. Primary point = each "
        "subject's mean OOF prediction over 20 repeats; 95% CI = 1,000 subject-bootstrap resamples (seed 20270106); repeat "
        "median and 2.5–97.5 percentiles across the 20 repeats are also shown. R² and MAE use raw WAIS-IV IQ points."
    )
    L.append("")
    rows = []
    for key, label in labels:
        m = models[key]
        p = m["primary_mean_oof_across_20_repeats"]
        rows.append([label, r_ci(m), rep_ci(m), f"{p['r2']:.4f}", f"{p['mae']:.3f}"])
    L.append(md_table(["Model", "r [bootstrap 95% CI]", "Repeat median r [2.5–97.5%]", "R²", "MAE (IQ pts)"], rows))
    L.append("")
    L.append(
        f"**Paired ceiling minus stack:** median per-repeat Δr = {paired['median_delta_r']:+.4f} "
        f"[{paired['ci95_low']:+.4f}, {paired['ci95_high']:+.4f}], {paired['n_reps_ceiling_better']}/20 repeats "
        f"ceiling better; mean-OOF Δr = {paired['delta_r_mean_oof']:+.4f}."
    )
    L.append("")
    L.append(
        "- **Within-cohort ceiling definition:** direct nested-CV ridge on concatenated row-z blocks (task-200 200 features "
        "+ task-1000 1000 + rest-200 19,900 edges = 21,100) with age, sex, rest mean FD and task mean FD; no NNLS "
        "constraint. It is the upper reference for these available feature blocks, not a universal ceiling."
    )
    L.append(
        "- **HCP 0.6802 stack recipe test:** Schaefer-200 task, Schaefer-1000 task and Schaefer-200 rest scores are "
        "rebuilt with the exp11/exp18 ridge recipe inside each outer-training fold; NNLS weights with free intercept are "
        "fitted on inner 4-fold OOF base scores strictly inside the outer-training fold and applied to the outer test fold. "
        "No HCP subject or HCP model weight enters. HCP weights cannot be applied unchanged because the HCP record stack "
        "uses five task scales across seven tasks plus an 86-contrast score and exact-S3 rest, while ds004469 has one "
        "working-memory task and Schaefer-200/1000 only. This is therefore recipe-level transfer (as requested: the HCP "
        "stack's recipe rebuilt on the new cohort's own folds), not weight-level zero-shot transfer."
    )
    L.append("")
    L.append("### 2. Stack weights (outer folds)")
    L.append("")
    sw = models["hcp_stack_recipe"]["stacks"]
    L.append(
        f"NNLS weights are fitted on inner OOF base scores inside each of the {sw['n_outer_folds']} outer folds; "
        "weights are nonnegative; the intercept is free."
    )
    L.append("")
    wrows = []
    for k in ["task200", "task1000", "rest200"]:
        wrows.append([
            k, f"{w[k]['median']:.4f}", f"{w[k]['mean']:.4f}",
            f"{w[k]['q25']:.4f}–{w[k]['q75']:.4f}",
            f"{w['fraction_positive'][k]*100:.1f}%",
        ])
    wrows.append(["intercept", f"{w['intercept']['median']:.3f}", f"{w['intercept']['mean']:.3f}",
                  f"{w['intercept']['q25']:.3f}–{w['intercept']['q75']:.3f}", "—"])
    L.append(md_table(["Input", "Median weight", "Mean", "Q25–Q75", "Positive fraction"], wrows))
    L.append("")
    L.append("### 3. Per-site / scanner and group breakdown")
    L.append("")
    L.append(
        "There is only **one site and one scanner** (UNAM Juriquilla 3T Philips Achieva), so no multi-site or "
        "multi-scanner breakdown exists; all 42 subjects are in the single stratum. Group-stratified correlations below "
        "are descriptive only and unstable (n=23 healthy, n=19 patients)."
    )
    L.append("")
    grows = []
    for g, b in gb.items():
        grows.append([
            g, b["n"], f"{b['iq_mean']:.1f} ({b['iq_sd']:.1f})",
            f"{b['within_cohort_ceiling']['r']:.4f}", f"{b['hcp_stack_recipe']['r']:.4f}",
            f"{b['task200']['r']:.4f}", f"{b['rest200']['r']:.4f}",
        ])
    L.append(md_table(["Group", "n", "IQ mean (SD)", "Ceiling r", "HCP recipe stack r", "Task-200 r", "Rest r"], grows))
    L.append("")
    L.append("### 4. Record decision")
    L.append("")
    L.append("- **Record set:** **NO**. Experiment 22 is an external-cohort check only; no block hunting on the 960 HCP subjects was done.")
    L.append("- **Record line:** unchanged at **0.6802** (HCP within-cohort record).")
    L.append(f"- **What was found:** {v['plain_answer']}")
    L.append(f"- **Needs from the owner:** {v['needs_from_owner']}")
    L.append("")
    L.append("### 5. Caveats")
    L.append("")
    for c in data["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append(
        "**Aggregate JSON:** `experiments/results/exp22_external_results.json` (also served at `/exp22_external_results.json`). "
        "Contains aggregate metrics, bootstrap intervals, weights and protocol metadata only; no subject rows, subject IDs, "
        "raw images or credentials."
    )
    L.append("")
    L.append(END)
    return "\n".join(L)


def main():
    data = json.loads((RES / "exp22_external_results.json").read_text())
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
