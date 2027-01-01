"""Aggregate Experiment 22 results into the public aggregate-only JSON."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public"
CACHE = Path.home() / "hcp_cache" / "exp22_external"


def _ci(m):
    b = m["bootstrap_ci"]["r"]
    return f"{m['primary_mean_oof_across_20_repeats']['r']:.4f} [{b['ci95_low']:.4f}, {b['ci95_high']:.4f}]"


def main():
    data = json.loads((CACHE / "run_results.json").read_text())
    models = data["models"]
    pt = data["primary_tests"]
    ceil = pt["within_cohort_ceiling"]
    stack = pt["hcp_06802_stack_recipe_rebuilt_on_external_folds"]
    paired = pt["paired_ceiling_minus_stack"]
    ca = data["dataset_audit"]
    cc = ca["cohort_counts"]
    bs = data["base_scores"]

    ans = (
        f"OpenNeuro ds000030 is the UCLA LA5c Study, not Enhanced NKI Rockland: it has 268 rest runs and 268 SCAP "
        f"working-memory runs, but no full-scale IQ column in its phenotype tables, so it does not fit. "
        f"Rockland's full phenotype needs a data use agreement and HCP-Development/HCP-Aging also need an NDA data "
        f"use agreement. OpenNeuro ds004469 (Temporal Lobe Epilepsy - UNAM, CC0, no DUA) has resting-state and "
        f"Sternberg working-memory fMRI plus WAIS-IV Global IQ; {cc['n']} of 74 participants have the dataset's own "
        f"usable flags for rest and task plus nonmissing IQ, age and sex, and all files were verified over HTTP. "
        f"All {cc['n']} usable subjects are from one site/scanner (3T Philips Achieva, UNAM; {cc['group'].get('Healthy', 0)} "
        f"healthy, {cc['group'].get('Patient', 0)} patients with temporal lobe epilepsy), so there is one site/scanner "
        f"stratum and no multi-site breakdown. In this small external cohort, the within-cohort ceiling direct ridge "
        f"on Schaefer-200/1000 task and Schaefer-200 rest features gives r = {ceil['point_r']:.4f} "
        f"[bootstrap 95% CI {ceil['bootstrap_ci95'][0]:.4f}, {ceil['bootstrap_ci95'][1]:.4f}]. The HCP 0.6802 stack "
        f"recipe rebuilt on the cohort's own folds gives r = {stack['point_r']:.4f} "
        f"[{stack['bootstrap_ci95'][0]:.4f}, {stack['bootstrap_ci95'][1]:.4f}]. Base scores: Schaefer-200 task "
        f"r = {bs['task200']['point_r']:.4f} [{bs['task200']['bootstrap_ci95'][0]:.4f}, {bs['task200']['bootstrap_ci95'][1]:.4f}], "
        f"Schaefer-1000 task r = {bs['task1000']['point_r']:.4f} [{bs['task1000']['bootstrap_ci95'][0]:.4f}, {bs['task1000']['bootstrap_ci95'][1]:.4f}], "
        f"rest r = {bs['rest200']['point_r']:.4f} [{bs['rest200']['bootstrap_ci95'][0]:.4f}, {bs['rest200']['bootstrap_ci95'][1]:.4f}]. "
        f"Ceiling minus stack median per-repeat delta r = {paired['median_delta_r']:+.4f} "
        f"[{paired['ci95_low']:+.4f}, {paired['ci95_high']:+.4f}], {paired['n_reps_ceiling_better']}/20 repeats ceiling better. "
        f"The HCP 0.6802 record is unchanged. The external transfer test is recipe-level, not HCP-weight zero-shot, "
        f"because the HCP stack needs five task scales and 86 contrasts while ds004469 has one working-memory task "
        f"and two parcel scales."
    )
    needs = (
        "No action is needed on the record; it stays 0.6802. To make a stronger external claim, a larger open cohort "
        "with preprocessed MNI BOLD or fMRIPrep derivatives, resting plus working-memory task runs, full-scale IQ, and "
        "more than one site/scanner would reduce the very wide n=42 uncertainty. A cohort with the HCP seven-task "
        "battery would allow a true weight-level zero-shot test."
    )
    data["verdict"] = {
        "plain_answer": ans,
        "needs_from_owner": needs,
        "record_line_before": "0.6802",
        "record_line_after": "0.6802",
        "record_changed": False,
        "external_record_claim": False,
        "within_cohort_ceiling_r": ceil["point_r"],
        "hcp_stack_recipe_r": stack["point_r"],
    }
    data["record_decision"] = {
        "record_before": 0.6802,
        "record_after": 0.6802,
        "changed": False,
        "rule": "Experiment 22 is an external-cohort check only; the HCP within-cohort record stays 0.6802 and no block hunting on the 960 HCP subjects was done.",
    }
    out = RES / "exp22_external_results.json"
    out.write_text(json.dumps(data, indent=2))
    (SITE / "exp22_external_results.json").write_text(json.dumps(data, indent=2))
    print("wrote", out, "bytes", out.stat().st_size)
    print("ceiling", _ci(models["within_cohort_ceiling"]))
    print("stack", _ci(models["hcp_stack_recipe"]))
    for k in ["task200", "task1000", "rest200"]:
        print(k, _ci(models[k]))
    print("verdict:", ans)


if __name__ == "__main__":
    main()
