"""Aggregate Experiment 18 results into the repo/site JSON.

Reads the aggregate-only combined results from the exp18 cache and writes
experiments/results/exp18_external_results.json plus a site copy.  No subject
rows, subject IDs, raw features or credentials are written.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp18_external_common import EXP18_DIR, load_abide_cache, load_hcp_rest_struct  # noqa: E402


def main() -> None:
    combined = json.load(open(os.path.join(EXP18_DIR, "combined_results.json")))
    data = load_abide_cache()
    _, _, y_hcp, _, subj_hcp, _ = load_hcp_rest_struct()
    ids_ab = data["ids"].astype(str)
    overlap = int(len(set(ids_ab) & set(subj_hcp.astype(str))))

    cross = combined["cross_cohort_rest"]
    within = combined["within_abide_rest"]
    stack = combined["block_stack"]

    raw = cross["quantified_iq"]
    zf = cross["z_within_cohort"]
    raw_r = raw["point"]["r"]
    z_r = zf["point"]["r"]
    within_r = within["quantified_iq"]["aggregate"]["r"]["median"]
    within_z_r = within["z_within_cohort"]["aggregate"]["r"]["median"]
    drop_r = z_r - within_r
    ci = zf["bootstrap"]["r"]
    ci_raw = raw["bootstrap"]["r"]
    # Signal-transfer decision: positive bootstrap interval excluding zero.
    if ci["ci95_low"] > 0:
        transfer = "transfers"
        transfer_plain = (
            f"The resting signal transfers weakly: cross-cohort z-form r = {z_r:.4f} "
            f"(subject-bootstrap 95% CI {ci['ci95_low']:.4f} to {ci['ci95_high']:.4f}), "
            f"versus within-ABIDE site-held-out median r = {within_r:.4f}; gap {drop_r:+.4f}."
        )
    elif ci["ci95_high"] < 0:
        transfer = "negative"
        transfer_plain = (
            f"The resting signal does not transfer positively: cross-cohort z-form r = {z_r:.4f} "
            f"(subject-bootstrap 95% CI {ci['ci95_low']:.4f} to {ci['ci95_high']:.4f}), "
            f"versus within-ABIDE site-held-out median r = {within_r:.4f}; gap {drop_r:+.4f}."
        )
    else:
        transfer = "no_clear_transfer"
        transfer_plain = (
            f"No clear resting-signal transfer: cross-cohort z-form r = {z_r:.4f} "
            f"(subject-bootstrap 95% CI {ci['ci95_low']:.4f} to {ci['ci95_high']:.4f} includes zero), "
            f"versus within-ABIDE site-held-out median r = {within_r:.4f}; gap {drop_r:+.4f}."
        )

    out = {
        "meta": {
            "experiment": "Experiment 18 - External-cohort transfer check on ABIDE II",
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "date": "2027-01-01",
            "hcp_cohort": "HCP Young Adult (996 subjects with paired 4-run rest FC and Glasser-360 thickness in the exp8 cache)",
            "abide_cohort": "ABIDE II DCAN derivatives; public fcp-indi bucket; HCP2016 cortical 360 parcels and fsLR32k thickness",
            "n_hcp_train": int(len(y_hcp)),
            "n_abide_rest": int(len(ids_ab)),
            "n_abide_sites": int(len(set(data["sites"].astype(str)))),
            "n_abide_thickness": int(data["thickness_ok"].sum()),
            "feature_match": "360 Glasser cortical parcels reordered by name to HCP order; resting edges computed as Fisher-z Pearson from DCAN filtered HCP2016 parcel timeseries; thickness parcellated into the same 360 HCP-MMP parcels",
            "bootstrap": "1000 subject bootstrap resamples, fixed seed 20270104; 95% percentile interval",
            "record_line_changed": False,
            "aggregate_only": True,
            "subject_overlap_hcp_abide": overlap,
        },
        "cross_cohort_rest": cross,
        "within_abide_rest": within,
        "block_stack": stack,
        "comparison": {
            "within_abide_median_r": within_r,
            "within_abide_z_median_r": within_z_r,
            "cross_cohort_raw_r": raw_r,
            "cross_cohort_z_r": z_r,
            "drop_cross_minus_within_r": round(float(drop_r), 4),
            "drop_note": "Cross-cohort z-form r minus within-ABIDE site-held-out median r. The within-ABIDE reference uses the same 360 cortical edges, subject-z preprocessing, age/sex/motion covariates and exp11 ridge recipe, with outer site-held-out folds and inner site-grouped alpha tuning. Earlier exp2 anchor (0.3902) used 379 ROIs and included autism diagnosis as a covariate.",
            "honest_form": "z_within_cohort",
            "honest_form_reason": "HCP CogTotalComp_AgeAdj and ABIDE FIQ use different IQ scales and cohort means/SDs. The z-standardised within-cohort form puts both targets on each cohort's own SD scale and is the honest comparison for R2 and MAE; raw quantified IQ is reported beside it to show absolute calibration. Pearson r is invariant to linear target rescaling, so raw and z forms give the same ranking correlation apart from tiny alpha-grid differences.",
            "signal_transfer": transfer,
            "plain_answer": transfer_plain,
        },
        "verdict": {
            "signal_transfers": transfer,
            "plain_answer": transfer_plain,
            "record_line": "Unchanged. Experiment 18 is an external transfer check and does not set or alter the hero record line.",
            "owner_needs": "No new data or action needed for this check. The result is one external cohort with mismatched HCP vs ABIDE preprocessing; if stronger transfer is wanted, the next step is harmonised resting preprocessing or site-level calibration, not another same-cohort record claim.",
        },
        "caveats": [
            "HCP model trained on the 996-subject exp8 complete-4-run cohort; the exp11 n=1,079 rest matrix was not retained in this workspace. Recipe and target are the exp11 recipe; HCP rest-only CV was not rerun here.",
            "HCP rest features use MSMAll ICA-FIX cleaned timeseries (no GSR); ABIDE II DCAN filtered ROI timeseries use a different preprocessing stream and a motion proxy (remaining-frame mean FD at 0.5 mm), so cohort shift includes preprocessing and covariate-scale shift beyond scanner/site.",
            "ABIDE within-ABIDE reference excludes autism diagnosis to match the transferable HCP covariate set; earlier exp2 full-379-ROI reference with diagnosis was 0.3902.",
            "ABIDE II DCAN has no task contrast maps, diffusion connectomes, surface area, myelin or subcortical volumes; only resting FC (360 cortical parcels) and cortical thickness overlap the HCP blocks. The exp12 best four-block stack cannot be transferred; rest + thickness is the best transferable two-block stack.",
            "Thickness parcellation uses the HCP-MMP 360 cortical averaging matrix on the fsLR32k dscalar; both cohorts are single-cohort structural features and require matching HCP/ABIDE thickness preprocessing differences.",
            "Subject-bootstrap intervals resample ABIDE subjects and measure subject-sampling uncertainty of the cross-cohort evaluation; they do not include HCP training-sample uncertainty or scanner/site sampling uncertainty.",
        ],
        "artifacts": {
            "results_json_repo": "experiments/results/exp18_external_results.json",
            "results_json_site": "site/public/exp18_external_results.json",
            "scripts": [
                "experiments/exp18_external/exp18_external_common.py",
                "experiments/exp18_external/exp18_external_prepare.py",
                "experiments/exp18_external/exp18_external_models.py",
                "experiments/exp18_external/exp18_external_run.py",
                "experiments/exp18_external/exp18_external_aggregate.py",
                "experiments/exp18_external/exp18_external_site_update.py",
                "experiments/exp18_external/exp18_external_notebook_update.py",
            ],
        },
    }
    RES.mkdir(parents=True, exist_ok=True)
    SITE.mkdir(parents=True, exist_ok=True)
    for path in [RES / "exp18_external_results.json", SITE / "exp18_external_results.json"]:
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print("wrote", path, os.path.getsize(path))


if __name__ == "__main__":
    main()
