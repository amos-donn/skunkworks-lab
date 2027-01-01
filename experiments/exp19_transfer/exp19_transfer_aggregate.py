"""Aggregate Experiment 19 transfer-fix results into the repo/site JSON.

Reads the aggregate-only combined results from ~/hcp_cache/exp19_transfer and
writes experiments/results/exp19_transfer_results.json plus a site copy.  No
subject rows, subject IDs, raw features or credentials are written.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public"
sys.path.insert(0, str(HERE))

from exp19_transfer_common import EXP19_DIR, SUCCESS_NOTE, SUCCESS_R_MIN  # noqa: E402


def _row(name, m, ceiling):
    p = m["z_within_cohort"]["point"]
    b = m["z_within_cohort"]["bootstrap"]
    return {
        "attempt": name,
        "n": p["n"],
        "r": p["r"],
        "r_ci95": [b["r"]["ci95_low"], b["r"]["ci95_high"]],
        "r2": p["r2"],
        "r2_ci95": [b["r2"]["ci95_low"], b["r2"]["ci95_high"]],
        "mae_sd": p["mae"],
        "mae_ci95": [b["mae"]["ci95_low"], b["mae"]["ci95_high"]],
        "raw_r": m["quantified_iq"]["point"]["r"],
        "raw_r2": m["quantified_iq"]["point"]["r2"],
        "raw_mae": m["quantified_iq"]["point"]["mae"],
        "within_cohort_ceiling_r": ceiling,
        "gap_vs_within_r": round(float(p["r"] - ceiling), 4),
    }


def main() -> None:
    combined = json.load(open(os.path.join(EXP19_DIR, "combined_results.json")))
    a1 = combined.get("attempt_1_feature_harmonisation")
    a2 = combined.get("attempt_2_scalar_calibration")
    a3 = combined.get("attempt_3_bandpassed_public_release")
    ref = combined["within_reference_exp18"]
    ceiling_main = ref["quantified_iq"]["r"]["median"]

    attempt_rows = []
    if a1 is not None:
        attempt_rows.append(_row("attempt_1_feature_harmonisation", a1, ceiling_main))
    if a2 is not None:
        attempt_rows.append(_row("attempt_2_scalar_calibration", a2, ceiling_main))
    if a3 is not None:
        for key, label in [
            ("rest_only", "attempt_3_bandpassed_rest_only"),
            ("thickness_only", "attempt_3_bandpassed_thickness_only"),
            ("rest_plus_thickness", "attempt_3_bandpassed_rest_plus_thickness"),
        ]:
            m = a3["models"][key]
            row = _row(label, m, ceiling_main)
            if key == "rest_only" and a3.get("within_reference_matched_schaefer"):
                row["matched_within_cohort_ceiling_r"] = a3["within_reference_matched_schaefer"]["quantified_iq"]["aggregate"]["r"]["median"]
            attempt_rows.append(row)

    # Best cross-cohort model across all attempts by z-form point r.
    candidates = []
    if a1 is not None:
        candidates.append({
            "attempt": "attempt_1_feature_harmonisation", "model": "harmonised_rest_only",
            "r": a1["z_within_cohort"]["point"]["r"],
            "ci95": [a1["z_within_cohort"]["bootstrap"]["r"]["ci95_low"], a1["z_within_cohort"]["bootstrap"]["r"]["ci95_high"]],
            "per_site_r": a1["per_site_r"]["quantified_iq"],
            "preprocessing": "exp18 exact-S3 HCP rest + ABIDE HCP2016 rest; subject row-z then feature-wise whole-cohort/whole-site standardisation; ridge; no calibration",
        })
    if a2 is not None:
        candidates.append({
            "attempt": "attempt_2_scalar_calibration", "model": "harmonised_rest_loso_calibrated",
            "r": a2["z_within_cohort"]["point"]["r"],
            "ci95": [a2["z_within_cohort"]["bootstrap"]["r"]["ci95_low"], a2["z_within_cohort"]["bootstrap"]["r"]["ci95_high"]],
            "per_site_r": a2["per_site_r"]["quantified_iq"],
            "preprocessing": "attempt 1 features; leave-one-site-out scalar slope/intercept fitted on the other 15 ABIDE sites only and applied to the held-out site",
        })
    if a3 is not None:
        for key, label, ps_key, prep in [
            ("rest_only", "bandpassed_schaefer200_rest_only", "rest_only",
             "public LLNL/UCSD bandpassed HCP Schaefer-200 rest + ABIDE DCAN dense timeseries parcellated with matched Schaefer-200; subject row-z then whole-cohort/whole-site feature standardisation; ridge; no calibration"),
            ("thickness_only", "bandpassed_schaefer200_thickness_only", "thickness_only",
             "exp18 thickness block unchanged in both cohorts; subject row-z; ridge"),
            ("rest_plus_thickness", "bandpassed_schaefer200_rest_plus_thickness_stack", "rest_plus_thickness",
             "public bandpassed matched rest block + unchanged exp18 thickness block; HCP-only NNLS stack; no calibration"),
            ("rest_only_calibrated", "bandpassed_schaefer200_rest_loso_calibrated", "rest_only_calibrated",
             "public bandpassed matched rest block; leave-one-site-out scalar calibration fitted on the other 15 ABIDE sites only"),
        ]:
            if key == "rest_only_calibrated":
                m = a3["calibrated_rest_only"]
            else:
                m = a3["models"][key]
            candidates.append({
                "attempt": "attempt_3_bandpassed_public_release", "model": label,
                "r": m["z_within_cohort"]["point"]["r"],
                "ci95": [m["z_within_cohort"]["bootstrap"]["r"]["ci95_low"], m["z_within_cohort"]["bootstrap"]["r"]["ci95_high"]],
                "per_site_r": a3["per_site_r"][ps_key],
                "preprocessing": prep,
            })
    best = max(candidates, key=lambda x: x["r"]) if candidates else None
    per_site_best = None
    if best is not None:
        sites = []
        for s, v in best["per_site_r"].items():
            sites.append({"site": s, "n": v["n"], "r": v["r"], "stable_n_ge_10": v["stable"]})
        sites.sort(key=lambda x: (-(x["r"] if x["r"] is not None else -9), x["site"]))
        per_site_best = {
            "attempt": best["attempt"],
            "model": best["model"],
            "preprocessing": best["preprocessing"],
            "sites": sites,
            "n_sites": len(sites),
            "n_sites_stable": sum(1 for x in sites if x["stable_n_ge_10"]),
            "n_sites_positive": sum(1 for x in sites if x["r"] is not None and x["r"] > 0),
            "n_sites_positive_stable": sum(1 for x in sites if x["stable_n_ge_10"] and x["r"] is not None and x["r"] > 0),
            "preprocessing_shared": "All ABIDE sites in step 3 share the same DCAN desc-filtered dense resting timeseries pipeline and the same Schaefer-2018 200-parcel 7-network parcellation; the only site-specific step is the feature-wise site mean/SD standardisation. Site labels are the 16 ABIDE II acquisition sites; scanner/vendor metadata was not in the cached cohort.",
        }

    first = combined.get("first_working_step")
    if first is None:
        if a1 is not None and a2 is not None:
            plain = (
                f"None of the three attempts met the predeclared operational bar (r >= {SUCCESS_R_MIN:.2f} with bootstrap CI lower bound > 0). "
                f"Attempt 1 harmonisation gave r = {a1['z_within_cohort']['point']['r']:.4f} "
                f"[{a1['z_within_cohort']['bootstrap']['r']['ci95_low']:.4f}, {a1['z_within_cohort']['bootstrap']['r']['ci95_high']:.4f}] "
                f"(CI includes zero); attempt 2 scalar calibration gave r = {a2['z_within_cohort']['point']['r']:.4f} "
                f"[{a2['z_within_cohort']['bootstrap']['r']['ci95_low']:.4f}, {a2['z_within_cohort']['bootstrap']['r']['ci95_high']:.4f}]."
            )
        else:
            plain = "None of the available attempts met the predeclared operational bar."
        if a3 is not None:
            m3 = a3["models"]["rest_only"]
            b3 = m3["z_within_cohort"]["bootstrap"]
            plain += (
                f" Attempt 3 (bandpassed public HCP release + matched ABIDE Schaefer-200) improved rest-only to "
                f"r = {m3['z_within_cohort']['point']['r']:.4f} "
                f"[{b3['r']['ci95_low']:.4f}, {b3['r']['ci95_high']:.4f}], the first interval to exclude zero, "
                f"but it is below the predeclared r >= {SUCCESS_R_MIN:.2f} bar, its Z R² is still negative "
                f"({m3['z_within_cohort']['point']['r2']:.4f}), and it is below the within-ABIDE ceiling {ceiling_main:.4f}"
            )
            if a3.get("within_reference_matched_schaefer"):
                plain += (
                    f" (matched Schaefer-200 ceiling {a3['within_reference_matched_schaefer']['quantified_iq']['aggregate']['r']['median']:.4f})"
                )
            plain += (
                f"; thickness-only r = {a3['models']['thickness_only']['z_within_cohort']['point']['r']:.4f}, "
                f"rest+thickness stack r = {a3['models']['rest_plus_thickness']['z_within_cohort']['point']['r']:.4f}, "
                f"calibrated rest-only r = {a3['calibrated_rest_only']['z_within_cohort']['point']['r']:.4f}. "
                "So the parcel-mismatch fix recovers a modest positive ranking signal but does not reach the bar."
            )
        plain += (
            " The record is within cohort only and needs a harmonised external cohort to mean more."
        )
        record_statement = (
            "The hero record line is unchanged (Exp 17 seven-input nested stack on 20 fresh seeds). The record remains "
            "within cohort only; it needs a harmonised external cohort to mean more."
        )
        owner = (
            "A harmonised external cohort with resting preprocessing matched to HCP (or a genuinely matched bandpassed "
            "HCP/ABIDE feature release) is needed before an external-validity claim can be made. Also note the exp7/exp8 "
            "Glasser parcel-matrix indexing bug found during step 3: fix or regenerate Glasser-360 features generated "
            "through the exp7 parcel_matrix path (exp7/exp8/exp10 and the exp18 thickness block) if any of those results "
            "are to be built on further; exp9/exp11-13 Schaefer matrices are label-based and unaffected."
        )
    else:
        plain = (
            f"Transfer was fixed at {first}. The first passing model has z-form r = {best['r']:.4f} "
            f"[{best['ci95'][0]:.4f}, {best['ci95'][1]:.4f}] versus the within-ABIDE reference {ceiling_main:.4f}; "
            "the record line is unchanged and the hero record remains the within-cohort exp17 result."
        )
        record_statement = "The hero record line is unchanged (Exp 17 seven-input nested stack on 20 fresh seeds). The record stays within cohort."
        owner = (
            "No new data are needed for the published exp19 result. If the transferable bandpassed Schaefer-200 result "
            "is to be promoted, the owner should decide whether to add it as a separate external-validity claim and "
            "whether to re-extract exp7-13 Glasser features to fix the parcel-matrix indexing bug found during step 3."
        )

    out = {
        "meta": {
            "experiment": "Experiment 19 - Transfer fixes in order: feature harmonisation, scalar calibration, bandpassed public HCP release",
            "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "date": "2027-01-01",
            "aggregate_only": True,
            "record_line_changed": False,
            "reference": "Within-ABIDE site-held-out reference 0.3330, not HCP 0.6711",
            "within_abide_ceiling_r": ceiling_main,
            "success_criterion": {"r_min": SUCCESS_R_MIN, "note": SUCCESS_NOTE},
            "seed": combined["meta"].get("seed"),
            "bootstrap_draws": combined["meta"].get("bootstrap_draws"),
            "attempt_order": ["attempt_1_feature_harmonisation", "attempt_2_scalar_calibration", "attempt_3_bandpassed_public_release"],
            "first_working_step": first,
            "nothing_fixed_transfer": first is None,
        },
        "within_reference_exp18": ref,
        "attempts": {
            "attempt_1_feature_harmonisation": a1,
            "attempt_2_scalar_calibration": a2,
            "attempt_3_bandpassed_public_release": a3,
        },
        "summary": {
            "attempt_rows": attempt_rows,
            "best_attempt": best,
            "per_site_r_best": per_site_best,
            "first_working_step": first,
            "nothing_fixed_transfer": first is None,
        },
        "verdict": {
            "transfer_fixed": first is not None,
            "first_working_step": first,
            "plain_answer": plain,
            "record_statement": record_statement,
            "record_line": "Unchanged. Experiment 19 is a transfer-fix test and does not set or alter the hero record line.",
            "owner_needs": owner,
        },
        "caveats": [
            "The within-ABIDE ceiling used for comparison is the exp18 site-held-out median r = 0.3330 (360 Glasser edges, same exp11 recipe and covariates). For step 3, a matched within-ABIDE ceiling was recomputed on the same Schaefer-200 features and is reported beside it; step 3 is judged against the 0.3330 reference as requested.",
            "Scalar calibration is legitimate under site-held-out folds because the held-out site's targets never enter the slope or intercept; it is fitted only on the other ABIDE sites. It changes the question from zero-shot HCP transfer to labelled ABIDE multi-site calibration.",
            "Bug found during step 3: the exp7 parcel_matrix() used by exp8/exp10/exp18 pairs parcel labels with vertex columns in concatenated-parcel order, so the 360 Glasser HCP rest parcels were not the anatomical Glasser parcels. The ABIDE HCP2016 ptseries is correctly parcellated by the DCAN atlas and reordered by parcel name, so exp18 rest transfer compared mismatched parcel definitions. The public bandpassed release uses correct Schaefer-200 parcels and step-3 ABIDE features were computed from dense series with the correctly labelled Schaefer-200 matrix. The exp18 thickness block used the same Glasser matrix in both cohorts; step-3 thickness/stack results keep that block unchanged as a control. exp9/exp11-13 Schaefer matrices are label-based and unaffected.",
            "The public LLNL/UCSD bandpassed HCP release is Schaefer-200 only (no Glasser-360). ABIDE dense resting timeseries are the DCAN desc-filtered dtseries; the two pipelines are not byte-identical, so step 3 tests matched parcellation plus closer bandpass, not identical preprocessing.",
            "HCP training uses the 996-subject complete-4-run exp8 cohort; the exp11 n=1,079 rest matrix was not retained. Subject bootstrap resamples ABIDE subjects and covers evaluation sampling uncertainty only, not HCP training or scanner uncertainty.",
            "Per-site r values on very small sites (n < 10) are unstable and flagged; UCLA_1 has n=2 in the exp18 cache and its r is not interpretable.",
            "Aggregate-only JSON: site labels are aggregate groups; no subject IDs, subject rows, raw features or credentials are present.",
        ],
        "artifacts": {
            "results_json_repo": "experiments/results/exp19_transfer_results.json",
            "results_json_site": "site/public/exp19_transfer_results.json",
            "scripts": [
                "experiments/exp19_transfer/exp19_transfer_common.py",
                "experiments/exp19_transfer/exp19_transfer_prepare.py",
                "experiments/exp19_transfer/exp19_transfer_run.py",
                "experiments/exp19_transfer/exp19_transfer_aggregate.py",
                "experiments/exp19_transfer/exp19_transfer_site_update.py",
                "experiments/exp19_transfer/exp19_transfer_notebook_update.py",
            ],
        },
    }
    RES.mkdir(parents=True, exist_ok=True)
    SITE.mkdir(parents=True, exist_ok=True)
    for path in [RES / "exp19_transfer_results.json", SITE / "exp19_transfer_results.json"]:
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print("wrote", path, os.path.getsize(path))


if __name__ == "__main__":
    main()
