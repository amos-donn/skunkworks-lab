"""Experiment 5 - Honest reliability ceiling for IQ prediction from 6-minute scans.

Model: observed r = r_true * sqrt(rel_brain * rel_iq).

We calibrate r_true from the published HCP figure: observed r = 0.457 at high
reliability, using 60-minute FC reliability 0.96 and NIH Toolbox IQ composite
reliability 0.86 (total) or 0.79 (fluid). We then plug in the brain reliability
values measured in Experiment 3 (split-half and test-retest) and the published
6-minute resting-state edge ICC of 0.29.

No estimate here beats the 0.457 record. The analysis estimates what reliability
allows; it is not a claim that 0.457 is beaten on any dataset or estimate.
Files read: Experiment 3 reliability JSONs and exp3_results.json.
Writes: experiments/results/exp5_ceiling.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"

# Published inputs supplied with this experiment.
HCP_OBSERVED_R = 0.457
HCP_60MIN_FC_RELIABILITY = 0.96  # published value is above 0.96; use lower bound
SIX_MIN_REST_EDGE_ICC = 0.29
NIH_FLUID_RELIABILITY = 0.79
NIH_TOTAL_RELIABILITY = 0.86

TARGETS = [0.50, 0.71, 0.95]


def r_true_from_observed(r_obs: float, rel_brain: float, rel_iq: float) -> float:
    return r_obs / math.sqrt(rel_brain * rel_iq)


def attainable_r(r_true: float, rel_brain: float, rel_iq: float) -> float:
    return r_true * math.sqrt(rel_brain * rel_iq)


def r6(x: float) -> float:
    return round(float(x), 6)


def main() -> None:
    r_true_total = r_true_from_observed(
        HCP_OBSERVED_R, HCP_60MIN_FC_RELIABILITY, NIH_TOTAL_RELIABILITY
    )
    r_true_fluid = r_true_from_observed(
        HCP_OBSERVED_R, HCP_60MIN_FC_RELIABILITY, NIH_FLUID_RELIABILITY
    )

    # Load Experiment 3 reliability results.
    sh_cc200 = json.loads((RES / "reliability_cc200_split_half.json").read_text())["split_half"]
    sh_cc400 = json.loads((RES / "reliability_cc400_split_half.json").read_text())["split_half"]
    sh_abide2 = json.loads((RES / "reliability_abide2_split_half.json").read_text())["split_half"]
    tr = json.loads((RES / "reliability_abide2_test_retest.json").read_text())

    exp3_reliability = {
        "split_half": {
            "cc200": {v: sh_cc200[v]["median"] for v in sh_cc200},
            "cc400": {v: sh_cc400[v]["median"] for v in sh_cc400},
            "abide2_hcp": {v: sh_abide2["hcp"][v]["median"] for v in sh_abide2["hcp"]},
            "abide2_gordon": {v: sh_abide2["gordon"][v]["median"] for v in sh_abide2["gordon"]},
        },
        "test_retest": {
            "n_pairs": tr["n_pairs"],
            "abide2_hcp": {v: tr["test_retest"]["hcp"][v]["median"] for v in tr["test_retest"]["hcp"]},
            "abide2_gordon": {v: tr["test_retest"]["gordon"][v]["median"] for v in tr["test_retest"]["gordon"]},
            "note": "18 ABIDE II DCAN pairs; only 1 of 18 is in the 866-person model cohort",
        },
    }

    # Brain reliability scenarios, all using raw Fisher-z edge vectors for the
    # primary rows. Published 6-min ICC is the literature benchmark.
    scenarios = [
        (
            "published_6min_rest_edge_icc",
            SIX_MIN_REST_EDGE_ICC,
            "Published 6-minute resting-state edge ICC",
            "published HCP/resting-state figure supplied with this experiment; approximate",
        ),
        (
            "exp3_test_retest_abide2_hcp_raw",
            exp3_reliability["test_retest"]["abide2_hcp"]["raw_fisher"],
            "Experiment 3 test-retest, ABIDE II HCP2016 raw Fisher-z",
            "18 pairs; only 1 of 18 pairs is in the 866-person model cohort",
        ),
        (
            "exp3_test_retest_abide2_gordon_raw",
            exp3_reliability["test_retest"]["abide2_gordon"]["raw_fisher"],
            "Experiment 3 test-retest, ABIDE II Gordon2014 raw Fisher-z",
            "18 pairs; only 1 of 18 pairs is in the 866-person model cohort",
        ),
        (
            "exp3_split_half_abide2_hcp_raw",
            exp3_reliability["split_half"]["abide2_hcp"]["raw_fisher"],
            "Experiment 3 split-half, ABIDE II HCP2016 raw Fisher-z",
            "first vs second half of usable frames; shared session noise, not day-to-day test-retest",
        ),
        (
            "exp3_split_half_abide2_gordon_raw",
            exp3_reliability["split_half"]["abide2_gordon"]["raw_fisher"],
            "Experiment 3 split-half, ABIDE II Gordon2014 raw Fisher-z",
            "first vs second half of usable frames; shared session noise, not day-to-day test-retest",
        ),
        (
            "exp3_split_half_abide1_cc400_raw",
            exp3_reliability["split_half"]["cc400"]["raw_fisher"],
            "Experiment 3 split-half, ABIDE I CC400 raw Fisher-z",
            "first vs second half of usable frames; shared session noise, not day-to-day test-retest",
        ),
        (
            "exp3_split_half_abide1_cc200_raw",
            exp3_reliability["split_half"]["cc200"]["raw_fisher"],
            "Experiment 3 split-half, ABIDE I CC200 raw Fisher-z",
            "first vs second half of usable frames; shared session noise, not day-to-day test-retest",
        ),
        (
            "reference_hcp_60min_fc",
            HCP_60MIN_FC_RELIABILITY,
            "Reference: published HCP 60-minute FC reliability (0.96 lower bound)",
            "calibration point: reproduces 0.457 with total IQ reliability 0.86 and with fluid 0.79 if r_true is calibrated to that composite",
        ),
    ]

    attainable_rows = []
    for key, rel_brain, label, note in scenarios:
        # Same composite reliability at both calibration and target end.
        r_attain_total = attainable_r(r_true_total, rel_brain, NIH_TOTAL_RELIABILITY)
        r_attain_fluid = attainable_r(r_true_fluid, rel_brain, NIH_FLUID_RELIABILITY)
        # If the published 0.457 calibration used total IQ (0.86) but the ABIDE
        # FIQ scale behaves like fluid IQ (0.79), this cross-check applies.
        r_attain_cross = attainable_r(r_true_total, rel_brain, NIH_FLUID_RELIABILITY)
        attainable_rows.append(
            {
                "scenario": key,
                "label": label,
                "note": note,
                "rel_brain": r6(rel_brain),
                "attainable_r_iq_total_0.86": r6(r_attain_total),
                "attainable_r_iq_fluid_0.79": r6(r_attain_fluid),
                "attainable_r_if_calibrated_total_but_abide_iq_fluid": r6(r_attain_cross),
                "ratio_to_hcp_record_0.457": r6(r_attain_total / HCP_OBSERVED_R),
                "below_hcp_record": bool(r_attain_total < HCP_OBSERVED_R),
            }
        )

    # Target requirements.
    target_rows = []
    for t in TARGETS:
        req_rtrue_6min_total = t / math.sqrt(SIX_MIN_REST_EDGE_ICC * NIH_TOTAL_RELIABILITY)
        req_rtrue_6min_fluid = t / math.sqrt(SIX_MIN_REST_EDGE_ICC * NIH_FLUID_RELIABILITY)
        req_rtrue_testretest_hcp_total = t / math.sqrt(
            exp3_reliability["test_retest"]["abide2_hcp"]["raw_fisher"] * NIH_TOTAL_RELIABILITY
        )
        req_rtrue_testretest_gordon_total = t / math.sqrt(
            exp3_reliability["test_retest"]["abide2_gordon"]["raw_fisher"] * NIH_TOTAL_RELIABILITY
        )
        req_rtrue_cc200_sh_total = t / math.sqrt(
            exp3_reliability["split_half"]["cc200"]["raw_fisher"] * NIH_TOTAL_RELIABILITY
        )
        req_rtrue_hcp60_total = t / math.sqrt(HCP_60MIN_FC_RELIABILITY * NIH_TOTAL_RELIABILITY)
        req_relbrain_at_calibrated = (
            (t / r_true_total) ** 2 / NIH_TOTAL_RELIABILITY
        )
        req_reliq_perfect_brain = (t / r_true_total) ** 2
        req_reliq_hcp60_brain = (t / r_true_total) ** 2 / HCP_60MIN_FC_RELIABILITY
        target_rows.append(
            {
                "target_observed_r": t,
                "r_squared": r6(t * t),
                "required_r_true_at_6min_icc_0.29_iq_total": r6(req_rtrue_6min_total),
                "required_r_true_at_6min_icc_0.29_iq_fluid": r6(req_rtrue_6min_fluid),
                "required_r_true_at_exp3_testretest_hcp_iq_total": r6(req_rtrue_testretest_hcp_total),
                "required_r_true_at_exp3_testretest_gordon_iq_total": r6(req_rtrue_testretest_gordon_total),
                "required_r_true_at_exp3_split_half_cc200_iq_total": r6(req_rtrue_cc200_sh_total),
                "required_r_true_at_hcp_60min_iq_total": r6(req_rtrue_hcp60_total),
                "required_brain_reliability_at_calibrated_r_true_iq_total": r6(req_relbrain_at_calibrated),
                "required_brain_reliability_is_possible_le_1": bool(req_relbrain_at_calibrated <= 1.0),
                "required_iq_reliability_at_calibrated_r_true_perfect_brain": r6(req_reliq_perfect_brain),
                "required_iq_reliability_at_calibrated_r_true_hcp60_brain": r6(req_reliq_hcp60_brain),
                "required_iq_reliability_is_possible_le_1_perfect_brain": bool(req_reliq_perfect_brain <= 1.0),
                "required_r_true_le_1_at_6min_icc_0.29_iq_total": bool(req_rtrue_6min_total <= 1.0),
                "required_r_true_le_1_at_hcp_60min_iq_total": bool(req_rtrue_hcp60_total <= 1.0),
                "possible_at_6min_icc_0.29_with_r_true_le_1": bool(req_rtrue_6min_total <= 1.0),
            }
        )

    # Compare observed ABIDE model results from Experiment 3 (raw and best).
    d3 = json.loads((RES / "exp3_results.json").read_text())
    obs3 = {}
    for ds in ("cc200", "cc400", "abide2_hcp", "abide2_gordon"):
        res = d3["datasets"][ds]["results"]
        raw_r = res["raw_fisher"]["r"]["median"]
        best_v = max(res, key=lambda v: res[v]["r"]["median"])
        obs3[ds] = {
            "raw_fisher_r": raw_r,
            "best_variant": best_v,
            "best_variant_r": res[best_v]["r"]["median"],
        }

    # The calibration identity and same-composite identity checks.
    checks = {
        "calibration_total_reproduces_0.457": abs(
            attainable_r(r_true_total, HCP_60MIN_FC_RELIABILITY, NIH_TOTAL_RELIABILITY)
            - HCP_OBSERVED_R
        )
        < 1e-9,
        "calibration_fluid_reproduces_0.457": abs(
            attainable_r(r_true_fluid, HCP_60MIN_FC_RELIABILITY, NIH_FLUID_RELIABILITY)
            - HCP_OBSERVED_R
        )
        < 1e-9,
        "max_attainable_with_calibrated_r_true_and_iq_total_perfect_brain": r6(
            attainable_r(r_true_total, 1.0, NIH_TOTAL_RELIABILITY)
        ),
        "max_attainable_with_calibrated_r_true_and_iq_fluid_perfect_brain": r6(
            attainable_r(r_true_fluid, 1.0, NIH_FLUID_RELIABILITY)
        ),
        "abide_rows_below_hcp_record": all(
            row["below_hcp_record"]
            for row in attainable_rows
            if row["scenario"] != "reference_hcp_60min_fc"
        ),
    }

    out = {
        "meta": {
            "experiment": "Experiment 5 - Honest reliability ceiling",
            "date": "2026-12-31",
            "formula": "r_observed = r_true * sqrt(rel_brain * rel_iq)",
            "published_inputs": {
                "hcp_observed_r": HCP_OBSERVED_R,
                "hcp_60min_fc_reliability": HCP_60MIN_FC_RELIABILITY,
                "hcp_60min_fc_note": "published figure is above 0.96; we use 0.96 as the lower bound",
                "published_6min_rest_edge_icc": SIX_MIN_REST_EDGE_ICC,
                "nih_toolbox_fluid_reliability": NIH_FLUID_RELIABILITY,
                "nih_toolbox_total_reliability": NIH_TOTAL_RELIABILITY,
            },
            "claim": "No estimate here beats the 0.457 record. The analysis estimates what reliability allows, not a new record.",
            "sources": [
                "HCP 0.457 observed r and 60-minute FC reliability >0.96, 6-minute rest edge ICC ~0.29, NIH Toolbox fluid 0.79 and total 0.86 are published inputs supplied with this experiment.",
                "Experiment 3 split-half and test-retest edge reliability JSONs in experiments/results/.",
                "Experiment 3 model r values in experiments/results/exp3_results.json.",
            ],
            "caveats": [
                "The attenuation model assumes classical measurement error with independent errors and the same true-score correlation; it is a benchmark, not a strict bound on every observed model r.",
                "Experiment 3 test-retest has only 18 ABIDE II pairs and only 1 of 18 is in the 866-person model cohort; split-half shares session noise and is not day-to-day reliability.",
                "The 0.457 calibration uses the published HCP figure supplied by the owner; we did not re-derive that record from raw HCP data.",
                "The ABIDE II best observed median r (0.3955, motion scrubbing) is above the 0.258-0.352 attenuation range from Experiment 3's own brain reliabilities. It is still below the 0.457 record. This gap means the simple attenuation model is approximate and the model may pick up non-brain variance (for example age, sex, motion or cohort differences); it is not evidence that the record is beaten.",
            ],
        },
        "calibration": {
            "iq_total_0.86": {
                "rel_brain_hcp_60min": HCP_60MIN_FC_RELIABILITY,
                "rel_iq": NIH_TOTAL_RELIABILITY,
                "r_true": r6(r_true_total),
                "max_observed_if_brain_reliability_1": r6(
                    attainable_r(r_true_total, 1.0, NIH_TOTAL_RELIABILITY)
                ),
            },
            "iq_fluid_0.79": {
                "rel_brain_hcp_60min": HCP_60MIN_FC_RELIABILITY,
                "rel_iq": NIH_FLUID_RELIABILITY,
                "r_true": r6(r_true_fluid),
                "max_observed_if_brain_reliability_1": r6(
                    attainable_r(r_true_fluid, 1.0, NIH_FLUID_RELIABILITY)
                ),
            },
        },
        "exp3_reliability": exp3_reliability,
        "attainable_r_by_scenario": attainable_rows,
        "targets": target_rows,
        "observed_abide_model_r": obs3,
        "checks": checks,
    }

    out_path = RES / "exp5_ceiling.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {out_path}")
    print(f"r_true (IQ total 0.86) = {r_true_total:.4f}; r_true (IQ fluid 0.79) = {r_true_fluid:.4f}")
    print("\nAttainable observed r:")
    for row in attainable_rows:
        print(
            f"  {row['scenario']:36s} rel_brain={row['rel_brain']:.4f} "
            f"r(total)={row['attainable_r_iq_total_0.86']:.4f} "
            f"r(fluid)={row['attainable_r_iq_fluid_0.79']:.4f}"
        )
    print("\nTarget requirements:")
    for row in target_rows:
        print(
            f"  r={row['target_observed_r']:.2f}: r_true needed at 6-min ICC 0.29={row['required_r_true_at_6min_icc_0.29_iq_total']:.3f}; "
            f"at HCP 60-min={row['required_r_true_at_hcp_60min_iq_total']:.3f}; "
            f"brain reliability needed at calibrated r_true={row['required_brain_reliability_at_calibrated_r_true_iq_total']:.2f}"
        )
    print("\nChecks:", checks)


if __name__ == "__main__":
    main()
