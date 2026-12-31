"""Combine Experiment 3 model and reliability results into one JSON for the site."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"
OUT = RES / "exp3_results.json"
N_SPLITS = 5

VARIANTS = ["raw_fisher", "partial_corr", "cov_shrinkage", "motion_scrub"]
DATASETS = {
    "cc200": {"label": "ABIDE I · CC200", "n": 962, "sites": 19, "edges": 19900},
    "cc400": {"label": "ABIDE I · CC400", "n": 962, "sites": 19, "edges": 76636},
    "abide2_hcp": {"label": "ABIDE II · HCP2016", "n": 866, "sites": 16, "edges": 71631},
    "abide2_gordon": {"label": "ABIDE II · Gordon2014", "n": 866, "sites": 16, "edges": 61776},
}


def summary_from_reps(reps: list[dict], meta: dict) -> dict:
    """Summary with the same metric definitions as exp3_model.py."""

    def stat(key):
        v = np.array([m[key] for m in reps], dtype=float)
        return {
            "median": round(float(np.median(v)), 6),
            "q25": round(float(np.percentile(v, 25)), 6),
            "q75": round(float(np.percentile(v, 75)), 6),
            "min": round(float(v.min()), 6),
            "max": round(float(v.max()), 6),
            "mean": round(float(v.mean()), 6),
        }

    rvals = np.array([m["r"] for m in reps])
    return {
        "n": meta["n"],
        "n_sites": meta["sites"],
        "n_edges": meta["edges"],
        "n_reps": len(reps),
        "r": stat("r"),
        "r2": stat("r2"),
        "mae": stat("mae"),
        "hi_lo_formula": stat("hi_lo_formula"),
        "hi_lo_empirical": stat("hi_lo_empirical"),
        "within_10": stat("within_10"),
        "within_15": stat("within_15"),
        "n_splits_r_gt_020": int((rvals > 0.20).sum()),
        "n_splits_r_gt_000": int((rvals > 0.0).sum()),
    }


def main() -> None:
    results = {}
    # Raw Fisher-z references on CC200, CC400 and ABIDE II HCP2016 are the
    # exact Experiment 2 raw results, restricted to the first N_SPLITS designs.
    raw_refs = {
        "cc200": RES / "exp2_cc200.json",
        "cc400": RES / "exp2_cc400.json",
        "abide2_hcp": RES / "exp2_abide2.json",
    }
    for ds, meta in DATASETS.items():
        ds_res = {}
        for v in VARIANTS:
            if ds in raw_refs and v == "raw_fisher":
                p = raw_refs[ds]
            else:
                p = RES / f"exp3_{ds}_{v}.json"
            if not p.exists():
                raise SystemExit(f"missing {p}")
            d = json.loads(p.read_text())
            reps = d["replicates"][:N_SPLITS]
            s = summary_from_reps(reps, meta)
            if ds in raw_refs and v == "raw_fisher":
                s["source"] = f"Experiment 2 raw Fisher-z, first {N_SPLITS} split designs"
            ds_res[v] = s
        results[ds] = {**meta, "results": ds_res}

    split_half = {}
    for ds, fn, key in [
        ("cc200", "reliability_cc200_split_half.json", None),
        ("cc400", "reliability_cc400_split_half.json", None),
        ("abide2_hcp", "reliability_abide2_split_half.json", "hcp"),
        ("abide2_gordon", "reliability_abide2_split_half.json", "gordon"),
    ]:
        p = RES / fn
        if not p.exists():
            raise SystemExit(f"missing {p}")
        d = json.loads(p.read_text())
        split_half[ds] = d["split_half"][key] if key else d["split_half"]
    tr_path = RES / "reliability_abide2_test_retest.json"
    if not tr_path.exists():
        raise SystemExit(f"missing {tr_path}")
    tr = json.loads(tr_path.read_text())
    test_retest = {
        "n_pairs": tr["n_pairs"],
        "pairs": tr["pairs"],
        "sample_note": "Only 1 of the 18 test-retest pairs (28705) is in the 866-person ABIDE II model cohort; the other 17 are additional ABIDE II DCAN subjects (UPSMLong follow-up) outside it.",
        "abide2_hcp": tr["test_retest"]["hcp"],
        "abide2_gordon": tr["test_retest"]["gordon"],
    }
    out = {
        "meta": {
            "experiment": "Exp 3 - denoising ceiling and reliability",
            "fixed_model": "Experiment 2 pre-registered model (unchanged)",
            "n_splits": N_SPLITS,
            "variants": {
                "raw_fisher": "Fisher-z Pearson correlation on all frames (Exp 2 reference)",
                "partial_corr": "Partial correlation from inverse of Ledoit-Wolf shrunk covariance (ridge 1e-6), Fisher-z",
                "cov_shrinkage": "Ledoit-Wolf covariance shrinkage of ROI correlations, Fisher-z",
                "motion_scrub": "Pearson Fisher-z after censoring frames with FD > 0.5 mm (minimum 50 frames; 50 lowest-FD fallback)",
            },
            "reliability": {
                "split_half": "Pearson r between edge vectors from first and second half of usable frames; median across people",
                "test_retest": "Pearson r between edge vectors from baseline and follow-up sessions; 18 ABIDE II DCAN pairs (only 1 in the 866-person model cohort; 17 additional UPSMLong subjects), median",
            },
        },
        "datasets": results,
        "split_half": split_half,
        "test_retest": test_retest,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT} (n_splits={N_SPLITS})")
    for ds in DATASETS:
        print("\n", ds)
        for v, s in results[ds]["results"].items():
            print(
                f"  {v:14s} r={s['r']['median']:.4f} "
                f"hi/lo={s['hi_lo_formula']['median']:.2f}% "
                f"emp={s['hi_lo_empirical']['median']:.2f}% "
                f"splits>0.20={s['n_splits_r_gt_020']}/{s['n_reps']}"
            )
    print("\nsplit-half:", {k: {v: d[v]["median"] for v in VARIANTS} for k, d in split_half.items()})
    print(
        "test-retest:",
        {k: {v: test_retest[k][v]["median"] for v in VARIANTS} for k in ("abide2_hcp", "abide2_gordon")},
    )


if __name__ == "__main__":
    main()
