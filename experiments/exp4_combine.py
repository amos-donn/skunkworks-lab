"""Combine Experiment 4 target-harmonisation and FIQ test-type split results."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from exp4_common import load_types, type_metadata

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"

DATASETS = [
    ("cc200", "ABIDE I CC200", "abide1", "/tmp/abide_exp/cc200_abide962.npz", None),
    ("cc400", "ABIDE I CC400", "abide1", "/tmp/abide_exp/cc400_abide962.npz", None),
    ("abide2_hcp", "ABIDE II HCP2016", "abide2", "/tmp/abide_exp/abide2_hcp379.npz", None),
    (
        "abide2_gordon",
        "ABIDE II Gordon2014",
        "abide2",
        "/tmp/abide_exp/abide2_hcp379.npz",
        "/tmp/abide_exp/exp3/abide2_gordon_raw.npy",
    ),
]
MODES = ["raw", "type_z", "site_z"]


def site_type_summary(cohort: str, base: str, raw: np.ndarray, fam: np.ndarray) -> dict:
    b = np.load(base, allow_pickle=True)
    sites = b["sites"].astype(str)
    out = {"raw": {}, "family": {}}
    for grouping, values in (("family", fam), ("raw", raw)):
        for group in sorted(set(values.tolist())):
            idx = np.where(values == group)[0]
            ss, cc = np.unique(sites[idx], return_counts=True)
            order = np.argsort(cc)[::-1]
            top = int(cc[order[0]])
            out[grouping][group] = {
                "n": int(len(idx)),
                "n_sites": int(len(ss)),
                "sites": {str(s): int(c) for s, c in zip(ss, cc)},
                "top_site": str(ss[order[0]]),
                "top_site_share": round(top / len(idx), 4),
            }
    site_families = {
        s: sorted(set(fam[sites == s].tolist()))
        for s in sorted(set(sites.tolist()))
    }
    out["site_n_families"] = {s: len(v) for s, v in site_families.items()}
    out["site_families"] = site_families
    out["n_sites_mixed_family"] = int(
        sum(1 for v in site_families.values() if len(v) > 1)
    )
    return out


def main() -> None:
    combined = {
        "meta": {
            "experiment": "Experiment 4 - Target harmonisation and FIQ test-type splits",
            "cohorts": {
                "abide1": "ABIDE I PCP CPAC cohort, n=962, 19 sites; FIQ test type from pcp phenotype FIQ_TEST_TYPE",
                "abide2": "ABIDE II DCAN cohort, n=866, 16 sites; baseline FIQ test type from public ABIDE II phenotype table (data-indi disease release)",
            },
            "target_modes": {
                "raw": "raw FIQ",
                "type_z": "FIQ z-scored inside FIQ test-type family (WASI, WISC, WAIS, OTHER) with outer-training mean/SD only; test predictions mapped back with training family stats (global training stats if family has <10 training subjects or invalid SD). Families: WASI (WASI/WASI-II); WISC (WISC*/HAWIK*); WAIS (WAIS*); OTHER (DAS, KBIT-2, WST, WPPSI, GIT, etc.); UNKNOWN separate.",
                "site_z": "FIQ z-scored inside scanning site with outer-training mean/SD only (sites with >=5 training subjects and valid SD; otherwise global training stats). Held-out sites have no site stats, so test predictions are mapped back to raw FIQ with global training mean/SD.",
            },
            "model": "Fixed Experiment 2/3 model, unchanged except the target transform. Subject edge z-scoring, confound residualisation of edges and target, inner 4-fold site-grouped ridge alpha tuning, covariate add-back. All target statistics, feature scaling, covariate models and tuning use outer-training data only.",
            "splits": "First 5 Experiment 2 random site-grouped 6-fold designs for target modes (SEED + 1000*rep, reps 0-4). Type-split models use the same seeds and site-grouped folds inside each test-type group (n_folds = min(6, group sites); groups with <=6 sites are leave-one-site-out and repeated seeds only permute fold labels).",
            "scoring": "Out-of-fold predictions mapped back to raw FIQ are scored against raw FIQ (r, R2, MAE, high/low formula 50% + arcsin(r)/pi, empirical high/low at training median). For type_z we also report r_harmonized: prediction and test target both in the training test-type z scale (training family mean/SD, no test labels used for scaling).",
            "type_split_rules": "Fixed raw-FIQ model run inside each FIQ test-type group with at least 30 people and at least 3 scanning sites; smaller or fewer-site groups are skipped and recorded.",
        },
        "datasets": {},
        "type_splits": {},
        "test_types": {},
        "confounding": {},
        "summary": {},
    }

    # Test type metadata and site confounding (once per cohort).
    for cohort, base, name in (
        ("abide1", "/tmp/abide_exp/cc200_abide962.npz", "cc200"),
        ("abide2", "/tmp/abide_exp/abide2_hcp379.npz", "abide2_hcp"),
    ):
        b = np.load(base, allow_pickle=True)
        ids = b["ids"].astype(str)
        raw, fam = load_types(cohort, ids)
        combined["test_types"][cohort] = type_metadata(ids, raw, fam)
        combined["confounding"][cohort] = site_type_summary(cohort, base, raw, fam)

    for key, label, cohort, base, features in DATASETS:
        dm = json.loads((RES / f"exp4_{key}.json").read_text())
        ds = {
            "label": label,
            "cohort": cohort,
            "n": dm["meta"]["n"],
            "n_sites": dm["meta"]["n_sites"],
            "n_edges": dm["meta"]["n_edges"],
            "n_reps": dm["meta"].get("reps", len(dm["results"]["raw"]["replicates"])),
            "results": {m: dm["results"][m]["summary"] for m in MODES if m in dm["results"]},
        }
        raw_r = ds["results"]["raw"]["r"]["median"]
        ds["gains_vs_raw_r"] = {
            m: round(ds["results"][m]["r"]["median"] - raw_r, 6)
            for m in ds["results"]
            if m != "raw"
        }
        combined["datasets"][key] = ds

        ts = json.loads((RES / f"exp4_type_splits_{key}.json").read_text())
        combined["type_splits"][key] = {
            "meta": ts["meta"],
            "groups": {
                grouping: {
                    g: {
                        "summary": v["summary"],
                        "note": v.get("note", ""),
                    }
                    for g, v in groups.items()
                }
                for grouping, groups in ts["groups"].items()
            },
            "skipped": ts["skipped"],
        }

    # Headline summaries.
    raw_r = {k: combined["datasets"][k]["results"]["raw"]["r"]["median"] for k in combined["datasets"]}
    best_mode_by_ds = {
        k: max(combined["datasets"][k]["results"], key=lambda m: combined["datasets"][k]["results"][m]["r"]["median"])
        for k in combined["datasets"]
    }
    best_target = {
        "raw_median_r": raw_r,
        "type_z_median_r": {k: combined["datasets"][k]["results"]["type_z"]["r"]["median"] for k in combined["datasets"]},
        "site_z_median_r": {k: combined["datasets"][k]["results"]["site_z"]["r"]["median"] for k in combined["datasets"]},
        "type_z_harmonized_r": {k: combined["datasets"][k]["results"]["type_z"]["r_harmonized"]["median"] for k in combined["datasets"]},
        "raw_harmonized_r": {k: combined["datasets"][k]["results"]["raw"]["r_harmonized"]["median"] for k in combined["datasets"]},
        "site_z_harmonized_r": {k: combined["datasets"][k]["results"]["site_z"]["r_harmonized"]["median"] for k in combined["datasets"]},
        "best_mode_by_dataset": best_mode_by_ds,
        "gains_vs_raw": {k: combined["datasets"][k]["gains_vs_raw_r"] for k in combined["datasets"]},
        "any_target_beats_raw": {
            k: bool(any(v > 0 for m, v in combined["datasets"][k]["gains_vs_raw_r"].items() if m in ("type_z", "site_z")))
            for k in combined["datasets"]
        },
    }
    # Best type-split group per dataset (family and raw_type) for context.
    type_best = {}
    for k, ts in combined["type_splits"].items():
        for grouping in ("family", "raw_type"):
            groups = ts["groups"][grouping]
            if not groups:
                continue
            g = max(groups, key=lambda name: groups[name]["summary"]["r"]["median"])
            s = groups[g]["summary"]
            type_best[f"{k}:{grouping}"] = {
                "group": g,
                "n": s["n"],
                "n_sites": s["n_sites"],
                "median_r": s["r"]["median"],
                "raw_full_cohort_r": raw_r[k],
                "diff_vs_full": round(s["r"]["median"] - raw_r[k], 6),
                "hi_lo_formula": s["hi_lo_formula"]["median"],
                "hi_lo_empirical": s["hi_lo_empirical"]["median"],
                "n_splits_ge_050": s["n_splits_r_ge_050"],
                "note": ts["groups"][grouping][g].get("note", ""),
            }
    combined["summary"] = {
        "best_target": best_target,
        "best_type_group": type_best,
        "target_choice": "raw FIQ (neither type_z nor site_z improved median r on any dataset; type_z hurt raw-scale r and site_z was slightly lower than raw)",
        "owner_targets": {
            "new_owner_target_r_ge_050": False,
            "max_median_r": max(raw_r.values()),
            "max_dataset": max(raw_r, key=raw_r.get),
            "best_type_split_median_r": max(v["median_r"] for v in type_best.values()),
            "checkpoint_high_lo_formula_65pct": False,
            "goal_high_lo_formula_90pct": False,
        },
    }

    out = RES / "exp4_results.json"
    out.write_text(json.dumps(combined, indent=2))
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print(json.dumps(combined["summary"], indent=2))


if __name__ == "__main__":
    main()
