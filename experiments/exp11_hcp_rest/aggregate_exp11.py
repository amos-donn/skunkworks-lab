#!/usr/bin/env python3
"""Aggregate Experiment 11 model runs, paired split-design comparisons and
gap against the Experiment 9 / 996-subject rest result (0.4371).

Reads per-split JSON parts from ~/hcp_cache/exp10/results_exp10/parts/
(aggregate metrics only, no subject rows) and writes aggregate-only JSON to
experiments/results/. High/low accuracy is the pre-specified transformation
50% + arcsin(r)/pi, computed per split design and summarized across the 20
family-batch-grouped split designs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CACHE = Path.home() / "hcp_cache" / "exp10"
PARTS = CACHE / "results_exp10" / "parts"
RES = REPO / "experiments" / "results"
N_REPS = 20
N_FEATURES = 64620
N = 1079

MODELS = [
    "ridge_age_sex_motion",
    "ridge_age_sex",
    "ridge_age_sex_motion_icv",
    "ridge_age_sex_icv",
    "enet_age_sex_motion",
    "rbf_age_sex_motion",
]

COMPARISONS = [
    ("rbf_vs_ridge", "ridge_age_sex_motion", "rbf_age_sex_motion"),
    ("enet_vs_ridge", "ridge_age_sex_motion", "enet_age_sex_motion"),
    ("ridge_no_motion_vs_primary", "ridge_age_sex_motion", "ridge_age_sex"),
    ("ridge_add_icv_vs_primary", "ridge_age_sex_motion", "ridge_age_sex_motion_icv"),
    ("ridge_no_motion_add_icv_vs_primary", "ridge_age_sex_motion", "ridge_age_sex_icv"),
    ("ridge_add_icv_vs_no_motion", "ridge_age_sex", "ridge_age_sex_icv"),
]


def stat_block(vals, nd=6):
    a = np.asarray(vals, dtype=float)
    return {
        "median": round(float(np.median(a)), nd),
        "mean": round(float(np.mean(a)), nd),
        "min": round(float(np.min(a)), nd),
        "max": round(float(np.max(a)), nd),
        "ci95_low": round(float(np.percentile(a, 2.5)), nd),
        "ci95_high": round(float(np.percentile(a, 97.5)), nd),
        "n": int(len(a)),
    }


def load_model(name: str):
    parts = sorted(PARTS.glob(f"{name}_rep*.json"))
    if len(parts) < N_REPS:
        print(f"WARN {name}: only {len(parts)}/{N_REPS} parts")
        return None
    reps = []
    meta = None
    runtime = 0.0
    has_empirical = True
    for p in parts:
        d = json.loads(p.read_text())
        meta = meta or d.get("meta", {})
        m = d["metrics"]
        params = m.get("params", []) or []
        for prm in params:
            runtime += float(prm.get("sec", 0.0))
        if m.get("hi_lo_empirical") is None:
            has_empirical = False
        reps.append({
            "rep": int(m["rep"]),
            "r": float(m["r"]),
            "r2": float(m["r2"]),
            "mae": float(m["mae"]),
            "hi_lo_formula": float(m["hi_lo_formula"]),
            "fold_r": m.get("fold_r", []),
            "params": params,
        })
    reps.sort(key=lambda r: r["rep"])
    if [r["rep"] for r in reps] != list(range(N_REPS)):
        raise SystemExit(f"{name}: rep ids are not 0..{N_REPS - 1}")
    summary = {
        "n": N,
        "n_features": N_FEATURES,
        "n_reps": len(reps),
        "r": stat_block([r["r"] for r in reps]),
        "r2": stat_block([r["r2"] for r in reps]),
        "mae": stat_block([r["mae"] for r in reps], nd=4),
        "hi_lo_formula": stat_block([r["hi_lo_formula"] for r in reps], nd=4),
        "n_splits_r_gt_020": int(sum(r["r"] > 0.20 for r in reps)),
        "n_splits_r_gt_000": int(sum(r["r"] > 0.0 for r in reps)),
        "n_splits_r_ge_050": int(sum(r["r"] >= 0.50 for r in reps)),
        "runtime_s": round(runtime, 1),
    }
    model_meta = dict(meta or {})
    model_meta["experiment"] = "Experiment 11 - Full-cohort HCP-YA rest FC: family-batch folds, model and covariate checks"
    model_meta["model"] = name
    model_meta["n"] = N
    model_meta["n_features"] = N_FEATURES
    model_meta["n_reps"] = len(reps)
    model_meta["high_low_definition"] = "50% + arcsin(r)/pi using each split's r"
    # Recovered-log note for the ridge runs if present
    if any("recovered" in str(json.loads(p.read_text()).get("meta", {}).get("source", "")) for p in parts):
        model_meta["metrics_recovery_note"] = (
            "All 20 outer split designs ran to completion; per-split r, R2, MAE and high/low were "
            "recovered from the run log after a save-path error. Aggregate values are exact for those metrics."
        )
    return {"meta": model_meta, "summary": summary, "replicates": reps}


def compare(models: dict, key_a: str, key_b: str):
    a = models.get(key_a)
    b = models.get(key_b)
    if not a or not b:
        return None
    ra = {m["rep"]: m for m in a["replicates"]}
    rb = {m["rep"]: m for m in b["replicates"]}
    common = sorted(set(ra) & set(rb))
    if not common:
        return None

    def arr(field):
        return np.array([rb[i][field] - ra[i][field] for i in common], dtype=float)

    dr, dr2, dmae, dhf = arr("r"), arr("r2"), arr("mae"), arr("hi_lo_formula")
    return {
        "key_a": key_a,
        "key_b": key_b,
        "n_paired_reps": len(common),
        "median_r_a": round(float(np.median([ra[i]["r"] for i in common])), 6),
        "median_r_b": round(float(np.median([rb[i]["r"] for i in common])), 6),
        "median_delta_r_b_minus_a": round(float(np.median(dr)), 6),
        "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 6), round(float(np.percentile(dr, 97.5)), 6)],
        "n_reps_b_better_r": int(np.sum(dr > 0)),
        "median_delta_r2_b_minus_a": round(float(np.median(dr2)), 6),
        "median_delta_mae_b_minus_a": round(float(np.median(dmae)), 4),
        "median_delta_hi_lo_formula_b_minus_a": round(float(np.median(dhf)), 4),
    }


def main():
    cohort_stats = json.loads((CACHE / "cohort_stats.json").read_text())
    models = {}
    for name in MODELS:
        m = load_model(name)
        if m is not None:
            models[name] = m
            s = m["summary"]
            print(f"{name}: n={s['n']} r={s['r']['median']:.4f} "
                  f"[{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] "
                  f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} "
                  f"hi/lo={s['hi_lo_formula']['median']:.2f}%")

    exp9_path = RES / "exp9_results.json"
    ref = None
    if exp9_path.exists():
        e9 = json.loads(exp9_path.read_text())
        m9 = e9.get("models", {}).get("rest_fc_n996")
        if m9:
            s9 = m9["summary"]
            ref = {
                "source": "Experiment 9 aggregate (Exp 8 rest_fc_n996; 20 subject-unique 10-fold split designs)",
                "n": int(m9.get("n", 996)),
                "median_r": s9["r"]["median"],
                "r_ci95_across_splits": [s9["r"]["ci95_low"], s9["r"]["ci95_high"]],
                "median_r2": s9["r2"]["median"],
                "median_mae": s9["mae"]["median"],
                "median_hi_lo_formula": s9["hi_lo_formula"]["median"],
                "outer_cv": "20 random subject-unique 10-fold partitions",
            }
    gap = None
    primary = models.get("ridge_age_sex_motion")
    if primary and ref:
        ps = primary["summary"]
        gap = {
            "reference": ref,
            "full_primary": {
                "n": ps["n"],
                "median_r": ps["r"]["median"],
                "r_ci95_across_splits": [ps["r"]["ci95_low"], ps["r"]["ci95_high"]],
                "median_r2": ps["r2"]["median"],
                "median_mae": ps["mae"]["median"],
                "median_hi_lo_formula": ps["hi_lo_formula"]["median"],
            },
            "gap_r_full_minus_ref": round(float(ps["r"]["median"] - ref["median_r"]), 6),
            "gap_r2_full_minus_ref": round(float(ps["r2"]["median"] - ref["median_r2"]), 6),
            "gap_mae_full_minus_ref": round(float(ps["mae"]["median"] - ref["median_mae"]), 4),
            "note": (
                "Not paired: the reference used n=996 complete-case subjects with 20 subject-unique "
                "split designs, while the full result uses n=1,079 extracted rest subjects with 20 "
                "family-batch-grouped split designs. The gap combines sample-size/cohort-composition "
                "and fold-grouping differences."
            ),
        }
        gap["gap_r"] = gap["gap_r_full_minus_ref"]

    comparisons = {}
    for key, a, b in COMPARISONS:
        c = compare(models, a, b)
        if c:
            comparisons[key] = c

    out = {
        "meta": {
            "experiment": "Experiment 11 - Full-cohort HCP-YA rest FC: family-batch folds, model and covariate checks",
            "date": "2027-01-01",
            "n": N,
            "n_features": N_FEATURES,
            "target": "CogTotalComp_AgeAdj",
            "parcellation": "Glasser MMP1.0 360 cortical parcels; 64,620 edges; Fisher-z averaged across all available rest runs",
            "pre_registered_model": (
                "subject edge z-scoring -> inside each outer training fold, residualise edges and target on "
                "age, sex, motion_rest (training rows only, intercept included) -> standardise residual edges "
                "on training rows -> linear/kernel ridge on residual target -> add back linear covariate part; "
                "alpha tuned by inner 4-fold subject-unique CV (MSE), alphas 0.01..100000; outer CV = 20 random "
                "family-batch-grouped 10-fold partitions (whole family-disjoint batches per fold), seeds "
                "20261231 + 1000*rep"
            ),
            "sensitivity_models": {
                "ridge_age_sex": "head motion removed; covariates age, sex",
                "ridge_age_sex_motion_icv": "brain volume FS_IntraCranial_Vol added; covariates age, sex, motion_rest, ICV",
                "ridge_age_sex_icv": "head motion removed and brain volume added; covariates age, sex, ICV",
                "enet_age_sex_motion": "Dubois-style elastic net: fixed top-2000 edges by |corr| with outer-training residual target; ElasticNetCV l1_ratio 0.1/0.5/0.9, 10 alphas from 0.005*alpha_max to 0.8*alpha_max, inner 4-fold subject-unique CV; same target/covariates as primary",
                "rbf_age_sex_motion": "RBF kernel ridge: Gaussian kernel on standardised residual edges; gamma grid 0.25/0.5/1/2 x (1/median squared distance) and alpha grid 0.01..100000 tuned by inner 4-fold subject-unique CV on outer-training rows only; same target/covariates as primary",
            },
            "high_low_definition": "High/low accuracy = 50% + arcsin(r)/pi, computed per split design from that split's r and summarized as median across the 20 split designs.",
            "ci_note": "95% range is the 2.5-97.5 percentile of the metric across the 20 family-batch-grouped split designs (split-design spread, not a subject-sampling CI).",
            "family_grouping": {
                "source": "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit 02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; 20 family-disjoint batches built from HCP restricted Pedigree_ID)",
                "exact_leave_one_family_out": False,
                "note": "Exact family IDs / Pedigree_ID are restricted and absent from public files. The public 20 family-disjoint batches are a proxy. Whole batches are held out in each family-batch-grouped outer fold; exact leave-one-family-out remains unavailable.",
                "family_batch_summary": {
                    "n_batches": cohort_stats["family_batches_n"],
                    "batch_size_min": cohort_stats["family_batch_size_min"],
                    "batch_size_max": cohort_stats["family_batch_size_max"],
                    "batch_size_median": cohort_stats["family_batch_size_median"],
                    "n_subjects_mapped": cohort_stats["n"],
                },
            },
            "cohort": {
                "n": cohort_stats["n"],
                "run_counts": cohort_stats["run_counts"],
                "target_mean": cohort_stats["target_mean"],
                "target_sd": cohort_stats["target_sd"],
                "age_mean": cohort_stats["age_mean"],
                "male_fraction": cohort_stats["male_fraction"],
                "motion_rest_mean": cohort_stats["motion_rest_mean"],
                "icv_mean": cohort_stats["icv_mean"],
                "note": "All 1,079 subjects with extracted resting-state matrices; 1,005 have 4 runs, 11 have 3, 57 have 2 and 6 have 1; all available runs were averaged in Fisher-z. No subject rows are stored in the repository.",
            },
        },
        "models": models,
        "comparisons": comparisons,
        "gap_vs_exp9_996": gap,
        "what_is_unconfirmed": [
            "Exact leave-one-family-out / twin-pair validation: HCP Pedigree_ID is restricted; the public 20 family-disjoint batches are a proxy.",
            "The 996-subject reference (0.4371) used subject-unique splits and a slightly different complete-case cohort; the gap is not a paired comparison and combines sample size/cohort composition with fold grouping.",
            "One resting-state cohort only (HCP Young Adults); no independent-cohort replication.",
            "The other 20 split designs share the same subjects and the same 20 family batches; the 95% interval measures split-design spread, not sampling uncertainty across people.",
            "Elastic net uses training-fold univariate screening (top 2,000 edges) and a restricted alpha grid for tractability; other sparse or feature-selection models were not tested.",
            "Covariate variants change only the linear covariate set; nonlinear covariate effects and interactions were not tested.",
            "Empirical fold-median high/low accuracy was not saved for the ridge runs; high/low here is the pre-specified 50% + arcsin(r)/pi transformation of each split's r.",
        ],
    }
    RES.mkdir(parents=True, exist_ok=True)
    tmp = RES / "exp10_results.json.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(RES / "exp11_results.json")
    for name, m in models.items():
        (RES / f"exp11_{name}.json").write_text(json.dumps(m, indent=2))
    print("wrote", RES / "exp11_results.json", "models", len(models), "comparisons", len(comparisons))
    for k, v in comparisons.items():
        print(f"  {k}: delta r={v['median_delta_r_b_minus_a']:+.4f} "
              f"[{v['delta_r_ci95'][0]:+.4f},{v['delta_r_ci95'][1]:+.4f}], "
              f"better {v['n_reps_b_better_r']}/{v['n_paired_reps']}")
    if gap:
        print("  gap vs 996:", gap["gap_r_full_minus_ref"])


if __name__ == "__main__":
    main()
