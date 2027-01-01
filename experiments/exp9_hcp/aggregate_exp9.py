"""Aggregate Experiment 9 JSON files into experiments/results/exp9_results.json.

Merges new Exp 9 model runs with the relevant Exp 8 reference models (same
pre-registered design) so the site and notebook can show both side by side.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"

EXP8_REFERENCE = [
    "task_activation_n996",
    "rest_fc_n500",
    "rest_fc_n750",
    "rest_fc_n996",
    "rel_activation_n979",
    "task_activation_rel979",
    "stack_task_rel_n979",
    "full_stack_n979",
]


def summarize_entry(p: Path, reference: str) -> dict:
    d = json.loads(p.read_text())
    meta = d["meta"]
    summary = d["summary"]
    return {
        "model": meta.get("model", ""),
        "n": int(meta.get("n", summary.get("n", 0))),
        "description": meta.get("description", ""),
        "n_features": meta.get("n_features", summary.get("n_features")),
        "feature_blocks": meta.get("feature_blocks", []),
        "covariates": meta.get("covariates", []),
        "outer_cv": meta.get("outer_cv", ""),
        "outer_cv_description": meta.get("outer_cv_description", ""),
        "subset": meta.get("subset", ""),
        "subset_rule": meta.get("subset_rule", ""),
        "target_mean": meta.get("target_mean"),
        "target_sd": meta.get("target_sd"),
        "age_mean": meta.get("age_mean"),
        "male_fraction": meta.get("male_fraction"),
        "motion_task_mean": meta.get("motion_task_mean"),
        "motion_rest_mean": meta.get("motion_rest_mean"),
        "motion_social_mean": meta.get("motion_social_mean"),
        "family_grouping_source": meta.get("family_grouping_source"),
        "family_batch_summary": meta.get("family_batch_summary"),
        "row_start": meta.get("row_start"),
        "row_end": meta.get("row_end"),
        "summary": summary,
        "replicates": d.get("replicates", []),
        "source": p.name,
        "reference": reference,
    }


def prefix_stats(subjects, y, age, sex, motion, start, end):
    sl = slice(start, end)
    yy, aa, ss, mm = y[sl], age[sl], sex[sl], motion[sl]
    return {
        "row_start": start,
        "row_end": end,
        "n": end - start,
        "target_mean": round(float(yy.mean()), 3),
        "target_sd": round(float(yy.std()), 3),
        "age_mean": round(float(aa.mean()), 3),
        "male_fraction": round(float(ss.mean()), 4),
        "motion_rest_mean": round(float(mm.mean()), 4),
        "corr_target_motion_rest": round(float(np.corrcoef(yy, mm)[0, 1]), 4),
        "corr_target_age": round(float(np.corrcoef(yy, aa)[0, 1]), 4),
    }


def paired_compare(models: dict, key_a: str, key_b: str) -> dict | None:
    if key_a not in models or key_b not in models:
        return None
    a = models[key_a]["replicates"]
    b = models[key_b]["replicates"]
    if not a or len(a) != len(b):
        return None
    by_rep_a = {r["rep"]: r for r in a}
    by_rep_b = {r["rep"]: r for r in b}
    common = sorted(set(by_rep_a) & set(by_rep_b))
    if not common:
        return None
    dr = np.array([by_rep_b[i]["r"] - by_rep_a[i]["r"] for i in common], dtype=float)
    dr2 = np.array([by_rep_b[i]["r2"] - by_rep_a[i]["r2"] for i in common], dtype=float)
    dmae = np.array([by_rep_b[i]["mae"] - by_rep_a[i]["mae"] for i in common], dtype=float)
    return {
        "key_a": key_a,
        "key_b": key_b,
        "n_paired_reps": len(common),
        "median_r_a": round(float(np.median([by_rep_a[i]["r"] for i in common])), 4),
        "median_r_b": round(float(np.median([by_rep_b[i]["r"] for i in common])), 4),
        "median_delta_r_b_minus_a": round(float(np.median(dr)), 4),
        "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
        "n_reps_b_better_r": int(np.sum(dr > 0)),
        "median_delta_r2_b_minus_a": round(float(np.median(dr2)), 4),
        "median_delta_mae_b_minus_a": round(float(np.median(dmae)), 3),
    }


def main() -> None:
    exp8 = json.loads((RES / "exp8_results.json").read_text())
    models = {}
    for key in EXP8_REFERENCE:
        if key in exp8["models"]:
            m = dict(exp8["models"][key])
            m["reference"] = "exp8 (commit bf2feb7)"
            m["source"] = m.get("source", f"exp8_{key}.json")
            models[key] = m

    exp9_files = sorted(
        p for p in RES.glob("exp9_*.json")
        if p.name != "exp9_results.json" and not p.name.endswith(".tmp")
    )
    for p in exp9_files:
        key = p.stem[len("exp9_"):]
        models[key] = summarize_entry(p, "exp9")

    # Rest curve: n=300 from Exp 9 (reproduction of Exp 7), n=500/750/996 from Exp 8.
    curves = {}
    rest_curve = []
    for key in ["rest_fc_n300", "rest_fc_n500", "rest_fc_n750", "rest_fc_n996"]:
        if key in models:
            rest_curve.append({"n": models[key]["n"], "key": key})
    rest_curve.sort(key=lambda x: x["n"])
    curves["rest_fc"] = rest_curve

    # Prefix and disjoint-block composition context.
    cohort = json.load(open(Path.home() / "hcp_cache" / "exp8" / "cohort.json"))
    rows = cohort["subjects"]
    y = np.array([r["y_total"] for r in rows], dtype=float)
    age = np.array([r["age"] for r in rows], dtype=float)
    sex = np.array([r["sex"] for r in rows], dtype=float)
    m_rest = np.array([r["motion_rest"] for r in rows], dtype=float)
    rest_context = {
        "prefixes": [prefix_stats(None, y, age, sex, m_rest, 0, n) for n in [300, 500, 750, 996]],
        "blocks": [
            prefix_stats(None, y, age, sex, m_rest, a, b)
            for a, b in [(0, 300), (300, 500), (500, 750), (750, 996)]
        ],
        "note": (
            "Prefixes are nested (the first n sorted complete subjects); blocks are disjoint "
            "contiguous cohort rows. Exp 9 reran rest on n=300 with the identical Exp 8 design and "
            "reproduced the earlier Exp 7 median r=0.2268 exactly."
        ),
    }
    rest_blocks = []
    for key in sorted(k for k in models if k.startswith("rest_fc_block")):
        m = models[key]
        rest_blocks.append({
            "key": key,
            "row_start": m.get("row_start"),
            "row_end": m.get("row_end"),
            "n": m["n"],
            "r": m["summary"]["r"],
            "r2": m["summary"]["r2"]["median"],
            "mae": m["summary"]["mae"]["median"],
        })
    rest_blocks.sort(key=lambda x: (x["row_start"] if x["row_start"] is not None else 0))

    # Family summary copied from a family10 model if present (no subject IDs).
    family_summary = None
    family_source = None
    for key in ["task_activation_family10_n996", "stack_task_rel_family10_n979"]:
        if key in models:
            family_summary = models[key].get("family_batch_summary") or family_summary
            family_source = models[key].get("family_grouping_source") or family_source

    comparisons = {
        "family10_task_vs_subject_u": {
            "subject_key": "task_activation_n996",
            "family_key": "task_activation_family10_n996",
            "lobo_key": "task_activation_lobo_n996",
        },
        "family10_stack_vs_subject_u": {
            "subject_key": "stack_task_rel_n979",
            "family_key": "stack_task_rel_family10_n979",
            "lobo_key": "stack_task_rel_lobo_n979",
        },
        "social_stack_minus_task_same_subset": paired_compare(
            models, "task_activation_socialsubset_n987", "stack_task_social_n987"
        ),
        "social_alone_minus_task_same_subset": paired_compare(
            models, "task_activation_socialsubset_n987", "social_activation_n987"
        ),
        "schaefer200_minus_glassser360": paired_compare(
            models, "task_activation_n996", "task_schaefer200_n996"
        ),
    }

    out = {
        "meta": {
            "experiment": "Exp 9 - Family-grouped folds, rest gap, SOCIAL task, Schaefer-200 atlas",
            "date": "2027-01-01",
            "n_full": 996,
            "n_relational": 979,
            "n_social": 987,
            "target": "CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted)",
            "pre_registered_model": (
                "per-block subject z-score -> confound residualisation of X and target with covariate add-back -> "
                "ridge alpha tuned by inner 4-fold subject-unique CV (MSE, alphas 0.01..100000) -> outer CV "
                "(20 random subject-unique 10-fold partitions; Exp 9 adds family-batch-grouped 10-fold and "
                "leave-one-family-batch-out)"
            ),
            "ci_note": (
                "95% CI is the 2.5-97.5 percentile range of the metric across the 20 random split designs. "
                "Leave-one-family-batch-out is one deterministic design, so it has a point estimate only "
                "(no split-design CI)."
            ),
            "family_grouping": {
                "source": family_source or (
                    "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit "
                    "02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; 20 family-disjoint batches built from HCP restricted Pedigree_ID)"
                ),
                "exact_leave_one_family_out": False,
                "note": (
                    "Exact family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from the "
                    "open behavioral and session CSVs. The public 20 family-disjoint batches are the strongest "
                    "available proxy. Family-batch-grouped 10-fold CV puts whole batches in each outer fold; "
                    "leave-one-family-batch-out holds out each batch in turn. Inner alpha tuning stays "
                    "subject-unique inside outer training, identical to the pre-registered design."
                ),
                "family_batch_summary": family_summary,
            },
            "rest_gap": rest_context,
            "social_contrast": (
                "SOCIAL TOM minus RANDOM = contrast 6 (cope6), level-2 MSMAll, 360 Glasser parcels; "
                "motion covariate = mean relative RMS of tfMRI_SOCIAL_LR and _RL runs; "
                "987/996 complete subjects available"
            ),
            "schaefer_atlas": (
                "Schaefer 2018 200 parcels, 7 networks (CBIG fslr32k dlabel); cortical grayordinate order "
                "left 29,696 then right 29,716; 803 cortex vertices with label 0 filled by nearest labelled "
                "vertex on the same hemisphere; parcel averages over WM cope11 (2-back minus 0-back)"
            ),
            "exp8_reference_commit": "bf2feb7",
            "why_rest_n300_note": (
                "Exp 9 reran rest FC on n=300 with the identical Exp 8 design and reproduced Exp 7 / Exp 8 "
                "median r=0.2268, ruling out a pipeline difference; the gap is cohort heterogeneity across "
                "sorted subject IDs, not an implementation or alpha-tuning difference."
            ),
        },
        "curves": curves,
        "rest_blocks": rest_blocks,
        "comparisons": comparisons,
        "models": models,
    }
    tmp = RES / "exp9_results.json.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(RES / "exp9_results.json")
    print(f"wrote {RES / 'exp9_results.json'} with {len(models)} entries")
    for key in sorted(models):
        s = models[key]["summary"]
        r = s["r"]
        print(
            f"  {key} n={models[key]['n']}: r={r['median']:.4f} "
            f"[{r['ci95_low']:.4f},{r['ci95_high']:.4f}] r2={s['r2']['median']:.4f} "
            f"mae={s['mae']['median']:.2f} reps={s.get('n_reps')} ref={models[key].get('reference')}"
        )
    print("rest curve:", [(x["n"], x["key"]) for x in rest_curve])
    for name, c in comparisons.items():
        if c and "median_delta_r_b_minus_a" in c:
            print(f"  comparison {name}: {c}")


if __name__ == "__main__":
    main()
