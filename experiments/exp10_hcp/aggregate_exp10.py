"""Aggregate Experiment 10 result JSON files into exp10_results.json."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
RES = _ROOT / "experiments" / "results"
import sys
sys.path.insert(0, str(_HERE))
from exp10_common import CONTRASTS, TASKS  # noqa: E402

HEADLINE_STACK_METHODS = ["ridge_concat", "nnls", "nested_calibrated_blend"]


def compact_entry(meta: dict, summary: dict, replicates: list[dict], source: str, reference: str, extra: dict | None = None) -> dict:
    out = {
        "model": meta.get("model", meta.get("method", "")),
        "description": meta.get("description", ""),
        "atlas": meta.get("atlas", ""),
        "task_blocks": meta.get("task_blocks", []),
        "task_contrasts": meta.get("task_contrasts", {}),
        "n": int(meta.get("n", summary.get("n", 0))),
        "n_features": meta.get("n_features", summary.get("n_features")),
        "outer_cv": meta.get("outer_cv", ""),
        "outer_cv_description": meta.get("outer_cv_description", ""),
        "subset": meta.get("subset", ""),
        "subset_rule": meta.get("subset_rule", ""),
        "target_mean": meta.get("target_mean"),
        "target_sd": meta.get("target_sd"),
        "age_mean": meta.get("age_mean"),
        "male_fraction": meta.get("male_fraction"),
        "family_grouping_source": meta.get("family_grouping_source"),
        "family_batch_summary": meta.get("family_batch_summary"),
        "per_subject_block_zscore_note": meta.get("per_subject_block_zscore_note"),
        "summary": summary,
        "replicates": replicates,
        "source": source,
        "reference": reference,
    }
    if extra:
        out.update(extra)
    return out


def paired_compare(models: dict, key_a: str, key_b: str) -> dict | None:
    if key_a not in models or key_b not in models:
        return None
    a = models[key_a]["replicates"]
    b = models[key_b]["replicates"]
    if not a or len(a) != len(b):
        return None
    by_a = {int(r["rep"]): r for r in a if "rep" in r}
    by_b = {int(r["rep"]): r for r in b if "rep" in r}
    common = sorted(set(by_a) & set(by_b))
    if not common:
        return None
    dr = np.array([by_b[i]["r"] - by_a[i]["r"] for i in common], dtype=float)
    dr2 = np.array([by_b[i]["r2"] - by_a[i]["r2"] for i in common], dtype=float)
    dmae = np.array([by_b[i]["mae"] - by_a[i]["mae"] for i in common], dtype=float)
    return {
        "key_a": key_a,
        "key_b": key_b,
        "n_paired_reps": len(common),
        "median_r_a": round(float(np.median([by_a[i]["r"] for i in common])), 4),
        "median_r_b": round(float(np.median([by_b[i]["r"] for i in common])), 4),
        "median_delta_r_b_minus_a": round(float(np.median(dr)), 4),
        "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
        "n_reps_b_better_r": int(np.sum(dr > 0)),
        "median_delta_r2_b_minus_a": round(float(np.median(dr2)), 4),
        "median_delta_mae_b_minus_a": round(float(np.median(dmae)), 3),
    }


def main() -> None:
    models: dict[str, dict] = {}

    # 1. Standard Exp 10 ridge result files.
    for p in sorted(RES.glob("exp10_*.json")):
        if p.name in {"exp10_results.json", "exp10_gap_diagnostics.json"} or p.name.endswith(".tmp"):
            continue
        d = json.loads(p.read_text())
        stem = p.stem[len("exp10_"):]
        if "models" in d:
            # Stack file: expand each method into its own canonical model entry.
            base_meta = d["meta"]
            cv_tag = "family10" if str(base_meta.get("outer_cv", "")).startswith("family") else "subject"
            for method, m in d["models"].items():
                if method in base_meta.get("task_blocks", []):
                    key = f"stack_{base_meta['config']}_{base_meta['atlas']}_base_{method}_{cv_tag}_n{base_meta['n']}"
                    mm = dict(base_meta)
                    mm.update(m.get("meta", {}))
                    extra = {"stack_method": "base_ridge", "stack_inputs": len(base_meta.get("task_blocks", [])), "task": method}
                else:
                    key = f"stack_{base_meta['config']}_{base_meta['atlas']}_{method}_{cv_tag}_n{base_meta['n']}"
                    mm = dict(base_meta)
                    mm.update(m.get("meta", {}))
                    extra = {"stack_method": method, "stack_inputs": len(base_meta.get("task_blocks", []))}
                    for wk in ["mean_weights", "mean_weights_tasks", "mean_calibration_slope", "weights_tasks_remaining"]:
                        if wk not in m:
                            continue
                        val = m[wk]
                        if isinstance(val, list) and any(isinstance(x, (int, float)) and not math.isfinite(float(x)) for x in val):
                            continue
                        if isinstance(val, float) and not math.isfinite(val):
                            continue
                        extra[wk] = val
                models[key] = compact_entry(
                    mm, m["summary"], m.get("replicates", []), p.name, "exp10", extra
                )
        else:
            meta = d["meta"]
            models[stem] = compact_entry(meta, d["summary"], d.get("replicates", []), p.name, "exp10")

    # 2. Reference models from Exp 8 / Exp 9 (same pre-registered design).
    exp8 = json.loads((RES / "exp8_results.json").read_text())
    exp9 = json.loads((RES / "exp9_results.json").read_text())
    ref_aliases = {
        "task_wm_glasser_subject_n996": (exp8["models"]["task_activation_n996"], "exp8 (commit bf2feb7)"),
        "task_wm_glasser_family10_n996": (exp9["models"]["task_activation_family10_n996"], "exp9 (commit 6cd72ad)"),
        "task_wm_glasser_lobo_n996": (exp9["models"]["task_activation_lobo_n996"], "exp9 (commit 6cd72ad)"),
        "task_wm_glasser_subject_n500": (exp8["models"]["task_activation_n500"], "exp8 (commit bf2feb7)"),
        "task_wm_glasser_subject_n750": (exp8["models"]["task_activation_n750"], "exp8 (commit bf2feb7)"),
        "task_relational_glasser_subject_n979": (exp8["models"]["rel_activation_n979"], "exp8 (commit bf2feb7)"),
        "task_relational_glasser_subject_n500": (exp8["models"]["rel_activation_n500"], "exp8 (commit bf2feb7)"),
        "task_relational_glasser_subject_n750": (exp8["models"]["rel_activation_n750"], "exp8 (commit bf2feb7)"),
        "task_social_glasser_subject_n987": (exp9["models"]["social_activation_n987"], "exp9 (commit 6cd72ad)"),
        "task_wm_schaefer_subject_n996": (exp9["models"]["task_schaefer200_n996"], "exp9 (commit 6cd72ad)"),
        "stack_wm_rel_glasser_ridge_concat_subject_n500": (exp8["models"]["stack_task_rel_n500"], "exp8 (commit bf2feb7)"),
        "stack_wm_rel_glasser_ridge_concat_subject_n750": (exp8["models"]["stack_task_rel_n750"], "exp8 (commit bf2feb7)"),
        "stack_wm_rel_glasser_ridge_concat_subject_n979": (exp8["models"]["stack_task_rel_n979"], "exp8 (commit bf2feb7)"),
        "stack_wm_rel_glasser_ridge_concat_family10_n979": (exp9["models"]["stack_task_rel_family10_n979"], "exp9 (commit 6cd72ad)"),
        "stack_wm_rel_glasser_lobo_family10_n979": (exp9["models"]["stack_task_rel_lobo_n979"], "exp9 (commit 6cd72ad)"),
        "task_wm_glasser_subject_n996_socialsubset": (exp9["models"]["task_activation_socialsubset_n987"], "exp9 (commit 6cd72ad)"),
        "task_social_stack_subject_n987": (exp9["models"]["stack_task_social_n987"], "exp9 (commit 6cd72ad)"),
    }
    for key, (m, ref) in ref_aliases.items():
        if key in models:
            continue
        entry = dict(m)
        entry["reference"] = ref
        entry["source"] = m.get("source", "")
        # Normalise summary ci fields are already there; copy summary/replicates references.
        models[key] = entry
    # exp8 n500/n750 stack keys have replicates and summary, n, etc.; keep as is.

    # 3. Curated single-task family rows (headline family10, subject beside).
    single_rows = []
    for task in TASKS:
        contrast = CONTRASTS[task]
        # Choose keys per task/atlas.
        specs = []
        if task == "wm":
            specs.append(("glasser", "task_wm_glasser_family10_n996", "task_wm_glasser_subject_n996", "task_wm_glasser_lobo_n996"))
            specs.append(("schaefer", "task_wm_schaefer_n996_family10", "task_wm_schaefer_subject_n996", None))
        elif task == "relational":
            specs.append(("glasser", "task_relational_glasser_n979_family10", "task_relational_glasser_n979", None))
            specs.append(("schaefer", "task_relational_schaefer_n979_family10", "task_relational_schaefer_n979", None))
        elif task == "social":
            specs.append(("glasser", "task_social_glasser_n987_family10", "task_social_glasser_subject_n987", None))
            specs.append(("schaefer", "task_social_schaefer_n987_family10", "task_social_schaefer_n987", None))
        else:
            for atlas in ["glasser", "schaefer"]:
                # find new standard result keys by prefix
                fam_key = next((k for k in models if k.startswith(f"task_{task}_{atlas}_") and k.endswith("_family10")), None)
                sub_key = next((k for k in models if k.startswith(f"task_{task}_{atlas}_") and not k.endswith("_family10")), None)
                specs.append((atlas, fam_key, sub_key, None))
        for atlas, fk, sk, lk in specs:
            if fk in models:
                single_rows.append({
                    "task": task,
                    "contrast": contrast,
                    "atlas": atlas,
                    "family_key": fk,
                    "subject_key": sk if sk in models else None,
                    "lobo_key": lk if lk in models else None,
                    "n_family": models[fk]["n"],
                    "r_family": models[fk]["summary"]["r"]["median"],
                    "r_subject": models[sk]["summary"]["r"]["median"] if sk in models else None,
                })
    single_rows.sort(key=lambda x: (x["atlas"], -x["r_family"]))

    # 4. Curated stack rows.
    stack_configs = []
    for config in ["wm_rel", "all_tasks"]:
        for atlas in ["glasser", "schaefer"]:
            for cv in ["family10", "subject"]:
                cv_tag = "family10" if cv == "family10" else "subject"
                for method in HEADLINE_STACK_METHODS:
                    if config == "wm_rel":
                        n_sub = 979
                        key = f"stack_wm_rel_{atlas}_{method}_{cv_tag}_n{n_sub}"
                    else:
                        n_sub = 960
                        key = f"stack_all_tasks_{atlas}_{method}_{cv_tag}_n{n_sub}"
                    if key in models:
                        stack_configs.append({"config": config, "atlas": atlas, "cv": cv, "method": method, "key": key})
    # Also standard independent ridge concat all_tasks files (same metrics; validation).
    validation = {}
    for atlas in ["glasser", "schaefer"]:
        for cv in ["family10", "subject"]:
            cv_tag = "_family10" if cv == "family10" else ""
            std_key = f"all_tasks_{atlas}_n960{cv_tag}"
            st_key = f"stack_all_tasks_{atlas}_ridge_concat_{'family10' if cv == 'family10' else 'subject'}_n960"
            if std_key in models and st_key in models:
                validation[f"all_tasks_{atlas}_{cv}_std_vs_stack_concat"] = {
                    "std_r": models[std_key]["summary"]["r"]["median"],
                    "stack_r": models[st_key]["summary"]["r"]["median"],
                    "max_abs_rep_diff": round(float(max(abs(a["r"] - b["r"]) for a, b in zip(models[std_key]["replicates"], models[st_key]["replicates"]))), 8),
                }
    # Base task models within each stack run (same subject set).
    base_rows = []
    for config, n_sub in [("wm_rel", 979), ("all_tasks", 960)]:
        for atlas in ["glasser", "schaefer"]:
            for cv_tag in ["family10", "subject"]:
                for task in TASKS:
                    key = f"stack_{config}_{atlas}_base_{task}_{cv_tag}_n{n_sub}"
                    if key in models:
                        base_rows.append({"config": config, "atlas": atlas, "cv": cv_tag, "task": task, "key": key})

    # 5. LOTO rows.
    loto_rows = []
    for config in ["all_tasks"]:
        for atlas in ["glasser", "schaefer"]:
            for cv_tag in ["family10", "subject"]:
                for method in ["nnls", "nested_calibrated_blend", "ridge_concat"]:
                    for excluded in TASKS:
                        mkey = {"nnls": "nnls", "nested_calibrated_blend": "blend", "ridge_concat": "concat"}[method]
                        lkey = f"stack_{config}_{atlas}_loto_{mkey}_{excluded}_{cv_tag}_n960"
                        fkey = f"stack_{config}_{atlas}_{method}_{cv_tag}_n960"
                        if lkey in models:
                            loto_rows.append({
                                "config": config, "atlas": atlas, "cv": cv_tag, "method": method,
                                "excluded_task": excluded, "key": lkey, "full_key": fkey,
                                "r_loto": models[lkey]["summary"]["r"]["median"],
                                "r_full": models[fkey]["summary"]["r"]["median"] if fkey in models else None,
                                "delta_r_loto_minus_full": round(models[lkey]["summary"]["r"]["median"] - models[fkey]["summary"]["r"]["median"], 4) if fkey in models else None,
                                "has_subject_beside": True,
                            })

    # 6. Paired comparisons (split-design paired, same split-design index and same subjects).
    comparisons = {}
    def add_comp(name, a, b):
        c = paired_compare(models, a, b)
        if c:
            comparisons[name] = c

    for atlas in ["glasser", "schaefer"]:
        for cv_tag in ["family10", "subject"]:
            base_c = f"stack_wm_rel_{atlas}_ridge_concat_{cv_tag}_n979"
            add_comp(f"wm_rel_{atlas}_{cv_tag}_nnls_minus_concat", base_c, f"stack_wm_rel_{atlas}_nnls_{cv_tag}_n979")
            add_comp(f"wm_rel_{atlas}_{cv_tag}_blend_minus_concat", base_c, f"stack_wm_rel_{atlas}_nested_calibrated_blend_{cv_tag}_n979")
            base_a = f"stack_all_tasks_{atlas}_ridge_concat_{cv_tag}_n960"
            add_comp(f"all_tasks_{atlas}_{cv_tag}_nnls_minus_concat", base_a, f"stack_all_tasks_{atlas}_nnls_{cv_tag}_n960")
            add_comp(f"all_tasks_{atlas}_{cv_tag}_blend_minus_concat", base_a, f"stack_all_tasks_{atlas}_nested_calibrated_blend_{cv_tag}_n960")
            # Same-subset single-task baseline vs stacks.
            wm_base = f"stack_wm_rel_{atlas}_base_wm_{cv_tag}_n979"
            for method in HEADLINE_STACK_METHODS:
                add_comp(f"wm_rel_{atlas}_{cv_tag}_{method}_minus_base_wm", wm_base, f"stack_wm_rel_{atlas}_{method}_{cv_tag}_n979")
            all_wm_base = f"stack_all_tasks_{atlas}_base_wm_{cv_tag}_n960"
            all_rel_base = f"stack_all_tasks_{atlas}_base_relational_{cv_tag}_n960"
            for method in HEADLINE_STACK_METHODS:
                add_comp(f"all_tasks_{atlas}_{cv_tag}_{method}_minus_base_wm", all_wm_base, f"stack_all_tasks_{atlas}_{method}_{cv_tag}_n960")
                add_comp(f"all_tasks_{atlas}_{cv_tag}_{method}_minus_base_relational", all_rel_base, f"stack_all_tasks_{atlas}_{method}_{cv_tag}_n960")
    for cv_tag in ["family10", "subject"]:
        for method in HEADLINE_STACK_METHODS:
            add_comp(f"wm_rel_{cv_tag}_{method}_schaefer_minus_glasser",
                     f"stack_wm_rel_glasser_{method}_{cv_tag}_n979",
                     f"stack_wm_rel_schaefer_{method}_{cv_tag}_n979")
            add_comp(f"all_tasks_{cv_tag}_{method}_schaefer_minus_glasser",
                     f"stack_all_tasks_glasser_{method}_{cv_tag}_n960",
                     f"stack_all_tasks_schaefer_{method}_{cv_tag}_n960")
        # all-tasks vs wm-rel on common n? Not same subject sets exactly, do not pair as same subjects unless base rows exist; skip paired across n.
        # LOTO paired vs full stack within same atlas/subjects.
        for atlas in ["glasser", "schaefer"]:
            for method, mkey in [("nnls", "nnls"), ("nested_calibrated_blend", "blend"), ("ridge_concat", "concat")]:
                fkey = f"stack_all_tasks_{atlas}_{method}_{cv_tag}_n960"
                for ex in TASKS:
                    add_comp(f"loto_{atlas}_{cv_tag}_{method}_exclude_{ex}",
                             fkey, f"stack_all_tasks_{atlas}_loto_{mkey}_{ex}_{cv_tag}_n960")

    # 7. Gap diagnostic file.
    gap = None
    gp = RES / "exp10_gap_diagnostics.json"
    if gp.exists():
        gap = json.loads(gp.read_text())

    # 8. Best family10 headline and subject reference among canonical single-task / stack entries.
    family_allowed = set(r["family_key"] for r in single_rows if r.get("family_key")) | set(
        r["key"] for r in stack_configs if r["cv"] == "family10"
    )
    subject_allowed = set(r["subject_key"] for r in single_rows if r.get("subject_key")) | set(
        r["key"] for r in stack_configs if r["cv"] == "subject"
    )
    eligible = []
    for k in family_allowed:
        m = models.get(k)
        if not m:
            continue
        s = m["summary"]
        if s.get("n_reps", 0) < 20:
            continue
        if m.get("outer_cv") != "family_batch_grouped_10fold":
            continue
        eligible.append((s["r"]["median"], k))
    eligible.sort(reverse=True)
    best_family_key = eligible[0][1] if eligible else None
    subj_eligible = []
    for k in subject_allowed:
        m = models.get(k)
        if not m:
            continue
        s = m["summary"]
        if s.get("n_reps", 0) < 20:
            continue
        if not (m.get("outer_cv") == "subject_unique_10fold" or m.get("reference") in {"exp8 (commit bf2feb7)", "exp9 (commit 6cd72ad)"}):
            continue
        subj_eligible.append((s["r"]["median"], k))
    subj_eligible.sort(reverse=True)
    best_subject_key = subj_eligible[0][1] if subj_eligible else None

    out = {
        "meta": {
            "experiment": "Exp 10 - Stack gap, multi-task stacks, all HCP task families",
            "date": "2027-01-01",
            "n_full": 996,
            "n_relational": 979,
            "n_all_tasks": 960,
            "target": "CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted)",
            "pre_registered_model": (
                "per-block subject z-score -> confound residualisation of X and target with covariate add-back -> "
                "ridge alpha tuned by inner 4-fold subject-unique CV (MSE, alphas 0.01..100000) -> outer CV "
                "(20 random family-batch-grouped 10-fold partitions headline; 20 random subject-unique 10-fold partitions beside)"
            ),
            "headline_cv": "family-batch-grouped 10-fold (whole family-disjoint batches per fold)",
            "subject_cv_beside": "subject-unique 10-fold",
            "ci_note": (
                "95% CI is the 2.5-97.5 percentile range across the 20 random split designs on the same people. "
                "It is split-design uncertainty, not sampling uncertainty. All headline numbers use family-batch-grouped folds; "
                "subject-unique numbers are reported beside every headline."
            ),
            "family_grouping": {
                "source": (
                    "MedARC-AI/Brainmarks hcpya_subject_batch_splits.json (MIT; commit "
                    "02c2fbdfbd699afa90a48c3335b0e2a90f0d098d; 20 family-disjoint batches built from HCP restricted Pedigree_ID)"
                ),
                "exact_leave_one_family_out": False,
                "note": (
                    "Exact HCP family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from open CSVs. "
                    "Public 20 family-disjoint batches are the strongest public proxy; whole batches are held out together."
                ),
            },
            "task_contrasts": CONTRASTS,
            "availability": {
                "wm": 996, "relational": 979, "social": 987, "motor": 990,
                "language": 988, "emotion": 984, "gambling": 992, "all_7_common_complete": 960,
            },
            "stacking_protocol": (
                "Base task ridge models use the pre-registered recipe with alpha tuned inside each outer-training fold. "
                "Ridge concat fits one ridge on concatenated per-block z-scored features with the identical alpha grid. "
                "NNLS uses nonnegative weights and a free intercept fitted on inner 4-fold out-of-fold base predictions "
                "inside the outer-training set. Nested-calibrated blend uses nonnegative simplex weights (sum to 1) "
                "then a linear slope/intercept calibration, all fitted on the same nested inner OOF predictions. "
                "The outer-test base predictions receive only the fitted weights/calibration; no outer-test subject enters fitting."
            ),
            "common_n_note": (
                "All-task models use the 960 subjects complete across all 7 task families because the common-complete set "
                "is required for comparable LOTO and stacking weights; single-task models use each task's own complete-case n (979-996)."
            ),
            "gap_diagnosis": gap,
            "validation": validation,
            "best_family_key": best_family_key,
            "best_family_r": models[best_family_key]["summary"]["r"]["median"] if best_family_key else None,
            "best_subject_key": best_subject_key,
            "best_subject_r": models[best_subject_key]["summary"]["r"]["median"] if best_subject_key else None,
        },
        "single_tasks": single_rows,
        "stacks": stack_configs,
        "stack_base_rows": base_rows,
        "loto": loto_rows,
        "comparisons": comparisons,
        "models": models,
    }
    tmp = RES / "exp10_results.json.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(RES / "exp10_results.json")
    print(f"wrote {RES / 'exp10_results.json'} with {len(models)} model entries")
    print("single tasks:")
    for r in single_rows:
        print(f"  {r['task']:10s} {r['atlas']:8s} fam={r['r_family']:.4f} subj={r['r_subject']} n={r['n_family']}")
    print("stacks:")
    for r in stack_configs:
        m = models[r["key"]]
        s = m["summary"]
        print(f"  {r['config']} {r['atlas']} {r['cv']} {r['method']}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] n={m['n']}")
    print("loto rows:", len(loto_rows))
    print("best family:", best_family_key, models[best_family_key]["summary"]["r"]["median"] if best_family_key else None)
    print("best subject:", best_subject_key, models[best_subject_key]["summary"]["r"]["median"] if best_subject_key else None)


if __name__ == "__main__":
    main()
