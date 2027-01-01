"""Aggregate Experiment 8 per-model/n JSON files into exp8_results.json."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"


def main() -> None:
    files = sorted(RES.glob("exp8_*.json"))
    models = {}
    curves = {}
    for p in files:
        # Output files are exp8_<model>_n<n>.json (main/relational models) or
        # exp8_<model>_rel<n>.json (a non-relational model restricted to the rel subset).
        m = re.match(r"^exp8_(.+)_rel(\d+)\.json$", p.name)
        if m:
            model, n = m.group(1), int(m.group(2))
            suffix = f"rel{n}"
            rel_tag = True
        else:
            m2 = re.match(r"^exp8_(.+)_n(\d+)\.json$", p.name)
            if not m2:
                continue
            model, n = m2.group(1), int(m2.group(2))
            suffix = f"n{n}"
            rel_tag = False
        if p.name == "exp8_results.json":
            continue
        d = json.loads(p.read_text())
        meta = d["meta"]
        key = f"{model}_{suffix}"
        summary = d["summary"]
        entry = {
            "model": model,
            "n": n,
            "description": meta.get("description", ""),
            "n_features": meta.get("n_features", summary.get("n_features")),
            "feature_blocks": meta.get("feature_blocks", []),
            "covariates": meta.get("covariates", []),
            "target_mean": meta.get("target_mean"),
            "target_sd": meta.get("target_sd"),
            "age_mean": meta.get("age_mean"),
            "male_fraction": meta.get("male_fraction"),
            "motion_task_mean": meta.get("motion_task_mean"),
            "motion_rest_mean": meta.get("motion_rest_mean"),
            "motion_rel_mean": meta.get("motion_rel_mean"),
            "summary": summary,
            "replicates": d.get("replicates", []),
            "subset": meta.get("subset", "rel_complete" if model in {"rel_activation", "stack_task_rel", "full_stack"} or rel_tag else "full_prefix"),
            "source": p.name,
        }
        models[key] = entry
        if not rel_tag:
            curves.setdefault(model, []).append({"n": n, "key": key})
    for model in curves:
        curves[model].sort(key=lambda x: x["n"])

    work_dir = Path.home() / "hcp_cache" / "exp8"
    feat_meta = {}
    if (work_dir / "features_meta.json").exists():
        fm = json.loads((work_dir / "features_meta.json").read_text())
        feat_meta = {k: fm.get(k) for k in ["rest_run_corr_median", "task_run_corr_median", "parcel_averaging"]}
    extra_meta = {}
    if (work_dir / "extra_meta.json").exists():
        em = json.loads((work_dir / "extra_meta.json").read_text())
        extra_meta = {k: em.get(k) for k in ["structural_dim", "structural_blocks", "subcortical_names", "thickness", "area", "myelin", "subcortical", "rel_activation", "rel_available", "motion_rel"]}

    out = {
        "meta": {
            "experiment": "Exp 8 - Full HCP cohort, structural MRI and second task stack",
            "date": "2027-01-01",
            "cohort": "HCP Young Adult 1200 complete 3T WM task (cope11), four rest runs, two WM task runs, six motion files and CogTotalComp_AgeAdj; sorted by subject ID",
            "n_full": 996,
            "n_relational": 979,
            "target": "CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted)",
            "pre_registered_model": "subject z-score (per block) -> confound residualisation of X and target with covariate add-back -> ridge alpha tuned by inner 4-fold subject-unique CV (MSE) -> 20 random subject-unique 10-fold outer partitions",
            "ci_note": "95% CI is the 2.5-97.5 percentile range of r across the 20 random 10-fold split designs",
            "subset_rule": "n=500 and n=750 are the first 500/750 sorted subject IDs; full is all complete subjects. Relational models use the first n of the 979 rel-complete subjects in the same order.",
            "relational_contrast": "tfMRI_RELATIONAL REL-MATCH (contrast line 4, cope4) level-2 MSMAll; 360 Glasser parcels",
            "structural_features": "cortical thickness (Glasser 360), midthickness surface area (Glasser 360), T1w/T2w myelin MyelinMap_BC (Glasser 360), 17 FreeSurfer aseg subcortical volumes; 1,097 features in four separately z-scored blocks",
            "run_reliability": feat_meta,
            "extra_meta": extra_meta,
            "model_runtimes_note": "all models ran 20 random subject-unique 10-fold splits with alpha tuned strictly inside outer-training folds",
        },
        "curves": curves,
        "models": models,
    }
    tmp = RES / "exp8_results.json.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(RES / "exp8_results.json")
    print(f"wrote {RES / 'exp8_results.json'} with {len(models)} model-n results across {len(curves)} models")
    for model, items in sorted(curves.items()):
        parts = []
        for it in items:
            s = models[it["key"]]["summary"]
            parts.append(
                f"n={it['n']}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] "
                f"r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} hi/lo={s['hi_lo_formula']['median']:.2f}%"
            )
        print(f"  {model}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
