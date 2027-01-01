"""Aggregate Experiment 12 block-stack and activation-form results (aggregate only)."""
from __future__ import annotations

import datetime
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public"

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp12_block_stack_common import paired_compare  # noqa: E402

BLOCK_LABELS = {
    "task_baseline": "Task baseline (n=954)",
    "plain_concat_task_struct": "Plain concat: task + structural",
    "plain_concat_task_diffusion": "Plain concat: task + diffusion",
    "plain_concat_task_struct_diffusion": "Plain concat: task + structural + diffusion",
    "plain_concat_task_rest": "Plain concat: task + rest",
    "plain_concat_task_struct_diffusion_rest": "Plain concat: task + structural + diffusion + rest",
    "block_alpha_task_diffusion": "Block-specific alpha: task + diffusion",
    "block_alpha_task_struct": "Block-specific alpha: task + structural",
    "block_alpha_task_rest": "Block-specific alpha: task + rest",
    "block_alpha_task_struct_diffusion": "Block-specific alpha: task + structural + diffusion",
    "block_alpha_task_struct_diffusion_rest": "Block-specific alpha: task + structural + diffusion + rest",
    "stack_linear_task_struct_diffusion": "Linear stack: task + structural + diffusion",
    "stack_linear_task_struct_diffusion_rest": "Linear stack: task + structural + diffusion + rest",
    "stack_nnls_task_struct_diffusion": "NNLS stack: task + structural + diffusion",
    "stack_nnls_task_struct_diffusion_rest": "NNLS stack: task + structural + diffusion + rest",
}
BLOCK_ORDER = list(BLOCK_LABELS)

FORM_LABELS = {
    "raw_contrast_means_current": "Raw contrast means (current recipe, .6444 baseline)",
    "raw_contrast_means_no_row_z": "Raw contrast means, no subject row z",
    "per_task_standardised": "Per-task standardised features",
    "pca_per_task_k10": "Per-task PCA, K=10",
    "pca_per_task_k25": "Per-task PCA, K=25",
    "pca_per_task_k50": "Per-task PCA, K=50",
    "pca_per_task_k100": "Per-task PCA, K=100",
    "pca_per_task_k200": "Per-task PCA, K=200",
    "pca_per_task_tuned": "Per-task PCA, K tuned inner",
    "edge_level_shrinkage": "Edge-level elastic-net shrinkage (top 2,000)",
}
FORM_ORDER = list(FORM_LABELS)


def main():
    blocks = json.loads((RES / "exp12_block_stack_blocks.json").read_text())
    forms = json.loads((RES / "exp12_block_stack_forms.json").read_text())
    enet = json.loads((RES / "exp12_block_stack_forms_enet.json").read_text())

    baseline = forms["models"]["raw_contrast_means_current"]
    enet_model = enet["models"]["edge_level_shrinkage"]
    forms["models"]["edge_level_shrinkage"] = enet_model
    forms["meta"]["edge_level_shrinkage_meta"] = enet["meta"]
    c = paired_compare(baseline, enet_model, "edge_level_shrinkage - raw_contrast_means_current")
    forms["meta"]["paired_vs_baseline"]["edge_level_shrinkage"] = c

    # Ensure all models are present and ordered.
    for k in BLOCK_ORDER:
        if k not in blocks["models"]:
            raise SystemExit(f"missing block model {k}")
    for k in FORM_ORDER:
        if k not in forms["models"]:
            raise SystemExit(f"missing form model {k}")

    bmeta = blocks["meta"]
    fmeta = forms["meta"]
    out = {
        "meta": {
            "experiment": "Experiment 12 - block-weighted stacking and task activation forms at Schaefer-1000",
            "built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target": "CogTotalComp_AgeAdj",
            "headline_cv": "family-batch-grouped 10-fold (family10)",
            "n_reps": bmeta["n_reps"],
            "n_blocks_cohort": bmeta["n"],
            "n_forms_cohort": fmeta["n"],
            "baseline_task_n954_family10_r": blocks["models"]["task_baseline"]["summary"]["r"]["median"],
            "baseline_forms_n960_family10_r": baseline["summary"]["r"]["median"],
            "note": "Aggregate-only JSON: split-level metrics, paired split-design deltas and alpha/weight summaries; no subject rows or subject IDs.",
        },
        "q1_blocks": {
            "meta": bmeta,
            "labels": BLOCK_LABELS,
            "order": BLOCK_ORDER,
            "models": {k: blocks["models"][k] for k in BLOCK_ORDER},
            "paired_vs_task_baseline": blocks["meta"]["paired_vs_task_baseline"],
        },
        "q2_forms": {
            "meta": fmeta,
            "labels": FORM_LABELS,
            "order": FORM_ORDER,
            "models": {k: forms["models"][k] for k in FORM_ORDER},
            "paired_vs_baseline": forms["meta"]["paired_vs_baseline"],
        },
    }
    out_path = RES / "exp12_block_stack_results.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(out_path)
    SITE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, SITE / "exp12_block_stack_results.json")
    print("wrote", out_path, "and site copy")
    print("Q1 baseline", blocks["models"]["task_baseline"]["summary"]["r"]["median"])
    for k in BLOCK_ORDER[1:]:
        s = blocks["models"][k]["summary"]
        p = blocks["meta"]["paired_vs_task_baseline"][k]
        print(f"  {k}: r={s['r']['median']:.4f} delta={p['median_delta_r_b_minus_a']:+.4f} [{p['delta_r_ci95'][0]:+.4f},{p['delta_r_ci95'][1]:+.4f}] {p['n_reps_b_better_r']}/20 dR2={p['median_delta_r2_b_minus_a']:+.4f} dMAE={p['median_delta_mae_b_minus_a']:+.3f}")
    print("Q2 baseline", baseline["summary"]["r"]["median"])
    for k in FORM_ORDER[1:]:
        s = forms["models"][k]["summary"]
        p = forms["meta"]["paired_vs_baseline"][k]
        print(f"  {k}: r={s['r']['median']:.4f} delta={p['median_delta_r_b_minus_a']:+.4f} [{p['delta_r_ci95'][0]:+.4f},{p['delta_r_ci95'][1]:+.4f}] {p['n_reps_b_better_r']}/20 dR2={p['median_delta_r2_b_minus_a']:+.4f} dMAE={p['median_delta_mae_b_minus_a']:+.3f}")


if __name__ == "__main__":
    main()
