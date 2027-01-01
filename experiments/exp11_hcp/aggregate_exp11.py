"""Aggregate all Experiment 11 outputs into experiments/results/exp11_results.json."""
from __future__ import annotations

import datetime
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
RES = _ROOT / "experiments" / "results"
EXP11_DIR = Path(os.path.expanduser("~/hcp_cache/exp11"))
import sys
sys.path.insert(0, str(_HERE))
from exp11_common import ALPHAS, SEED, TASKS  # noqa: E402
from run_blocks_exp11 import MODELS as BLOCK_MODELS  # noqa: E402

RESOLUTIONS = [100, 200, 400, 600, 1000]
BLOCK_ORDER = [
    "task_stack", "thickness", "area", "myelin", "subcortical", "struct_all", "diffusion",
    "task_plus_thickness", "task_plus_area", "task_plus_myelin", "task_plus_subcortical",
    "task_plus_struct", "task_plus_diffusion", "task_plus_all_non_task",
    "lobo_thickness", "lobo_area", "lobo_myelin", "lobo_subcortical", "lobo_diffusion",
]

BLOCK_LABELS = {
    "task_stack": "All 7 task blocks (baseline, n=954)",
    "thickness": "Cortical thickness alone",
    "area": "Surface area alone",
    "myelin": "T1w/T2w myelin alone",
    "subcortical": "Subcortical volumes alone (17)",
    "struct_all": "Structural MRI alone (4 blocks)",
    "diffusion": "Diffusion connectivity alone (Glasser-360 native)",
    "task_plus_thickness": "Task stack + thickness",
    "task_plus_area": "Task stack + area",
    "task_plus_myelin": "Task stack + myelin",
    "task_plus_subcortical": "Task stack + subcortical",
    "task_plus_struct": "Task stack + all structural",
    "task_plus_diffusion": "Task stack + diffusion",
    "task_plus_all_non_task": "Task stack + all structural + diffusion (full)",
    "lobo_thickness": "Full stack without thickness",
    "lobo_area": "Full stack without area",
    "lobo_myelin": "Full stack without myelin",
    "lobo_subcortical": "Full stack without subcortical",
    "lobo_diffusion": "Full stack without diffusion (= task + structural)",
}

MODEL_LABELS = {
    **{f"schaefer{r}": f"Schaefer-{r}" for r in RESOLUTIONS},
    "glasser360": "Glasser-360",
    "glasser_matched200": "Glasser-360 matched 200 parcels",
}


def load_standard(path: Path, extra: dict | None = None) -> dict:
    d = json.loads(path.read_text())
    meta = d["meta"]
    out = {
        "model": meta.get("model", meta.get("method", "")),
        "description": meta.get("description", ""),
        "atlas": meta.get("atlas", ""),
        "n": int(meta.get("n", d["summary"].get("n", 0))),
        "n_features": meta.get("n_features", d["summary"].get("n_features")),
        "outer_cv": meta.get("outer_cv", ""),
        "outer_cv_description": meta.get("outer_cv_description", ""),
        "subset": meta.get("subset", ""),
        "subset_rule": meta.get("subset_rule", ""),
        "summary": d["summary"],
        "replicates": d.get("replicates", []),
        "source": path.name,
    }
    if extra:
        out.update(extra)
    return out


def paired_compare(a: dict, b: dict, label: str | None = None) -> dict | None:
    ra = a.get("replicates", [])
    rb = b.get("replicates", [])
    if not ra or len(ra) != len(rb):
        return None
    by_a = {int(r["rep"]): r for r in ra if "rep" in r}
    by_b = {int(r["rep"]): r for r in rb if "rep" in r}
    common = sorted(set(by_a) & set(by_b))
    if not common:
        return None
    dr = np.array([by_b[i]["r"] - by_a[i]["r"] for i in common], dtype=float)
    dr2 = np.array([by_b[i]["r2"] - by_a[i]["r2"] for i in common], dtype=float)
    dmae = np.array([by_b[i]["mae"] - by_a[i]["mae"] for i in common], dtype=float)
    return {
        "label": label or f"{a.get('model', a.get('key', 'A'))} -> {b.get('model', b.get('key', 'B'))}",
        "n_paired_reps": len(common),
        "median_r_a": round(float(np.median([by_a[i]["r"] for i in common])), 4),
        "median_r_b": round(float(np.median([by_b[i]["r"] for i in common])), 4),
        "median_delta_r_b_minus_a": round(float(np.median(dr)), 4),
        "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
        "n_reps_b_better_r": int(np.sum(dr > 0)),
        "median_delta_r2_b_minus_a": round(float(np.median(dr2)), 4),
        "median_delta_mae_b_minus_a": round(float(np.median(dmae)), 3),
    }


def alpha_summary(entry: dict) -> dict:
    vals = []
    for rep in entry.get("replicates", []):
        vals.extend(float(x) for x in rep.get("alphas", []))
    if not vals:
        return {}
    counts = Counter(vals)
    mode_val, mode_n = counts.most_common(1)[0]
    return {
        "n_folds": len(vals),
        "median": round(float(np.median(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
        "most_common": mode_val,
        "most_common_fraction": round(mode_n / len(vals), 3),
        "counts": {str(k): int(counts[k]) for k in sorted(counts)},
    }


def enrich_block_entry(base_meta: dict, raw: dict) -> dict:
    m = raw["meta"]
    return {
        "model": m.get("method", "ridge_concat"),
        "description": m.get("description", ""),
        "atlas": base_meta.get("atlas", f"schaefer{base_meta.get('resolution', 1000)}"),
        "blocks": m.get("blocks", []),
        "n": int(base_meta["n"]),
        "n_features": int(m["n_features"]),
        "outer_cv": base_meta.get("outer_cv", ""),
        "outer_cv_description": base_meta.get("outer_cv_description", ""),
        "subset": base_meta.get("subset", ""),
        "subset_rule": base_meta.get("subset_rule", ""),
        "summary": raw["summary"],
        "replicates": raw.get("replicates", []),
        "source": "",
    }


def main() -> None:
    out: dict = {}
    atlases = json.loads((EXP11_DIR / "schaefer_atlases.json").read_text())
    diffusion_meta = json.loads((EXP11_DIR / "diffusion_glasser.json").read_text())

    # 1. Resolution sweep.
    sweep = {r: {} for r in RESOLUTIONS}
    for r in RESOLUTIONS:
        for cv, suffix in [("family10", "family10"), ("subject", "subject")]:
            p = RES / f"exp11_all_tasks_schaefer{r}_n960_{suffix}.json"
            if not p.exists():
                raise SystemExit(f"missing {p}")
            sweep[r][cv] = load_standard(p, {"key": f"schaefer{r}", "resolution": r})
    sweep_meta = json.loads((RES / "exp11_all_tasks_schaefer1000_n960_family10.json").read_text())["meta"]
    res_curve = {}
    for r in RESOLUTIONS:
        a = atlases["resolutions"][str(r)]
        fam = sweep[r]["family10"]
        subj = sweep[r]["subject"]
        res_curve[f"schaefer{r}"] = {
            "label": f"Schaefer-{r}",
            "requested_parcels": int(a["n_requested_parcels"]),
            "populated_parcels": int(a["n_features"]),
            "n_features": int(fam["n_features"]),
            "missing_parcel_labels": a.get("missing_parcel_labels", []),
            "atlas_note": a.get("atlas", ""),
            "family10": fam,
            "subject": subj,
            "alpha_summary": {"family10": alpha_summary(fam), "subject": alpha_summary(subj)},
        }
    # Paired resolution comparisons (family10 + subject).
    res_pairs = {}
    for cv in ["family10", "subject"]:
        comparisons = []
        for i in range(len(RESOLUTIONS) - 1):
            r0, r1 = RESOLUTIONS[i], RESOLUTIONS[i + 1]
            c = paired_compare(sweep[r0][cv], sweep[r1][cv], f"Schaefer-{r1} - Schaefer-{r0}")
            if c:
                comparisons.append({"a": f"schaefer{r0}", "b": f"schaefer{r1}", **c})
        for ra, rb in [(200, 1000), (400, 1000), (600, 400), (200, 100)]:
            c = paired_compare(sweep[ra][cv], sweep[rb][cv], f"Schaefer-{rb} - Schaefer-{ra}")
            if c:
                comparisons.append({"a": f"schaefer{ra}", "b": f"schaefer{rb}", **c})
        res_pairs[cv] = comparisons

    # 2. Glasser gap files.
    g360_f = load_standard(RES / "exp10_all_tasks_glasser_n960_family10.json",
                           {"key": "glasser360", "reference": "exp10"})
    g360_s = load_standard(RES / "exp10_all_tasks_glasser_n960.json",
                           {"key": "glasser360", "reference": "exp10"})
    gm_f = load_standard(RES / "exp11_all_tasks_glasser_matched200_n960_family10.json",
                         {"key": "glasser_matched200", "reference": "exp11 primary draw 0"})
    gm_s = load_standard(RES / "exp11_all_tasks_glasser_matched200_n960_subject.json",
                         {"key": "glasser_matched200", "reference": "exp11 primary draw 0"})
    sens = []
    draw_files = sorted(RES.glob("exp11_all_tasks_glasser_matched200_draw*_n960_family10.json"))
    for p in draw_files:
        d = json.loads(p.read_text())
        sens.append({
            "file": p.name,
            "draw": int(p.stem.split("_draw")[1].split("_")[0]),
            "seed": int(d["meta"].get("parcel_subset_seed", 0)),
            "r_median": round(float(d["summary"]["r"]["median"]), 6),
            "r_ci95": [round(float(d["summary"]["r"]["ci95_low"]), 6), round(float(d["summary"]["r"]["ci95_high"]), 6)],
            "r2_median": round(float(d["summary"]["r2"]["median"]), 6),
            "mae_median": round(float(d["summary"]["mae"]["median"]), 4),
        })
    all_draw_r = [gm_f["summary"]["r"]["median"]] + [s["r_median"] for s in sens]
    matched_sensitivity = {
        "n_draws_including_primary": len(all_draw_r),
        "n_seed_sensitivity_draws_excluding_primary": len(sens),
        "family10_r_median_including_primary": round(float(np.median(all_draw_r)), 6),
        "family10_r_min": round(float(min(all_draw_r)), 6),
        "family10_r_max": round(float(max(all_draw_r)), 6),
        "draws_excluding_primary": sens,
        "note": "Primary draw seed 20261231; sensitivity draws k=1..9 use seeds 20261231 + 50000*k, same 200-parcel subsample across all 7 task blocks, family10 only.",
    }
    # Alpha diag.
    alpha_diag_raw = json.loads((RES / "exp11_alpha_diag.json").read_text())
    diag_models = alpha_diag_raw["models"]
    diag_curves = {}
    for m, md in diag_models.items():
        diag_curves[m] = [
            {"alpha": x["alpha"], "r_median": x["r_median"], "r_ci95": x["r_ci95"],
             "r2_median": x["r2_median"], "mae_median": x["mae_median"]}
            for x in md["fixed_alpha"]
        ]
    diag_pairs = {}
    for a, b in [("glasser360", "glasser_matched200"), ("glasser_matched200", "schaefer200"),
                 ("schaefer200", "schaefer1000"), ("glasser360", "schaefer200"),
                 ("glasser360", "schaefer1000"), ("glasser_matched200", "schaefer1000")]:
        rows = []
        fa = {float(x["alpha"]): x for x in diag_models[a]["fixed_alpha"]}
        fb = {float(x["alpha"]): x for x in diag_models[b]["fixed_alpha"]}
        for alpha in ALPHAS:
            xa = fa.get(float(alpha))
            xb = fb.get(float(alpha))
            if not xa or not xb:
                continue
            dr = np.array(xb["r_reps"], dtype=float) - np.array(xa["r_reps"], dtype=float)
            rows.append({
                "alpha": float(alpha),
                "median_r_a": xa["r_median"],
                "median_r_b": xb["r_median"],
                "median_delta_r_b_minus_a": round(float(np.median(dr)), 4),
                "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
                "n_reps_b_better": int(np.sum(dr > 0)),
            })
        diag_pairs[f"{b}_minus_{a}"] = rows

    gap = {
        "glasser360": {"family10": g360_f, "subject": g360_s,
                       "alpha_summary": {"family10": alpha_summary(g360_f), "subject": alpha_summary(g360_s)}},
        "glasser_matched200": {"family10": gm_f, "subject": gm_s,
                               "alpha_summary": {"family10": alpha_summary(gm_f), "subject": alpha_summary(gm_s)}},
        "schaefer200": {"family10": sweep[200]["family10"], "subject": sweep[200]["subject"]},
        "schaefer1000": {"family10": sweep[1000]["family10"], "subject": sweep[1000]["subject"]},
        "matched_sensitivity": matched_sensitivity,
        "paired": {},
        "alpha_diag": {
            "meta": alpha_diag_raw["meta"],
            "best_fixed_alpha": {m: {"alpha": d["best_fixed_alpha"], "r_median": d["best_fixed_r_median"]}
                                 for m, d in diag_models.items()},
            "curves": diag_curves,
            "paired_by_alpha": diag_pairs,
        },
        "conclusion": (
            "Matching Glasser-360 to the Schaefer-200 feature count (200 parcels per task, 1400 features) and using the identical alpha grid does not close the gap. "
            "At the best fixed alpha, Glasser-360 reaches 0.5903 (alpha 10000) and Glasser matched200 reaches 0.5695 (alpha 1000), while Schaefer-200 reaches 0.6391 and Schaefer-1000 reaches 0.6486 (alpha 10000): large gaps of 0.0488-0.0791 remain even with no inner tuning. "
            "Per-fold alpha tuning adds about 0.024 to the Glasser-360 gap because its tuned folds mix alpha 1000 and 10000 and heterogeneous shrinkage lowers pooled OOF r (Glasser-360 tuned 0.5659 vs fixed-10000 0.5903); the same fixed-alpha ordering holds across the grid. "
            "Varying parcels within Glasser (360 vs 200) changes r little (matched200 0.5671 tuned). The largest part of the gap is therefore atlas/parcel geometry, with a smaller contribution from alpha-selection variance, not feature count. "
            "The unusually sharp 600 drop and 1000 recovery suggests parcel-boundary noise and atlas-specific parcel geometry matter; this remains an atlas/feature-quality explanation, not a proven anatomical mechanism."
        ),
    }
    for cv in ["family10", "subject"]:
        pairs = []
        specs = [
            ("glasser360", "glasser360", "glasser_matched200", "Glasser matched200 - Glasser360"),
            ("glasser_matched200", "glasser_matched200", "schaefer200", "Schaefer-200 - Glasser matched200"),
            ("schaefer1000", "glasser_matched200", "schaefer1000", "Schaefer-1000 - Glasser matched200"),
            ("glasser360", "glasser360", "schaefer200", "Schaefer-200 - Glasser360"),
            ("glasser360", "glasser360", "schaefer1000", "Schaefer-1000 - Glasser360"),
            ("schaefer200", "schaefer200", "schaefer1000", "Schaefer-1000 - Schaefer-200"),
        ]
        for name, ka, kb, label in specs:
            if ka == "glasser360":
                a = g360_f if cv == "family10" else g360_s
            elif ka == "glasser_matched200":
                a = gm_f if cv == "family10" else gm_s
            else:
                a = sweep[200][cv]
            if kb == "schaefer200":
                b = sweep[200][cv]
            elif kb == "schaefer1000":
                b = sweep[1000][cv]
            else:
                b = gm_f if cv == "family10" else gm_s
            c = paired_compare(a, b, label)
            if c:
                pairs.append({"name": name, **c})
        gap["paired"][cv] = pairs

    # 3. Non-task blocks (n=954).
    fam_models = {}
    subj_models = {}
    for p in sorted(RES.glob("exp11_blocks_n954_family10_*.json")):
        d = json.loads(p.read_text())
        for m, raw in d["models"].items():
            if m in fam_models:
                continue
            e = enrich_block_entry(d["meta"], raw)
            e["source"] = p.name
            fam_models[m] = e
    for p in sorted(RES.glob("exp11_blocks_n954_subject_*.json")):
        d = json.loads(p.read_text())
        for m, raw in d["models"].items():
            if m in subj_models:
                continue
            e = enrich_block_entry(d["meta"], raw)
            e["source"] = p.name
            subj_models[m] = e
    missing_f = [m for m in BLOCK_ORDER if m not in fam_models]
    missing_s = [m for m in BLOCK_ORDER if m not in subj_models]
    if missing_f or missing_s:
        raise SystemExit(f"missing block models family={missing_f} subject={missing_s}")
    block_base_meta = None
    for p in sorted(RES.glob("exp11_blocks_n954_family10_*.json")):
        block_base_meta = json.loads(p.read_text())["meta"]
        break

    def block_compare(a_key: str, b_key: str, label: str, cv: str) -> dict:
        models = fam_models if cv == "family10" else subj_models
        c = paired_compare(models[a_key], models[b_key], label)
        return {"a": a_key, "b": b_key, **(c or {})}

    block_pairs = {"family10": [], "subject": []}
    additions = [
        ("thickness", "task_plus_thickness"), ("area", "task_plus_area"),
        ("myelin", "task_plus_myelin"), ("subcortical", "task_plus_subcortical"),
        ("struct_all", "task_plus_struct"), ("diffusion", "task_plus_diffusion"),
        ("all_non_task", "task_plus_all_non_task"),
    ]
    for cv in ["family10", "subject"]:
        for block_name, key in additions:
            block_pairs[cv].append(block_compare(
                "task_stack", key, f"Task + {block_name} - task stack", cv))
        for alone in ["thickness", "area", "myelin", "subcortical", "struct_all", "diffusion"]:
            block_pairs[cv].append(block_compare(
                "task_stack", alone, f"{alone} - task stack", cv))
    lobo_pairs = {"family10": [], "subject": []}
    for cv in ["family10", "subject"]:
        for block_name in ["thickness", "area", "myelin", "subcortical", "diffusion"]:
            key = f"lobo_{block_name}"
            lobo_pairs[cv].append(block_compare(
                "task_plus_all_non_task", key, f"Without {block_name} - full stack", cv))

    blocks_meta = dict(block_base_meta or {})
    blocks_meta.pop("models", None)
    non_task = {
        "meta": blocks_meta,
        "labels": BLOCK_LABELS,
        "family10": {m: fam_models[m] for m in BLOCK_ORDER},
        "subject": {m: subj_models[m] for m in BLOCK_ORDER},
        "paired_vs_task_stack": block_pairs,
        "paired_leave_one_block_out": lobo_pairs,
        "alpha_summary": {
            "family10": {m: alpha_summary(fam_models[m]) for m in BLOCK_ORDER},
            "subject": {m: alpha_summary(subj_models[m]) for m in BLOCK_ORDER},
        },
        "notes": [
            "All block models use the same 954 subjects (all-7-task complete and diffusion-available) and identical covariates (age, sex, seven task motions).",
            "Task and structural blocks are Schaefer-1000 (998 populated parcels); the only near-full-cohort open individual diffusion connectome is distributed natively in Glasser-360 (Rosen & Halgren 2021, Zenodo 4060485, CC BY 4.0), so the diffusion block is 64,620 Glasser-360 edges. No individual Schaefer-1000 diffusion connectome exists in the public release.",
            "The naive concatenated ridge gives every standardized feature equal weight; the 64,620-edge diffusion block therefore contributes about 9x the total variance of the seven task blocks (6,986 features). This dilution is part of the honest pre-registered result.",
        ],
    }

    # 4. n=500 robustness.
    r500_entries = {}
    r500_order = []

    def attach_r500(key: str, label: str, family: str, full_f: dict, full_s: dict, path: Path):
        if not path.exists():
            return
        d = json.loads(path.read_text())
        r500_entries[key] = {
            "label": label,
            "group": family,
            "full_family10": {
                "n": full_f["n"], "n_features": full_f["n_features"],
                "r_median": full_f["summary"]["r"]["median"],
                "r_ci95": [full_f["summary"]["r"]["ci95_low"], full_f["summary"]["r"]["ci95_high"]],
                "r2_median": full_f["summary"]["r2"]["median"],
                "mae_median": full_f["summary"]["mae"]["median"],
                "hi_lo_formula_median": full_f["summary"]["hi_lo_formula"]["median"],
                "hi_lo_empirical_median": full_f["summary"]["hi_lo_empirical"]["median"],
                "within_10_median": full_f["summary"]["within_10"]["median"],
                "within_15_median": full_f["summary"]["within_15"]["median"],
            },
            "full_subject": {
                "r_median": full_s["summary"]["r"]["median"],
                "r_ci95": [full_s["summary"]["r"]["ci95_low"], full_s["summary"]["r"]["ci95_high"]],
            },
            "family10": d["family10_summary"],
            "subject": d["subject_summary"],
            "meta": d["meta"],
            "source": path.name,
        }
        r500_order.append(key)

    for r in RESOLUTIONS:
        key = f"schaefer{r}"
        attach_r500(key, f"Schaefer-{r}", "atlas", sweep[r]["family10"], sweep[r]["subject"],
                    RES / f"exp11_r500_schaefer{r}_n960.json")
    attach_r500("glasser360", "Glasser-360", "atlas", g360_f, g360_s,
                RES / "exp11_r500_glasser360_n960.json")
    attach_r500("glasser_matched200", "Glasser-360 matched 200 parcels", "atlas", gm_f, gm_s,
                RES / "exp11_r500_glasser_matched200_n960.json")
    for key in BLOCK_ORDER:
        attach_r500(f"block_{key}", BLOCK_LABELS[key], "block", fam_models[key], subj_models[key],
                    RES / f"exp11_r500_block_{key}_n954.json")
    robustness = {
        "meta": {
            "protocol": "20 random subject subsets of n=500 without replacement per model, seed SEED+1000*k; each subset gets one family10 and one subject-unique 10-fold design; identical pre-registered ridge recipe and alpha grid.",
            "subset_n": 500,
            "n_draws": 20,
            "seed": SEED,
            "note": "The full-cohort number and random-500 median use the same model recipe but different sample sizes; the median over subsets is the robustness summary, not a replacement for the full-cohort estimate.",
        },
        "models": r500_entries,
        "order": r500_order,
        "missing": [name for name, ok in [
                       ("schaefer100", "schaefer100" in r500_entries),
                       ("schaefer200", "schaefer200" in r500_entries),
                       ("schaefer400", "schaefer400" in r500_entries),
                       ("schaefer600", "schaefer600" in r500_entries),
                       ("schaefer1000", "schaefer1000" in r500_entries),
                       ("glasser360", "glasser360" in r500_entries),
                       ("glasser_matched200", "glasser_matched200" in r500_entries),
                   ] if not ok] + [m for m in BLOCK_ORDER if not m.startswith("lobo_") and f"block_{m}" not in r500_entries],
        "not_run_optional_lobo": [m for m in BLOCK_ORDER if m.startswith("lobo_") and f"block_{m}" not in r500_entries],
    }

    # Best model from the resolution sweep by family10 median r.
    best_key = max(res_curve, key=lambda k: res_curve[k]["family10"]["summary"]["r"]["median"])
    best = {
        "key": best_key,
        "label": res_curve[best_key]["label"],
        "requested_parcels": res_curve[best_key]["requested_parcels"],
        "populated_parcels": res_curve[best_key]["populated_parcels"],
        "family10_r": res_curve[best_key]["family10"]["summary"]["r"],
        "subject_r": res_curve[best_key]["subject"]["summary"]["r"],
        "family10_summary": res_curve[best_key]["family10"]["summary"],
        "subject_summary": res_curve[best_key]["subject"]["summary"],
        "n": res_curve[best_key]["family10"]["n"],
        "n_features": res_curve[best_key]["family10"]["n_features"],
        "previous_best_family10_r": sweep[200]["family10"]["summary"]["r"]["median"],
        "improvement_vs_previous_best_family10": round(
            res_curve[best_key]["family10"]["summary"]["r"]["median"] - sweep[200]["family10"]["summary"]["r"]["median"], 4),
        "improvement_vs_previous_best_subject": round(
            res_curve[best_key]["subject"]["summary"]["r"]["median"] - sweep[200]["subject"]["summary"]["r"]["median"], 4),
    }

    out = {
        "meta": {
            "experiment": "Experiment 11 - Resolution sweep, Schaefer vs Glasser explanation, non-task blocks and n=500 robustness",
            "base_commit": "32f4fad",
            "built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target": "CogTotalComp_AgeAdj",
            "headline_cv": "family_batch_grouped_10fold",
            "beside_cv": "subject_unique_10fold",
            "n_reps": 20,
            "n_all_task_common": 960,
            "n_task_plus_diffusion": 954,
            "alphas": [float(a) for a in ALPHAS],
            "family_grouping_source": sweep_meta.get("family_grouping_source"),
            "family_batch_summary": sweep_meta.get("family_batch_summary"),
            "schaefer_1000_note": "The public CBIG Schaefer2018 1000-parcel 7-network dlabel contains 998 populated labels (labels 533 and 903 have zero vertices); all 998 populated parcels are used and reported.",
            "schaefer_source": atlases.get("source"),
            "schaefer_200_note": "Schaefer-200 reuses the exact Experiment 9 matrix so Experiment 10 features reproduce exactly (max abs difference vs rebuilt 0.0076336 at 145 medial-wall vertices).",
            "diffusion": diffusion_meta,
            "diffusion_note": "No individual Schaefer-1000 diffusion connectome exists in the public HCP open release; the diffusion feature block is native Glasser-360 while task and structural blocks use Schaefer-1000.",
            "conventions": "Each ridge model uses per-subject block z-scoring, alpha tuned by inner 4-fold subject-unique CV strictly inside outer-training folds, outer 10-fold x 20 split designs. CI = 2.5th/97.5th percentiles over split designs. Paired comparisons subtract the same split design.",
        },
        "best": best,
        "resolution_curve": res_curve,
        "resolution_paired": res_pairs,
        "glasser_gap": gap,
        "non_task_blocks": non_task,
        "robustness_r500": robustness,
    }
    p = RES / "exp11_task_atlas_results.json"
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, p)
    print(f"wrote {p}")
    print(f"best {best['key']} family10 r={best['family10_r']['median']:.4f} subject r={best['subject_r']['median']:.4f}")
    print("r500 models included:", len(r500_entries), "missing:", robustness["missing"])


if __name__ == "__main__":
    main()
