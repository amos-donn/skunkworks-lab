"""Combine Experiment 6 per-dataset results into one summary JSON.

Reads experiments/results/exp6_cc200.json and exp6_abide2_hcp.json and writes
experiments/results/exp6_results.json with summaries, comparison against the
ridge reference, and owner target checks.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"

DATASETS = [("cc200", "ABIDE I CC200"), ("abide2_hcp", "ABIDE II HCP2016")]
MODEL_LABELS = {
    "ridge_edges": "Ridge (full edges) - fixed-model reference",
    "krr_edges": "RBF kernel ridge (full edges)",
    "enet_edges": "Elastic net (full edges)",
    "gbm_edges": "Gradient boosting (top 100 edge PCs)",
    "mlp_edges": "Small MLP (top 100 edge PCs)",
    "ridge_compact": "Ridge (compact features)",
    "krr_compact": "RBF kernel ridge (compact features)",
    "enet_compact": "Elastic net (compact features)",
    "gbm_compact": "Gradient boosting (compact features)",
    "mlp_compact": "Small MLP (compact features)",
}
NONLINEAR = ["krr_edges", "gbm_edges", "mlp_edges", "krr_compact", "gbm_compact", "mlp_compact"]


def main() -> None:
    combined = {
        "meta": {
            "experiment": "Experiment 6 - Nonlinear models and compact interpretable features",
            "datasets": ["ABIDE I CC200", "ABIDE II HCP2016"],
            "target": "raw FIQ",
            "splits": "first 5 random site-grouped 6-fold designs from Experiment 2 (seed 20261231 + 1000*rep)",
            "tuning": "inner 4-fold site-grouped CV on MSE inside each outer-training set; no test-site labels or test-fold tuning",
            "feature_sets": {
                "edges": "full subject-z-scored Fisher-z edges after outer-training covariate residualisation and standardisation",
                "compact": "8-network functional block means (36) + node strength (200/379) + global efficiency (1) + modularity (1) + top 20 edge PCs = 258/437 features",
                "edge_pcs_100": "top 100 training-only PCs used for GBM and MLP on the edge side",
            },
            "model_labels": MODEL_LABELS,
        },
        "datasets": {},
        "comparison": {},
    }

    for key, label in DATASETS:
        d = json.loads((RES / f"exp6_{key}.json").read_text())
        models = d["models"]
        summaries = {m: models[m]["summary"] for m in models}
        combined["datasets"][key] = {
            "label": label,
            "n": d["meta"]["n"],
            "n_sites": d["meta"]["n_sites"],
            "n_edges": d["meta"]["n_edges"],
            "n_rois": d["meta"]["n_rois"],
            "n_compact_features": d["meta"]["n_compact_features"],
            "n_reps": d["meta"]["n_reps"],
            "runtime_s": d["meta"]["runtime_s"],
            "models": summaries,
        }

        ridge_r = summaries["ridge_edges"]["r"]["median"]
        ranked = sorted(
            models,
            key=lambda m: summaries[m]["r"]["median"],
            reverse=True,
        )
        best = ranked[0]
        deltas = {
            m: round(summaries[m]["r"]["median"] - ridge_r, 6) for m in models
        }
        max_split_r = max(
            summaries[m]["r"]["max"] for m in models
        )
        best_split_info = max(
            (
                {
                    "model": m,
                    "rep": r["rep"],
                    "r": r["r"],
                    "r2": r["r2"],
                    "mae": r["mae"],
                }
                for m in models
                for r in models[m]["replicates"]
            ),
            key=lambda x: x["r"],
        )
        combined["comparison"][key] = {
            "ridge_edges_median_r": ridge_r,
            "ranked_models": [
                {
                    "model": m,
                    "label": MODEL_LABELS[m],
                    "median_r": summaries[m]["r"]["median"],
                    "delta_vs_ridge_edges": deltas[m],
                    "median_r2": summaries[m]["r2"]["median"],
                    "median_mae": summaries[m]["mae"]["median"],
                    "hi_lo_formula": summaries[m]["hi_lo_formula"]["median"],
                    "hi_lo_empirical": summaries[m]["hi_lo_empirical"]["median"],
                    "ci_subject_95_median_rep": summaries[m]["ci_subject_95_median_rep"],
                    "ci_site_cluster_95_median_rep": summaries[m]["ci_site_cluster_95_median_rep"],
                    "n_splits_r_ge_050": summaries[m]["n_splits_r_ge_050"],
                }
                for m in ranked
            ],
            "best_model": best,
            "best_model_label": MODEL_LABELS[best],
            "best_median_r": summaries[best]["r"]["median"],
            "best_median_r2": summaries[best]["r2"]["median"],
            "best_median_mae": summaries[best]["mae"]["median"],
            "best_hi_lo_formula": summaries[best]["hi_lo_formula"]["median"],
            "best_hi_lo_empirical": summaries[best]["hi_lo_empirical"]["median"],
            "best_hi_lo_formula_any_model": max(summaries[m]["hi_lo_formula"]["median"] for m in models),
            "best_hi_lo_empirical_any_model": max(summaries[m]["hi_lo_empirical"]["median"] for m in models),
            "best_model_beats_ridge_edges": bool(summaries[best]["r"]["median"] > ridge_r),
            "any_nonlinear_beats_ridge_edges": bool(
                any(summaries[m]["r"]["median"] > ridge_r for m in NONLINEAR)
            ),
            "best_nonlinear_model": max(NONLINEAR, key=lambda m: summaries[m]["r"]["median"]),
            "best_nonlinear_median_r": max(summaries[m]["r"]["median"] for m in NONLINEAR),
            "any_nonlinear_delta_vs_ridge_edges": round(
                max(summaries[m]["r"]["median"] for m in NONLINEAR) - ridge_r, 6
            ),
            "max_single_split_r": max_split_r,
            "best_single_split": best_split_info,
            "any_model_median_r_ge_050": bool(any(summaries[m]["r"]["median"] >= 0.50 for m in models)),
            "any_model_median_r_gt_046": bool(any(summaries[m]["r"]["median"] > 0.46 for m in models)),
            "n_models_median_r_ge_050": int(sum(summaries[m]["r"]["median"] >= 0.50 for m in models)),
            "best_split_r": max_split_r,
        }

    out = RES / "exp6_results.json"
    out.write_text(json.dumps(combined, indent=2) + "\n")
    print(f"wrote {out}")
    for key, _ in DATASETS:
        c = combined["comparison"][key]
        print(
            f"{key}: best={c['best_model']} median r={c['best_median_r']:.4f} "
            f"(ridge_edges {c['ridge_edges_median_r']:.4f}); "
            f"best nonlin={c['best_nonlinear_model']} r={c['best_nonlinear_median_r']:.4f}; "
            f"any nonlinear beats ridge: {c['any_nonlinear_beats_ridge_edges']}; "
            f"r>=0.50: {c['any_model_median_r_ge_050']}"
        )


if __name__ == "__main__":
    main()
