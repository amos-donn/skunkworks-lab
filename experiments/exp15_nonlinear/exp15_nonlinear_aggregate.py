"""Aggregate Experiment 15 nonlinear-model results (aggregate only)."""
from __future__ import annotations

import datetime
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp15_nonlinear_common import (  # noqa: E402
    ALPHA_GRID, GBM_LEARNING_RATE, GBM_MAX_DEPTH, GBM_MAX_ITER, GBM_MIN_SAMPLES_LEAF,
    GBM_PATIENCE, KERNEL_GAMMAS, KERNEL_SIGMAS, MLP_HIDDEN, MLP_LR, MLP_MAX_EPOCHS,
    MLP_PATIENCE, MLP_WEIGHT_DECAY, NONLINEAR_MODEL_NAMES, OLD_SEED_BASE, PARTS_DIR,
    REPS, TARGET_MODEL, load_exp15_design, paired_compare, summarize_model,
)

PARTS = PARTS_DIR


def load_parts():
    parts = []
    for r in range(REPS):
        p = Path(PARTS) / f"rep{r:02d}.json"
        if not p.exists():
            raise RuntimeError(f"missing exp15 part {p}")
        parts.append(json.loads(p.read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def distribution(vals):
    a = np.array(vals, dtype=float)
    return {
        "n_folds": int(len(a)),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(a.mean()), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "q25": round(float(np.percentile(a, 25)), 4),
        "q75": round(float(np.percentile(a, 75)), 4),
    }


def main():
    parts = load_parts()
    data, splits, parts14 = load_exp15_design()
    n = 960
    model_names_all = [
        "exp14_stack_reference",
        "exp14_stack_reconstructed",
        "nested_lean_score_linear",
        "full86_ridge_score_linear",
    ] + NONLINEAR_MODEL_NAMES
    target_reps = [p["metrics"][TARGET_MODEL] for p in parts14]
    reps = {}
    for m in model_names_all:
        if m == "exp14_stack_reference":
            reps[m] = target_reps
        else:
            reps[m] = [p["metrics"][m] for p in parts]

    # Validate reconstruction against exp14 reps.
    def max_diff(name_a, name_b, key):
        return float(max(abs(a[key] - b[key]) for a, b in zip(reps[name_a], reps[name_b])))

    recon_validation = {
        "max_abs_r_diff_reconstructed_stack_vs_exp14_stack": max_diff(
            "exp14_stack_reconstructed", "exp14_stack_reference", "r"),
        "max_abs_r2_diff_reconstructed_stack_vs_exp14_stack": max_diff(
            "exp14_stack_reconstructed", "exp14_stack_reference", "r2"),
        "max_abs_mae_diff_reconstructed_stack_vs_exp14_stack": max_diff(
            "exp14_stack_reconstructed", "exp14_stack_reference", "mae"),
        "max_abs_r_diff_nested_lean_vs_exp14_nested_lean": float(max(
            abs(p["metrics"]["nested_lean_score_linear"]["r"] - q["metrics"]["nested_lean"]["r"])
            for p, q in zip(parts, parts14)
        )),
    }

    # Hyperparameter summaries from per-fold records.
    hyper = {}
    for m in NONLINEAR_MODEL_NAMES:
        folds = [f["models"][m] for p in parts for f in p["folds"]]
        if m.startswith("kernel_ridge"):
            gammas = [f["gamma"] for f in folds]
            sigmas = [f["sigma"] for f in folds]
            alphas = [f["alpha"] for f in folds]
            ach = Counter(float(a) for a in alphas)
            gch = Counter(float(g) for g in gammas)
            hyper[m] = {
                "kernel": "RBF: exp(-gamma * squared_distance) on training-fold-standardized features",
                "gamma_grid": [float(x) for x in KERNEL_GAMMAS],
                "sigma_grid": [float(x) for x in KERNEL_SIGMAS],
                "alpha_grid": [float(x) for x in ALPHA_GRID],
                "gamma": distribution(gammas),
                "sigma": distribution(sigmas),
                "alpha": distribution(alphas),
                "gamma_counts": {str(k): int(v) for k, v in sorted(gch.items())},
                "alpha_counts": {str(k): int(v) for k, v in sorted(ach.items())},
            }
        elif m.startswith("gradient_boosting"):
            n_est = [f["n_estimators"] for f in folds]
            hyper[m] = {
                "learner": "HistGradientBoostingRegressor (squared_error)",
                "learning_rate": GBM_LEARNING_RATE,
                "max_depth": GBM_MAX_DEPTH,
                "min_samples_leaf": GBM_MIN_SAMPLES_LEAF,
                "max_iter": GBM_MAX_ITER,
                "inner_early_stopping_patience": GBM_PATIENCE,
                "n_estimators": distribution(n_est),
                "n_estimators_counts": {str(k): int(v) for k, v in sorted(Counter(n_est).items())},
            }
        elif m.startswith("mlp"):
            epochs = [f["epochs"] for f in folds]
            hyper[m] = {
                "learner": "PyTorch MLP, ReLU, full-batch Adam",
                "hidden_layers": list(MLP_HIDDEN),
                "learning_rate": MLP_LR,
                "weight_decay": MLP_WEIGHT_DECAY,
                "max_epochs": MLP_MAX_EPOCHS,
                "inner_early_stopping_patience": MLP_PATIENCE,
                "epochs": distribution(epochs),
                "epochs_counts": {str(k): int(v) for k, v in sorted(Counter(epochs).items())},
            }

    runtime = sum(float(p.get("runtime_s", 0.0)) for p in parts)

    model_meta = {
        "exp14_stack_reference": (
            "Exp14 conditional NNLS stack of nested-lean task ridge score and rest-block ridge score "
            "(original 20 exp13 split seeds); the target to beat. Median r = 0.6526.", 2),
        "exp14_stack_reconstructed": (
            "Reconstruction of the exp14 NNLS stack from exp14 saved fold selections, alphas and stack weights; "
            "used to confirm exact alignment.", 2),
        "nested_lean_score_linear": (
            "Linear nested-lean task ridge score alone (exp14 fold selections and inner alpha tuning).", 1),
        "full86_ridge_score_linear": (
            "Linear 86-contrast full ridge score alone (all 85,828 features; inner alpha tuning inside each outer fold).", 1),
        "kernel_ridge_rbf_task_rest": (
            "RBF kernel ridge on the concatenated exp14 base scores [nested-lean task score, rest-block ridge score]. "
            "Kernel width and alpha tuned by inner 4-fold validation MSE inside each outer-training fold.", 2),
        "gradient_boosting_task_rest": (
            "Histogram gradient boosting on the concatenated exp14 base scores [nested-lean task score, rest-block ridge score]. "
            "Moderate depth and learning rate; number of trees chosen by inner 4-fold early stopping inside each outer-training fold.", 2),
        "mlp_task_rest": (
            "Small two-hidden-layer MLP on the concatenated exp14 base scores [nested-lean task score, rest-block ridge score]. "
            "Epochs chosen by inner 4-fold early stopping inside each outer-training fold.", 2),
        "kernel_ridge_rbf_full86": (
            "RBF kernel ridge on the 86-contrast full ridge score alone. Kernel width and alpha tuned by inner 4-fold validation MSE.", 1),
        "gradient_boosting_full86": (
            "Histogram gradient boosting on the 86-contrast full ridge score alone; inner 4-fold early stopping.", 1),
        "mlp_full86": (
            "Small two-hidden-layer MLP on the 86-contrast full ridge score alone; inner 4-fold early stopping.", 1),
    }

    models = {}
    for m in model_names_all:
        nfeat = model_meta[m][1]
        models[m] = {
            "meta": {"model": m, "description": model_meta[m][0], "n_features": nfeat},
            "summary": summarize_model(reps[m], n, nfeat, REPS, runtime if m != "exp14_stack_reference" else 0.0),
            "replicates": reps[m],
        }
        if m in hyper:
            models[m]["hyperparameters"] = hyper[m]

    paired = {}
    for m in model_names_all:
        if m == "exp14_stack_reference":
            continue
        p = paired_compare(models["exp14_stack_reference"], models[m], f"{m} - exp14_stack_reference")
        ci = p["delta_r_ci95"]
        p["interval_excludes_zero"] = bool(ci[0] > 0.0 or ci[1] < 0.0)
        p["beats_linear_stack_interval_excludes_zero"] = bool(ci[0] > 0.0)
        p["worse_than_linear_stack_interval_excludes_zero"] = bool(ci[1] < 0.0)
        paired[m] = p

    beating = [m for m in NONLINEAR_MODEL_NAMES if paired[m]["beats_linear_stack_interval_excludes_zero"]]
    positive_point = [m for m in NONLINEAR_MODEL_NAMES if paired[m]["median_delta_r_b_minus_a"] > 0]
    beat_summary = {
        "target": "exp14_stack_reference (original r = 0.6526)",
        "nonlinear_models": NONLINEAR_MODEL_NAMES,
        "models_beating_stack_interval_excludes_zero": beating,
        "n_models_beating_stack_interval_excludes_zero": len(beating),
        "models_with_positive_point_delta_r": positive_point,
        "any_model_beats_linear_stack_interval_excludes_zero": len(beating) > 0,
        "plain_statement": (
            "None of the six nonlinear models beat the exp14 linear stack with a paired 95% interval excluding zero."
            if not beating else
            "Models beating the exp14 linear stack with a paired 95% interval excluding zero: " + ", ".join(beating) + "."
        ),
    }

    out = {
        "meta": {
            "experiment": "Experiment 15 - Nonlinear models on the exp14 base scores",
            "built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target": "CogTotalComp_AgeAdj",
            "n": n,
            "n_reps": REPS,
            "headline_cv": "family-batch-grouped 10-fold (family10), original 20 exp13 split seeds",
            "split_seeds_base": OLD_SEED_BASE,
            "note": "Aggregate-only JSON: split-level metrics, paired split-design deltas and hyperparameter summaries; no subject rows, subject IDs, raw features or credentials.",
        },
        "protocol": {
            "cohort": "Same 960 all-7-task-complete HCP Young Adult subjects, target and covariates as Experiments 11-14.",
            "base_feature_set_task_rest": (
                "Two concatenated exp14 base scores: (1) nested-lean task ridge score (class-14 saved contrasts selected "
                "inside each outer-training fold, exact ridge refit with inner 4-fold alpha tuning) and (2) rest-block ridge "
                "score (exp8/exp12 Glasser-360 rest FC block, 64,620 edges, row-z-scored per subject, inner 4-fold alpha tuning). "
                "For outer-training rows these are inner-OOF scores; for outer-test rows these are predictions from models fit "
                "on the full outer-training fold. This matches the exp14 stacking inputs exactly."
            ),
            "feature_set_full86": (
                "Full 86-contrast ridge score alone: all 86 contrast maps x 998 Schaefer-1000 parcels = 85,828 features, "
                "inner 4-fold alpha tuning inside each outer-training fold; inner-OOF on outer-training rows, outer predictions on outer-test rows."
            ),
            "exp14_stack_reference": (
                "Exp14 conditional NNLS stack of the nested-lean task ridge score and rest-block ridge score, with free intercept "
                "and weights learned on inner-OOF scores inside each outer-training fold. Original median r = 0.6526; the target to beat."
            ),
            "kernel_ridge": (
                "RBF kernel ridge with predictive mean (y centered on training fold). Features standardized on training rows only. "
                "Inner 4-fold CV tunes kernel width sigma (grid 0.25, 0.5, 1, 2, 4, 8 in standardized feature units; gamma = 1/(2*sigma^2)) "
                "and ridge alpha (grid 0.01 to 100,000) by validation MSE. Final fit on outer-training rows; outer-test fold untouched."
            ),
            "gradient_boosting": (
                "HistGradientBoostingRegressor, squared error, learning_rate 0.05, max_depth 3, min_samples_leaf 10, max 300 trees. "
                "Inner 4-fold early stopping (patience 25 trees on validation MSE) chooses the best tree count per inner fold; median tree count "
                "is used to refit on outer-training rows. Outer-test fold untouched."
            ),
            "mlp": (
                "PyTorch MLP with two hidden layers (16, 8), ReLU, full-batch Adam (learning_rate 0.01, weight decay 0.0001), "
                "standardized features and target. Max 250 epochs; inner 4-fold early stopping (patience 20 epochs on validation MSE) "
                "chooses the best epoch per inner fold; median epoch count is used to refit on outer-training rows. Outer-test fold untouched."
            ),
            "covariates": (
                "Base task and rest scores include the same covariate component as exp11-14 (age, sex, seven task motions). "
                "No motion_rest was used; the covariate question was not rerun."
            ),
            "rows_and_folds": (
                "20 original exp14 split designs (seeds 20261231+1000*r, 10 family-batch-grouped folds each; 200 outer folds). "
                "Fresh split seeds were not rerun for exp15; the target to beat is the exp14 original-seed stack, median r = 0.6526."
            ),
            "n_features_task_rest": 2,
            "n_features_full86_score": 1,
            "rest_edges": 64620,
            "n_contrasts": 86,
            "n_parcels": 998,
            "n_features_full_contrast_matrix": 85828,
            "reference_stack_r": 0.6526,
        },
        "validation_vs_exp14": recon_validation,
        "models": models,
        "paired_vs_exp14_stack": paired,
        "beat_summary": beat_summary,
        "hyperparameters": hyper,
        "caveats": [
            "Single cohort (HCP Young Adult, n=960). All intervals are paired split-design intervals over 20 family-batch-grouped folds of the same subjects, not subject-sampling or external-validation intervals.",
            "Nonlinear models use the exp14 base scores as features: the two exp14 stack inputs (nested-lean task score, rest-block ridge score) concatenated, or the 86-contrast ridge score alone. They do not use the raw 64,620 rest edges or the raw 85,828 contrast features as nonlinear inputs.",
            "The nonlinear feature sets contain only 2 features or 1 feature. This tests nonlinearity and interactions in the existing scores, not new features or new data.",
            "Hyperparameter grids and early-stopping rules are fixed and modest; inner tuning and early stopping use inner folds of the outer-training rows only, and the outer test fold never enters scaling, tuning or early stopping.",
            "The exp14 stack target was recomputed and validated against exp14 parts; reconstruction max abs r difference is reported in validation_vs_exp14.",
            "No motion_rest was used; covariates stay age, sex and seven task motions as in exp11-14. The covariate question belongs to the other chat and was not rerun here.",
            "No cross-cohort or record claim on one cohort.",
        ],
    }
    kr = "kernel_ridge_rbf_task_rest"
    kr_r = models[kr]["summary"]["r"]["median"]
    kr_p = paired[kr]
    out["verdict"] = {
        "plain_answer": (
            f"None of the six nonlinear models beat the exp14 linear stack with a paired 95% interval excluding zero. "
            f"The closest is RBF kernel ridge on the exp14 base scores (nested-lean task score + rest-block ridge score): "
            f"median r = {kr_r:.4f} versus stack {models['exp14_stack_reference']['summary']['r']['median']:.4f}, "
            f"paired median Δr = {kr_p['median_delta_r_b_minus_a']:+.4f} "
            f"[{kr_p['delta_r_ci95'][0]:+.4f}, {kr_p['delta_r_ci95'][1]:+.4f}], "
            f"improved {kr_p['n_reps_b_better_r']}/20, ΔR² = {kr_p['median_delta_r2_b_minus_a']:+.4f}, "
            f"ΔMAE = {kr_p['median_delta_mae_b_minus_a']:+.3f}. Its interval includes zero. "
            "Gradient boosting and the MLP on the same base scores, and all three models on the 86-contrast ridge score alone, "
            "are at or below the stack."
        ),
        "models_beating_stack": (
            "None. No nonlinear model has a paired 95% interval excluding zero. "
            f"Only RBF kernel ridge on task score + rest block has a positive paired point estimate "
            f"({kr_p['median_delta_r_b_minus_a']:+.4f}), but its interval includes zero and its median r ({kr_r:.4f}) "
            f"is just below the stack ({models['exp14_stack_reference']['summary']['r']['median']:.4f}). "
            "The other five nonlinear models have negative point estimates versus the stack."
        ),
        "worth_another_pass": (
            "No on these features. Nonlinear models on 1–2 base scores do not add reliable signal over the linear stack. "
            "RBF kernel ridge on the base scores is effectively tied, and the rest lose. Another pass with the same features "
            "and these model classes is not justified. A useful next pass needs new information or features, more subjects, "
            "or an external cohort, not more tuning of these two scores."
        ),
        "owner_needs": (
            "No new data or service is needed. The record line stays at nested lean r = 0.649 (baseline 0.644, paired interval "
            "includes zero) and the conditional exp14 stack r = 0.6526. Stop the nonlinear model search on these base scores. "
            "If budget remains, put it on new subjects, new features, or external validation, not more nonlinear tuning here."
        ),
    }
    out_path = RES / "exp15_nonlinear_results.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(out_path)
    SITE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, SITE / "exp15_nonlinear_results.json")
    print("wrote", out_path, "and site copy")
    print("validation", recon_validation)
    for m in ["exp14_stack_reference", "nested_lean_score_linear", "full86_ridge_score_linear"] + NONLINEAR_MODEL_NAMES:
        s = models[m]["summary"]
        p = paired.get(m)
        line = f"{m}: r={s['r']['median']:.4f} [{s['r']['ci95_low']:.4f},{s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f} mae={s['mae']['median']:.2f} hi={s['hi_lo_formula']['median']:.2f}% emp={s['hi_lo_empirical']['median']:.2f}%"
        if p:
            line += f" vs_stack delta={p['median_delta_r_b_minus_a']:+.4f} [{p['delta_r_ci95'][0]:+.4f},{p['delta_r_ci95'][1]:+.4f}] improved={p['n_reps_b_better_r']}/20 dR2={p['median_delta_r2_b_minus_a']:+.4f} dMAE={p['median_delta_mae_b_minus_a']:+.3f}"
        print(line)
    print("beat summary", beat_summary)


if __name__ == "__main__":
    main()
