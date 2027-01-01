"""Append/update the Experiment 15 nonlinear-model section in notebook/LAB_NOTEBOOK.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP15NL_NOTE_START -->"
END = "<!-- EXP15NL_NOTE_END -->"

LABELS = {
    "exp14_stack_reference": "Exp14 NNLS stack: nested-lean task + rest block (target to beat)",
    "nested_lean_score_linear": "Linear nested-lean task score alone (reference)",
    "full86_ridge_score_linear": "Linear 86-contrast ridge score alone (reference)",
    "kernel_ridge_rbf_task_rest": "Kernel ridge RBF — task score + rest block",
    "gradient_boosting_task_rest": "Gradient boosting — task score + rest block",
    "mlp_task_rest": "Small MLP (2 hidden layers) — task score + rest block",
    "kernel_ridge_rbf_full86": "Kernel ridge RBF — 86-contrast ridge score alone",
    "gradient_boosting_full86": "Gradient boosting — 86-contrast ridge score alone",
    "mlp_full86": "Small MLP (2 hidden layers) — 86-contrast ridge score alone",
}
FEATURE_LABELS = {
    "exp14_stack_reference": "2 base scores",
    "nested_lean_score_linear": "1 task score",
    "full86_ridge_score_linear": "1 task score",
    "kernel_ridge_rbf_task_rest": "2 base scores",
    "gradient_boosting_task_rest": "2 base scores",
    "mlp_task_rest": "2 base scores",
    "kernel_ridge_rbf_full86": "1 task score",
    "gradient_boosting_full86": "1 task score",
    "mlp_full86": "1 task score",
}


def md_row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def md_header(cells):
    return md_row(cells) + "\n" + "| " + " | ".join(["---"] * len(cells)) + " |"


def paired_cells(p):
    if not p:
        return ["—"] * 5
    ci = p["delta_r_ci95"]
    return [f"{p['median_delta_r_b_minus_a']:+.4f}", f"[{ci[0]:+.4f}, {ci[1]:+.4f}]",
            f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
            f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}"]


def build_section(data: dict) -> str:
    proto = data["protocol"]
    models = data["models"]
    paired = data["paired_vs_exp14_stack"]
    beat = data["beat_summary"]
    hyper = data["hyperparameters"]
    val = data["validation_vs_exp14"]
    lines = [START, ""]
    lines.append("## Experiment 15 - Nonlinear models on the exp14 base scores")
    lines.append("")
    lines.append(
        "**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj. "
        f"**Cohort:** n={data['meta']['n']} all-7-task-complete HCP Young Adult subjects, same rows as Experiments 11–14. "
        f"**Headline CV:** 20 original family-batch-grouped 10-fold split designs (seeds {data['meta']['split_seeds_base']}+1000·r; 200 outer folds). "
        "**Question:** linear stacking has run out of room. Does nonlinearity buy anything on the exp14 base scores "
        "(nested-lean task score + rest-block ridge score) or on the 86-contrast ridge score alone? "
        "The number to beat is the exp14 nested-lean + rest NNLS stack, median r = 0.6526 on the original seeds."
    )
    lines.append("")
    lines.append("**Protocol.**")
    lines.append("")
    lines.append(
        "- **Rows and target:** same 960 HCP Young Adult subjects, target and covariates as Experiments 11–14. "
        "20 original exp14 split designs (10 family-batch-grouped folds each). Fresh split seeds were not rerun."
    )
    lines.append(
        "- **Base feature set (task score + rest block):** two concatenated exp14 base scores — (1) the nested-lean task ridge score "
        "(exp14 saved fold selections, exact ridge refit, inner 4-fold alpha tuning) and (2) the rest-block ridge score "
        f"(Glasser-360 rest FC block, {proto['rest_edges']:,} edges, row-z per subject, inner 4-fold alpha tuning). "
        "Outer-training rows use inner-OOF scores; outer-test rows use predictions from models fit on the full outer-training fold. "
        "This matches the exp14 stack inputs."
    )
    lines.append(
        f"- **Feature set (86-contrast ridge score alone):** full 86-contrast ridge score ({proto['n_features_full_contrast_matrix']:,} features; "
        "inner alpha tuning inside each outer fold) as a single feature."
    )
    lines.append(
        f"- **Kernel ridge RBF:** RBF kernel on training-fold-standardized features, intercept via training-fold target mean. "
        f"Inner 4-fold CV tunes kernel width σ (grid 0.25, 0.5, 1, 2, 4, 8 in standardized feature units; γ = 1/(2σ²)) and ridge α "
        f"(grid 0.01–100,000) by validation MSE. Final fit on outer-training rows; outer test fold never used for tuning or scaling."
    )
    lines.append(
        "- **Gradient boosting:** histogram gradient boosting, squared error, learning rate 0.05, max depth 3, min samples per leaf 10, "
        "max 300 trees. Inner 4-fold early stopping (patience 25 trees on validation MSE) chooses the tree count; the median inner choice "
        "is refit on outer-training rows. Outer test fold untouched."
    )
    lines.append(
        "- **Small MLP:** two hidden layers (16, 8), ReLU, full-batch Adam (learning rate 0.01, weight decay 0.0001), standardized features "
        "and target. Inner 4-fold early stopping (patience 20 epochs on validation MSE) chooses the epoch count; the median inner choice "
        "is refit on outer-training rows. Outer test fold untouched."
    )
    lines.append(
        "- **No leakage and covariates:** base scores carry the same covariate component as exp11–14 (age, sex, 7 task motions). "
        "No motion_rest was used; the covariate question was not rerun. Aggregate only; no subject rows, IDs, raw features or credentials."
    )
    lines.append("")

    v = data.get("verdict") or {}
    if v:
        lines.append("### Plain answer and whether another pass is worth it")
        lines.append("")
        for key, label in [("plain_answer", "Plain answer"), ("models_beating_stack", "Which models beat the linear stack?"),
                           ("worth_another_pass", "Is another pass worth it?"), ("owner_needs", "Needs from the owner")]:
            if v.get(key):
                lines.append(f"- **{label}:** {v[key]}")
        lines.append("")

    lines.append("### 1. Nonlinear models versus the exp14 linear stack (n=960, original 20 split designs)")
    lines.append("")
    lines.append(
        "All deltas are paired against the exp14 NNLS stack over the same 20 family-batch-grouped split designs. "
        "ΔR² and ΔMAE are model minus stack (negative ΔMAE = lower error). 95% ranges are 2.5–97.5 percentiles across the 20 split designs. "
        "Nonlinear models use only 2 base score features or 1 task score feature; they do not use raw rest edges or raw contrast features as nonlinear inputs."
    )
    lines.append("")
    hdr = ["Feature set", "Model", "Features", "r", "95% CI", "R²", "MAE", "Formula high/low", "Empirical high/low",
           "Δr vs stack", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr))
    order = ["exp14_stack_reference", "nested_lean_score_linear", "full86_ridge_score_linear",
             "kernel_ridge_rbf_task_rest", "gradient_boosting_task_rest", "mlp_task_rest",
             "kernel_ridge_rbf_full86", "gradient_boosting_full86", "mlp_full86"]
    for m in order:
        s = models[m]["summary"]
        r = s["r"]
        pc = ["—"] * 5 if m == "exp14_stack_reference" else paired_cells(paired[m])
        lines.append(md_row([
            FEATURE_LABELS[m], LABELS[m], f"{s['n_features']}",
            f"{r['median']:.4f}", f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]",
            f"{s['r2']['median']:.4f}", f"{s['mae']['median']:.2f}",
            f"{s['hi_lo_formula']['median']:.2f}%", f"{s['hi_lo_empirical']['median']:.2f}%",
        ] + pc))
    lines.append("")
    lines.append(
        f"**Target reconstruction check:** exp14 stack reference r = {models['exp14_stack_reference']['summary']['r']['median']:.4f}; "
        f"reconstructed stack max |Δr| = {val['max_abs_r_diff_reconstructed_stack_vs_exp14_stack']:.6f}; "
        f"nested-lean reconstruction max |Δr| = {val['max_abs_r_diff_nested_lean_vs_exp14_nested_lean']:.6f}."
    )
    lines.append("")
    lines.append("**Interval test against the linear stack.**")
    lines.append("")
    hdr_b = ["Nonlinear model", "Median Δr vs stack", "95% interval", "Improved", "Interval excludes zero?", "Beats stack?"]
    lines.append(md_header(hdr_b))
    for m in ["kernel_ridge_rbf_task_rest", "gradient_boosting_task_rest", "mlp_task_rest",
              "kernel_ridge_rbf_full86", "gradient_boosting_full86", "mlp_full86"]:
        p = paired[m]
        lines.append(md_row([
            LABELS[m], f"{p['median_delta_r_b_minus_a']:+.4f}",
            f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
            f"{p['n_reps_b_better_r']}/20",
            "yes" if p["interval_excludes_zero"] else "no",
            "yes" if p["beats_linear_stack_interval_excludes_zero"] else "no",
        ]))
    lines.append("")
    lines.append(f"**Plain statement:** {beat['plain_statement']}")
    if beat["models_with_positive_point_delta_r"]:
        lines.append("Point-estimate improvements without interval requirement: " + ", ".join(beat["models_with_positive_point_delta_r"]) + ".")
    else:
        lines.append("No nonlinear model has a positive point-estimate delta r against the stack.")
    lines.append("")

    lines.append("### 2. Hyperparameter choices across outer folds")
    lines.append("")
    lines.append("All tuning and early stopping use inner 4-fold splits of the outer-training rows only. Values are medians (min–max) across 200 outer folds.")
    lines.append("")
    hdr_h = ["Model", "Setting", "Median (min–max)", "Most common"]
    lines.append(md_header(hdr_h))
    for m in ["kernel_ridge_rbf_task_rest", "kernel_ridge_rbf_full86"]:
        h = hyper[m]
        gc = h["gamma_counts"]
        g_mode = max(gc, key=gc.get) if gc else "—"
        ac = h["alpha_counts"]
        a_mode = max(ac, key=ac.get) if ac else "—"
        lines.append(md_row([
            f"{LABELS[m]} · RBF kernel ridge",
            f"σ {h['sigma']['median']:.3f} ({h['sigma']['min']:.3f}–{h['sigma']['max']:.3f})",
            f"α {h['alpha']['median']:g} ({h['alpha']['min']:g}–{h['alpha']['max']:g})",
            f"σ {float(g_mode):g}, α {float(a_mode):g}",
        ]))
    for m in ["gradient_boosting_task_rest", "gradient_boosting_full86"]:
        h = hyper[m]
        nc = h["n_estimators_counts"]
        mode = max(nc, key=nc.get) if nc else "—"
        lines.append(md_row([
            f"{LABELS[m]} · gradient boosting",
            f"trees {h['n_estimators']['median']:.0f} ({h['n_estimators']['min']:.0f}–{h['n_estimators']['max']:.0f})",
            f"learning rate {h['learning_rate']}, depth {h['max_depth']}, min leaf {h['min_samples_leaf']}",
            f"trees {mode}",
        ]))
    for m in ["mlp_task_rest", "mlp_full86"]:
        h = hyper[m]
        ec = h["epochs_counts"]
        mode = max(ec, key=ec.get) if ec else "—"
        lines.append(md_row([
            f"{LABELS[m]} · small MLP",
            f"epochs {h['epochs']['median']:.0f} ({h['epochs']['min']:.0f}–{h['epochs']['max']:.0f})",
            f"hidden {h['hidden_layers']}, learning rate {h['learning_rate']}, weight decay {h['weight_decay']}",
            f"epochs {mode}",
        ]))
    lines.append("")

    lines.append("### 3. Caveats and what remains unconfirmed")
    lines.append("")
    for c in data["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append(
        "**Aggregate JSON:** `experiments/results/exp15_nonlinear_results.json` (also served at `/exp15_nonlinear_results.json`). "
        "Contains split-level metrics, paired split-design summaries and hyperparameter summaries only; "
        "no subject rows, subject IDs, raw data or credentials."
    )
    lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main():
    data = json.loads((RES / "exp15_nonlinear_results.json").read_text())
    nb = NB.read_text() if NB.exists() else ""
    text = build_section(data)
    pat = re.compile(re.escape(START) + ".*?" + re.escape(END), flags=re.S)
    if pat.search(nb):
        nb = pat.sub(text, nb, count=1)
    else:
        nb = nb.rstrip() + "\n\n" + text + "\n"
    NB.write_text(nb)
    print("updated", NB, "bytes", len(nb), "lines", nb.count("\n"))


if __name__ == "__main__":
    main()
