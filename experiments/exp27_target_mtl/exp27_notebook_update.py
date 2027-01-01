"""Append the Experiment 27 section to the lab notebook."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP27TM_NOTE_START -->"
END = "<!-- EXP27TM_NOTE_END -->"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def fmt_r(m):
    r = m["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_p(p):
    if not p:
        return "—"
    return (
        f"{p['median_delta_r_first_minus_second']:+.4f} "
        f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}] "
        f"({p['n_reps_first_better_r']}/20 first-named better; excludes zero: {p['interval_excludes_zero']}; "
        f"above zero: {p['interval_above_zero']})"
    )


def build_section(data: dict) -> str:
    models = data["models"]
    pt = data["paired_tests"]
    w = data["weights"]
    rd = data["record_decision"]
    v = data["verdict"]
    pr = data["protocol"]
    labels = v["labels"]
    lv1 = rd["levers"]["target_transforms"]
    lv2 = rd["levers"]["multi_task"]

    L = [START]
    L.append("## Experiment 27 - Target transforms and multi-task learning")
    L.append("")
    L.append(
        "**Date:** 2027-01-01. **Status:** complete. **Cohort:** exact exp20/exp17 HCP Young Adult, n = 960. "
        "**Seeds:** the same 20 fresh family-batch-grouped split designs (20270103 + 1000*r; 10 folds; inner "
        "4-fold subject-unique tuning). **Paired against:** 0.6802 exact-S3 seven-input stack. "
        f"**Record line:** {'updated to ' + str(rd['record_after']) if rd['record_set'] else 'unchanged at 0.6802'}. "
        "**Aggregate-only JSON:** `experiments/results/exp27_target_mtl_results.json`."
    )
    L.append("")
    L.append("### Pre-registered protocol and kill rule")
    L.append("")
    L.append(f"- **Kill rule (written before run):** {pr['kill_rule_written_before_run']}")
    L.append(f"- **Record rule:** {pr['record_rule']}")
    L.append(
        "- **Lever 1 - target transforms:** rank-normalised target ridge (Blom normal scores inside each "
        "training set, inner 4-fold normal-score MSE tuning, inverse training empirical quantile map back "
        "to IQ units) and high/low logistic target (balanced median split of covariate-residual IQ; L2 kernel "
        "logistic regression with exact log loss and inner 4-fold logistic-loss tuning; training residual "
        "empirical quantile map back to IQ units). Both use the seven baseline feature blocks and the same "
        "NNLS stack recipe."
    )
    L.append(
        "- **Lever 2 - multi-task learning:** same seven feature blocks, jointly fitted on covariate-residual "
        "IQ plus seven complete NIH Toolbox age-adjusted cognitive subtests ("
        + ", ".join(f"`{x}`" for x in pr["lever_2_multi_task"]["auxiliary_targets"])
        + "). Within each training set all eight targets are standardised; the shared task-mean component "
        f"gets ridge penalty alpha and the IQ-specific deviation gets {pr['lever_2_multi_task']['coupling_ratio']:g}*alpha "
        "(fixed coupling ratio, not tuned); alpha is tuned on inner 4-fold IQ MSE only; predictions map back "
        "to IQ units and enter the same NNLS stack."
    )
    L.append("")
    L.append("### Plain answer and labels")
    L.append("")
    L.append(f"- {v['plain_answer']}")
    for key in ["stack_rank_normal", "stack_high_low_logistic", "stack_multi_task"]:
        L.append(f"- **{key} label:** {labels[key]}")
    L.append(f"- **One-line verdict:** {v['one_line']}")
    L.append(f"- **Honest ceiling:** {v['honest_ceiling']}")
    L.append(f"- **Needs from the owner:** {v['needs_from_owner']}")
    L.append("")
    L.append("### 1. Results on the 20 fresh seeds")
    L.append("")
    rows = []
    labels_map = {
        "baseline_exp20_stack7": "existing record (baseline)",
        "raw_recomputed_stack7": "sanity check",
        "stack_rank_normal": labels["stack_rank_normal"],
        "stack_high_low_logistic": labels["stack_high_low_logistic"],
        "stack_multi_task": labels["stack_multi_task"],
    }
    names = {
        "baseline_exp20_stack7": "Exp20 baseline: exact-S3 seven-input stack",
        "raw_recomputed_stack7": "Recomputed raw-target stack7 (sanity)",
        "stack_rank_normal": "Lever 1a: rank-normalised target stack",
        "stack_high_low_logistic": "Lever 1b: high/low logistic target stack",
        "stack_multi_task": "Lever 2: multi-task IQ-readout stack",
    }
    for key in ["baseline_exp20_stack7", "raw_recomputed_stack7", "stack_rank_normal", "stack_high_low_logistic", "stack_multi_task"]:
        sm = models[key]["summary"]
        rows.append([names[key], fmt_r(sm), f"{sm['r2']['median']:.4f}", f"{sm['mae']['median']:.3f}", labels_map[key]])
    L.append(md_table(["Model", "Median r [95% CI]", "R² median", "MAE median (IQ pts)", "Label"], rows))
    L.append("")
    bc = data["baseline_check"]
    L.append(
        f"- **Baseline check:** raw recomputation matches exp20 OOF predictions to max abs difference "
        f"{bc['raw_recomputed_vs_exp20_oof_max_abs_diff']}; identical r on {bc['reps_with_identical_r']}/"
        f"{bc['n_reps']} seeds."
    )
    L.append("")
    L.append("### 2. Paired fresh-seed comparisons against 0.6802")
    L.append("")
    L.append(
        "Delta r is first named model minus the exp20 0.6802 baseline, paired on the same 20 fresh seeds. "
        "Intervals are the 2.5th-97.5th percentiles of the 20 paired deltas."
    )
    L.append("")
    pairs = [
        ("rank_normal_minus_exp20_6802", "Rank-normalised target stack minus exp20 0.6802"),
        ("high_low_logistic_minus_exp20_6802", "High/low logistic stack minus exp20 0.6802"),
        ("multi_task_minus_exp20_6802", "Multi-task IQ-readout stack minus exp20 0.6802"),
        ("raw_recomputed_minus_exp20_6802", "Recomputed raw stack minus exp20 0.6802 (sanity)"),
        ("rank_normal_minus_raw_recomputed", "Rank-normalised target stack minus recomputed raw stack"),
        ("high_low_logistic_minus_raw_recomputed", "High/low logistic stack minus recomputed raw stack"),
        ("multi_task_minus_raw_recomputed", "Multi-task IQ-readout stack minus recomputed raw stack"),
    ]
    prow = []
    for k, lab in pairs:
        p = pt.get(k)
        if not p:
            continue
        prow.append([
            lab, f"{p['median_delta_r_first_minus_second']:+.4f}",
            f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
            f"{p['n_reps_first_better_r']}/20",
            "yes" if p["interval_excludes_zero"] else "no",
            "yes" if p["interval_above_zero"] else "no",
            f"{p['median_delta_r2_first_minus_second']:+.4f}",
            f"{p['median_delta_mae_first_minus_second']:+.3f}",
        ])
    L.append(md_table(
        ["Comparison", "Median Δr", "Paired 95% interval", "Seeds improved", "Excludes zero", "Above zero", "ΔR²", "ΔMAE"],
        prow,
    ))
    L.append("")
    L.append("### 3. Lever decisions, kill rule and record decision")
    L.append("")
    L.append(
        f"- **Lever 1 target transforms:** any paired interval above zero = {lv1['any_interval_above_zero']}; "
        f"kill rule triggered = {lv1['kill_rule_triggered']}; lever label = {lv1['label']}. "
        f"Rank-normalised = {labels['stack_rank_normal']}; high/low logistic = {labels['stack_high_low_logistic']}."
    )
    L.append(
        f"- **Lever 2 multi-task:** any paired interval above zero = {lv2['any_interval_above_zero']}; "
        f"kill rule triggered = {lv2['kill_rule_triggered']}; lever label = {lv2['label']}. "
        f"Multi-task = {labels['stack_multi_task']}."
    )
    for line in v.get("dead_end_one_liners", []):
        L.append(f"- **Dead end:** {line}")
    L.append(
        f"- **Record set:** {'YES' if rd['record_set'] else 'NO'}; record before {rd['record_before']:.4f}; "
        f"after {rd['record_after']:.4f}; qualifying models: {rd['qualifying_models'] or 'none'}; "
        f"winner: {rd['winner'] or 'none'}."
    )
    L.append("")
    L.append("### 4. Stack weights and base scores")
    L.append("")
    L.append("**NNLS stack weights across 200 outer folds** (median weight; nonzero share in parentheses):")
    L.append("")
    wkeys = [("stack_rank_normal", "Rank-normalised"), ("stack_high_low_logistic", "High/low logistic"), ("stack_multi_task", "Multi-task")]
    wrows = []
    for inp in w["stack_rank_normal"]["inputs"]:
        row = [inp]
        for k, _ in wkeys:
            d = w[k]["by_input"][inp]
            row.append(f"{d['median']:.4f} ({d['fraction_nonzero']*100:.1f}%)")
        wrows.append(row)
    L.append(md_table(["Stack input"] + [lab for _, lab in wkeys], wrows))
    L.append("")
    L.append("**Base-score medians (20 seeds; diagnostic only):**")
    L.append("")
    bs = data["base_scores"]
    brows = []
    for block in [
        "schaefer100_task", "schaefer200_task", "schaefer400_task", "schaefer600_task",
        "schaefer1000_task", "rest_block_exact_s3_schaefer200", "full86_contrast",
    ]:
        row = [block]
        for variant in ["raw", "rank", "logistic", "multi_task"]:
            x = bs.get(f"{variant}:{block}")
            row.append(f"{x['median_r']:.4f} [{x['ci95_low']:.4f}, {x['ci95_high']:.4f}]" if x else "—")
        brows.append(row)
    L.append(md_table(["Feature block", "Raw ridge", "Rank-normalised ridge", "High/low logistic", "Multi-task IQ"], brows))
    L.append("")
    L.append("### 5. Auxiliary target correlations")
    L.append("")
    arows = [
        [x["column"], x["description"], x["n_complete"], f"{x['mean']:.2f}", f"{x['sd']:.2f}", f"{x['pearson_r_with_primary_target']:.3f}"]
        for x in pr["lever_2_multi_task"]["aux_target_stats"]
    ]
    L.append(md_table(["Auxiliary target", "Description", "n complete", "Mean", "SD", "r with IQ"], arows))
    L.append("")
    L.append("### 6. Caveats")
    L.append("")
    for c in data["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append(
        "**Aggregate JSON:** `experiments/results/exp27_target_mtl_results.json` (also served at "
        "`/exp27_target_mtl_results.json`). Aggregate metrics, intervals, weights and protocol metadata only; "
        "no subject rows, subject IDs, raw images or credentials."
    )
    L.append("")
    L.append(END)
    return "\n".join(L)


def main():
    data = json.loads((RES / "exp27_target_mtl_results.json").read_text())
    nb = NB.read_text()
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
