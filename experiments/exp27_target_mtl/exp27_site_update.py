"""Update the lab site page with Experiment 27 numbers."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP27TM_LOG_START -->"
END = "<!-- EXP27TM_LOG_END -->"
MISSION_START = "<!-- EXP27TM_MISSION_START -->"
MISSION_END = "<!-- EXP27TM_MISSION_END -->"
STAT_START = "<!-- EXP27TM_STAT_START -->"
STAT_END = "<!-- EXP27TM_STAT_END -->"
PREV_MISSION_END = "<!-- EXP24GT_MISSION_END -->"
PREV_STAT_END = "<!-- EXP24GT_STAT_END -->"
PREV_LOG_START = "<!-- EXP24GT_LOG_START -->"
PREV_STAT_START = "<!-- EXP20RA_STAT_START -->"
PREV_STAT_END_RECORD = "<!-- EXP20RA_STAT_END -->"


def e(x) -> str:
    return html.escape(str(x), quote=True)


def table(headers, rows) -> str:
    out = ["<table><thead><tr>"]
    out += [f"<th>{e(h)}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def fmt_r(m):
    r = m["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_p(p):
    return (
        f"{p['median_delta_r_first_minus_second']:+.4f} "
        f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]"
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

    out = [START]
    out.append("<h3>Experiment 27 — Target transforms and multi-task learning</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult n=960, exact exp20 cohort · '
        '20 fresh family-batch-grouped seeds (20270103 + 1000·r) · paired against 0.6802 · '
        + (f"Record updated to {rd['record_after']:.4f}" if rd["record_set"] else "HCP record line unchanged at 0.6802")
        + " · Aggregate-only JSON</p>"
    )
    out.append(
        "<p><strong>Question.</strong> Test two levers on the exact 0.6802 seven-input stack and the same "
        "20 fresh seeds: (1) target transforms — rank-normalised target ridge and high/low logistic target, "
        "both mapped back to IQ units and stacked; and (2) multi-task learning — the same feature blocks "
        "trained jointly on IQ plus seven complete NIH Toolbox age-adjusted cognitive subtests, then read "
        "out IQ and stacked. Both levers were fitted inside outer-training folds only. A record needs a "
        "point estimate above 0.68 and a fresh-seed paired interval above zero; anything at or below 0.68 "
        "is a tie or replication.</p>"
    )
    out.append(
        "<p><strong>Kill rule (written before running):</strong> "
        + e(pr["kill_rule_written_before_run"])
        + "</p>"
    )

    out.append('<div class="box"><h3>1. Results on the 20 fresh seeds</h3>')
    rows = []
    lab_baseline = "existing record (baseline)"
    rows.append([
        e("Exp20 baseline: exact-S3 seven-input stack"), f"{models['baseline_exp20_stack7']['summary']['r']['median']:.4f}",
        f"[{models['baseline_exp20_stack7']['summary']['r']['ci95_low']:.4f}, {models['baseline_exp20_stack7']['summary']['r']['ci95_high']:.4f}]",
        f"{models['baseline_exp20_stack7']['summary']['r2']['median']:.4f}",
        f"{models['baseline_exp20_stack7']['summary']['mae']['median']:.3f}", e(lab_baseline),
    ])
    label_map = {
        "raw_recomputed_stack7": "sanity check",
        "stack_rank_normal": labels["stack_rank_normal"],
        "stack_high_low_logistic": labels["stack_high_low_logistic"],
        "stack_multi_task": labels["stack_multi_task"],
    }
    name_map = {
        "raw_recomputed_stack7": "Recomputed raw-target stack7 (sanity)",
        "stack_rank_normal": "Lever 1a: rank-normalised target stack",
        "stack_high_low_logistic": "Lever 1b: high/low logistic target stack",
        "stack_multi_task": "Lever 2: multi-task IQ-readout stack",
    }
    for key in ["raw_recomputed_stack7", "stack_rank_normal", "stack_high_low_logistic", "stack_multi_task"]:
        sm = models[key]["summary"]
        rr = sm["r"]
        rows.append([
            e(name_map[key]), f"{rr['median']:.4f}",
            f"[{rr['ci95_low']:.4f}, {rr['ci95_high']:.4f}]",
            f"{sm['r2']['median']:.4f}", f"{sm['mae']['median']:.3f}",
            e(label_map[key]),
        ])
    out.append(table(["Model", "Median r", "95% CI (20 seeds)", "R² median", "MAE median (IQ pts)", "Label"], rows))
    out.append(
        f"<p><strong>Baseline check:</strong> recomputed raw stack matches exp20 OOF predictions to max abs "
        f"difference {e(data['baseline_check']['raw_recomputed_vs_exp20_oof_max_abs_diff'])} and identical r "
        f"on {data['baseline_check']['reps_with_identical_r']}/{data['baseline_check']['n_reps']} seeds.</p>"
    )
    out.append(f"<p><strong>Plain answer:</strong> {e(v['plain_answer'])}</p>")
    out.append(f"<p><strong>One-line verdict:</strong> {e(v['one_line'])}</p>")
    out.append("</div>")

    out.append('<div class="box"><h3>2. Paired fresh-seed comparisons against 0.6802</h3>')
    out.append(
        "<p>Δr is first named model minus the exp20 0.6802 baseline, paired on the same 20 fresh seeds. "
        "Intervals are the 2.5th–97.5th percentiles of the 20 paired deltas. Seeds improved counts seeds "
        "where the new model has higher r than the baseline.</p>"
    )
    pairs = [
        ("rank_normal_minus_exp20_6802", "Rank-normalised target stack minus exp20 0.6802"),
        ("high_low_logistic_minus_exp20_6802", "High/low logistic stack minus exp20 0.6802"),
        ("multi_task_minus_exp20_6802", "Multi-task IQ-readout stack minus exp20 0.6802"),
        ("raw_recomputed_minus_exp20_6802", "Recomputed raw stack minus exp20 0.6802 (sanity)"),
    ]
    prow = []
    for k, lab in pairs:
        p = pt[k]
        if not p:
            continue
        prow.append([
            e(lab), f"{p['median_delta_r_first_minus_second']:+.4f}",
            f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
            f"{p['n_reps_first_better_r']}/20",
            "yes" if p["interval_excludes_zero"] else "no",
            "yes" if p["interval_above_zero"] else "no",
            f"{p['median_delta_r2_first_minus_second']:+.4f}",
            f"{p['median_delta_mae_first_minus_second']:+.3f}",
        ])
    out.append(table(
        ["Comparison", "Median Δr", "Paired 95% interval", "Seeds improved", "Excludes zero", "Above zero", "ΔR² median", "ΔMAE median (IQ pts)"],
        prow,
    ))
    out.append("</div>")

    out.append('<div class="box"><h3>3. Lever decisions and labels</h3>')
    lrows = [
        ["Lever 1: target transforms", e(f"rank-normalised: {labels['stack_rank_normal']}; high/low logistic: {labels['stack_high_low_logistic']}"),
         f"{'yes' if lv1['kill_rule_triggered'] else 'no'}", e(lv1["label"])],
        ["Lever 2: multi-task", e(labels["stack_multi_task"]),
         f"{'yes' if lv2['kill_rule_triggered'] else 'no'}", e(lv2["label"])],
    ]
    out.append(table(["Lever", "Variant labels", "Kill rule triggered", "Lever label"], lrows))
    for line in v.get("dead_end_one_liners", []):
        out.append(f"<p><strong>Dead end:</strong> {e(line)}</p>")
    out.append(
        f"<p><strong>Record decision:</strong> record set = {'YES' if rd['record_set'] else 'NO'}; "
        f"before {rd['record_before']:.4f}; after {rd['record_after']:.4f}; qualifying models = "
        f"{e(', '.join(rd['qualifying_models']) or 'none')}; winner = {e(rd['winner'] or 'none')}. "
        f"Rule: {e(rd['rule'])}</p>"
    )
    out.append(f"<p><strong>Honest ceiling:</strong> {e(v['honest_ceiling'])}</p>")
    out.append(f"<p><strong>Needs from the owner:</strong> {e(v['needs_from_owner'])}</p>")
    out.append("</div>")

    out.append('<div class="box"><h3>4. Stack weights</h3>')
    out.append("<p><strong>NNLS stack weights across 200 outer folds</strong> (median weight; nonzero share in parentheses):</p>")
    wkeys = [("stack_rank_normal", "Rank-normalised"), ("stack_high_low_logistic", "High/low logistic"), ("stack_multi_task", "Multi-task")]
    wrows = []
    for inp in w["stack_rank_normal"]["inputs"]:
        row = [e(inp)]
        for k, _ in wkeys:
            d = w[k]["by_input"][inp]
            row.append(f"{d['median']:.4f} ({d['fraction_nonzero']*100:.1f}%)")
        wrows.append(row)
    out.append(table(["Stack input"] + [lab for _, lab in wkeys], wrows))
    out.append("</div>")

    out.append('<div class="box"><h3>5. Protocol details</h3>')
    out.append(
        "<p><strong>Rank-normalised ridge:</strong> covariate-residual IQ rank-normalised with Blom scores "
        "inside each training set; ridge tuned on inner 4-fold normal-score MSE; predictions mapped back with "
        "the inverse training empirical quantile map; seven-input NNLS stack.</p>"
    )
    out.append(
        "<p><strong>High/low logistic:</strong> covariate-residual IQ split at the training median into balanced "
        "high/low labels; L2 kernel logistic regression with exact log loss "
        "<code>sum log(1+exp(-t f)) + alpha*||w||^2</code>; alpha tuned on inner 4-fold logistic loss; "
        "probabilities mapped back with the training residual empirical quantile map; seven-input NNLS stack.</p>"
    )
    out.append(
        "<p><strong>Multi-task learning:</strong> seven complete age-adjusted NIH Toolbox cognitive subtests "
        + e(", ".join(pr["lever_2_multi_task"]["auxiliary_targets"]))
        + ". Within each training set, IQ and each auxiliary residual are standardised; the shared task-mean "
        "component is penalised by alpha and the IQ-specific deviation by 4*alpha (fixed 4:1 coupling); alpha "
        "is tuned on inner 4-fold IQ MSE only; seven-input NNLS stack.</p>"
    )
    out.append(
        "<p><strong>Auxiliary target correlation with IQ:</strong> "
        + e("; ".join(
            f"{x['column']} r={x['pearson_r_with_primary_target']:.3f} (n={x['n_complete']})"
            for x in pr["lever_2_multi_task"]["aux_target_stats"]
        ))
        + ".</p>"
    )
    out.append("</div>")

    out.append("<h4>Caveats</h4><ul class=\"plain\">")
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append("</ul>")
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp27_target_mtl_results.json</code> '
        '(also <code>experiments/results/exp27_target_mtl_results.json</code>). Aggregate metrics, intervals, '
        'weights and protocol metadata only; no subject rows, subject IDs, raw images or credentials.</p>'
    )
    out.append(END)
    return "\n".join(out)


def _mission_sentence(data: dict) -> str:
    m = data["models"]
    pt = data["paired_tests"]
    labels = data["verdict"]["labels"]
    rd = data["record_decision"]
    pr = pt["rank_normal_minus_exp20_6802"]
    ph = pt["high_low_logistic_minus_exp20_6802"]
    pm = pt["multi_task_minus_exp20_6802"]
    rr = m["stack_rank_normal"]["summary"]["r"]
    rh = m["stack_high_low_logistic"]["summary"]["r"]
    rm = m["stack_multi_task"]["summary"]["r"]
    return (
        "Experiment 27 tested target transforms and multi-task learning on the same 20 fresh seeds against "
        f"the 0.6802 stack. Rank-normalised target ridge gave median r = {rr['median']:.4f} "
        f"[95% CI {rr['ci95_low']:.4f}, {rr['ci95_high']:.4f}], paired Δr = {pr['median_delta_r_first_minus_second']:+.4f} "
        f"[{pr['delta_r_ci95'][0]:+.4f}, {pr['delta_r_ci95'][1]:+.4f}] ({labels['stack_rank_normal']}). "
        f"High/low logistic target gave median r = {rh['median']:.4f} [95% CI {rh['ci95_low']:.4f}, {rh['ci95_high']:.4f}], "
        f"paired Δr = {ph['median_delta_r_first_minus_second']:+.4f} "
        f"[{ph['delta_r_ci95'][0]:+.4f}, {ph['delta_r_ci95'][1]:+.4f}] ({labels['stack_high_low_logistic']}). "
        f"Multi-task IQ readout (IQ + seven cognitive subtests) gave median r = {rm['median']:.4f} "
        f"[95% CI {rm['ci95_low']:.4f}, {rm['ci95_high']:.4f}], paired Δr = {pm['median_delta_r_first_minus_second']:+.4f} "
        f"[{pm['delta_r_ci95'][0]:+.4f}, {pm['delta_r_ci95'][1]:+.4f}] ({labels['stack_multi_task']}). "
        + (f"The record line moves to {rd['record_after']:.4f}." if rd["record_set"]
           else "Neither lever gives a paired interval above zero, so the HCP record stays 0.6802.")
        + " Uses one cohort (HCP Young Adult, n=960); no cross-cohort claim."
    )


def update_hero(page: str, data: dict) -> str:
    rd = data["record_decision"]
    m = data["models"]
    pt = data["paired_tests"]
    sentence = _mission_sentence(data)
    page = re.sub(re.escape(MISSION_START) + r".*?" + re.escape(MISSION_END) + r"\s*", "", page, flags=re.S)
    if PREV_MISSION_END in page:
        insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
        page = page.replace(PREV_MISSION_END, PREV_MISSION_END + insert, 1)
    else:
        raise RuntimeError("cannot find previous mission anchor")
    page = re.sub(re.escape(STAT_START) + r".*?" + re.escape(STAT_END) + r"\n?", "", page, flags=re.S)
    best_key = max(
        ["stack_rank_normal", "stack_high_low_logistic", "stack_multi_task"],
        key=lambda k: float(m[k]["summary"]["r"]["median"]),
    )
    best_r = m[best_key]["summary"]["r"]
    labels = data["verdict"]["labels"]
    card = (
        f"{STAT_START}\n"
        f'        <div class="stat"><div class="num">{best_r["median"]:.4f}</div>'
        f'<div class="lab">Exp 27 target transforms + multi-task · HCP YA n=960 · rank-normalised median r '
        f'{m["stack_rank_normal"]["summary"]["r"]["median"]:.4f} '
        f'(Δr {pt["rank_normal_minus_exp20_6802"]["median_delta_r_first_minus_second"]:+.4f} '
        f'[{pt["rank_normal_minus_exp20_6802"]["delta_r_ci95"][0]:+.4f}, {pt["rank_normal_minus_exp20_6802"]["delta_r_ci95"][1]:+.4f}]), '
        f'high/low logistic r {m["stack_high_low_logistic"]["summary"]["r"]["median"]:.4f} '
        f'(Δr {pt["high_low_logistic_minus_exp20_6802"]["median_delta_r_first_minus_second"]:+.4f} '
        f'[{pt["high_low_logistic_minus_exp20_6802"]["delta_r_ci95"][0]:+.4f}, {pt["high_low_logistic_minus_exp20_6802"]["delta_r_ci95"][1]:+.4f}]), '
        f'multi-task r {m["stack_multi_task"]["summary"]["r"]["median"]:.4f} '
        f'(Δr {pt["multi_task_minus_exp20_6802"]["median_delta_r_first_minus_second"]:+.4f} '
        f'[{pt["multi_task_minus_exp20_6802"]["delta_r_ci95"][0]:+.4f}, {pt["multi_task_minus_exp20_6802"]["delta_r_ci95"][1]:+.4f}]) · '
        f'{"record updated" if rd["record_set"] else "not a record change; HCP record stays 0.6802"}</div></div>\n'
        f"        {STAT_END}\n"
    )
    if PREV_STAT_END in page:
        page = page.replace(PREV_STAT_END, PREV_STAT_END + "\n" + card, 1)
    else:
        raise RuntimeError("cannot find previous stat anchor")
    if rd["record_set"]:
        new_card = (
            f"{PREV_STAT_START}\n"
            f'        <div class="stat"><div class="num">{rd["record_after"]:.4f}</div>'
            f'<div class="lab">Record line · Exp 27 target transforms + multi-task · HCP Young Adult n=960 · '
            f'fresh-seed paired 95% interval above zero</div></div>\n'
            f"        {PREV_STAT_END_RECORD}"
        )
        page = re.sub(
            re.escape(PREV_STAT_START) + r".*?" + re.escape(PREV_STAT_END_RECORD),
            new_card, page, count=1, flags=re.S,
        )
    return page


def main():
    data = json.loads((RES / "exp27_target_mtl_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    if PREV_LOG_START in page:
        page = page.replace(PREV_LOG_START, section + "\n" + PREV_LOG_START, 1)
    elif "</main>" in page:
        page = page.replace("</main>", section + "\n</main>", 1)
    else:
        raise RuntimeError("cannot find site insertion anchor")
    page = update_hero(page, data)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section))


if __name__ == "__main__":
    main()
