"""Insert the Experiment 23 larger-n HCP Young Adult section into the site."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP23LG_LOG_START -->"
END = "<!-- EXP23LG_LOG_END -->"
MISSION_START = "<!-- EXP23LG_MISSION_START -->"
MISSION_END = "<!-- EXP23LG_MISSION_END -->"
STAT_START = "<!-- EXP23LG_STAT_START -->"
STAT_END = "<!-- EXP23LG_STAT_END -->"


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


def fmt_r(summary):
    r = summary["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_p(p):
    if not p:
        return "—"
    return (
        f"{p['median_delta_r_first_minus_second']:+.4f} "
        f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]"
    )


def build_section(data: dict) -> str:
    cd = data["cohort_definition"]
    cfgs = data["configs"]
    full = cfgs["full979"]
    res = cfgs["resampled960"]
    curve = data["learning_curve"]
    pt = data["paired_tests"]
    rd = data["record_decision"]
    v = data["verdict"]
    tc = cd["task_coverage"]
    w = full["stack_weights"]

    out = [START]
    out.append("<h3>Experiment 23 — Larger-n HCP Young Adult stack (n=979)</h3>")
    out.append(
        '<p class="note">2027-01-01 · Complete · n=979 (960 all-7-task + 19 with WM and relational but missing 1–2 other tasks) · '
        f'{"Record updated to " + str(rd["record_after"]) if rd["changed"] else "HCP record line unchanged at 0.6802"}</p>'
    )
    out.append(
        "<p><strong>Question.</strong> Can more HCP Young Adult subjects buy accuracy when the feature set is already mined out? "
        "Define every HCP Young Adult with quantified IQ, a cleaned resting set and usable working-memory and relational task runs; "
        "rebuild the seven-input stack (five Schaefer task scales + 86-contrast score + exact-S3 rest) with missing task cells "
        "handled inside training folds only; compare with the 960-subject 0.6802 result and a resampled 960-of-979 subset; "
        "and map the learning curve at n=480, 700, 960 and full n on the same 20 fresh seeds.</p>"
    )

    out.append('<div class="box"><h3>1. Cohort: n = 979 and task coverage</h3>')
    out.append(
        "<p><strong>Rule:</strong> HCP Young Adults with quantified IQ (<code>CogTotalComp_AgeAdj</code>), cleaned resting-state "
        "runs (four MSMAll ICA-FIX hp2000_clean runs, exact-S3 extraction), and usable task maps for at least working memory "
        "(WM, cope11 2BK−0BK) and relational (cope4 REL−MATCH). No outcome-based filtering. The base pool is 996 subjects with "
        "IQ + cleaned rest + usable WM; 17 lack a usable relational task, leaving <strong>979</strong>. All 960 original "
        "all-7-task-complete subjects are in this set; 19 are added. Of 1,187 behavioral-target HCP subjects, 191 lack the "
        "cleaned rest/WM/motion base in exp8.</p>"
    )
    out.append(
        table(
            ["Task", "Usable among 979"],
            [[t, f"{tc['counts_by_task'][t]}/979"] for t in ["wm", "relational", "social", "motor", "language", "emotion", "gambling"]],
        )
    )
    out.append("<p><strong>Coverage patterns (WM,Rel,Soc,Mot,Lan,Emo,Gam):</strong></p>")
    out.append(
        table(
            ["Pattern", "n", "Missing tasks"],
            [[p["pattern_wm_rel_social_motor_language_emotion_gambling"], p["n"],
              ", ".join(p["missing_tasks"]) if p["missing_tasks"] else "none"] for p in tc["patterns"]],
        )
    )
    out.append(
        f"<p><strong>Missing cells:</strong> {cd['missing_cells']['subject_task_cells_missing']} missing subject-task cells "
        f"of 6,853 (18 subjects miss one non-WM/relational task, one misses motor and gambling). Scale-1000 missing feature "
        f"cells {cd['missing_cells']['scale_1000_feature_cells_missing']}; 86-contrast missing scalar cells "
        f"{cd['missing_cells']['contrast_86_scalar_cells_missing']} (240 contrast rows × 998 parcels); rest edges missing 0. "
        "Every missing feature cell is filled with a per-feature median computed from observed outer-training rows only; "
        "outer-test features and outer-fold targets never enter imputation. Missing task-motion covariates use the existing "
        "outer-training median rule in <code>prepare_outer()</code>.</p>"
    )
    out.append(
        "<p><strong>Extraction:</strong> 19 extra subjects streamed from HCP S3: exact-S3 Schaefer-200 rest FC from four cleaned "
        "runs per subject, and 86-contrast Schaefer-1000 maps for the tasks each subject has (no raw images written). Validation: "
        f"960-row rest row-z vs exp20 max abs {cd['validations']['rest_960_rowz_vs_exp20_max_abs']}; extra scale-1000 selected-7 "
        f"vs 86-contrast max abs {cd['validations']['extra_scale1000_selected7_vs_86_rowz_max_abs']}.</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>2. Features, training-fold missingness and nested protocol</h3>')
    out.append(
        "<p><strong>Base scores:</strong> five Schaefer task scales (100/200/400/600/1000 parcels; seven selected task contrasts, "
        "per-subject row-z within each observed task block, training-fold covariate residualisation and standardisation, ridge "
        "with inner 4-fold subject-unique alpha tuning on 0.01–100000); the 86-contrast Schaefer-1000 ridge score; and the "
        "exact-S3 Schaefer-200 resting FC score (19,900 edges).</p>"
    )
    out.append(
        "<p><strong>Stack:</strong> NNLS with free intercept learned on inner-OOF base scores inside each outer-training fold only; "
        "inputs five scale scores + exact-S3 rest + 86-contrast score. Same 20 fresh family-batch-grouped split seeds as "
        "exp17/exp20 (20270103 + 1000·r; 10 folds each), inner 4-fold alpha tuning, covariates age, sex and seven task motions. "
        "<strong>Training-fold-only missingness:</strong> per-feature medians from observed outer-training rows fill missing "
        "outer-training and outer-test feature cells before residualisation and standardisation; no outer-fold target is used.</p>"
    )
    out.append(
        f"<p><strong>Learning curve:</strong> n=480 and n=700 are nested sorted-ID prefixes of the original 960 all-7-task subset; "
        "n=960 is the published exp20 0.6802 result on that exact 960; full n=979 is the larger set. Every point uses the same 20 "
        f"fresh seed designs. <strong>Resampled 960 control:</strong> one pre-specified random 960-of-979 subset without replacement "
        f"(numpy seed {data['meta']['resampled_960_seed']}, rerun on the same 20 seeds).</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>3. Results and learning curve</h3>')
    rows = []
    for item in curve:
        rows.append([
            f"{item['config']} (n={item['n']})", e(item["definition"]),
            f"{item['median_stack_r']:.4f}", f"[{item['stack_r_ci95'][0]:.4f}, {item['stack_r_ci95'][1]:.4f}]",
            f"{item['stack_r2_median']:.4f}", f"{item['stack_mae_median']:.3f}",
        ])
    out.append(table(["Config", "Definition", "Stack median r", "95% CI (20 seeds)", "R² median", "MAE (IQ pts)"], rows))
    out.append(
        f"<p><strong>Full n=979 vs published 0.6802 (n=960):</strong> paired fresh-seed Δr = "
        f"{fmt_p(pt['full979_minus_published960'])}; {pt['full979_minus_published960']['n_reps_first_better_r']}/20 seeds with full 979 better; "
        f"interval excludes zero: {pt['full979_minus_published960']['interval_excludes_zero']}. "
        f"<strong>Full n=979 vs resampled 960-of-979:</strong> paired Δr = {fmt_p(pt['full979_minus_resampled960'])}; "
        f"{pt['full979_minus_resampled960']['n_reps_first_better_r']}/20 seeds with full 979 better; interval excludes zero: "
        f"{pt['full979_minus_resampled960']['interval_excludes_zero']}.</p>"
    )
    pair_rows = []
    for k, lab in [
        ("full979_minus_published960", "Full 979 minus published 960 (0.6802)"),
        ("full979_minus_resampled960", "Full 979 minus resampled 960-of-979"),
        ("resampled960_minus_published960", "Resampled 960 minus published 960"),
        ("full979_minus_n700", "Full 979 minus n=700 prefix"),
        ("full979_minus_n480", "Full 979 minus n=480 prefix"),
        ("n960_published_minus_n700", "Published 960 minus n=700 prefix"),
        ("n700_minus_n480", "n=700 prefix minus n=480 prefix"),
    ]:
        p = pt[k]
        if p:
            pair_rows.append([
                e(lab), f"{p['median_delta_r_first_minus_second']:+.4f}",
                f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
                f"{p['n_reps_first_better_r']}/20", "yes" if p["interval_excludes_zero"] else "no",
            ])
    out.append("<p><strong>Paired fresh-seed comparisons</strong> (Δr = first named config minus second; interval is 2.5–97.5 percentiles of "
               "the 20 paired seed deltas; all comparisons share the 20 fresh seeds):</p>")
    out.append(table(["Comparison", "Median Δr", "Paired 95% interval", "Seeds first better", "Excludes zero"], pair_rows))
    out.append(
        f"<p><strong>What this says:</strong> {e(v['plain_answer'])}</p>"
    )
    out.append("</div>")

    out.append('<div class="box"><h3>4. Full n=979 base scores and stack weights</h3>')
    brow = []
    for key, lab in [
        ("scale100_task_score", "Schaefer-100 task score"),
        ("scale200_task_score", "Schaefer-200 task score"),
        ("scale400_task_score", "Schaefer-400 task score"),
        ("scale600_task_score", "Schaefer-600 task score"),
        ("scale1000_task_score", "Schaefer-1000 task score"),
        ("full86_contrast_score", "86-contrast Schaefer-1000 score"),
        ("rest_block_exact_s3_schaefer200_score", "Exact-S3 Schaefer-200 rest score"),
        ("nnls_five_scales_plus_full86_plus_exact_s3_rest", "Seven-input NNLS stack"),
    ]:
        obj = full["stack7"] if key == "nnls_five_scales_plus_full86_plus_exact_s3_rest" else full["base_scores"][key]
        brow.append([e(lab), fmt_r(obj["summary"])])
    out.append(table(["Model (full n=979)", "Median r [95% CI across 20 seeds]"], brow))
    wrow = []
    for inp in w["inputs"]:
        d = w["by_input"][inp]
        wrow.append([
            e(inp), f"{d['median']:.4f}", f"{d['mean']:.4f}",
            f"{d['q25']:.4f}–{d['q75']:.4f}", f"{d['fraction_nonzero']*100:.1f}%",
        ])
    wrow.append(["intercept", f"{w['intercept']['median']:.3f}", f"{w['intercept']['mean']:.3f}", "—", "—"])
    out.append(table(["Stack input", "Median weight", "Mean", "Q25–Q75", "Nonzero across folds"], wrow))
    out.append("</div>")

    out.append('<div class="box"><h3>Record decision</h3>')
    out.append(
        f"<p><strong>Record set: {'YES' if rd['changed'] else 'NO'}</strong>. Rule: {e(rd['rule'])} "
        f"Record line before {rd['record_before']:.4f}; after {rd['record_after']:.4f}. "
        f"Both paired intervals above zero: {rd['interval_positive_full_vs_published960'] and rd['interval_positive_full_vs_resampled960']}.</p>"
    )
    out.append(f"<p><strong>Needs from the owner:</strong> {e(v['needs_from_owner'])}</p>")
    out.append("</div>")
    out.append("<h4>Caveats</h4><ul class=\"plain\">")
    for c in data["caveats"]:
        out.append(f"<li>{e(c)}</li>")
    out.append("</ul>")
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp23_largen_results.json</code> '
        '(also <code>experiments/results/exp23_largen_results.json</code>). Aggregate metrics, intervals, weights and '
        'protocol metadata only; no subject rows, subject IDs, raw images or credentials.</p>'
    )
    out.append(END)
    return "\n".join(out)


def update_hero(page: str, data: dict) -> str:
    rd = data["record_decision"]
    v = data["verdict"]
    full = data["configs"]["full979"]["stack7"]["summary"]["r"]
    res = data["paired_tests"]["full979_minus_resampled960"]
    sentence = (
        f"Experiment 23 enlarged the HCP Young Adult stack from 960 to 979 subjects with IQ, cleaned rest and usable WM + "
        f"relational tasks (19 added subjects; 20 missing non-WM/relational task cells handled inside training folds only). "
        f"The full n=979 seven-input stack gave median r = {full['median']:.4f} [95% CI {full['ci95_low']:.4f}, "
        f"{full['ci95_high']:.4f}], paired against the 960-subject 0.6802 result and against a resampled 960-of-979 subset; "
        f"neither comparison has a paired interval above zero, and the curve does not rise with n (n=480 is 0.6900; n=700–979 are flat near 0.680). "
        + ("Both paired intervals are above zero, so the record line moves to " + f"{rd['record_after']:.4f}." if rd["changed"]
           else "The HCP record stays 0.6802.")
    )
    page = re.sub(re.escape(MISSION_START) + r".*?" + re.escape(MISSION_END) + r"\s*", "", page, flags=re.S)
    if "<!-- EXP22EX_MISSION_END -->" in page:
        insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
        page = page.replace("<!-- EXP22EX_MISSION_END -->", "<!-- EXP22EX_MISSION_END -->" + insert, 1)
    else:
        m = re.search(r'(<div class="mission">\s*<p>.*?)(</p>)', page, flags=re.S)
        if m:
            insert = f" {MISSION_START}{html.escape(sentence, quote=False)}{MISSION_END}"
            page = page[: m.end(1)] + insert + page[m.end(1):]
    page = re.sub(re.escape(STAT_START) + r".*?" + re.escape(STAT_END) + r"\n?", "", page, flags=re.S)
    card = (
        f"{STAT_START}\n"
        f'        <div class="stat"><div class="num">{full["median"]:.4f}</div>'
        f'<div class="lab">Exp 23 larger-n HCP YA · n=979 (960 + 19; 20 missing task cells handled in training folds only) · '
        f'seven-input stack median r (95% CI {full["ci95_low"]:.4f}–{full["ci95_high"]:.4f}) · '
        f'vs resampled 960-of-979 Δr (full minus resampled) {res["median_delta_r_first_minus_second"]:+.4f} '
        f'[{res["delta_r_ci95"][0]:+.4f}, {res["delta_r_ci95"][1]:+.4f}] · '
        f'{"record updated" if rd["changed"] else "not a record change; HCP record stays 0.6802"}</div></div>\n'
        f"        {STAT_END}\n"
    )
    if "<!-- EXP22EX_STAT_END -->" in page:
        page = page.replace("<!-- EXP22EX_STAT_END -->", "<!-- EXP22EX_STAT_END -->\n" + card, 1)
    elif "<!-- EXP20RA_STAT_END -->" in page:
        page = page.replace("<!-- EXP20RA_STAT_END -->", "<!-- EXP20RA_STAT_END -->\n" + card, 1)
    # Only if the record actually changed update the record card itself.
    if rd["changed"]:
        new_card = (
            "<!-- EXP20RA_STAT_START -->\n"
            f'        <div class="stat"><div class="num">{rd["record_after"]:.4f}</div>'
            f'<div class="lab">Record line · Exp 23 larger-n HCP Young Adult stack · n=979 · median r '
            f'(95% CI {full["ci95_low"]:.4f}–{full["ci95_high"]:.4f}) · paired intervals vs 960 0.6802 and resampled 960-of-979 '
            f'both above zero</div></div>\n'
            "        <!-- EXP20RA_STAT_END -->"
        )
        page = re.sub(
            re.escape("<!-- EXP20RA_STAT_START -->") + r".*?" + re.escape("<!-- EXP20RA_STAT_END -->"),
            new_card, page, count=1, flags=re.S,
        )
    return page


def main():
    data = json.loads((RES / "exp23_largen_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    anchor = "<!-- EXP22EX_LOG_START -->"
    if anchor in page:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    elif "</main>" in page:
        page = page.replace("</main>", section + "\n</main>", 1)
    else:
        raise RuntimeError("cannot find site insertion anchor")
    page = update_hero(page, data)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section))


if __name__ == "__main__":
    main()
