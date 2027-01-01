"""Append the Experiment 23 larger-n HCP Young Adult section to the lab notebook."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP23LG_NOTE_START -->"
END = "<!-- EXP23LG_NOTE_END -->"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def fmt_r(summary):
    r = summary["r"]
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def fmt_paired(p):
    if not p:
        return "—"
    return (
        f"{p['median_delta_r_first_minus_second']:+.4f} "
        f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}] "
        f"({p['n_reps_first_better_r']}/20 first named config better; excludes zero: {p['interval_excludes_zero']})"
    )


def build_section(data: dict) -> str:
    cd = data["cohort_definition"]
    pr = data["protocol"]
    cfgs = data["configs"]
    full = cfgs["full979"]
    res = cfgs["resampled960"]
    curve = data["learning_curve"]
    pt = data["paired_tests"]
    rd = data["record_decision"]
    v = data["verdict"]
    tc = cd["task_coverage"]
    w = full["stack_weights"]

    L = [START]
    L.append("## Experiment 23 - Larger-n HCP Young Adult stack (n=979)")
    L.append("")
    L.append(
        "**Date:** 2027-01-01. **Status:** complete. **Cohort:** HCP Young Adult open access, n = 979 "
        "(960 original all-7-task-complete + 19 with WM and relational usable but 1-2 other tasks missing). "
        "**Stack:** five Schaefer task scales + 86-contrast score + exact-S3 Schaefer-200 rest. "
        f"**Record line:** {'updated to ' + str(rd['record_after']) if rd['changed'] else 'unchanged at 0.6802'}. "
        "**Aggregate-only JSON:** `experiments/results/exp23_largen_results.json`."
    )
    L.append("")
    L.append("### Plain answer")
    L.append("")
    L.append(f"- {v['plain_answer']}")
    L.append(f"- **Needs from the owner:** {v['needs_from_owner']}")
    L.append("")
    L.append("### 1. Full cohort definition and task coverage")
    L.append("")
    L.append(
        "- **Rule:** HCP Young Adults with quantified IQ (`CogTotalComp_AgeAdj`, y_total in the exp8 cohort JSON), "
        "a cleaned resting set (four MSMAll ICA-FIX hp2000_clean runs, exact-S3 extraction) and usable task maps for "
        "at least working memory (`wm`, cope11 2BK-0BK) and relational (`relational`, cope4 REL-MATCH). No "
        "outcome-based filtering."
    )
    L.append(
        f"- **Exact n = {cd['n']}:** base pool 996 subjects with IQ + cleaned rest + usable WM; 17 of those lack a "
        f"usable relational task, leaving {cd['n']}. Original 960 all-7-task-complete subjects are all inside this set; "
        f"{cd['n_added_19']} subjects are added. Of 1,187 behavioral-target HCP subjects, 191 lack the cleaned "
        "rest/WM/motion base in the exp8 cohort."
    )
    L.append("")
    L.append(
        "**Task coverage counts among the 979:** "
        + "; ".join(f"{t} {tc['counts_by_task'][t]}/979" for t in ["wm", "relational", "social", "motor", "language", "emotion", "gambling"])
        + "."
    )
    L.append("")
    prows = []
    for p in tc["patterns"]:
        prows.append([
            p["pattern_wm_rel_social_motor_language_emotion_gambling"],
            p["n"],
            ", ".join(p["missing_tasks"]) if p["missing_tasks"] else "none",
        ])
    L.append(md_table(["WM,Rel,Soc,Mot,Lan,Emo,Gam pattern", "n", "Missing tasks"], prows))
    L.append("")
    L.append(
        f"- **Missing cells:** {cd['missing_cells']['subject_task_cells_missing']} missing subject-task cells out of "
        f"6,853 (979 x 7; 18 subjects miss one non-WM/relational task, one misses motor and gambling). Scale-1000 missing feature cells "
        f"{cd['missing_cells']['scale_1000_feature_cells_missing']}; 86-contrast missing scalar cells "
        f"{cd['missing_cells']['contrast_86_scalar_cells_missing']} (240 contrast rows x 998 parcels); rest edges missing 0. "
        f"Missing feature cells are filled by per-feature medians of observed outer-training rows only; outer-test "
        f"features and outer-fold targets never enter imputation. Missing task motion covariates are median-imputed "
        f"from outer-training values by the existing prepare_outer() recipe."
    )
    L.append(
        f"- **Extraction:** 19 extra subjects; exact-S3 rest from four runs per subject (streamed; no raw images written); "
        f"86-contrast maps for the tasks each subject has (Schaefer-1000, 998 populated parcels). Validation: 960 rest "
        f"row-z vs exp20 max abs {cd['validations']['rest_960_rowz_vs_exp20_max_abs']}; extra scale-1000 selected-7 "
        f"vs 86-contrast max abs {cd['validations']['extra_scale1000_selected7_vs_86_rowz_max_abs']}."
    )
    L.append("")
    L.append("### 2. Features, missingness and nested protocol")
    L.append("")
    L.append(
        "- **Base scores:** five Schaefer task scales (100, 200, 400, 600, 1000 parcels; seven selected task contrasts "
        "concatenated, per-subject row-z within each observed task block, training-fold covariate residualisation and "
        "standardisation, ridge with inner 4-fold subject-unique alpha tuning on the 0.01-100000 grid); the "
        "86-contrast Schaefer-1000 ridge score; and the exact-S3 Schaefer-200 resting FC score (19,900 edges, four "
        "cleaned runs)."
    )
    L.append(
        "- **Stack:** NNLS with free intercept learned on inner-OOF base scores inside each outer-training fold only; "
        "inputs are the five scale scores + exact-S3 rest + 86-contrast score, applied to outer-test base scores. "
        "Same 20 fresh family-batch-grouped split seeds as exp17/exp20 (20270103 + 1000*r, 10 folds each), same "
        "inner 4-fold alpha tuning, same covariates (age, sex, seven task motions)."
    )
    L.append(
        "- **Training-fold-only missingness:** all missing task feature cells (scale and 86-contrast) use a per-feature "
        "median computed from observed rows in that outer-training fold; the same training medians fill outer-test "
        "missing cells before residualisation and standardisation. No outer-fold target and no outer-test feature "
        "statistic is used."
    )
    L.append(
        f"- **Learning curve subsets:** n=480 and n=700 are nested prefixes (sorted subject IDs) of the original 960 "
        "all-7-task-complete subset; n=960 is the published exp20 0.6802 result on that exact subset; full n=979 is "
        "the new larger set. Each point uses the same 20 fresh seed designs, recomputed on its sample."
    )
    L.append(
        f"- **Resampled 960 control:** one pre-specified random 960-of-979 subset without replacement "
        f"(numpy default_rng seed {data['meta']['resampled_960_seed']}), rerun with the same 20 seeds and missing-cell handling."
    )
    L.append("")
    L.append("### 3. Results")
    L.append("")
    rows = []
    for item in curve:
        rows.append([
            item["config"], item["n"], item["definition"],
            f"{item['median_stack_r']:.4f}",
            f"[{item['stack_r_ci95'][0]:.4f}, {item['stack_r_ci95'][1]:.4f}]",
            f"{item['mean_stack_r']:.4f}", f"{item['stack_r2_median']:.4f}", f"{item['stack_mae_median']:.3f}",
        ])
    L.append(md_table(
        ["Config", "n", "Definition", "Stack median r", "95% CI across 20 seeds", "Mean r", "R² median", "MAE median (IQ pts)"],
        rows,
    ))
    L.append("")
    L.append(
        f"**Full n=979 vs published 0.6802 (960):** paired seed Δr = {fmt_paired(pt['full979_minus_published960'])}; "
        f"bootstrap median Δr 95% CI {pt['full979_minus_published960']['median_delta_r_bootstrap_ci95']}."
    )
    L.append("")
    L.append(
        f"**Full n=979 vs resampled 960-of-979:** paired seed Δr = {fmt_paired(pt['full979_minus_resampled960'])}; "
        f"bootstrap median Δr 95% CI {pt['full979_minus_resampled960']['median_delta_r_bootstrap_ci95']}."
    )
    L.append("")
    L.append("**Paired fresh-seed comparisons (all on the 20 shared seeds):**")
    L.append("")
    pairs = [
        ("full979_minus_published960", "Full 979 minus published 960 (0.6802)"),
        ("full979_minus_resampled960", "Full 979 minus resampled 960-of-979"),
        ("resampled960_minus_published960", "Resampled 960 minus published 960"),
        ("full979_minus_n700", "Full 979 minus n=700 prefix"),
        ("full979_minus_n480", "Full 979 minus n=480 prefix"),
        ("n960_published_minus_n700", "Published 960 minus n=700 prefix"),
        ("n700_minus_n480", "n=700 prefix minus n=480 prefix"),
    ]
    pros = []
    for k, lab in pairs:
        p = pt[k]
        if p:
            pros.append([lab, f"{p['median_delta_r_first_minus_second']:+.4f}",
                         f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
                         p["n_reps_first_better_r"], p["interval_excludes_zero"]])
    L.append("Δr = first named config minus second named config.")
    L.append("")
    L.append(md_table(["Comparison", "Median Δr", "Paired 95% interval", "Seeds first better/20", "Excludes zero"], pros))
    L.append("")
    L.append("### 4. Full n=979 base scores and stack weights")
    L.append("")
    brows = []
    labels = [
        ("scale100_task_score", "Schaefer-100 task score"),
        ("scale200_task_score", "Schaefer-200 task score"),
        ("scale400_task_score", "Schaefer-400 task score"),
        ("scale600_task_score", "Schaefer-600 task score"),
        ("scale1000_task_score", "Schaefer-1000 task score"),
        ("full86_contrast_score", "86-contrast Schaefer-1000 score"),
        ("rest_block_exact_s3_schaefer200_score", "Exact-S3 Schaefer-200 rest score"),
        ("nnls_five_scales_plus_full86_plus_exact_s3_rest", "Seven-input NNLS stack"),
    ]
    for key, lab in labels:
        obj = full["stack7"] if key == "nnls_five_scales_plus_full86_plus_exact_s3_rest" else full["base_scores"][key]
        brows.append([lab, fmt_r(obj["summary"])])
    L.append(md_table(["Model (full n=979)", "Median r [95% CI across 20 seeds]"], brows))
    L.append("")
    wrows = []
    for inp in w["inputs"]:
        d = w["by_input"][inp]
        wrows.append([
            inp, f"{d['median']:.4f}", f"{d['mean']:.4f}",
            f"{d['q25']:.4f}–{d['q75']:.4f}", f"{d['fraction_nonzero']*100:.1f}%",
        ])
    wrows.append(["intercept", f"{w['intercept']['median']:.3f}", f"{w['intercept']['mean']:.3f}", "—", "—"])
    L.append(md_table(["Stack input", "Median weight", "Mean", "Q25–Q75", "Nonzero across folds"], wrows))
    L.append("")
    L.append("### 5. Record decision")
    L.append("")
    L.append(f"- **Record set:** {'YES' if rd['changed'] else 'NO'}. Rule: {rd['rule']}")
    L.append(f"- **Record line:** before {rd['record_before']:.4f}; after {rd['record_after']:.4f}.")
    L.append(f"- **What was found:** {v['plain_answer']}")
    L.append(f"- **Needs from the owner:** {v['needs_from_owner']}")
    L.append("")
    L.append("### 6. Caveats")
    L.append("")
    for c in data["caveats"]:
        L.append(f"- {c}")
    L.append("")
    L.append(
        "**Aggregate JSON:** `experiments/results/exp23_largen_results.json` (also served at "
        "`/exp23_largen_results.json`). Aggregate metrics, intervals, weights and protocol metadata only; no subject "
        "rows, subject IDs, raw images or credentials."
    )
    L.append("")
    L.append(END)
    return "\n".join(L)


def main():
    data = json.loads((RES / "exp23_largen_results.json").read_text())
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
