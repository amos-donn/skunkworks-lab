"""Append/update the Experiment 12 section in notebook/LAB_NOTEBOOK.md (idempotent)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
NB = ROOT / "notebook" / "LAB_NOTEBOOK.md"
START = "<!-- EXP12BS_NOTE_START -->"
END = "<!-- EXP12BS_NOTE_END -->"


def md_row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def md_header(cells):
    return md_row(cells) + "\n" + "| " + " | ".join(["---"] * len(cells)) + " |"


def sig_text(title: str, paired: dict, labels: dict) -> str:
    pos, neg = [], []
    for k, p in paired.items():
        if not p:
            continue
        lo, hi = p["delta_r_ci95"]
        if lo > 0:
            pos.append(f"{labels.get(k, k)} ({p['median_delta_r_b_minus_a']:+.4f} [{lo:+.4f}, {hi:+.4f}])")
        elif hi < 0:
            neg.append(f"{labels.get(k, k)} ({p['median_delta_r_b_minus_a']:+.4f} [{lo:+.4f}, {hi:+.4f}])")
    if not pos and not neg:
        return f"**{title}:** no paired 95% split-design interval excludes zero."
    parts = []
    if pos:
        parts.append("positive intervals excluding zero: " + "; ".join(pos))
    if neg:
        parts.append("negative intervals excluding zero: " + "; ".join(neg))
    return f"**{title}:** " + ". ".join(parts) + ". Intervals not listed include zero."


def build_section(data: dict) -> str:
    q1 = data["q1_blocks"]
    q2 = data["q2_forms"]
    l1 = q1["labels"]
    l2 = q2["labels"]
    bmeta = q1["meta"]
    fmeta = q2["meta"]
    lines = [START, ""]
    lines.append("## Experiment 12 - Block-weighted stacking and task activation forms at Schaefer-1000")
    lines.append("")
    lines.append("**Date:** 2027-01-01. **Status:** complete. **Target:** CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted). "
                 f"**Cohorts:** Q1 n={bmeta['n']} all-7-task subjects with a matched diffusion connectome and rest FC; Q2 n={fmeta['n']} all-7-task subjects at Schaefer-1000. "
                 "**Headline CV:** 20 family-batch-grouped 10-fold split designs (seeds 20261231+1000·rep); inner tuning is 4-fold subject-unique CV inside each outer-training fold.")
    lines.append("")
    lines.append("**Question 1.** Does diffusion or structural data add anything when it is not diluted? "
                 "Experiment 11 plain concatenation on n=954 gave task baseline 0.6434, task+diffusion 0.4835 and task+all non-task 0.4882. "
                 "Test per-block ridge scores (task, structural, diffusion, rest) with stack weights learned on inner folds only, block-specific ridge shrinkage alphas, plain concat and NNLS.")
    lines.append("")
    lines.append("**Question 1 protocol.** Task block: 7 task activation blocks at Schaefer-1000 (6,986 features; 998 populated parcels). "
                 "Structural block: thickness, area, myelin and 17 subcortical volumes (3,011 features). "
                 "Diffusion and rest blocks: native Glasser-360 connectivity (64,620 edges each; no open individual Schaefer-1000 connectome). "
                 "All 954 subjects have rest. Each block is row-z-scored within subject; inside outer-training folds features are residualised on covariates (age, sex, seven task motions) and column-standardised. "
                 "Plain concat fits one ridge with one shared alpha. Block-specific alpha shrinkage gives each block its own ridge alpha, chosen jointly on inner folds (grid 0.01–100,000). "
                 "Block-weighted linear and NNLS stacks fit per-block ridge scores (base alpha tuned inner); stack weights and intercept are fitted on inner-OOF block scores inside each outer-training fold only; NNLS weights are nonnegative. "
                 "Outer-test subjects never enter scaling, covariate fits, alpha tuning or stack weights.")
    lines.append("")
    lines.append("**Question 2.** At Schaefer-1000, is raw contrast activation the best form? "
                 "Paired check against per-task standardised features, principal-component compression of each task block, and feature/edge-level elastic-net shrinkage, on the same n=960 cohort and the same 20 family-batch-grouped split designs as the 0.6444 baseline.")
    lines.append("")
    lines.append("**Question 2 protocol.** Raw contrast means (current recipe): raw cope parcel means, per-subject per-task row z-score, outer-fold covariate residualisation, training-fold column standardisation, ridge (reproduces the .6444 baseline on these folds). "
                 "Raw no-row-z removes the subject row z-score. Per-task standardised features z-score each task-parcel column across outer-training subjects before covariate residualisation. "
                 "Per-task PCA fits SVD per task inside each outer-training fold; first K PCs per task (K=10/25/50/100/200) are scaled to unit training variance and concatenated across the 7 tasks; ridge alpha is tuned inner, and a tuned model chooses K jointly with alpha on inner folds. "
                 "Edge-level shrinkage is feature-level elastic-net shrinkage on the 7 task activation blocks: top 2,000 features by outer-training |corr|, ElasticNetCV l1_ratio 0.1/0.5/0.9, 10 alpha values 0.005–0.8×alpha_max, inner 4-fold subject-unique CV (same recipe as the Experiment 11 rest elastic net). The task features are parcel activation contrast means, not connectivity edges.")
    lines.append("")
    lines.append("### 1. Block-weighted stacking and block-specific shrinkage (n=954)")
    lines.append("")
    lines.append("Deltas are paired against the n=954 task baseline over 20 family-batch-grouped split designs; 95% ranges are 2.5–97.5 percentiles across those 20 designs. "
                 "ΔR² and ΔMAE are model minus baseline (negative ΔMAE = lower error, better).")
    lines.append("")
    hdr = ["Model", "Features", "r", "95% CI", "R²", "MAE", "Δr", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr))
    for k in q1["order"]:
        m = q1["models"][k]
        s = m["summary"]
        r = s["r"]
        if k == "task_baseline":
            pc = ["—", "—", "—", "—", "—"]
        else:
            p = q1["paired_vs_task_baseline"][k]
            pc = [f"{p['median_delta_r_b_minus_a']:+.4f}", f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
                  f"{p['n_reps_b_better_r']}/20", f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}"]
        lines.append(md_row([l1[k], f"{m['meta']['n_features']:,}", f"{r['median']:.4f}",
                             f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]", f"{s['r2']['median']:.4f}",
                             f"{s['mae']['median']:.2f}"] + pc))
    lines.append("")
    lines.append("**Q1 tuning summaries.** " + " ".join(
        f"{l1[k]}: " + (
            f"shared α median {m['alpha_summary']['median']:g}" if "alpha_summary" in m and "median" in m.get("alpha_summary", {})
            else ("block α median " + ", ".join(f"{b} {m['alpha_summary'][b]['median']:g}" for b in m["meta"]["blocks"]) if "alpha_summary" in m
                  else ("stack weights median " + ", ".join(f"{b} {m['weight_summary']['weights'][b]['median']:+.4f}" for b in m["meta"]["blocks"]) +
                        f", intercept {m['weight_summary']['intercept']['median']:+.2f}")
            )
        ) + "."
        for k, m in q1["models"].items() if k != "task_baseline"
    ))
    lines.append("")
    lines.append("### 2. Task activation forms at Schaefer-1000 (n=960)")
    lines.append("")
    lines.append("Deltas are paired against raw contrast means (current recipe) over the same 20 family-batch-grouped split designs.")
    lines.append("")
    hdr2 = ["Model", "Features", "r", "95% CI", "R²", "MAE", "Δr", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    lines.append(md_header(hdr2))
    for k in q2["order"]:
        m = q2["models"][k]
        s = m["summary"]
        r = s["r"]
        if k == "raw_contrast_means_current":
            pc = ["—", "—", "—", "—", "—"]
        else:
            p = q2["paired_vs_baseline"][k]
            pc = [f"{p['median_delta_r_b_minus_a']:+.4f}", f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}]",
                  f"{p['n_reps_b_better_r']}/20", f"{p['median_delta_r2_b_minus_a']:+.4f}", f"{p['median_delta_mae_b_minus_a']:+.3f}"]
        nf = m["meta"].get("n_features")
        lines.append(md_row([l2[k], f"{nf:,}" if isinstance(nf, int) else "K tuned", f"{r['median']:.4f}",
                             f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]", f"{s['r2']['median']:.4f}",
                             f"{s['mae']['median']:.2f}"] + pc))
    tuned = q2["models"]["pca_per_task_tuned"]
    enet = q2["models"]["edge_level_shrinkage"]
    lines.append("")
    lines.append(f"**Q2 tuning summaries.** Tuned PCA K counts across outer folds: {json.dumps(tuned.get('selected_k_summary', {}).get('counts', {}))}; "
                 f"PCA variance explained mean by K: {json.dumps(fmeta.get('pca_variance_explained_mean', {}))}. "
                 f"Elastic-net median alpha {enet.get('alpha_summary', {}).get('median', 'n/a')}, l1_ratio counts {json.dumps(enet.get('l1_ratio_summary', {}).get('counts', {}))}, "
                 f"median non-zero features {enet.get('selected_nonzero_summary', {}).get('median', 'n/a')} of 2,000 screened.")
    lines.append("")
    lines.append("### Paired interval statements")
    lines.append("")
    lines.append("- " + sig_text("Q1 paired intervals vs task baseline", q1["paired_vs_task_baseline"], l1))
    lines.append("- " + sig_text("Q2 paired intervals vs raw baseline", q2["paired_vs_baseline"], l2))
    lines.append("")
    lines.append("### Confirmed on this protocol and not confirmed")
    lines.append("")
    lines.append(f"- **Confirmed on these folds:** task baseline n=954 family10 r = {q1['models']['task_baseline']['summary']['r']['median']:.4f}; raw baseline n=960 family10 r = {q2['models']['raw_contrast_means_current']['summary']['r']['median']:.4f}. "
                 "Paired deltas, dR2, dMAE and improved-design counts for every block-stack and activation-form model are reported in the tables above.")
    lines.append("- **Single cohort:** these are single-cohort HCP Young Adult out-of-fold estimates; no cross-cohort or best-in-literature claim.")
    lines.append("- **Not confirmed:** diffusion/rest at Schaefer-1000 (only native Glasser-360 edges exist in the open release); other parcellations/atlases; other sparse penalties, screening sizes or PCA transforms; rest motion covariate was not added (all Q1 models use the task baseline covariates age, sex and seven task motions to keep the .6434 paired comparison clean); exact leave-one-family-out and twin validation (restricted family IDs); subject-sampling or external-cohort replication; multiplicity-adjusted confirmatory tests (the block and form families are exploratory).")
    lines.append("")
    lines.append("**Aggregate JSON:** `experiments/results/exp12_block_stack_results.json` (also served at `/exp12_block_stack_results.json`). "
                 "Contains split-level metrics, paired split-design summaries and alpha/weight summaries only; no subject rows, subject IDs, raw data or credentials.")
    lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main():
    data = json.loads((RES / "exp12_block_stack_results.json").read_text())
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
