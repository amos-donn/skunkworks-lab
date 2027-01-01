"""Insert Experiment 12 tables into site/public/index.html (idempotent, no other changes)."""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
sys.path.insert(0, str(ROOT / "experiments" / "exp11_hcp"))
from exp11_report_common import html_row, html_table, paired_desc  # noqa: E402

START = "<!-- EXP12BS_LOG_START -->"
END = "<!-- EXP12BS_LOG_END -->"


def strip_block(page: str) -> str:
    return re.sub(re.escape(START) + ".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)


def e(x) -> str:
    return html.escape(str(x), quote=True)


def fmt_ci(r) -> str:
    return f"{r['median']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def paired_cells(p: dict) -> list[str]:
    ci = p["delta_r_ci95"]
    return [
        f"{p['median_delta_r_b_minus_a']:+.4f}",
        f"[{ci[0]:+.4f}, {ci[1]:+.4f}]",
        f"{p['n_reps_b_better_r']}/{p['n_paired_reps']}",
        f"{p['median_delta_r2_b_minus_a']:+.4f}",
        f"{p['median_delta_mae_b_minus_a']:+.3f}",
    ]


def sig_sentence(title: str, paired: dict, labels: dict) -> str:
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
        return f"<strong>{e(title)}:</strong> no paired 95% split-design interval excludes zero."
    parts = []
    if pos:
        parts.append("positive intervals excluding zero: " + "; ".join(pos))
    if neg:
        parts.append("negative intervals excluding zero: " + "; ".join(neg))
    return f"<strong>{e(title)}:</strong> " + ". ".join(parts) + ". Intervals not listed include zero."


def build_section(data: dict) -> str:
    q1 = data["q1_blocks"]
    q2 = data["q2_forms"]
    l1 = q1["labels"]
    l2 = q2["labels"]
    bmeta = q1["meta"]
    fmeta = q2["meta"]
    out = []
    out.append(START + "\n")
    out.append('<h3>Experiment 12 — Block-weighted stacking and task activation forms at Schaefer-1000</h3>')
    out.append(
        '<p class="note">2027-01-01 · Complete · HCP Young Adult · '
        f'Q1 n={bmeta["n"]} (task + structural + diffusion + rest blocks) · Q2 n={fmeta["n"]} (all 7 tasks, Schaefer-1000) · '
        'Target CogTotalComp_AgeAdj · 20 family-batch-grouped 10-fold split designs · Aggregate-only JSON</p>'
    )
    out.append(
        '<p><strong>Questions.</strong> (1) Does diffusion or structural data add anything when it is not diluted by plain concatenation? '
        'Tests per-block ridge scores with inner-learned stack weights, block-specific ridge alphas, plain concat and NNLS on n=954. '
        '(2) At Schaefer-1000, is the raw activation form best? Paired checks of raw contrast means against per-task standardised features, '
        'per-task PCA compression and feature/edge-level elastic-net shrinkage on n=960, on the same folds and splits as Experiment 11.</p>'
    )
    out.append('<div class="cols"><div class="box"><h3>Protocol</h3><ul class="plain">')
    out.append(
        f'<li><strong>Q1 cohort and blocks:</strong> n={bmeta["n"]} all-7-task subjects with diffusion; all 954 have rest FC. '
        f'Features: task {bmeta["feature_blocks"]["task"]:,} (Schaefer-1000, 998 populated parcels), structural {bmeta["feature_blocks"]["structural"]:,}, '
        f'diffusion {bmeta["feature_blocks"]["diffusion"]:,} (native Glasser-360), rest {bmeta["feature_blocks"]["rest"]:,} (native Glasser-360). '
        'Diffusion and rest use Glasser-360 because no individual Schaefer-1000 connectome exists in the open release. '
        'All models use the same rows and covariates (age, sex, seven task motions), so paired deltas isolate blocks.</li>'
    )
    out.append(
        '<li><strong>Q1 methods:</strong> each block is row-z-scored per subject, residualised on outer-training covariates and column-standardised. '
        'Plain concat uses one shared ridge alpha across all concatenated features. Block-specific alpha shrinkage gives each block its own ridge alpha, '
        'chosen jointly on the inner 4-fold subject-unique CV inside each outer-training fold. Block-weighted linear and NNLS stacks use per-block ridge scores '
        '(base alpha tuned inner); stack weights and intercept are learned only on inner out-of-fold scores inside the outer-training fold; NNLS weights are nonnegative. '
        'Outer CV is 20 family-batch-grouped 10-fold designs; α grid 0.01–100,000; inner CV 4-fold subject-unique.</li>'
    )
    out.append(
        '<li><strong>Q2 cohort and forms:</strong> n=960 all-7-task subjects at Schaefer-1000 (998 populated parcels; 7 × 998 = 6,986 task features). '
        'Raw contrast means (current recipe, .6444 baseline) uses per-subject per-task row z-scoring, outer-fold covariate residualisation, training-fold column standardisation and ridge. '
        'Compared with raw means without row z; per-task standardised features (column z-score across outer-training subjects per task before residualisation); '
        'per-task PCA compression (SVD inside each outer-training fold, K=10/25/50/100/200 PCs per task, PCs scaled to unit training variance, and K tuned inner); '
        'and edge-level elastic-net shrinkage (top 2,000 task features by outer-training |corr|; ElasticNetCV l1_ratio 0.1/0.5/0.9, 10 alphas 0.005–0.8×alpha_max, inner 4-fold CV). '
        'The task features are parcel activation contrast means, not connectivity edges; edge-level here means feature-level elastic-net shrinkage.</li>'
    )
    out.append(
        '<li><strong>No leakage:</strong> outer-test subjects never enter scaling, covariate fits, PCA, feature screening, alpha/K/weight tuning. '
        'Results are aggregate only; no subject rows, subject IDs, raw data or credentials are committed.</li>'
    )
    out.append('</ul></div><div class="box"><h3>What the paired tests say</h3><ul class="plain">')
    out.append(
        f'<li><strong>Q1 baseline:</strong> task baseline n=954 family10 r = {q1["models"]["task_baseline"]["summary"]["r"]["median"]:.4f} '
        f'(Experiment 11 reference 0.6434; recomputed on these same folds).</li>'
    )
    out.append(
        f'<li><strong>Q2 baseline:</strong> raw contrast means current recipe n=960 family10 r = {q2["models"]["raw_contrast_means_current"]["summary"]["r"]["median"]:.4f} '
        f'(Experiment 11 reference 0.6444; recomputed on these same folds).</li>'
    )
    out.append('<li>' + sig_sentence("Q1 paired intervals vs task baseline", q1["paired_vs_task_baseline"], l1) + '</li>')
    out.append('<li>' + sig_sentence("Q2 paired intervals vs raw baseline", q2["paired_vs_baseline"], l2) + '</li>')
    out.append('<li><strong>Single cohort:</strong> these are single-cohort HCP Young Adult out-of-fold estimates; no cross-cohort or best-in-literature claim.</li>')
    out.append('</ul></div></div>')

    # Q1 table.
    out.append('<h3>1. Block-weighted stacking and block-specific shrinkage (n=954)</h3>')
    out.append(
        '<p class="note">All deltas are paired against the n=954 task baseline over 20 family-batch-grouped split designs. '
        'ΔR² and ΔMAE are model minus baseline; negative ΔMAE means lower error (better). 95% ranges are 2.5–97.5 percentiles across the 20 split designs. '
        'Features is the sum of raw block features; stack models use 3 or 4 base block scores.</p>'
    )
    hdr = ["Model", "Features", "r [95% CI]", "R²", "MAE", "Δr", "Δr 95% range", "Improved", "ΔR²", "ΔMAE"]
    rows = []
    for k in q1["order"]:
        m = q1["models"][k]
        s = m["summary"]
        if k == "task_baseline":
            pc = ["—", "—", "—", "—", "—"]
        else:
            pc = paired_cells(q1["paired_vs_task_baseline"][k])
        cells = [
            f"{m['meta']['n_features']:,}",
            fmt_ci(s["r"]),
            f"{s['r2']['median']:.4f}",
            f"{s['mae']['median']:.2f}",
        ] + pc
        first = f"<strong>{e(l1[k])}</strong>"
        rows.append(html_row(cells, first))
    out.append(html_table(hdr, rows, numeric_from=1))

    # Q1 tuning details.
    out.append('<h4>Q1 alphas and learned stack weights (median over outer folds)</h4>')
    hdr2 = ["Model", "Block alphas (median)", "Stack weights (median per block; intercept)"]
    rows2 = []
    for k in q1["order"]:
        m = q1["models"][k]
        if "alpha_summary" in m and isinstance(m["alpha_summary"], dict) and "median" in m["alpha_summary"]:
            alphas = f"shared α = {m['alpha_summary']['median']:g}"
        elif "alpha_summary" in m:
            alphas = "; ".join(f"{b} {m['alpha_summary'][b]['median']:g}" for b in m["meta"]["blocks"])
        else:
            alphas = "base α per block: " + "; ".join(
                f"{b} {m['weight_summary']['base_alpha'][b]['median']:g}" for b in m["meta"]["blocks"]
            )
        if "weight_summary" in m:
            ws = m["weight_summary"]
            wtxt = "; ".join(
                f"{b} {ws['weights'][b]['median']:+.4f}" for b in ws["blocks"]
            ) + f"; intercept {ws['intercept']['median']:+.2f}"
        else:
            wtxt = "—"
        rows2.append(html_row([alphas, wtxt], f"<strong>{e(l1[k])}</strong>"))
    out.append(html_table(hdr2, rows2, numeric_from=99))

    # Q2 table.
    out.append('<h3>2. Task activation forms at Schaefer-1000 (n=960)</h3>')
    out.append(
        '<p class="note">Paired against raw contrast means current recipe over the same 20 family-batch-grouped split designs. '
        'Per-task PCA fits SVD on outer-training residualised/column-standardised data only; K is either fixed or tuned jointly with alpha on inner folds. '
        'Edge-level elastic-net shrinkage screens the top 2,000 task features on outer-training rows only and tunes l1_ratio/alpha on inner folds.</p>'
    )
    rows3 = []
    for k in q2["order"]:
        m = q2["models"][k]
        s = m["summary"]
        if k == "raw_contrast_means_current":
            pc = ["—", "—", "—", "—", "—"]
        else:
            pc = paired_cells(q2["paired_vs_baseline"][k])
        nf = m["meta"].get("n_features")
        nf_txt = f"{nf:,}" if isinstance(nf, int) else "K tuned"
        cells = [
            nf_txt,
            fmt_ci(s["r"]),
            f"{s['r2']['median']:.4f}",
            f"{s['mae']['median']:.2f}",
        ] + pc
        first = f"<strong>{e(l2[k])}</strong>"
        rows3.append(html_row(cells, first))
    out.append(html_table(hdr, rows3, numeric_from=1))
    tuned = q2["models"]["pca_per_task_tuned"]
    out.append(
        f'<p class="note">Tuned PCA selected K counts across outer folds: {e(json.dumps(tuned.get("selected_k_summary", {}).get("counts", {})))}. '
        f'Alpha median: {tuned.get("alpha_summary", {}).get("median", "n/a")}. '
        f'Elastic-net median alpha: {q2["models"]["edge_level_shrinkage"].get("alpha_summary", {}).get("median", "n/a")}; '
        f'median non-zero features: {q2["models"]["edge_level_shrinkage"].get("selected_nonzero_summary", {}).get("median", "n/a")}; '
        f'l1_ratio counts: {e(json.dumps(q2["models"]["edge_level_shrinkage"].get("l1_ratio_summary", {}).get("counts", {})))}.</p>'
    )
    # Caveats.
    out.append('<div class="box"><h3>Limits and what remains unconfirmed</h3><ul class="plain">')
    out.append(
        '<li><strong>Diffusion and rest atlas mismatch:</strong> both connectivity blocks are native Glasser-360 while task and structural blocks are Schaefer-1000; '
        'no individual Schaefer-1000 diffusion/rest connectome exists in the open release.</li>'
    )
    out.append(
        '<li><strong>One cohort / exploratory:</strong> all intervals are split-design intervals over 20 splits of the same HCP Young Adult subjects, not subject-sampling or external-validation intervals. '
        'The block and form comparisons are exploratory and not multiplicity-adjusted; exact leave-one-family-out is unavailable (restricted family IDs).</li>'
    )
    out.append(
        '<li><strong>Shrinkage interpretation:</strong> the edge-level model is feature-level elastic-net shrinkage on parcel activation features, not connectivity edges; '
        'other sparse recipes, screening sizes, PCA transforms or atlases remain untested.</li>'
    )
    out.append(
        '<li><strong>Rest covariates:</strong> all Q1 models use the task baseline covariates (age, sex, seven task motions) to keep the .6434 paired comparison clean; '
        'rest motion is not added, so the rest block result is conservative for a rest add-on.</li>'
    )
    out.append('</ul></div>\n')
    out.append(END + "\n")
    return "".join(out)


def main():
    data = json.loads((RES / "exp12_block_stack_results.json").read_text())
    page = SITE.read_text()
    page = strip_block(page)
    section = build_section(data)
    anchors = ["<!-- EXP11T_LOG_START -->", "<!-- EXP11_LOG_START -->", "<!-- EXP10_LOG_START -->"]
    anchor = next((a for a in anchors if a in page), None)
    if anchor is None:
        if "</main>" in page:
            page = page.replace("</main>", section + "\n</main>", 1)
        else:
            page = page.rstrip() + "\n" + section
    else:
        page = page.replace(anchor, section + "\n" + anchor, 1)
    SITE.write_text(page)
    print("updated", SITE, "section bytes", len(section))


if __name__ == "__main__":
    main()
