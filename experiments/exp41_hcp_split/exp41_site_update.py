"""Insert the Experiment 41 section into the lab site and copy its aggregate JSON."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP41HCP_LOG_START -->"
END = "<!-- EXP41HCP_LOG_END -->"
ANCHOR = "<!-- EXP40UNSEEN_LOG_START -->"


def e(x) -> str:
    return html.escape(str(x), quote=True)


def fmt(x: float) -> str:
    return f"{x:.4f}"


def build_section(data: dict) -> str:
    dec = data["decision"]
    pre = data["pre_registration"]
    ext = data["extraction"]
    cohorts = data["cohorts"]["HCP_YA_960"]
    c200, c1000 = cohorts["200"], cohorts["1000"]
    sh200, sh1000 = c200["split_half"], c1000["split_half"]
    b = ext["bytes"]
    q = ext["qc"]
    out = [START]
    out.append("<h3>Experiment 41 — HCP 960-subject split-half reliability repair (LR vs RL run maps)</h3>")
    out.append(
        '<p class="note">2027-01-02 · Label: <strong>dead end</strong> · The 0.6802 line stays retired as a record attempt, not a record · '
        'HCP Young Adult, n = 960, in-cohort only · Record line unchanged at 0.6802 · Bar 0.68 · '
        "Pre-registered before extraction (<code>experiments/exp41_hcp_split/KILL_RULE.md</code>, commit "
        f"<code>{e(pre['commit'])}</code>; addendum <code>{e(pre['addendum_commit'])}</code>) · Aggregate-only JSON</p>"
    )
    out.append(
        "<p><strong>Question.</strong> Exp37 retired the 0.6802 line after its HCP true split-half failed on 50 subjects "
        "from the HCP unrelated release. Can the reliability control be repaired with LR and RL run-level contrast maps "
        "for all 960 task-complete HCP Young Adult subjects at Schaefer-200 and Schaefer-1000?</p>"
    )
    out.append(
        "<p><strong>Result: gate FAIL — dead end.</strong> The task-decoding positive control and the motion/nuisance "
        "control pass at both atlases, but the true split-half fails at both atlases: pooled r = "
        f"<strong>{fmt(sh200['pooled_mean_r'])}</strong> [{fmt(sh200['pooled_ci95'][0])}, {fmt(sh200['pooled_ci95'][1])}] at Schaefer-200 "
        f"and <strong>{fmt(sh1000['pooled_mean_r'])}</strong> [{fmt(sh1000['pooled_ci95'][0])}, {fmt(sh1000['pooled_ci95'][1])}] at Schaefer-1000 "
        "(bar ≥ 0.50), and the minimum per-task r is "
        f"<strong>{fmt(sh200['min_task_mean_r'])}</strong> at 200 and <strong>{fmt(sh1000['min_task_mean_r'])}</strong> at 1000 "
        f"(<em>{e(sh200['min_task_name'])}</em>; bar ≥ 0.50 for every task). The 0.6802 line stays retired; no seven-input stack rerun was allowed.</p>"
    )
    out.append(
        "<p><strong>Data and recovery.</strong> The bucket has no literal LR/RL cope files under the run directories. Each combined "
        "level-2 FEAT cope directory stores <code>pe1</code> (one volume, weighted fixed-effects mean; <code>mixed_yn=3</code> is FSL "
        "fixed effects with lower-level variance weights) and <code>res4d</code> (two volumes, per-run residuals). "
        "The run maps are <code>run_i = pe1 + res4d[:, i]</code>, in each subject-task's <code>design.fsf</code> input order "
        "(all 6,720 were RL then LR). CIFTI stores these two volumes interleaved; the cortical range was read in one 475,296-byte "
        f"range GET and reshaped to (59,412, 2). Total streamed: <strong>{b['total_bytes_decimal']:,} bytes</strong> "
        f"({b['total_gib']:.4f} GiB, under the 6 GB cap); raw bytes were never saved and raw files were deleted after parcel means were saved. "
        f"QC: <code>P @ pe1</code> matches the cached exp32 combined features exactly (max abs difference {q['pe200_vs_exp32_cached_max_abs']} at 200, "
        f"{q['pe1000_vs_exp32_cached_max_abs']} at 1000); residual signs are opposite at "
        f"{100.0 * q['residual_opposite_sign_mean_frac']:.1f}% of cortical vertices for every subject-task; motion matches exp32 exactly. "
        "The exp37-style full task feature is the unweighted run mean 0.5*(LR+RL); it correlates 0.9853 (200) and 0.9830 (1000) with the weighted pe1.</p>"
    )

    out.append("<h4>Gate results at both atlases (n = 960, 7 tasks)</h4>")
    rows = []
    for scale, c, sh in (("200", c200, sh200), ("1000", c1000, sh1000)):
        pc = c["positive_control"]
        mp = c["motion_control"]["predictability"]
        adj = c["motion_control"]["motion_adjusted_classifier"]
        rows.append([
            f"Schaefer-{scale}",
            f"{fmt(sh['pooled_mean_r'])} [{fmt(sh['pooled_ci95'][0])}, {fmt(sh['pooled_ci95'][1])}]",
            f"{fmt(sh['min_task_mean_r'])} [{fmt(sh['min_task_ci95'][0])}, {fmt(sh['min_task_ci95'][1])}] ({sh['min_task_name']})",
            f"{fmt(pc['accuracy'])} / {fmt(pc['balanced_accuracy'])}",
            f"{fmt(mp['mean_abs_r'])} (signed {fmt(mp['signed_mean_r'])})",
            f"{fmt(adj['accuracy'])} / {fmt(adj['balanced_accuracy'])}",
            "split-half FAIL; decoding PASS; motion PASS",
        ])
    out.append(
        "<table><thead><tr><th>Atlas</th><th>Split-half pooled r [95% CI]</th><th>Min task r [95% CI]</th>"
        "<th>Task decoding acc / balanced</th><th>Motion mean |r|</th><th>Motion-adjusted acc / balanced</th><th>Gate</th></tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{e(v)}</td>" for v in r) + "</tr>" for r in rows)
        + "</tbody></table>"
    )
    out.append(
        f"<p class='note'>Chance decoding = 1/7 = {fmt(c200['positive_control']['chance_accuracy'])}. "
        "Bars fixed before extraction: pooled split-half r ≥ 0.50 with 95% CI lower > 0.30; every one of 7 task mean r ≥ 0.50; "
        "decoding accuracy ≥ 0.50 and balanced ≥ 0.40; motion mean |r| < 0.50 and motion-adjusted accuracy ≥ 0.50 and balanced ≥ 0.40. "
        "Bootstrap: 1,000 subject resamples within task, seed 20270126. Outer folds: 5-fold × 5-repeat subject-unique grouped, seed 20270125.</p>"
    )

    out.append("<h4>Per-task split-half reliability (LR vs RL, Pearson r across parcels)</h4>")
    task_rows = []
    for task in sh200["per_task"]:
        a = sh200["per_task"][task]
        b2 = sh1000["per_task"][task]
        task_rows.append([
            task,
            f"{fmt(a['mean_r'])} [{fmt(a['ci95'][0])}, {fmt(a['ci95'][1])}]",
            f"{fmt(b2['mean_r'])} [{fmt(b2['ci95'][0])}, {fmt(b2['ci95'][1])}]",
            "pass" if (a["mean_r"] >= 0.50 and b2["mean_r"] >= 0.50) else "FAIL",
        ])
    out.append(
        "<table><thead><tr><th>Task</th><th>Schaefer-200 r [95% CI]</th><th>Schaefer-1000 r [95% CI]</th><th>≥ 0.50 both atlases</th></tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{e(v)}</td>" for v in r) + "</tr>" for r in task_rows)
        + "</tbody></table>"
    )
    out.append(
        "<p><strong>Comparison with exp37.</strong> Exp37's 50-subject HCP unrelated-release check gave pooled r = 0.4647 at 200 and 0.3880 at 1000 "
        "with minimum task r = −0.0042 and 0.0082 (gambling), decoding 0.897/0.911 and motion mean |r| 0.372/0.304. "
        "Exp41 on the full 960-subject HCP Young Adult cohort gives the same pattern: pooled 0.4978/0.4269, minimum task 0.0218/0.0212 (gambling), "
        "decoding 0.9189/0.9464 and motion mean |r| 0.2898/0.3030. The failure is a property of single-run HCP task contrast maps, not the 50-subject sample.</p>"
    )
    out.append(
        "<p><strong>Decision.</strong> The pre-registered gate fails at both atlases, so the 0.6802 line stays retired as a record attempt; "
        "it is not reinstated as a replication and no seven-input stack rerun is run. Record 0.6802 (HCP Young Adult, n = 960, within-cohort seven-input stack) "
        "and bar 0.68 are unchanged; exp41 never assigns a record. No IQ target was predicted. Label: <strong>dead end</strong>.</p>"
    )
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp41_hcp_split_results.json</code> (also <code>experiments/results/exp41_hcp_split_results.json</code>). '
        "Full report: <code>docs/exp41-report.md</code>. Kill rule: <code>experiments/exp41_hcp_split/KILL_RULE.md</code>; "
        "pre-extraction amendment: <code>experiments/exp41_hcp_split/KILL_RULE_ADDENDUM.md</code>.</p>"
    )
    out.append(END)
    return "\n".join(out) + "\n"


def main() -> None:
    data = json.loads((RES / "exp41_hcp_split_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    if ANCHOR in page:
        page = page.replace(ANCHOR, section + ANCHOR, 1)
    elif "</main>" in page:
        page = page.replace("</main>", section + "\n</main>", 1)
    else:
        raise RuntimeError("cannot find site insertion anchor")
    SITE.write_text(page)
    (SITE.parent / "exp41_hcp_split_results.json").write_text((RES / "exp41_hcp_split_results.json").read_text())
    print("updated", SITE, "section bytes", len(section), "page bytes", SITE.stat().st_size)


if __name__ == "__main__":
    main()
