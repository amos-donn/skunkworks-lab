"""Add Experiment 9 (family-grouped folds, rest gap, SOCIAL task, Schaefer-200)
to the flat lab site. Idempotent and driven by exp9_results.json.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
PUB = ROOT / "site" / "public"
INDEX = PUB / "index.html"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp9_report_common as rc  # noqa: E402

LOG_START = "<!-- EXP9_LOG_START -->"
LOG_END = "<!-- EXP9_LOG_END -->"
FIND_START = "<!-- EXP9_FINDINGS_START -->"
FIND_END = "<!-- EXP9_FINDINGS_END -->"


def fmt_ci(m: dict) -> str:
    s = m["summary"]
    r = s["r"]
    if int(s.get("n_reps", 1)) <= 1:
        return "single design"
    return f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"


def row_html(m: dict, label: str, note: str = "", include_n: bool = True, include_folds: bool = True) -> str:
    if m is None:
        return ""
    s = m["summary"]
    r = s["r"]
    n_txt = f"<td class=\"num\">{m['n']}</td>" if include_n else ""
    folds_txt = f"<td>{m.get('outer_cv_description', '')}</td>" if include_folds else ""
    splits = s.get("n_splits_r_ge_050")
    nr = s.get("n_reps")
    split_txt = f"{splits}/{nr}" if splits is not None and nr else "n/a"
    return (
        "<tr>"
        f"<td><strong>{label}</strong>" + (f"<div class=\"note\">{note}</div>" if note else "") + "</td>"
        + n_txt
        + folds_txt
        + f"<td class=\"num\">{m.get('n_features', s.get('n_features'))}</td>"
        + f"<td class=\"num\"><strong>{r['median']:.4f}</strong></td>"
        + f"<td class=\"num\">{fmt_ci(m)}</td>"
        + f"<td class=\"num\">{s['r2']['median']:.4f}</td>"
        + f"<td class=\"num\">{s['mae']['median']:.2f}</td>"
        + f"<td class=\"num\">{s['hi_lo_formula']['median']:.2f}%</td>"
        + f"<td class=\"num\">{s['hi_lo_empirical']['median']:.2f}%</td>"
        + f"<td class=\"num\">{s['within_10']['median']:.1f}%</td>"
        + f"<td class=\"num\">{s['within_15']['median']:.1f}%</td>"
        + f"<td class=\"num\">{split_txt}</td>"
        "</tr>"
    )


def table_html(header: list[str], rows: list[str], note: str = "") -> str:
    n = len(header)
    return (
        (f"<p class=\"note\">{note}</p>\n" if note else "")
        + "      <div class=\"tablewrap\"><table>\n        <thead><tr>"
        + "".join(f"<th>{h}</th>" for h in header)
        + "</tr></thead>\n        <tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def strip_block(page: str, start: str, end: str) -> str:
    return re.sub(re.escape(start) + ".*?" + re.escape(end) + r"\n?", "", page, flags=re.S)


def main() -> None:
    d = json.loads((RES / "exp9_results.json").read_text())
    meta = d["meta"]
    models = d["models"]
    n_full = meta["n_full"]
    n_rel = meta["n_relational"]
    n_soc = meta["n_social"]
    page = INDEX.read_text()

    # Copy exp9 JSON artifacts and the exp8 reference JSON files used in tables.
    copied = []
    for p in sorted(RES.glob("exp9_*.json")):
        if p.name.endswith(".tmp"):
            continue
        shutil.copyfile(p, PUB / p.name)
        copied.append(p.name)
    exp8_refs = [
        "exp8_results.json", "exp8_task_activation_n996.json", "exp8_rest_fc_n500.json",
        "exp8_rest_fc_n750.json", "exp8_rest_fc_n996.json", "exp8_rel_activation_n979.json",
        "exp8_task_activation_rel979.json", "exp8_stack_task_rel_n979.json", "exp8_full_stack_n979.json",
    ]
    for name in exp8_refs:
        p = RES / name
        if p.exists():
            shutil.copyfile(p, PUB / name)

    task_u = models.get("task_activation_n996")
    task_f = models.get("task_activation_family10_n996")
    task_l = models.get("task_activation_lobo_n996")
    rel_u = models.get("stack_task_rel_n979")
    rel_f = models.get("stack_task_rel_family10_n979")
    rel_l = models.get("stack_task_rel_lobo_n979")
    rest_by_n = {x["n"]: models.get(x["key"]) for x in d.get("curves", {}).get("rest_fc", [])}
    task_s = models.get("task_activation_socialsubset_n987")
    soc = models.get("social_activation_n987")
    stack_soc = models.get("stack_task_social_n987")
    sch = models.get("task_schaefer200_n996")
    if task_f is None or task_u is None:
        raise SystemExit("required task family models missing; cannot update site")
    part = any(x is None for x in [task_l, rel_u, rel_f, rel_l, soc, stack_soc, sch, rest_by_n.get(300)])
    status = "partial results" if part else "complete"

    # Remove previous Exp 9 blocks / queue item.
    page = strip_block(page, LOG_START, LOG_END)
    page = strip_block(page, FIND_START, FIND_END)
    page = re.sub(r"\s*<li><strong>Experiment 9 — .*?</li>", "", page, count=1, flags=re.S)

    # Mission Goal paragraph.
    new_goal = (
        '        <p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. '
        'New owner target: median out-of-site r &gt;= 0.50 (published record 0.46); owner checkpoint: 65% high/low accuracy. '
        'Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, '
        'and scored on people the model has never seen. Owner cancelled site-harmonisation work after Experiment 4; '
        'Experiment 5 estimates the reliability ceiling and does not claim the 0.457 record is beaten. '
        f'Experiment 8 scaled the same pre-registered ridge model to the full {n_full}-person complete HCP Young Adult cohort. '
        'Experiment 9 stress-tests that result with family-disjoint grouped folds, explains the rest connectivity gap, '
        'adds SOCIAL task contrasts, and repeats WM task activation on Schaefer-200.</p>'
    )
    goal_pat = re.compile(r"\s*<p><strong>Goal\.</strong>.*?</p>", re.S)
    page, ngoal = goal_pat.subn("\n" + new_goal, page, count=1)
    if ngoal != 1:
        raise SystemExit("mission Goal paragraph not found; site changed?")

    # Hero stats.
    stats_pat = re.compile(r'      <div class="stats">\n.*?      </div>\n', re.S)
    def med(m):
        return f"{m['summary']['r']['median']:.4f}" if m else "n/a"
    new_stats = (
        "      <div class=\"stats\">\n"
        f"        <div class=\"stat\"><div class=\"num\">{med(task_f)}</div><div class=\"lab\">Exp 9 family-grouped WM task activation median r · HCP n={n_full}, whole family-disjoint batches held out</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{med(task_u)}</div><div class=\"lab\">Exp 8 subject-unique reference · same {n_full} people, WM 2-back vs 0-back</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{med(rel_f)}</div><div class=\"lab\">Exp 9 family-grouped WM + relational stack median r · n={n_rel} (subject-unique {med(rel_u)})</div></div>\n"
        f"        <div class=\"stat\"><div class=\"num\">{med(sch)}</div><div class=\"lab\">Exp 9 Schaefer-200 WM activation median r · n={n_full} atlas check (Glasser-360 {med(task_u)})</div></div>\n"
        "      </div>\n"
    )
    page, nsub = stats_pat.subn(new_stats, page, count=1)
    if nsub != 1:
        raise SystemExit("hero stats block not found; site changed?")

    # Log section.
    log_section = f"""{LOG_START}
      <h3>Experiment 9 — Family-grouped folds, rest gap, SOCIAL task and Schaefer-200 atlas</h3>
      <p class="note">2027-01-01 · {status.capitalize()} · HCP Young Adult 1200 (n={n_full}, WM; n={n_rel} relational; n={n_soc} SOCIAL) · Same pre-registered ridge model, alpha tuned only inside outer-training folds, no leakage · No subject IDs or data committed</p>
      <p><strong>Question.</strong> Kill the two flagged weaknesses of Experiment 8 and go wider: (1) rerun WM activation (n={n_full}) and WM + relational stack (n={n_rel}) with family-grouped folds; (2) fit rest FC on nested prefixes n=300, 500, 750, 996 to explain the 0.4371 vs 0.2268 gap; (3) add SOCIAL TOM-RANDOM contrasts (n as large as files allow) and test whether SOCIAL adds signal over WM; (4) repeat WM activation on a second parcellation (Schaefer-200).</p>
      <div class="cols">
        <div class="box">
          <h3>Cohort, family proxy and new features</h3>
          <ul class="plain">
            <li><strong>Family grouping:</strong> exact HCP family IDs / Pedigree_ID and twin metadata are Tier 1 restricted and absent from the open behavioral and session CSVs. We use the public MIT-licensed MedARC-AI/Brainmarks <code>hcpya_subject_batch_splits.json</code> (commit <code>02c2fbdfbd699afa90a48c3335b0e2a90f0d098d</code>): 20 family-disjoint batches built from restricted Pedigree_ID. All {n_full} cohort subjects map (41–58 subjects per batch in this cohort). Whole batches are held out together. Exact leave-one-family-out could not be run; this is the strongest public family-disjoint proxy.</li>
            <li><strong>Outer CV variants:</strong> subject-unique reference (Exp 8: 20 random subject-unique 10-fold partitions); family-batch-grouped 10-fold CV (whole family-disjoint batches assigned to 10 folds, 20 random designs); leave-one-family-batch-out (20 folds, one deterministic design, point estimate only). Inner alpha tuning is still subject-unique 4-fold CV inside each outer-training fold, identical to the pre-registered design.</li>
            <li><strong>Rest gap:</strong> four-run resting-state FC (64,620 Glasser edges) fit on the sorted-cohort prefixes n=300, 500, 750, 996 with the identical Exp 8 design and seed. The n=300 rerun reproduces Experiment 7's 0.2268 exactly. Disjoint contiguous row blocks (0–300, 300–500, 500–750, 750–996) are fit with the same design as a heterogeneity diagnostic.</li>
            <li><strong>SOCIAL task (n={n_soc}):</strong> tfMRI_SOCIAL level-2 MSMAll contrast TOM minus RANDOM (contrast 6, cope6), 360 Glasser parcels; motion covariate is the mean relative RMS of SOCIAL LR and RL runs. 9 of {n_full} subjects lack complete SOCIAL cope/motion files and are excluded from SOCIAL models only. SOCIAL alone, SOCIAL + WM stack, and WM alone on the same {n_soc} subjects are compared.</li>
            <li><strong>Schaefer-200 atlas:</strong> Schaefer 2018 200 parcels, 7 networks (CBIG fslr32k dlabel). 803 cortex vertices with label 0 assigned nearest labelled vertex on the same hemisphere using public HCP reference subject midthickness coordinates (subject ID not stored). WM cope11 parcel averages reproduce Glasser-360 values exactly; all {n_full} subjects were refit with the same covariates, alpha tuning and outer splits.</li>
            <li><strong>Streaming and data hygiene:</strong> new S3 reads were streamed over Range requests; only small per-subject vectors stayed in cache outside git. No raw data, matrices, subject IDs or credentials are committed.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Pre-registered model (unchanged)</h3>
          <ul class="plain">
            <li><strong>Fixed recipe:</strong> per-block subject z-score → inside each outer-training split residualise features and target on covariates with add-back → ridge alpha tuned by inner 4-fold subject-unique CV (MSE, alphas 0.01–100000) → outer CV. No scaling, confound fit, target residualisation or alpha tuning uses outer-test subjects.</li>
            <li><strong>Covariates:</strong> WM task / Schaefer WM: age, sex, motion_task; rest FC: age, sex, motion_rest; SOCIAL alone: age, sex, motion_social; SOCIAL + WM stack: age, sex, motion_task, motion_social; WM on SOCIAL subset: age, sex, motion_task; WM + relational stack: age, sex, motion_task, motion_rel.</li>
            <li><strong>Family CV:</strong> family grouping changes only outer folds; inner alpha tuning remains subject-unique inside outer training. No test-family member enters outer training; no label or feature from the held-out batch is used.</li>
            <li><strong>Metrics:</strong> median r across split designs, 95% CI from 2.5–97.5 percentiles across split designs (leave-one-family-batch-out has one design, so no split-design CI), R², MAE, high/low accuracy by formula and empirical median threshold, within 10/15 points.</li>
            <li><strong>Status:</strong> Experiment 9 {status}. All numbers reported here are out-of-fold; target is CogTotalComp_AgeAdj.</li>
          </ul>
        </div>
      </div>

{LOG_END}
"""
    anchor_log = "<!-- EXP8_LOG_START -->"
    if anchor_log not in page:
        raise SystemExit("Experiment 8 log anchor not found; site changed?")
    page = page.replace(anchor_log, log_section + anchor_log, 1)

    # Build result tables.
    fam_rows = []
    fam_rows.append(row_html(task_u, "WM task activation — subject-unique (Exp 8 reference)", "same 996 people; 20 random 10-fold partitions"))
    fam_rows.append(row_html(task_f, "WM task activation — family-batch-grouped 10-fold", "whole family-disjoint batches per fold; 20 designs"))
    fam_rows.append(row_html(task_l, "WM task activation — leave-one-family-batch-out", "20 folds, one deterministic design; point estimate only"))
    fam_rows.append(row_html(rel_u, "WM + relational stack — subject-unique (Exp 8 reference)", "same 979 rel-complete people"))
    fam_rows.append(row_html(rel_f, "WM + relational stack — family-batch-grouped 10-fold", "whole family-disjoint batches per fold; 20 designs"))
    fam_rows.append(row_html(rel_l, "WM + relational stack — leave-one-family-batch-out", "20 folds, one deterministic design; point estimate only"))
    fam_table = table_html(
        ["Model", "n", "Outer CV", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r ≥ 0.50"],
        fam_rows,
        "Family grouping uses 20 public family-disjoint batches as a proxy for restricted HCP family IDs. Inner alpha tuning stays subject-unique inside outer training.",
    )

    rest_curve_rows = []
    for n in [300, 500, 750, 996]:
        m = rest_by_n.get(n)
        if m:
            rest_curve_rows.append(row_html(m, f"Rest FC — n={n}", "reproduces Exp 7 0.2268 exactly" if n == 300 else ("Exp 8 reference" if n != 300 else ""), include_n=True, include_folds=False))
    rest_curve_table = table_html(
        ["Model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r ≥ 0.50"],
        rest_curve_rows,
        "Nested prefixes of the sorted complete cohort, identical Exp 8 design and seed. n=500/750/996 are the Experiment 8 reference runs; n=300 was rerun in Experiment 9.",
    )
    block_rows = []
    for b in d.get("rest_blocks", []):
        m = models.get(b["key"])
        if m:
            block_rows.append(row_html(m, f"Rest FC — rows {b['row_start']}–{b['row_end']}", f"disjoint block, n={b['n']}", include_n=True, include_folds=False))
    block_table = table_html(
        ["Model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r ≥ 0.50"],
        block_rows,
        "Diagnostic only: disjoint contiguous rows of the sorted cohort, same design and seed.",
    ) if block_rows else "<p class=\"note\">Row-block diagnostic pending.</p>"

    comp_rows = []
    for label, stats in [("Nested prefix", meta.get("rest_gap", {}).get("prefixes", [])), ("Disjoint block", meta.get("rest_gap", {}).get("blocks", []))]:
        for st in stats:
            comp_rows.append(
                "<tr>"
                f"<td>{label}</td><td class=\"num\">{st['row_start']}–{st['row_end']}</td>"
                f"<td class=\"num\">{st['n']}</td><td class=\"num\">{st['target_mean']:.2f}</td>"
                f"<td class=\"num\">{st['target_sd']:.2f}</td><td class=\"num\">{st['age_mean']:.2f}</td>"
                f"<td class=\"num\">{st['male_fraction']:.3f}</td><td class=\"num\">{st['motion_rest_mean']:.4f}</td>"
                f"<td class=\"num\">{st['corr_target_motion_rest']:+.3f}</td>"
                f"<td class=\"num\">{st['corr_target_age']:+.3f}</td>"
                "</tr>"
            )
    comp_table = table_html(
        ["Set", "Rows", "n", "target mean", "target SD", "age mean", "male fraction", "motion_rest mean", "corr(target, motion_rest)", "corr(target, age)"],
        comp_rows,
        "Cohort composition by sorted-ID prefix and disjoint block. No subject IDs are shown.",
    )

    soc_rows = []
    soc_rows.append(row_html(task_s, "WM task activation alone — same SOCIAL subset", "n=987; covariates age, sex, motion_task", include_n=True, include_folds=False))
    soc_rows.append(row_html(soc, "SOCIAL TOM−RANDOM alone", "contrast 6, cope6; 360 Glasser parcels; covariates age, sex, motion_social", include_n=True, include_folds=False))
    soc_rows.append(row_html(stack_soc, "SOCIAL + WM stack", "concatenated per-block z-scored features; one ridge", include_n=True, include_folds=False))
    soc_table = table_html(
        ["Model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r ≥ 0.50"],
        soc_rows,
        "All three rows use the same 987 SOCIAL-complete subjects and the same 20 paired subject-unique split designs.",
    )

    atlas_rows = []
    atlas_rows.append(row_html(task_u, "Glasser-360 WM task activation (Exp 8 reference)", "360 parcels; n=996", include_n=True, include_folds=False))
    atlas_rows.append(row_html(sch, "Schaefer-200 WM task activation", "Schaefer 7-network 200 parcels; n=996; same folds", include_n=True, include_folds=False))
    atlas_table = table_html(
        ["Model", "n", "Features", "median r", "95% CI r", "R²", "MAE", "high/low formula", "high/low empirical", "within 10", "within 15", "splits r ≥ 0.50"],
        atlas_rows,
        "Atlas check repeats WM task activation on the same 996 people with the same model, covariates, alpha tuning and outer splits.",
    )

    # What we learned and caveats.
    learned_items = []
    for group in [rc.family_phrases(d), rc.rest_phrases(d), rc.social_phrases(d), rc.atlas_phrases(d)]:
        for title, text in group.items():
            learned_items.append(f"<li><strong>{title}:</strong> {text}</li>")
    confirmed_items = "".join(f"<li>{p}</li>" for p in rc.confirmed_phrases(d))
    caveat_items = [
        f"<strong>No leakage:</strong> feature scaling, confound residualisation, target residualisation and alpha tuning use outer-training subjects only; family-batch-grouped folds exclude every subject of a held-out batch from outer training.",
        f"<strong>Exact leave-one-family-out not run:</strong> HCP family IDs / Pedigree_ID and twin metadata are restricted and absent from open CSVs. Public Brainmarks family-disjoint batches (MIT; built from restricted Pedigree_ID) are a proxy, not exact family IDs; whole batches are held out, but batch assignment is not verified against restricted pedigrees here.",
        f"<strong>Split-design CI only:</strong> 95% CIs are 2.5–97.5 percentiles across split designs on the same people, not sampling uncertainty; leave-one-family-batch-out is a single deterministic design and has no split-design CI.",
        f"<strong>Single site, healthy young adults:</strong> all HCP Young Adults; no independent cohort replication, site harmonisation or external 0.60 confirmation.",
        f"<strong>Rest gap:</strong> nested prefixes overlap; disjoint row blocks are diagnostics only and are not part of the pre-registered curve. n=300 reproduces Exp 7's 0.2268 exactly, so the gap is sample composition/cohort ordering, not a pipeline selection bug.",
        f"<strong>SOCIAL availability:</strong> n={n_soc} of {n_full} (9 missing complete SOCIAL data); missingness was fixed by file availability, not outcomes. SOCIAL contrast is TOM−RANDOM (cope6), one contrast only.",
        f"<strong>Atlas:</strong> Schaefer-200 uses nearest-neighbour fill for 803 cortex vertices with label 0 (same-hemisphere reference midthickness coordinates); 200 parcels are coarser than Glasser-360; Tian S2 was not run.",
        f"<strong>Not run / left:</strong> exact restricted-family leave-one-family-out, Tian S2, 17 subjects without relational cope, secondary NIH Toolbox composites, calibrated/NNLS prediction stacking at full n, independent-cohort replication. No subject IDs, raw data, matrices or credentials are committed.",
    ]

    findings = f"""{FIND_START}
      <h2>Real numbers — Experiment 9</h2>
      <p class="note">HCP Young Adults: WM n={n_full}, relational stack n={n_rel}, SOCIAL n={n_soc}. Same pre-registered ridge design; alpha tuned strictly inside outer-training folds. 95% CI is the 2.5–97.5 percentile of r across 20 random split designs; leave-one-family-batch-out is one deterministic design (point estimate only). Target: CogTotalComp_AgeAdj. {status.capitalize()} results.</p>

      <h3>1. Family-grouped fold check</h3>
{fam_table}

      <h3 style="margin-top:22px">2. Rest connectivity gap: nested prefixes and disjoint row blocks</h3>
{rest_curve_table}
{block_table}
{comp_table}

      <h3 style="margin-top:22px">3. SOCIAL (TOM−RANDOM) alone and SOCIAL + WM stack (n={n_soc})</h3>
{soc_table}

      <h3 style="margin-top:22px">4. Second parcellation: Schaefer-200 WM task activation</h3>
{atlas_table}

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we found</h3>
          <ul class="plain">
            {''.join(learned_items)}
          </ul>
          <h3 style="margin-top:12px">Confirmed vs left</h3>
          <ul class="plain">
            {confirmed_items}
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            {''.join(f"<li>{x}</li>" for x in caveat_items)}
          </ul>
        </div>
      </div>
{FIND_END}
"""
    anchor_find = "<!-- EXP8_FINDINGS_START -->"
    if anchor_find not in page:
        raise SystemExit("Experiment 8 findings anchor not found; site changed?")
    page = page.replace(anchor_find, findings + anchor_find, 1)

    # Queue item.
    anchor_q = "        <li><strong>Experiment 8 — Full HCP cohort, structural MRI, relational task and feature stacks (complete).</strong>"
    q_parts = []
    if task_f and task_u:
        q_parts.append(
            f"WM task activation family-batch-grouped median r = {task_f['summary']['r']['median']:.4f} "
            f"(subject-unique {task_u['summary']['r']['median']:.4f}; leave-one-family-batch-out {task_l['summary']['r']['median']:.4f})" if task_l else
            f"WM task activation family-batch-grouped {task_f['summary']['r']['median']:.4f} (subject-unique {task_u['summary']['r']['median']:.4f})"
        )
    if rel_f and rel_u:
        q_parts.append(
            f"WM + relational stack family-batch-grouped {rel_f['summary']['r']['median']:.4f} "
            f"(subject-unique {rel_u['summary']['r']['median']:.4f})"
        )
    if rest_by_n.get(300) and rest_by_n.get(500) and rest_by_n.get(750) and rest_by_n.get(996):
        q_parts.append(
            "rest curve " + "/".join(f"{rest_by_n[n]['summary']['r']['median']:.4f}" for n in [300, 500, 750, 996]) + " at n=300/500/750/996"
        )
    if soc and stack_soc and task_s:
        q_parts.append(
            f"SOCIAL alone {soc['summary']['r']['median']:.4f}; SOCIAL + WM {stack_soc['summary']['r']['median']:.4f} vs WM alone {task_s['summary']['r']['median']:.4f} on n={n_soc}"
        )
    if sch:
        q_parts.append(f"Schaefer-200 WM activation {sch['summary']['r']['median']:.4f}")
    q_item = (
        f"        <li><strong>Experiment 9 — Family-grouped folds, rest gap, SOCIAL task and Schaefer-200 atlas ({status}).</strong> "
        + "; ".join(q_parts)
        + f". Exact leave-one-family-out remains unavailable (restricted family IDs); public family-disjoint batches used as proxy. Results on site and notebook.</li>\n"
    )
    if anchor_q not in page:
        raise SystemExit("Experiment 8 queue anchor not found; site changed?")
    page = page.replace(anchor_q, q_item + anchor_q, 1)

    # Footer link and data note.
    if "<code>experiments/results/exp9_results.json</code>" not in page:
        link_anchor = "<code>experiments/results/exp8_results.json</code>.</p>"
        if link_anchor in page:
            page = page.replace(
                link_anchor,
                "<code>experiments/results/exp8_results.json</code>, <code>experiments/results/exp9_results.json</code>.</p>",
                1,
            )
    old_data = (
        "Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives); HCP Young Adult open-access S3 (HCP_1200) for Experiments 7 and 8 (task, rest, structural MRI and relational task). Baseline: connectome-iq project. All test numbers are out-of-fold; ABIDE splits are site-grouped, HCP splits are subject-unique within one cohort."
    )
    new_data = (
        "Data: public PCP ABIDE I and open ABIDE II (fcp-indi DCAN derivatives); HCP Young Adult open-access S3 (HCP_1200) for Experiments 7, 8 and 9 (task, rest, structural MRI, relational and SOCIAL tasks). Baseline: connectome-iq project. All test numbers are out-of-fold; ABIDE splits are site-grouped, HCP splits are subject-unique within one cohort plus Experiment 9 family-batch-grouped and leave-one-family-batch-out proxy folds."
    )
    if old_data in page:
        page = page.replace(old_data, new_data, 1)

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied {len(copied)} exp9 JSON files; status={status}")


if __name__ == "__main__":
    main()
