"""Insert the Experiment 31 section into the site and copy its JSON."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results"
SITE = ROOT / "site" / "public" / "index.html"
START = "<!-- EXP31EX_LOG_START -->"
END = "<!-- EXP31EX_LOG_END -->"


def e(x) -> str:
    return html.escape(str(x), quote=True)


def build_section(data: dict) -> str:
    g = json.loads((RES / "exp31_external_status.json").read_text())["gate"]
    ht = data["hcp_training"]
    models = data["models"]
    prim = models["task1000"]["task_score_mean"]
    p200 = models["task200"]["task_score_mean"]
    st = models["task_only_stack"]["task_score_mean"]
    pn = prim["permutation_null"]
    out = [START]
    out.append("<h3>Experiment 31 — External transfer test on AOMIC-PIOP1 (ds002785), target Raven raw score</h3>")
    out.append(
        '<p class="note">2027-01-02 · External transfer test only (Raven raw score, not full-scale IQ) · '
        f"n={data['n_transfer']} · Gate {g['n_gate_subjects_ge2_usable_tasks_events_and_raven']} · "
        "Label: dead end · HCP record line unchanged at 0.6802 · Aggregate-only JSON</p>"
    )
    out.append(
        "<p><strong>Question.</strong> Fit task models on HCP at Schaefer-200 and Schaefer-1000 and apply them frozen "
        "to saved ds002785 (AOMIC-PIOP1) task activation features with no refit and no PIOP1-fitted scaling, then test "
        "the primary Schaefer-1000 score against Raven's Standard Progressive Matrices raw score. Gate: 208 subjects "
        "with at least 2 usable task runs, events and Raven; cheapest pair emomatching + workingmemory gives n=205 "
        "with Raven (198 complete age/sex; 7 missing age/sex imputed with the HCP mean covariate profile).</p>"
    )
    rows = [
        ("HCP record line (reference)", "960 (HCP-YA)", "0.6802", "0.6706–0.6853 (record line CI)", "—",
         "HCP Young Adult, within-cohort seven-input stack; unchanged"),
        ("Bar to beat", "—", "0.68", "—", "—", "across any scan type; at or below is a tie or replication"),
        ("exp31 primary: Schaefer-1000 task score", str(data["n_transfer"]),
         f"{prim['r']:.4f}", f"[{prim['r_ci95'][0]:.4f}, {prim['r_ci95'][1]:.4f}]",
         f"{prim['permutation_null']['p_two_sided']:.4f}", "pre-specified primary; frozen HCP task-general model"),
        ("exp31: Schaefer-200 task score", str(data["n_transfer"]),
         f"{p200['r']:.4f}", f"[{p200['r_ci95'][0]:.4f}, {p200['r_ci95'][1]:.4f}]",
         f"{p200['permutation_null']['p_two_sided']:.4f}", "frozen HCP task-general model"),
        ("exp31: task-only NNLS stack", str(data["n_transfer"]),
         f"{st['r']:.4f}", f"[{st['r_ci95'][0]:.4f}, {st['r_ci95'][1]:.4f}]",
         f"{st['permutation_null']['p_two_sided']:.4f}", "constant predictor: both HCP-OOF NNLS weights were 0"),
    ]
    for task in ["emomatching", "workingmemory"]:
        for key, name in [("task1000", "Schaefer-1000"), ("task200", "Schaefer-200"), ("task_only_stack", "stack")]:
            ss = models[key]["per_task"][task]
            rows.append((
                f"Per task: {task}, {name}", str(data["n_transfer"]),
                f"{ss['r']:.4f}", f"[{ss['r_ci95'][0]:.4f}, {ss['r_ci95'][1]:.4f}]",
                f"{ss['permutation_null']['p_two_sided']:.4f}",
                "single-task prediction" if key != "task_only_stack" else "constant predictor",
            ))
    out.append(
        "<table><thead><tr><th>Row</th><th>n</th><th>r</th><th>bootstrap 95% CI</th>"
        "<th>perm p</th><th>Note</th></tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows)
        + "</tbody></table>"
    )
    out.append(
        f"<p><strong>Primary numbers:</strong> Schaefer-1000 r = {prim['r']:.4f} "
        f"[{prim['r_ci95'][0]:.4f}, {prim['r_ci95'][1]:.4f}]; permutation null mean {pn['r_mean']:+.4f}, SD {pn['r_sd']:.4f}, "
        f"95th percentile {pn['r_q95']:.4f}, two-sided p = {pn['p_two_sided']:.4f} (1,000 label permutations, seed 20270127). "
        f"Schaefer-200 r = {p200['r']:.4f} [{p200['r_ci95'][0]:.4f}, {p200['r_ci95'][1]:.4f}]. The stack is constant "
        f"(both HCP-OOF weights 0; intercept {st['pred_mean']:.2f}).</p>"
    )
    out.append(
        f"<p><strong>HCP fit.</strong> No BALSA S3 credential was reachable in this session. The public LLNL/UCSD "
        "connectome archive from the exp26 recipe was located (Schaefer-200 non-GSR connectomes, "
        "https://library.ucsd.edu/dc/object/bb59818382/_2_1.tbz2) but covers Schaefer 100–900 only and stores "
        "task-FC edge vectors, so it cannot train the saved 200/1000 activation-map features. HCP training therefore "
        f"used the public Functional Fusion HCP unrelated-100 task beta release (Zenodo 16903949): "
        f"<strong>{ht['n_subjects']} HCP subjects</strong>, 24 condition betas across 7 tasks collapsed to the 7 HCP task "
        f"contrasts ({ht['n_training_rows']} subject-contrast rows per scale), MNI 2 mm beta volumes parcellated with "
        "CBIG Schaefer-2018 MNI152 2 mm atlases at 200/1000, target CogTotalComp_AgeAdj, covariates age band midpoint "
        f"and sex only (no task-motion regressors in this release). No 400-subject subsample was possible because this "
        f"public release has only 50 subjects; all 50 were used. Full HCP fit selected alpha = {ht['model_fits']['task1000']['alpha']:.0f} "
        f"at both scales (inner r = {ht['model_fits']['task200']['inner_r']:.3f} / {ht['model_fits']['task1000']['inner_r']:.3f}); "
        f"HCP OOF r = {ht['oof_diagnostics']['task200_oof_r']:.3f} / {ht['oof_diagnostics']['task1000_oof_r']:.3f}.</p>"
    )
    out.append(
        "<p><strong>Verdict:</strong> dead end under the fixed kill rule (primary bootstrap 95% CI includes zero). "
        "Labels unchanged: external transfer test on Raven raw score, never an IQ record; the r = 0.68 bar and the "
        "0.6802 record line are shown in the same table. Deviations from the planned 960-subject surface HCP stack: "
        "50-subject public HCP release, volume MNI Schaefer atlas applied to saved surface parcel features by label "
        "order, no task-motion covariate.</p>"
    )
    out.append(
        '<p class="note">Aggregate JSON: <code>/exp31_external_results.json</code> (also '
        "<code>experiments/results/exp31_external_results.json</code>). Full report: <code>docs/exp31-report.md</code>.</p>"
    )
    out.append(END)
    return "\n".join(out) + "\n"


def main():
    data = json.loads((RES / "exp31_external_results.json").read_text())
    page = SITE.read_text()
    page = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", page, flags=re.S)
    section = build_section(data)
    anchor = "<!-- EXP28EX_LOG_START -->"
    if anchor in page:
        page = page.replace(anchor, section + anchor, 1)
    elif "<!-- EXP25EX_LOG_START -->" in page:
        page = page.replace("<!-- EXP25EX_LOG_START -->", section + "<!-- EXP25EX_LOG_START -->", 1)
    elif "</main>" in page:
        page = page.replace("</main>", section + "\n</main>", 1)
    else:
        raise RuntimeError("cannot find site insertion anchor")
    SITE.write_text(page)
    (SITE.parent / "exp31_external_results.json").write_text((RES / "exp31_external_results.json").read_text())
    print("updated", SITE, "section bytes", len(section))


if __name__ == "__main__":
    main()
