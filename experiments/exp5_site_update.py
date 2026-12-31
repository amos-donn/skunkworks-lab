"""Add Experiment 5 (honest reliability ceiling) to the existing flat site.

Reads the current site/public/index.html, inserts the Experiment 5 section and
tables above Experiment 4, updates hero and queue text, and copies
experiments/results/exp5_ceiling.json to site/public/. It preserves Experiments
1-4 and fails loudly if an expected anchor is missing.
"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"
PUB = ROOT / "site" / "public"
INDEX = PUB / "index.html"


def main() -> None:
    d = json.loads((RES / "exp5_ceiling.json").read_text())
    page = INDEX.read_text()
    shutil.copyfile(RES / "exp5_ceiling.json", PUB / "exp5_ceiling.json")

    old_mission = (
        '<p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. New owner target: median out-of-site r &gt;= 0.50 (published record 0.46); owner checkpoint: 65% high/low accuracy. Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, and scored on people the model has never seen.</p>'
    )
    new_mission = (
        '<p><strong>Goal.</strong> A 90% accurate IQ-from-connectome model by Monday 2027-01-04. New owner target: median out-of-site r &gt;= 0.50 (published record 0.46); owner checkpoint: 65% high/low accuracy. Failed experiments are reported next to wins. Every experiment is grouped by scanning site, tuned only on training data, and scored on people the model has never seen. Owner cancelled site-harmonisation work after Experiment 4; Experiment 5 estimates the reliability ceiling and does not claim the 0.457 record is beaten.</p>'
    )
    if old_mission not in page:
        raise SystemExit("mission anchor not found; site changed?")
    page = page.replace(old_mission, new_mission, 1)

    old_stats = '''      <div class="stats">
        <div class="stat"><div class="num">0.3906</div><div class="lab">Exp 4 best full-cohort median r · raw FIQ · ABIDE II HCP2016, 5 splits</div></div>
        <div class="stat"><div class="num">0.4055</div><div class="lab">Exp 4 best feasible test-type subgroup · ABIDE II Gordon2014 WISC-IV (4 sites)*</div></div>
        <div class="stat"><div class="num">0.2527</div><div class="lab">Exp 4 median r · ABIDE I CC200 raw FIQ, 5 splits</div></div>
        <div class="stat"><div class="num">57.3%</div><div class="lab">Exp 4 best high/low accuracy (formula) · target r &gt;= 0.50 and 65% not met</div></div>
      </div>'''
    new_stats = '''      <div class="stats">
        <div class="stat"><div class="num">0.2512</div><div class="lab">Exp 5 attainable observed r · 6-minute rest edge ICC 0.29, calibrated to HCP 0.457</div></div>
        <div class="stat"><div class="num">0.258–0.352</div><div class="lab">Exp 5 attainable r range · Experiment 3 ABIDE test-retest and split-half reliability</div></div>
        <div class="stat"><div class="num">0.503</div><div class="lab">r_true calibrated to HCP 0.457 · 60-minute reliability 0.96, IQ reliability 0.86</div></div>
        <div class="stat"><div class="num">1.00 / 1.42 / 1.90</div><div class="lab">r_true needed at 6-min ICC 0.29 for r = 0.50 / 0.71 / 0.95 · above 1 is impossible</div></div>
      </div>'''
    if old_stats not in page:
        raise SystemExit("hero stats anchor not found; site changed?")
    page = page.replace(old_stats, new_stats, 1)

    exp5_section = '''      <h3>Experiment 5 — Honest reliability ceiling</h3>
      <p class="note">2026-12-31 · Complete · Ceiling calculation, not a new prediction model · No estimate beats the 0.457 record</p>
      <p><strong>Question.</strong> Given the reliability of 6-minute resting-state scans and IQ tests, what observed correlation r can an honest IQ model reach? What is needed for r = 0.50, 0.71 and 0.95?</p>
      <div class="cols">
        <div class="box">
          <h3>Method and inputs</h3>
          <ul class="plain">
            <li><strong>Formula:</strong> <code>r_observed = r_true × sqrt(rel_brain × rel_iq)</code>. <code>r_true</code> is the correlation between the true stable brain trait and true stable IQ; <code>rel_brain</code> and <code>rel_iq</code> are their reliabilities.</li>
            <li><strong>Published inputs:</strong> HCP observed r = 0.457 at high reliability; HCP 60-minute FC reliability above 0.96 (we use 0.96 as the lower bound); 6-minute resting-state edge ICC about 0.29; NIH Toolbox composite reliability 0.79 fluid and 0.86 total.</li>
            <li><strong>Calibration:</strong> <code>r_true = 0.457 / sqrt(0.96 × 0.86) = 0.5030</code> with total IQ reliability 0.86; 0.5248 with fluid IQ reliability 0.79. Both reproduce 0.457 at HCP high reliability by construction.</li>
            <li><strong>Experiment 3 reliability:</strong> raw Fisher-z split-half medians: ABIDE I CC200 0.5688, CC400 0.5283; ABIDE II HCP2016 0.4559, Gordon2014 0.4064. Test-retest (18 pairs, only 1 of 18 in the 866-person model cohort): HCP2016 0.3676, Gordon2014 0.3062.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Plain result</h3>
          <ul class="plain">
            <li><strong>6-minute ABIDE scans reach about r = 0.25</strong> at the published 6-minute rest edge ICC 0.29, and <strong>r = 0.26 to 0.35</strong> across Experiment 3's own test-retest and split-half reliability values. That is below 0.50.</li>
            <li><strong>r = 0.50 needs r_true = 1.001 at 6-min ICC 0.29</strong> with IQ reliability 0.86 (above 1, impossible). Even optimistic ABIDE I split-half 0.5688 needs r_true = 0.715; HCP 60-minute reliability 0.96 needs r_true = 0.550.</li>
            <li><strong>r = 0.71 needs r_true = 1.422 at 6-min ICC 0.29</strong> and 1.015 even at optimistic split-half 0.5688 (both above 1, impossible); HCP 60-minute reliability 0.96 needs r_true = 0.781.</li>
            <li><strong>r = 0.95 needs r_true = 1.902 at 6-min ICC 0.29</strong> and 1.046 even at HCP 60-minute reliability 0.96 (both impossible). With perfect brain reliability and r_true = 1, IQ reliability 0.86 caps observed r at 0.927, below 0.95.</li>
            <li><strong>No record claim:</strong> no estimate here beats 0.457. ABIDE II's best observed median r = 0.3955 is above the 0.258 to 0.352 attenuation range but below 0.457; the simple attenuation model is a benchmark, not a strict cap.</li>
          </ul>
        </div>
      </div>

'''
    anchor_log = "      <h2>Experiment log</h2>\n\n"
    if anchor_log not in page:
        raise SystemExit("experiment log anchor not found; site changed?")
    page = page.replace(anchor_log, anchor_log + exp5_section, 1)

    att_rows = []
    for row in d["attainable_r_by_scenario"]:
        att_rows.append(
            "<tr>"
            f"<td>{html.escape(row['label'])}</td>"
            f"<td class=\"num\">{row['rel_brain']:.4f}</td>"
            f"<td class=\"num\"><strong>{row['attainable_r_iq_total_0.86']:.4f}</strong></td>"
            f"<td class=\"num\">{row['attainable_r_if_calibrated_total_but_abide_iq_fluid']:.4f}</td>"
            "</tr>"
        )
    target_rows = []
    for row in d["targets"]:
        target_rows.append(
            "<tr>"
            f"<td class=\"num\"><strong>{row['target_observed_r']:.2f}</strong></td>"
            f"<td class=\"num\">{row['required_r_true_at_6min_icc_0.29_iq_total']:.3f} / {row['required_r_true_at_6min_icc_0.29_iq_fluid']:.3f}</td>"
            f"<td class=\"num\">{row['required_r_true_at_exp3_testretest_hcp_iq_total']:.3f}</td>"
            f"<td class=\"num\">{row['required_r_true_at_exp3_split_half_cc200_iq_total']:.3f}</td>"
            f"<td class=\"num\">{row['required_r_true_at_hcp_60min_iq_total']:.3f}</td>"
            f"<td class=\"num\">{row['required_brain_reliability_at_calibrated_r_true_iq_total']:.2f} ({'possible' if row['required_brain_reliability_is_possible_le_1'] else 'impossible'})</td>"
            f"<td class=\"num\">{row['required_iq_reliability_at_calibrated_r_true_perfect_brain']:.2f} ({'possible' if row['required_iq_reliability_is_possible_le_1_perfect_brain'] else 'impossible'})</td>"
            "</tr>"
        )

    exp5_findings = f'''      <h2>Real numbers — Experiment 5</h2>
      <p class="note">Attainable observed r from <code>r_true × sqrt(rel_brain × rel_iq)</code>, calibrated so 60-minute HCP reliability 0.96 and IQ reliability 0.86 reproduce the published observed r = 0.457 (<code>r_true = 0.5030</code>; fluid IQ 0.79 gives 0.5248). No estimate here beats 0.457. Using fluid IQ reliability 0.79 consistently at both ends gives the same attainable r; if the 0.457 record used total IQ 0.86 but ABIDE FIQ behaves like fluid IQ 0.79, multiply ABIDE rows by 0.9585. The rightmost column shows that cross-check.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Brain reliability source</th><th class="num">rel_brain</th><th class="num">attainable observed r (IQ total 0.86)</th><th class="num">cross-check with ABIDE IQ fluid 0.79 (calibrated at total 0.86)</th></tr></thead>
          <tbody>{''.join(att_rows)}</tbody>
        </table>
      </div>

      <h3 style="margin-top:26px">What is needed for r = 0.50, 0.71 and 0.95</h3>
      <p class="note">A required <code>r_true</code> above 1 is impossible because a correlation cannot exceed 1. Required brain reliability below assumes the calibrated <code>r_true = 0.5030</code> and IQ reliability 0.86; required IQ reliability assumes calibrated <code>r_true</code> and perfect brain reliability. Only 0.50 can even in principle fit under perfect brain reliability with near-perfect IQ reliability; the other cells exceed 1 and are impossible under this model.</p>
      <div class="tablewrap">
        <table>
          <thead><tr><th class="num">target observed r</th><th class="num">r_true needed at 6-min ICC 0.29 (total / fluid IQ)</th><th class="num">r_true needed at Exp 3 test-retest HCP 0.3676</th><th class="num">r_true needed at optimistic split-half CC200 0.5688</th><th class="num">r_true needed at HCP 60-min 0.96</th><th class="num">brain reliability needed at r_true 0.503, IQ 0.86</th><th class="num">IQ reliability needed at r_true 0.503, perfect brain</th></tr></thead>
          <tbody>{''.join(target_rows)}</tbody>
        </table>
      </div>

      <div class="cols" style="margin-top:18px">
        <div class="box">
          <h3>What we learned</h3>
          <ul class="plain">
            <li><strong>At 6-minute ABIDE reliability the model reaches about r = 0.25.</strong> At published 6-minute edge ICC 0.29 the attainable observed r is 0.2512. Experiment 3's own reliability values give 0.2581 to 0.3518 (test-retest HCP 0.2828, Gordon 0.2581; split-half HCP 0.3149, Gordon 0.2973, CC400 0.3390, CC200 0.3518). The range is about 0.26 to 0.35, below 0.50.</li>
            <li><strong>Even perfect brain reliability caps observed r at 0.4664.</strong> With calibrated r_true 0.503 and IQ reliability 0.86, setting rel_brain to 1 gives r = 0.4664. Reaching 0.50 requires higher r_true or higher IQ reliability as well as better brain reliability.</li>
            <li><strong>r = 0.50, 0.71 and 0.95 are not reachable on 6-minute ABIDE data under this model.</strong> At ICC 0.29 they need r_true = 1.001, 1.422 and 1.902. Even optimistic split-half CC200 0.5688 needs r_true = 0.715, 1.015 and 1.358. At HCP 60-minute reliability 0.96 they need r_true = 0.550, 0.781 and 1.046; 0.95 is impossible even there with IQ reliability 0.86.</li>
            <li><strong>Observed check:</strong> ABIDE I CC200 raw r = 0.2527 sits at the 0.2512 ICC estimate. ABIDE II HCP2016 raw r = 0.3906 and best motion-scrub r = 0.3955 are above the 0.258 to 0.352 attenuation range but still below the 0.457 record. This shows the attenuation model is a benchmark, not a strict cap (the model may use age, sex, motion or cohort variance, and reliability is measured on other people and edges). We do not claim the record is beaten on any estimate.</li>
          </ul>
        </div>
        <div class="box">
          <h3>Caveats and honesty notes</h3>
          <ul class="plain">
            <li><strong>Inputs are published figures, not re-derived.</strong> The 0.457 HCP record, 60-minute FC reliability above 0.96, 6-minute rest edge ICC about 0.29, and NIH Toolbox reliabilities 0.79 fluid and 0.86 total were supplied with this experiment. We used 0.96 as the lower bound for "above 0.96".</li>
            <li><strong>Classical measurement-error model.</strong> The formula assumes independent measurement errors and one true-score correlation. It is a reliability benchmark, not a proof that no model can exceed a value; ABIDE II's 0.3955 is above the Experiment 3 reliability range, while still below 0.457.</li>
            <li><strong>Reliability measures are proxies.</strong> Experiment 3 split-half uses first vs second half of the same session and overstates day-to-day reliability. Test-retest has only 18 ABIDE II pairs, and only 1 of 18 is in the 866-person model cohort. Raw Fisher-z is primary; partial correlation reliability is lower (0.14 to 0.38), which would lower the ceiling further.</li>
            <li><strong>IQ reliability is a proxy.</strong> NIH Toolbox composite reliability is not measured on ABIDE FIQ tests; lower IQ reliability would lower every attainable r.</li>
            <li><strong>No new model and no record claim.</strong> Experiment 5 is a ceiling and requirement calculation. It does not beat 0.457 on any dataset or estimate. Owner stopped site-harmonisation work; next gains must come from target and data. Raw JSON: <a href="exp5_ceiling.json">exp5_ceiling.json</a> · <code>exp5_ceiling.py</code>.</li>
          </ul>
        </div>
      </div>

'''
    anchor_find = "      <h2>Real numbers — Experiment 4</h2>"
    if anchor_find not in page:
        raise SystemExit("findings anchor not found; site changed?")
    page = page.replace(anchor_find, exp5_findings + anchor_find, 1)

    old_q5 = '<li><strong>Experiment 5 — Domain-general harmonisation (next).</strong> Try stronger unsupervised site-invariance methods (CORAL, invariant risk penalties, adversarial site classifier) that do not need test-site labels, and compare against subject z-scoring.</li>'
    new_q = (
        '<li><strong>Experiment 5 — Honest reliability ceiling (complete).</strong> Calibrated the reliability attenuation model to the published HCP r = 0.457 (60-minute FC reliability 0.96, IQ reliability 0.86; r_true = 0.5030). At 6-minute edge ICC 0.29 the attainable observed r is 0.2512, and 0.258 to 0.352 across Experiment 3 ABIDE reliability values. r = 0.50, 0.71 and 0.95 need r_true = 1.001, 1.422 and 1.902 at ICC 0.29. No estimate beats 0.457. Owner cancelled site-harmonisation work.</li>\n'
        '        <li><strong>Next — Target and data improvements (next).</strong> Longer or repeated scans, better IQ measurement and richer brain features. The ceiling shows reliability and true signal must rise before r = 0.50 is reachable; r = 0.71 and 0.95 need much more.</li>'
    )
    if old_q5 not in page:
        raise SystemExit("queue item 5 anchor not found; site changed?")
    page = page.replace(old_q5, new_q, 1)
    old_q6 = '<li><strong>Experiment 6 — Better graph features.</strong> Test spectral and thresholded graph summaries plus node-level features with elastic net, and check whether they add anything on top of the confound-removal model.</li>'
    new_q6 = '<li><strong>Experiment 6 — Better graph features (queued).</strong> Test spectral and thresholded graph summaries plus node-level features with elastic net, and check whether they add anything on top of the confound-removal model.</li>'
    if old_q6 in page:
        page = page.replace(old_q6, new_q6, 1)

    old_link = '<code>experiments/results/exp4_results.json</code>.</p>'
    new_link = '<code>experiments/results/exp4_results.json</code>, <code>experiments/results/exp5_ceiling.json</code>.</p>'
    if old_link not in page:
        raise SystemExit("footer link anchor not found; site changed?")
    page = page.replace(old_link, new_link, 1)

    INDEX.write_text(page)
    print(f"updated {INDEX} ({len(page)} bytes); copied exp5_ceiling.json")


if __name__ == "__main__":
    main()
