"""Append the Experiment 41 entry to the lab notebook (idempotent)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
NOTEBOOK = ROOT / "notebook" / "LAB_NOTEBOOK.md"
RES = ROOT / "experiments" / "results" / "exp41_hcp_split_results.json"
START = "<!-- EXP41HCP_NOTE_START -->"
END = "<!-- EXP41HCP_NOTE_END -->"


def build_entry(d: dict) -> str:
    pre = d["pre_registration"]
    c200 = d["cohorts"]["HCP_YA_960"]["200"]
    c1000 = d["cohorts"]["HCP_YA_960"]["1000"]
    sh200, sh1000 = c200["split_half"], c1000["split_half"]
    ext = d["extraction"]
    lines = [START]
    lines.append("### Experiment 41 - HCP 960-subject split-half reliability repair (LR vs RL run maps)")
    lines.append("")
    lines.append("**Date:** 2027-01-02  ")
    lines.append("**Label:** **dead end** - the 0.6802 line stays retired as a record attempt, not a record. Record 0.6802 and bar 0.68 unchanged.  ")
    lines.append(
        "**Pre-registration:** `experiments/exp41_hcp_split/KILL_RULE.md` (commit "
        f"`{pre['commit']}`) plus pre-extraction amendment `experiments/exp41_hcp_split/KILL_RULE_ADDENDUM.md` "
        f"(commit `{pre['addendum_commit']}`), both pushed before cohort extraction."
    )
    lines.append("")
    lines.append("#### Data and recovery")
    lines.append("")
    lines.append("- Cohort: 960 task-complete HCP Young Adult subjects (same rows as exp11/exp20/exp32), 7 tasks, HCP open-access S3 `hcp-openaccess/HCP_1200`.")
    lines.append("- The bucket has no literal LR/RL cope files under run directories. Combined level-2 MSMAll FEAT fixed-effects outputs (`mixed_yn=3`, design [1,1]) store `pe1` (precision-weighted mean) and 2-volume `res4d` (per-run residuals). Recovered run maps as `run_i = pe1 + res4d[:, i]`, with input order parsed from every subject-task `design.fsf` (all 6,720 were RL then LR); CIFTI time-fastest cortical range reshaped to (59,412, 2).")
    lines.append(f"- Streamed {ext['bytes']['total_bytes_decimal']:,} bytes ({ext['bytes']['total_gib']:.4f} GiB) by range GET; raw bytes never saved, raw files deleted after parcel means; parts outside git.")
    lines.append(f"- QC: `pe1` parcel maps match cached exp32 combined features exactly at 200 and 1000 (max abs 0.0); residual signs opposite at 100% of cortical vertices for every subject-task; motion matches exp32 exactly. Full task feature = unweighted run mean 0.5*(LR+RL), correlation with weighted `pe1` 0.9853 (200) and 0.9830 (1000).")
    lines.append("- Exact Schaefer-2018 labels: 200 parcels (1..200); 1000 parcels (1..1000 excluding 533 and 903 = 998).")
    lines.append("")
    lines.append("#### Results at both atlases (n = 960, 7 tasks)")
    lines.append("")
    lines.append("| Atlas | Split-half pooled r [95% CI] | Min task r [95% CI] | Task decoding acc / balanced | Motion mean abs r | Motion-adjusted acc / balanced | Gate |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for name, c, sh in (("Schaefer-200", c200, sh200), ("Schaefer-1000", c1000, sh1000)):
        pc = c["positive_control"]
        mp = c["motion_control"]["predictability"]
        adj = c["motion_control"]["motion_adjusted_classifier"]
        lines.append(
            f"| {name} | {sh['pooled_mean_r']:.4f} [{sh['pooled_ci95'][0]:.4f}, {sh['pooled_ci95'][1]:.4f}] | "
            f"{sh['min_task_mean_r']:.4f} [{sh['min_task_ci95'][0]:.4f}, {sh['min_task_ci95'][1]:.4f}] ({sh['min_task_name']}) | "
            f"{pc['accuracy']:.4f} / {pc['balanced_accuracy']:.4f} | {mp['mean_abs_r']:.4f} | "
            f"{adj['accuracy']:.4f} / {adj['balanced_accuracy']:.4f} | split-half FAIL; decoding PASS; motion PASS |"
        )
    lines.append("")
    lines.append("Per-task split-half r (Schaefer-200 / Schaefer-1000):")
    lines.append("")
    lines.append("| Task | 200 r [95% CI] | 1000 r [95% CI] |")
    lines.append("| --- | --- | --- |")
    for task, a in sh200["per_task"].items():
        b = sh1000["per_task"][task]
        lines.append(f"| {task} | {a['mean_r']:.4f} [{a['ci95'][0]:.4f}, {a['ci95'][1]:.4f}] | {b['mean_r']:.4f} [{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}] |")
    lines.append("")
    lines.append("- Bars fixed in advance: pooled split-half r >= 0.50, pooled CI lower > 0.30, every task mean r >= 0.50, decoding accuracy >= 0.50 and balanced >= 0.40 (chance 1/7 = 0.1429), motion mean |r| < 0.50, motion-adjusted accuracy >= 0.50 and balanced >= 0.40; all at both atlases.")
    lines.append(f"- At even exp37's 0.30 per-task floor, gambling ({sh200['per_task']['gambling']['mean_r']:.4f} at 200, {sh1000['per_task']['gambling']['mean_r']:.4f} at 1000) would fail, and pooled r fails 0.50 at both atlases.")
    lines.append("- Exp37's 50-subject HCP unrelated-release check gave pooled r 0.4647 / 0.3880 and minimum task r -0.0042 / 0.0082 (gambling), decoding 0.8971 / 0.9114 and motion 0.3721 / 0.3044; the full 960-subject HCP-YA repair shows the same reliability failure.")
    lines.append("")
    lines.append("#### Decision")
    lines.append("")
    lines.append("- Gate FAIL at both atlases. Kill rule: **dead end**; the 0.6802 line stays retired as a record attempt; no seven-input stack rerun; no IQ target predicted; never a record. Record 0.6802 and bar 0.68 unchanged.")
    lines.append("- Files: `experiments/results/exp41_hcp_split_results.json`, `experiments/results/exp41_hcp_split_status.json`, `docs/exp41-report.md`, `experiments/exp41_hcp_split/KILL_RULE.md`, `KILL_RULE_ADDENDUM.md`, `exp41_extract.py`, `exp41_controls.py`.")
    lines.append("- Claim label repeated: dead end, in-cohort HCP Young Adult only; 0.6802 line stays retired; not a record.")
    lines.append(END)
    return "\n".join(lines) + "\n"


def main() -> None:
    d = json.loads(RES.read_text())
    text = NOTEBOOK.read_text()
    import re

    text = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", text, flags=re.S)
    if not text.endswith("\n"):
        text += "\n"
    text += "\n" + build_entry(d)
    NOTEBOOK.write_text(text)
    print("updated", NOTEBOOK, "bytes", NOTEBOOK.stat().st_size)


if __name__ == "__main__":
    main()
