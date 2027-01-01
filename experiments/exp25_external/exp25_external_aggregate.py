"""Validate and summarize the Experiment 25 aggregate results JSON."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "experiments" / "results" / "exp25_external_results.json"


def main():
    data = json.loads(RES.read_text())
    text = RES.read_text()
    if re.search(r"sub-[a-z0-9]{2,}", text):
        raise SystemExit("ERROR: subject-like id found in aggregate JSON")
    for bad in ["NDAR_", "participant_id", "ids"]:
        if bad in text:
            raise SystemExit(f"ERROR: subject-level token {bad} found in aggregate JSON")
    print("aggregate_only:", data["meta"]["aggregate_only"])
    print("chosen cohort n:", data["dataset_audit"]["cohort_counts"]["n"])
    for k, m in data["models"].items():
        p = m["primary_mean_oof_across_20_repeats"]
        b = m["bootstrap_ci"]["r"]
        print(f"  {k}: mean-OOF r {p['r']:.4f} [{b['ci95_low']:.4f}, {b['ci95_high']:.4f}], "
              f"repeat median {m['repeats']['r']['median']:.4f} "
              f"[{m['repeats']['r']['ci95_low']:.4f}, {m['repeats']['r']['ci95_high']:.4f}], "
              f"R2 {p['r2']:.4f}, MAE {p['mae']:.3f}")
    print("paired comparisons:")
    for k, p in data["primary_tests"]["paired"].items():
        print(f"  {k}: delta r {p['median_delta_r_first_minus_second']:+.4f} "
              f"[{p['delta_r_ci95'][0]:+.4f}, {p['delta_r_ci95'][1]:+.4f}], "
              f"{p['n_reps_first_better_r']}/20 first better, excludes zero: {p['interval_excludes_zero']}")
    print("record decision:", json.dumps(data["record_decision"]))


if __name__ == "__main__":
    main()
