#!/usr/bin/env python3
"""Export the Experiment 13 exact-S3 Schaefer-200 rest-only OOF score.

Writes experiments/results/exp13_rest_only_oof_score.csv with two columns:
  Subject            HCP subject ID, same identifier format as the task rows
  rest_only_score    out-of-fold ridge prediction for CogTotalComp_AgeAdj

The score is produced with the Experiment 12/13 rest-only protocol for outer
split design rep 0 (seed 20261231, family-batch-grouped 10-fold CV):
row-wise z-score of the 19,900 edges, outer-training-only covariate
residualisation (age, sex, 7 task motion summaries), inner 4-fold
subject-unique CV alpha tuning, and ridge prediction with the covariate part
added back. No outer-test subject enters scaling, residualisation or alpha
choice.

The script also recomputes the Experiment 12 public bandpassed rest-only OOF
score on the same rows and split design, checks both against the stored
aggregate results, and prints export sanity checks.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _sub in [
    "exp13_hcp_rest_s3",
    "exp12_hcp_rest_stack",
    "exp10_hcp",
    "exp9_hcp",
    "exp8_hcp",
    "exp7_task",
]:
    sys.path.insert(0, str(_REPO / "experiments" / _sub))

from exp8_common import metrics_from_oof, pearson  # noqa: E402
from run_model_exp8 import zscore_inplace  # noqa: E402
from run_stack_exp10 import block_gram, fit_from_gram, prepare_outer  # noqa: E402
from run_exp13 import load_design  # noqa: E402
from exp12_common import load_rest_meta  # noqa: E402
from exp13_common import CACHE as EXP13_CACHE, EXP12_CACHE  # noqa: E402

RES = _REPO / "experiments" / "results"
OUT_CSV = RES / "exp13_rest_only_oof_score.csv"
REP = 0
N_FOLDS = 10


def rest_oof_for(block: np.ndarray, design: dict):
    """Run rest-only nested ridge on outer split design rep 0."""
    n = design["n"]
    oof = np.full(n, np.nan, dtype=np.float64)
    thresholds = np.full(n, np.nan, dtype=np.float64)
    alphas = []
    for fi in range(N_FOLDS):
        te = np.asarray(design["splits"][REP][fi], dtype=int)
        mask = np.zeros(n, dtype=bool)
        mask[te] = True
        tr = np.where(~mask)[0]
        Dtr, Dte, by, yres, inner = prepare_outer(
            design["cov"], design["y"], design["subjects"], tr, te
        )
        G, K = block_gram(block, Dtr, Dte, design["y"], tr, te, design["cov"], by)
        a, pte, _ = fit_from_gram(G, K, Dtr, Dte, by, yres, inner)
        if not np.isfinite(pte).all():
            raise RuntimeError(f"non-finite rest OOF predictions in fold {fi}")
        oof[te] = pte
        thresholds[te] = float(np.median(design["y"][tr]))
        alphas.append(float(a))
    if np.isnan(oof).any():
        raise RuntimeError("missing rest OOF predictions")
    return oof, alphas, thresholds


def main() -> None:
    design = load_design()
    subjects = np.asarray(design["subjects"], dtype=str)
    y = np.asarray(design["y"], dtype=float)

    # Exact-S3 Schaefer-200 rest block is already row-z-scored by load_design().
    oof_exact, alphas_exact, thresholds = rest_oof_for(design["rest_block"], design)
    metrics_exact = metrics_from_oof(oof_exact, y, thresholds)

    exp13 = json.loads((RES / "exp13_results.json").read_text())
    ref13 = {int(r["rep"]): r for r in exp13["models"]["rest_only"]["replicates"]}[REP]
    for key in ["r", "r2", "mae", "hi_lo_formula", "hi_lo_empirical"]:
        if not np.isclose(metrics_exact[key], ref13[key], atol=1e-6, rtol=0):
            raise RuntimeError(
                f"exp13 rest-only rep0 mismatch for {key}: {metrics_exact[key]} vs {ref13[key]}"
            )

    # Experiment 12 public bandpassed rest block aligned to the same 960 rows.
    r13 = json.load(open(os.path.join(EXP13_CACHE, "rest_subjects.json")))
    r12 = json.load(open(os.path.join(EXP12_CACHE, "rest_subjects.json")))
    s13 = [str(s) for s in r13["subjects"]]
    s12 = [str(s) for s in r12["subjects"]]
    pos12 = {s: i for i, s in enumerate(s12)}
    if not all(s in pos12 for s in subjects):
        raise RuntimeError("exp12 rest subjects do not cover the 960 task rows")
    order12 = np.array([pos12[str(s)] for s in subjects], dtype=int)
    X12 = np.array(np.load(os.path.join(EXP12_CACHE, "X_rest_fc.npy"))[order12], dtype=np.float32, copy=True)
    zscore_inplace(X12)
    oof_band, alphas_band, _ = rest_oof_for(X12, design)
    metrics_band = metrics_from_oof(oof_band, y, thresholds)

    exp12 = json.loads((RES / "exp12_results.json").read_text())
    ref12 = {int(r["rep"]): r for r in exp12["models"]["rest_only"]["replicates"]}[REP]
    for key in ["r", "r2", "mae", "hi_lo_formula", "hi_lo_empirical"]:
        if not np.isclose(metrics_band[key], ref12[key], atol=1e-6, rtol=0):
            raise RuntimeError(
                f"exp12 rest-only rep0 mismatch for {key}: {metrics_band[key]} vs {ref12[key]}"
            )

    # Write the two-column CSV in ascending subject ID order.
    order = np.argsort(subjects)
    out_subjects = subjects[order]
    out_score = oof_exact[order]
    RES.mkdir(parents=True, exist_ok=True)
    tmp = OUT_CSV.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Subject", "rest_only_score"])
        for sid, val in zip(out_subjects, out_score):
            w.writerow([sid, f"{float(val):.8f}"])
    os.replace(tmp, OUT_CSV)

    # Read back and sanity check the committed artifact.
    with open(OUT_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [str(r["Subject"]) for r in rows]
    vals = np.asarray([float(r["rest_only_score"]) for r in rows], dtype=float)
    if len(rows) != 960:
        raise RuntimeError(f"expected 960 rows, found {len(rows)}")
    if len(set(ids)) != 960:
        raise RuntimeError(f"expected 960 unique Subject IDs, found {len(set(ids))}")
    if not np.isfinite(vals).all():
        raise RuntimeError("non-finite score value in CSV")
    if ids != sorted(ids):
        raise RuntimeError("CSV rows are not in ascending Subject order")
    task_meta = json.load(open(os.path.join(EXP12_CACHE, "tasks.json")))
    task_all = [str(s) for s in task_meta["all_task_complete_subjects"]]
    if set(ids) != set(str(s) for s in subjects):
        raise RuntimeError("CSV Subject IDs do not match the 960 task-experiment rows")
    if len(set(ids) & set(task_all)) != 960:
        raise RuntimeError("CSV Subject IDs do not join one-to-one with task-complete rows")
    if not np.allclose(vals, out_score, atol=1e-8, rtol=0):
        raise RuntimeError("CSV score values do not match computed OOF score")
    for a in alphas_exact + alphas_band:
        if not np.isfinite(a):
            raise RuntimeError("non-finite alpha")

    corr_scores = pearson(out_score, oof_band[order])
    corr_scores_sorted = pearson(vals, oof_band[order])
    result = {
        "csv": str(OUT_CSV.relative_to(_REPO)),
        "rows": len(rows),
        "unique_subjects": len(set(ids)),
        "nan_scores": int((~np.isfinite(vals)).sum()),
        "join_column": "Subject",
        "task_row_join_matches": 960,
        "row_order": "ascending Subject ID",
        "score_column": "rest_only_score",
        "score_mean": round(float(vals.mean()), 8),
        "score_sd_population": round(float(vals.std(ddof=0)), 8),
        "score_min": round(float(vals.min()), 8),
        "score_max": round(float(vals.max()), 8),
        "exact_s3_rest_only_rep0": metrics_exact,
        "exp12_bandpassed_rest_only_rep0": metrics_band,
        "exact_s3_alphas_fold_order": alphas_exact,
        "exp12_bandpassed_alphas_fold_order": alphas_band,
        "exact_s3_alpha_median": float(np.median(alphas_exact)),
        "exact_s3_alpha_mean": float(np.mean(alphas_exact)),
        "exp12_bandpassed_score_mean": round(float(oof_band.mean()), 8),
        "exp12_bandpassed_score_sd_population": round(float(oof_band.std(ddof=0)), 8),
        "score_correlation_exact_vs_exp12_bandpassed_same_rep0": round(float(corr_scores), 8),
        "score_correlation_readback_check": round(float(corr_scores_sorted), 8),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
