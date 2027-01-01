"""Rest FC row-block diagnostics for Experiment 9.

Fits rest FC with the identical pre-registered design on disjoint contiguous
blocks of the sorted cohort to show sample heterogeneity behind the nested
prefix curve (n=300, 500, 750, 996).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
for sub in ["exp8_hcp", "exp7_task", "exp9_hcp"]:
    sys.path.insert(0, os.path.join(_REPO, "experiments", sub))

from exp8_common import SEED, make_subject_folds  # noqa: E402
from run_model_exp8 import run_model  # noqa: E402
from exp9_common import EXP8_DIR, EXP9_DIR  # noqa: E402

RES = os.path.join(_REPO, "experiments", "results")
BLOCKS = [(0, 300), (300, 500), (500, 750), (750, 996)]


def main() -> None:
    cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
    rows = cohort["subjects"]
    subjects = np.array([r["subject"] for r in rows], dtype=str)
    y = np.array([r["y_total"] for r in rows], dtype=np.float64)
    age = np.array([r["age"] for r in rows], dtype=np.float64)
    sex = np.array([r["sex"] for r in rows], dtype=np.float64)
    m_rest = np.array([r["motion_rest"] for r in rows], dtype=np.float64)
    X = np.load(os.path.join(EXP8_DIR, "X_rest_fc.npy"), mmap_mode="r")
    for start, end in BLOCKS:
        n = end - start
        out_path = os.path.join(RES, f"exp9_rest_fc_block{start}_{end}_n{n}.json")
        if os.path.exists(out_path):
            print("exists, skipping", out_path, flush=True)
            continue
        sel = np.arange(start, end)
        blocks = [np.array(X[sel], dtype=np.float32)]
        cov = np.column_stack([age[sel], sex[sel], m_rest[sel]])
        splits = [make_subject_folds(n, SEED + 1000 * rep, 10) for rep in range(20)]
        print(f"rest block rows {start}:{end} n={n} y_mean={y[sel].mean():.2f} y_sd={y[sel].std():.2f}", flush=True)
        r = run_model(
            "rest_fc", blocks, cov, y[sel], subjects[sel], splits, 20,
            log_prefix=f"[rest_block{start}_{end}] ", clear_inputs=True,
        )
        meta = {
            "experiment": "Exp 9 - Rest FC row-block diagnostic",
            "model": "rest_fc",
            "description": f"Rest FC on contiguous cohort rows {start}:{end} (diagnostic for sample heterogeneity)",
            "target": "CogTotalComp_AgeAdj",
            "alpha_tuning": "inner 4-fold subject-unique CV inside each outer-training fold, MSE, alphas 0.01..100000",
            "outer_cv": "subject_unique_10fold",
            "outer_cv_description": "20 random subject-unique 10-fold partitions",
            "seed": SEED,
            "n": n,
            "n_features": 64620,
            "feature_blocks": [64620],
            "covariates": ["age", "sex", "motion_rest"],
            "subset": "rest_block",
            "row_start": start,
            "row_end": end,
            "target_mean": round(float(y[sel].mean()), 4),
            "target_sd": round(float(y[sel].std()), 4),
            "age_mean": round(float(age[sel].mean()), 2),
            "male_fraction": round(float(sex[sel].mean()), 3),
            "motion_rest_mean": round(float(m_rest[sel].mean()), 4),
        }
        out = {"meta": meta, "summary": r["summary"], "replicates": r["replicates"]}
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp, out_path)
        s = r["summary"]
        print(
            f"DONE rest block {start}:{end} n={n}: median r={s['r']['median']:.4f} "
            f"[{s['r']['ci95_low']:.4f}, {s['r']['ci95_high']:.4f}] r2={s['r2']['median']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
