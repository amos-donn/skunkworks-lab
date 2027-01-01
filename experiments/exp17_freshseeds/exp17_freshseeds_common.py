"""Shared definitions for Experiment 17: fresh-seed validation of the seven-input stack.

All new files use the ``exp17_freshseeds_*`` prefix.

Question: Experiment 16 found that a nested NNLS stack of the five Schaefer
task scales (100, 200, 400, 600, 1000 parcels) + rest block + 86-contrast
ridge score (7 inputs total, i.e. six task scores plus rest) reached
r = 0.6725 on the 20 original exp13/exp14 split seeds, beating the exp14 stack
(0.6526) with a paired interval excluding zero. This experiment reruns the
full seven-input nested stack on 20 new family-batch-grouped split seeds that
played no part in Experiments 11-16.

Seed sets excluded:
  - original exp11-13/15-16 family10 seeds: 20261231 + 1000*r (r=0..19)
  - exp14 fresh family10 seeds: 20270101 + 1000*r (r=0..19)
New exp17 fresh seeds: 20270103 + 1000*r (r=0..19); all 20 are distinct and
disjoint from both excluded sets.

Same protocol as Experiment 16:
  - Same 960 all-7-task-complete rows, target, covariates (age, sex, seven
    task motions), preprocessing, and inner 4-fold alpha tuning as exp11-16.
  - Five Schaefer task scores rebuilt from exp11 raw matrices; rest block from
    exp8/exp12 Glasser-360 rest FC; 86-contrast score from exp13 Schaefer-1000
    all-contrast matrix.
  - Per outer fold, base scores are inner-OOF predictions on outer-training
    rows and outer-test predictions from fits on the full outer-training fold.
    NNLS (non-negative weights, free intercept) is learned on inner-OOF scores
    inside the outer-training fold only, then applied to outer-test scores.
  - Stack 1 (6 inputs): five scale scores + rest block.
    Stack 2 (7 inputs): five scale scores + rest block + 86-contrast score.
  - Same-fold task baseline: the Schaefer-1000 all-7-task ridge score rebuilt
    from scratch on the same fresh folds (the exp11 baseline recipe; median
    r was 0.6444 on the original seeds).

Aggregate results go into git. Per-subject OOF score arrays for the fold
bootstrap stay in ~/hcp_cache/exp17_freshseeds/oof (outside git); no subject
IDs are stored anywhere.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp16_multiatlas", "exp14_nested", "exp13_contrasts", "exp12_block_stack", "exp11_hcp", "exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp16_multiatlas_common import (  # noqa: E402
    FULL86_SCORE_KEY, MODEL_NAMES, MODEL_SCALES_FULL86_REST, MODEL_SCALES_REST,
    REPS, REST_SCORE_KEY, SCALE_SCORE_KEYS, SCALES, STACK_A_INPUTS,
    STACK_B_INPUTS, fit_gram_single, fit_nnls_stack, load_exp16_design,
    metrics_from_oof, paired_compare, prep_flat, prepare_outer,
    summarize_model,
)
from exp14_nested_common import load_family_batches, make_family_folds  # noqa: E402
from exp8_common import SEED, pearson  # noqa: E402

EXP17_CACHE = os.path.expanduser("~/hcp_cache/exp17_freshseeds")
os.makedirs(EXP17_CACHE, exist_ok=True)
PARTS_DIR = os.path.join(EXP17_CACHE, "parts")
OOF_DIR = os.path.join(EXP17_CACHE, "oof")
os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

FRESH17_SEED_BASE = 20270103
FRESH17_SEEDS = [FRESH17_SEED_BASE + 1000 * r for r in range(REPS)]
ORIGINAL_SEED_BASE = int(SEED)  # 20261231
EXP14_FRESH_SEED_BASE = 20270101
EXP14_FRESH_SEEDS = [EXP14_FRESH_SEED_BASE + 1000 * r for r in range(REPS)]
ORIGINAL_SEEDS = [ORIGINAL_SEED_BASE + 1000 * r for r in range(REPS)]

STACK7 = MODEL_SCALES_FULL86_REST
STACK6 = MODEL_SCALES_REST
BASELINE_KEY = SCALE_SCORE_KEYS[1000]
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 20270103


def build_fresh17_splits(subjects, batch_map):
    """Build 20 fresh family-batch-grouped split designs and prove disjoint seeds."""
    fresh = list(FRESH17_SEEDS)
    if len(set(fresh)) != REPS:
        raise RuntimeError("duplicate fresh17 seeds")
    forbidden = set(ORIGINAL_SEEDS) | set(EXP14_FRESH_SEEDS)
    # Also include any exp14 fresh part seeds present in the local cache.
    p14dir = os.path.expanduser("~/hcp_cache/exp14_nested/parts")
    if os.path.isdir(p14dir):
        for fn in os.listdir(p14dir):
            if fn.startswith("fresh_") and fn.endswith(".json"):
                try:
                    forbidden.add(int(json.loads(Path(p14dir, fn).read_text())["seed"]))
                except Exception:
                    pass
    overlap = set(fresh) & forbidden
    if overlap:
        raise RuntimeError(f"fresh17 seeds overlap excluded seeds: {sorted(overlap)[:5]}")
    splits = [make_family_folds(subjects, batch_map, seed, 10) for seed in fresh]
    seed_check = {
        "fresh17_seed_base": FRESH17_SEED_BASE,
        "fresh17_seeds": fresh,
        "n_fresh_seeds": len(fresh),
        "n_unique": len(set(fresh)),
        "excluded_original_seed_base": ORIGINAL_SEED_BASE,
        "excluded_original_seeds_range": [ORIGINAL_SEEDS[0], ORIGINAL_SEEDS[-1]],
        "excluded_exp14_fresh_seed_base": EXP14_FRESH_SEED_BASE,
        "excluded_exp14_fresh_seeds_range": [EXP14_FRESH_SEEDS[0], EXP14_FRESH_SEEDS[-1]],
        "overlap_with_original": len(set(fresh) & set(ORIGINAL_SEEDS)),
        "overlap_with_exp14_fresh": len(set(fresh) & set(EXP14_FRESH_SEEDS)),
        "overlap_with_all_excluded_known": len(overlap),
    }
    return splits, seed_check


def load_exp17_design_and_splits():
    design = load_exp16_design()
    data = design["data"]
    subjects = data["cohort"]["subjects"]
    batch_map = load_family_batches()
    splits, seed_check = build_fresh17_splits(subjects, batch_map)
    return design, splits, seed_check


def load_exp17_parts():
    parts = []
    for r in range(REPS):
        p = Path(PARTS_DIR) / f"rep{r:02d}.json"
        if not p.exists():
            raise RuntimeError(f"missing exp17 part {p}")
        parts.append(json.loads(p.read_text()))
    parts.sort(key=lambda x: x["rep"])
    return parts


def load_exp16_results():
    p = _REPO / "experiments" / "results" / "exp16_multiatlas_results.json"
    if not p.exists():
        raise RuntimeError(f"missing exp16 results {p}")
    return json.loads(p.read_text())
