"""Experiment 10 diagnosis of the n=500 vs n=979 WM+relational stack drop.

Checks:
  1. Nested-prefix curve n=500/750/979 for both outer-CV designs (reads result JSONs).
  2. Cohort composition for prefixes and disjoint contiguous row blocks (aggregates only).
  3. Row-wise z-score n-independence and unit-scaling invariance of the ridge pipeline.
  4. Distribution of tuned alpha at n=500/750/979.
  5. 20 random 500-subject subsets of the 979 rel-complete subjects, one subject-unique
     and one family-batch-grouped 10-fold design each (seeds SEED + 1000*k).

No subject IDs are written to the output.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for sub in ["exp10_hcp", "exp9_hcp", "exp8_hcp", "exp7_task"]:
    sys.path.insert(0, str(_REPO / "experiments" / sub))

from exp8_common import SEED, make_subject_folds, metrics_from_oof, summarize_reps  # noqa: E402
from run_model_exp8 import fit_predict_fold, zscore_inplace  # noqa: E402
from exp9_common import load_family_batches, make_family_folds  # noqa: E402
from exp10_common import EXP8_DIR, EXP10_DIR, TASKS  # noqa: E402

RES = _REPO / "experiments" / "results"


def load_stack_data():
    cohort = json.load(open(os.path.join(EXP8_DIR, "cohort.json")))
    rows = cohort["subjects"]
    subjects_all = np.array([r["subject"] for r in rows], dtype=str)
    y_all = np.array([r["y_total"] for r in rows], dtype=np.float64)
    age_all = np.array([r["age"] for r in rows], dtype=np.float64)
    sex_all = np.array([r["sex"] for r in rows], dtype=np.float64)
    ok = np.load(os.path.join(EXP10_DIR, "task_ok.npy")).astype(bool)
    motion = np.load(os.path.join(EXP10_DIR, "motion_tasks.npy")).astype(np.float64)
    X = np.load(os.path.join(EXP10_DIR, "X_tasks_glasser.npy"))
    iw, ir = TASKS.index("wm"), TASKS.index("relational")
    idx = np.where(ok[:, iw] & ok[:, ir])[0]
    subjects = subjects_all[idx]
    y = y_all[idx]
    age = age_all[idx]
    sex = sex_all[idx]
    mw = motion[idx, iw]
    mr = motion[idx, ir]
    raw_wm = np.array(X[idx, iw, :], dtype=np.float32)
    raw_rel = np.array(X[idx, ir, :], dtype=np.float32)
    cov = np.column_stack([age, sex, mw, mr])
    return subjects, y, age, sex, mw, mr, raw_wm, raw_rel, cov


def comp_stats(y, age, sex, mw, mr, raw_wm, raw_rel, start, end):
    sl = slice(start, end)
    yy, aa, ss, mww, mrr = y[sl], age[sl], sex[sl], mw[sl], mr[sl]
    wsd = raw_wm[sl].std(axis=1)
    rsd = raw_rel[sl].std(axis=1)
    return {
        "row_start": int(start),
        "row_end": int(end),
        "n": int(end - start),
        "target_mean": round(float(yy.mean()), 3),
        "target_sd": round(float(yy.std()), 3),
        "age_mean": round(float(aa.mean()), 3),
        "age_sd": round(float(aa.std()), 3),
        "male_fraction": round(float(ss.mean()), 4),
        "motion_wm_mean": round(float(mww.mean()), 5),
        "motion_rel_mean": round(float(mrr.mean()), 5),
        "corr_target_age": round(float(np.corrcoef(yy, aa)[0, 1]), 4),
        "corr_target_motion_wm": round(float(np.corrcoef(yy, mww)[0, 1]), 4),
        "corr_target_motion_rel": round(float(np.corrcoef(yy, mrr)[0, 1]), 4),
        "mean_within_subject_sd_wm": round(float(wsd.mean()), 4),
        "mean_within_subject_sd_rel": round(float(rsd.mean()), 4),
    }


def _result_parts(d):
    if "models" in d:
        m = d["models"]["ridge_concat"]
        return d["meta"], m["summary"], m.get("replicates", [])
    return d["meta"], d["summary"], d.get("replicates", [])


def read_summary(key: str):
    p = RES / f"exp10_{key}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    meta, s, reps = _result_parts(d)
    return {
        "key": key,
        "n": meta["n"],
        "r": s["r"],
        "r2": s["r2"]["median"],
        "mae": s["mae"]["median"],
        "alphas": reps,
        "meta": meta,
    }


def alpha_summary(key: str):
    p = RES / f"exp10_{key}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    _, _, reps_d = _result_parts(d)
    vals = []
    for rep in reps_d:
        vals.extend(float(a) for a in rep.get("alphas", []))
    if not vals:
        return None
    arr = np.array(vals)
    return {
        "key": key,
        "n_alpha_values": int(len(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
        "fraction_at_max_alpha_100000": round(float(np.mean(arr == 100000.0)), 4),
        "fraction_at_alpha_1000": round(float(np.mean(arr == 1000.0)), 4),
        "fraction_at_alpha_100": round(float(np.mean(arr == 100.0)), 4),
        "unique_values": sorted(set(round(float(x), 6) for x in arr)),
    }


def random500(subjects, y, cov, raw_wm, raw_rel, batch_map):
    n = len(y)
    wm_z = raw_wm.copy(); zscore_inplace(wm_z)
    rel_z = raw_rel.copy(); zscore_inplace(rel_z)
    Xz = np.concatenate([wm_z, rel_z], axis=1)
    out = {"subject": [], "family10": []}
    for k in range(20):
        rng = np.random.default_rng(SEED + 1000 * k)
        sel = np.sort(rng.choice(n, size=500, replace=False))
        subject_sel = subjects[sel]
        yy = y[sel]
        cov_sel = cov[sel]
        Xsel = Xz[sel]
        for cv in ["subject", "family10"]:
            if cv == "subject":
                folds = make_subject_folds(500, SEED + 1000 * k, 10)
            else:
                folds = make_family_folds(subject_sel, batch_map, SEED + 1000 * k, 10)
            oof = np.full(500, np.nan)
            thresholds = np.zeros(500)
            alphas = []
            for te in folds:
                mask = np.zeros(500, dtype=bool); mask[te] = True
                tr = np.where(~mask)[0]
                pred, alpha = fit_predict_fold(Xsel, yy, cov_sel, subject_sel, tr, te)
                oof[te] = pred
                thresholds[te] = float(np.median(yy[tr]))
                alphas.append(alpha)
            m = metrics_from_oof(oof, yy, thresholds)
            entry = {
                "draw": k, "seed": int(SEED + 1000 * k), "n": 500,
                "r": round(float(m["r"]), 6), "r2": round(float(m["r2"]), 6),
                "mae": round(float(m["mae"]), 4),
                "hi_lo_formula": round(float(m["hi_lo_formula"]), 4),
                "hi_lo_empirical": round(float(m["hi_lo_empirical"]), 4),
                "within_10": round(float(m["within_10"]), 4),
                "within_15": round(float(m["within_15"]), 4),
                "alphas": [float(a) for a in alphas],
            }
            out[cv].append(entry)
        print(f"random500 draw {k+1}/20 subject={out['subject'][-1]['r']:.4f} family10={out['family10'][-1]['r']:.4f}", flush=True)
    return out


def summarize_random(entries):
    rv = np.array([e["r"] for e in entries], dtype=float)
    r2 = np.array([e["r2"] for e in entries], dtype=float)
    mae = np.array([e["mae"] for e in entries], dtype=float)
    hf = np.array([e["hi_lo_formula"] for e in entries], dtype=float)
    he = np.array([e["hi_lo_empirical"] for e in entries], dtype=float)
    w10 = np.array([e["within_10"] for e in entries], dtype=float)
    w15 = np.array([e["within_15"] for e in entries], dtype=float)
    alphas = [float(a) for e in entries for a in e["alphas"]]
    return {
        "n_draws": len(entries),
        "subset_n": 500,
        "r_median": round(float(np.median(rv)), 6),
        "r_mean": round(float(rv.mean()), 6),
        "r_sd": round(float(rv.std()), 6),
        "r_min": round(float(rv.min()), 6),
        "r_max": round(float(rv.max()), 6),
        "r_percentile_2_5": round(float(np.percentile(rv, 2.5)), 6),
        "r_percentile_97_5": round(float(np.percentile(rv, 97.5)), 6),
        "r2_median": round(float(np.median(r2)), 6),
        "mae_median": round(float(np.median(mae)), 4),
        "hi_lo_formula_median": round(float(np.median(hf)), 4),
        "hi_lo_empirical_median": round(float(np.median(he)), 4),
        "within_10_median": round(float(np.median(w10)), 4),
        "within_15_median": round(float(np.median(w15)), 4),
        "fraction_alphas_at_1000": round(float(np.mean(np.array(alphas) == 1000.0)), 4),
        "fraction_alphas_at_100000": round(float(np.mean(np.array(alphas) == 100000.0)), 4),
        "draws": entries,
    }


def main():
    t0 = time.time()
    subjects, y, age, sex, mw, mr, raw_wm, raw_rel, cov = load_stack_data()
    n = len(y)
    batch_map = load_family_batches()
    out = {
        "meta": {
            "description": "Experiment 10 WM+relational Glasser-360 stack gap diagnosis (n=500 vs n=750 vs n=979)",
            "subset": "all rel-complete cohort subjects in sorted order",
            "n_rel_complete": int(n),
            "no_subject_ids": True,
            "random500_design": (
                "20 draws of 500 subjects without replacement from the 979 rel-complete subjects, sorted after sampling; "
                "each draw gets one subject-unique and one family-batch-grouped 10-fold design with seed SEED + 1000*k; "
                "same pre-registered ridge model as the full-cohort stack (2 blocks concatenated, row z-scored within subject, "
                "inner 4-fold alpha tuning inside each outer-training fold)."
            ),
        },
        "composition": {
            "prefixes": [comp_stats(y, age, sex, mw, mr, raw_wm, raw_rel, 0, k) for k in [500, 750, 979]],
            "blocks": [comp_stats(y, age, sex, mw, mr, raw_wm, raw_rel, a, b) for a, b in [(0, 500), (500, 750), (750, 979), (0, 750)]],
        },
        "prefix_curve": {},
        "alpha_summary": {},
    }

    # Prefix curve from standard ridge result files.
    for cv, keys in {
        "family10": ["stack_wm_rel_glasser_n500_family10", "stack_wm_rel_glasser_n750_family10", "stack_wm_rel_glasser_family10_n979"],
        "subject": ["stack_wm_rel_glasser_n500", "stack_wm_rel_glasser_n750", "stack_wm_rel_glasser_subject_n979"],
    }.items():
        curve = []
        for key in keys:
            s = read_summary(key)
            if s:
                curve.append({"key": key, "n": s["n"], "r_median": s["r"]["median"], "r_ci": [s["r"]["ci95_low"], s["r"]["ci95_high"]], "r2": s["r2"], "mae": s["mae"]})
        out["prefix_curve"][cv] = curve
        for key in keys:
            a = alpha_summary(key)
            if a:
                out["alpha_summary"][key] = a

    # Subject-unique n500/n750 from exp8 references if not in exp10 files.
    exp8 = json.loads((RES / "exp8_results.json").read_text())
    for key in ["stack_task_rel_n500", "stack_task_rel_n750", "stack_task_rel_n979"]:
        if key in exp8["models"]:
            m = exp8["models"][key]
            s = m["summary"]
            nn = m["n"]
            if not any(x["n"] == nn for x in out["prefix_curve"]["subject"]):
                out["prefix_curve"]["subject"].append({
                    "key": f"exp8:{key}", "n": nn, "r_median": s["r"]["median"],
                    "r_ci": [s["r"]["ci95_low"], s["r"]["ci95_high"]],
                    "r2": s["r2"]["median"], "mae": s["mae"]["median"],
                })
            if key == "stack_task_rel_n979":
                vals = [float(a) for rep in m.get("replicates", []) for a in rep.get("alphas", [])]
                if vals:
                    arr = np.array(vals)
                    out["alpha_summary"]["exp8:stack_task_rel_n979"] = {
                        "key": "exp8:stack_task_rel_n979",
                        "n_alpha_values": int(len(arr)),
                        "min": float(arr.min()), "max": float(arr.max()), "median": float(np.median(arr)),
                        "fraction_at_max_alpha_100000": round(float(np.mean(arr == 100000.0)), 4),
                        "fraction_at_alpha_1000": round(float(np.mean(arr == 1000.0)), 4),
                        "fraction_at_alpha_100": round(float(np.mean(arr == 100.0)), 4),
                        "unique_values": sorted(set(round(float(x), 6) for x in arr)),
                    }
    for cv in ["subject", "family10"]:
        out["prefix_curve"][cv] = sorted(out["prefix_curve"][cv], key=lambda x: x["n"])

    # Row-block diagnostics from standard ridge results.
    out["row_blocks"] = {}
    for cv in ["subject", "family10"]:
        items = []
        cv_tag = "_family10" if cv == "family10" else ""
        for a, b in [(500, 750), (750, 979)]:
            key = f"stack_wm_rel_glasser_rows{a}_{b}_n{b-a}{cv_tag}"
            s = read_summary(key)
            if s:
                items.append({"key": key, "n": s["n"], "rows": [a, b], "r_median": s["r"]["median"], "r_ci": [s["r"]["ci95_low"], s["r"]["ci95_high"]], "r2": s["r2"], "mae": s["mae"]})
        out["row_blocks"][cv] = items

    # Row-wise z-score n-independence check.
    inv = {}
    for name, raw in [("wm", raw_wm), ("relational", raw_rel)]:
        full = raw.copy(); zscore_inplace(full)
        for nn in [500, 750]:
            pre = raw[:nn].copy(); zscore_inplace(pre)
            inv[f"{name}_prefix{nn}_max_abs_diff"] = float(np.max(np.abs(pre - full[:nn])))
    out["zscore_n_independence"] = inv

    # Global block unit scaling invariance check on one full subject-unique split (rep 0).
    wm_z = raw_wm.copy(); zscore_inplace(wm_z)
    rel_z = raw_rel.copy(); zscore_inplace(rel_z)
    X_orig = np.concatenate([wm_z, rel_z], axis=1)
    wm_scaled = raw_wm.copy() * 1e6; zscore_inplace(wm_scaled)
    rel_scaled = raw_rel.copy() * 1e6; zscore_inplace(rel_scaled)
    X_scaled = np.concatenate([wm_scaled, rel_scaled], axis=1)
    folds0 = make_subject_folds(n, SEED, 10)
    te = folds0[0]
    mask = np.zeros(n, dtype=bool); mask[te] = True
    tr = np.where(~mask)[0]
    p1, a1 = fit_predict_fold(X_orig, y, cov, subjects, tr, te)
    p2, a2 = fit_predict_fold(X_scaled, y, cov, subjects, tr, te)
    out["unit_scaling_invariance"] = {
        "test": "multiply raw WM and relational features by 1e6 before per-subject row z-score; rep 0 subject-unique fold 0, n=979 Glasser-360",
        "max_abs_prediction_diff": float(np.max(np.abs(p1 - p2))),
        "alpha_original": float(a1),
        "alpha_scaled": float(a2),
        "r_original_fold": round(float(np.corrcoef(p1, y[te])[0, 1]), 6),
        "r_scaled_fold": round(float(np.corrcoef(p2, y[te])[0, 1]), 6),
        "zscore_max_abs_diff": float(np.max(np.abs(X_orig - X_scaled))),
    }

    # Random-500 subsets.
    rnd = random500(subjects, y, cov, raw_wm, raw_rel, batch_map)
    out["random500"] = {
        "subject": summarize_random(rnd["subject"]),
        "family10": summarize_random(rnd["family10"]),
    }
    out["runtime_s"] = round(time.time() - t0, 1)
    RES.mkdir(exist_ok=True)
    p = RES / "exp10_gap_diagnostics.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(p)
    print(f"wrote {p}")
    for cv in ["subject", "family10"]:
        print(cv, "prefix curve:", [(x["n"], x["r_median"]) for x in out["prefix_curve"][cv]])
        print(cv, "random500:", {k: out["random500"][cv][k] for k in ["r_median", "r_mean", "r_sd", "r_min", "r_max", "r_percentile_2_5", "r_percentile_97_5"]})
    print("zscore n independence:", out["zscore_n_independence"])
    print("scaling invariance:", out["unit_scaling_invariance"])


if __name__ == "__main__":
    main()
