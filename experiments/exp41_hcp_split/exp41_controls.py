"""Experiment 41: true split-half reliability and exp37 controls on 960 HCP-YA subjects.

Inputs outside git: ~/hcp_cache/exp41/hcp_runlevel.npz (LR/RL run maps recovered
from combined level-2 FEAT pe1 + res4d at Schaefer-200/1000 and 100/400/600).

Pre-registered: experiments/exp41_hcp_split/KILL_RULE.md (commit ffb0cf97) and
KILL_RULE_ADDENDUM.md (commit aa788830).  Pooled split-half r >= 0.50, pooled CI
lower > 0.30, every task mean r >= 0.50; decoding accuracy >= 0.50 and balanced
>= 0.40; motion mean |r| < 0.50 and motion-adjusted accuracy >= 0.50 and balanced
>= 0.40; all at both Schaefer-200 and Schaefer-1000.  No IQ target is used.

Output: aggregate JSON only at experiments/results/exp41_hcp_split_results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
sys.path.insert(0, str(_REPO / "experiments" / "exp32_external"))
import exp32_hcp_fit as E  # noqa: E402

HOME = Path.home()
CACHE = HOME / "hcp_cache" / "exp41"
RUNLEVEL = CACHE / "hcp_runlevel.npz"
EXTRACT_META = CACHE / "extract_meta.json"
RES = _REPO / "experiments" / "results"
OUT_JSON = RES / "exp41_hcp_split_results.json"

SEED_FOLDS = 20270125
SEED_BOOT = 20270126
OOF_REPS = 5
OOF_FOLDS = 5
RIDGE_ALPHA_MOTION = 1000.0
P_THRESH_SPLIT_MEAN = 0.50
P_THRESH_SPLIT_CI_LO = 0.30
P_THRESH_SPLIT_MIN_TASK = 0.50
P_THRESH_ACC = 0.50
P_THRESH_BAL = 0.40
P_THRESH_MOTION_ABS = 0.50
SCALES = [200, 1000]
TASKS = ["wm", "relational", "social", "motor", "language", "emotion", "gambling"]
N_BOOT = 1000


def pearson(a, b):
    return E.pearson(a, b)


def fisher_mean_r(rs):
    rs = np.asarray(rs, dtype=float)
    rs = np.clip(rs, -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(rs))))


def split_half_from_halves(half_a, half_b, mask, tasks, scale):
    """True split-half: per subject/task Pearson r between independent run maps."""
    per_task = {}
    task_data = []
    for j, task in enumerate(tasks):
        idxs = np.where(mask[:, j])[0]
        zs, rs = [], []
        for i in idxs:
            a = np.asarray(half_a[i, j, :], dtype=np.float64)
            b = np.asarray(half_b[i, j, :], dtype=np.float64)
            if a.std() < 1e-12 or b.std() < 1e-12:
                continue
            r = pearson(a, b)
            if not np.isfinite(r):
                continue
            r = float(np.clip(r, -0.999999, 0.999999))
            rs.append(r)
            zs.append(float(np.arctanh(r)))
        zs = np.asarray(zs, dtype=float)
        rs_a = np.asarray(rs, dtype=float)
        task_data.append((task, idxs, zs, rs_a))
        per_task[task] = {
            "n": int(len(zs)),
            "mean_r": round(fisher_mean_r(rs_a), 6),
            "mean_fisher_z": round(float(zs.mean()), 6) if len(zs) else None,
            "sd_r": round(float(np.std(rs_a, ddof=1)), 6) if len(rs_a) > 1 else None,
            "min_r": round(float(np.min(rs_a)), 6) if len(rs_a) else None,
            "max_r": round(float(np.max(rs_a)), 6) if len(rs_a) else None,
        }

    task_means_z = np.array([float(zs.mean()) for _, _, zs, _ in task_data if len(zs)], dtype=float)
    pooled_z = float(task_means_z.mean())
    pooled_r = float(np.tanh(pooled_z))

    task_means_r = np.array([np.tanh(float(zs.mean())) for _, _, zs, _ in task_data], dtype=float)
    min_task_mean_r = float(task_means_r.min())

    # Bootstrap: resample subjects within each task (task equal weight); seed 20270126.
    rng = np.random.default_rng(SEED_BOOT)
    boot_task_z = np.zeros((N_BOOT, len(task_data)), dtype=float)
    for bi in range(N_BOOT):
        for j, (_, _, zs, _) in enumerate(task_data):
            sample = zs[rng.integers(0, len(zs), size=len(zs))]
            boot_task_z[bi, j] = float(sample.mean())
    boot_task_r = np.tanh(boot_task_z)
    boot_pooled = np.tanh(boot_task_z.mean(axis=1))
    boot_min = boot_task_r.min(axis=1)

    def ci95(arr):
        return [round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)]

    for j, (task, _, _, _) in enumerate(task_data):
        per_task[task]["ci95"] = ci95(boot_task_r[:, j])

    pooled_ci = ci95(boot_pooled)
    min_ci = ci95(boot_min)
    passes = bool(
        pooled_r >= P_THRESH_SPLIT_MEAN
        and pooled_ci[0] > P_THRESH_SPLIT_CI_LO
        and min_task_mean_r >= P_THRESH_SPLIT_MIN_TASK
    )
    return {
        "method": "true split-half between independent LR and RL run maps: Pearson r across parcels per subject/task, Fisher-z mean across subjects, back-transformed; bootstrap 1000 subject resamples within task (seed 20270126)",
        "scale": int(scale),
        "atlas": f"Schaefer-2018 7-network {scale} parcels" + (" (998 populated labels, 533 and 903 missing)" if scale == 1000 else ""),
        "n_parcels": int(half_a.shape[-1]),
        "bootstrap_n": N_BOOT,
        "bootstrap_seed": SEED_BOOT,
        "pooled_mean_r": round(pooled_r, 6),
        "pooled_ci95": pooled_ci,
        "min_task_mean_r": round(min_task_mean_r, 6),
        "min_task_ci95": min_ci,
        "min_task_name": task_data[int(np.argmin(task_means_r))][0],
        "per_task": per_task,
        "thresholds": {
            "pooled_mean_r_min": P_THRESH_SPLIT_MEAN,
            "ci95_lower_min": P_THRESH_SPLIT_CI_LO,
            "every_task_mean_r_min": P_THRESH_SPLIT_MIN_TASK,
        },
        "pass": passes,
    }


def make_rows(rowz, mask, tasks):
    xs, ys, subs = [], [], []
    n, nt, _p = rowz.shape
    for i in range(n):
        for j in range(nt):
            if mask[i, j]:
                xs.append(rowz[i, j, :])
                ys.append(j)
                subs.append(i)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(subs, dtype=np.int64)


def nearest_centroid_folds(X, y, subj, n_subj, n_tasks):
    n_rows = len(y)
    dist_sum = np.zeros((n_rows, n_tasks), dtype=np.float64)
    for rep in range(OOF_REPS):
        folds = E._subject_folds(n_subj, SEED_FOLDS + 1000 * rep, k=OOF_FOLDS)
        for te_subj in folds:
            te_subj = np.asarray(te_subj, dtype=int)
            te_mask = np.isin(subj, te_subj)
            tr_mask = ~te_mask
            Xtr, ytr = X[tr_mask], y[tr_mask]
            Xte = X[te_mask]
            centroids = np.zeros((n_tasks, X.shape[1]), dtype=np.float64)
            present_idx = []
            for j in range(n_tasks):
                m = ytr == j
                if m.any():
                    centroids[j] = Xtr[m].astype(np.float64).mean(axis=0)
                    present_idx.append(j)
            present_idx = np.asarray(present_idx, dtype=int)
            cent = centroids[present_idx]
            Xte64 = Xte.astype(np.float64)
            d2 = np.sum(Xte64 ** 2, axis=1)[:, None] + np.sum(cent ** 2, axis=1)[None, :] - 2.0 * (Xte64 @ cent.T)
            d_full = np.full((len(Xte), n_tasks), np.inf, dtype=np.float64)
            d_full[:, present_idx] = np.sqrt(np.maximum(d2, 0.0))
            dist_sum[np.where(te_mask)[0], :] += d_full
    dist_mean = dist_sum / float(OOF_REPS)
    pred = np.argmin(dist_mean, axis=1)
    acc = float(np.mean(pred == y))
    recalls = []
    for j in range(n_tasks):
        m = y == j
        recalls.append(float(np.mean(pred[m] == j)) if m.any() else float("nan"))
    bal = float(np.nanmean(recalls))
    conf = np.zeros((n_tasks, n_tasks), dtype=np.int64)
    for yt, yp in zip(y, pred):
        conf[int(yt), int(yp)] += 1
    return {
        "n_rows": int(n_rows),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal, 6),
        "per_task_recall": {str(j): round(float(recalls[j]), 6) for j in range(n_tasks)},
        "confusion_matrix": conf.tolist(),
        "pred": pred,
    }


def motion_predictability(rowz, mask, tasks, motion, alpha=RIDGE_ALPHA_MOTION):
    per_task = {}
    rs = []
    for j, task in enumerate(tasks):
        idxs = np.where(mask[:, j])[0]
        n = len(idxs)
        X = np.asarray(rowz[idxs, j, :], dtype=np.float64)
        m = np.asarray(motion[idxs, j], dtype=np.float64)
        if not np.isfinite(m).all():
            good = np.isfinite(m)
            idxs = idxs[good]
            X = X[good]
            m = m[good]
            n = len(idxs)
        mz = (m - m.mean()) / (m.std() if m.std() > 1e-12 else 1.0)
        pred_reps = np.zeros((OOF_REPS, n), dtype=np.float64)
        for rep in range(OOF_REPS):
            folds = E._subject_folds(n, SEED_FOLDS + 1000 * rep, k=OOF_FOLDS)
            for te in folds:
                te = np.asarray(te, dtype=int)
                tr = np.setdiff1d(np.arange(n), te)
                Xtr = X[tr]
                ytr = mz[tr]
                xm = Xtr.mean(axis=0)
                ym = float(ytr.mean())
                Xc = Xtr - xm
                yc = ytr - ym
                C = Xc.T @ Xc
                b = Xc.T @ yc
                lam, V = np.linalg.eigh(C)
                lam = np.maximum(lam, 0.0)
                w = V @ ((V.T @ b) / (lam + alpha))
                pred_reps[rep, te] = ym + (X[te] - xm) @ w
        pred = pred_reps.mean(axis=0)
        r = pearson(mz, pred)
        rs.append(float(r))
        per_task[task] = {
            "n": int(n),
            "oof_r_motion": round(float(r), 6),
            "n_fits": int(OOF_REPS * OOF_FOLDS),
            "alpha": float(alpha),
        }
    rs_a = np.asarray(rs, dtype=float)
    pooled_r = fisher_mean_r(rs_a)
    mean_abs = float(np.mean(np.abs(rs_a)))
    passes = bool(mean_abs < P_THRESH_MOTION_ABS)
    return {
        "method": "per-task within-task z-scored motion predicted from row-z features; ridge fixed alpha 1000, intercept; 5-fold x 5-repeat subject-grouped folds; OOF mean over repeats",
        "alpha": float(alpha),
        "per_task": per_task,
        "pooled_mean_r": round(pooled_r, 6),
        "signed_mean_r": round(float(rs_a.mean()), 6),
        "mean_abs_r": round(mean_abs, 6),
        "threshold_mean_abs_r_max": P_THRESH_MOTION_ABS,
        "pass": passes,
    }


def run_controls(name, rowz, mask, tasks, motion, half_a, half_b, scale, n_subj, runs_per_task):
    t0 = time.time()
    n_tasks = len(tasks)
    sh = split_half_from_halves(half_a, half_b, mask, tasks, scale)
    print(f"[{name} {scale}] split-half pooled r={sh['pooled_mean_r']:.4f} CI={sh['pooled_ci95']} min_task={sh['min_task_mean_r']:.4f} ({sh['min_task_name']}) minCI={sh['min_task_ci95']} pass={sh['pass']}", flush=True)

    X, y, subj = make_rows(rowz, mask, tasks)
    raw = nearest_centroid_folds(X, y, subj, n_subj, n_tasks)
    chance = 1.0 / n_tasks
    pc_pass = bool(raw["accuracy"] >= P_THRESH_ACC and raw["balanced_accuracy"] >= P_THRESH_BAL)
    print(f"[{name} {scale}] task classifier acc={raw['accuracy']:.4f} bal={raw['balanced_accuracy']:.4f} chance={chance:.4f} pass={pc_pass}", flush=True)

    mz_lookup = {}
    for j in range(n_tasks):
        idxs = np.where(mask[:, j])[0]
        vals = np.asarray(motion[idxs, j], dtype=np.float64)
        mu, sd = float(np.nanmean(vals)), float(np.nanstd(vals))
        if not np.isfinite(sd) or sd < 1e-12:
            sd = 1.0
        for i in idxs:
            mz_lookup[(int(i), int(j))] = (float(motion[i, j]) - mu) / sd

    dist_sum = np.zeros((len(y), n_tasks), dtype=np.float64)
    for rep in range(OOF_REPS):
        folds = E._subject_folds(n_subj, SEED_FOLDS + 1000 * rep, k=OOF_FOLDS)
        for te_subj in folds:
            te_subj = np.asarray(te_subj, dtype=int)
            te_rows = np.isin(subj, te_subj)
            tr_rows = ~te_rows
            Xres = np.zeros_like(X, dtype=np.float32)
            tr_idx = np.where(tr_rows)[0]
            te_idx = np.where(te_rows)[0]
            mtr = np.array([mz_lookup[(int(subj[k]), int(y[k]))] for k in tr_idx], dtype=np.float64)
            Dtr = np.column_stack([np.ones(len(tr_idx)), mtr])
            B = np.linalg.lstsq(Dtr, X[tr_idx].astype(np.float64), rcond=None)[0]
            Xres[tr_idx] = (X[tr_idx].astype(np.float64) - Dtr @ B).astype(np.float32)
            mte = np.array([mz_lookup[(int(subj[k]), int(y[k]))] for k in te_idx], dtype=np.float64)
            Dte = np.column_stack([np.ones(len(te_idx)), mte])
            Xres[te_idx] = (X[te_idx].astype(np.float64) - Dte @ B).astype(np.float32)
            centroids = np.zeros((n_tasks, Xres.shape[1]), dtype=np.float64)
            present_idx = []
            for j in range(n_tasks):
                m = tr_rows & (y == j)
                if m.any():
                    centroids[j] = Xres[m].astype(np.float64).mean(axis=0)
                    present_idx.append(j)
            present_idx = np.asarray(present_idx, dtype=int)
            cent = centroids[present_idx]
            te_idx_all = np.where(te_rows)[0]
            Xte64 = Xres[te_idx_all].astype(np.float64)
            d2 = np.sum(Xte64 ** 2, axis=1)[:, None] + np.sum(cent ** 2, axis=1)[None, :] - 2.0 * (Xte64 @ cent.T)
            d_full = np.full((len(te_idx_all), n_tasks), np.inf, dtype=np.float64)
            d_full[:, present_idx] = np.sqrt(np.maximum(d2, 0.0))
            dist_sum[te_idx_all, :] += d_full
    dist_mean = dist_sum / float(OOF_REPS)
    pred_adj = np.argmin(dist_mean, axis=1)
    adj_acc = float(np.mean(pred_adj == y))
    recalls = []
    for j in range(n_tasks):
        m = y == j
        recalls.append(float(np.mean(pred_adj[m] == j)) if m.any() else float("nan"))
    adj_bal = float(np.nanmean(recalls))
    conf_adj = np.zeros((n_tasks, n_tasks), dtype=np.int64)
    for yt, yp in zip(y, pred_adj):
        conf_adj[int(yt), int(yp)] += 1
    adj_pass = bool(adj_acc >= P_THRESH_ACC and adj_bal >= P_THRESH_BAL)
    print(f"[{name} {scale}] motion-adjusted classifier acc={adj_acc:.4f} bal={adj_bal:.4f} pass={adj_pass}", flush=True)

    mp = motion_predictability(rowz, mask, tasks, motion)
    nuis_pass = bool(mp["pass"] and adj_pass)
    print(f"[{name} {scale}] motion predictability mean|r|={mp['mean_abs_r']:.4f} pooled={mp['pooled_mean_r']:.4f} pass={mp['pass']} nuis_pass={nuis_pass} elapsed={time.time()-t0:.1f}s", flush=True)

    return {
        "cohort": name,
        "scale": int(scale),
        "n_subjects": int(n_subj),
        "n_tasks": int(n_tasks),
        "tasks": list(tasks),
        "runs_per_task": runs_per_task,
        "usable_rows": int(len(y)),
        "split_half": sh,
        "positive_control": {
            "method": "nearest-centroid (minimum Euclidean distance to training-fold task mean) on row-z full task features (0.5*(LR+RL)); 5-fold x 5-repeat subject-grouped folds; averaged distances over repeats",
            "n_rows": raw["n_rows"],
            "accuracy": raw["accuracy"],
            "balanced_accuracy": raw["balanced_accuracy"],
            "chance_accuracy": round(chance, 6),
            "chance_ratio": round(float(raw["accuracy"] / chance), 6),
            "per_task_recall": raw["per_task_recall"],
            "confusion_matrix": raw["confusion_matrix"],
            "thresholds": {"accuracy_min": P_THRESH_ACC, "balanced_accuracy_min": P_THRESH_BAL},
            "pass": pc_pass,
        },
        "motion_control": {
            "predictability": mp,
            "motion_adjusted_classifier": {
                "method": "training-fold OLS residualisation of each feature on global intercept + within-task z-scored motion (pooled rows, task mean maps preserved); same nearest-centroid classifier/folds",
                "accuracy": round(adj_acc, 6),
                "balanced_accuracy": round(adj_bal, 6),
                "per_task_recall": {str(j): round(float(recalls[j]), 6) for j in range(n_tasks)},
                "confusion_matrix": conf_adj.tolist(),
                "thresholds": {"accuracy_min": P_THRESH_ACC, "balanced_accuracy_min": P_THRESH_BAL},
                "pass": adj_pass,
            },
            "pass": nuis_pass,
        },
        "pass_split_half": bool(sh["pass"]),
        "pass_positive_control": bool(pc_pass),
        "pass_nuisance_control": bool(nuis_pass),
        "pass_all_three": bool(sh["pass"] and pc_pass and nuis_pass),
        "runtime_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="200,1000")
    args = ap.parse_args()
    scales = [int(x) for x in args.scales.split(",") if x.strip()]
    t0 = time.time()

    feats = np.load(HOME / "hcp_cache" / "exp32" / "hcp_features.npz", allow_pickle=False)
    ref_subjects = [str(s) for s in feats["subjects"]]
    ref_tasks = [str(t) for t in feats["tasks"]]
    d = np.load(RUNLEVEL, allow_pickle=False)
    subjects = [str(s) for s in d["subjects"]]
    tasks = [str(t) for t in d["tasks"]]
    if subjects != ref_subjects or tasks != ref_tasks or len(subjects) != 960:
        raise RuntimeError(f"cohort mismatch vs exp32 cached features: n={len(subjects)} tasks={tasks}")
    motion = np.asarray(d["motion"], dtype=np.float64)
    if motion.shape != (len(subjects), len(tasks)) or not np.isfinite(motion).all():
        raise RuntimeError("bad motion array")
    n_subj = len(subjects)
    mask = np.ones((n_subj, len(tasks)), dtype=bool)

    cohorts = {}
    for scale in scales:
        halves = np.asarray(d[f"half{scale}"], dtype=np.float64)
        if halves.shape[:2] != (n_subj, len(tasks)) or halves.shape[2] != 2:
            raise RuntimeError(f"bad half{scale} shape {halves.shape}")
        half_a = halves[:, :, 0, :]
        half_b = halves[:, :, 1, :]
        full = 0.5 * (half_a + half_b)
        p = full.shape[-1]
        rowz = E.row_z_last(full.reshape(-1, p)).reshape(full.shape)
        res = run_controls(
            "HCP_YA_960", rowz, mask, tasks, motion, half_a, half_b, scale, n_subj,
            "2 independent run maps (RL vs LR) recovered from combined level-2 FE fixed effects pe1 + res4d",
        )
        cohorts[str(scale)] = res

    split_all = all(cohorts[str(s)]["pass_split_half"] for s in scales)
    pc_all = all(cohorts[str(s)]["pass_positive_control"] for s in scales)
    nuis_all = all(cohorts[str(s)]["pass_nuisance_control"] for s in scales)
    gate_pass = bool(split_all and pc_all and nuis_all)
    label = "replication" if gate_pass else "dead end"
    note = (
        "All three controls pass at both atlases; control repair passes. The 0.6802 line is reinstated as a replication "
        "of the Sripada 0.68 precedent (in-cohort HCP Young Adult only), not a record; conditional seven-input stack rerun required."
        if gate_pass else
        "At least one control fails at one or both atlases; the 0.6802 line stays retired as a record attempt; no seven-input stack rerun."
    )
    meta = json.loads(EXTRACT_META.read_text()) if EXTRACT_META.exists() else {}
    out = {
        "experiment": "exp41_hcp_split",
        "dataset": "HCP Young Adult open-access S3 hcp-openaccess/HCP_1200, 960 all-7-task-complete subjects; run-level LR and RL task maps recovered from combined level-2 MSMAll fixed-effects outputs",
        "license": "HCP open access (data use terms); Public Brainmarks family batches (MIT) only if stack is run",
        "record_unchanged": True,
        "record_line": "0.6802 (HCP Young Adult, n = 960, within-cohort seven-input stack)",
        "record_bar_r": 0.68,
        "claim_label": label,
        "claim_note": note,
        "forbidden_claims": ["record", "new record", "beats 0.68", "generalizes beyond HCP Young Adult"],
        "pre_registration": {
            "file": "experiments/exp41_hcp_split/KILL_RULE.md",
            "commit": "ffb0cf97251c5d7be74acd3478a9e5d88bcb82df",
            "addendum_file": "experiments/exp41_hcp_split/KILL_RULE_ADDENDUM.md",
            "addendum_commit": "aa788830596db78e1ab189947fd6dd8b44b01963",
            "registered_before_cohort_extraction": True,
        },
        "protocol": {
            "cohort": "HCP Young Adult 960 task-complete subjects, same rows/order as exp11/exp20/exp32",
            "data_recovery": "FSL fixed effects (mixed_yn=3), design [1,1]: pe1 is the precision-weighted mean across runs; res4d has 2 volumes (per-input residuals y_i - pe1); run_i = pe1 + res_i; design.fsf input order mapped to canonical [RL, LR]; CIFTI time-fastest cortical range read and reshaped (59412, 2)",
            "contrasts": meta.get("contrasts", {}),
            "atlases": "Schaefer-2018 7-network CBIG fslr32k exact labels on 59,412 HCP cortical grayordinates; 200 labels 1..200; 1000 labels 1..1000 excluding 533 and 903 (998 populated)",
            "full_task_feature": "0.5*(run_LR + run_RL), row-z across parcels within subject/task; not the FE-weighted pe1",
            "split_half": "Pearson r across parcels between independent LR and RL runs per subject/task; Fisher-z mean across subjects per task; pooled r = tanh(mean of seven task mean z); bootstrap 1000 subject resamples within task, seed 20270126; per-task, pooled and min-task percentile CIs",
            "outer_folds": {"folds": OOF_FOLDS, "repeats": OOF_REPS, "seed": SEED_FOLDS, "unit": "subject-unique grouped"},
            "positive_control": "nearest-centroid on row-z full task features; averaged distances across 5 repeats",
            "motion_control": "per-task motion predictability ridge alpha 1000 (intercept) with 5-fold x 5-repeat subject-grouped CV; motion-adjusted classifier residualises features on training-fold global intercept + within-task z-scored motion; same folds/classifier",
            "target_iq_used": False,
            "thresholds": {
                "split_half_pooled_mean_r_min": P_THRESH_SPLIT_MEAN,
                "split_half_ci95_lower_min": P_THRESH_SPLIT_CI_LO,
                "split_half_every_task_mean_r_min": P_THRESH_SPLIT_MIN_TASK,
                "positive_control_accuracy_min": P_THRESH_ACC,
                "positive_control_balanced_accuracy_min": P_THRESH_BAL,
                "motion_mean_abs_r_max": P_THRESH_MOTION_ABS,
                "motion_adjusted_accuracy_min": P_THRESH_ACC,
                "motion_adjusted_balanced_accuracy_min": P_THRESH_BAL,
            },
        },
        "extraction": {
            "bytes": meta.get("bytes", {}),
            "qc": meta.get("qc", {}),
            "descriptive_full_unweighted_vs_pe1": meta.get("descriptive_full_unweighted_vs_pe1", {}),
            "raw_files_saved": False,
            "raw_files_deleted_after_parcel_means": True,
        },
        "cohorts": {"HCP_YA_960": cohorts},
        "decision": {
            "control_gate_pass": gate_pass,
            "split_half_pass_both_scales": bool(split_all),
            "positive_control_pass_both_scales": bool(pc_all),
            "nuisance_control_pass_both_scales": bool(nuis_all),
            "gate_rule": "all three controls must pass at both Schaefer-200 and Schaefer-1000",
            "label": label,
            "record_never_assigned": True,
            "record_unchanged": True,
            "bar_r": 0.68,
            "stack_required": gate_pass,
            "stack_ran": False,
            "stack_result": None,
            "note": note,
        },
        "files": {
            "kill_rule": "experiments/exp41_hcp_split/KILL_RULE.md",
            "kill_rule_addendum": "experiments/exp41_hcp_split/KILL_RULE_ADDENDUM.md",
            "script_extract": "experiments/exp41_hcp_split/exp41_extract.py",
            "script_controls": "experiments/exp41_hcp_split/exp41_controls.py",
            "results_json": "experiments/results/exp41_hcp_split_results.json",
            "status_json": "experiments/results/exp41_hcp_split_status.json",
            "report": "docs/exp41-report.md",
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nCONTROL GATE {'PASS' if gate_pass else 'FAIL'} | LABEL {label} | {note}", flush=True)
    print("wrote", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
