"""Experiment 31 HCP training side and frozen transfer to ds002785 (AOMIC-PIOP1).

BALSA S3 credentials were not present in this environment.  The public
LLNL/UCSD HCP-YA connectome release only covers Schaefer 100-900 and stores
task-FC edge vectors, so it cannot train models for the saved Schaefer-200/1000
activation-map features.  This script gets the HCP training side from the
public Functional Fusion HCP unrelated-100 task beta release (Zenodo record
16903949; 50 subjects, 24 condition maps across 7 tasks, MNI 2 mm).  Maps are
parcellated with the CBIG Schaefer-2018 7-network MNI152 2 mm atlases at 200
and 1000 parcels.

Stage extract:
  * read each HCPur100 subject zip, average the two run-half beta maps per
    condition, parcellate to Schaefer-200 and Schaefer-1000
  * cache one part per subject under ~/hcp_cache/exp31_hcp/parts
  * assemble target CogTotalComp_AgeAdj, age (band midpoint), sex
Stage fit:
  * fit a task-general ridge model per scale on HCP subject-condition rows
    (row-z features, age/sex covariates, training-fold covariate
    residualisation, inner 4-fold subject-unique alpha tuning)
  * HCP-only OOF scores and NNLS task-only stack weights
  * apply the frozen models to the saved ds002785 features, with no refit and
    no scaling fitted on PIOP1
  * Pearson r vs Raven raw score, subject bootstrap CI, permutation null and
    per-task breakdown

Aggregate results only are written into the repo.  Subject-level features and
IDs stay in ~/hcp_cache outside git.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
sys.path.insert(0, str(_REPO / "experiments" / "exp25_external"))
sys.path.insert(0, str(_HERE / "ref"))

import exp25_external_common as C  # noqa: E402
from exp25_external_models import (  # noqa: E402
    apply_nnls_stack, bootstrap_metrics, fit_nnls_stack, fit_ridge_full,
    predict_ridge, r2_mae,
)

EXP31_DIR = os.path.expanduser("~/hcp_cache/exp31_external")
HCPUR_DIR = os.path.expanduser("~/hcp_cache/exp31_hcpur100")
HCP_DIR = os.path.expanduser("~/hcp_cache/exp31_hcp")
PARTS_DIR = os.path.join(HCP_DIR, "parts")
ATLAS_DIR = os.path.join(HCP_DIR, "atlases")
RESULTS_JSON = _REPO / "experiments" / "results" / "exp31_external_results.json"
for _d in [PARTS_DIR, ATLAS_DIR, os.path.dirname(RESULTS_JSON)]:
    os.makedirs(_d, exist_ok=True)

RESOLUTIONS = [200, 1000]
ZENODO_RECORD = "16903949"
ZENODO_FILE_TMPL = "https://zenodo.org/api/records/16903949/files/HCPur100_sub-{sid}.zip/content"
ATLAS_FILES = {
    n: f"Schaefer2018_{n}Parcels_7Networks_order_FSLMNI152_2mm.nii.gz" for n in RESOLUTIONS
}
ATLAS_URL_TMPL = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
    "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/{fn}"
)
PIOP1_TASKS = ["emomatching", "workingmemory"]
SEED_BOOT = 20270126
SEED_PERM = 20270127
SEED_OOF = 20270125
HCP_RECORD_R = 0.6802
RECORD_BAR_R = 0.68

_ATLAS_CACHE: dict[int, tuple] = {}


def _atlas(n: int):
    if n not in _ATLAS_CACHE:
        fn = os.path.join(ATLAS_DIR, ATLAS_FILES[n])
        if not os.path.exists(fn):
            import urllib.request

            os.makedirs(ATLAS_DIR, exist_ok=True)
            url = ATLAS_URL_TMPL.format(fn=ATLAS_FILES[n])
            urllib.request.urlretrieve(url, fn)
        img = nib.load(fn)
        arr = np.asarray(img.dataobj)
        lab = arr.ravel().astype(np.int32)
        counts = np.bincount(lab, minlength=n + 1)[1:].astype(np.float64)
        if np.any(counts <= 0):
            raise RuntimeError(f"empty atlas parcel at {n}")
        mask = lab > 0
        _ATLAS_CACHE[n] = (lab, counts, mask, np.asarray(img.affine), tuple(img.shape))
    return _ATLAS_CACHE[n]


def _parcelize(beta_flat: np.ndarray, n: int) -> np.ndarray:
    lab, counts, mask, _aff, _shape = _atlas(n)
    if beta_flat.size != lab.size:
        raise RuntimeError(f"beta volume size {beta_flat.size} != atlas size {lab.size}")
    w = beta_flat[mask]
    v = np.bincount(lab[mask], weights=w, minlength=n + 1)[1:] / counts
    return v.astype(np.float32)


def _subject_ids() -> list[str]:
    pt = pd.read_csv(os.path.join(HCPUR_DIR, "participants.tsv"), sep="\t")
    return [str(x).replace("sub-", "") for x in pt["participant_id"]]


def _part_path(sid: str) -> str:
    return os.path.join(PARTS_DIR, f"sub-{sid}.npz")


def _process_subject(sid: str) -> dict:
    out = _part_path(sid)
    if os.path.exists(out):
        return {"sid": sid, "status": "cached"}
    t0 = time.time()
    zp = os.path.join(HCPUR_DIR, f"HCPur100_sub-{sid}.zip")
    if not os.path.exists(zp):
        return {"sid": sid, "status": "error", "error": f"missing zip {zp}"}
    try:
        with zipfile.ZipFile(zp) as z:
            names = z.namelist()
            reg_names = [x for x in names if x.endswith("_reginfo.tsv")]
            if len(reg_names) != 1:
                raise RuntimeError(f"reginfo files {reg_names}")
            reg = pd.read_csv(io.BytesIO(z.read(reg_names[0])), sep="\t")
            reg["reg_id"] = reg["reg_id"].astype(int)
            cond = reg.drop_duplicates("reg_id").sort_values("reg_id").reset_index(drop=True)
            if len(cond) != 24 or cond["reg_id"].tolist() != list(range(1, 25)):
                raise RuntimeError(f"unexpected conditions {len(cond)}")
            beta_names = [x for x in names if x.endswith("_beta.nii")]
            by_reg: dict[int, list[str]] = {}
            import re

            for nm in beta_names:
                m = re.search(r"_reg-(\d+)_beta\.nii$", nm)
                if not m:
                    raise RuntimeError(f"cannot parse beta name {nm}")
                by_reg.setdefault(int(m.group(1)), []).append(nm)
            if set(by_reg) != set(range(1, 25)) or any(len(v) != 2 for v in by_reg.values()):
                raise RuntimeError(f"beta map counts {[(k, len(v)) for k, v in sorted(by_reg.items())]}")
            X = {n: np.zeros((24, n), dtype=np.float32) for n in RESOLUTIONS}
            half_corrs = {n: [] for n in RESOLUTIONS}
            for rid in range(1, 25):
                maps = {n: [] for n in RESOLUTIONS}
                for nm in sorted(by_reg[rid]):
                    img = nib.Nifti1Image.from_bytes(z.read(nm))
                    arr = np.asarray(img.dataobj)
                    for n in RESOLUTIONS:
                        _lab, _counts, _mask, aff, shape = _atlas(n)
                        if tuple(arr.shape) != shape or not np.allclose(img.affine, aff, atol=1e-3):
                            raise RuntimeError(f"grid mismatch {sid} {nm} {arr.shape}")
                        maps[n].append(_parcelize(arr.ravel(), n))
                for n in RESOLUTIONS:
                    a, b = maps[n]
                    X[n][rid - 1] = 0.5 * (a + b)
                    if a.std() > 1e-8 and b.std() > 1e-8:
                        half_corrs[n].append(float(np.corrcoef(a, b)[0, 1]))
            # Seven HCP task contrasts matching the HCP stack contrast definitions.
            idx = {str(c).upper(): i for i, c in enumerate(cond["cond_name"].astype(str))}
            def _mean(keys):
                return np.mean([X[n][idx[k]] for k in keys], axis=0)
            def _diff(pos, neg):
                return _mean(pos) - _mean(neg)
            contrast_names = ["wm", "relational", "social", "motor", "language", "emotion", "gambling"]
            C = {n: np.zeros((7, n), dtype=np.float32) for n in RESOLUTIONS}
            for n in RESOLUTIONS:
                idx = {str(c).upper(): i for i, c in enumerate(cond["cond_name"].astype(str))}
                C[n][0] = _diff(["2BK_BODY", "2BK_FACE", "2BK_PLACE", "2BK_TOOL"], ["0BK_BODY", "0BK_FACE", "0BK_PLACE", "0BK_TOOL"])
                C[n][1] = _diff(["REL"], ["MATCH"])
                C[n][2] = _diff(["TOM"], ["RANDOM"])
                C[n][3] = _diff(["LF", "LH", "RF", "RH", "T"], ["CUE"])
                C[n][4] = _diff(["STORY"], ["MATH"])
                C[n][5] = _diff(["FACES"], ["SHAPES"])
                C[n][6] = _diff(["REWARD"], ["PUNISH"])
            d = {
                "X200": X[200],
                "X1000": X[1000],
                "C200": C[200],
                "C1000": C[1000],
                "contrast_names": np.array(contrast_names, dtype=str),
                "reg_ids": np.arange(1, 25, dtype=np.int32),
                "cond_names": np.array(cond["cond_name"].astype(str).tolist(), dtype=str),
                "task_names": np.array(cond["task_name"].astype(str).tolist(), dtype=str),
                "task_codes": np.array(cond["task_code"].astype(str).tolist(), dtype=str),
                "cond_codes": np.array(cond["cond_code"].astype(str).tolist(), dtype=str),
                "half_corr_200": np.array(half_corrs[200], dtype=np.float32),
                "half_corr_1000": np.array(half_corrs[1000], dtype=np.float32),
                "n_beta_maps": len(beta_names),
            }
            tmp = out + ".tmp.npz"
            np.savez_compressed(tmp, **d)
            os.replace(tmp, out)
            return {
                "sid": sid, "status": "ok", "runtime_s": round(time.time() - t0, 1),
                "half_corr_200": round(float(np.mean(half_corrs[200])), 4),
                "half_corr_1000": round(float(np.mean(half_corrs[1000])), 4),
            }
    except Exception as exc:  # noqa: BLE001
        return {"sid": sid, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def extract(workers: int = 4) -> dict:
    sids = _subject_ids()
    todo = [s for s in sids if not os.path.exists(_part_path(s))]
    print(f"HCPur100 extraction: {len(sids)} subjects, {len(todo)} to process, workers={workers}", flush=True)
    if workers <= 1:
        for i, s in enumerate(todo, 1):
            r = _process_subject(s)
            print(f"PART [{i}/{len(todo)}] {r}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_process_subject, s): s for s in todo}
            done = 0
            for fut in as_completed(futs):
                done += 1
                r = fut.result()
                print(f"PART [{done}/{len(todo)}] {r}", flush=True)
                if r.get("status") == "error":
                    raise RuntimeError(r.get("error"))

    rows = []
    for s in sids:
        p = _part_path(s)
        if not os.path.exists(p):
            raise RuntimeError(f"missing part for {s}")
        rows.append(np.load(p, allow_pickle=False))
    X200 = np.stack([r["X200"] for r in rows]).astype(np.float32)
    X1000 = np.stack([r["X1000"] for r in rows]).astype(np.float32)
    C200 = np.stack([r["C200"] for r in rows]).astype(np.float32)
    C1000 = np.stack([r["C1000"] for r in rows]).astype(np.float32)
    contrast_names = rows[0]["contrast_names"].astype(str)
    cond_names = rows[0]["cond_names"].astype(str)
    task_names = rows[0]["task_names"].astype(str)
    task_codes = rows[0]["task_codes"].astype(str)
    cond_codes = rows[0]["cond_codes"].astype(str)
    for r in rows[1:]:
        for k in ["cond_names", "task_names", "task_codes", "cond_codes"]:
            if list(r[k].astype(str)) != list(rows[0][k].astype(str)):
                raise RuntimeError(f"condition order mismatch {k}")

    b = pd.read_csv(os.path.join(HCPUR_DIR, "unrestricted_HCP_behavioral.csv"), low_memory=False)
    b["sid"] = b["Subject"].astype(str).str.strip().str.replace("sub-", "", regex=False)
    bm = b.drop_duplicates("sid").set_index("sid")
    import exp26_common as EC

    y, age, sex = [], [], []
    for s in sids:
        if s not in bm.index:
            raise RuntimeError(f"no behavioral row for {s}")
        row = bm.loc[s]
        y.append(float(row["CogTotalComp_AgeAdj"]))
        age.append(float(EC.parse_age_band(str(row["Age"]))))
        g = str(row["Gender"]).strip().upper()
        if g not in {"M", "F"}:
            raise RuntimeError(f"bad sex {g}")
        sex.append(1.0 if g == "M" else 0.0)
    y = np.asarray(y, dtype=np.float64)
    age = np.asarray(age, dtype=np.float64)
    sex = np.asarray(sex, dtype=np.float64)
    if not (np.isfinite(y).all() and np.isfinite(age).all() and np.isfinite(sex).all()):
        raise RuntimeError("missing HCP behavioral value")
    out = os.path.join(HCP_DIR, "hcp_features.npz")
    np.savez_compressed(
        out,
        subjects=np.asarray(sids),
        X200=X200, X1000=X1000, C200=C200, C1000=C1000,
        y=y, age=age, sex=sex,
        contrast_names=contrast_names, cond_names=cond_names, task_names=task_names,
        task_codes=task_codes, cond_codes=cond_codes,
        half_corr_200=np.asarray([float(np.mean(r["half_corr_200"])) for r in rows], dtype=np.float32),
        half_corr_1000=np.asarray([float(np.mean(r["half_corr_1000"])) for r in rows], dtype=np.float32),
    )
    meta = {
        "n_subjects": int(len(sids)),
        "n_conditions": int(cond_names.size),
        "n_tasks": int(len(set(task_names.tolist()))),
        "tasks": sorted(set(task_names.tolist())),
        "conditions": cond_names.tolist(),
        "contrasts": contrast_names.tolist(),
        "target_col": "CogTotalComp_AgeAdj",
        "target_mean": round(float(y.mean()), 4),
        "target_sd": round(float(y.std(ddof=0)), 4),
        "age_mean": round(float(age.mean()), 4),
        "age_sd": round(float(age.std(ddof=0)), 4),
        "sex_male_n": int((sex == 1).sum()),
        "sex_female_n": int((sex == 0).sum()),
        "half_corr_mean_200": round(float(np.mean([float(np.mean(r["half_corr_200"])) for r in rows])), 4),
        "half_corr_mean_1000": round(float(np.mean([float(np.mean(r["half_corr_1000"])) for r in rows])), 4),
        "feature_source": "Functional Fusion HCP unrelated-100 task betas (Zenodo 16903949), MNI 2mm, CBIG Schaefer-2018 MNI152 2mm atlases",
        "raw_zips": "cached in ~/hcp_cache/exp31_hcpur100, not in git",
        "features_file": out,
    }
    with open(os.path.join(HCP_DIR, "hcp_extract_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print("HCP ASSEMBLED", json.dumps({k: meta[k] for k in ["n_subjects", "n_conditions", "n_tasks", "target_mean", "target_sd", "age_mean", "age_sd", "sex_male_n", "sex_female_n", "half_corr_mean_200", "half_corr_mean_1000"]}), flush=True)
    return meta


def _row_z_last(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = ((X - mu) / sd).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite row-z features")
    return out


def _subject_folds(n: int, seed: int, k: int = 5) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = [np.sort(perm[i::k]) for i in range(k)]
    if any(len(f) == 0 for f in folds):
        raise RuntimeError("empty fold")
    return folds


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_prediction(y: np.ndarray, p: np.ndarray, n_boot: int, n_perm: int) -> dict:
    bm = bootstrap_metrics(y, p, n_boot=n_boot, seed=SEED_BOOT)
    r_obs = float(bm["r"])
    rng = np.random.default_rng(SEED_PERM)
    rs = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        rs[k] = _pearson(rng.permutation(y), p)
    n_abs_ge = int(np.sum(np.abs(rs) >= abs(r_obs)))
    n_pos_ge = int(np.sum(rs >= r_obs))
    return {
        "n": int(bm["n"]),
        "r": bm["r"],
        "r_ci95": [bm["bootstrap"]["r"]["ci95_low"], bm["bootstrap"]["r"]["ci95_high"]],
        "pred_mean": bm["pred_mean"],
        "pred_sd": bm["pred_sd"],
        "target_mean": bm["target_mean"],
        "target_sd": bm["target_sd"],
        "metric_note": "Pearson r is the transfer statistic. Predictions are on the HCP CogTotalComp_AgeAdj scale, so r2/MAE against Raven raw points are not interpretable and are omitted.",
        "bootstrap": {
            "n_boot": bm["bootstrap"]["n_boot"],
            "seed": bm["bootstrap"]["seed"],
            "r": bm["bootstrap"]["r"],
        },
        "permutation_null": {
            "n_perm": int(n_perm),
            "seed": int(SEED_PERM),
            "r_mean": round(float(rs.mean()), 6),
            "r_sd": round(float(rs.std(ddof=0)), 6),
            "r_q025": round(float(np.percentile(rs, 2.5)), 6),
            "r_q975": round(float(np.percentile(rs, 97.5)), 6),
            "r_q95": round(float(np.percentile(rs, 95)), 6),
            "n_abs_ge_obs": n_abs_ge,
            "p_two_sided": round(float((1 + n_abs_ge) / (n_perm + 1)), 6),
            "p_one_sided_positive": round(float((1 + n_pos_ge) / (n_perm + 1)), 6),
        },
    }


def fit(workers: int = 4, oof_reps: int = 5, n_boot: int = 1000, n_perm: int = 1000) -> dict:
    t0 = time.time()
    hcp = np.load(os.path.join(HCP_DIR, "hcp_features.npz"), allow_pickle=False)
    Xh = {n: _row_z_last(hcp[f"C{n}"]) for n in RESOLUTIONS}
    y_h = np.asarray(hcp["y"], dtype=np.float64)
    cov_h = np.column_stack([hcp["age"].astype(np.float64), hcp["sex"].astype(np.float64)])
    n_subj, n_contrasts, _ = Xh[200].shape
    if Xh[1000].shape[:2] != (n_subj, n_contrasts):
        raise RuntimeError("HCP scale shape mismatch")
    groups_rows = np.repeat(np.arange(n_subj), n_contrasts)
    y_rows = np.repeat(y_h, n_contrasts)
    cov_rows = np.repeat(cov_h, n_contrasts, axis=0)

    full_models = {}
    hcp_fit = {}
    for n in RESOLUTIONS:
        Xrows = np.ascontiguousarray(Xh[n].reshape(-1, n), dtype=np.float32)
        ts = time.time()
        m = fit_ridge_full(Xrows, y_rows, cov_rows, inner_groups=groups_rows)
        full_models[n] = m
        hcp_fit[f"task{n}"] = {
            "n_train_rows": int(m["n_train"]),
            "n_parcels": int(n),
            "alpha": float(m["alpha"]),
            "inner_r": round(float(m["inner_r"]), 6),
            "fit_runtime_s": round(float(time.time() - ts), 1),
        }
        print(f"FULL HCP task{n}: alpha={m['alpha']} inner_r={m['inner_r']:.4f} {time.time()-ts:.1f}s", flush=True)

    # HCP-only OOF scores for the task-only NNLS stack (subject-unique folds).
    oof = {n: np.zeros((oof_reps, n_subj), dtype=np.float64) for n in RESOLUTIONS}
    oof_alpha = {n: [] for n in RESOLUTIONS}
    for rep in range(oof_reps):
        folds = _subject_folds(n_subj, SEED_OOF + 1000 * rep, k=5)
        for te in folds:
            tr = np.setdiff1d(np.arange(n_subj), te)
            for n in RESOLUTIONS:
                Xtr = np.ascontiguousarray(Xh[n][tr].reshape(-1, n), dtype=np.float32)
                Xte = np.ascontiguousarray(Xh[n][te].reshape(-1, n), dtype=np.float32)
                ytr = np.repeat(y_h[tr], n_contrasts)
                ctr = np.repeat(cov_h[tr], n_contrasts, axis=0)
                cte = np.repeat(cov_h[te], n_contrasts, axis=0)
                gtr = np.repeat(tr, n_contrasts)
                mi = fit_ridge_full(Xtr, ytr, ctr, inner_groups=gtr)
                oof_alpha[n].append(float(mi["alpha"]))
                pred = predict_ridge(mi, Xte, cte).reshape(len(te), n_contrasts)
                oof[n][rep, te] = pred.mean(axis=1)
        print(f"HCP OOF rep {rep+1}/{oof_reps} elapsed {time.time()-t0:.1f}s", flush=True)

    oof_mean = {n: oof[n].mean(axis=0) for n in RESOLUTIONS}
    w_stack, b_stack = fit_nnls_stack(np.column_stack([oof_mean[200], oof_mean[1000]]), y_h)
    p_stack_oof = apply_nnls_stack(np.column_stack([oof_mean[200], oof_mean[1000]]), w_stack, b_stack)
    hcp_diag = {
        "oof_reps": int(oof_reps),
        "oof_folds": 5,
        "oof_seed": int(SEED_OOF),
        "task200_oof_r": round(_pearson(y_h, oof_mean[200]), 6),
        "task1000_oof_r": round(_pearson(y_h, oof_mean[1000]), 6),
        "task_only_stack_oof_r": round(_pearson(y_h, p_stack_oof), 6),
        "stack_weights": {
            "w_task200": round(float(w_stack[0]), 6),
            "w_task1000": round(float(w_stack[1]), 6),
            "intercept": round(float(b_stack), 6),
        },
        "alpha_counts": {
            f"task{n}": {str(float(a)): int(oof_alpha[n].count(a)) for a in sorted(set(oof_alpha[n]))}
            for n in RESOLUTIONS
        },
        "note": "OOF used only for HCP-side stack weights and fit diagnostics; transfer predictions use the full-HCP frozen ridge models.",
    }

    # Apply frozen models to saved ds002785 features. No PIOP1 fit or scaling.
    f = np.load(os.path.join(EXP31_DIR, "features.npz"), allow_pickle=False)
    y = np.asarray(f["y"], dtype=np.float64)
    age = np.asarray(f["age"], dtype=np.float64)
    sex = np.asarray(f["sex"], dtype=np.float64)
    demo_complete = np.asarray(f["demo_complete"], dtype=bool)
    age_mean_hcp = float(np.mean(hcp["age"].astype(np.float64)))
    sex_mean_hcp = float(np.mean(hcp["sex"].astype(np.float64)))
    cov_p = np.column_stack([age, sex]).copy()
    n_missing_age = int(np.isnan(cov_p[:, 0]).sum())
    n_missing_sex = int(np.isnan(cov_p[:, 1]).sum())
    cov_p[np.isnan(cov_p[:, 0]), 0] = age_mean_hcp
    cov_p[np.isnan(cov_p[:, 1]), 1] = sex_mean_hcp
    if not np.isfinite(cov_p).all():
        raise RuntimeError("covariates still non-finite after HCP-mean imputation")

    pred = {m: {} for m in ["task200", "task1000", "task_only_stack"]}
    for j, task in enumerate(PIOP1_TASKS):
        X200 = _row_z_last(f["task200"][:, j, :])
        X1000 = _row_z_last(f["task1000"][:, j, :])
        p200 = predict_ridge(full_models[200], X200, cov_p)
        p1000 = predict_ridge(full_models[1000], X1000, cov_p)
        pstack = apply_nnls_stack(np.column_stack([p200, p1000]), w_stack, b_stack)
        pred["task200"][task] = p200
        pred["task1000"][task] = p1000
        pred["task_only_stack"][task] = pstack
    for m in pred:
        pred[m]["task_score_mean"] = np.mean([pred[m][t] for t in PIOP1_TASKS], axis=0)

    labels = {
        "task200": "HCP-frozen Schaefer-200 task-general score (2 PIOP1 tasks averaged)",
        "task1000": "HCP-frozen Schaefer-1000 task-general score (2 PIOP1 tasks averaged; pre-specified primary)",
        "task_only_stack": "Task-only NNLS stack of Schaefer-200 and Schaefer-1000 HCP-frozen scores",
    }
    models = {}
    for m in ["task200", "task1000", "task_only_stack"]:
        models[m] = {
            "label": labels[m],
            "task_score_mean": evaluate_prediction(y, pred[m]["task_score_mean"], n_boot, n_perm),
            "per_task": {
                t: evaluate_prediction(y, pred[m][t], n_boot, n_perm) for t in PIOP1_TASKS
            },
        }

    prim = models["task1000"]["task_score_mean"]
    ci_low, ci_high = prim["r_ci95"]
    if ci_low <= 0.0 <= ci_high:
        verdict = "dead end"
        verdict_rule = "primary bootstrap 95% CI includes zero"
    elif prim["r"] > RECORD_BAR_R:
        verdict = "above the bar"
        verdict_rule = "primary r > 0.68 with bootstrap 95% CI above zero; still not an IQ record"
    else:
        verdict = "tie or replication"
        verdict_rule = "primary r <= 0.68 with bootstrap 95% CI above zero"
    verdict_text = {
        "dead end": "DEAD END: the pre-specified Schaefer-1000 HCP-to-PIOP1 transfer test has a bootstrap 95% CI that includes zero.",
        "above the bar": "ALIVE: the pre-specified Schaefer-1000 HCP-to-PIOP1 transfer test clears the r = 0.68 bar with a bootstrap 95% CI above zero (still not an IQ record).",
        "tie or replication": "ALIVE: the pre-specified Schaefer-1000 HCP-to-PIOP1 transfer test is above zero (bootstrap 95% CI excludes zero) but does not clear the r = 0.68 bar.",
    }[verdict]

    out = {
        "experiment": "exp31_external",
        "dataset": "ds002785",
        "dataset_name": "AOMIC-PIOP1",
        "license": "CC0",
        "target": "Raven's Standard Progressive Matrices raw score (raven_score; named intelligence total, not full-scale IQ)",
        "claim_label": "external transfer test on Raven's Standard Progressive Matrices raw score (raven_score); named intelligence measure, never an IQ record",
        "record_unchanged": True,
        "record_line": "0.6802 (HCP Young Adult, n = 960, within-cohort seven-input stack)",
        "record_bar_r": RECORD_BAR_R,
        "n_transfer": int(len(y)),
        "n_demo_complete": int(demo_complete.sum()),
        "n_demo_missing": int((~demo_complete).sum()),
        "imputation": {
            "rule": "missing PIOP1 age/sex replaced with HCP training mean covariate profile before frozen model application",
            "hcp_age_mean": round(age_mean_hcp, 4),
            "hcp_sex_mean": round(sex_mean_hcp, 4),
            "n_missing_age": n_missing_age,
            "n_missing_sex": n_missing_sex,
        },
        "primary_model": "task1000",
        "primary_verdict": verdict,
        "primary_verdict_rule": verdict_rule,
        "line_of_work": {"state": "alive" if verdict != "dead end" else "dead end", "sentence": verdict_text},
        "models": models,
        "hcp_training": {
            "source": "Functional Fusion HCP unrelated-100 task beta release, Zenodo record 16903949 (public; README/dataset_description CC0)",
            "reason_not_s3": "No BALSA S3 credentials were present in this environment; hcp-openaccess.s3.amazonaws.com returns 403 to unsigned requests.",
            "reason_not_llnl": "LLNL/UCSD Derived Products from HCP-YA fMRI release (DOI 10.6075/J0C24WMW) covers Schaefer 100-900 only (no Schaefer-1000) and stores task-FC connectome edge vectors, which cannot be applied to the saved PIOP1 Schaefer-200/1000 activation maps. The task-timeseries/connectome archive cannot yield 1000-parcel activation features.",
            "n_subjects": int(n_subj),
            "n_contrasts_per_subject": int(n_contrasts),
            "n_training_rows": int(n_subj * n_contrasts),
            "contrast_names": hcp["contrast_names"].astype(str).tolist(),
            "n_tasks": int(len(set(hcp["task_names"].astype(str).tolist()))),
            "contrasts_note": "7 HCP task contrasts computed from 24 condition beta maps (two run halves averaged per condition) using the HCP stack contrast definitions: wm 2BK-0BK, relational REL-MATCH, social TOM-RANDOM, motor AVG-CUE, language STORY-MATH, emotion FACES-SHAPES, gambling REWARD-PUNISH",
            "feature_parcellation": "CBIG Schaefer-2018 7-network MNI152 2mm atlases, parcel means from MNI 2mm beta maps (volume Schaefer atlas applied to saved surface Schaefer parcel features by matching parcel label order; a recipe deviation)",
            "covariates": ["age (HCP band midpoint)", "sex"],
            "covariate_limit": "HCPur100 release has no task-motion regressors, so task motion (mean FD) could not be a covariate in the HCP fit.",
            "target_col": "CogTotalComp_AgeAdj",
            "target_mean": round(float(y_h.mean()), 4),
            "target_sd": round(float(y_h.std(ddof=0)), 4),
            "age_mean": round(age_mean_hcp, 4),
            "sex_male_fraction": round(float(np.mean(hcp["sex"].astype(np.float64))), 4),
            "subsample_note": "Full available public HCP task release used (50 subjects, 350 subject-contrast rows per scale); no 400-subject subsample was possible because this public release has only 50 subjects.",
            "ridge_recipe": "row-z feature block; training-fold covariate residualisation; training standardisation; linear ridge; inner 4-fold subject-unique alpha tuning; covariate add-back",
            "model_fits": hcp_fit,
            "oof_diagnostics": hcp_diag,
        },
        "protocol": {
            "no_refit_no_piop1_scaling": True,
            "piop1_operation": "within-subject row-z of each saved task activation vector only (no cohort mean/SD, alpha, calibration or weights fitted on PIOP1)",
            "stack": "NNLS weights and intercept fitted on HCP-only OOF base scores; frozen for PIOP1",
            "bootstrap": {"n_boot": int(n_boot), "seed": int(SEED_BOOT), "unit": "subject resample"},
            "permutation_null": {"n_perm": int(n_perm), "seed": int(SEED_PERM), "scheme": "labels permuted, same predictions"},
        },
        "deviation_notes": [
            "BALSA S3 task activation maps at surface fsaverage5/fs_LR32k were not available (no credentials).",
            "Public LLNL/UCSD connectome archive lacks Schaefer-1000 and holds task-FC edge vectors, not activation maps; it could not train the requested 200/1000 activation models.",
            "HCP training used 50 unrelated HCP subjects with volume MNI Schaefer-200/1000 parcel means, 24 condition betas across 7 tasks, age+sex covariates only; the saved PIOP1 features are surface fsaverage5 Schaefer parcel activation maps. This is a recipe deviation, not the original 960-subject surface HCP stack.",
        ],
        "runtime_s": round(float(time.time() - t0), 1),
    }
    with open(RESULTS_JSON, "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print("RESULTS", json.dumps({
        "primary": {"r": prim["r"], "ci": prim["r_ci95"], "p_perm": prim["permutation_null"]["p_two_sided"]},
        "task200": {"r": models["task200"]["task_score_mean"]["r"], "ci": models["task200"]["task_score_mean"]["r_ci95"]},
        "stack": {"r": models["task_only_stack"]["task_score_mean"]["r"], "ci": models["task_only_stack"]["task_score_mean"]["r_ci95"]},
        "verdict": verdict,
        "stack_weights": hcp_diag["stack_weights"],
        "hcp_oof": {k: hcp_diag[k] for k in ["task200_oof_r", "task1000_oof_r", "task_only_stack_oof_r"]},
    }), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "fit", "all"], default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--oof-reps", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=1000)
    args = ap.parse_args()
    if args.stage in {"extract", "all"}:
        extract(workers=args.workers)
    if args.stage in {"fit", "all"}:
        fit(workers=args.workers, oof_reps=args.oof_reps, n_boot=args.n_boot, n_perm=args.n_perm)


if __name__ == "__main__":
    main()
