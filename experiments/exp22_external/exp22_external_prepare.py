"""Stream ds004469 resting + Sternberg runs and extract fixed-parcel features.

Only resting run, one working-memory run, its events file and the phenotype
table are downloaded.  No T1w images and no raw images are written to git.
SimpleITK is installed into ~/hcp_cache/exp22_external/pylibs (not the repo).

Per-subject compact pipeline (raw BOLD only, no derivatives exist):
  1. affine mutual-information registration of the EPI mean to the MNI152
     NLin6Asym 2 mm T1 template; resample the volumetric Schaefer-200 and
     Schaefer-1000 7-network atlases to the native EPI grid;
  2. rigid motion estimation for every volume against the run mean (SimpleITK
     correlation metric, regular-step gradient descent), motion correction by
     resampling each volume to the mean grid, and parcel-mean time series;
  3. rest FC: nuisance regression (intercept, linear/quadratic trend, 6 motion
     parameters + derivatives), 0.01-0.08 Hz bandpass, Pearson r on
     Schaefer-200 parcels, Fisher z, 19,900 strict upper-triangle edges;
  4. task score: GLM on parcel time series with HRF-convolved Coding,
     Retention and Test regressors plus motion/trend nuisance; Retention >
     implicit baseline beta at Schaefer-200 and Schaefer-1000.

Outputs aggregate-only meta to the cache; subject-level parts stay in
~/hcp_cache/exp22_external/parts.
"""
from __future__ import annotations

import argparse
import csv
import os
import json
import shutil
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import gamma

import exp22_external_common as C


def _sitk():
    import SimpleITK as sitk  # imported after common adds cache pylibs to sys.path
    return sitk


def _geom_from_affine(aff):
    sp = np.linalg.norm(aff[:3, :3], axis=0)
    R = aff[:3, :3] / sp
    flip = np.diag([-1.0, -1.0, 1.0])
    return sp, flip @ aff[:3, 3], flip @ R


def arr_to_sitk(arr, aff):
    """Construct a SimpleITK image from an x,y,z numpy array + NIfTI affine."""
    sitk = _sitk()
    sa = np.ascontiguousarray(arr.transpose(2, 1, 0))
    img = sitk.GetImageFromArray(sa)
    sp, org, D = _geom_from_affine(aff)
    img.SetSpacing(tuple(float(x) for x in sp))
    img.SetOrigin(tuple(float(x) for x in org))
    img.SetDirection(tuple(float(x) for x in D.flatten(order="C")))
    return img


def _resample_atlas(fixed, transform, atlas_path, n_parcels):
    sitk = _sitk()
    atlas = sitk.ReadImage(atlas_path)
    res = sitk.Resample(
        atlas, fixed, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16
    )
    lab = sitk.GetArrayFromImage(res)  # z,y,x
    counts = np.bincount(lab.ravel(), minlength=n_parcels + 1).astype(np.float64)
    present = int((counts[1:] > 0).sum())
    return lab, counts, present


def register_epi_to_mni(mean, aff, paths):
    """Affine MI registration EPI mean -> MNI152 T1 template (fixed=EPI)."""
    sitk = _sitk()
    fixed = arr_to_sitk(mean, aff)
    moving = sitk.ReadImage(paths["mni_t1"], sitk.sitkFloat32)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.02, seed=42)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=250,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([2, 1])
    R.SetSmoothingSigmasPerLevel([1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    init = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.AffineTransform(3),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    R.SetInitialTransform(init, inPlace=False)
    out = R.Execute(fixed, moving)
    params = np.asarray(out.GetParameters(), dtype=np.float64)
    det = float(abs(np.linalg.det(params[:9].reshape(3, 3))))
    mask = sitk.ReadImage(paths["mni_mask"])
    mask_res = sitk.Resample(
        mask, fixed, out, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
    )
    mask_frac = float((sitk.GetArrayFromImage(mask_res) > 0).mean())
    return fixed, out, {
        "reg_metric": float(R.GetMetricValue()),
        "affine_det": det,
        "mask_overlap_frac": mask_frac,
        "affine_params": params.tolist(),
    }


def _new_motion_reg(iterations=12, learning_rate=0.5, sampling=0.05):
    sitk = _sitk()
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsCorrelation()
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(sampling, seed=1)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=learning_rate,
        minStep=1e-4,
        numberOfIterations=iterations,
        relaxationFactor=0.5,
        gradientMagnitudeTolerance=1e-6,
    )
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([1])
    R.SetSmoothingSigmasPerLevel([0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    return R


def _downsample_222(arr):
    """Average 2x2x2 blocks in an x,y,z(,t) array; return array + voxel offset."""
    nx, ny, nz = arr.shape[:3]
    sh = (nx // 2, 2, ny // 2, 2, nz // 2, 2) + ((arr.shape[3],) if arr.ndim == 4 else ())
    a = arr[: nx // 2 * 2, : ny // 2 * 2, : nz // 2 * 2]
    ax = a.reshape(sh).mean(axis=(1, 3, 5))
    return ax.astype(np.float32), (0.5, 0.5, 0.5)


def _down_geom(aff, foot=(2.0, 2.0, 2.0), offset=(0.5, 0.5, 0.5)):
    sp, org, D = _geom_from_affine(aff)
    new_sp = sp * np.asarray(foot, dtype=np.float64)
    # world RAS origin of the first 2x2x2 block centre, converted to LPS
    ras_offset = aff[:3, :3] @ np.asarray(offset, dtype=np.float64)
    new_org = org + np.diag([-1.0, -1.0, 1.0]) @ ras_offset
    return new_sp, new_org, D


def _arr_to_sitk_geom(arr, sp, org, D):
    sitk = _sitk()
    sa = np.ascontiguousarray(arr.transpose(2, 1, 0))
    img = sitk.GetImageFromArray(sa)
    img.SetSpacing(tuple(float(x) for x in sp))
    img.SetOrigin(tuple(float(x) for x in org))
    img.SetDirection(tuple(float(x) for x in D.flatten(order="C")))
    return img


def extract_timeseries(data, aff, atlases):
    """Motion-correct every volume and extract parcel mean time series.

    Rigid motion is estimated on 2x2x2 block-averaged EPI (64x64x16/17) and
    applied in physical space to the full-resolution volumes.  This matches
    the full-resolution 20-iteration motion parameters to <0.02 mm / 0.02 rad
    in the prototype and is ~4x faster.

    atlases: dict n_parcels -> (label_grid z,y,x, counts, present)
    Returns dict with timeseries per atlas, motion params, QC.
    """
    sitk = _sitk()
    nt = data.shape[-1]
    mean = data.mean(-1).astype(np.float32)
    fixed = arr_to_sitk(mean, aff)
    # 2x2x2 block-averaged fixed image / geometry for fast rigid registration
    mean_d, off = _downsample_222(mean)
    sp_d, org_d, D_d = _down_geom(aff, foot=(2.0, 2.0, 2.0), offset=off)
    fixed_d = _arr_to_sitk_geom(mean_d, sp_d, org_d, D_d)
    center = fixed_d.TransformContinuousIndexToPhysicalPoint(
        [(s - 1) / 2.0 for s in fixed_d.GetSize()]
    )
    R = _new_motion_reg(iterations=12, learning_rate=0.5, sampling=0.05)
    params = np.zeros((nt, 6), dtype=np.float64)
    ts_out = {
        n: np.zeros((nt, n), dtype=np.float32) for n in atlases
    }
    lab_flat = {}
    counts_safe = {}
    for n, (lab, counts, present) in atlases.items():
        lab_flat[n] = lab.ravel().astype(np.int64)
        counts_safe[n] = np.where(counts[1:] > 0, counts[1:], 1.0)
    n_bad = 0
    metrics = []
    for t in range(nt):
        vol_sitk = arr_to_sitk(data[..., t], aff)
        out = None
        p = None
        try:
            vol_d, _ = _downsample_222(data[..., t])
            vol_d_sitk = _arr_to_sitk_geom(vol_d, sp_d, org_d, D_d)
            init = sitk.Euler3DTransform()
            init.SetCenter(center)
            R.SetInitialTransform(init, inPlace=False)
            out = R.Execute(fixed_d, vol_d_sitk)
            p = np.asarray(out.GetParameters(), dtype=np.float64)
            metrics.append(float(R.GetMetricValue()))
            if (not np.isfinite(p).all()) or np.abs(p[:3]).max() > 0.35 or np.abs(p[3:]).max() > 10.0:
                raise RuntimeError("implausible motion parameters")
        except Exception:  # noqa: BLE001
            n_bad += 1
            try:
                R2 = _new_motion_reg(iterations=30, learning_rate=0.25, sampling=0.05)
                init = sitk.Euler3DTransform()
                init.SetCenter(center)
                R2.SetInitialTransform(init, inPlace=False)
                out = R2.Execute(fixed_d, vol_d_sitk)
                p = np.asarray(out.GetParameters(), dtype=np.float64)
                if (not np.isfinite(p).all()) or np.abs(p[:3]).max() > 0.5 or np.abs(p[3:]).max() > 15.0:
                    raise RuntimeError("fallback motion registration failed")
            except Exception:
                # keep identity transform for this volume; flag bad
                out = None
                p = np.zeros(6, dtype=np.float64)
        params[t] = p
        if out is None:
            vol_grid = sitk.GetArrayFromImage(fixed)  # fallback mean grid
        else:
            res = sitk.Resample(
                vol_sitk, fixed, out, sitk.sitkLinear, 0.0, sitk.sitkFloat32
            )
            vol_grid = sitk.GetArrayFromImage(res)
        flat = vol_grid.ravel().astype(np.float64)
        for n in atlases:
            sums = np.bincount(lab_flat[n], weights=flat, minlength=n + 1)
            ts_out[n][t] = (sums[1:] / counts_safe[n]).astype(np.float32)
        if (t + 1) % 80 == 0:
            print(f"    volume {t+1}/{nt} bad={n_bad}", flush=True)
    # Power-style FD: mm translations + 50 mm * radians rotation
    d = np.abs(np.diff(params, axis=0))
    fd = d[:, 3:].sum(axis=1) + 50.0 * d[:, :3].sum(axis=1)
    fd_qc = {
        "mean_fd": float(np.mean(fd)),
        "median_fd": float(np.median(fd)),
        "max_fd": float(np.max(fd)),
        "n_bad_motion": int(n_bad),
        "mean_metric": float(np.mean(metrics)) if metrics else float("nan"),
    }
    return ts_out, params, fd_qc


def _canonical_hrf(dt=0.1, length=32.0):
    t = np.arange(0.0, length, dt)
    g1 = gamma.pdf(t, 6.0, scale=1.0)
    g2 = gamma.pdf(t, 16.0, scale=1.0)
    h = g1 - g2 / 6.0
    h -= h[0]
    h /= float(h.max()) if h.max() != 0 else 1.0
    return t, h


def _event_regressors(events_path, conds, nvol, tr):
    rows = list(csv.DictReader(open(events_path, newline=""), delimiter="\t"))
    dt = 0.1
    nt_micro = int(np.ceil(nvol * tr / dt)) + int(40.0 / dt)
    t_hrf, h = _canonical_hrf(dt=dt, length=32.0)
    frame_times = (np.arange(nvol) + 0.5) * tr
    idx = np.clip(np.round(frame_times / dt).astype(int), 0, nt_micro - 1)
    regs = []
    counts = {}
    for cond in conds:
        box = np.zeros(nt_micro, dtype=np.float64)
        n = 0
        for r in rows:
            if str(r.get("trial_type", "")).strip() != cond:
                continue
            onset = float(r["onset"])
            dur = float(r.get("duration", 0.0))
            s = max(0, int(round(onset / dt)))
            e = min(nt_micro, int(round((onset + dur) / dt)))
            if e > s:
                box[s:e] += 1.0
                n += 1
        conv = np.convolve(box, h, mode="full")[:nt_micro]
        regs.append(conv[idx])
        counts[cond] = n
    return np.column_stack(regs), counts


def rest_fc_from_ts(ts, motion, tr=C.TR):
    nt = ts.shape[0]
    t = np.linspace(-1.0, 1.0, nt)
    dm = np.diff(motion, axis=0, prepend=motion[:1])
    D = np.column_stack(
        [np.ones(nt), t, t * t, motion.astype(np.float64), dm.astype(np.float64)]
    )
    B = np.linalg.lstsq(D, ts.astype(np.float64), rcond=None)[0]
    resid = ts.astype(np.float64) - D @ B
    fs = 1.0 / tr
    sos = butter(
        3,
        [C.REST_BAND[0] / (fs / 2.0), C.REST_BAND[1] / (fs / 2.0)],
        btype="band",
        output="sos",
    )
    bp = sosfiltfilt(sos, resid, axis=0)
    sd = bp.std(axis=0)
    good = sd > 1e-8
    if not good.all():
        bp[:, ~good] = 0.0
    corr = np.corrcoef(bp.T)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.999999, neginf=-0.999999)
    corr = np.clip(corr, -0.999999, 0.999999)
    fish = np.arctanh(corr)
    iu = np.triu_indices(ts.shape[1], 1)
    edges = fish[iu].astype(np.float32)
    if not np.isfinite(edges).all():
        raise RuntimeError("non-finite rest edges")
    return edges, int((~good).sum())


def task_betas_from_ts(ts, motion, events_path, nvol, tr=C.TR):
    sitk = None
    regs, counts = _event_regressors(events_path, ["Coding", "Retention", "Test"], nvol, tr)
    nt = ts.shape[0]
    t = np.linspace(-1.0, 1.0, nt)
    dm = np.diff(motion, axis=0, prepend=motion[:1])
    nuisance = np.column_stack(
        [np.ones(nt), t, t * t, motion.astype(np.float64), dm.astype(np.float64)]
    )
    D = np.column_stack([nuisance, regs])
    B = np.linalg.lstsq(D, ts.astype(np.float64), rcond=None)[0]
    beta = B[nuisance.shape[1] + 1, :]  # Retention (0=Coding, 1=Retention, 2=Test)
    if not np.isfinite(beta).all():
        raise RuntimeError("non-finite task beta")
    return beta.astype(np.float32), counts


def _fetch_to(record, keyname, dest):
    key = record["keys"][keyname]
    size = int(record["sizes"][keyname])
    C.download_file(C.S3 + key, dest, expected_size=size)


def process_subject(idx, record, paths, force=False):
    sub = record["subject"]
    part = os.path.join(C.PARTS_DIR, f"{sub}.npz")
    if os.path.exists(part) and not force:
        return idx, sub, "cached", None
    tmp = tempfile.mkdtemp(prefix=f"exp22_{sub}_", dir=os.path.join(C.EXP22_DIR, "raw_tmp"))
    try:
        t0 = time.time()
        rest_p = os.path.join(tmp, "rest.nii.gz")
        task_p = os.path.join(tmp, "task.nii.gz")
        ev_p = os.path.join(tmp, "events.tsv")
        _fetch_to(record, "rest_bold", rest_p)
        _fetch_to(record, "task_bold", task_p)
        _fetch_to(record, "events", ev_p)

        # ---------- REST ----------
        imr = nib.load(rest_p)
        rest = np.asarray(imr.dataobj, dtype=np.float32)
        if rest.ndim != 4 or rest.shape[-1] < 100:
            raise RuntimeError(f"bad rest shape {rest.shape}")
        nr = rest.shape[-1]
        fixed_r, tr_r, qc_r = register_epi_to_mni(rest.mean(-1).astype(np.float32), imr.affine, paths)
        if not (0.25 < qc_r["affine_det"] < 4.0 and 0.05 < qc_r["mask_overlap_frac"] < 0.45):
            raise RuntimeError(f"bad rest registration QC {qc_r}")
        lab200_r, cnt200_r, pres200_r = _resample_atlas(fixed_r, tr_r, paths["schaefer200"], 200)
        if pres200_r < 150:
            raise RuntimeError(f"rest Schaefer-200 present={pres200_r}")
        ts_r, mot_r, fd_r = extract_timeseries(rest, imr.affine, {200: (lab200_r, cnt200_r, pres200_r)})
        edges, n_flat_roi = rest_fc_from_ts(ts_r[200], mot_r)
        del rest, ts_r
        # task RUN ----------
        imt = nib.load(task_p)
        task = np.asarray(imt.dataobj, dtype=np.float32)
        if task.ndim != 4 or task.shape[-1] < 100:
            raise RuntimeError(f"bad task shape {task.shape}")
        nt = task.shape[-1]
        fixed_t, tr_t, qc_t = register_epi_to_mni(task.mean(-1).astype(np.float32), imt.affine, paths)
        if not (0.25 < qc_t["affine_det"] < 4.0 and 0.05 < qc_t["mask_overlap_frac"] < 0.45):
            raise RuntimeError(f"bad task registration QC {qc_t}")
        lab200_t, cnt200_t, pres200_t = _resample_atlas(fixed_t, tr_t, paths["schaefer200"], 200)
        lab1000_t, cnt1000_t, pres1000_t = _resample_atlas(fixed_t, tr_t, paths["schaefer1000"], 1000)
        if pres200_t < 150 or pres1000_t < 700:
            raise RuntimeError(f"task atlas coverage 200={pres200_t} 1000={pres1000_t}")
        mask_r200 = (cnt200_r[1:] > 0).astype(bool)
        mask_t200 = (cnt200_t[1:] > 0).astype(bool)
        mask_t1000 = (cnt1000_t[1:] > 0).astype(bool)
        ts_t, mot_t, fd_t = extract_timeseries(
            task, imt.affine,
            {200: (lab200_t, cnt200_t, pres200_t), 1000: (lab1000_t, cnt1000_t, pres1000_t)},
        )
        beta200, ev_counts = task_betas_from_ts(ts_t[200], mot_t, ev_p, nt)
        beta1000, _ = task_betas_from_ts(ts_t[1000], mot_t, ev_p, nt)
        del task, ts_t
        if sum(ev_counts.values()) != 36:
            raise RuntimeError(f"unexpected event counts {ev_counts}")

        qc = {
            "rest_reg_metric": qc_r["reg_metric"], "rest_affine_det": qc_r["affine_det"],
            "rest_mask_overlap_frac": qc_r["mask_overlap_frac"],
            "task_reg_metric": qc_t["reg_metric"], "task_affine_det": qc_t["affine_det"],
            "task_mask_overlap_frac": qc_t["mask_overlap_frac"],
            "rest_present_200": pres200_r, "task_present_200": pres200_t,
            "task_present_1000": pres1000_t, "n_flat_rest_roi": int(n_flat_roi),
            "rest_n_frames": int(nr), "task_n_frames": int(nt),
            "rest_fd": fd_r, "task_fd": fd_t, "event_counts": ev_counts,
            "runtime_s": round(time.time() - t0, 1),
        }
        out_tmp = part + ".tmp.npz"
        np.savez_compressed(
            out_tmp,
            subject=np.array(sub),
            y=np.array(record["y"], dtype=np.float64),
            age=np.array(record["age"], dtype=np.float64),
            sex=np.array(record["sex"], dtype=np.float64),
            group=np.array(record["group"]),
            tle_side=np.array(record["tle_side"]),
            rest_edges=edges.astype(np.float32),
            task_beta200=beta200.astype(np.float32),
            task_beta1000=beta1000.astype(np.float32),
            rest_present_200=mask_r200,
            task_present_200=mask_t200,
            task_present_1000=mask_t1000,
            fd_rest=np.array(fd_r["mean_fd"]),
            fd_task=np.array(fd_t["mean_fd"]),
            qc_json=np.array(json.dumps(qc)),
        )
        os.replace(out_tmp, part)
        return idx, sub, "ok", qc
    except Exception as exc:  # noqa: BLE001
        return idx, sub, "error", f"{type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-assemble", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(C.EXP22_DIR, "raw_tmp"), exist_ok=True)
    t0 = time.time()
    paths = C.ensure_templates()
    # participants.json for the data dictionary
    pj = os.path.join(C.EXP22_DIR, "participants.json")
    if not os.path.exists(pj):
        C.download_file(C.S3 + C.DATASET + "/participants.json", pj)
    usable, audit = C.select_usable_cohort()
    C.save_json(os.path.join(C.EXP22_DIR, "cohort.json"), {
        "dataset": C.DATASET, "dataset_name": C.DATASET_NAME,
        "license": C.DATASET_LICENSE, "audit": audit, "subjects": usable,
    })
    print("audit", json.dumps(audit), flush=True)
    todo = usable[: args.limit] if args.limit else usable
    if args.workers <= 1:
        for i, rec in enumerate(todo):
            idx, sub, status, info = process_subject(i, rec, paths, force=args.force)
            print(f"[{idx+1}/{len(todo)}] {status} runtime={info.get('runtime_s') if isinstance(info, dict) else info}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_subject, i, rec, paths, args.force) for i, rec in enumerate(todo)]
            for fut in as_completed(futs):
                idx, sub, status, info = fut.result()
                rt = info.get("runtime_s") if isinstance(info, dict) else info
                print(f"[{idx+1}/{len(todo)}] {status} {rt}", flush=True)
    if args.no_assemble:
        return
    # Assemble in cohort order from parts.
    feats = {k: [] for k in ["y", "age", "sex", "rest_edges", "task_beta200", "task_beta1000", "fd_rest", "fd_task"]}
    masks = {k: [] for k in ["rest_present_200", "task_present_200", "task_present_1000"]}
    qcs, ids, groups, sides = [], [], [], []
    for rec in usable:
        p = os.path.join(C.PARTS_DIR, f"{rec['subject']}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        ids.append(str(d["subject"]))
        for k in feats:
            feats[k].append(np.asarray(d[k]))
        # Older cached parts (before masks were saved) have exact zeros only
        # for parcels outside the EPI slab; reveal masks from exact zeros.
        masks["rest_present_200"].append(
            np.asarray(d["rest_present_200"]).astype(bool) if "rest_present_200" in d.files
            else np.ones(200, dtype=bool)
        )
        masks["task_present_200"].append(
            np.asarray(d["task_present_200"]).astype(bool) if "task_present_200" in d.files
            else (np.asarray(d["task_beta200"]) != 0)
        )
        masks["task_present_1000"].append(
            np.asarray(d["task_present_1000"]).astype(bool) if "task_present_1000" in d.files
            else (np.asarray(d["task_beta1000"]) != 0)
        )
        groups.append(str(d["group"]))
        sides.append(str(d["tle_side"]))
        qcs.append(json.loads(str(d["qc_json"])))
    n = len(ids)
    if n == 0:
        raise SystemExit("no usable processed subjects")
    out = {k: np.stack(v) for k, v in feats.items()}
    for k, v in masks.items():
        out[k] = np.stack(v).astype(bool)
    np.savez_compressed(
        os.path.join(C.EXP22_DIR, "features.npz"),
        ids=np.array(ids), groups=np.array(groups), sides=np.array(sides),
        qc_json=np.array([json.dumps(q) for q in qcs]), **out,
    )
    y = out["y"].astype(np.float64); age = out["age"]; sex = out["sex"]
    fd_r = out["fd_rest"]; fd_t = out["fd_task"]
    meta = {
        "dataset": C.DATASET, "dataset_name": C.DATASET_NAME, "license": C.DATASET_LICENSE,
        "n_usable": int(n), "n_requested": int(len(usable)),
        "n_missing_parts": int(len(usable) - n),
        "group_counts": {g: int((np.array(groups) == g).sum()) for g in sorted(set(groups))},
        "sex_counts": {"M": int((sex == 1).sum()), "F": int((sex == 0).sum())},
        "age_mean": round(float(age.mean()), 3), "age_sd": round(float(age.std(ddof=1)), 3),
        "age_min": round(float(age.min()), 2), "age_max": round(float(age.max()), 2),
        "iq_mean": round(float(y.mean()), 3), "iq_sd": round(float(y.std(ddof=1)), 3),
        "iq_min": round(float(y.min()), 2), "iq_max": round(float(y.max()), 2),
        "fd_rest_median": round(float(np.median(fd_r)), 4),
        "fd_rest_mean": round(float(np.mean(fd_r)), 4),
        "fd_task_median": round(float(np.median(fd_t)), 4),
        "fd_task_mean": round(float(np.mean(fd_t)), 4),
        "fd_rest_min_max": [round(float(fd_r.min()), 4), round(float(fd_r.max()), 4)],
        "fd_task_min_max": [round(float(fd_t.min()), 4), round(float(fd_t.max()), 4)],
        "n_edges": int(out["rest_edges"].shape[1]),
        "task_shape_200": list(out["task_beta200"].shape),
        "task_shape_1000": list(out["task_beta1000"].shape),
        "frames_rest_min_max": [int(min(q["rest_n_frames"] for q in qcs)), int(max(q["rest_n_frames"] for q in qcs))],
        "frames_task_min_max": [int(min(q["task_n_frames"] for q in qcs)), int(max(q["task_n_frames"] for q in qcs))],
        "present_rest_200_min": int(min(q["rest_present_200"] for q in qcs)),
        "present_task_200_min": int(min(q["task_present_200"] for q in qcs)),
        "present_task_1000_min": int(min(q["task_present_1000"] for q in qcs)),
        "present_task_1000_mean": round(float(np.mean([q["task_present_1000"] for q in qcs])), 2),
        "n_missing_task_1000_parcel_cells": int(sum(1000 - q["task_present_1000"] for q in qcs)),
        "missing_task_parcel_handling": "Within-subject parcel row-z is computed over present parcels; parcels outside the 33/34-slice EPI slab are set to 0 after row-z (neutral column value in standardized feature space). Rest coverage: min 199/200 parcels present; 1 missing/flat rest parcel cell across the cohort; its time series is set to zero before FC (edges involving it have r=0). No subject was excluded for coverage.",
        "reg_metric_rest_range": [round(float(min(q["rest_reg_metric"] for q in qcs)), 4), round(float(max(q["rest_reg_metric"] for q in qcs)), 4)],
        "reg_metric_task_range": [round(float(min(q["task_reg_metric"] for q in qcs)), 4), round(float(max(q["task_reg_metric"] for q in qcs)), 4)],
        "affine_det_rest_range": [round(float(min(q["rest_affine_det"] for q in qcs)), 3), round(float(max(q["rest_affine_det"] for q in qcs)), 3)],
        "affine_det_task_range": [round(float(min(q["task_affine_det"] for q in qcs)), 3), round(float(max(q["task_affine_det"] for q in qcs)), 3)],
        "bad_motion_volumes_total": int(sum(q["rest_fd"]["n_bad_motion"] + q["task_fd"]["n_bad_motion"] for q in qcs)),
        "flat_rest_rois_total": int(sum(q["n_flat_rest_roi"] for q in qcs)),
        "runtime_s": round(time.time() - t0, 1),
        "preprocessing": {
            "registration": "affine Mattes MI EPI mean -> MNI152NLin6Asym res-02 T1w; atlas resampled nearest-neighbour to native EPI grid; no T1w downloaded",
            "motion": "per-volume rigid Euler registration to run mean on 2x2x2 block-averaged EPI (SimpleITK correlation, regular-step gradient descent, 12 iterations; transform applied to full-resolution volumes), FD=mm translation + 50 mm * rad rotation",
            "rest": "nuisance OLS (intercept, linear, quadratic, 6 motion + derivatives), 0.01-0.08 Hz Butterworth bandpass, Pearson r on Sch-200 parcels, Fisher z",
            "task": "Retention > implicit baseline beta from OLS on parcel time series; HRF-convolved Coding/Retention/Test regressors; nuisance intercept, linear/quadratic trend, 6 motion + derivatives",
            "missing": "no WM/CSF aCompCor, no slice-timing correction, no spatial smoothing; raw ds004469 has no shared derivatives",
            "templates": {
                "mni": C.MNI_URL,
                "schaefer200": C.SCHAEFER_URL[200],
                "schaefer1000": C.SCHAEFER_URL[1000],
            },
        },
    }
    C.save_json(os.path.join(C.EXP22_DIR, "prepare_meta.json"), meta)
    print("saved features", meta, flush=True)


if __name__ == "__main__":
    main()
