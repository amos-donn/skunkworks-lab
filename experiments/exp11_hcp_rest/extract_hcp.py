#!/usr/bin/env python3
"""Stream HCP-YA resting-state dtseries from S3, extract Glasser-360 netmats.

For each subject:
  - download each of the 4 MSMAll ICA-FIX resting runs to a temp file
  - average the CIFTI time series inside each of the 360 Glasser parcels
  - compute the 360x360 Pearson correlation, Fisher-z transform
  - average Fisher-z across runs, keep the upper triangle (64,620 edges)
  - delete the raw dtseries immediately
  - read the 4 tiny movement summary files
Writes ~/hcp_cache/exp10/netmats/<subj>.npz and appends a line to the log.
Subject matrices and IDs stay under ~/hcp_cache/exp10, outside the repository.
"""
import argparse, os, re, sys, tempfile, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import numpy as np
import nibabel as nib

BUCKET = "hcp-openaccess"
RUNS = ["rfMRI_REST1_LR", "rfMRI_REST1_RL", "rfMRI_REST2_LR", "rfMRI_REST2_RL"]
CACHE = os.path.expanduser("~/hcp_cache/exp10")
LABEL_FILE = os.environ.get("HCP_GLASSER_LABEL", os.path.join(CACHE, "Glasser360.dlabel.nii"))
OUT_DIR = os.path.join(CACHE, "netmats")
TRI_I, TRI_J = np.triu_indices(360, k=1)


def make_s3():
    txt = open(os.path.expanduser("~/hcp-s3.txt")).read()
    ak = re.search(r"Access Key:\s*(\S+)", txt).group(1)
    sk = re.search(r"Secret Access Key:\s*(\S+)", txt).group(1)
    return boto3.client(
        "s3", aws_access_key_id=ak, aws_secret_access_key=sk, region_name="us-east-1"
    )


def load_labels():
    img = nib.load(LABEL_FILE)
    return np.asanyarray(img.dataobj).ravel().astype(int)


def subject_paths(subj):
    paths = []
    for run in RUNS:
        base = f"HCP_1200/{subj}/MNINonLinear/Results/{run}"
        paths.append((
            f"{base}/{run}_Atlas_MSMAll_hp2000_clean.dtseries.nii",
            f"{base}/Movement_RelativeRMS_mean.txt",
            f"{base}/Movement_AbsoluteRMS_mean.txt",
        ))
    return paths


def process_subject(subj, s3, labels):
    out_path = os.path.join(OUT_DIR, f"{subj}.npz")
    if os.path.exists(out_path):
        return subj, "skip", 0.0
    t0 = time.time()
    masks = [labels == p for p in range(1, 361)]
    fisher_runs = []
    rel_rms, abs_rms, used_runs = [], [], []
    tmp_root = os.path.join(CACHE, "tmp")
    os.makedirs(tmp_root, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix=f"hcp_{subj}_", dir=tmp_root)
    try:
        for key, m_rel, m_abs in subject_paths(subj):
            local = os.path.join(tmpdir, "run.dtseries.nii")
            try:
                body = s3.get_object(Bucket=BUCKET, Key=key)["Body"]
                with open(local, "wb") as fh:
                    while True:
                        chunk = body.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
            except Exception as e:
                print(f"[warn] {subj} missing {key}: {type(e).__name__} {e}", flush=True)
                continue
            try:
                img = nib.load(local)
                data = np.asanyarray(img.dataobj)
                cort = data[:, :59412]
                ts = np.empty((cort.shape[0], 360), dtype=np.float32)
                for p, m in enumerate(masks):
                    ts[:, p] = cort[:, m].mean(axis=1)
                ts -= ts.mean(axis=0, keepdims=True)
                ts /= np.maximum(ts.std(axis=0, keepdims=True), 1e-8)
                r = np.corrcoef(ts.T)
                r = np.clip(r, -0.9999, 0.9999)
                fisher_runs.append(np.arctanh(r).astype(np.float32))
                used_runs.append(key.split("/")[-1].split("_")[1] + "_" + key.split("/")[-1].split("_")[2])
            finally:
                del data, img
                if os.path.exists(local):
                    os.remove(local)
            # movement summary files (tiny)
            try:
                rel = float(s3.get_object(Bucket=BUCKET, Key=m_rel)["Body"].read().decode().strip())
                ab = float(s3.get_object(Bucket=BUCKET, Key=m_abs)["Body"].read().decode().strip())
                rel_rms.append(rel); abs_rms.append(ab)
            except Exception:
                pass
        if not fisher_runs:
            return subj, "no_runs", time.time() - t0
        mean_fz = np.mean(np.stack(fisher_runs, axis=0), axis=0)
        edges = mean_fz[TRI_I, TRI_J].astype(np.float32)
        np.savez_compressed(
            out_path,
            edges=edges,
            n_runs=np.int32(len(fisher_runs)),
            rel_rms=np.float32(np.mean(rel_rms) if rel_rms else np.nan),
            abs_rms=np.float32(np.mean(abs_rms) if abs_rms else np.nan),
            rel_rms_runs=np.array(rel_rms, dtype=np.float32),
            runs=",".join(used_runs),
        )
        return subj, f"ok:{len(fisher_runs)}", time.time() - t0
    finally:
        for f in os.listdir(tmpdir):
            os.remove(os.path.join(tmpdir, f))
        os.rmdir(tmpdir)


def worker(chunk, labels, logpath):
    s3 = make_s3()
    for subj in chunk:
        try:
            subj, status, dt = process_subject(subj, s3, labels)
            line = f"{subj}\t{status}\t{dt:.1f}s"
        except Exception:
            line = f"{subj}\terror\t{traceback.format_exc().splitlines()[-1]}"
        with open(logpath, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", required=True, help="file with one subject ID per line")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    subs = [s.strip() for s in open(args.subjects) if s.strip()]
    if args.limit:
        subs = subs[: args.limit]
    os.makedirs(OUT_DIR, exist_ok=True)
    # resume support: skip subjects already saved
    todo = [s for s in subs if not os.path.exists(os.path.join(OUT_DIR, f"{s}.npz"))]
    print(f"total {len(subs)} todo {len(todo)} workers {args.workers}", flush=True)
    labels = load_labels()
    logpath = os.path.join(CACHE, "logs", f"extract_{int(time.time())}.log")
    os.makedirs(os.path.dirname(logpath), exist_ok=True)
    chunks = [todo[i:: args.workers] for i in range(args.workers)]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, c, labels, logpath) for c in chunks if c]
        for f in as_completed(futs):
            f.result()
    print("DONE", logpath, flush=True)


if __name__ == "__main__":
    main()
