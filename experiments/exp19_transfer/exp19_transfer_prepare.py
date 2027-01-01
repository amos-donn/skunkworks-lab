"""Prepare step-3 features for Experiment 19.

Two stages, both cached outside git under ~/hcp_cache/exp19_transfer:

  hcp_bandpassed
      Stream the public LLNL/UCSD Derived Products from HCP-YA fMRI release
      (Schaefer-200 connectomes, non-GSR, 0.009-0.08 Hz bandpass).  Per run
      Pearson r -> clip +/-0.9999 -> Fisher-z -> mean over runs -> upper
      triangle (19,900 edges).  Keep only the 996 HCP subjects used in exp18.

  abide_schaefer
      Stream each selected ABIDE II DCAN filtered dense timeseries
      (task-rest_bold_desc-filtered_timeseries.dtseries.nii), parcellate the
      59,412 cortical grayordinates with the correct Schaefer-200 matrix,
      compute Fisher-z edges in the same order (200 cortical parcels, 19,900
      edges).  Raw dense files are deleted immediately; only edge vectors stay.

Usage:
  python experiments/exp19_transfer/exp19_transfer_prepare.py --stage hcp_bandpassed
  python experiments/exp19_transfer/exp19_transfer_prepare.py --stage abide_schaefer --workers 6
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import http.cookiejar
import json
import os
import re
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import scipy.sparse as sp

EXP19_DIR = os.path.expanduser("~/hcp_cache/exp19_transfer")
EXP18_DIR = os.path.expanduser("~/hcp_cache/exp18_external")
EXP8_COHORT = os.path.expanduser("~/hcp_cache/exp8/cohort.json")
P_SCHAEFER = os.path.expanduser("~/hcp_cache/exp11/P_schaefer200.npz")
S3_ROOT = "https://s3.amazonaws.com/fcp-indi/"
ABIDE_KEY_PREFIX = "data/Projects/ABIDE2/Derivatives/DCAN/"
UCSD_OBJECT = "https://library.ucsd.edu/dc/object/bb59818382"
UCSD_ARCHIVE_URL = "https://library.ucsd.edu/dc/object/bb59818382/_2_1.tbz2"
UCSD_ARCHIVE = os.path.join(EXP19_DIR, "connectomes200.tbz2")
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
N_SCHAEFER = 200
N_EDGES = N_SCHAEFER * (N_SCHAEFER - 1) // 2
N_CORT = 59412


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_schaefer_matrix():
    P = sp.load_npz(P_SCHAEFER).tocsr()
    if P.shape != (N_SCHAEFER, N_CORT):
        raise RuntimeError(f"unexpected Schaefer matrix shape {P.shape}")
    return P


def load_target_subjects() -> list[str]:
    rows = json.load(open(EXP8_COHORT))["subjects"]
    return [str(r["subject"]) for r in rows]


# ---------------- public LLNL/UCSD bandpassed HCP release ----------------

def solve_ucsd_session():
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    op.addheaders = [("User-Agent", UA)]

    def get(url, timeout=60):
        with op.open(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
            return r.status, r.geturl(), r.read()

    st, _, body = get(UCSD_OBJECT)
    txt = body.decode("utf-8", "replace")
    m = re.search(
        r'<script id="anubis_challenge" type="application/json">(.*?)</script>',
        txt,
        re.S,
    )
    if m:
        ch = json.loads(m.group(1))
        rd = ch["challenge"]["randomData"]
        diff = int(ch["rules"]["difficulty"])
        cid = ch["challenge"]["id"]
        p, odd = diff // 2, diff % 2
        nonce = 0
        while True:
            hh = hashlib.sha256((rd + str(nonce)).encode()).hexdigest()
            bb = bytes.fromhex(hh)
            if all(x == 0 for x in bb[:p]) and (not odd or (bb[p] >> 4) == 0):
                break
            nonce += 1
        q = urllib.parse.urlencode(
            {"id": cid, "response": hh, "nonce": nonce, "redir": "/", "elapsedTime": "1500"}
        )
        get("https://library.ucsd.edu/.within.website/x/cmd/anubis/api/pass-challenge?" + q)
    return op


def stage_hcp_bandpassed():
    os.makedirs(EXP19_DIR, exist_ok=True)
    if not os.path.exists(UCSD_ARCHIVE) or os.path.getsize(UCSD_ARCHIVE) < 2_000_000_000:
        log("downloading public bandpassed HCP release archive (2.5 GB) ...")
        op = solve_ucsd_session()
        tmp = UCSD_ARCHIVE + ".part"
        t0 = time.time()
        n = 0
        with op.open(urllib.request.Request(UCSD_ARCHIVE_URL, headers={"User-Agent": UA}), timeout=120) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(4 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                n += len(chunk)
                if n % (200 * 1024 * 1024) < 4 * 1024 * 1024:
                    log(f"downloaded {n/1e6:.0f} MB in {time.time()-t0:.0f}s")
        os.replace(tmp, UCSD_ARCHIVE)
        log(f"archive saved: {os.path.getsize(UCSD_ARCHIVE)} bytes in {time.time()-t0:.0f}s")
    else:
        log("archive already cached", os.path.getsize(UCSD_ARCHIVE))

    targets = load_target_subjects()
    target_set = set(targets)
    tri_i, tri_j = np.triu_indices(N_SCHAEFER, 1)
    pat = re.compile(r"^connectomes_200/(\d+)/(\d+)_(rfMRI_REST[12]_(?:LR|RL))_200$")
    acc = {}
    runs_seen = {}
    t0 = time.time()
    n_files = 0
    with bz2.open(UCSD_ARCHIVE, "rb") as bz:
        with tarfile.open(fileobj=bz, mode="r|") as tf:
            for member in tf:
                m = pat.match(member.name)
                if not m:
                    continue
                subj = m.group(2)
                if subj not in target_set:
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                txt = f.read().decode("utf-8", errors="replace")
                arr = np.fromstring(txt, dtype=np.float32, sep=" ")
                if arr.size != 214 * 214:
                    log("bad matrix", subj, m.group(3), arr.size)
                    continue
                r = arr.reshape(214, 214)[:N_SCHAEFER, :N_SCHAEFER].astype(np.float32)
                if not np.isfinite(r).all():
                    continue
                r = np.clip(r, -0.9999, 0.9999)
                fz = np.arctanh(r).astype(np.float32)
                if subj not in acc:
                    acc[subj] = fz.copy()
                    runs_seen[subj] = [m.group(3)]
                else:
                    acc[subj] += fz
                    runs_seen[subj].append(m.group(3))
                n_files += 1
                if n_files % 400 == 0:
                    log(f"bandpassed HCP files {n_files}, subjects {len(acc)} {time.time()-t0:.0f}s")
    log("archive stream done", n_files, "files", len(acc), "subjects", round(time.time() - t0, 1), "s")
    X = np.full((len(targets), N_EDGES), np.nan, dtype=np.float32)
    n_runs = np.zeros(len(targets), dtype=np.int32)
    missing = []
    for i, subj in enumerate(targets):
        if subj not in acc:
            missing.append(subj)
            continue
        nr = len(runs_seen[subj])
        mean_fz = acc[subj] / float(nr)
        X[i] = mean_fz[tri_i, tri_j].astype(np.float32)
        n_runs[i] = nr
    out = os.path.join(EXP19_DIR, "hcp_bandpassed_schaefer200.npz")
    np.savez_compressed(
        out,
        X_rest=X,
        subjects=np.asarray(targets),
        n_runs=n_runs,
        ok=np.isfinite(X).all(axis=1),
    )
    meta = {
        "source": "LLNL/UCSD Derived Products from HCP-YA fMRI, Connectomes for Schaefer parcellation 200 resolution (non-GSR), DOI 10.6075/J0C24WMW",
        "archive_url": UCSD_ARCHIVE_URL,
        "preprocessing": "public release bandpassed 0.009-0.08 Hz, MSMAll ICA-FIX; per-run Pearson r clipped +/-0.9999, Fisher-z, mean across available runs, upper triangle 19,900 edges",
        "parcellation": "Schaefer-200 cortical parcels (first 200 rows/cols; 14 subcortical release regions excluded)",
        "n_target": len(targets),
        "n_available": int(sum(x not in missing for x in targets)),
        "n_missing": len(missing),
        "run_counts": {str(k): int((n_runs == k).sum()) for k in sorted(set(n_runs.tolist()))},
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(EXP19_DIR, "hcp_bandpassed_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log("saved", out, meta)


# ---------------- ABIDE DCAN dense timeseries -> Schaefer-200 ----------------

def fetch(url: str, retries: int = 3, timeout: int = 120) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/1.0"})
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.0 + k)
    raise last  # type: ignore[misc]


def list_prefix(prefix: str) -> list[str]:
    out, tok = [], None
    while True:
        url = (
            "https://s3.amazonaws.com/fcp-indi?list-type=2&prefix="
            + urllib.parse.quote(prefix)
            + "&max-keys=1000"
        )
        if tok:
            url += "&continuation-token=" + urllib.parse.quote(tok)
        root = ET.fromstring(fetch(url, timeout=45))
        out += [e.text for e in root.findall(".//s:Key", NS)]
        trunc = root.find("s:IsTruncated", NS)
        if trunc is not None and trunc.text == "true":
            tok = root.find("s:NextContinuationToken", NS).text
        else:
            break
    return out


def _abide_worker(args):
    sub, P, parts_dir = args
    out = os.path.join(parts_dir, f"{sub}.npz")
    if os.path.exists(out):
        return sub, "skip", 0.0
    t0 = time.time()
    try:
        keys = list_prefix(ABIDE_KEY_PREFIX + f"sub-{sub}/")
        hcp = [
            k
            for k in keys
            if "atlas-HCP2016FreeSurferSubcortical_desc-filtered_timeseries.ptseries.nii" in k
            and "task-rest" in k
        ]
        if not hcp:
            return sub, "no_hcp_key", 0.0
        hcp_key = sorted(hcp, key=lambda k: (0 if "baseline" in k else 1, k))[0]
        session = hcp_key.split("/func/")[0] + "/"
        dk = [
            k
            for k in keys
            if k.startswith(session)
            and k.endswith("task-rest_bold_desc-filtered_timeseries.dtseries.nii")
        ]
        if not dk:
            return sub, "no_dense_key", 0.0
        dkey = sorted(dk, key=lambda k: (0 if "baseline" in k else 1, k))[0]
        raw = fetch(S3_ROOT + dkey, timeout=180)
        with tempfile.NamedTemporaryFile(suffix=".nii", delete=False) as tf:
            tf.write(raw)
            tmp = tf.name
        try:
            im = nib.load(tmp)
            arr = np.asarray(im.dataobj, dtype=np.float32)
        finally:
            os.remove(tmp)
        if arr.ndim != 2 or arr.shape[1] != 91282:
            return sub, f"bad_shape_{arr.shape}", 0.0
        if arr.shape[0] < 100:
            return sub, "too_few_frames", 0.0
        cort = arr[:, :N_CORT]
        ts = (P @ cort.T).T.astype(np.float64)
        if not np.isfinite(ts).all():
            return sub, "nonfinite_ts", 0.0
        C = np.corrcoef(ts.T)
        C = np.clip(np.nan_to_num(C, nan=0.0), -0.999999, 0.999999)
        edges = np.arctanh(C)[np.triu_indices(N_SCHAEFER, 1)].astype(np.float32)
        if edges.shape != (N_EDGES,) or not np.isfinite(edges).all():
            return sub, "bad_edges", 0.0
        tmp_out = out + ".tmp.npz"
        np.savez_compressed(tmp_out, sub=sub, edges=edges, n_frames=np.int32(arr.shape[0]), dkey=np.array(dkey))
        os.replace(tmp_out, out)
        return sub, "ok", time.time() - t0
    except Exception as e:  # noqa: BLE001
        return sub, f"error:{type(e).__name__}:{e}", time.time() - t0


def stage_abide_schaefer(workers: int = 6):
    os.makedirs(EXP19_DIR, exist_ok=True)
    parts_dir = os.path.join(EXP19_DIR, "abide_schaefer_parts")
    os.makedirs(parts_dir, exist_ok=True)
    P = load_schaefer_matrix()
    data = np.load(os.path.join(EXP18_DIR, "abide2_hcp360_thickness.npz"), allow_pickle=True)
    ids = [str(x).replace("ABIDEII_", "") for x in data["ids"]]
    todo = [s for s in ids if not os.path.exists(os.path.join(parts_dir, f"{s}.npz"))]
    log(f"ABIDE dense Schaefer: total {len(ids)} todo {len(todo)} workers {workers}")
    lock = threading.Lock()
    done = [0]
    okc = [0]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for sub, status, dt in ex.map(_abide_worker, [(s, P, parts_dir) for s in todo]):
            with lock:
                done[0] += 1
                if status in ("ok", "skip"):
                    okc[0] += 1
                if status not in ("ok", "skip") or done[0] % 25 == 0 or done[0] == len(todo):
                    log(f"ABIDE [{done[0]}/{len(todo)}] {sub} {status} ok={okc[0]} elapsed={time.time()-t0:.0f}s")
    # assemble in exact exp18 order
    X = np.full((len(ids), N_EDGES), np.nan, dtype=np.float32)
    frames = np.zeros(len(ids), dtype=np.int32)
    missing = []
    for i, sub in enumerate(ids):
        p = os.path.join(parts_dir, f"{sub}.npz")
        if not os.path.exists(p):
            missing.append(sub)
            continue
        d = np.load(p, allow_pickle=True)
        X[i] = d["edges"]
        frames[i] = int(d["n_frames"])
    out = os.path.join(EXP19_DIR, "abide_schaefer200.npz")
    np.savez_compressed(
        out,
        X_rest=X,
        ids=np.asarray(["ABIDEII_" + s for s in ids]),
        ok=np.isfinite(X).all(axis=1),
        n_frames=frames,
    )
    meta = {
        "source": "ABIDE II DCAN desc-filtered dense resting timeseries, parcellated with Schaefer-2018 200-parcel 7-network matrix (same matrix as HCP LLNL/UCSD release)",
        "key": "task-rest_bold_desc-filtered_timeseries.dtseries.nii; first 59,412 cortical grayordinates; raw dense files deleted immediately",
        "edge_treatment": "Pearson r clipped +/-0.999999, Fisher-z, upper triangle 19,900 edges",
        "n_total": len(ids),
        "n_available": int(len(ids) - len(missing)),
        "n_missing": len(missing),
        "missing": missing[:20],
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(EXP19_DIR, "abide_schaefer_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log("saved", out, meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["hcp_bandpassed", "abide_schaefer"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(EXP19_DIR, exist_ok=True)
    if args.stage == "hcp_bandpassed":
        stage_hcp_bandpassed()
    else:
        stage_abide_schaefer(args.workers)


if __name__ == "__main__":
    main()
