"""Experiment 26: ABIDE II matched Schaefer-100 resting FC (companion script).

Streams the same DCAN dense resting timeseries used for Schaefer-200 and
parcellates with Schaefer-2018 100-parcel 7-network atlas.  Raw dense files
are deleted immediately; only 4,950-edge vectors stay outside git.
"""
from __future__ import annotations

import argparse
import glob
import os
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import scipy.sparse as sp

CACHE = os.path.expanduser("~/hcp_cache/exp26")
PARTS = os.path.expanduser("~/hcp_cache/exp18_external/parts")
S3 = "https://s3.amazonaws.com/fcp-indi/"
DCAN = "data/Projects/ABIDE2/Derivatives/DCAN/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
N_CORT = 59412


def fetch(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/1.0"})
    return urllib.request.urlopen(req, timeout=timeout).read()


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


def process_one(sub: str, scale: int, P, out_dir: str, iu, n_edges: int):
    out = os.path.join(out_dir, f"{sub}.npz")
    if os.path.exists(out):
        return sub, "skip", 0.0
    t0 = time.time()
    try:
        keys = list_prefix(DCAN + f"sub-{sub}/")
        dk = [k for k in keys if k.endswith("task-rest_bold_desc-filtered_timeseries.dtseries.nii")]
        if not dk:
            return sub, "no_dense_key", time.time() - t0
        dkey = sorted(dk, key=lambda k: (0 if "baseline" in k else 1, k))[0]
        with tempfile.NamedTemporaryFile(suffix=".nii", delete=False) as tf:
            tmp = tf.name
        try:
            with urllib.request.urlopen(
                urllib.request.Request(S3 + dkey, headers={"User-Agent": "skunkworks-lab/1.0"}),
                timeout=300,
            ) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            arr = np.asarray(nib.load(tmp).dataobj)
            if arr.ndim != 2 or arr.shape[1] != 91282 or arr.shape[0] < 100:
                return sub, f"bad_shape_{arr.shape}", time.time() - t0
            n_frames = int(arr.shape[0])
            cort = np.asarray(arr[:, :N_CORT], dtype=np.float32)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
        ts = (P @ cort.T).T.astype(np.float64)
        if not np.isfinite(ts).all():
            return sub, "nonfinite_ts", time.time() - t0
        C = np.corrcoef(ts.T)
        C = np.clip(np.nan_to_num(C, nan=0.0), -0.999999, 0.999999)
        edges = np.arctanh(C)[iu].astype(np.float32)
        if edges.shape != (n_edges,) or not np.isfinite(edges).all():
            return sub, "bad_edges", time.time() - t0
        tmp_out = out + ".tmp.npz"
        np.savez_compressed(tmp_out, sub=sub, edges=edges, n_frames=np.int32(n_frames), key=np.array(dkey))
        os.replace(tmp_out, out)
        return sub, "ok", time.time() - t0
    except Exception as exc:  # noqa: BLE001
        return sub, f"error:{type(exc).__name__}:{exc}", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=100)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    scale = int(args.scale)
    n_edges = scale * (scale - 1) // 2
    iu = np.triu_indices(scale, 1)
    P = sp.load_npz(os.path.join(CACHE, f"P_schaefer{scale}.npz")).tocsr()
    out_dir = os.path.join(CACHE, f"abide_schaefer{scale}_parts")
    os.makedirs(out_dir, exist_ok=True)
    subs = [os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(PARTS, "*.npz")))]
    todo = [s for s in subs if not os.path.exists(os.path.join(out_dir, f"{s}.npz"))]
    print(f"scale {scale}: total {len(subs)} todo {len(todo)} workers {args.workers}", flush=True)
    t0 = time.time()
    ok = 0
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, s, scale, P, out_dir, iu, n_edges): s for s in todo}
        for i, fut in enumerate(as_completed(futs)):
            sub, status, dt = fut.result()
            if status in ("ok", "skip"):
                ok += 1
            elif status != "no_dense_key":
                errors.append((sub, status))
            if status != "ok" or i % 25 == 0 or i + 1 == len(todo):
                print(f"scale {scale} [{i+1}/{len(todo)}] {sub} {status} ok={ok} elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"scale {scale} DONE ok={ok} errors={len(errors)} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
