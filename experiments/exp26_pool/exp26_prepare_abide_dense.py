"""Experiment 26: build matched Schaefer-200 resting FC for ABIDE II.

The ABIDE II DCAN filtered dense resting timeseries is streamed for each
subject in the exp18 ABIDE II cohort (n=866 usable rest+thickness subjects).
Only the first 59,412 cortical grayordinates are parcellated with the
Schaefer-2018 200-parcel 7-network matrix (the same atlas as the public
LLNL/UCSD bandpassed HCP-YA release used for the HCP cohort).  Raw dense files
are deleted immediately; only 19,900-edge vectors and frame counts stay in the
cache outside git.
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

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CACHE = os.path.expanduser("~/hcp_cache/exp26")
_ABIDE_PARTS = os.path.expanduser("~/hcp_cache/exp18_external/parts")
_OUT_DIR = os.path.join(_CACHE, "abide_schaefer200_parts")
_P = os.path.join(_CACHE, "P_schaefer200.npz")
S3 = "https://s3.amazonaws.com/fcp-indi/"
DCAN = "data/Projects/ABIDE2/Derivatives/DCAN/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
N_CORT = 59412
N_PARCELS = 200
N_EDGES = N_PARCELS * (N_PARCELS - 1) // 2
MIN_FRAMES = 100
IU = np.triu_indices(N_PARCELS, 1)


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


def process_one(sub: str, P) -> tuple[str, str, float]:
    out = os.path.join(_OUT_DIR, f"{sub}.npz")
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
            im = nib.load(tmp)
            arr = np.asarray(im.dataobj)
            if arr.ndim != 2 or arr.shape[1] != 91282:
                return sub, f"bad_shape_{arr.shape}", time.time() - t0
            n_frames = int(arr.shape[0])
            if n_frames < MIN_FRAMES:
                return sub, f"too_few_frames_{n_frames}", time.time() - t0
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
        edges = np.arctanh(C)[IU].astype(np.float32)
        if edges.shape != (N_EDGES,) or not np.isfinite(edges).all():
            return sub, "bad_edges", time.time() - t0
        tmp_out = out + ".tmp.npz"
        np.savez_compressed(
            tmp_out, sub=sub, edges=edges, n_frames=np.int32(n_frames), key=np.array(dkey)
        )
        os.replace(tmp_out, out)
        return sub, "ok", time.time() - t0
    except Exception as exc:  # noqa: BLE001
        return sub, f"error:{type(exc).__name__}:{exc}", time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--watch-seconds", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(_OUT_DIR, exist_ok=True)
    P = sp.load_npz(_P).tocsr()
    if P.shape != (N_PARCELS, N_CORT):
        raise RuntimeError(f"bad parcel matrix {P.shape}")
    deadline = time.time() + args.watch_seconds if args.watch_seconds > 0 else None
    t0 = time.time()
    done_total = 0
    while True:
        parts = sorted(glob.glob(os.path.join(_ABIDE_PARTS, "*.npz")))
        subs = [os.path.basename(p)[:-4] for p in parts]
        if args.limit:
            subs = subs[: args.limit]
        todo = [s for s in subs if not os.path.exists(os.path.join(_OUT_DIR, f"{s}.npz"))]
        if todo:
            print(f"dense todo {len(todo)} of {len(subs)} workers {args.workers}", flush=True)
            ok = 0
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(process_one, s, P): s for s in todo}
                for i, fut in enumerate(as_completed(futs)):
                    sub, status, dt = fut.result()
                    done_total += 1
                    if status in ("ok", "skip"):
                        ok += 1
                    if status not in ("ok", "skip") or i % 20 == 0 or i + 1 == len(todo):
                        print(
                            f"dense [{i+1}/{len(todo)}] {sub} {status} ok={ok} elapsed={time.time()-t0:.0f}s",
                            flush=True,
                        )
        if deadline is None or time.time() >= deadline:
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
