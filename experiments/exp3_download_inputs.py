"""Download Experiment 3 extra inputs: ABIDE I FD.1D files and ABIDE II DCAN manifest.

ABIDE I: CPAC framewise displacement ``FD.1D`` for every person in the cached
CC200/CC400 cohort (``ids`` in the base npz), saved as ``<id>.1D``.
ABIDE II: list the public fcp-indi DCAN bucket and save the keys for the
HCP2016 and Gordon2014 filtered time series and the FD 0.5 mm motion masks.

Usage:
  python experiments/exp3_download_inputs.py --base /tmp/abide_exp/cc200_abide962.npz \\
      --fd-dir /tmp/abide_exp/fd_abide1 --manifest /tmp/abide_exp/dcan_manifest_keys.txt
"""
from __future__ import annotations

import argparse
import html
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

S3 = "https://s3.amazonaws.com/fcp-indi/"
FD_KEY = (
    "data/Projects/ABIDE_Initiative/Outputs/cpac/raw_outputs_rerun/"
    "pipeline_abide_rerun/{sub:07d}_session_1/frame_wise_displacement/"
    "_scan_rest_1_rest/FD.1D"
)
DCAN_PREFIX = "data/Projects/ABIDE2/Derivatives/DCAN/"


def fetch(url: str, retries: int = 3, timeout: int = 90) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "skunkworks-lab/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.0 + k)
    raise last  # type: ignore[misc]


def list_keys(prefix: str) -> list[str]:
    keys: list[str] = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = S3 + "?" + urllib.parse.urlencode(params)
        text = fetch(url).decode("utf-8", "replace")
        keys.extend(html.unescape(k) for k in re.findall(r"<Key>(.*?)</Key>", text))
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", text)
        if not m:
            break
        token = html.unescape(m.group(1))
    return keys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/tmp/abide_exp/cc200_abide962.npz")
    ap.add_argument("--fd-dir", default="/tmp/abide_exp/fd_abide1")
    ap.add_argument("--manifest", default="/tmp/abide_exp/dcan_manifest_keys.txt")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-fd", action="store_true")
    args = ap.parse_args()

    if not args.skip_fd:
        os.makedirs(args.fd_dir, exist_ok=True)
        ids = np.load(args.base, allow_pickle=True)["ids"].astype(str)
        todo = [str(fid) for fid in ids if not os.path.exists(os.path.join(args.fd_dir, f"{fid}.1D"))]

        def download_fd(fid: str) -> str | None:
            try:
                sub = int(fid.rsplit("_", 1)[-1])
                data = fetch(S3 + FD_KEY.format(sub=sub))
                out = os.path.join(args.fd_dir, f"{fid}.1D")
                tmp = out + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, out)
                return None
            except Exception as e:  # noqa: BLE001
                return f"{fid}: {e}"

        errors = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for err in ex.map(download_fd, todo):
                if err:
                    errors.append(err)
        print(f"FD files: {len(ids) - len(todo)} already present, {len(todo)} downloaded, errors={len(errors)}")
        if errors:
            raise SystemExit(f"FD download errors, first: {errors[:3]}")

    keys = list_keys(DCAN_PREFIX)
    keep = []
    for k in keys:
        fn = k.rsplit("/", 1)[-1]
        if fn.endswith("task-rest_desc-filtered_motion_mask.mat") and "motion_mask.mat" in fn:
            keep.append(k)
        elif "task-rest" in fn and fn.endswith("atlas-HCP2016FreeSurferSubcortical_desc-filtered_timeseries.ptseries.nii"):
            keep.append(k)
        elif "task-rest" in fn and fn.endswith("atlas-Gordon2014FreeSurferSubcortical_desc-filtered_timeseries.ptseries.nii"):
            keep.append(k)
    keep = sorted(set(keep))
    os.makedirs(os.path.dirname(args.manifest) or ".", exist_ok=True)
    with open(args.manifest, "w") as f:
        f.write("\n".join(keep) + "\n")
    print(f"DCAN listed {len(keys)} keys, kept {len(keep)} HCP2016/Gordon2014/motion keys -> {args.manifest}")


if __name__ == "__main__":
    main()
