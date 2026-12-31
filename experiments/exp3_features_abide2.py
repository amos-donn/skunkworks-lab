"""Build Experiment 3 denoising variants for ABIDE II on two DCAN atlases.

Atlas 1: HCP2016FreeSurferSubcortical (379 ROIs -> 71,631 edges)
Atlas 2: Gordon2014FreeSurferSubcortical (352 ROIs -> 61,776 edges)

For the 866-person ABIDE II cohort used in Experiment 2, downloads the filtered
ROI time series and DCAN motion mask, builds raw Fisher-z, Ledoit-Wolf
covariance shrinkage, partial correlation and FD > 0.5 mm motion-scrubbed
edges, and measures split-half reliability for every variant on both atlases.
Also measures test-retest reliability on the 18 DCAN subjects with two complete
sessions (baseline and follow-up) using both atlases.

Usage:
  python experiments/exp3_features_abide2.py --out /tmp/abide_exp/exp3
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import scipy.io as sio

from exp3_features_common import (
    make_scrub_mask,
    pearson,
    raw_edges,
    shrink_and_partial_edges,
    split_half_reliability_all,
)

S3 = "https://s3.amazonaws.com/fcp-indi/"
FILES = collections.defaultdict(lambda: collections.defaultdict(dict))


def fetch(key: str, retries: int = 3) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(S3 + key, headers={"User-Agent": "skunkworks-lab/1.0"})
            return urllib.request.urlopen(req, timeout=90).read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.0 + k)
    raise last  # type: ignore[misc]


def num(v):
    while isinstance(v, np.ndarray) and v.size == 1:
        v = v.ravel()[0]
    return float(v)


def motion_keep_from_mask(mat_bytes: bytes) -> np.ndarray:
    """Return a 0/1 vector: 0 = keep, 1 = remove at FD > 0.5 mm."""
    with tempfile.NamedTemporaryFile(suffix=".mat") as f:
        f.write(mat_bytes)
        f.flush()
        m = sio.loadmat(f.name)["motion_data"]
    for rec in m[0]:
        r = rec[0] if isinstance(rec, np.ndarray) and rec.dtype.names else rec
        if abs(num(r["FD_threshold"]) - 0.5) < 1e-6:
            fr = np.asarray(r["frame_removal"])
            while fr.dtype == object and fr.size == 1:
                fr = np.asarray(fr.ravel()[0])
            return np.asarray(fr, dtype=np.float64).ravel()
    raise RuntimeError("no FD 0.5 record in motion mask")


def read_nifti_bytes(raw: bytes):
    with tempfile.NamedTemporaryFile(suffix=".nii") as f:
        f.write(raw)
        f.flush()
        img = nib.load(f.name)
        return np.asarray(img.dataobj, dtype=np.float32)


def session_features(sub: str, ses: str):
    ent = FILES[sub][ses]
    hcp_ts = read_nifti_bytes(fetch(ent["hcp"]))
    gor_ts = read_nifti_bytes(fetch(ent["gordon"]))
    rem = motion_keep_from_mask(fetch(ent["motion"]))
    if hcp_ts.ndim != 2 or gor_ts.ndim != 2:
        raise RuntimeError("bad timeseries shape")
    n = min(hcp_ts.shape[0], gor_ts.shape[0], len(rem))
    hcp_ts = hcp_ts[:n]
    gor_ts = gor_ts[:n]
    keep = make_scrub_mask(rem[:n], n)
    h_shrink, h_partial = shrink_and_partial_edges(hcp_ts)
    g_raw = raw_edges(gor_ts)
    g_shrink, g_partial = shrink_and_partial_edges(gor_ts)
    return {
        "hcp_shrink": h_shrink,
        "hcp_partial": h_partial,
        "hcp_scrub": raw_edges(hcp_ts[keep]),
        "gordon_raw": g_raw,
        "gordon_shrink": g_shrink,
        "gordon_partial": g_partial,
        "gordon_scrub": raw_edges(gor_ts[keep]),
        "hcp_ts": hcp_ts,
        "gordon_ts": gor_ts,
        "keep": keep,
        "n_frames": n,
        "n_keep": int(keep.sum()),
        "n_keep_raw": int((rem[:n] <= 0.5).sum()),
    }


def worker_cohort(idx: int, sub: str, ses: str):
    try:
        res = session_features(sub, ses)
        rel = {
            "hcp": split_half_reliability_all(res["hcp_ts"], res["keep"]),
            "gordon": split_half_reliability_all(res["gordon_ts"], res["keep"]),
        }
        keep_edges = {
            k: res[k]
            for k in (
                "hcp_shrink", "hcp_partial", "hcp_scrub",
                "gordon_raw", "gordon_shrink", "gordon_partial", "gordon_scrub",
            )
        }
        return idx, keep_edges, rel, int(res["n_keep_raw"]), None
    except Exception as e:  # noqa: BLE001
        return idx, None, None, 0, f"{sub}/{ses}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/tmp/abide_exp/abide2_hcp379.npz")
    ap.add_argument("--manifest", default="/tmp/abide_exp/dcan_manifest_keys.txt")
    ap.add_argument("--out", default="/tmp/abide_exp/exp3")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    keys = open(args.manifest).read().splitlines()
    for k in keys:
        parts = k.split("/")
        sub = parts[5].replace("sub-", "")
        ses = parts[6]
        fn = parts[-1]
        if "atlas-HCP2016" in fn and "task-rest" in fn:
            FILES[sub][ses]["hcp"] = k
        elif "atlas-Gordon2014" in fn and "task-rest" in fn:
            FILES[sub][ses]["gordon"] = k
        elif "task-rest_desc-filtered_motion_mask.mat" in fn:
            FILES[sub][ses]["motion"] = k

    def rank(s):
        return (0 if "baseline" in s else 1, s)

    base = np.load(args.base, allow_pickle=True)
    ids = base["ids"].astype(str)
    subs = [x.replace("ABIDEII_", "") for x in ids]
    n = len(subs)
    choices = {}
    for sub in subs:
        sessions = sorted([s for s in FILES[sub] if "hcp" in FILES[sub][s]], key=rank)
        if not sessions:
            raise SystemExit(f"no HCP session for {sub}")
        ses = sessions[0]
        for typ in ("hcp", "gordon", "motion"):
            if typ not in FILES[sub][ses]:
                raise SystemExit(f"missing {typ} for {sub}/{ses}")
        choices[sub] = ses

    shapes = {
        "hcp_shrink": (n, 379 * 378 // 2),
        "hcp_partial": (n, 379 * 378 // 2),
        "hcp_scrub": (n, 379 * 378 // 2),
        "gordon_raw": (n, 352 * 351 // 2),
        "gordon_shrink": (n, 352 * 351 // 2),
        "gordon_partial": (n, 352 * 351 // 2),
        "gordon_scrub": (n, 352 * 351 // 2),
    }
    mats = {
        k: np.lib.format.open_memmap(
            os.path.join(args.out, f"abide2_{k}.npy"), mode="w+", dtype=np.float32, shape=sh
        )
        for k, sh in shapes.items()
    }

    rel = {
        "hcp": {v: [] for v in ["raw_fisher", "cov_shrinkage", "partial_corr", "motion_scrub"]},
        "gordon": {v: [] for v in ["raw_fisher", "cov_shrinkage", "partial_corr", "motion_scrub"]},
    }
    errors = []
    n_keep_min = 10**9
    n_keep_bad = 0
    done = 0
    def args_iter():
        for i, sub in enumerate(subs):
            yield i, sub, choices[sub]

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for idx, edges, rels, n_keep, err in ex.map(lambda a: worker_cohort(*a), args_iter()):
            done += 1
            if err:
                errors.append(err)
            else:
                for k in mats:
                    mats[k][idx] = edges[k]
                for atlas in ("hcp", "gordon"):
                    for v in rel[atlas]:
                        rel[atlas][v].append(rels[atlas][v])
                n_keep_min = min(n_keep_min, n_keep)
                if n_keep < 50:
                    n_keep_bad += 1
            if done % 25 == 0:
                print(
                    f"{done}/{n} done, errors={len(errors)}, raw_keep_min={n_keep_min}, raw_keep_lt_50={n_keep_bad}, "
                    f"{time.time()-t0:.0f}s",
                    flush=True,
                )
    if errors:
        raise SystemExit(f"{len(errors)} errors, first: {errors[:3]}")
    for m in mats.values():
        m.flush()
        del m

    rel_summary = {}
    for atlas in ("hcp", "gordon"):
        rel_summary[atlas] = {}
        for v, vals in rel[atlas].items():
            arr = np.asarray(vals, dtype=float)
            rel_summary[atlas][v] = {
                "median": round(float(np.nanmedian(arr)), 4),
                "q25": round(float(np.nanpercentile(arr, 25)), 4),
                "q75": round(float(np.nanpercentile(arr, 75)), 4),
                "mean": round(float(np.nanmean(arr)), 4),
                "n": int(np.isfinite(arr).sum()),
            }
    with open(os.path.join(args.out, "reliability_abide2_split_half.json"), "w") as f:
        json.dump(
            {
                "dataset": "abide2",
                "n": n,
                "n_raw_keep_min": int(n_keep_min),
                "n_raw_keep_lt_50": int(n_keep_bad),
                "fallback_note": "Raw counts are frames with FD <= 0.5 mm before the 50-lowest-FD fallback; every session had at least 50 frames after fallback.",
                "split_half": rel_summary,
            },
            f,
            indent=2,
        )
    print("split-half median:", {a: {v: d["median"] for v, d in rel_summary[a].items()} for a in rel_summary}, flush=True)

    # Test-retest: subjects with two complete sessions in DCAN manifest.
    multi = {
        sub: sorted([s for s in FILES[sub] if all(t in FILES[sub][s] for t in ("hcp", "gordon", "motion"))], key=rank)
        for sub in FILES
    }
    multi = {s: v for s, v in multi.items() if len(v) >= 2}
    tr_results = {atlas: {v: {} for v in ["raw_fisher", "cov_shrinkage", "partial_corr", "motion_scrub"]} for atlas in ("hcp", "gordon")}
    for sub, sessions in sorted(multi.items()):
        try:
            f1 = session_features(sub, sessions[0])
            f2 = session_features(sub, sessions[1])
        except Exception as e:  # noqa: BLE001
            print("test-retest skip", sub, e, flush=True)
            continue
        pairs = {
            "hcp": {
                "raw_fisher": (raw_edges(f1["hcp_ts"]), raw_edges(f2["hcp_ts"])),
                "cov_shrinkage": (f1["hcp_shrink"], f2["hcp_shrink"]),
                "partial_corr": (f1["hcp_partial"], f2["hcp_partial"]),
                "motion_scrub": (raw_edges(f1["hcp_ts"][f1["keep"]]), raw_edges(f2["hcp_ts"][f2["keep"]])),
            },
            "gordon": {
                "raw_fisher": (f1["gordon_raw"], f2["gordon_raw"]),
                "cov_shrinkage": (f1["gordon_shrink"], f2["gordon_shrink"]),
                "partial_corr": (f1["gordon_partial"], f2["gordon_partial"]),
                "motion_scrub": (raw_edges(f1["gordon_ts"][f1["keep"]]), raw_edges(f2["gordon_ts"][f2["keep"]])),
            },
        }
        for atlas in ("hcp", "gordon"):
            for v, (a, b) in pairs[atlas].items():
                tr_results[atlas][v][sub] = round(pearson(a, b), 4)
        print(f"test-retest {sub} done, {time.time()-t0:.0f}s", flush=True)
    tr_summary = {}
    for atlas in ("hcp", "gordon"):
        tr_summary[atlas] = {}
        for v, d in tr_results[atlas].items():
            arr = np.asarray(list(d.values()), dtype=float)
            tr_summary[atlas][v] = {
                "median": round(float(np.nanmedian(arr)), 4),
                "q25": round(float(np.nanpercentile(arr, 25)), 4),
                "q75": round(float(np.nanpercentile(arr, 75)), 4),
                "mean": round(float(np.nanmean(arr)), 4),
                "n": int(np.isfinite(arr).sum()),
                "per_subject": d,
            }
    with open(os.path.join(args.out, "reliability_abide2_test_retest.json"), "w") as f:
        json.dump(
            {
                "dataset": "abide2",
                "pairs": {s: v[:2] for s, v in sorted(multi.items())},
                "n_pairs": len(multi),
                "test_retest": tr_summary,
            },
            f,
            indent=2,
        )
    print("test-retest median:", {a: {v: d["median"] for v, d in tr_summary[a].items()} for a in tr_summary}, flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
