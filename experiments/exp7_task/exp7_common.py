"""Shared helpers for Experiment 7: HCP task fMRI vs rest for NIH Toolbox cognition.

No credentials are stored here. S3 keys are read from ``~/hcp-s3.txt`` (or the
path in the ``HCP_S3_KEY_FILE`` environment variable), which must stay outside
the repository. Only small per-subject feature vectors are kept; raw HCP files
are streamed with HTTP Range requests and never written to disk.
"""
from __future__ import annotations

import io
import os
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path

import boto3
import numpy as np
import scipy.sparse as sp
from botocore.config import Config
from nibabel.nifti2 import Nifti2Header

BUCKET = "hcp-openaccess"
PREFIX = "HCP_1200"
REGION = "us-east-1"

BEHAVIORAL_URL = (
    "https://raw.githubusercontent.com/NadiaBlostein/Open-Access-HCP-Data/"
    "main/HCP_csv_data/unrestricted_HCP_behavioral.csv"
)
BEHAVIORAL_CACHE = os.path.expanduser("~/hcp_cache/unrestricted_HCP_behavioral.csv")
MMP_CACHE = os.path.expanduser("~/hcp_cache/mmp_1.0.npz")
MMP_URL = "https://raw.githubusercontent.com/rmldj/hcp-utils/master/hcp_utils/data/mmp_1.0.npz"

REST_RUNS = ["rfMRI_REST1_LR", "rfMRI_REST1_RL", "rfMRI_REST2_LR", "rfMRI_REST2_RL"]
TASK_RUNS = ["tfMRI_WM_LR", "tfMRI_WM_RL"]
N_VERTS = 91282
N_PARCELS = 360

ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
SEED = 20261231
N_INNER = 4


def key_file() -> str:
    return os.environ.get("HCP_S3_KEY_FILE", os.path.expanduser("~/hcp-s3.txt"))


def s3_credentials() -> tuple[str, str]:
    """Read the access key and secret from the private key file without printing them."""
    txt = Path(key_file()).read_text()
    ak = re.search(r"Access Key:\s*(\S+)", txt)
    sk = re.search(r"Secret Access Key:\s*(\S+)", txt)
    if not ak or not sk:
        raise RuntimeError(f"could not parse S3 credentials from {key_file()}")
    return ak.group(1), sk.group(1)


def make_client(max_pool: int = 64):
    ak, sk = s3_credentials()
    cfg = Config(
        retries={"max_attempts": 4, "mode": "standard"},
        read_timeout=120,
        connect_timeout=15,
        max_pool_connections=max_pool,
    )
    return boto3.client(
        "s3",
        region_name=REGION,
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        config=cfg,
    )


# ---------- behavioral table ----------

def load_behavioral() -> "pd.DataFrame":
    import pandas as pd

    if not os.path.exists(BEHAVIORAL_CACHE) or os.path.getsize(BEHAVIORAL_CACHE) == 0:
        os.makedirs(os.path.dirname(BEHAVIORAL_CACHE), exist_ok=True)
        req = urllib.request.Request(BEHAVIORAL_URL, headers={"User-Agent": "skunkworks-lab/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(BEHAVIORAL_CACHE, "wb") as f:
            f.write(r.read())
    df = pd.read_csv(BEHAVIORAL_CACHE, low_memory=False)
    df["Subject"] = df["Subject"].astype(str)
    df = df.drop_duplicates("Subject", keep="first").set_index("Subject")
    # Age is banded, e.g. "22-25"; use the band midpoint.
    age_mid = []
    for v in df["Age"].astype(str):
        m = re.search(r"(\d+)\D+(\d+)", v)
        if m:
            age_mid.append((float(m.group(1)) + float(m.group(2))) / 2.0)
        else:
            m = re.search(r"(\d+)\s*\+", v)
            # HCP top band is "36+"; use 38 as a representative midpoint.
            age_mid.append(float(m.group(1)) + 2.0 if m else np.nan)
    sex_m = df["Gender"].astype(str).str.upper().str.startswith("M").astype(float)
    df = df.drop(columns=["age_mid", "sex_m"], errors="ignore")
    df["age_mid"] = age_mid
    df["sex_m"] = sex_m
    return df


# ---------- Glasser MMP 360 atlas ----------

def load_mmp() -> tuple[np.ndarray, np.ndarray]:
    """Return (map_all [91282], labels). Downloads the hcp-utils MMP file if needed."""
    if not os.path.exists(MMP_CACHE) or os.path.getsize(MMP_CACHE) == 0:
        # Prefer the copy in the installed hcp-utils package.
        try:
            import importlib.util

            spec = importlib.util.find_spec("hcp_utils")
            if spec is not None and spec.submodule_search_locations:
                cand = Path(list(spec.submodule_search_locations)[0]) / "data" / "mmp_1.0.npz"
                if cand.exists():
                    os.makedirs(os.path.dirname(MMP_CACHE), exist_ok=True)
                    MMP_CACHE_PATH = Path(MMP_CACHE)
                    MMP_CACHE_PATH.write_bytes(cand.read_bytes())
        except Exception:
            pass
        if not os.path.exists(MMP_CACHE) or os.path.getsize(MMP_CACHE) == 0:
            os.makedirs(os.path.dirname(MMP_CACHE), exist_ok=True)
            req = urllib.request.Request(MMP_URL, headers={"User-Agent": "skunkworks-lab/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(MMP_CACHE, "wb") as f:
                f.write(r.read())
    z = np.load(MMP_CACHE, allow_pickle=True)
    map_all = np.asarray(z["map_all"], dtype=int)
    labels = np.asarray(z["labels"]).astype(str)
    if map_all.shape != (N_VERTS,):
        raise RuntimeError(f"unexpected MMP map shape {map_all.shape}")
    return map_all, labels


def parcel_matrix() -> tuple[sp.csr_matrix, list[str]]:
    """Sparse 360 x 91282 averaging matrix over the 360 cortical MMP parcels."""
    map_all, labels = load_mmp()
    cort = [i for i in range(1, len(labels)) if labels[i].startswith(("L_", "R_"))]
    if len(cort) != N_PARCELS:
        raise RuntimeError(f"expected 360 cortical labels, found {len(cort)}")
    mapping = -np.ones(N_VERTS, dtype=int)
    for j, pid in enumerate(cort):
        mapping[map_all == pid] = j
    if int((mapping >= 0).sum()) != 59412:
        raise RuntimeError(f"unexpected cortical vertex count {int((mapping >= 0).sum())}")
    # Correct label-to-vertex construction: each vertex column gets the row
    # of the parcel label that actually owns it.  The previous version paired
    # parcel-grouped row counts with sorted vertex columns, which averaged
    # contiguous vertex blocks instead of anatomical parcels.
    cols = np.where(mapping >= 0)[0]
    rows = mapping[cols]
    n_per = np.bincount(rows, minlength=N_PARCELS).astype(float)
    vals = 1.0 / n_per[rows]
    P = sp.csr_matrix((vals, (rows, cols)), shape=(N_PARCELS, N_VERTS))
    return P, [labels[pid] for pid in cort]


# ---------- S3 keys ----------

def wm_cope_key(subj: str) -> str:
    return (
        f"{PREFIX}/{subj}/MNINonLinear/Results/tfMRI_WM/"
        "tfMRI_WM_hp200_s2_level2_MSMAll.feat/GrayordinatesStats/cope11.feat/cope1.dtseries.nii"
    )


def rest_key(subj: str, run: str) -> str:
    return (
        f"{PREFIX}/{subj}/MNINonLinear/Results/{run}/"
        f"{run}_Atlas_MSMAll_hp2000_clean.dtseries.nii"
    )


def task_key(subj: str, run: str) -> str:
    return f"{PREFIX}/{subj}/MNINonLinear/Results/{run}/{run}_Atlas_MSMAll.dtseries.nii"


def motion_key(subj: str, run: str) -> str:
    return f"{PREFIX}/{subj}/MNINonLinear/Results/{run}/Movement_RelativeRMS_mean.txt"


# ---------- CIFTI header / streaming ----------

def parse_nifti_header(raw: bytes) -> tuple[int, int]:
    """Return (vox_offset, n_timepoints) for an HCP CIFTI-2 dtseries header."""
    if len(raw) < 540:
        raise RuntimeError("short NIfTI header")
    buf = bytearray(raw[:540])
    dt = Nifti2Header.template_dtype
    pix_off = dt.fields["pixdim"][1]
    for i in range(1, 8):
        struct.pack_into("<f", buf, pix_off + 4 * i, 1.0)
    hdr = Nifti2Header.from_fileobj(io.BytesIO(bytes(buf)))
    vox_offset = int(hdr["vox_offset"])
    # dim is [6, 1, 1, ...] in these CIFTI files, so derive T from the file size
    # when the caller knows it; here return 0 for T and let the caller compute it.
    return vox_offset, 0


def header_key(client, key: str) -> tuple[int, int]:
    """Fetch the first KB and return (vox_offset, T) using the object size."""
    h = client.head_object(Bucket=BUCKET, Key=key)
    size = int(h["ContentLength"])
    raw = client.get_object(Bucket=BUCKET, Key=key, Range="bytes=0-1023")["Body"].read()
    vox_offset, _ = parse_nifti_header(raw)
    n_data = size - vox_offset
    if n_data <= 0 or n_data % (N_VERTS * 4) != 0:
        raise RuntimeError(f"unexpected CIFTI data size for {key}: {size} - {vox_offset}")
    return vox_offset, n_data // (N_VERTS * 4)


def stream_parcel_timeseries(
    key: str,
    P: sp.csr_matrix,
    client_factory=make_client,
    workers: int = 16,
    chunk_v: int = 6000,
    retry: int = 3,
) -> np.ndarray:
    """Stream a dtseries file with Range requests and return parcel means (T, 360).

    On disk, HCP CIFTI dtseries data are stored grayordinate-major: each
    grayordinate's T timepoints are contiguous (shape [91282, T], row-major).
    We stream chunks of grayordinates and average them into the 360 parcels.
    """
    from concurrent.futures import ThreadPoolExecutor

    client = client_factory(max_pool=workers * 2)
    vox_offset, T = header_key(client, key)
    row_bytes = T * 4
    n_chunks = (N_VERTS + chunk_v - 1) // chunk_v
    data_end = vox_offset + N_VERTS * row_bytes
    starts = []
    for i in range(n_chunks):
        v0 = i * chunk_v
        v1 = min(v0 + chunk_v, N_VERTS)
        s = vox_offset + v0 * row_bytes
        e = vox_offset + v1 * row_bytes - 1
        starts.append((i, s, e))
    assert starts[-1][2] == data_end - 1

    ak, sk = s3_credentials()
    cfg = Config(
        retries={"max_attempts": retry, "mode": "standard"},
        read_timeout=120,
        connect_timeout=15,
        max_pool_connections=4,
    )

    def get_chunk(args):
        i, s, e = args
        c = boto3.client(
            "s3",
            region_name=REGION,
            aws_access_key_id=ak,
            aws_secret_access_key=sk,
            config=cfg,
        )
        last = None
        for attempt in range(retry):
            try:
                return i, c.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={s}-{e}")["Body"].read()
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"S3 range read failed for {key}: {last}")

    ts = np.zeros((N_PARCELS, T), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, d in ex.map(get_chunk, starts):
            v0 = i * chunk_v
            vc = len(d) // row_bytes
            if len(d) % row_bytes != 0:
                raise RuntimeError(f"unaligned chunk for {key}: {len(d)} bytes")
            arr = np.frombuffer(d, dtype="<f4").reshape(vc, T)
            ts += P[:, v0 : v0 + vc] @ arr
    ts = ts.T.astype(np.float32)
    if not np.isfinite(ts).all():
        raise RuntimeError(f"non-finite parcel timeseries for {key}")
    return ts


def cope_parcels(key: str, P: sp.csr_matrix, client) -> np.ndarray:
    """Download one small cope map (~1 MB) and return 360 parcel means."""
    raw = client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    vox_offset, _ = parse_nifti_header(raw[:1024])
    arr = np.frombuffer(raw, dtype="<f4", offset=vox_offset, count=N_VERTS)
    return (P @ arr).astype(np.float32)


def zcorr_edges(ts: np.ndarray) -> np.ndarray:
    """Fisher-z Pearson correlation upper triangle (360*359/2 = 64620 edges)."""
    x = np.asarray(ts, dtype=np.float64)
    x = x - x.mean(0, keepdims=True)
    sd = x.std(0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    x = x / sd
    r = (x.T @ x) / x.shape[0]
    np.fill_diagonal(r, 0.0)
    r = np.clip(r, -0.999999, 0.999999)
    z = np.arctanh(r)
    iu = np.triu_indices(N_PARCELS, k=1)
    return z[iu].astype(np.float32)


def fetch_motion(client, subj: str) -> dict:
    out = {}
    for run in REST_RUNS + TASK_RUNS:
        raw = client.get_object(Bucket=BUCKET, Key=motion_key(subj, run))["Body"].read()
        out[run] = float(raw.decode().strip())
    out["motion_task"] = float(np.mean([out[r] for r in TASK_RUNS]))
    out["motion_rest"] = float(np.mean([out[r] for r in REST_RUNS]))
    return out


# ---------- model helpers (pre-registered Experiment 2 recipe) ----------

def subject_z(X: np.ndarray) -> np.ndarray:
    rm = X.mean(1, keepdims=True)
    rs = X.std(1, keepdims=True)
    rs[rs < 1e-10] = 1.0
    return (X - rm) / rs


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def make_subject_folds(n: int, seed: int, n_folds: int = 10) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return [np.sort(f) for f in np.array_split(idx, n_folds)]


def metrics_from_oof(oof: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> dict:
    r = pearson(oof, y)
    r2 = float(1.0 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
    mae = float(np.mean(np.abs(y - oof)))
    hi_formula = 50.0 + np.degrees(np.arcsin(np.clip(r, -1.0, 1.0))) / np.pi
    hi_emp = 100.0 * float(np.mean((oof > thresholds) == (y > thresholds)))
    return {
        "r": round(float(r), 6),
        "r2": round(r2, 6),
        "mae": round(mae, 6),
        "hi_lo_formula": round(float(hi_formula), 4),
        "hi_lo_empirical": round(float(hi_emp), 4),
        "within_10": round(100.0 * float(np.mean(np.abs(y - oof) <= 10.0)), 4),
        "within_15": round(100.0 * float(np.mean(np.abs(y - oof) <= 15.0)), 4),
        "pred_sd": round(float(oof.std()), 4),
    }


def stat_block(vals) -> dict:
    v = np.asarray(vals, dtype=float)
    return {
        "median": round(float(np.median(v)), 6),
        "q25": round(float(np.percentile(v, 25)), 6),
        "q75": round(float(np.percentile(v, 75)), 6),
        "min": round(float(v.min()), 6),
        "max": round(float(v.max()), 6),
        "mean": round(float(v.mean()), 6),
    }


def summarize_reps(reps: list[dict], n: int, n_features: int, n_reps: int) -> dict:
    rvals = np.asarray([m["r"] for m in reps], dtype=float)
    out = {
        "n": n,
        "n_features": n_features,
        "n_reps": len(reps),
        "r": stat_block([m["r"] for m in reps]),
        "r2": stat_block([m["r2"] for m in reps]),
        "mae": stat_block([m["mae"] for m in reps]),
        "hi_lo_formula": stat_block([m["hi_lo_formula"] for m in reps]),
        "hi_lo_empirical": stat_block([m["hi_lo_empirical"] for m in reps]),
        "within_10": stat_block([m["within_10"] for m in reps]),
        "within_15": stat_block([m["within_15"] for m in reps]),
        "pred_sd": stat_block([m["pred_sd"] for m in reps]),
        "n_splits_r_gt_020": int((rvals > 0.20).sum()),
        "n_splits_r_gt_000": int((rvals > 0.0).sum()),
        "n_splits_r_ge_050": int((rvals >= 0.50).sum()),
    }
    return out
